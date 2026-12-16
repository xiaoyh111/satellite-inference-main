# 03 — SpaceMoE 在当前项目中的模块化实现架构与接口设计

**文档生成日期**：2026-12-08 21时 ｜ **最后一次修改日期**：2026-12-08 22时

本文给出在 `satellite-inference-main` 中落地 SpaceMoE 算法的完整工程方案，遵循现有代码精简、显式校验、向下兼容（旧 7 星稠密与旧 9 星单层 EP（Expert Parallelism，专家并行）配置无需改动继续通过验证）的设计原则。

---

## 1. 总体架构：同核双后端（Unified Core, Dual Backends）

为了在同一代码库中同时支持「本机 8 GB VRAM（Video Random Access Memory，显存）下的真实 OpenSN 容器 + PyTorch 分布式推理」与「论文 1056 星 × 200 时间槽全规模算法复现」，将 SpaceMoE 设计为**一套纯 Python 核心算法层 + 两个执行后端**。核心层统一串联 LoS（Line-of-Sight，视距）动态拓扑、JSON（JavaScript Object Notation，JavaScript 对象表示法）/ YAML（YAML Ain't Markup Language，YAML 配置标记语言）格式的专家激活统计或 PPSWOR（Probability Proportional to Size Without Replacement，按大小成比例无放回抽样）权重，并通过 DP（Dynamic Programming，动态规划）评估代理层时延；后端 A 在共享 GPU（Graphics Processing Unit，图形处理器）上实测 TTFT（Time To First Token，首 token 延迟）与 TPOT（Time Per Output Token，单 token 生成时延），后端 B 完成千星离散时间槽评测：

```text
                    ┌───────────────────────────────────────────────────┐
                    │         1. 空间网络与动态拓扑轨迹层                │
                    │  satlab/simulation/{orbits, topology, trace}.py   │
                    │  • cylindrical_grid (Nx × Ny, Walker F, Seam)     │
                    │  • LoS 角速率门限 θ_dot ≤ θ_delta + 空间天气 P_sw  │
                    └─────────────────────────┬─────────────────────────┘
                                              ▼
┌───────────────────────────┐   ┌───────────────────────────────────────┐
│ 2. 专家激活概率校准输入    │   │      3. SpaceMoE 核心放置求解器        │
│ • 真实模型统计 JSON/YAML   ├──►│ satlab/planning/strategies/spacemoe.py│
│   (profile_moe_activations)│   │ • 环向子网切分 V_1 .. V_L (公式 17)    │
│ • 或 PPSWOR 合成权重 ω_i   │   │ • 子网中心网关定位 φ_l*   (公式 18)    │
└───────────────────────────┘   │ • 期望路径时延 τ_bar_{l,s} (公式 21-27)│
                                │ • 定理 1 排序映射 + 3 组消融基线        │
                                │ • O(IK) DP 精确计算代理时延 τ_bar_c(X) │
                                └──────────┬─────────────────┬──────────┘
                                           │                 │
                       ┌───────────────────┘                 └───────────────────┐
                       ▼                                                         ▼
┌─────────────────────────────────────────────┐   ┌─────────────────────────────────────────────┐
│     后端 A：真实 OpenSN 容器 + PyTorch 推理   │   │    后端 B：大规模星座离散时间槽评估器         │
│  satctl plan / up / run / verify            │   │  tools/eval_spacemoe_constellation.py       │
│  • 活跃星加载 GPU 权重，空闲星 role=relay    │   │  • 支持 33×32=1056 星、32 层×8 专家、Top-2 │
│  • 真实测量 TTFT / TPOT / combine.wait_ms    │   │  • 秒级对比 SpaceMoE vs 3 基线              │
└─────────────────────────────────────────────┘   └─────────────────────────────────────────────┘
```

---

## 2. 子模块一：圆柱网格星座与空间链路物理约束扩展

### 2.1 极轨 / Walker 圆柱网格轨道与候选边生成

在 `satlab/simulation/orbits.py` 与 `satlab/simulation/topology.py` 中新增对参数化圆柱网格星座的支持（通过配置块 `constellation_grid` 触发，未配置时保持原有 `orbit_elements` 与 `topology` 行为不变）：

```yaml
# constellation.yaml（圆柱网格示例）
constellation_grid:
  planes: 5               # Nx：轨道面数量
  sats_per_plane: 4       # Ny：每轨卫星数（总卫星数 Nx * Ny = 20，自动推断 satellites: 20）
  phasing: 1              # F：Walker 相位因子
  altitude_km: 550.0      # H：圆轨道高度
  inclination_deg: 87.0   # 倾角（极轨 ~87°）
  raan_span_deg: 180.0    # 180° 对应带反向接缝的极轨 Walker-Star；360° 对应 Walker-Delta
  seam: true              # true 时跨轨 x=0 与 x=Nx-1 之间不建链（圆柱网格）
topology: cylindrical_grid
```

**网格坐标与一维卫星 ID（Identifier，标识符）双向映射约定**：
- 论文网格坐标 $(x, y)$（$x \in \{0, \dots, N_x-1\}$，$y \in \{0, \dots, N_y-1\}$）与 `satlab` 从 $1$ 开始的卫星编号 `sid` 采用**轨向连续或面优先双射**：
  $$\text{sid}(x, y) = x \cdot N_y + y + 1 \in \{1, \dots, N_x N_y\}, \qquad (x, y) = \big((\text{sid}-1) \mathbin{//} N_y,\ (\text{sid}-1) \bmod N_y\big).$$
- 轨道四要素生成：对 $(x, y)$，其 RAAN（Right Ascension of the Ascending Node，升交点赤经）与初始相位角分别为：
  $$\Omega_x = \frac{\text{raan\_span\_deg}}{N_x} \cdot x, \qquad u_{x, y}(0) = \left(\frac{360^\circ}{N_y} \cdot y + \frac{360^\circ \cdot F}{N_x N_y} \cdot x\right) \bmod 360^\circ.$$
- 候选四邻居边集合（`topology: cylindrical_grid`）：
  - 同轨环向边：对所有 $x \in [0, N_x-1], y \in [0, N_y-1]$，连接 $(x, y) \leftrightarrow (x, (y+1) \bmod N_y)$（当 $N_y \ge 2$，注意 $N_y=2$ 时去重）；
  - 跨轨相邻边：对所有 $x \in [0, N_x-2], y \in [0, N_y-1]$，连接 $(x, y) \leftrightarrow (x+1, y)$；仅当 `seam: false` 且 $N_x \ge 3$ 时额外连接首尾轨道面。

### 2.2 视距角速率门限与空间天气断链注入

在 `satlab/simulation/orbits.py` 中补充圆轨道速度矢量函数 `state_vector(elements, t) -> (r_km, v_km_s)`：

- 圆轨道角速度 $\omega_{\text{orb}} = \sqrt{\mu / r^3}$，轨道平面内速度 $(v_x', v_y') = (-r \omega_{\text{orb}} \sin u,\ r \omega_{\text{orb}} \cos u)$，经同一组倾角与升交点赤经旋转矩阵投射到 ECI（Earth-Centered Inertial，地心惯性坐标系）得到 $\mathbf{v}(t)$。

在 `satlab/simulation/topology.py` 的 `from_positions()` 中增加两个**可选**物理过滤条件（在 `network.yaml` 中配置，缺省不启用，保证旧测试零影响）：

```yaml
# network.yaml 新增可选字段
max_los_angular_rate_rad_s: 0.12   # 论文公式 (2)：PAT 跟踪角速率上限 θ_dot_delta（rad/s）
space_weather_survival_prob: 0.95  # 论文公式 (3)：空间辐射单时间槽链路存活率 P_sw ∈ (0, 1]
space_weather_seed: 2026           # 固定伪随机种子，确保 satctl plan 与 replay 轨迹哈希严格一致！
```

- **可复现性关键设计**：`satlab` 的 `satctl replay --planned` 会严格校验规划阶段与回放阶段 `topology-trace.jsonl` 的 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）摘要。因此伯努利随机变量 $\xi_{u,v}(n)$ **绝不能使用无种子的全局随机数**，而应由 `(space_weather_seed, t_s, a, b)` 通过确定性哈希（例如 `hashlib.blake2b` 取 64 位整数除以 $2^{64}$ 与 $P^{\text{sw}}$ 比较）生成——既满足跨边、跨时间槽统计独立同分布，又保证任意时刻重复调用 `snapshots()` 产生逐字节完全一致的拓扑轨迹！

---

## 3. 子模块二：专家激活概率校准工具

新增离线校准工具 `satellite-inference-main/tools/profile_moe_activations.py`，用于从真实 MoE（Mixture of Experts，混合专家）检查点（如 `Huihui-MoE-1B-A0.6B-SFT`）提取各层各专家的经验边缘激活概率 $P_{\ell, i}$：

- **输入**：模型路径 `--model`、校准请求文件 `--requests`（JSONL（JSON Lines，行分隔 JSON 格式）或文本数据集）、可选统计阶段 `--phase {all,decode,prefill}`（自回归生成中 TPOT 主要受 decode 步支配，支持单独统计 decode 阶段或全阶段激活频率）；
- **输出**：`activation-profile.json`，格式清晰自描述：
  ```json
  {
    "model_type": "qwen3_moe",
    "num_hidden_layers": 28,
    "num_experts": 3,
    "top_k": 1,
    "total_tokens": 512,
    "source": "calibration on workload prompts",
    "layers": {
      "14": {
        "counts": [256, 154, 102],
        "probabilities": [0.5000, 0.3008, 0.1992]
      }
    }
  }
  ```
- **无 GPU / 合成实验兼容**：规划器同时支持在 `moe.activation_probs` 中直接内联数组（如 `[0.45, 0.25, 0.20, 0.10]`）或指定偏斜参数生成 PPSWOR 权重，便于离线单测与千星仿真。
- **本轮明确不做范围**：根据项目推进约定，**暂不加入论文第 VI-B 节的单星多专家（$N_E \ge 2$，公式 43）扩展**，严格聚焦论文主体“单颗活跃星最多承载 1 个网关或 1 个专家（其余空闲星为 `relay` 令牌中继）”的核心假设，使定理 1 闭式最优解与运行时角色语义保持最纯粹的一一对应。

---

## 4. 子模块三：SpaceMoE 放置求解器与消融基线

新增 `satellite-inference-main/satlab/planning/strategies/spacemoe.py`，实现论文完整算法与三组基准策略：

### 4.1 支持的四种策略名

在 `partition.strategy` 中新增四个枚举值：
- `spacemoe`：环向子网划分 + 中心网关 $\phi_\ell^\star$ + 定理 1 激活概率—期望路径时延排序映射；
- `rand_intra_cg`：环向子网划分 + 中心网关 $\phi_\ell^\star$ + 子网内候选星随机映射专家；
- `rand_intra`：环向子网划分 + 子网内网关与专家全部随机分配；
- `rand_place`：不做子网划分，在全星座候选星上随机分配网关与专家。

（所有含 `rand_*` 的策略均读取 `partition.placement_seed`，默认 `42`，保证实验完全可复现。）

### 4.2 两种部署形态的统一抽象

为了既能用于「全部 $L$ 层均拆分的纯 SpaceMoE 星座（论文原设定）」，又能用于「本机 8 GB 显存下只拆分 1 层或 $M$ 个关键 MoE 层、其余层走连续流水线或网关本地执行的混合部署」，求解器统一将待拆分 MoE 层列表记为 $\mathcal{L}_{\text{split}} = [\ell_1, \dots, \ell_M]$（$1 \le M \le L$）：

1. **全层纯 SpaceMoE 模式（$M = L$，如千星仿真或小层数模型全环部署）**：
   - 沿轨向 $y \in \{0, \dots, N_y-1\}$ 按 $y_\Delta = \lfloor N_y / L \rfloor$ 切分为 $L$ 个环向子网 $\mathcal{V}_1, \dots, \mathcal{V}_L$；
   - 第 $\ell$ 层网关 $\phi_\ell^\star = (\lfloor N_x/2 \rfloor, (\ell-1)y_\Delta + \lfloor (y_\Delta-1)/2 \rfloor)$，下一跳汇聚网关为 $\phi_{(\ell \bmod L)+1}^\star$。
2. **局部子网 / 单层或少层拆分实跑模式（$1 \le M < L$，适配本机 OpenSN 真实容器）**：
   - **情形 A（给定圆柱网格 $N_x \times N_y$）**：将网格沿轨向划分为前缀流水线段、$M$ 个 MoE 子网段与后缀流水线段（或当 $M$ 层覆盖全部阶段且每段网关附带若干本地层时，直接划分为 $M$ 个环向子网！注意：若把 28 层均匀归入 $M=2$ 或 $M=4$ 个环向子网网关，每个网关先算若干本地层、最后一层拆给本子网内的专家星并直发下一子网网关，则**只需 2 个子网 × (1 网关 + 3 专家) = 8 个活跃 GPU 容器**就能在 20 星圆柱网格上跑通完整的环向多子网 SpaceMoE！）；
   - **情形 B（通用自定义图拓扑，如现有 9 星 12 边网格）**：当未指定二维网格坐标 $(x, y)$ 时，中心网关自动推广为图论**加权离心率 / 期望中介中心（Medoid / Jordan Center）**：$\phi_\ell^\star = \arg\min_{g \in \mathcal{V}_\ell} \sum_{s \in \mathcal{V}_\ell} \bar{D}_{g, s}$，在对称圆柱子网上与公式 (18) 严格一致，在任意一般图拓扑（如 Walker、Rosette 或 9 星局部网格）上同样良定义（呼应论文第 V-C 节末段对一般加权图的推广论述）。

### 4.3 定理 1 期望路径时延计算与排序映射算法

对每个拆分层 $\ell \in \mathcal{L}_{\text{split}}$，设其网关星为 $g_\ell$、下一汇聚星为 $j_\ell$、候选专家星集合为 $\mathcal{V}_\ell^{\text{ex}}$（满足 $|\mathcal{V}_\ell^{\text{ex}}| \ge I$）：

1. **计算每个候选星 $s \in \mathcal{V}_\ell^{\text{ex}}$ 的期望路径时延 $\bar{\tau}_{\ell, s}$**：
   $$\bar{\tau}_{\ell, s} = \bar{T}_{g_\ell \to s}^{\text{rou}} + T_{\ell, s}^{\text{cmp,ex}} + \bar{T}_{s \to j_\ell}^{\text{rou}} + T_{\ell, g_\ell}^{\text{cmp,ga}},$$
   其中：
   - $\bar{T}_{u \to v}^{\text{rou}}$ 直接由时变轨迹快照上的时间加权 Dijkstra 最短路时延（单跳传播时延 + `dec_bytes` 带宽发送时延；若某时间槽断连则计入 `outage_penalty_ms`）求得；注意无向图下每时间槽只需以各网关 $g_\ell$（及 $j_\ell$）为源跑一次单源 Dijkstra，无需全星对 $|\mathcal{V}|^2$ 最短路，1056 星 × 200 时间槽仅需数千次稀疏图 Dijkstra，耗时不足 0.3 秒；
   - $T_{\ell, s}^{\text{cmp,ex}}$ 为候选星 $s$ 执行单专家 FFN（Feed-Forward Network，前馈网络）的计算时延（读取 `node_profiles.yaml` 中该节点的 `expert_decode_ms`，未填写时回退至 `decode_ms_per_layer` 按参数量比例折算或同构常数 $W_{\text{ex}} / f_s$）。
2. **双向排序与一对一绑定（定理 1）**：
   - 将专家下标 $i \in \{0, \dots, I-1\}$ 按激活概率稳定降序排列（概率相同时按专家原始下标升序打破平局）：
     $$\pi_{\text{ex}} = \mathrm{argsort}_{i}\big(-P_{\ell, i},\ i\big);$$
   - 将候选卫星 $s \in \mathcal{V}_\ell^{\text{ex}}$ 按期望路径时延稳定升序排列（时延相同时按卫星编号升序打破平局）：
     $$\pi_{\text{sat}} = \mathrm{argsort}_{s \in \mathcal{V}_\ell^{\text{ex}}}\big(\bar{\tau}_{\ell, s},\ s\big);$$
   - 令专家 $\pi_{\text{ex}}[r]$ 分配至卫星 $\pi_{\text{sat}}[r]$（$r = 0, \dots, I-1$），再写回按专家下标 $0 \dots I-1$ 排列的 `moe.experts` 列表！
   - 剩余未被选中的候选卫星 $\pi_{\text{sat}}[I \dots V_\ell^e - 1]$ 自动标记为 `role: "relay"`（纯网络令牌中继星）。
3. **输出诊断指标写入 `partition-plan.json`**：
   - 记录每颗候选星的 $\bar{\tau}_{\ell, s}$、断链时间占比、最终选中的 `(expert_idx, activation_prob, satellite_id, expected_path_ms)`，以及基于 $\mathcal{O}(I K)$ DP 公式算出的**理论代理层计算时延 $\bar{\tau}_{\text{c}}(\mathbf{X}^\star)$** 与随机平均基线时延对比，使 `./satctl plan` 一步即可直观看到优化前后收益。

---

## 5. 子模块四：真实容器运行时的两项关键增强

### 5.1 空闲中继卫星 `role: "relay"` 零显存部署

在 SpaceMoE 子网中，候选星数 $V_\ell^e$ 通常大于专家数 $I$（唯有 $V_\ell^e > I$ 或各候选星路径不对称时，`SpaceMoE` 相比 `RandIntra-CG` 才能选出更优的卫星子集并重排绑定）。为突破单机 8 GB 显存限制：

- 在 `satlab/config.py` 与 `satlab/planning/plan.py` 中允许卫星角色取 `"relay"`；
- 在 `deploy/opensn/instance_spec.py` 与 `satlab/resources/devices.py` 中：`"relay"` 角色容器**不挂载 GPU 设备、不占用 GPU 选择器配额**，默认仅需极小宿主资源（如 `nano_cpu: "200M"`, `memory_byte: "128M"`）；
- 在 `satlab/orchestration/deployment.py` 中：`start_workers()` 只在 `role != "relay"` 的活跃计算卫星上拉起 Python `worker.py` 进程；`relay` 容器仅运行 OpenSN 基础守护与 Linux 内核协议栈，正常参与 `routing_policy.install_routes()` 的 IP（Internet Protocol，网际协议）最短路转发与 `tc`（Traffic Control，流量控制）动态链路时延/断链回放；
- 在 `satlab/observability/verify.py` 中：只对活跃计算卫星检查 `ready` 与推理事件，对全部卫星（含 `relay`）照常校验 `network-events.jsonl` 路由快照与 `topology-trace.jsonl` 一致性。

**直接效果**：在本机 8 GB 显存上，我们可以用 **20 颗真实 OpenSN 容器组成 $5 \times 4$ 极轨圆柱星座**（仅 8–9 颗活跃星占用 GPU 显存，其余 11–12 颗 `relay` 星占 0 MB 显存），在真实 Linux 内核多跳路由与极区动态断链下对比 `SpaceMoE`、`RandIntra-CG`、`RandIntra` 与 `RandPlace` 的端到端实测 TPOT！

### 5.2 可选增强：多层环向连续拆分的复合网关角色 `gateway_join`

若希望进一步把现有“单层 MoE 拆分（`L14`）”推广到论文图 3 / 图 5 的“**多层环向子网连续拆分**”（例如在 `Huihui-MoE-1B-A0.6B-SFT` 上沿轨道环连续部署 $M = 2$ 或 $M = 3$ 个 MoE 子网，甚至在小层数配置下全层环形部署）：

- 在 `satlab/models/adapters/qwen3_moe.py` 中新增 `Qwen3MoeGatewayJoinStage`（或令 `Qwen3MoeRouterStage` 支持前置本地层区间 `[begin, split_layer)`）：
  - 当该节点收到上一层发来的 `moe_residual` 与各专家的 `moe_result` 时，先完成上一层的加权残差合并 $\mathbf{x} = \mathbf{h}_{\ell-1} + \sum \alpha_i \mathbf{y}_i$ 并回传 `moe_ack`；
  - 紧接着依次执行本节点负责的前置稠密/本地 MoE 层（若有），并在本节点的末尾拆分层 $\ell$ 上执行自注意力（带板上 KV（Key-Value，键值）缓存）与门控打分，继续向本子网的激活专家星并行发送 `moe_dispatch`、向下一子网网关发送 `moe_residual`！
- 当 $M=1$ 时完全退化为现有的 `gateway + expert + join` 路径，100% 兼容已有九星配置与全部离线测试。

---

## 6. 新增大规模星座评估工具（复现论文 1056 星实验）

新增 `satellite-inference-main/tools/eval_spacemoe_constellation.py`（纯 Python 标准库 + NumPy/PyTorch 可选，无需 Docker 权限），直接调用 `satlab/simulation/` 与 `satlab/planning/strategies/spacemoe.py`：

1. 支持一键运行论文第 VII 节默认场景（$33 \times 32 = 1056$ 星，$F = 13$，$H = 550\text{ km}$，倾角 $87^\circ$，$N_T = 200$ 时间槽，$\dot{\theta}_\delta = 0.12\text{ rad/s}$，$P^{\text{sw}} = 0.95$，$L = 32, I = 8, K = 2$，算力 $7.28\text{ GFLOPS}$（Giga Floating-Point Operations Per Second，每秒十亿次浮点运算））；
2. 同时输出 `RandPlace`、`RandIntra`、`RandIntra-CG`、`SpaceMoE` 四种方案的：
   - 逐层时延均值与方差（对应论文图 6a）；
   - E2E（End-to-End，端到端）单 token 生成总时延对比（对应论文图 6b 与表 II）；
   - 代理目标 $\sum_\ell \bar{\tau}_{\text{c}}(\mathbf{X}_\ell)$ 与跨 200 时间槽蒙特卡洛真实采样期望时延 $\mathbb{E}_{\mathcal{G}, \hat{\mathcal{S}}}[\sum_\ell \tau_\ell^{(n)}(\mathbf{X}_\ell)]$ 的近似误差核验；
   - 四维网络参数扫描（轨道高度 $H$、星座规模 $T/P/F$、空间天气存活率 $P^{\text{sw}}$、可容忍 LoS 角速率门限 $\dot{\theta}_\delta$，对应论文图 7a–7d），导出结构化 JSON 与 CSV（Comma-Separated Values，逗号分隔值）供绘图或报告引用。
