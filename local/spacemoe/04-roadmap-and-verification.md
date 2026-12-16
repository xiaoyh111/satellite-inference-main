# 04 — SpaceMoE 完整落地路线详解（总体目标、四阶段方案与验证体系）

**文档生成日期**：2026-12-08 21时 ｜ **最后一次修改日期**：2026-12-09 17时

本文对在 `satellite-inference-main` 项目中实现 SpaceMoE 算法（*SpaceMoE: Realizing Distributed Mixture-of-Experts Inference over Space Networks*，arXiv:2605.00515v2）的**总体目标、明确边界、四个实施阶段的详细目标与具体技术方案、数据流闭环及四层验证矩阵**做出完整书面说明，作为后续编码、测试与验收的执行基准。

---

## 1. 总体目标与明确范围边界

### 1.1 要解决的核心问题

当前项目已具备稠密流水线并行（7 星 `Qwen3-0.6B`）与单层手工 MoE（Mixture of Experts，混合专家）EP（Expert Parallelism，专家并行）（9 星 `Huihui-MoE-1B-A0.6B-SFT`，仅拆第 14 层，Top-1 路由，人工固定卫星编号），距离完整复现并实证 SpaceMoE 论文算法还存在四处核心断层：

1. **星座拓扑与空间物理断链机制缺失**：缺乏极轨 LEO（Low Earth Orbit，低地球轨道）圆柱网格（含反向旋转轨道接缝 Seam）生成器，也缺乏窄波束激光 ISL（Inter-Satellite Link，星间链路）的视距角速率失锁门限与空间天气随机断链模型；
2. **MoE 自动放置与消融基线缺失**：现有配置对 MoE 仅支持 `manual`/`balanced`，没有“环向分层子网切分 + 子网几何中心网关定位 + 定理 1（激活概率降序对齐期望路径时延升序）最优专家映射”求解器，也没有论文的 `RandPlace`、`RandIntra`、`RandIntra-CG` 三组消融对照基线；
3. **模型与容器规模受限**：现有 28 层 Top-1 模型无法体现单 token 同时激活 $K=2$ 条并行专家支路的同步汇聚瓶颈（$\max_{i \in \hat{\mathcal{S}}} \hat{\tau}_{\ell, i}$），且此前要求“每颗卫星都必须加载 GPU（Graphics Processing Unit，图形处理器）推理进程”，无法在单张 8 GB VRAM（Video Random Access Memory，显存）显卡上构建候选卫星数大于专家数的多跳圆柱星座；
4. **运行时仅支持单层拆分**：现有运行时全模型只允许拆分 1 个 MoE 层，尚未支持论文图 5 中“多个 MoE 子网沿轨道环首尾相连、下一子网网关直接汇聚上一子网专家结果并继续分发本子网专家”的环形闭环架构。

### 1.2 总体交付目标

在不破坏既有 7 星稠密流水线和 9 星单层 EP 任何功能与回归校验的前提下，采用**“一套纯 Python 核心算法层 + 真实容器与千星仿真双后端”**架构，交付以下三项完整能力：

1. **算法与网络层**：完整实现极轨圆柱网格星座、激光链路双物理断链模型、SpaceMoE 两级放置算法（环向子网切分 + 中心网关 + 定理 1 闭式排序映射）以及三组消融基线（`RandPlace`、`RandIntra`、`RandIntra-CG`）；
2. **真实 OpenSN 容器推理层**：接入轻量级 Top-2 少层数 MoE 模型（12 层 4 专家 `Isotonic/TinyMixtral-4x248M-MoE` 与 10 层 8 专家 `FlameF0X/TinyMoE-100m-2x8-ultrachat`）与**零显存纯中继卫星角色（`role: "relay"`）**，在本机单卡环境下支撑 **48–100 颗真实 Docker 容器卫星**组成的圆柱网格（10–20 颗活跃大模型卫星 + 38–80 颗纯中继卫星），支持单层拆分与多层环向连续子网拆分，实测 TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，单 token 生成时延）及合并等待时延收益；
3. **千星原尺寸评估层**：复用完全相同的拓扑与求解器代码，在纯 Python 离散时间槽评估器上秒级运行论文 $33 \times 32 = 1056$ 星、32 层 × 8 专家、Top-2、200 时间槽实验，复现消融阶梯与四维网络参数敏感性规律。

### 1.3 明确不做范围（已锁定边界）

- **不加入单星多专家扩展（论文第 VI-B 节，$N_E \ge 2$）**：严格聚焦论文主体“每颗活跃计算卫星仅承载 1 个网关模块或 1 个专家模块（二者互斥），其余空闲卫星作为纯网络层令牌中继（`relay`）”的标准设定；
- **不做 GPU 硬件资源异构**：受本机消费级显卡与 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 限制，所有活跃计算卫星继续统一通过 `gpu_mode: shared` 共享 GPU 0；计算与网络异构通过已落地的 CPU（Central Processing Unit，中央处理器）`cgroup`（Control Group，控制组）配额与 `tc`（Traffic Control，流量控制）链路带宽/时延实现；
- **不直接侵入修改 `third_party/opensn/` 上游源码**：所有容器挂载与资源控制继续通过 `deploy/opensn/instance_spec.py` 的 Go 覆盖钩子完成。

---

## 2. 四阶段完整落地路线详解（目标与技术方案）

整体实施按**由底向上、每阶段可独立运行单测并独立提交 Git** 的原则划分为四个阶段（Phase 1 → Phase 4）：

```text
Phase 1：极轨圆柱网格 + 空间物理断链 + SpaceMoE 核心求解器 + 1056 星离线评估器（纯 Python 层）
   │
   ▼
Phase 2：Mixtral Top-2 少层数模型适配 + 真实激活概率校准 + role="relay" 零显存中继星 + OpenSN 单子网实跑
   │
   ▼
Phase 3：gateway_join 复合网关角色 + 多层环向连续子网闭环推理（如 48/64 星圆柱星座 × 3~4 个环向子网）
   │
   ▼
Phase 4：四层自动化验证（数学穷举 + 数值等价 + 容器实测 + 旧版回归）+ 正式项目文档 docs/121011-spacemoe-changes.md
```

---

### 阶段一（Phase 1）：空间动态圆柱网格与 SpaceMoE 核心规划求解器

#### 1）阶段目标
在不启动任何 Docker 容器的纯 Python 环境中，精确实现论文第 II、IV、V 节的星座几何与动力学、激光链路时变可行性判定、SpaceMoE 两级放置算法及三组消融基线，通过数学穷举校验定理 1 的全局最优性，并跑通 $33 \times 32 = 1056$ 星 × 200 时间槽的论文规模消融与参数扫描评估。

#### 2）具体技术方案

1. **极轨 / Walker 圆柱网格轨道与候选边生成**（扩展 `satlab/simulation/orbits.py` 与 `satlab/simulation/topology.py`）：
   - 在 `constellation.yaml` 中支持参数化配置块 `constellation_grid`：指定轨道面数 $N_x$（`planes`）、每轨卫星数 $N_y$（`sats_per_plane`）、相位因子 $F$（`phasing`）、轨道高度 $H$（`altitude_km`）、极轨倾角 $i$（`inclination_deg`，如 $87^\circ$）、RAAN（Right Ascension of the Ascending Node，升交点赤经）跨度（`raan_span_deg`，极轨 Walker-Star 取 $180^\circ$）及反向接缝开关 `seam: true`。
   - 建立二维网格坐标 $(x, y) \in \{0, \dots, N_x-1\} \times \{0, \dots, N_y-1\}$ 与项目 1-based 卫星 ID（Identifier，标识符）的固定双射：
     $$\text{sid}(x, y) = x \cdot N_y + y + 1, \qquad (x, y) = \big((\text{sid}-1) \mathbin{//} N_y,\ (\text{sid}-1) \bmod N_y\big).$$
   - 按公式 $\Omega_x = \frac{\text{raan\_span\_deg}}{N_x} x$、$u_{x,y}(0) = \left(\frac{360^\circ}{N_y} y + \frac{360^\circ F}{N_x N_y} x\right) \bmod 360^\circ$ 自动生成全部 $N_x N_y$ 颗卫星的圆轨道四要素。
   - 新增 `topology: cylindrical_grid`：同轨方向按 $(x, y) \leftrightarrow (x, (y+1) \bmod N_y)$ 首尾成环；跨轨方向按 $(x, y) \leftrightarrow (x+1, y)$（$0 \le x \le N_x-2$）相连，当 `seam: true` 时在 $x=0$ 与 $x=N_x-1$ 的反向旋转接缝处不建跨轨边，严格构成圆柱网格。

2. **激光 ISL 双物理断链门限（PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）角速率 + 空间天气存活）**（扩展 `orbits.py` 与 `topology.py`）：
   - **圆轨道速度矢量**：在 `orbits.py` 新增 `state_vector(elements, t)`，在 ECI（Earth-Centered Inertial，地心惯性坐标系）下同时返回位置 $\mathbf{r}(t)$（km）与速度 $\mathbf{v}(t)$（km/s）。
   - **PAT 与 LoS（Line-of-Sight，视距）角速率过滤**：对候选邻边 $(u, v)$，由相对位置 $\mathbf{d} = \mathbf{r}_v - \mathbf{r}_u$ 与相对速度 $\dot{\mathbf{d}} = \mathbf{v}_v - \mathbf{v}_u$ 计算视距旋转角速率 $\dot{\theta}_{u,v}(t) = \|\mathbf{d} \times \dot{\mathbf{d}}\| / \|\mathbf{d}\|^2$（rad/s）。若 `network.yaml` 配置了 `max_los_angular_rate_rad_s`（论文默认 `0.12`），当卫星经过南北极交叉区导致 $\dot{\theta}_{u,v}(t) > \dot{\theta}_\delta$ 时自动判定链路失锁断开。
   - **确定性可复现的空间天气随机断链**：若配置了 `space_weather_survival_prob`（$P^{\text{sw}} \in (0, 1]$，论文默认 `0.95`）与 `space_weather_seed`（默认 `2026`），对三元组 `(seed, t_s, a, b)` 计算 `blake2b` 64 位哈希并映射为 $[0, 1)$ 均匀分布随机数，小于 $P^{\text{sw}}$ 则链路存活。**采用确定性哈希而非全局随机数状态的核心原因**是确保 `satctl plan` 与后续 `satctl replay --planned` 两次生成的 `topology-trace.jsonl` 具有逐字节相同的 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）指纹。
   - **零侵入向下兼容与外部 STK（Systems Tool Kit，系统工具包）拓扑无缝对接**：当上述两个新字段缺省时，`from_positions()` 完全走原有的地球遮挡 + 距离门限逻辑，既有 7 星与 9 星轨迹哈希一字不变；同时继续完整保留 `trace.py` 既有的 `orbit_source`（`positions` 与 `link_trace`）外部轨迹入口，后续若从 STK 导出高精度摄动与激光链路预算报表，经简单格式转换即可零核心代码改动直接输入本求解器与 OpenSN 容器平台（详见 [`06-python-vs-stk-topology.md`](06-python-vs-stk-topology.md)）。

3. **SpaceMoE 双层放置与三组消融基线求解器**（新增 `satlab/planning/strategies/spacemoe.py`）：
   - **层间环向子网切分（公式 17）**：给定待拆分的 $M$ 个 MoE 子网（全层拆分时 $M = L$），令轨向跨度 $y_\Delta = \lfloor N_y / M \rfloor$，将圆柱网格沿 $y$ 轴切分为 $M$ 个互不相交的环对齐子网 $\mathcal{V}_\ell = \{(x, y) \mid 0 \le x < N_x,\ (\ell-1)y_\Delta \le y < \ell y_\Delta\}$（$\ell = 1, \dots, M$），使第 $M$ 子网在轨向天然紧邻第 $1$ 子网。
   - **子网中心网关定位（公式 18）**：在圆柱网格下直接取几何中心 $\phi_\ell^\star = (\lfloor N_x/2 \rfloor,\ (\ell-1)y_\Delta + \lfloor (y_\Delta - 1)/2 \rfloor)$；若输入为无网格坐标的一般自定义图（如现有 9 星局部网格），则自动退化为令子网内期望最短路距离之和最小的图中心节点 $\arg\min_{g \in \mathcal{V}_\ell} \sum_{s \in \mathcal{V}_\ell} \bar{D}_{g, s}$。
   - **候选星期望路径时延计算（公式 21–27）**：对规划窗口内各时间槽拓扑图 $\mathcal{G}(n)$（权重 $\alpha_n = \Delta t_n / T_{\text{window}}$），仅以各活跃网关 $\phi_\ell^\star$（及汇聚节点 $j_\ell$）为源运行单源 Dijkstra 算法（复杂度 $\mathcal{O}(M \cdot |\mathcal{E}| \log |\mathcal{V}|)$，避免全源 $|\mathcal{V}|^2$ 开销），求得每颗候选星 $s \in \mathcal{V}_\ell^{\text{ex}} = \mathcal{V}_\ell \setminus \{\phi_\ell^\star\}$ 的时间加权期望路由时延 $\bar{T}_{\ell, s}^{\text{rou}} = \sum_n \alpha_n [D_{\phi_\ell^\star, s}(n) + D_{s, j_\ell}(n) + 2 T^{\text{tx}}]$（不可达槽位按 `outage_penalty_ms` 计罚），再叠加上该星的单专家计算耗时 $T_{\ell, s}^{\text{cmp}}$，得到 $\bar{\tau}_{\ell, s}$。
   - **定理 1 双向排序映射（公式 42）**：将第 $\ell$ 层的 $I$ 个专家按激活概率 $P_{\ell, i}$ 稳定降序排列得 $\pi_{\text{ex}}$，将 $V_\ell^e$ 颗候选星按期望路径时延 $\bar{\tau}_{\ell, s}$ 稳定升序排列得 $\pi_{\text{sat}}$，令专家 $\pi_{\text{ex}}[r]$ 部署到卫星 $\pi_{\text{sat}}[r]$（$r = 0, \dots, I-1$）；所有未被选中的剩余卫星统一赋予 `role: "relay"`。
   - **三组论文消融基线同源实现**：在同一模块内通过 `strategy` 参数支持 `spacemoe`、`rand_intra_cg`（子网切分 + 中心网关 + 子网内专家随机）、`rand_intra`（子网切分 + 子网内网关与专家全随机）、`rand_place`（全星座无子网随机分配），由 `placement_seed` 控制确定性伪随机种子。
   - **$\mathcal{O}(I K)$ DP（Dynamic Programming，动态规划）精确代理层时延评估**：利用递推式 $E[m][k] = E[m-1][k] + \tilde{\omega}_m E[m-1][k-1]$ 精确计算 PPSWOR（Probability Proportional to Size Without Replacement，按大小成比例无放回抽样）模型下的 $K$ 阶初等对称多项式比值 $\Pr(R_{\mathbf{X}} < s) = E[s-1][K] / E[I][K]$，代入论文引理 1（公式 37）直接输出任意放置矩阵的理论代理层时延 $\bar{\tau}_{\text{c}}(\mathbf{X})$。

4. **千星原尺寸离线评估 CLI（Command-Line Interface，命令行界面）工具**（新增 `tools/eval_spacemoe_constellation.py`）：
   - 直接调用上述星座轨迹与 `spacemoe.py` 求解器，支持论文默认 $33 \times 32 = 1056$ 星（$F=13, H=550\text{ km}, i=87^\circ$）、32 层 × 8 专家、Top-2、200 时间槽配置；
   - 输出四组策略的逐层时延均值/方差、E2E（End-to-End，端到端）单 token 生成总时延对比，以及高度 $H$、星座规模 $T/P/F$、空间天气存活率 $P^{\text{sw}}$、角速率上限 $\dot{\theta}_\delta$ 四组扫描结果的 JSON（JavaScript Object Notation，JavaScript 对象表示法）/ CSV（Comma-Separated Values，逗号分隔值）报告。

#### 3）阶段一涉及文件与交付验收
- **修改**：`satlab/simulation/orbits.py`、`satlab/simulation/topology.py`
- **新增**：`satlab/planning/strategies/spacemoe.py`、`tools/eval_spacemoe_constellation.py`、`tests/spacemoe/check_spacemoe_math.py`、`tests/spacemoe/check_cylindrical_topology.py`
- **验收标准**：① 对 $I \le 6, K \in \{1,2,3\}$ 穷举全部 $I!$ 排列，验证定理 1 给出的 $\bar{\tau}_{\text{c}}(\mathbf{X}^\star)$ 严格等于全局最小值；② 校验圆柱网格无跨接缝边、极区出现角速率断链且重复运行轨迹哈希 100% 一致；③ 1056 星评估在数秒内完成，严格复现 `RandPlace > RandIntra > RandIntra-CG > SpaceMoE` 时延递减阶梯，且随星座规模增大仅 `SpaceMoE` 时延下降而随机基线时延上升。

---

### 阶段二（Phase 2）：轻量 Top-2 模型适配、零显存纯中继星与真实容器单子网闭环

#### 1）阶段目标
将轻量级少层数 Top-2 MoE 模型与阶段一的 SpaceMoE 求解器正式接入 `satctl plan / up / run / verify` 全链路，并通过引入零显存纯中继角色 `role: "relay"` 与大规模容器路由并发优化，在本机单张 8 GB 显卡上跑通 **48–64 星真实 OpenSN 圆柱网格容器星座**的端到端推理与消融对比。

#### 2）具体技术方案

1. **新增 `MixtralForCausalLM` 角色化模型适配器**（新增 `satlab/models/adapters/mixtral.py`，更新 `satlab/models/registry.py`）：
   - 标准 Mixtral 层结构由 RoPE（Rotary Position Embedding，旋转位置编码）自注意力、两个 RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）、线性门控 `block_sparse_moe.gate`（`Softmax` 后取 `Top-K` 并对选中权重重归一化 $\alpha_i = g_i / \sum_{j \in \hat{\mathcal{S}}} g_j$，与论文公式 11、15 完全一致）及 $I$ 个独立 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）FFN（Feed-Forward Network，前馈网络）专家 `block_sparse_moe.experts.{0..I-1}` 组成。
   - 对齐现有 `qwen3_moe.py` 的切片加载方式，实现 `MixtralStage`（连续本地层）、`MixtralRouterStage`（仅加载拆分层注意力 + 归一化 + 门控）、`MixtralExpertStage`（仅加载单个专家的 `w1/w2/w3` 权重）和 `MixtralJoinStage`（接收加权合并结果并执行后续层），支持 BF16（Brain Floating Point 16，16 位脑浮点数）按张量键直读 `safetensors`，不产生冗余显存峰值。
   - 对 `sliding_window` 做精确兼容校验：当 `sliding_window is None`（如 **12 层 4 专家 Top-2 的 `Isotonic/TinyMixtral-4x248M-MoE`**）或 `sliding_window >= cfg["max_context"]`（如 **10 层 8 专家 Top-2 的 `FlameF0X/TinyMoE-100m-2x8-ultrachat`**，其窗口 1024 大于实验上下文 512，数学上等价于全注意力）时正常放行。

2. **真实模型专家激活概率离线校准工具**（新增 `tools/profile_moe_activations.py`）：
   - 在 WSL 单进程内加载目标检查点（支持 `mixtral` 与 `qwen3_moe`），对校准请求集运行前向推理，钩取每一层门控的 Top-$K$ 选中下标，统计各专家激活次数与经验边缘激活概率 $P_{\ell, i} = \Pr(i \in \hat{\mathcal{S}}_\ell)$（支持区分 `all` / `prefill` / `decode` 阶段），导出标准 JSON 校准文件。
   - 在 YAML（YAML Ain't Markup Language，YAML 配置标记语言）实验配置中支持 `moe.activation_profile: path/to/activation-profile.json`（或内联 `moe.activation_probs`），由 `spacemoe` 规划器自动读取并驱动定理 1 排序。

3. **零显存纯中继角色 `role: "relay"` 全栈打通**（打通单机运行 48–100 颗真实容器卫星的关键设计）：
   - **配置与规划层**（`satlab/config.py`、`satlab/planning/planner.py`、`satlab/planning/plan.py`）：放开 MoE 对 `spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place` 四种策略的准入；仅活跃计算卫星（`pipeline`、`gateway`、`expert`、`join`）需要分配 GPU 选择器并写入 `stages` / `expert_stages`，其余未承载模型权重的卫星在 `roles` 中标记为 `"relay"`。
   - **容器创建与 Go 钩子层**（`satlab/resources/devices.py`、`satlab/resources/limits.py`、`deploy/opensn/instance_spec.py`）：在 `satellite.json` 中允许 `relay` 星的 GPU 字段为空字符串 `""`；修改 `instance_spec.py` 中的 `GO_HOOK`，仅当 `gpu != ""` 时才为容器挂载 `/dev/dxg`（WSL）或 `DeviceRequests`（原生 Linux）；`relay` 容器默认采用轻量资源配额（如 `nano_cpu: "200M"`, `memory_byte: "128M"`, `cpuset: "unpinned"`），每颗纯中继星占 **0 MB 显存**、仅占约 **20–25 MB 宿主 RAM（Random Access Memory，随机存取存储器）**。
   - **进程编排层**（`satlab/orchestration/deployment.py`）：`start_workers()` 与就绪探针跳过 `role == "relay"` 的卫星，不在其内部启动 Python / PyTorch / CUDA（Compute Unified Device Architecture，统一计算设备架构）进程；OpenSN 照常为其创建虚拟链路 `veth`、开启内核态 `net.ipv4.ip_forward=1` 并应用 `tc` 的 `netem`（Network Emulator，网络仿真器）与 `tbf`（Token Bucket Filter，令牌桶过滤器）时延/带宽规则，使其天然成为论文第 IV-A 节所述的“不解包网络层令牌中继（Token Relay）”。
   - **离线核验层**（`satlab/observability/verify.py`）：仅对活跃计算卫星核对 `ready`、`forward`、`moe_route`、`moe_combine`、`expert_forward` 事件与 `cgroup` 资源；对包含全部 `relay` 星在内的整网拓扑照常逐帧核对 `network-events.jsonl` 与 `topology-trace.jsonl` 的一致性。

4. **大规模容器网络地址与并发路由刷新优化**（修改 `satlab/inference/transport.py`、`satlab/simulation/opensn_controller.py`、`satlab/simulation/routing_policy.py`）：
   - 将节点虚拟环回总线地址从 `f"10.251.0.{n}"` 升级为 `f"10.251.{n // 256}.{n % 256}"`，消除 254 颗卫星的 IPv4（Internet Protocol version 4，第四版网际协议）末段溢出限制（扩展至 65,534 星）；
   - 将 `routing_policy.install_routes()` 中对各容器逐个串行调用的 `docker exec -i <name> ip -batch -` 改造为 `ThreadPoolExecutor` 并发批量写入 Linux FIB（Forwarding Information Base，转发信息库），使 64–100 颗真实容器在每 5 秒动态拓扑切换时的全网路由更新耗时从 2–3 秒缩短至 **0.3–0.5 秒**。

#### 3）阶段二涉及文件与交付验收
- **修改**：`satlab/config.py`、`satlab/planning/planner.py`、`satlab/planning/plan.py`、`satlab/models/registry.py`、`satlab/resources/devices.py`、`satlab/resources/limits.py`、`deploy/opensn/instance_spec.py`（需同步执行 `satlab.ps1 rebuild-opensn` 重编 `NodeDaemon`）、`satlab/orchestration/deployment.py`、`satlab/inference/transport.py`、`satlab/simulation/opensn_controller.py`、`satlab/simulation/routing_policy.py`、`satlab/observability/verify.py`
- **新增**：`satlab/models/adapters/mixtral.py`、`tools/profile_moe_activations.py`、`tests/spacemoe/check_mixtral_equivalence.py`、`tests/spacemoe/check_spacemoe_plan_verify.py`、`examples/local-rtx4060-spacemoe-1subnet/`
- **验收标准**：① `TinyMixtral-4x248M-MoE`（Top-2）单层本地执行与 `Router + 4 Experts + Join` 拆分执行的最大绝对误差在 BF16 容差内（且端到端贪心解码 token 序列 100% 一致）；② 在真实 OpenSN 圆柱网格容器（含 `relay` 中继星）中跑通 `spacemoe`、`rand_intra_cg`、`rand_place` 对照实验，`satctl verify` 全部通过，且 `spacemoe` 稳态 TPOT 与 `moe_combine.wait_ms` 显著低于随机基线。

---

### 阶段三（Phase 3）：多层环向连续子网闭环拆分运行时（`gateway_join` 复合角色）

#### 1）阶段目标
利用 12 层 `TinyMixtral-4x248M-MoE`（或 10 层 `TinyMoE-100m-2x8-ultrachat`）层数少的显著优势，解除当前 `worker.py` 全模型只能拆 1 个 MoE 层的限制，在真实 OpenSN 容器网络中完整实现论文图 3 与图 5 的**多层环向连续子网闭环推理架构**：沿轨道运行方向依次部署 $M \ge 2$ 个 MoE 子网，每个子网的中心网关既负责汇聚上一子网激活专家的 Top-2 输出，又负责执行本子网层的带 KV（Key-Value，键值）缓存自注意力与门控并向本子网专家扇出，末子网输出沿轨道环直接回传首子网。

#### 2）具体技术方案

1. **多子网配置模型与角色泛化**（扩展 `satlab/config.py` 与 `satlab/planning/plan.py`）：
   - 在保持单层 `moe: {layer, gateway, experts, join}` 语法 100% 兼容的基础上，支持多子网列表语法 `moe.subnets`（或由 `partition.strategy: spacemoe` + `moe.split_layers: [3, 6, 9, 12]` 自动求解生成）：
     - 以 12 层 `TinyMixtral-4x248M-MoE` 部署在 **$8 \times 6 = 48$ 星（或 $8 \times 8 = 64$ 星）极轨圆柱网格**为例：
       - 沿轨向均匀切分为 **$M = 4$ 个环向子网**（$\mathcal{V}_1, \mathcal{V}_2, \mathcal{V}_3, \mathcal{V}_4$，每个子网含 $8 \times 2 = 16$ 颗候选卫星）；
       - 每个子网承载连续 3 层（子网 1 管 L1–L3 并拆 L3 专家；子网 2 管 L4–L6 并拆 L6 专家；子网 3 管 L7–L9 并拆 L9 专家；子网 4 管 L10–L12 并拆 L12 专家 + 末层输出头）；
       - 每个子网由 SpaceMoE 选出 **1 颗中心网关星 + 4 颗最低期望路径时延的专家星 = 5 颗活跃星**，$4$ 个子网共 **$20$ 颗活跃大模型卫星**（若划分为 $M = 3$ 个子网、每子网 4 层，则仅需 **$3 \times 5 = 15$ 颗活跃大模型卫星**！），其余 **33–44 颗卫星全部作为 `relay` 零显存纯中继星**！

2. **复合网关阶段类（`MixtralGatewayJoinStage` / `Qwen3MoeGatewayJoinStage`）**：
   - 泛化网关阶段使其支持负责半开层区间 `[begin, end)`（其中末尾层 `end - 1` 为本子网拆分的 MoE 层，前置层 `[begin, end - 1)` 为本网关本地连续层；当 `end - begin == 1` 时即为论文纯单层网关！）：
     1. 若该网关同时是上一拆分子网的汇聚点（`is_join=True`），先接收上一子网合并后的张量 $\mathbf{x} = \mathbf{h}_{\text{prev}} + \sum_{i \in \hat{\mathcal{S}}_{\text{prev}}} \alpha_i \mathbf{y}_i$（若同时为末层出口且已完成全部层，则在此直接通过 `norm + lm_head` 采样出新 token ID 回传入口星 S1！）；
     2. 依次运行本网关的前置本地层 `[begin, end - 1)`（维护对应层的板上 KV 缓存）；
     3. 在拆分层 `end - 1` 执行自注意力（更新该层 KV 缓存）与门控 Top-$K$ 打分，产出残差 $\mathbf{h}$、归一化输入 $\mathbf{z}$ 以及选中的专家下标与重归一化权重 $(\text{indices}, \text{scores})$。

3. **无死锁异步环形数据流状态机**（扩展 `satlab/inference/worker.py`）：
   - 在多子网成环（特别是末子网专家与网关直接回指首子网网关，即 $\phi_M^\star \to s \to \phi_1^\star$）时，必须消除同步阻塞死锁：
     - 每个 `gateway_join` 节点为上游子网维护独立的 `pending[(req_id, step_seq, upstream_layer)]` 汇聚缓冲区，并在收到齐备的 `moe_residual` + Top-$K$ `moe_result` 完成合并后**立即异步回发 `moe_ack` 给上游网关**，然后再启动本子网前向与下游分发（不持锁跨跳等待下游 `ack`）；
     - TCP（Transmission Control Protocol，传输控制协议）连接拓扑严格按子网有向无环分步建立：网关 $\phi_\ell$ 建立到本子网 $I$ 颗专家星及下一汇聚网关 $\phi_{\ell+1}$ 的长连接，本子网专家星只建立到 $\phi_{\ell+1}$ 的长连接；`release` 释放帧沿子网环单向扇出清理各节点 KV 缓存并在回到首节点时终止，杜绝环路风暴。

#### 3）阶段三涉及文件与交付验收
- **修改**：`satlab/config.py`、`satlab/planning/plan.py`、`satlab/planning/strategies/spacemoe.py`、`satlab/models/adapters/mixtral.py`、`satlab/models/adapters/qwen3_moe.py`、`satlab/models/registry.py`、`satlab/inference/worker.py`、`satlab/observability/events.py`、`satlab/observability/verify.py`
- **新增**：`tests/spacemoe/check_multilayer_equivalence.py`、`examples/local-rtx4060-spacemoe-ring/`
- **验收标准**：① 多子网环向连续拆分与单进程完整 12 层 `TinyMixtral-4x248M-MoE` 逐 token 解码序列 100% 一致；② 在 48 星（3 子网：15 活跃星 + 33 中继星）真实 OpenSN 极轨圆柱网格动态断链实验中稳定无 OOM（Out Of Memory，内存/显存溢出）、无死锁跑完全程，`verify` 校验逐层 `moe_route` / `moe_combine` / `expert_forward` 计数全部吻合，且 `SpaceMoE` 实测端到端 TPOT 明显优于 `RandIntra-CG`、`RandIntra` 与 `RandPlace`。

---

### 阶段四（Phase 4）：全量回归验证与正式项目文档归档

#### 1）阶段目标
完成跨四层验证矩阵的全部离线测试与 WSL 端到端实跑数据采集，确保所有历史示例零回归，并按仓库强制规范在 `satellite-inference-main/docs/` 下沉淀正式修改说明文档。

#### 2）具体技术方案
1. **执行全量兼容回归**：
   - 原封不动运行既有 7 星稠密示例（`examples/local-rtx4060-qwen3-7sat/experiment.yaml`）与既有 9 星单层 MoE 示例（`T1-12`、`T2-12`、`experiment-hetero.yaml`）的 `satctl plan` 及历史运行归档 `satctl verify`，确认 100% 向下兼容。
2. **编写项目正式文档与快捷脚本**（遵循仓库根目录 [`AGENTS.md`](../../AGENTS.md) 第 1–2 节强制规范）：
   - 在 `satellite-inference-main/scripts/satlab.ps1` 中补充 SpaceMoE 模型下载、激活校准、千星评估与容器对照实验的快捷子命令；
   - 新增正式修改说明文档 `satellite-inference-main/docs/121011-spacemoe-changes.md`（完整涵盖：目标与不做范围、架构与配置语法变化、逐文件改动清单、千星仿真结果表与 48 星 OpenSN 容器实测指标表、兼容回归记录、一键复现命令与对应 Git 提交号）；
   - 同步更新 `satellite-inference-main/docs/113010-configuration.md`、`satellite-inference-main/docs/113010-partitioning.md` 与 `satellite-inference-main/README.md`。

---

## 3. 四层验证与实验验收总表

| 验证层级 | 实验编号 | 场景与规模设定 | 对照组 | 核心通过与观测指标 |
| --- | --- | --- | --- | --- |
| **L1 离线单测** | `U1` 定理与代理时延 | $I \in \{3, 4, 6\}$, $K \in \{1, 2, 3\}$, 异构激活权重与路径时延 | `SpaceMoE` vs $I!$ 全排列穷举 | 定理 1 所得 $\bar{\tau}_{\text{c}}(\mathbf{X}^\star)$ 与全排列全局最小值浮点误差 $< 10^{-12}$ |
| **L1 离线单测** | `U2` 圆柱拓扑动力学 | $8 \times 6$ 与 $33 \times 32$ 极轨圆柱网格，$\dot{\theta}_\delta = 0.12\text{ rad/s}, P^{\text{sw}} = 0.95$ | 重复生成两次轨迹 | 无跨接缝边；南北极区跨轨边因角速率超限自动断开；两次轨迹 SHA-256 完全一致 |
| **L2 千星仿真** | `S1–S4` 论文实验复现 | $33 \times 32 = 1056$ 星（$F=13, H=550\text{ km}, i=87^\circ$），32 层 × 8 专家，Top-2，200 时间槽 | `RandPlace` / `RandIntra` / `RandIntra-CG` / `SpaceMoE` | 完整复现四级消融时延阶梯，以及高度、星座规模（规模增大时仅 `SpaceMoE` 时延下降）、空间天气存活率、角速率阈值四条趋势曲线 |
| **L3 容器实跑** | `R1` 单子网圆柱星座 | $6 \times 4 = 24$ 星圆柱网格（8 活跃星 + 16 中继星），`TinyMixtral-4x248M`（12 层 4 专家 Top-2）拆单层 | `RandPlace` / `RandIntra-CG` / `SpaceMoE` | `satctl verify` 通过；与单进程全模型逐 token 完全一致；实测稳态 TPOT 与 `moe_combine.wait_ms` 显著下降 |
| **L3 容器实跑** | `R2` 多子网环向闭环 | $8 \times 6 = 48$ 星极轨圆柱网格（3 个环向子网：15 活跃星 + 33 中继星），`TinyMixtral-4x248M` 连续环向拆分 | `RandPlace` / `RandIntra` / `RandIntra-CG` / `SpaceMoE` | 显存安全无 OOM；极区动态断链下无死锁、逐 token 精确一致；完整验证“环向分层 + 中心网关 + 激活感知专家排序”三重叠加增益 |
| **L4 兼容回归** | `Reg1 / Reg2` | 旧 7 星 `Qwen3-0.6B` 与旧 9 星 `Huihui-MoE`（T1/T2/Hetero） | 原配置零修改 | `plan` 与历史运行目录 `verify` 100% 通过 |

---

## 4. 分步 Git 提交规划

按照全局 Git 工作流规则（一次提交只做一件事、中文提交信息说明“改了什么、为什么”），代码实施阶段预计按以下原子提交推进：

1. `feat: 支持极轨圆柱网格星座、激光视距角速率与空间天气确定性断链模型`（Phase 1a）
2. `feat: 实现 SpaceMoE 双层放置求解器、三组消融基线与千星离线评估工具`（Phase 1b）
3. `feat: 新增 Mixtral 角色化 MoE 适配器与专家激活概率校准工具`（Phase 2a）
4. `feat: 支持零显存 relay 纯中继卫星角色、大规模节点地址扩展与并发路由下发`（Phase 2b）
5. `feat: 实现 gateway_join 复合角色与多层环向连续子网闭环推理`（Phase 3）
6. `docs: 新增 SpaceMoE 改造正式说明文档、示例配置与实测结果记录`（Phase 4）
