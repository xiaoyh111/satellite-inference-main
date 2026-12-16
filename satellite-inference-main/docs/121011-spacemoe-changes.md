# SpaceMoE 分布式混合专家放置与大规模星座推理改造说明

**文档生成日期**：2026-12-10 11时 ｜ **最后一次修改日期**：2026-12-16 21时

本文档记录在既有七星稠密流水线与九星单层 MoE（Mixture of Experts，混合专家）EP（Expert Parallelism，专家并行）基线之上，完整实现论文 ***SpaceMoE: Realizing Distributed Mixture-of-Experts Inference over Space Networks***（arXiv:2605.00515v2）核心放置算法、极轨圆柱网格空间链路物理模型、`MixtralForCausalLM` Top-2 角色化适配器、零 VRAM（Video Random Access Memory，显存）纯中继卫星角色（`role: "relay"`）、48 星真实容器对照实验矩阵及 1056 星离线参数扫描工具的全部工程改动与实测结果。

- **改造前基线提交**：`52f8e72`（仓库级约定与九星异构资源核验基线）
- **核心实现提交序列**：`730f5f8`、`e0fa1eb`、`0d06477`、`c88d162`、`1c1c102`、`83ed13e`、`ad5fd2e`、`9ab3632`、`bbd91a4`；**48 星 `550 km` 区域轨道对齐提交**：`4b5150d`（由初版 `8×6, H=1200 km, raan_span_deg=360°` 调整为与原论文同高度的 `6×8, H=550 km, i=87.0°, raan_span_deg=90°` 并补充全周期零地球遮挡校验）
- **关联实验详细记录与分析**：[SpaceMoE 实验记录与深度分析](121011-spacemoe-test-record.md)
- **后续演进（连续多拆分层、并发刷新与路线 4 全层拆分）**：[实验总览（精简版）](121621-spacemoe-multilayer-route4-summary.md) · [多拆分层与路线 4 改造说明](121621-spacemoe-multilayer-route4-changes.md) · [多拆分层与路线 4 详细实验记录](121621-spacemoe-multilayer-route4-test-record.md)
- **关联原理与方案调研目录**：仓库上层 [`local/spacemoe/`](../../local/spacemoe/README.md)

---

## 1. 目标与不做范围

### 1.1 改造前基线

在提交 `52f8e72` 之前，项目具备以下能力与局限：

1. **星座规模与网络拓扑受限**：`satellite_count` 硬上限为 `254`（受限于 `10.251.0.<id>/32` 单字节回环地址），仅支持单/双轨道环（`ring`、`ring_chord`）或手工列举的静态边集（如九星 3×3 局部网格），缺乏含反向旋转接缝（Counter-Rotating Seam）的全球极轨圆柱网格（Cylindrical Mesh）、激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）终端 LoS（Line-of-Sight，视距）角速率门限与空间天气随机断链模型；
2. **仅支持手工放置与 Top-1 路由模型**：九星示例仅适配 `Qwen3MoeForCausalLM`（`Huihui-MoE-1B-A0.6B-SFT`，28 层、3 专家、Top-1 路由），且 `moe.gateway`、`moe.experts`、`moe.join` 必须人工硬编码，未实现面向动态空间网络的层间/层内自动放置优化；
3. **所有卫星容器均需绑定 GPU（Graphics Processing Unit，图形处理器）与推理进程**：即使某颗卫星在星座中仅承担多跳路由转发，原架构仍为其挂载 GPU 设备并分配数吉字节宿主 RAM（Random Access Memory，随机存取存储器），无法在单张 8 GB 消费级显卡上运行数十颗卫星容器组成的真实空间网格；
4. **缺乏千星级复现实验入口**：无法直接复现 SpaceMoE 论文中的 1056 星（33×32）消融对照与四类空间网络参数扫描曲线。

### 1.2 本次改造目标

1. **空间星座几何与链路物理层（阶段 1a）**：
   - 将星座节点数上限从 `254` 提升至 `8192`，并将容器回环业务总线地址扩展为双字节编码 `10.251.<id // 256>.<id % 256>/32`；
   - 支持 `constellation_grid` 极轨 LEO（Low Earth Orbit，低地球轨道）/ MEO（Medium Earth Orbit，中地球轨道）Walker 圆柱星座与 `topology: cylindrical_grid`（每星 4 条激光 ISL（Inter-Satellite Link，星间链路），自动剔除首末反向轨道面接缝跨缝链路）；
   - 在三维 ECI（Earth-Centered Inertial，地心惯性坐标系）位置与速度矢量上精确计算两星相对角速率 $\dot{\theta}_{u,v}(t)$，支持 PAT 最大 LoS 角速率门限（`max_los_angular_rate_deg_s` / `max_los_angular_rate_rad_s`）与基于确定性哈希种子的空间天气伯努利存活模型（`space_weather_survival_prob`、`space_weather_seed`）。
2. **SpaceMoE 双层解耦放置求解器与千星评测器（阶段 1b）**：
   - 完整实现论文 PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）专家激活建模、初等对称多项式 $\mathcal{O}(IK)$ DP（Dynamic Programming，动态规划）代理时延计算、层间环形子网划分与子网中心网关（Central Gateway）选取、以及定理 1（Theorem 1）层内最优专家反序匹配闭式解；
   - 同口径实现论文全部三组消融基线：`rand_intra_cg`（RandIntra-CG）、`rand_intra`（RandIntra）与 `rand_place`（RandPlace）；
   - 提供 [`tools/eval_spacemoe_constellation.py`](../tools/eval_spacemoe_constellation.py)，支持 1056 星（33×32）全层链式蒙特卡洛（Monte-Carlo）E2E（End-to-End，端到端）单 token 时延评估与轨道高度、星座规模、空间天气存活率、LoS 角速率阈值四维参数扫描。
3. **`MixtralForCausalLM` Top-2 适配器与激活概率校准（阶段 2a）**：
   - 新增 [`satlab/models/adapters/mixtral.py`](../satlab/models/adapters/mixtral.py)，支持 `MixtralStage`、`MixtralRouterStage`、`MixtralJoinStage`、`MixtralExpertStage` 四类角色分片加载与 Top-$K$（$K \ge 2$）加权残差合并；
   - 新增 [`tools/profile_moe_activations.py`](../tools/profile_moe_activations.py)，在真实负载文本上采集各层专家边缘激活概率并导出 JSON（JavaScript Object Notation，JavaScript 对象表示法）校准文件；
   - 接入两款轻量级 Top-2 少层数模型：`Isotonic/TinyMixtral-4x248M-MoE`（12 层、4 专家、Top-2，BF16（Brain Floating Point 16，16 位脑浮点数）约 1.40 GB）与 `FlameF0X/TinyMoE-100m-2x8-ultrachat`（10 层、8 专家、Top-2，BF16 约 0.20 GB）。
4. **零显存 `role: "relay"` 纯中继容器与 48 星真实容器部署闭环（阶段 2b）**：
   - 引入第五种卫星角色 `relay`：通过 OpenSN Go 钩子跳过 `/dev/dxg` 与 NVIDIA 运行库挂载，不启动 Python 推理进程（**0 MiB GPU 显存占用**），并通过 `relay_limits` 将单星配额收敛至 `200M` CPU（Central Processing Unit，中央处理器）与 `128M` RAM；
   - 将 `plan_pipeline_spacemoe` 接入 `./satctl plan | up | run --strategy {spacemoe,rand_intra_cg,rand_intra,rand_place}`，自动完成活跃卫星选址、内核 IP（Internet Protocol，网际协议）FIB（Forwarding Information Base，转发表）并发批量下发、容器快速回收及 `./satctl verify` 离线审计。

### 1.3 明确不做范围

- **不做单星多专家同驻扩展**：明确排除论文第 VI-B 节式 (43) 的单颗活跃卫星承载多个专家（$N_E \ge 2$）贪心折叠变体，严格保持论文主线“单颗活跃星至多承载 1 个网关或 1 个专家 FFN（Feed-Forward Network，前馈网络），其余星座节点作为纯中继转发卫星”；
- **不在本轮改造多拆分层链式 `gateway_join` 容器运行时**：1056 星离线评估器覆盖全部 $L=32$ 个 MoE 层链式建模；真实容器运行时保持“单拆分层专家并行 + 前后连续流水线段 + 大规模动态纯中继网格”架构，确保单张 8 GB 显卡内无需多套进程共驻即可完成四策略真实容器对照；
- **不直接改动 `third_party/opensn/` 上游仓库代码**：继续通过 `deploy/opensn/instance_spec.py` 的 Go overlay 钩子注入定制逻辑，且完全兼容既有 7 星稠密与 9 星 MoE 配置。

---

## 2. 方案设计与配置/接口变化

### 2.1 极轨圆柱网格与空间激光链路物理模型

设星座共有 $N_x$ 个极轨或近极轨轨道面（倾角 $i \approx 87^\circ\text{–}88^\circ$，RAAN（Right Ascension of the Ascending Node，升交点赤经）在 `[0°, raan_span_deg)` 内均匀间隔 $\Delta\Omega = \text{raan\_span\_deg} / N_x$，既支持千星全球 `360°` 部署，也支持 48 星区域走廊 `90°` 部署），每个轨道面均匀分布 $N_y$ 颗卫星，总卫星数 $N = N_x N_y$。逻辑网格坐标 $(x, y) \in \{0,\dots,N_x-1\} \times \{0,\dots,N_y-1\}$ 与平台物理卫星编号采用行主序双射：

$$\text{sid}(x, y) = x \cdot N_y + y + 1$$

每个节点在圆柱网格上至多维护 4 条双工激光候选链路：
- **同轨前后链路（Intra-orbit ISLs）**：$(x, (y \pm 1) \bmod N_y)$，相对几何稳定；
- **邻轨左右链路（Inter-orbit ISLs）**：$(x \pm 1, y_{\text{adj}})$；当 `seam: true` 时，轨道面 $x = 0$ 与 $x = N_x - 1$ 沿相反南北方向运行，形成反向旋转接缝，跨缝不建立固定激光链路，全网静态候选边数为 $N_x N_y + (N_x - 1) N_y = 2N - N_y$。

在任意采样时刻 $t$，候选边 $(u, v)$ 的可用性同时受三项物理条件约束：
1. **地球遮挡与建链距离门限**：三维视线线段距地心最近距离大于地球半径 $R_E = 6371\text{ km}$，且星间弦长不超过 `acquire_km`（含 `hysteresis_km` 断链回差）；
2. **激光 PAT 终端 LoS 角速率门限**：由两星三维位置差 $\Delta \mathbf{r}_{u,v}(t)$ 与速度差 $\Delta \mathbf{v}_{u,v}(t)$ 计算瞬时视线旋转角速率：
   $$\dot{\theta}_{u,v}(t) = \frac{\left\|\Delta \mathbf{r}_{u,v}(t) \times \Delta \mathbf{v}_{u,v}(t)\right\|}{\left\|\Delta \mathbf{r}_{u,v}(t)\right\|^2}$$
   当卫星飞越极区高纬度导致邻轨 $\dot{\theta}_{u,v}(t) > \dot{\theta}_\delta$ 时，PAT 跟踪失锁，链路自动断开；
3. **空间天气确定性伯努利存活**：使用 `blake2b(seed, slot_index, u, v)` 生成均匀伪随机数，以概率 $P^{\text{sw}}$ 判定链路在该时隙是否存活，保证四组策略在完全相同的动态断链序列下公平对照。

> [!NOTE]
> **论文角速率单位核验结论**：SpaceMoE 论文第 VII-A1 节正文将默认角速率阈值写作 `0.12 rad/s`（约 $6.88^\circ/\text{s}$），但论文图 7(d) 横轴标注为 `0.04–0.16 deg/s`。在 `1056/33/13`（$H=550\text{ km}, i=87^\circ$）轨道几何上精确计算三维圆轨道速度矢量可知，邻轨视线角速率真实物理分布区间恰为 **`0.0262–0.1509 deg/s`**（即 `0.00046–0.00263 rad/s`），若取 `0.12 rad/s` 则极区永不断链。因此论文正文系单位笔误，真实物理量级与图 7(d) 一致为 **`deg/s`**。平台同时提供 `max_los_angular_rate_deg_s`（推荐）与 `max_los_angular_rate_rad_s` 两个配置字段。

### 2.2 SpaceMoE 双层解耦放置算法与复杂度

对于包含 $I$ 个专家、Top-$K$ 路由的拆分 MoE 层，记专家边缘激活概率为 $\mathbf{p} = (p_1, \dots, p_I)$（满足 $\sum_{i=1}^I p_i = K$）：

1. **PPSWOR 权重反演与代理时延 DP**：
   通过不动点迭代由边缘激活概率 $\mathbf{p}$ 反演 PPSWOR 抽样权重 $\mathbf{w} = (w_1, \dots, w_I)$，使无放回抽样包含概率与实测激活频率一致。对于候选卫星集合 $V_\ell^{\text{ex}}$ 中每颗卫星 $s$，在规划窗口 $[0, W]$ 内对所有拓扑快照按内核最短路计算“网关 $\to s \to$ 合并星”的时间加权期望路径时延 $\tau(s)$（断连快照计 `outage_penalty_ms`）。当 $I$ 个专家分配到时延升序排列的卫星 $\tau_{(1)} \le \dots \le \tau_{(I)}$ 且对应权重为 $w_{\pi(1)}, \dots, w_{\pi(I)}$ 时，利用初等对称多项式递推 $e_K(S_m)$ 在 **$\mathcal{O}(IK)$** 时间内精确求得论文式 (22) 的期望最大同步等待代理时延：
   $$\widehat{T}_\ell = \tau_{(I)} - \sum_{m=K}^{I-1} \left(\tau_{(m+1)} - \tau_{(m)}\right) \frac{e_K(w_{\pi(1)}, \dots, w_{\pi(m)})}{e_K(w_1, \dots, w_I)}$$
2. **层间放置（Inter-Layer Placement）**：
   沿圆柱网格同轨环方向（$y$ 轴）将星座均匀划分为若干环形子网（Ring-based Subnets），每个子网选取几何中心星 $(x_c, y_c)$（非网格拓扑则退化为期望最短路图中心点 Graph Medoid）作为该流水线阶段或网关星，使相邻阶段主干传输沿低抖动同轨链路推进，并向周围邻轨对称辐射专家候选池。
3. **层内放置（Intra-Layer Placement，定理 1 闭式最优解）**：
   从候选池选取期望路径时延最小的前 $I$ 颗卫星 $\tau_{(1)} \le \tau_{(2)} \le \dots \le \tau_{(I)}$，将专家按激活概率降序排列 $p_{\sigma(1)} \ge p_{\sigma(2)} \ge \dots \ge p_{\sigma(I)}$ 后逐一配对（热门专家部署在 1 跳近邻卫星，冷门专家推至外围跳数）。[`tests/spacemoe/check_spacemoe_math.py`](../tests/spacemoe/check_spacemoe_math.py) 对全部 $I!$ 种排列穷举验证了该配对严格达到全局最小代理时延。

### 2.3 零显存 `role: "relay"` 容器架构与大规模控制面优化

在 48 星真实容器实验中，除承载流水线段、网关、合并与专家权重的活跃卫星（`TinyMixtral` 为 8 颗，`TinyMoE-8e` 为 11 颗）外，其余 40 颗或 37 颗卫星均为 `role: "relay"`：

| 维度 | 活跃计算卫星（`pipeline` / `gateway` / `join` / `expert`） | 纯中继卫星（`relay`） |
| --- | --- | --- |
| 容器与网络栈 | 独立 Docker 容器 + Linux 网络命名空间 + `veth` 虚拟激光链路 + `tc`（Traffic Control，流量控制）`netem`/`tbf`（Token Bucket Filter，令牌桶过滤器）整形 | **完全相同**（真实经由 Linux 内核协议栈与 `tc` 队列多跳转发 TCP（Transmission Control Protocol，传输控制协议）张量流） |
| GPU 挂载 | OpenSN Go 钩子挂载 `/dev/dxg` 与 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）CUDA（Compute Unified Device Architecture，统一计算设备架构）驱动库 | `gpu == ""` 时 Go 钩子自动跳过 GPU 设备与驱动目录挂载 |
| 推理工作进程 | 启动 PyTorch `satlab.inference.worker` 并加载对应层或单专家权重 | 不启动 Python 进程，**0 MiB VRAM 占用** |
| 默认宿主机配额 | `container_limits`（示例 `nano_cpu: "1G"`, `memory_byte: "2G"`） | `relay_limits`（示例 `nano_cpu: "200M"`, `memory_byte: "128M"`, `cpuset: "unpinned"`） |

同时针对 48 容器 × 88 条链路的控制面开销完成三项关键优化：
1. **并发路由表下发**：[`satlab/simulation/routing_policy.py`](../satlab/simulation/routing_policy.py) 使用 `ThreadPoolExecutor` 并发向 48 个容器执行 `ip -batch -` 原子更新转发表；
2. **并发节点与网卡初始化**：[`satlab/simulation/opensn_controller.py`](../satlab/simulation/opensn_controller.py) 并发初始化容器回环地址与 176 个虚拟网卡端点，并将状态等待超时从 `80s` 放宽至 `180s`；
3. **秒级容器回收**：基础镜像 PID（Process Identifier，进程标识符）1 为 `sleep infinity`，默认忽略 `SIGTERM`（Signal Terminate，终止信号）导致 Docker 逐批等待 10 秒超时（48 星耗时 >120 秒）。`stop_deployment()` 在调用 OpenSN `emulation/stop` 前先对运行中卫星容器批量执行 `docker kill` 发送 `SIGKILL`（Signal Kill，强制终止信号），将 48 星完整回收耗时压降至 **12–13 秒**。

### 2.4 新增配置字段汇总

```yaml
# constellation.yaml
constellation_grid:
  planes: 6
  sats_per_plane: 8
  phasing: 1
  altitude_km: 550.0
  inclination_deg: 87.0
  raan_span_deg: 90.0
  seam: true
topology: cylindrical_grid

# network.yaml
delay_us: 10000
return_delay_us: 10000
acquire_km: 6000
switch_acquire_km: 6000
max_los_angular_rate_deg_s: 0.10     # 或 max_los_angular_rate_rad_s
space_weather_survival_prob: 0.95
space_weather_seed: 2026

# host.yaml
relay_limits:
  nano_cpu: "200M"
  memory_byte: "128M"
  cpuset: "unpinned"

# experiment.yaml
trace_window_s: 180
trace_step_s: 5
partition:
  strategy: spacemoe                 # spacemoe | rand_intra_cg | rand_intra | rand_place
  window_s: 180
  step_s: 5
  outage_penalty_ms: 500
  placement_seed: 42
layers: [4, 4, 1, 3]
moe:
  layer: 9
  activation_profile: activation-profile-tinymixtral.json   # 或直接填写 activation_probs: [...]
```

---

## 3. 逐文件改动清单

### 3.1 核心平台模块与 OpenSN 钩子

| 文件路径 | 类型 | 改动职责说明 |
| --- | --- | --- |
| [`satlab/planning/strategies/spacemoe.py`](../satlab/planning/strategies/spacemoe.py) | 新增 | 实现 PPSWOR 权重拟合与无放回采样、$\mathcal{O}(IK)$ 初等对称多项式代理时延 DP、环形子网切分与中心网关选举、定理 1 层内专家映射、1056 星全星座求解器 `plan_full_constellation_spacemoe`、蒙特卡洛评估器 `evaluate_monte_carlo_e2e_ms` 及可部署流水线规划器 `plan_pipeline_spacemoe` |
| [`satlab/models/adapters/mixtral.py`](../satlab/models/adapters/mixtral.py) | 新增 | 实现 `MixtralForCausalLM` 四种分布式阶段角色（`MixtralStage`、`MixtralRouterStage`、`MixtralJoinStage`、`MixtralExpertStage`），支持 GQA（Grouped-Query Attention，分组查询注意力）、RoPE（Rotary Position Embedding，旋转位置编码）、SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）单专家按键加载与 Top-$K$ 路由归一化合并，兼容 `transformers 5.x` |
| [`satlab/simulation/orbits.py`](../satlab/simulation/orbits.py) | 修改 | 新增 `parse_constellation_grid`、`make_cylindrical_orbits`、`grid_to_sid`、`sid_to_grid`、圆轨道三维位置与速度矢量 `state_vector` 及 TLE（Two-Line Element，两行轨道根数）/ SGP4（Simplified General Perturbations 4，简化常规摄动模型 4）速度输出 `tle_states` |
| [`satlab/simulation/topology.py`](../satlab/simulation/topology.py) | 修改 | 新增 `cylindrical_grid` 候选边生成（支持 `seam` 接缝裁剪）、三维视线角速率 `los_angular_rate`、`blake2b` 确定性空间天气存活判定 `space_weather_alive`，并在 `from_positions` 中联合过滤距离、地球遮挡、角速率与空间天气 |
| [`satlab/simulation/trace.py`](../satlab/simulation/trace.py) | 修改 | 向 `from_positions` 传入三维速度矢量与时隙索引，支持千星多时隙动态链路快照生成 |
| [`satlab/resources/nodes.py`](../satlab/resources/nodes.py) | 修改 | 将 `satellite_count` 上限由 `254` 提升至 `8192` |
| [`satlab/resources/devices.py`](../satlab/resources/devices.py) | 修改 | 支持仅对活跃计算卫星分配 GPU 选择器，`relay` 卫星在设备表中设为空字符串 `""` |
| [`satlab/resources/limits.py`](../satlab/resources/limits.py) | 修改 | 新增 `relay_limits` 解析与默认值合并，为 `relay` 卫星自动应用轻量级 CPU/RAM 配额与免绑核 |
| [`satlab/resources/placement.py`](../satlab/resources/placement.py) | 修改 | 在 `resource-map.json` 中记录每颗卫星的角色、`active_satellites`、`relay_satellites` 及实际是否挂载 GPU |
| [`deploy/opensn/instance_spec.py`](../deploy/opensn/instance_spec.py) | 修改 | 扩展 `GO_HOOK`：当 `satellite.json` 中某星 `GPU == ""` 时跳过 `/dev/dxg` 设备与 WSL 驱动库目录挂载 |
| [`satlab/inference/transport.py`](../satlab/inference/transport.py) | 修改 | 节点业务回环地址升级为 `10.251.{n // 256}.{n % 256}`，突破 254 星单网段限制 |
| [`satlab/simulation/opensn_controller.py`](../satlab/simulation/opensn_controller.py) | 修改 | 同步升级 `bus(n)` 双字节地址；并发初始化节点与链路端点；等待超时放宽至 `180s`；`stop_deployment` 增加批量 `docker kill` 快速回收容器 |
| [`satlab/simulation/routing_policy.py`](../satlab/simulation/routing_policy.py) | 修改 | 使用线程池并发在所有卫星容器内批量安装最短路路由 |
| [`satlab/config.py`](../satlab/config.py) | 修改 | 接入 `constellation_grid`、空间链路物理参数、`relay_limits`、`moe.activation_profile` / `activation_probs` 及 `spacemoe` 系列策略自动求解回填；允许带 `relay` 星座的入口卫星不必固定为 `S1` |
| [`satlab/planning/planner.py`](../satlab/planning/planner.py) | 修改 | 将 `SPACEMOE_STRATEGIES` 路由至 `plan_pipeline_spacemoe` |
| [`satlab/planning/plan.py`](../satlab/planning/plan.py) | 修改 | `order_for` 增加 `require_s1` 参数；`deployment_plan` 优先输出含 `spacemoe_metrics` 的完整 `partition_plan` |
| [`satlab/cli.py`](../satlab/cli.py) | 修改 | `--strategy` 新增 `spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place` 四个选项 |
| [`satlab/orchestration/deployment.py`](../satlab/orchestration/deployment.py) | 修改 | `start_workers`、`wait_ready`、`status` 跳过 `relay` 角色卫星的推理进程启动与健康探针 |
| [`satlab/orchestration/experiment.py`](../satlab/orchestration/experiment.py) | 修改 | 归档 `activation_profile` 的 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）摘要，入口客户端自动连接 `stage_order[0]` 首段卫星 |
| [`satlab/models/registry.py`](../satlab/models/registry.py) | 修改 | 注册 `mixtral` 模型类型与角色加载入口，提取 `num_experts` / `num_local_experts` 与 `num_experts_per_tok` |
| [`satlab/models/adapters/qwen3_moe.py`](../satlab/models/adapters/qwen3_moe.py) | 修改 | 补充通用专家元信息辅助接口以对齐多架构注册表 |
| [`satlab/inference/scheduler.py`](../satlab/inference/scheduler.py) | 修改 | `encode_user_prompt` 在分词器未定义 `chat_template` 时平滑回退至直接编码（兼容 `TinyMixtral` 基础分词器） |
| [`satlab/observability/events.py`](../satlab/observability/events.py) | 修改 | 汇总指标时兼容非 `S1` 入口流水线首星的 `token` 事件 |
| [`satlab/observability/verify.py`](../satlab/observability/verify.py) | 修改 | 按活跃卫星集合核验 `ready` 事件与 `cgroup`（Control Group，控制组）配额，新增 `active_satellites` 与 `relay_satellites` 统计输出，并对旧归档保持 100% 向下兼容 |

### 3.2 工具、测试、示例、脚本与文档

| 文件路径 | 类型 | 改动职责说明 |
| --- | --- | --- |
| [`tools/eval_spacemoe_constellation.py`](../tools/eval_spacemoe_constellation.py) | 新增 | 1056 星（33×32）× 200 时隙离线评测与四维空间网络参数扫描工具，支持导出 JSON 与 CSV（Comma-Separated Values，逗号分隔值） |
| [`tools/profile_moe_activations.py`](../tools/profile_moe_activations.py) | 新增 | 在真实提示集上运行模型前向钩子，统计各层专家边缘激活概率 $p_{\ell,i}$ 并生成校准文件 |
| [`tools/analyze_moe_run.py`](../tools/analyze_moe_run.py) | 修改 | 兼容 `spacemoe` 归档结构，统计各专家调用次数、解码阶段 `ack_wait_ms` 与 `combine wait_ms` 均值/中位数及网关—合并星直连状态 |
| [`tests/spacemoe/check_cylindrical_topology.py`](../tests/spacemoe/check_cylindrical_topology.py) | 新增 | 校验 1056 星圆柱网格接缝裁剪（2080 条候选边）、极区 LoS 角速率断链与空间天气确定性重放 |
| [`tests/spacemoe/check_spacemoe_math.py`](../tests/spacemoe/check_spacemoe_math.py) | 新增 | 校验 PPSWOR 抽样边缘频率收敛、DP 与蒙特卡洛一致性，以及定理 1 在全部 $I!$ 排列上的全局最优性 |
| [`tests/spacemoe/check_mixtral_adapter.py`](../tests/spacemoe/check_mixtral_adapter.py) | 新增 | 构造合成 `Mixtral` 检查点，验证分布式 `gateway + I experts + join` 与整层单进程输出的数值等价性（误差 `0.0`） |
| [`tests/spacemoe/check_spacemoe_plan_verify.py`](../tests/spacemoe/check_spacemoe_plan_verify.py) | 新增 | 校验 48 星四策略规划器、`relay` 零 GPU 设备表、`relay_limits` 配额、`verify()` 离线审计闭环，以及 48 星示例 `6×8, H=550 km, raan_span_deg=90°` 的 88 条候选边全轨道周期零地球遮挡与 PAT/空间天气过滤 |
| [`tests/moe/check_end_to_end_tokens.py`](../tests/moe/check_end_to_end_tokens.py) | 修改 | 从运行目录 `scenario.json` 自动识别 `mixtral` 或 `qwen3_moe` 架构，支持任意模型逐 token 一致性比对 |
| [`examples/local-rtx4060-spacemoe-48sat/`](../examples/local-rtx4060-spacemoe-48sat/README.md) | 新增 | 48 星（6×8 极轨 LEO 550 km、`raan_span_deg=90°` 区域圆柱网格，88 条候选边且全程零地球遮挡）完整可复现实验套件：含 `TinyMixtral-4x248M-MoE` 主配置（`experiment.yaml`）、`TinyMoE-100m-2x8-ultrachat` 8 专家扩展配置（`experiment-tinymoe-8e.yaml`）、实测激活概率文件与权重 SHA-256 校验清单 |
| [`scripts/spacemoe_matrix.sh`](../scripts/spacemoe_matrix.sh) | 新增 | 在 WSL 内按策略顺序自动执行 48 星 `run`、`verify`、`analyze_moe_run.py`、`down` 并输出 TSV（Tab-Separated Values，制表符分隔值）汇总表 |
| [`scripts/satlab.ps1`](../scripts/satlab.ps1) | 修改 | 新增 `spacemoe-plan`、`spacemoe-run`、`spacemoe-run-8e`、`spacemoe-eval` 四个快捷子命令 |
| [`docs/121011-spacemoe-changes.md`](121011-spacemoe-changes.md) | 新增 | 本正式修改说明文档 |
| [`docs/113010-configuration.md`](113010-configuration.md)、[`docs/113010-partitioning.md`](113010-partitioning.md)、[`README.md`](../README.md) | 修改 | 同步补充圆柱网格星座、空间链路门限、`relay_limits`、`mixtral` 适配器与 SpaceMoE 四策略文档说明 |

---

## 4. 验证与实测结果

### 4.1 离线单元测试与数值等价核验

全部离线与单卡数值等价测试均一次通过：
- `tests/spacemoe/check_cylindrical_topology.py`：1056 星（33×32）含接缝圆柱网格生成 `2080` 条候选边；启用 `0.12 deg/s` PAT 角速率门限与 `0.95` 空间天气存活率后动态断链符合极区几何且跨运行 100% 确定性重放；
- `tests/spacemoe/check_spacemoe_math.py`：PPSWOR 权重反演最大边缘概率误差 `< 1e-6`；穷举全部 $6! = 720$ 种专家排列确认定理 1 闭式映射严格取得全局最小期望时延；
- `tests/spacemoe/check_mixtral_adapter.py`：`Mixtral` Top-2 拆分前向（Prefill + Decode 带 KV（Key-Value，键值）缓存步进）与整层参考前向最大绝对误差 `max_abs_diff = 0.0`；
- `tests/spacemoe/check_spacemoe_plan_verify.py`：校验 48 星四策略规划、零显存 `relay` 设备表、`relay_limits` 配额、`verify()` 离线审计，以及实盘 `examples/local-rtx4060-spacemoe-48sat/`（`6×8, H=550 km, i=87.0°, raan_span_deg=90°`）全部 `88` 条候选边在整个 550 km 轨道周期与 180 秒窗口内零地球遮挡、距离均 `<= 6000 km`，启用 PAT（`0.10 deg/s`）后 48 条同轨边 100% 存活、高纬邻轨按几何触发断链；
- `tests/resources/check_hetero_limits.py`、`tests/moe/check_plan.py`、`tests/moe/check_verify.py`：全部通过。

### 4.2 1056 星（33×32）大规模星座消融与四维参数扫描实测

复现论文默认星座配置（Walker `1056/33/13`，轨道高度 $H = 550\text{ km}$，倾角 $87^\circ$，反向旋转接缝开启，$L = 32$ 个 MoE 层，每层 $I = 8$ 个专家、Top-2 路由，Zipf 偏斜激活分布 $\alpha = 1.35$，网关计算耗时 `11.0 ms`、专家计算耗时 `13.4 ms`，默认 $P^{\text{sw}} = 0.95$，$\dot{\theta}_\delta = 0.12\text{ deg/s}$），执行 [`tools/eval_spacemoe_constellation.py`](../tools/eval_spacemoe_constellation.py)：

- **200 时隙完整轨道周期基准结果**：
  - `RandPlace`：`5.995 s`
  - `RandIntra`：`4.894 s`
  - `RandIntra-CG`：`4.067 s`
  - **`SpaceMoE`**：**`1.642 s`**（$\mathcal{O}(IK)$ DP 代理估计值 `1.619 s`，与蒙特卡洛真值相对误差仅 `1.4%`），**较 `RandPlace` 加速 `3.65×`，较 `RandIntra-CG` 加速 `2.48×`**。

- **60 时隙四维网络参数扫描完整结果**（对应论文图 7(a)–(d) 全部单调趋势）：

| 扫描维度 | 场景标签 | 星座参数 | 高度 (km) | $P^{\text{sw}}$ | $\dot{\theta}_\delta$ (deg/s) | RandPlace (s) | RandIntra (s) | RandIntra-CG (s) | SpaceMoE (s) | DP 代理值 (s) | 相对 RandPlace 加速 | 相对 CG 加速 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **轨道高度** | `altitude_550km` | `1056/33/13` | 550 | 0.95 | 0.12 | 5.980 | 4.890 | 4.064 | **1.635** | 1.620 | **3.66×** | **2.49×** |
| | `altitude_2000km` | `1056/33/13` | 2000 | 0.95 | 0.12 | 6.536 | 4.977 | 4.181 | **1.632** | 1.625 | **4.00×** | **2.56×** |
| | `altitude_6000km` | `1056/33/13` | 6000 | 0.95 | 0.12 | 9.296 | 6.983 | 5.804 | **2.042** | 2.028 | **4.55×** | **2.84×** |
| | `altitude_12000km` | `1056/33/13` | 12000 | 0.95 | 0.12 | 13.415 | 9.987 | 8.230 | **2.645** | 2.631 | **5.07×** | **3.11×** |
| **星座规模** | `size_288_9_4` | `288/9/4` | 550 | 0.95 | 0.12 | 5.470 | 3.854 | 3.417 | **2.742** | 2.710 | **2.00×** | **1.25×** |
| | `size_544_17_7` | `544/17/7` | 550 | 0.95 | 0.12 | 5.506 | 4.204 | 3.667 | **2.054** | 2.026 | **2.68×** | **1.79×** |
| | `size_1056_33_13` | `1056/33/13` | 550 | 0.95 | 0.12 | 5.980 | 4.890 | 4.064 | **1.635** | 1.620 | **3.66×** | **2.49×** |
| | `size_2080_65_27` | `2080/65/27` | 550 | 0.95 | 0.12 | 7.229 | 5.452 | 4.831 | **1.337** | 1.332 | **5.41×** | **3.61×** |
| **空间天气** | `weather_75pct` | `1056/33/13` | 550 | 0.75 | 0.12 | 7.071 | 6.165 | 5.283 | **2.543** | 2.399 | **2.78×** | **2.08×** |
| | `weather_85pct` | `1056/33/13` | 550 | 0.85 | 0.12 | 6.354 | 5.388 | 4.542 | **1.977** | 1.912 | **3.21×** | **2.30×** |
| | `weather_95pct` | `1056/33/13` | 550 | 0.95 | 0.12 | 5.980 | 4.890 | 4.064 | **1.635** | 1.620 | **3.66×** | **2.49×** |
| | `weather_100pct` | `1056/33/13` | 550 | 1.00 | 0.12 | 5.860 | 4.728 | 3.920 | **1.569** | 1.561 | **3.73×** | **2.50×** |
| **LoS 角速率** | `los_0.04deg_s` | `1056/33/13` | 550 | 0.95 | 0.04 | 8.781 | 8.781 | 8.781 | **8.781** | 8.781 | 1.00× | 1.00× |
| | `los_0.08deg_s` | `1056/33/13` | 550 | 0.95 | 0.08 | 6.504 | 5.574 | 4.637 | **1.913** | 1.874 | **3.40×** | **2.42×** |
| | `los_0.12deg_s` | `1056/33/13` | 550 | 0.95 | 0.12 | 5.980 | 4.890 | 4.064 | **1.635** | 1.620 | **3.66×** | **2.49×** |
| | `los_0.16deg_s` | `1056/33/13` | 550 | 0.95 | 0.16 | 5.542 | 4.250 | 3.591 | **1.485** | 1.479 | **3.73×** | **2.42×** |

> [!TIP]
> 在全部 16 组非退化参数点（注：`0.04 deg/s` 低于几乎所有邻轨链路的最小角速率，全网邻轨断连退化为孤立轨道环，统一触发断连惩罚上界 `8.781 s`）上，四组策略严格保持 `SpaceMoE < RandIntra-CG < RandIntra < RandPlace` 的单调序；当星座规模增至 `2080` 星时，随机放置因跨星座直径跳数膨胀恶化至 `7.229 s`，而 `SpaceMoE` 依托更密集的局部邻轨候选池反而降至 **`1.337 s`**（加速比达 **`5.41×`**）。

### 4.3 48 星真实 OpenSN 容器端到端对照实验

#### 4.3.1 实验环境与星座参数
- **宿主机硬件**：AMD Ryzen 5 9600X（12 逻辑核）、物理内存 32 GB（WSL 2 分配 `24 GiB`）、单张 NVIDIA GeForce RTX 5060（`8151 MiB` 显存，`gpu_mode: shared`）；
- **48 星区域极轨圆柱网格（对齐原论文 550 km 高度）**：`6` 个轨道面 × 每面 `8` 颗星（Walker 相位因子 `F = 1`，高度 $H = 550\text{ km}$、倾角 $i = 87.0^\circ$ 对齐 SpaceMoE 原论文，沿赤道 `raan_span_deg = 90.0°` 区域排开，相邻轨道面间隔 $15^\circ$，开启反向旋转接缝 `seam: true`，共 `88` 条双工候选链路）。几何上同轨相邻相位差 $45^\circ < 45.99^\circ$（550 km 最大可视圆心角），同轨弦长恒为 `5297.1 km`（单向传播 `17.67 ms`、弦中点距地面 `+23.2 km`、角速率恒为 `0.0628 deg/s`）；邻轨弦长 `991.9–2059.0 km`（单向传播 `3.31–6.87 ms`、弦中点距地面 `+473.0 km`、角速率 `0.0303–0.1304 deg/s`），全轨道周期**零地球遮挡**。配置带宽 `100 Mbps`、建链门限 `6000 km`（回差 `50 km`）、PAT LoS 阈值 `0.10 deg/s`、空间天气存活率 `0.95`（种子 `2026`）：在 180 秒窗口 `37` 个动态快照间，仅 PAT 约束下活跃边数为 `80–82` 条（均值 `80.6` 条，48 条同轨边 100% 存活、极区邻轨触发真实断链），叠加空间天气后活跃边数在 **`70–80` 条**（均值 `76.8` 条）间实时演化；
- **规划窗口对齐关键发现**：由于单卡多容器冷启动与首请求 Prefill 耗时约 `60–75 秒`，若 `trace_window_s` 仅设 `60 秒`，轨迹回放会在稳态 Decode 开始前提前结束并冻结在 `t = 60 s` 的单一瞬态快照上，造成规划窗口与实际解码拓扑失配。将 `trace_window_s` 与 `partition.window_s` 统一设为 **`180 秒`**后，规划窗口完整覆盖冷启动与全部请求的稳态解码时段。

#### 4.3.2 实验一：`Isotonic/TinyMixtral-4x248M-MoE`（12 层、4 专家、Top-2，8 活跃星 + 40 纯中继星）

拆第 9 层（`layers: [4, 4, 1, 3]`），实测第 9 层专家边缘激活概率为 `[0.7077, 0.7291, 0.2549, 0.3084]`（专家 1、0 为热门专家，合计占 71.8% 激活权重），3 条英文空间通信提示词各生成 16 个 token（共 48 个生成 token，102 次远程专家前向调用）：

| 策略 | 运行归档编号 | 阶段顺序 `stage_order` / 专家星 `experts` | 规划 MoE 层 / 主干 / 总路由时延 (ms) | 平均 TTFT（Time To First Token，首 token 延迟） (ms) | 全部请求平均 TPOT（Time Per Output Token，单 token 生成时延） (ms) | **稳态请求（请求 2、3）平均 TPOT (ms)** | 解码合并等待中位数 `combine wait_ms` | 解码确认等待中位数 `ack_wait_ms` | 峰值 GPU 显存 (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`spacemoe`** | `20261215T092826Z-48s-edb85e62` | `[25, 27, 29, 31]` / `[22, 30, 37, 21]` | **`47.71`** / **`110.45`** / **`158.16`** | 69240.4 | **268.0** | **213.7** | **8.7 ms** | **80.6 ms** | 4953 |
| `rand_intra_cg` | `20261215T093157Z-48s-c1542699` | `[25, 27, 29, 31]` / `[46, 6, 5, 21]` | `68.40` / `110.45` / `178.85` | 70587.3 | 334.5 | 270.2 | 43.9 ms | 115.9 ms | 4946 |
| `rand_intra` | `20261215T093525Z-48s-246b855f` | `[41, 4, 5, 48]` / `[22, 21, 45, 14]` | `84.81` / `116.90` / `201.71` | 70958.8 | 359.8 | 276.2 | 5.2 ms* | 158.8 ms | 4960 |
| `rand_place` | `20261215T093853Z-48s-6d46a94e` | `[41, 8, 2, 18]` / `[16, 15, 9, 7]` | `113.02` / `124.93` / `237.95` | 70636.0 | 359.0 | 305.5 | 107.3 ms | 128.2 ms | 4960 |

*注：`rand_intra` 的 `combine wait_ms` 仅衡量专家分支到达合并星 `S48` 相对于网关 `S5` 残差帧到达 `S48` 的差值；因 `S5`（$x=0$）与 `S48`（$x=5$）分处接缝两侧，残差路径本身跨越多轨道面已耗时逾 `75 ms`，故 `combine wait_ms` 偏小，但站在网关视角的全层同步等待 `ack_wait_ms`（`158.8 ms`，近 **`spacemoe` 的 2 倍**）及稳态 TPOT（`276.2 ms`）仍明显慢于 `spacemoe` 与 `rand_intra_cg`。

**实测分析**：
1. 仅拆分 12 层中的 **1 个 MoE 层**，真实 48 容器测得的稳态 TPOT（`213.7 < 270.2 < 276.2 < 305.5 ms`）与离线规划器估计总路由时延（`158.16 < 178.85 < 201.71 < 237.95 ms`）呈现 **100% 一致的严格单调顺序**；
2. 固定相同的中心网关主干 `[25, 27, 29, 31]`（沿中央轨道面 $x=3$ 均匀相隔 2 跳、每段约 `35.7 ms`）时，`spacemoe` 依靠定理 1 将最热专家 E1（131 token）直接放在网关 `S29` 与合并星 `S31` 正中间的同轨桥接星 `S30` 上（零额外绕路，`35.67 ms`），将次热专家 E0（112 token）放在 `S30` 仅 1 条短邻轨跳之隔的 `S22` 上（`45.41 ms`），将解码阶段合并同步等待中位数从 `rand_intra_cg` 的 `43.9 ms` 压降至 **`8.7 ms`**（**降低 `5.07×`**），稳态单步 TPOT 缩短 `56.5 ms`（**加速 `1.26×`**），热态活跃 Prefill TTFT 亦由 `1132.8 ms` 压至 **`555.0 ms`**（**加速 `2.04×`**）；相较 `rand_place` 稳态 TPOT **加速 `1.43×`**、合并等待降低 **`12.4×`**；
3. 48 容器全开期间，GPU 显存稳定在 `4946–4960 / 8151 MiB`（余量逾 `3.1 GiB`），40 颗 `relay` 纯中继容器实现了真正的零显存开销。

#### 4.3.3 实验二：`FlameF0X/TinyMoE-100m-2x8-ultrachat`（10 层、8 专家、Top-2，11 活跃星 + 37 纯中继星）

拆第 5 层（`layers: [4, 1, 5]`，单层专家数 $I=8$、Top-$K=2$ 与论文 LLaMA-MoE-3.5B 完全同构），实测第 5 层 8 专家边缘激活概率呈显著偏斜（最高 E7 为 `0.7155`、E6 为 `0.3618`，最低 E1 仅 `0.0280`，冷热比达 `25.6×`）：

| 策略 | 运行归档编号 | 阶段顺序 `stage_order` / 8 专家星映射 | 规划 MoE 层 / 主干 / 总路由时延 (ms) | 平均 TTFT (ms) | 全部请求平均 TPOT (ms) | **稳态请求（请求 2、3）平均 TPOT (ms)** | 解码合并等待中位数 / 热态均值 (ms) | 解码确认等待中位数 `ack_wait_ms` | 峰值 GPU 显存 (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`spacemoe`** | `20261215T094240Z-48s-22a01509` | `[25, 27, 29]` / `[36, 12, 35, 43, 20, 44, 19, 28]` | **`48.62`** / **`107.46`** / **`156.08`** | 57809.7 | **320.0** | **217.9** | **9.5 / 36.0** | **82.1 ms** | 4046 |
| `rand_intra_cg` | `20261215T094611Z-48s-1b60d610` | `[25, 27, 29]` / `[44, 4, 3, 19, 43, 28, 20, 36]` | `67.87` / `107.46` / `175.33` | 56244.7 | 333.0 | 256.0 | 14.1 / 68.8 | 86.1 ms | 4046 |
| `rand_place` | `20261215T094938Z-48s-16a84885` | `[41, 8, 2]` / `[18, 16, 15, 9, 7, 35, 6, 38]` | `132.20` / `97.97` / `230.17` | 58179.7 | 378.7 | 297.4 | 110.2 / 124.4 | 182.3 ms | 4060 |

在 8 专家 Top-2 场景下，`spacemoe` 同样将最热专家 E7（128 token）直接部署在网关 `S27` 与合并星 `S29` 正中间的同轨桥接星 `S28` 上（`38.29 ms`），并将次热 E6、E2 紧贴 1 跳短邻轨星 `S19`、`S35`（`44.26–46.11 ms`），将解码合并等待中位数压至 **`9.5 ms`**（较 `rand_place` 的 `110.2 ms` **降低 `11.6×`**）、热态合并等待均值压至 **`36.0 ms`**（较 `rand_intra_cg` 的 `68.8 ms` **降低 `1.91×`**），全部平均 TPOT（`320.0 < 333.0 < 378.7 ms`）与稳态 TPOT（`217.9 < 256.0 < 297.4 ms`）均保持严格单调优势（较 `rand_intra_cg` 稳态 **加速 `1.17×`**，较 `rand_place` 稳态 **加速 `1.36×`**）。与此前 `8×6, H=1200 km` 版本的完整对比见 [SpaceMoE 实验记录与深度分析](121011-spacemoe-test-record.md#5-轨道演进对比68-550-km-vs-原-86-1200-km与-180-s-窗口方法论)。

#### 4.3.4 闭环审计、逐 token 一致性与既有归档回归

- **离线审计（`./satctl verify`）**：上述 `6×8, H=550 km, raan_span_deg=90°` 全部 7 次 48 星真实容器运行归档均一次通过 `./satctl verify`（核对活跃/中继角色划分、内核 `cgroup v2` CPU 与内存限额、48 次 `moe_route` / `moe_combine` 配对、专家前向计数与 37 次动态路由快照）；
- **端到端逐 token 等价性**：对新 550 km 48 星 `TinyMixtral-4x248M-MoE`（`20261215T092826Z-48s-edb85e62`）与 48 星 `TinyMoE-100m-2x8-ultrachat`（`20261215T094240Z-48s-22a01509`）执行 [`tests/moe/check_end_to_end_tokens.py`](../tests/moe/check_end_to_end_tokens.py)，分布式贪心解码 token 序列与单进程全模型参考输出 **3/3 提示词 100% 逐 token 一致**；
- **历史归档向下兼容回归**：既有 7 星稠密归档 `20261130T022052Z-7s-c597c0f1`、9 星 MoE 归档 `20261203T082544Z-9s-64c0d457` 与 9 星异构 MoE 归档 `20261208T123011Z-9s-a22ec5fe` 执行 `./satctl verify` 均无回归通过。

---

## 5. 兼容性、限制与复现入口

### 5.1 兼容性与当前限制

1. **完全向下兼容**：未配置 `constellation_grid`、`relay_limits` 或 `spacemoe` 策略的既有 YAML（YAML Ain't Markup Language，YAML 配置格式）/ JSON 配置文件保持原有行为不变；
2. **宿主机内存建议**：运行 48 容器时，Docker 守护进程、OpenSN `etcd`/`NodeDaemon`、8–11 个 PyTorch/CUDA 工作进程与 37–40 个中继容器合计占用约 `9.3–10.5 GiB` 主存，建议在 `%USERPROFILE%\.wslconfig` 中为 WSL 2 分配不少于 `20–24 GB` 内存；
3. **规划窗口长度**：当同卡共享活跃 GPU 进程数较多、冷启动加首请求 Prefill 较长时，`trace_window_s` 与 `partition.window_s` 应大于完整运行耗时（48 星示例推荐 `180 秒`），避免解码阶段落在回放结束后的冻结末尾快照上；
4. **外部星历扩展**：除内置纯 Python 圆轨道圆柱星座外，SpaceMoE 规划器底层直接消费时间切片链路图，天然兼容通过 `orbit_source`（`tle`、`positions` 或 STK（Systems Tool Kit，系统工具包）导出的 `link_trace` JSONL（JSON Lines，行分隔 JSON 格式）文件）注入的高精度外部轨道与链路轨迹（详见 [`local/spacemoe/06-python-vs-stk-topology.md`](../../local/spacemoe/06-python-vs-stk-topology.md)）。

### 5.2 一键复现命令

在 Windows PowerShell 仓库根目录下可直接通过 [`scripts/satlab.ps1`](../scripts/satlab.ps1) 执行全部同步、构建、单元测试、千星扫描与 48 星容器对照实验：

```powershell
# 1. 同步代码至 WSL 并重新编译包含零显存 relay 钩子的 OpenSN NodeDaemon（首次运行执行）
.\satellite-inference-main\scripts\satlab.ps1 sync
.\satellite-inference-main\scripts\satlab.ps1 rebuild-opensn

# 2. 运行离线单元测试套件（拓扑物理、定理 1 数学最优性、Mixtral 适配器、48 星规划与核验）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'for t in tests/spacemoe/check_*.py; do PYTHONPATH=. runtime/worker/python/bin/python "$t"; done'

# 3. 运行 1056 星离线评估与四维网络参数扫描（约 60 秒）
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-eval "--slots 60 --samples 400 --sweep all"

# 4. 查看 48 星四种放置策略的离线规划结果
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-plan spacemoe
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-plan rand_intra_cg
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-plan rand_intra
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-plan rand_place

# 5. 运行 48 星 TinyMixtral（4 专家 Top-2）与 TinyMoE（8 专家 Top-2）真实容器对照矩阵
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-run
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-run-8e "spacemoe rand_intra_cg rand_place"
```

### 5.3 对应 Git 提交记录

- `730f5f8`：`feat: 支持极轨圆柱网格星座、激光视距角速率与空间天气确定性断链模型`
- `e0fa1eb`：`feat: 实现 SpaceMoE 双层放置求解器、三组消融基线与千星离线评估工具`
- `0d06477`：`feat: 新增 Mixtral 角色化 MoE 适配器与专家激活概率校准工具`
- `c88d162`：`feat: 支持零显存 relay 纯中继卫星角色、SpaceMoE 部署规划与并发路由下发`
- `1c1c102`：`feat: 新增 48 星极轨圆柱网格 SpaceMoE 实验配置、校验清单与 CLI 策略入口`
- `83ed13e`：`fix: 优化大规模卫星容器停止速度并放宽 OpenSN 等待超时，避免 48 星回收超时`
- `ad5fd2e`：`fix: 48 星示例轨迹与规划窗口延长到 180 秒，覆盖冷启动后的解码时段；新增四策略对照批跑脚本`
- `9ab3632`：`feat: satlab.ps1 新增 spacemoe-plan/run/run-8e/eval 快捷子命令`
- `bbd91a4`：`docs: 配置与切分文档补充圆柱网格星座、链路可用性约束、relay 中继星与 SpaceMoE 四种放置策略说明`
- `beaf9c6`：`docs: 新增 SpaceMoE 正式修改说明文档并更新项目主 README`
- `72aecff`：`docs: 新增 SpaceMoE 详细实验记录与深度分析文档，并在改造说明与 README 中建立索引`
- `94055c4`：`docs: 在 local/spacemoe-code-walkthrough 下按代码执行顺序新增 9 大模块源码级解析文档并`
- `4b5150d`：`feat(spacemoe): 将 48 星实验轨道调整为 6x8、550 km 与 90 度区域分布并补充零遮挡校验`
