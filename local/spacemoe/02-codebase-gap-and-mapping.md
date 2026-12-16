# 02 — 现有项目代码逐模块对照与差异分析

**文档生成日期**：2026-12-08 21时 ｜ **最后一次修改日期**：2026-12-08 21时

本文逐模块对比 SpaceMoE 论文需求与当前仓库 `satellite-inference-main` 的代码实现，明确哪些机制已经具备、哪些存在语义差异、哪些需要新增扩展，以及本机硬件环境对运行规模的约束。

---

## 1. 模块级全景对照表

| 子系统 | 现有模块路径 | 当前已具备能力 | 与 SpaceMoE 论文的差异（Gap） | 改造定位 |
| --- | --- | --- | --- | --- |
| **轨道传播** | `satlab/simulation/orbits.py` | 圆轨道四要素 `[alt, inc, raan, phase]` 三维位置计算 `position()`；外部 TLE（Two-Line Element，两行轨道根数）/ SGP4（Simplified General Perturbations 4，简化常规摄动模型 4）与 GCRF（Geocentric Celestial Reference Frame，地心天球参考系）坐标读取 | 1. `make_orbits("auto")` 仅生成双轨道面演示预设，无 $N_x \times N_y$ 极轨/Walker 圆柱星座生成器（含相位因子 $F$）；<br>2. `position()` 仅返回三维位置 $\mathbf{r}(t)$，未返回三维速度 $\mathbf{v}(t)$（计算 LoS（Line-of-Sight，视距）角速率 $\dot{\theta}_{u,v}$ 所需） | **扩展**：新增圆轨道速度矢量计算与极轨/Walker 圆柱网格参数化生成 |
| **时变拓扑与链路** | `satlab/simulation/topology.py`<br>`satlab/simulation/trace.py` | 地球遮挡几何可见性 `geometry()`、距离建链门限 `acquire_km` / `switch_acquire_km`、回差 `hysteresis_km`、光速传播时延 `1000 * km / C_KM_S` 及逐边异构带宽/时延覆盖 | 1. `make_edges()` 仅支持 `ring`、`ring_chord`、`custom`，无 `cylindrical_grid`（同轨成环、跨轨在接缝处断开的四邻居网格）；<br>2. 无 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）角速率门限 $\dot{\theta}_{u,v}(n) \le \dot{\theta}_\delta$；<br>3. 无空间天气伯努利链路存活采样 $\xi_{u,v}(n) \sim \mathrm{Bernoulli}(P^{\text{sw}})$ | **扩展**：增加 `cylindrical_grid` 拓扑类型与可选的 `max_los_angular_rate_rad_s`、`space_weather_survival_prob`（带固定随机种子保证轨迹 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）可复现） |
| **多跳网络路由** | `satlab/simulation/routing_policy.py` | 基于单向传播时延的 Dijkstra 最短路下一跳计算 `next_hops()`，并向各容器批量下发 Linux FIB（Forwarding Information Base，转发信息库）转发表 | **零结构性差异**：Linux 内核按 IP（Internet Protocol，网际协议）目的地址自动完成多跳中继转发，完全对应论文第 IV-A 节的“不解包令牌中继（Token Relay）” | **直接复用**（仅需在规划侧复用同一套 Dijkstra 求 $D_{\phi_\ell, s}(n) + D_{s, \phi_{\ell+1}}(n)$） |
| **通信代价统计** | `satlab/planning/cost.py` | 在规划窗口内按时间槽权重累积任意星对 $(u, v)$ 的期望多跳传播+传输时延 `traffic()` 及断链惩罚 `outage_penalty_ms`，并加载 `node_profiles.yaml` 节点异构算力 | `traffic()` 已算出所有有序星对 $(u, v)$ 的时间加权期望路由时延 $\mathbb{E}[D_{u,v}(n) + T^{\text{tx}}]$！但 `node_profiles.yaml` 目前只有整层耗时 `prefill_ms_per_layer` / `decode_ms_per_layer`，未拆分网关注意力耗时与单专家 FFN（Feed-Forward Network，前馈网络）耗时 | **高度可复用**：`traffic()` 的点对点期望传输代价可直接拼装候选星期望路径时延 $\bar{\tau}_{\ell, s}$；`node_profiles` 支持可选网关/专家细分耗时 |
| **切分与放置规划** | `satlab/config.py`<br>`satlab/planning/planner.py`<br>`satlab/planning/plan.py` | 稠密模型支持 `balanced`、`manual`、`evaluate`、`profiled`、`orbit_aware`（DP（Dynamic Programming，动态规划）连续分层） | 1. `config.py` 第 152 行硬编码拦截：`if moe is not None and strategy not in ("manual","balanced"): raise ValueError(...)`；<br>2. 无专家激活概率 $P_{\ell, i}$ 输入；<br>3. 无 `spacemoe`、`rand_place`、`rand_intra`、`rand_intra_cg` 四种放置策略 | **核心新增**：实现 SpaceMoE 双层放置与三组消融基线，放开 `config.py` 中 MoE 对 `spacemoe` 等策略的限制 |
| **MoE 模型适配器** | `satlab/models/adapters/qwen3_moe.py` | 已实现 `Qwen3MoeStage`、`Qwen3MoeRouterStage`、`Qwen3MoeExpertStage`、`Qwen3MoeJoinStage`，支持 BF16（Brain Floating Point 16，16 位脑浮点数）/ FP16（16-bit Floating Point，16 位半精度浮点数）/ FP32（32-bit Floating Point，32 位单精度浮点数）按专家键值独立加载权重 | 1. 目前只支持拆分**单个**指定层 `moe.layer`，未提供“既聚合上一层专家输出、又立即对当前层做注意力与路由分发”的复合网关阶段类；<br>2. 需核对 Top-$K$（$K > 1$）下 `Qwen3MoeTopKRouter` 的 `norm_topk_prob` 与论文公式 (15) 重归一化权重的一致性 | **渐进扩展**：单层 EP（Expert Parallelism，专家并行）无需改适配器即可验证定理 1 专家映射；多层环向拆分时新增 `Qwen3MoeGatewayJoinStage` |
| **分布式推理运行时** | `satlab/inference/worker.py`<br>`satlab/observability/verify.py` | 异步 TCP（Transmission Control Protocol，传输控制协议）多连接：`gateway` 并行发送 `moe_dispatch`（至各激活专家）与 `moe_residual`（至 `join`），专家直发 `moe_result` 至 `join`，`join` 等齐后加权合并并回传 `moe_ack`；`verify.py` 已按 `top_k` 校验专家 token 数 | 1. 现有 `A(gateway) → E(expert) → J(join)` 拓扑精确对应论文单层路径 $\phi_\ell \to s \to \phi_{\ell+1}$；<br>2. 若扩展到多层连续 MoE 拆分（甚至全层环形拆分），需让 `worker.py` 支持同一节点同时扮演上一层的 `join` 与当前层的 `gateway` | **第一阶段零风险复用，第二阶段可选扩展多层链式角色** |

---

## 2. 三个关键机制的深度对齐分析

### 2.1 现有 `A → E → J` 数据流与论文 $\phi_\ell \to s \to \phi_{\ell+1}$ 的数学等价性

在当前项目的九星单层 MoE 实现（[`worker.py`](../../satellite-inference-main/satlab/inference/worker.py) 第 112–233 行）中：

- 网关星 `A`（S3）执行第 $\ell$ 层（L14）的 `input_layernorm`、带 KV（Key-Value，键值）缓存的 `self_attn`、残差相加得到 $\mathbf{h}$、`post_attention_layernorm` 得到 $\mathbf{z}$ 以及 `gate` 路由打分；
- `A` 只向**实际分配到至少 1 个 token 的激活专家**发送 `moe_dispatch`（这与论文中仅激活集合 $\hat{\mathcal{S}}_{\ell, n}$ 内的专家星产生通信与计算完全一致！未激活专家在当前 step 零负载、零等待）；
- 各激活专家星 `E` 计算单专家 MLP（Multilayer Perceptron，多层感知机）后**不回传 `A`，而是直接发往下一流水线阶段 `J`（S7）**；
- `J` 等待 `A` 直发的残差帧 `moe_residual` 与所有被激活专家的 `moe_result` 到齐后执行 `x = hidden + output`，随后继续执行下一层（L15）。

对比论文公式 (22)：

$$T_{\ell, s}^{\text{rou}}(n) = D_{\phi_\ell^\star, s}(n) + D_{s, \phi_{\ell+1}^\star}(n).$$

可以看到：**现有项目的 `A` 就是 $\phi_\ell$，`J` 就是 $\phi_{\ell+1}$，专家星 `E` 就是候选星 $s$**！并且：
- 在单次解码步（`n = 1`）中，`J` 实际合并开始时刻取决于 $\max\big(\text{残差 } A \to J \text{ 到达时刻},\ \max_{i \in \hat{\mathcal{S}}} (A \to s_i \text{ 分发} + s_i \text{ 计算} + s_i \to J \text{ 回传})\big)$；
- 由于最短路满足三角不等式 $D_{A, J}(n) \le D_{A, s_i}(n) + D_{s_i, J}(n)$ 且专家星还需额外执行 FFN 计算，瓶颈严格由最慢激活专家支路 $\max_{i \in \hat{\mathcal{S}}} \hat{\tau}_{\ell, i}^{(n)}$ 决定——**这与论文公式 (24) 的层瓶颈定义逐项吻合**。

### 2.2 现有 `cost.py` 时间加权路由代价与论文公式 (27) 期望路径时延的对齐

查看 [`satlab/planning/cost.py`](../../satellite-inference-main/satlab/planning/cost.py) 第 9–47 行的 `traffic(cfg, opt, pre_bytes, dec_bytes)`：

- 它遍历规划窗口 `[0, window_s]` 内步长为 `step_s` 的所有拓扑快照 `row`；
- 以快照持续时间占比 `weight = (finish - row["t_s"]) / horizon` 作为概率权重 $\alpha_n$（当等步长采样时 $\alpha_n = 1 / N_T$，与论文公式 (27) 完全一致）；
- 对每个时间槽调用 `routing_policy.next_hops()` 运行 Dijkstra 最短路，累加路径传播时延 `delay` 与瓶颈带宽传输时延 `8 * size / (1000 * rate)`（断连时计入 `outage_penalty_ms` 或 `inf`）。

因此，对于任意网关 $\phi_\ell$、候选专家星 $s$ 与下一阶段网关/汇聚星 $\phi_{\ell+1}$，候选星 $s$ 在单步 decode 下的期望路由时延可直接由 `costs = traffic(...)` 给出：

$$\bar{T}_{\ell, s}^{\text{rou}} = \text{costs}[\phi_\ell, s]_{\text{decode}} + \text{costs}[s, \phi_{\ell+1}]_{\text{decode}},$$

再加上候选星 $s$ 的单专家计算耗时 $T_{\ell, s}^{\text{cmp}}$（支持同构常数或从 `node_profiles.yaml` / `node_limits` 导出的逐星异构算力耗时），即得到定理 1 所需的 $\bar{\tau}_{\ell, s}$！

### 2.3 模型与专家激活频率的真实数据基础

- 论文实验使用 LLaMA-MoE-3.5B（32 层、8 专家/层、Top-2，FP16 权重约 13.4 GB）。
- 当前项目使用 `huihui-ai/Huihui-MoE-1B-A0.6B-SFT`（基于 `Qwen3MoeForCausalLM` 的 SFT（Supervised Fine-Tuning，监督微调）检查点，28 层、3 专家/层、Top-1，BF16 权重约 2.25 GB）。
- 更重要的是，在项目此前的九星 T2-12 实测（见 [`120313-moe-expert-parallel-changes.md`](../../satellite-inference-main/docs/120313-moe-expert-parallel-changes.md) 第 5.4 节）中已经观测到：**真实输入请求在 L14 上的三个专家激活次数为 `85 : 51 : 34`（对应经验激活概率 $P_0 = 0.50, P_1 = 0.30, P_2 = 0.20$），呈现显著异构性**！
- 此前九星配置 `moe.experts: [4, 5, 6]` 是按卫星 ID（Identifier，标识符）硬编码顺序绑定 `expert 0 → S4, expert 1 → S5, expert 2 → S6`，完全没有考虑各候选卫星在动态断链（T2-12 中 S5 经断链绕行达 4 跳 8.13 ms）或异构资源（`experiment-hetero.yaml` 中 `5-7` 固定延时 8 ms、`6-7` 叠加延时 6 ms，且 S5/S6 CPU（Central Processing Unit，中央处理器）配额仅 `500M`）下的期望路径时延差异！一旦接入 SpaceMoE 的定理 1 排序放置，就能在真实容器推理中把高频专家（50% 激活）自动放入低时延高算力卫星、把低频专家（20% 激活）放到慢路径卫星上，直接产出可实测对比的 TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，单 token 生成时延）与 `moe_combine.wait_ms` 收益。

---

## 3. 本机硬件边界与运行规模核算

根据 [`120820-satellite-resource-heterogeneity-changes.md`](../../satellite-inference-main/docs/120820-satellite-resource-heterogeneity-changes.md) 实测记录，本机 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 运行环境的物理上限为：

- **CPU 与主存**：AMD Ryzen 5 9600X（12 逻辑核），WSL 可用主存约 **15 GiB RAM（Random Access Memory，随机存取存储器）**；
- **GPU（Graphics Processing Unit，图形处理器）与显存**：单张 NVIDIA GeForce RTX 5060，**8 GB VRAM（Video Random Access Memory，显存）**（宿主机桌面已占约 1.5–1.6 GB，WSL 内多容器共享可用约 6.4–6.6 GB），不支持硬件级拆分，所有容器通过 `gpu_mode: shared` 共享同一张物理卡；
- **单容器开销**：每个运行 PyTorch + CUDA（Compute Unified Device Architecture，统一计算设备架构）上下文的卫星容器至少占用约 **350–500 MB 显存底座**（不含模型层权重）及约 **0.8–1.2 GiB 宿主主存**；9 个容器加载 `Huihui-MoE-1B-A0.6B-SFT` 时总显存已达约 **6.5 GB / 8 GB**，处于安全不发生 OOM（Out Of Memory，内存/显存溢出）的临界区间（极限约 **9–12 个活跃 PyTorch 容器**）。
- **容器隔离机制**：每个卫星容器的资源限制通过 Linux `cgroup`（Control Group，控制组）v2 施加，星间链路时延与带宽通过内核 `tc`（Traffic Control，流量控制）的 `netem`（Network Emulator，网络仿真器）与 `tbf`（Token Bucket Filter，令牌桶过滤器）实时模拟。

由此得出清晰的工程边界结论：

1. **为什么不能直接起 1056 个容器跑论文原尺寸实验？**
   288 个活跃模型进程（或 1056 个 OpenSN 容器）在单机 8 GB 显存 / 15 GiB 主存下无论用什么模型都会立即 OOM。论文自身的 1056 星实验同样是在给定模型推理计算量（36.3 TFLOPs（Tera Floating-Point Operations，万亿次浮点运算））与 `lm-evaluation-harness` 门控激活轨迹后，在**离散时间槽网络拓扑仿真器**上按公式 (21)–(25) 计算端到端 token 生成时延得到的。
2. **如何在当前项目中同时兼顾「真实容器分布式推理」与「论文千星规模算法复现」？**
   采用**同一套 SpaceMoE 算法核心 + 双执行后端**的设计：
   - **后端 A（真实 OpenSN 容器 + PyTorch 端到端推理，9–12 星规模）**：在 `satctl plan / up / run / verify` 中用 SpaceMoE 算法自动在候选星集合中选出中心网关并按定理 1 绑定专家（支持单层拆分 9–12 星，或可选 2–3 个环向子网 × 每子网 4 星 = 8–12 星的多层环向拆分；空闲中继星可不启动 PyTorch 进程仅保留轻量 OpenSN 路由容器，从而在 8 GB 显存内把物理网络拓扑扩大到 16–24 颗路由卫星而只激活 8–9 个 GPU 工作进程！）；
   - **后端 B（大规模星座离线评估与消融复现工具，支持 1056+ 星）**：复用完全相同的圆柱星座轨迹、角速率/空间天气断链、Dijkstra 最短路与 SpaceMoE 四策略放置模块，在纯 Python 下秒级完成 $33 \times 32 = 1056$ 星、32 层 × 8 专家、Top-2、200 时间槽的理论代理时延 $\bar{\tau}_{\text{c}}(\mathbf{X})$ 与蒙特卡洛端到端时延评估，完整复现论文表 II、图 6 与图 7 的消融对比与参数敏感性曲线。

> **亮点提示（空闲中继星零显存优化）**：在 SpaceMoE 中，星座总星数 $|\mathcal{V}|$ 往往远大于承载网关或专家的活跃星数 $L(I+1)$（例如论文 1056 星中仅有 288 颗承载子网模块，其余 768 颗仅做不解包的网络层令牌中继）。在我们的 OpenSN 真实容器部署中，**未被分配任何模型层的纯中继卫星（`role: relay`）根本不需要启动 Python/PyTorch/CUDA 进程**——只需由 OpenSN 创建轻量 Alpine/基础容器并安装 Linux IP 路由表与 `tc netem/tbf` 规则（每颗纯中继星占 **0 MB GPU 显存**、仅占约 **10–20 MB 主存**）！这一特性使本机 8 GB 显存在真实 OpenSN 网络下也能轻松跑出 **20–40 颗星的真实多跳圆柱网格星座**（其中 8–9 颗活跃星加载 GPU 权重，其余 12–30 颗星做真实 Linux 内核多跳激光中继）！
