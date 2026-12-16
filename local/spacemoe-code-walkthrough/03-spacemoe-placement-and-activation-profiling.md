# 模块三：专家激活概率校准与 SpaceMoE 双层放置求解器

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 20时

## 1. 模块定位与执行时机

本模块是论文 ***SpaceMoE: Realizing Distributed Mixture-of-Experts Inference over Space Networks*** 核心算法的数学大脑，包含**离线预校准**与**在线规划求解**两个先后衔接的阶段：

1. **实验前离线校准（执行一次即可复用）**：运行 [`tools/profile_moe_activations.py`](../../satellite-inference-main/tools/profile_moe_activations.py)，加载真实 MoE（Mixture of Experts，混合专家）检查点，在 8 条代表性提示词上运行完整前向并挂钩每一层路由器（Router），统计各层每个专家的边缘激活概率 $P_{\ell, i} = \Pr(i \in \widehat{S}_\ell)$，导出 `activation-profile-*.json`；
2. **每次 `plan`/`up`/`run` 时自动求解**：在模块一 [`config.py:L312`](../../satellite-inference-main/satlab/config.py#L312) 中调用 [`planner.py:choose()`](../../satellite-inference-main/satlab/planning/planner.py#L17-L22)，当策略属于 `("spacemoe", "rand_intra_cg", "rand_intra", "rand_place")` 时分发至 [`spacemoe.py:plan_pipeline_spacemoe()`](../../satellite-inference-main/satlab/planning/strategies/spacemoe.py#L594-L804)，输出每个流水线阶段和每个专家所映射的物理卫星编号、全部 48 星角色表 `roles` 及代理时延指标 `spacemoe_metrics`。

- **上游输入**：模型元信息 `meta`（层数、隐藏维、专家数 $I$、Top-$K$）、阶段层数 `layers`、模块二产生的动态拓扑快照流、激活概率校准文件 `activation_profile`（或内联 `activation_probs`）。
- **下游输出**：完整的 `partition_plan` 字典，回填至 `cfg` 后交给模块四执行容器与网络资源映射。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **采集真实路由偏斜先验**：真实 MoE 模型（尤其 `TinyMoE-100m-2x8` 第 5 层冷热比达 `25.6×`）各专家被选中的概率极不均衡；不校准而盲目假设均匀分布会丧失定理 1 的排序收益。
2. **PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）统计建模与精确 $\mathcal{O}(IK)$ 动态规划代理目标**：Top-$K$ 路由本质上是对 $I$ 个专家做无放回抽样，单层耗时取决于被激活的 $K$ 个专家中**最慢那条路径**（同步木桶效应）。模块通过 PPSWOR 与初等对称多项式 DP（Dynamic Programming，动态规划）在 $\mathcal{O}(IK)$ 时间内精确求解代理期望时延，避免 $\binom{I}{K}$ 组合爆炸。
3. **两级解耦放置算法（Inter-Layer + Intra-Layer）**：
   - **层间（Inter-Layer）**：沿圆柱网格同轨方向划出互斥环形子网，在每个子网内选出几何中心星作为流水线阶段/网关星（非网格图则自动退化为图中心点 Graph Medoid）；
   - **层内（Intra-Layer，定理 1）**：基于 Linux 内核 IP（Internet Protocol，网际协议）FIB（Forwarding Information Base，转发表）实际最短路计算每个候选卫星的期望往返时延 $\bar{\tau}(s)$，再把激活概率最高的专家一一配对到路径时延最短的卫星上。
4. **同口径四策略对照**：在同一套代价函数与候选池接口下实现 `spacemoe`、`rand_intra_cg`（固定中心网关、层内随机）、`rand_intra`（子网内随机网关、层内随机）与 `rand_place`（全星座完全随机）。

### 2.2 明确不做什么

- **刻意不实现论文第 VI-B 节单星多专家扩展（$N_E \ge 2$）**：每颗活跃卫星严格只承载 1 个网关/流水线段或 1 个专家 FFN（Feed-Forward Network，前馈网络），其余卫星保持 `relay` 角色；
- 不在本函数内修改层切分边界 `layers`（`layers` 由配置或 `default_moe_stage_layers()` 预先给定，SpaceMoE 专注解决“把已切分好的阶段和专家放到星座哪几颗星上”）。

---

## 3. 源码级实现详解

### 3.1 专家激活概率离线采集：[`tools/profile_moe_activations.py`](../../satellite-inference-main/tools/profile_moe_activations.py#L30-L125)

1. **单进程整模型离线加载（L48–L49）**：所谓“离线采集”是指在真正部署 48 星容器之前，不启动 OpenSN、不经跨星网络通信，直接以 `layers: [num_layers]` 调用 `load_stage(kind, "pipeline", 1, 1, ...)` 在单张 GPU（Graphics Processing Unit，图形处理器）上一次性加载完整模型跑一遍统计，并将结果固化为 JSON（JavaScript Object Notation，JavaScript 对象表示法）文件供后续所有 `plan`/`run` 复用。此处代码按 `config.json` 中的**架构标识 `model_type`** 区分 `mixtral` 或 `qwen3_moe`（本项目使用的 `Isotonic/TinyMixtral-4x248M-MoE` 与 `FlameF0X/TinyMoE-100m-2x8-ultrachat` 均为具体权重名，底层架构 `model_type` 均为 `mixtral`；九星历史模型 `Huihui-MoE-1B-A0.6B-SFT` 架构为 `qwen3_moe`）；
2. **无侵入前向钩子注册（L60–L79）**：遍历每一层解码器，找到 `layer_mod.block_sparse_moe.gate`（或 `mlp.gate`），注册 PyTorch `register_forward_hook`。每次路由器前向返回 `(router_logits, scores, indices)`，钩子取 `indices = outputs[2]`（形状 `[n_tok, top_k]`），按 `phase`（`all`/`prefill`/`decode`）累加每个专家命中次数 `counts[layer][exp_id]` 与总 token 数 `tokens_seen[layer]`；
3. **边缘激活概率定义（L105–L107）**：
   - `probabilities[i] = counts[i] / tokens_seen`：即每个 token 选中专家 $i$ 的边缘概率 $P_i \in [0, 1]$，严格满足 $\sum_{i=0}^{I-1} P_i = K$（Top-2 下求和等于 `2.0`）；
   - `shares[i] = counts[i] / sum(counts)`：归一化负载份额（求和等于 `1.0`），便于直观观察冷热占比。
4. **本轮离线校准样本量与实测一致性**：脚本默认使用内置的 **8 条跨领域校准提示词**（`DEFAULT_CALIBRATION_PROMPTS`，L18–L27，每条 `max_new_tokens: 24`，统计全部 Prefill + Decode 阶段 `phase: "all"`），两款模型实测统计量如下：

   | 模型（架构均为 `mixtral`） | 校准提示词数 | 每层总 token 样本量 | Top-2 路由决策总次 | 拆分层各专家命中次数与线上验证 |
   | --- | :---: | :---: | :---: | --- |
   | `TinyMixtral-4x248M-MoE` | 8 条 | **561** | **1122 次** | 第 9 层 `[397, 409, 143, 173]`（排序 `E1 > E0 > E3 > E2`，与 48 星线上实测 `131 > 112 > 60 > 39` 完全一致） |
   | `TinyMoE-100m-2x8-ultrachat` | 8 条 | **608** | **1216 次** | 第 5 层 `[90, 17, 186, 66, 131, 71, 220, 435]`（前三 `E7 > E6 > E2`，与 48 星线上实测 `128 > 73 > 51` 完全一致） |

   *注：`TinyMoE` 多出的 47 个 token 来自其分词器自带的对话模板角色标记；若需在更大规模语料上重新校准，可通过 `--requests <自定义JSONL>`（JSONL（JSON Lines，行分隔 JSON 格式））与 `--max-new-tokens` 传入任意样本集。*

### 3.2 PPSWOR 数学引擎与 $\mathcal{O}(IK)$ 代理时延 DP：[`satlab/planning/strategies/spacemoe.py`](../../satellite-inference-main/satlab/planning/strategies/spacemoe.py#L15-L120)

| 函数（行号） | 对应论文公式 | 算法实现要点与复杂度 |
| --- | --- | --- |
| `elementary_symmetric_dp(weights, top_k)`（L15–L30） | 初等对称多项式 $e_k(\mathbf{w})$ | 二维表 `dp[m][k]` 表示前 $m$ 个权重中任选 $k$ 个乘积之和，递推式 `dp[m][k] = dp[m-1][k] + w[m-1] * dp[m-1][k-1]`，时间复杂度 $\mathcal{O}(IK)$ |
| `marginal_activation_probs(weights, top_k)`（L33–L47） | 论文式 (14)：$P_i = 1 - \frac{e_K(\mathbf{w}_{-i})}{e_K(\mathbf{w})}$ | 对每个 $i$ 剔除 $w_i$ 后重算 $e_K$，精确给出 PPSWOR 边缘包含概率 |
| `fit_ppswor_weights(probs, top_k, iterations=40)`（L50–L74） | 边缘概率反演权重 $\mathbf{w}$ | 先将输入 `probs` 缩放到 $\sum P_i = K$；以比值 $w_i^{(0)} \propto \frac{P_i}{1 - P_i}$ 初始化，再用 40 轮乘法不动点迭代 $w_i \leftarrow w_i \cdot (P_i^{\text{target}} / P_i^{\text{cur}})$ 归一化收敛，拟合误差 `< 1e-6` |
| `sample_ppswor_subset(weights, top_k, rng)`（L77–L95） | 论文式 (12) 精确无拒绝采样 | 逆序遍历 $m = I \dots 1$，以条件概率 $\frac{w_m e_{\text{need}-1}(w_{1..m-1})}{e_{\text{need}}(w_{1..m})}$ 决定是否选中第 $m$ 个专家，单次采样严格 $\mathcal{O}(IK)$ 且零拒绝 |
| `surrogate_layer_latency_dp(assigned_latencies, weights, top_k)`（L98–L120） | 论文引理 1/2、式 (37)/(40) | 将专家按其承载星的期望路径时延 $\bar{\tau}_{(1)} \le \dots \le \bar{\tau}_{(I)}$ 升序排列，利用非负随机变量期望尾积分公式 $\mathbb{E}[\max] = \sum_{s=1}^I \left(1 - \frac{e_K(w_{\pi(1..s-1)})}{e_K(\mathbf{w})}\right)(\bar{\tau}_{(s)} - \bar{\tau}_{(s-1)})$ 精确求得单层代理时延 |

### 3.3 层间子网切分与中心网关选举（L123–L173）

1. **`partition_ring_subnets(grid, num_subnets)`（L123–L141，对应论文式 17）**：
   - 将 $N_x \times N_y$ 圆柱网格沿同轨环方向（$y$ 轴）均分为 `num_subnets` 个互不相交的环形子网，每块宽度 $y_\Delta = \lfloor N_y / \text{num\_subnets} \rfloor$；
   - 第 $l$ 个子网包含所有轨道面 $x \in [0, N_x-1]$ 中 $y \in [(l-1)y_\Delta, l y_\Delta - 1]$ 的卫星。
   - **48 星（`6×8`）示例推演**：
     - `TinyMixtral`（`layers=[4,4,1,3]`，4 阶段）：$N_y=8, \text{num\_subnets}=4 \Rightarrow y_\Delta = 2$，4 个子网分别占 $y \in \{0,1\}, \{2,3\}, \{4,5\}, \{6,7\}$，每块 12 颗星；
     - `TinyMoE-8e`（`layers=[4,1,5]`，3 阶段）：$N_y=8, \text{num\_subnets}=3 \Rightarrow y_\Delta = \lfloor 8/3 \rfloor = 2$，3 个子网分别占 $y \in \{0,1\}, \{2,3\}, \{4,5\}$，每块 12 颗星！
2. **`central_gateway_in_subnet(grid, subnet_idx, y_delta)`（L144–L150，对应论文式 18）**：
   - 闭式坐标 $\phi_l^\star = \left(\lfloor N_x/2 \rfloor, (l-1)y_\Delta + \lfloor (y_\Delta - 1)/2 \rfloor\right)$。
   - **为什么选 $x_c = \lfloor N_x / 2 \rfloor$？** 因为 `seam=True` 时 $x=0$ 与 $x=N_x-1$ 之间是接缝（无跨缝链路），选在轨道面正中央可最大化向左右两侧对称扩展的 1 跳/2 跳邻轨专家候选池，同时所有阶段的网关落在同一轨道面 $x_c$ 上，段间主干传输只需沿稳定的同轨链路推进！
   - **48 星精确落点**：$N_x=6 \Rightarrow x_c = 3$，`TinyMixtral` 的 4 个阶段星为 `(3,0),(3,2),(3,4),(3,6)` 即 **`[25, 27, 29, 31]`**（沿 8 星同轨环均匀各隔 2 跳！）；`TinyMoE-8e` 的 3 个阶段星为 `(3,0),(3,2),(3,4)` 即 **`[25, 27, 29]`**！
3. **`graph_medoid_gateway()`（L153–L172）**：当输入是非圆柱网格的自定义图拓扑时，自动回退为最小化到全部候选节点期望距离之和的图中心点。

### 3.4 与真实 Linux 内核路由对齐的期望路径时延：`_ip_fib_expected_decode_ms()`（L547–L591）

这是工程落地中极其关键的一步：为了消除“离线规划算的路由”与“容器里真实跑的路由”之间的偏差，本函数**直接调用模块四的 `routing_policy.next_hops()`**！
- 对规划窗口 `[0, window_s]` 内的每个拓扑快照，同步更新 `hashlib.sha256()`（形成 `trace_sha256` 供冻结期防篡改比对）；
- 计算该快照覆盖时间权重 $w_t = (t_{\text{next}} - t) / W$；
- 对每对节点 `(src, dst)`，沿着 `next_hops` 给出的 Linux FIB 真实转发路径逐跳累加传播时延，并记录沿途最小瓶颈带宽 `bottleneck_mbps`，加上单 token 隐藏态发送时延 $\frac{8 \cdot \text{dec\_bytes}}{1000 \cdot \text{bottleneck\_mbps}}$（对 BF16（Brain Floating Point 16，16 位脑浮点数）`hidden_size=1024` 为 `2048 B`）；若快照中不可达则计入 `outage_penalty_ms`（默认 `500 ms`）并累计 `unavailable[src, dst]`。

### 3.5 可部署规划主入口：`plan_pipeline_spacemoe()`（L594–L804）

严格按以下 7 步执行：
1. **定位拆分层网关阶段（L611–L613）**：`find_gateway_stage_index(layers, split_layer)` 确认 `layers` 中存在恰好独占第 `split_layer` 层的 1 层阶段作为 `gw_idx`，其紧邻下一段 `gw_idx + 1` 为 `join_idx`；随后调用 `load_layer_activation_probs()` 加载激活概率（优先级：内联 `activation_probs` > 校准文件 `activation_profile` > 均匀回退）；
2. **计算全网期望解码时延矩阵（L623–L627）**：调用 `_ip_fib_expected_decode_ms()`；若提供了 `node_profiles.yaml`，还会额外按 `0.5 * decode_ms_per_layer` 计入异构单星计算耗时（L630–L638）；
3. **四策略阶段星与候选专家池构建（L643–L688）**：
   - `rand_place`：从全星座 $1 \dots N$ 随机无放回抽样 `stage_count + num_experts` 颗星；
   - `spacemoe` / `rand_intra_cg`：所有阶段星取各环形子网中心星 `central_gateway_in_subnet()`；
   - `rand_intra`：每个环形子网内随机选 1 颗阶段星；
   - **候选池溢出扩展（L664–L671）**：优先取网关所在子网的空闲卫星；若子网太窄导致空闲星少于 `num_experts`（在 `6×8` 网格中，`TinyMixtral` 与 `TinyMoE-8e` 网关子网均为 12 星减 1 个网关剩 11 颗空闲星，覆盖 4 专家与 8 专家均绰绰有余），自动向外扩展至相邻合并子网乃至全星座。
4. **计算每颗候选星的综合路径时延（L693–L696）**：
   $$\bar{\tau}(s) = \text{expected\_xfer}[\text{gateway}, s] + \text{cmp\_ms}(s) + \text{expected\_xfer}[s, \text{join}]$$
5. **定理 1 专家—卫星映射：`solve_intra_layer_experts()`（L206–L246，L698–L707）**：
   - 将候选星按 `expected_path_ms[s]` 升序排序取前 $I$ 颗；将专家按 `activation_probs[i]` 降序排序；
   - `spacemoe` 将排序后的一一配对（**最热专家配最短路径星**）；`rand_intra_cg` / `rand_intra` 则用固定种子 `placement_seed` 在同一候选池内随机抽样 `rng.sample(pool, num_experts)`；
6. **计算两项代理指标（L709–L719）**：
   - `surrogate_moe_layer_ms`：调用 `surrogate_layer_latency_dp()` 算出拆分层期望同步时延；
   - `backbone_ring_decode_ms`：累加除 `gateway→join` 以外所有相邻主干阶段（含末段回到入口星）的期望解码传输时延；
7. **装配角色表与完整计划产物（L721–L804）**：默认所有卫星标为 `"relay"`，再把 `stage_order` 标为 `"pipeline"`，覆写 `"gateway"`、`"join"` 和 `"expert"`，封装为含 `stages`、`expert_stages`、`spacemoe_metrics`、`trace_sha256`、`activation_profile_sha256` 的 JSON 可序列化字典返回。

---

## 4. 实际运行效果与真实产物样例

以 48 星（`6×8, H=550 km, raan_span_deg=90°`）`TinyMixtral-4x248M-MoE`（`180 s` 窗口，第 9 层概率 `[0.7077, 0.7291, 0.2549, 0.3084]`）为例，`plan_pipeline_spacemoe()` 在不到 1 秒内为四组策略输出如下精确放置方案：

| 策略 | `stage_order` | 专家映射 `[E0, E1, E2, E3]` | `surrogate_moe_layer_ms` | `backbone_ring_decode_ms` | 规划总路由 `estimated_token_route_ms` | 48 星实测稳态 TPOT（Time Per Output Token，单 token 生成时延） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `spacemoe` | `[25, 27, 29, 31]` | **`[22, 30, 37, 21]`** | **47.71 ms** | **110.45 ms** | **158.16 ms** | **213.7 ms** |
| `rand_intra_cg` | `[25, 27, 29, 31]` | `[46, 6, 5, 21]` | 68.40 ms | 110.45 ms | 178.85 ms | 270.2 ms |
| `rand_intra` | `[41, 4, 5, 48]` | `[22, 21, 45, 14]` | 84.81 ms | 116.90 ms | 201.71 ms | 276.2 ms |
| `rand_place` | `[41, 8, 2, 18]` | `[16, 15, 9, 7]` | 113.02 ms | 124.93 ms | 237.95 ms | 305.5 ms |

可以看到，在 `6×8` 网格下两款模型均触发了精妙的**“同轨零绕路桥接星”效应**：
- 在 4 专家 `TinyMixtral`（`[25, 27, 29, 31]`）上，网关 `S29` 与合并星 `S31` 之间正好夹着空闲星 **`S30`**（路径 `35.67 ms`，全池最短），`spacemoe` 直接把最热专家 E1（`p = 0.7291`）放到 `S30` 上，并把次热 E0 放到邻轨仅 1 短跳外的 `S22`（`45.41 ms`）；
- 在 8 专家 `TinyMoE-100m-2x8-ultrachat`（`[25, 27, 29]`，第 5 层最热 E7 概率 `0.7155`）上，网关 `S27` 与合并星 `S29` 之间恰好隔着空闲卫星 **`S28`**，`spacemoe` 自动算得 `S28` 期望路径仅 **`38.29 ms`**（全池最短），把最热专家 E7 精准放到了 `S28` 上，把整层代理时延从 `rand_intra_cg` 的 `67.87 ms` 压至 **`48.62 ms`**（相对 `rand_place` 的 `132.20 ms` 降低 **`2.72×`**）！

---

## 5. 常见疑问解答（FAQ）

1. **为什么 `solve_intra_layer_experts()` 里只靠排序就能保证全局最优，不需要求解整数规划或匈牙利算法？**
   这就是 SpaceMoE 论文定理 1（Theorem 1）的数学威力：当单层时延取被激活 Top-$K$ 专家的**最大值**（而非加权和）且路由服从 PPSWOR 时，引理 1–2 证明了任意“低概率专家占短路径、高概率专家占长路径”的逆序对，在互换两者位置后严格降低尾分布函数 $1 - e_K(\dots)/e_K(\mathbf{w})$。因此“按概率降序与按期望路径升序逐一配对”就是唯一的全局最优解（已在 `tests/spacemoe/check_spacemoe_math.py` 中对 $6! = 720$ 全排列穷举验证）。
2. **`plan_pipeline_spacemoe()` 和 `plan_full_constellation_spacemoe()` 有什么区别？**
   两者共用同一套 PPSWOR 数学引擎、环形子网切分与定理 1 求解核心；区别在于：
   - `plan_pipeline_spacemoe()` 服务于真实可部署的 `satctl run`（单层拆分 + 前后流水线段 + 精确按 Linux IP FIB 逐跳追踪瓶颈带宽）；
   - `plan_full_constellation_spacemoe()` 服务于模块九的 1056 星离线仿真（全部 32 个 MoE 层逐层链式衔接，用单源 Dijkstra 批量算 `gw→sat` 和 `sat→next_gw` 提速百倍）。
3. **如果激活概率文件在 `plan` 之后被人手动改过怎么办？**
   `load_layer_activation_probs()` 会计算文件字节的 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）并写入 `partition_plan["activation_profile_sha256"]`，模块七冻结归档时（`experiment.py:L58-L60`）会重新计算并强校验，发现篡改立即拒绝运行。
