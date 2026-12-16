# 模块九：1056 星千星级离线评测器、四维参数扫描与单元测试体系

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

受限于单台宿主机 8 GB GPU（Graphics Processing Unit，图形处理器）与 32 GB RAM（Random Access Memory，随机存取存储器），真实 Docker 容器实验在 48 星规模（单拆分层）完成系统闭环验证；而为了**完整复现 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）论文中 1056 星（33×32）、全部 $L=32$ 个 MoE（Mixture of Experts，混合专家）层、以及四维网络参数扫描（论文图 7）的大规模结论**，本模块作为独立离线支路，直接复用模块二的空间物理层与模块三的求解器在纯 CPU（Central Processing Unit，中央处理器）上运行大规模仿真与全套单元测试：

```text
tools/eval_spacemoe_constellation.py
  ├─ build_constellation_snapshots() ──► 复用模块二 orbits.py + topology.py + trace.py (288~2080 星 × 60~200 时隙)
  ├─ zipf_activation_probs()         ──► 构造 32 层偏斜激活分布并错位排列专家编号
  ├─ plan_full_constellation_spacemoe()  (spacemoe.py:L249-L397)  ──► 求解 32 层四策略放置与 DP 代理时延
  └─ evaluate_monte_carlo_e2e_ms()       (spacemoe.py:L400-L463)  ──► 400 次 PPSWOR + 随机时隙端到端蒙特卡洛评估
```

- **触发方式**：`.\satellite-inference-main\scripts\satlab.ps1 spacemoe-eval "--slots 60 --samples 400 --sweep all"`，或直接运行 4 个 `tests/spacemoe/check_*.py`。
- **输出产物**：控制台格式化对比表，以及可选导出的结构化 JSON（JavaScript Object Notation，JavaScript 对象表示法）与 CSV（Comma-Separated Values，逗号分隔值）数据文件（如 `runtime/spacemoe-eval/sweep.json`、`sweep.csv`）。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **千星级全 32 层链式 MoE 放置与加速比评测**：在 `1056/33/13`（乃至 `2080/65/27`）极轨星座上，为全部 32 层每层 8 个专家（共 `32 × (1 + 8) = 288` 个活跃模块）求解完整两级放置方案，计算单 token 穿过全部 32 层的 E2E（End-to-End，端到端）生成耗时。
2. **四维空间网络敏感性扫描（对应论文图 7(a)–(d)）**：一键扫描轨道高度（`550→12000 km`）、星座规模（`288→2080` 星）、空间天气存活率（`75%→100%`）与激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率阈值（`0.04→0.16 deg/s`），验证四组策略在所有维度的单调性与代理误差。
3. **全栈回归与数学正确性护城河**：通过 4 套聚焦的单元/集成测试脚本，在几十秒内覆盖“极轨几何与空间天气 → 定理 1 穷举最优性与 PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）抽样 → Mixtral Top-2 GPU 数值等价 → 48 星规划、零显存中继与 `verify()` 闭环”。

### 2.2 明确不做什么

- 不拉起 Docker 容器或执行真实模型权重前向（单层计算耗时取论文实测常数 `gateway_cmp_ms = 11.0 ms`、`expert_cmp_ms = 13.4 ms`，专注在大规模星间路由拓扑维度做百倍提速评估）。

---

## 3. 源码级实现详解

### 3.1 1056 星全星座双层求解与蒙特卡洛引擎：[`satlab/planning/strategies/spacemoe.py`](../../satellite-inference-main/satlab/planning/strategies/spacemoe.py#L249-L463)

#### 1) `plan_full_constellation_spacemoe()`（L249–L397）
1. **层间环形子网与网关选举（L273–L299）**：
   - `rand_place`：从 1056 颗星中一次性随机无放回抽取 `32 × 9 = 288` 颗星作为全部 32 层的网关与专家；
   - `spacemoe` / `rand_intra_cg`：用 `partition_ring_subnets(spec, 32)` 把 `33×32` 网格沿 $y$ 轴切为 32 个互斥子网（每子网恰好 33 颗星，对应同一相位环跨全部 33 个轨道面），每层取几何中心坐标 `(16, l-1)` 作为中心网关；
   - `rand_intra`：同样划分 32 个子网，但在每个子网 33 颗星内随机选 1 颗网关。
2. **百倍提速的网关单源 Dijkstra 预计算（L301–L314）**：
   - 若对 1056 颗星算全点对最短路需要 $1056$ 次 Dijkstra/时隙；但 SpaceMoE 每层路径仅涉及 `gw_curr → sat` 和 `sat → gw_next`（无向图对称即 `gw_next → sat`）！
   - 因此每时隙**只需以 32 个唯一网关为源点跑 32 次 `single_source_dijkstra_ms()`**（计算量直接压缩 **33 倍**！），结果缓存在 `gw_dist_slots[slot_idx][gw]` 中供后续 32 层规划与蒙特卡洛评估直接查表复用。
3. **逐层期望路径与定理 1 专家放置（L323–L384）**：
   - 对第 $\ell$ 层（下一层网关 `gw_next = gateways[(l_idx + 1) % num_layers]`）候选池中的每颗空闲星 $s$，跨全部 $M$ 个时隙求期望分支耗时：
     $$\bar{\tau}_\ell(s) = \frac{1}{M} \sum_{t=1}^M \Big( T_{\text{gw}}^{\text{cmp}} + T_{\text{ex}}^{\text{cmp}}(s) + \mathbf{1}_{\text{连通}}(D_{g_\ell, s}^{(t)} + D_{s, g_{\ell+1}}^{(t)}) + \mathbf{1}_{\text{断连}} T_{\text{penalty}} \Big)$$
   - 调用 `solve_intra_layer_experts()` 按定理 1 或随机策略分配 8 个专家，并用 `surrogate_layer_latency_dp()` 累加全部 32 层代理总时延 `total_surrogate_token_ms`。

#### 2) `evaluate_monte_carlo_e2e_ms()`（L400–L463，对应论文式 24–25）
- 不使用 Jensen 近似，而是严格按真实物理过程做 `num_samples`（默认 `400`）次独立蒙特卡洛模拟：
  1. 随机抽取一个轨道时隙 `slot_idx`；
  2. 依次穿越第 `1..32` 层，在每一层调用 `sample_ppswor_subset(weights, top_k=2, rng)` 精确抽取 Top-2 激活专家集合 $\widehat{S}_\ell$；
  3. 查表取该时隙下这 2 个激活专家分支的**瞬时最大值** `slowest = max(gateway_cmp_ms + expert_cmp_ms + rou_i)`，累加 32 层得到单 token 真实 E2E 延迟；
  4. 最终汇总 `mean_e2e_token_ms`、`mean_e2e_token_s` 及逐层均值/标准差。

### 3.2 千星参数扫描驱动：[`tools/eval_spacemoe_constellation.py`](../../satellite-inference-main/tools/eval_spacemoe_constellation.py#L1-L276)

- **`orbital_period_s(altitude_km)`（L24–L26）**：按开普勒第三定律 $T = 2\pi\sqrt{(R_E + H)^3 / \mu}$ 自动计算任意轨道高度的完整轨道周期（$550\text{ km}$ 约 `5739 s`，$12000\text{ km}$ 约 `25008 s`），再均分为 `num_slots` 个采样时隙；
- **`zipf_activation_probs()`（L29–L41）**：以 Zipf 权重 $w_i \propto (i+1)^{-\alpha}$（默认 $\alpha = 1.35$）算出边缘概率，并在每一层做确定性循环移位 `shift = (l_idx * 3 + 1) % num_experts`，防止专家编号天然有序导致作弊；
- **`build_constellation_snapshots()`（L44–L87）**：按高度动态放大最大建链弦长 `max_chord_km = 2.5 * (EARTH_KM + altitude_km)`（确保高轨 $12000\text{ km}$ 不被低轨距离门限误杀），调用模块二 `snapshots()` 生成完整时隙图；
- **四维扫描编排（`main()` L193–L238）**：
  - `altitude`：`550 / 2000 / 6000 / 12000 km`；
  - `constellation`：`288 (9×32) / 544 (17×32) / 1056 (33×32) / 2080 (65×32)`；
  - `weather`：`75% / 85% / 95% / 100%`；
  - `angular_rate`：`0.04 / 0.08 / 0.12 / 0.16 deg/s`。

### 3.3 四套离线单元测试体系：[`tests/spacemoe/`](../../satellite-inference-main/tests/spacemoe/)

| 测试文件 | 核心断言与覆盖边界 |
| --- | --- |
| [`check_cylindrical_topology.py`](../../satellite-inference-main/tests/spacemoe/check_cylindrical_topology.py) | ① 校验 `6×8` 圆柱网格 `seam=True` 精确 `88` 边（边界轨道面度数 3、内部度数 4、跨缝无边）与 `seam=False` `96` 边；② 用中心有限差分验证 `state_vector()` 解析速度误差 `< 1e-7`；③ 验证 `1056/33/13` 理想态精确 `2080` 边，启用 `0.12` 与 `0.08 deg/s` PAT 后有效边数严格递增收缩；④ 验证 `blake2b` 空间天气哈希跨运行 100% 确定且 5000 次抽样频率收敛至 `0.95 ± 0.015`。 |
| [`check_spacemoe_math.py`](../../satellite-inference-main/tests/spacemoe/check_spacemoe_math.py) | ① 在 `K=1, 2, 3` 多组非均匀权重下，验证 `marginal_activation_probs` 单调性、`sum(P) == K` 与 `fit_ppswor_weights` 反演误差 `< 1e-4`；② 穷举全部 $I!$ 排列（最高 $6! = 720$ 种），断言 $\mathcal{O}(IK)$ DP（Dynamic Programming，动态规划）与暴力枚举 $\binom{I}{K}$ 差值 `< 1e-11` 且定理 1 排序解严格等于全局最小值；③ 20000 次无放回采样验证频率收敛；④ 在 144 星 8 层小星座上断言 `RandPlace > RandIntra > RandIntra-CG > SpaceMoE`。 |
| [`check_mixtral_adapter.py`](../../satellite-inference-main/tests/spacemoe/check_mixtral_adapter.py) | 在临时目录构造合成 4 层 4 专家 Top-2 `Mixtral` 检查点（真实 `safetensors` 键名），同时运行单进程全 4 层 `MixtralStage` 与分布式 `Stage 1 + RouterStage + 4 × ExpertStage + JoinStage` 完成 Prefill + 6 步 Decode，验证 Top-2 权重归一化求和为 `1.0`、每步路由 token 数精确为 `2n`、且全部 7 个生成 token 100% 逐 token 一致。 |
| [`check_spacemoe_plan_verify.py`](../../satellite-inference-main/tests/spacemoe/check_spacemoe_plan_verify.py) | ① 验证双字节回环地址 `ip(256) == bus(256) == "10.251.1.0"`、`ip(1056) == "10.251.4.32"`；② 在 48 星（`6×8, H=550 km, raan_span_deg=90°`）配置上全跑四策略，断言 40 颗 `relay` 的 `gpu == ""`、`memory_byte == "128M"`、`cpuset == "unpinned"`，断言 `spacemoe` 满足定理 1 单调性且代理时延 $\le$ `rand_intra_cg`；③ 合成完整 48 星 Top-2 事件日志，验证 `verify()` 通过且正确输出 `active_satellites: 8, relay_satellites: 40`；④ 加载实盘 `examples/local-rtx4060-spacemoe-48sat/` 校验 88 条候选边全轨道周期零地球遮挡、距离 `<= 6000 km` 以及 PAT（`0.10 deg/s`）仅断开高纬邻轨、48 条同轨边 100% 存活。 |

---

## 4. 实际运行效果与真实产物样例

在 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）中运行 `eval_spacemoe_constellation.py --slots 60 --samples 400 --sweep all`（共 17 个场景 × 4 策略 = 68 次大规模求解与蒙特卡洛评估，总耗时仅 **`61.2 秒`**），代表性实测产出如下（完整 17 点全表见 [SpaceMoE 实验记录与深度分析](../../satellite-inference-main/docs/121011-spacemoe-test-record.md#61-基准与四维扫描数据全表)）：

| 典型场景 | 星座参数 | RandPlace (s) | RandIntra (s) | RandIntra-CG (s) | **SpaceMoE (s)** | DP 代理误差 | 相对 RandPlace 加速 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 论文默认 200 时隙 | `1056/33/13, 550 km` | 5.995 | 4.894 | 4.067 | **1.642** | 1.40% | **3.65×** |
| 巨型星座扩容 | `2080/65/27, 550 km` | 7.229 | 5.452 | 4.831 | **1.337** | 0.37% | **5.41×** |
| 中高轨放大场景 | `1056/33/13, 12000 km` | 13.415 | 9.987 | 8.230 | **2.645** | 0.53% | **5.07×** |
| 恶劣空间天气 | `1056/33/13, Psw=0.75` | 7.071 | 6.165 | 5.283 | **2.543** | 5.66% | **2.78×** |

---

## 5. 常见疑问解答（FAQ）

1. **为什么 1056 星离线评测里的单 token 耗时是 `1.64 s`，而 48 星真实容器里的单 token 稳态 TPOT（Time Per Output Token，单 token 生成时延）只要 `0.21 s`？**
   因为 1056 星评测模拟的是**全部 32 个 MoE 层每一层都跨星拆分专家并通信同步**（32 次星间路由往返 + 32 次网关与专家计算），而 48 星真实容器实验仅在 12 层 `TinyMixtral` 中拆分了第 9 层这 **1 个** MoE 层（其余 11 层在 4 颗流水线卫星本地执行），因此真实容器单步通信次数远少于 32 层全拆分；若按单拆分层换算，48 星实测的每层网络收益比例与千星离线评估高度吻合。
2. **在 `los_0.04deg_s` 参数点为什么四个策略全部输出完全相同的 `8.781 s`？是不是代码出错了？**
   完全正确，这是真实的物理相变现象！在 $H = 550\text{ km}$ 的 `1056/33/13` 星座上，绝大部分邻轨星间链路的瞬时 LoS 角速率都高于 `0.04 deg/s`，导致全部 32 个轨道面之间的邻轨链路几乎全断、星座退化为 33 条互不连通的孤立轨道环；于是所有跨轨道面的专家路径在所有策略下均不可达并统一触发 `outage_penalty_ms = 250 ms` 惩罚上界（`32 × (11.0 + 13.4 + 250.0) ≈ 8781 ms = 8.781 s`）。当阈值放宽到 `0.08 deg/s` 及以上时，邻轨恢复连通，SpaceMoE 立刻显现 `3.40×–3.73×` 加速优势。
3. **如何把千星离线评测器改造成评估自己的真实模型激活分布（比如用真实统计出来的 32 层概率替代 Zipf 合成分布）？**
   只需把 [`eval_spacemoe_constellation.py:L122`](../../satellite-inference-main/tools/eval_spacemoe_constellation.py#L122) 的 `zipf_activation_probs(...)` 替换为从 `tools/profile_moe_activations.py` 导出的 JSON 文件读取各层 `probabilities` 列表即可，`plan_full_constellation_spacemoe()` 和 `evaluate_monte_carlo_e2e_ms()` 无需修改任何一行代码！
