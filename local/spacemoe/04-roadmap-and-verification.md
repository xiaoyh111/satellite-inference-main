# 04 — 分阶段实施路线图、实验矩阵与待确认决策

本文制定在 `satellite-inference-main` 中落地 SpaceMoE 算法的分阶段实施步骤、逐文件变更清单、测试验收标准，并列出动手修改项目源码前建议确认的工程决策。

---

## 1. 分阶段落地路线图（Phased Roadmap）

建议按**由浅入深、每步均可独立测试与 Git 提交**的四个阶段推进：

### Phase 1：空间网络物理拓扑扩展与 SpaceMoE 核心求解器（纯 Python，零容器风险）

- **目标**：实现论文第 II、IV、V 节的完整星座拓扑、时变链路物理门限、定理 1 闭式专家放置及三组消融基线，并通过离线单测与千星仿真复现论文消融规律。
- **涉及文件**：
  1. `satlab/simulation/orbits.py`：新增 `state_vector()`（同时输出三维位置与速度）与 `make_cylindrical_orbits()`（支持极轨/Walker 参数 $N_x, N_y, F, H, i$ 及 RAAN（Right Ascension of the Ascending Node，升交点赤经）跨度）；
  2. `satlab/simulation/topology.py`：新增 `topology: cylindrical_grid`（支持反向轨道接缝 `seam: true`），并在 `from_positions()` 中增加可选的 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率过滤 `max_los_angular_rate_rad_s` 与基于确定性哈希种子的空间天气存活过滤 `space_weather_survival_prob`；
  3. `satlab/planning/strategies/spacemoe.py`（**新增**）：实现环向子网划分、中心网关定位、期望路径时延计算、定理 1 排序放置、三组基准（`RandPlace`、`RandIntra`、`RandIntra-CG`）、$\mathcal{O}(I K)$ DP（Dynamic Programming，动态规划）代理层时延精确计算，以及可选的单星多专家（论文第 VI-B 节公式 43）扩展模式；
  4. `tools/eval_spacemoe_constellation.py`（**新增**）：大规模星座（如 $33 \times 32 = 1056$ 星 × 200 时间槽）离线评估与四维参数扫描工具；
  5. `tests/spacemoe/check_spacemoe_math.py` 与 `tests/spacemoe/check_cylindrical_topology.py`（**新增**）：无 GPU（Graphics Processing Unit，图形处理器）离线单元测试（穷举全部 $I!$ 排列数值验证引理 1、引理 2 与定理 1 全局最优性；校验圆柱网格度数、极区角速率断链与轨迹确定性哈希）。

### Phase 2：激活概率校准与现有单层 MoE 真实容器集成（9–20 星 OpenSN 实跑）

- **目标**：打通 `Huihui-MoE-1B-A0.6B-SFT` 真实专家激活概率统计，将 `spacemoe` 及三组基线正式接入 `satctl plan / up / run / verify`，并引入零显存纯中继角色 `role: "relay"`，在 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 + OpenSN 容器中实测端到端收益。
- **涉及文件**：
  1. `tools/profile_moe_activations.py`（**新增**）：统计真实 MoE（Mixture of Experts，混合专家）模型各层专家激活次数与边缘激活概率 $P_{\ell, i}$；
  2. `satlab/config.py`、`satlab/planning/planner.py`、`satlab/planning/plan.py`：放开 MoE 配置对 `spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place` 策略的支持，自动写入选出的 `moe.gateway`、`moe.experts` 与未选中卫星的 `role: "relay"`；
  3. `satlab/resources/devices.py`、`deploy/opensn/instance_spec.py`、`satlab/orchestration/deployment.py`、`satlab/observability/verify.py`：支持 `role: "relay"` 容器免挂载 GPU、不启动 PyTorch `worker.py`、仅参与 Linux IP（Internet Protocol，网际协议）多跳路由转发与网络快照验收；
  4. `examples/local-rtx4060-spacemoe-*`（**新增**）：提供真实容器对照实验配置（在同一动态/异构圆柱网格下对比 `SpaceMoE` 与 `RandIntra-CG` / `RandPlace` 的实测 TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，单 token 生成时延）和 `moe_combine.wait_ms`）；
  5. `tests/spacemoe/check_spacemoe_plan_verify.py`（**新增**）：校验新策略生成的 `partition-plan.json`、`relay` 角色兼容性与旧 7 星/9 星归档零回归。

### Phase 3（可选进阶）：多层环向连续子网拆分运行时（`gateway_join` 复合角色）

- **目标**：突破现有运行时“全模型只能拆 1 层 MoE”的限制，支持沿轨道环方向划分为 $M \ge 2$ 个连续子网（例如 $5 \times 4 = 20$ 星圆柱网格划分为 2 个环向子网，8 颗活跃 GPU 星 + 12 颗 `relay` 中继星），使第 $\ell+1$ 子网网关同时聚合上一子网专家结果并分发当前子网专家，首尾子网在轨道环上闭环衔接。
- **涉及文件**：
  1. `satlab/models/adapters/qwen3_moe.py`：新增 `Qwen3MoeGatewayJoinStage`（同时核对 Top-$K$ 下门控重归一化行为）；
  2. `satlab/inference/worker.py`：扩展支持 `moe.layers` 列表与 `gateway_join` 复合消息循环（注意利用异步非阻塞发送消除首尾闭环潜在死锁）；
  3. `satlab/observability/events.py` 与 `verify.py`：支持多拆分层的逐层 `moe_route` / `moe_combine` / `expert_forward` 核对；
  4. `tests/spacemoe/check_multilayer_equivalence.py`：多层分布式拆分与单进程完整模型的逐层张量及逐 token 严格一致性校验。

### Phase 4：正式修改说明文档与全量回归归档（强制）

- 按照仓库根目录 [`AGENTS.md`](../../AGENTS.md) 第 1 节强制要求，在完成代码实现与 WSL 实测后，在 `satellite-inference-main/docs/` 下编写正式文档：
  - `satellite-inference-main/docs/spacemoe-changes.md`（包含目标与不做范围、方案与配置接口变化、逐文件改动清单、离线单测+千星仿真+OpenSN 容器端到端实测指标、旧 7 星/9 星兼容回归记录及复现命令与 Git 提交号）；
  - 同步更新 `satellite-inference-main/docs/configuration.md`、`partitioning.md` 与 `README.md`。

---

## 2. 验证与实验矩阵设计

| 实验层级 | 实验编号 | 星座与模型配置 | 对比策略 | 核心验收指标 |
| --- | --- | --- | --- | --- |
| **L1 数学单测** | U1 | $I \in \{3, 5, 6\}$，Top-$K \in \{1, 2, 3\}$，任意异构 $\omega_i$ 与 $\bar{\tau}_s$ | `SpaceMoE`（定理 1）vs 全部 $I!$ 种排列穷举 | 定理 1 给出的 $\bar{\tau}_{\text{c}}(\mathbf{X}^\star)$ 严格等于 $I!$ 穷举全局最小值（浮点误差 $< 10^{-12}$） |
| **L1 拓扑单测** | U2 | $5 \times 4$ 与 $33 \times 32$ 极轨圆柱网格，$\dot{\theta}_\delta = 0.12\text{ rad/s}$，$P^{\text{sw}} = 0.95$ | 重复生成两次轨迹 | 接缝处无跨缝边；极区出现跨轨角速率断链；两次生成轨迹 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）100% 相同 |
| **L2 千星论文复现** | S1–S4 | $33 \times 32 = 1056$ 星（$F=13, H=550\text{ km}, i=87^\circ$），32 层 × 8 专家，Top-2，200 时间槽 | `RandPlace` vs `RandIntra` vs `RandIntra-CG` vs `SpaceMoE` | 复现消融递减阶梯（`RandPlace > RandIntra > RandIntra-CG > SpaceMoE`），以及高度、星座规模（随规模增大仅 SpaceMoE 时延下降而随机基线上升！）、存活率、角速率门限四组趋势 |
| **L3 真实容器实跑** | R1（9 星异构/动态） | 现有 9 星 12 边（T2-12 动态断链与 `experiment-hetero` 异构链路/CPU（Central Processing Unit，中央处理器）），`Huihui-MoE-1B-A0.6B-SFT` | 手工顺序 `[4,5,6]` / 逆序劣化绑定 vs `SpaceMoE` 定理 1 最优绑定 | `satctl verify` 通过；`check_end_to_end_tokens.py` 逐 token 一致；实测 `moe_combine.wait_ms`、`ack_wait_ms` 与稳态 TPOT 明显下降 |
| **L3 真实容器实跑** | R2（圆柱网格 + `relay`） | $5 \times 4 = 20$ 星极轨圆柱网格（8–9 颗活跃 GPU 星 + 11–12 颗零显存 `relay` 星），动态极区断链 | `RandPlace` vs `RandIntra-CG` vs `SpaceMoE` | 显存占用 $\le 6.8\text{ GB}$ 无 OOM（Out Of Memory，内存/显存溢出）；真实多跳 Linux 路由下 `SpaceMoE` 稳态 TPOT 显著优于两组随机基线 |
| **L4 兼容性回归** | Reg1 / Reg2 | 既有 7 星 Qwen3-0.6B 稠密示例与既有 9 星 T1-12 / T2-12 / Hetero 归档 | 原配置不改 | `satctl plan` 与 `satctl verify` 100% 原样通过 |

---

## 3. 开始编码前需确认的关键决策

在正式修改 `satellite-inference-main/` 源码前，建议先确认以下 4 个范围选项：

1. **实施范围组合（Phase 选择）**：
   - **方案 A（推荐起步：Phase 1 + Phase 2）**：实现完整圆柱网格与角速率/空间天气拓扑模型 + SpaceMoE 四策略求解器 + 1056 星论文复现评估器 + `role: "relay"` 零显存中继星 + 单层拆分真实 OpenSN 容器端到端实跑（既能完整复现论文千星实验，又能在真实容器中跑出 20 星圆柱网格的实测收益，改动干净且风险极低）；
   - **方案 B（全量一步到位：Phase 1 + Phase 2 + Phase 3）**：在方案 A 基础上，额外改造 `worker.py` 与 `qwen3_moe.py` 支持 `gateway_join` 多层环向子网连续拆分；
   - **方案 C（仅规划与仿真：只做 Phase 1）**：先只实现规划算法与千星拓扑仿真评估，暂不改动容器部署与运行时。
2. **专家激活概率来源**：
   - 真实容器实验使用 `tools/profile_moe_activations.py` 在 WSL 内对 `Huihui-MoE-1B-A0.6B-SFT` 预跑校准集得到的真实经验概率 $P_{\ell, i}$；千星 32 层 × 8 专家实验支持导入校准 JSON（JavaScript Object Notation，JavaScript 对象表示法）文件或使用可配置偏斜度的 PPSWOR（Probability Proportional to Size Without Replacement，按大小成比例无放回抽样）/ Zipf 分布——是否符合预期？
3. **空间链路物理模型的开关方式**：
   - 将论文的 LoS 角速率门限 $\dot{\theta}_\delta$ 与空间天气存活率 $P^{\text{sw}}$ 设计为 `network.yaml` 的**可选增强字段**（新 SpaceMoE 示例默认开启，旧 7 星/9 星示例未填时不启用以保持既有轨迹哈希不变）——是否认可？
4. **单星多专家扩展（论文第 VI-B 节，$N_E \ge 2$）**：
   - 是否需要在 `spacemoe.py` 与千星评估器中一并实现公式 (43) 的单星多专家（传播受限槽位填充 vs 计算受限分散放置）对比选项？
