# SpaceMoE 算法调研与项目落地说明

**文档生成日期**：2026-12-08 21时 ｜ **最后一次修改日期**：2026-12-09 17时

本目录用于存放论文 ***SpaceMoE: Realizing Distributed Mixture-of-Experts Inference over Space Networks***（Zhanwei Wang 等，arXiv:2605.00515v2，2026 年 5 月）的算法原理拆解、与当前项目 `satellite-inference-main` 的逐模块映射分析，以及在当前项目中的分阶段实现方案。

> **目录分工说明**：按照仓库根目录 [`AGENTS.md`](../../AGENTS.md) 与 [`local/README.md`](../README.md) 约定，`local/spacemoe/` 存放实施前的算法调研、架构设计与实施蓝图；待代码改造在 `satellite-inference-main/` 落地并完成验证后，还将在 `satellite-inference-main/docs/` 下同步编写正式的 `121011-spacemoe-changes.md` 与 `spacemoe-design.md`。

---

## 1. 论文一句话核心思想

针对星载算力与内存受限、激光 ISL（Inter-Satellite Link，星间链路）受相对运动与空间天气扰动而动态变化的 LEO（Low Earth Orbit，低地球轨道）巨型星座，**SpaceMoE** 提出一套面向分布式 MoE（Mixture of Experts，混合专家）LLM（Large Language Model，大语言模型）自回归推理的**两级静态放置框架**，以最小化 E2E（End-to-End，端到端）单 token 生成通信与计算总时延：

1. **层间环向子网划分（Ring-based Layer Placement）**：利用极轨圆柱网格星座沿轨道运行方向的天然环形连通性，将星座沿轨向均匀切分为 $L$ 个首尾相接的子网，每个子网承载一个 MoE 层（含 1 颗位于子网几何中心的网关卫星 $\phi_\ell^\star$ 与若干候选专家卫星），使第 $L$ 层输出可直接就近回传至第 $1$ 层输入，契合带 KV（Key-Value，键值）缓存的自回归解码闭环。
2. **层内激活感知专家放置（Optimal Intra-layer Expert Placement，定理 1）**：将时变拓扑与链路断连吸收进候选卫星的**期望路径时延** $\bar{\tau}_{\ell, s}$（从当前层网关 $\phi_\ell^\star$ 经候选星 $s$ 到下一层网关 $\phi_{\ell+1}^\star$ 的期望最短路路由时延加计算时延），并在 PPSWOR（Probability Proportional to Size Without Replacement，按大小成比例无放回抽样）专家激活模型下严格证明：**将层内各专家按激活概率降序排列（$P_1 \ge P_2 \ge \dots \ge P_I$），依次一对一映射到期望路径时延升序排列的前 $I$ 颗候选卫星（$\bar{\tau}_1 \le \bar{\tau}_2 \le \dots \le \bar{\tau}_I$），即可全局最小化期望层计算瓶颈时延**，单层求解复杂度仅为 $\mathcal{O}(I \log I + V_\ell^e \log V_\ell^e)$。

---

## 2. 论文设定与当前项目现状速览

| 维度 | SpaceMoE 论文设定 | 当前项目（`satellite-inference-main`）现状 | 落地衔接策略 |
| --- | --- | --- | --- |
| **星座规模与拓扑** | 极轨圆柱网格 $33 \times 32 = 1056$ 星（相位因子 $F=13$，含反向轨道接缝 Seam），最多 4 条双工激光 ISL | 支持圆轨道要素/星历与自定义边；已有 7 星 `ring_chord` 与 9 星 $3 \times 3$ 局部真网格（12 边） | 新增极轨/Walker 圆柱网格拓扑生成器；中等规模（48–100 星：10–20 颗活跃星 + 38–80 颗零显存中继星）跑真实容器，千星规模（1056 星）跑离线拓扑轨迹评估 |
| **时变链路物理机制** | PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率门限 $\dot{\theta}_{u,v}(n) \le \dot{\theta}_\delta$ + 空间天气伯努利存活率 $P_{u,v}^{\text{sw}}(n)$ | 地球遮挡几何可见性 + 距离门限 `acquire_km` / `switch_acquire_km` + 回差 `hysteresis_km` | 在 `topology.py` 扩展可选角速率门限与固定随机种子下的空间天气存活采样，保持旧配置兼容 |
| **网络多跳中继** | 所有卫星兼具不解包转发的令牌中继（Token Relay），按 Dijkstra 最短路转发 | OpenSN 容器内通过 Linux 内核路由表与 `routing_policy.py` 的 Dijkstra 最短路转发 | **天然一致**：底层 IP（Internet Protocol，网际协议）转发即为无解包令牌中继 |
| **MoE 角色与数据流** | 每层 1 颗网关星（聚合上层输出 + 自注意力/KV 缓存 + 门控分发）+ $I$ 颗单 FFN（Feed-Forward Network，前馈网络）专家星 | 九星 EP（Expert Parallelism，专家并行）已实现单层拆分：`gateway`（S3）+ 3 个 `expert`（S4–S6）+ `join`（S7） | 单层拆分已直接具备网关→专家→汇聚的完整路径 $\phi_\ell \to s \to \phi_{\ell+1}$；并可扩展复合角色 `gateway_join` 支持多层连续环向子网闭环拆分（暂不引入单星多专家扩展） |
| **放置与切分策略** | `SpaceMoE` 及三组消融基线 `RandPlace`、`RandIntra`、`RandIntra-CG` | 稠密层支持 `balanced`/`manual`/`evaluate`/`profiled`/`orbit_aware`；MoE 目前**仅允许 `manual`/`balanced`** | 在 `satlab/planning/` 新增 `spacemoe` 及三组基线规划器，联动专家激活概率校准文件自动生成最优映射 |
| **本机硬件约束** | 纯仿真评估（32 层 × 8 专家 LLaMA-MoE-3.5B，1056 星，200 时间槽） | WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2：12 核 CPU（Central Processing Unit，中央处理器）、宿主机 32 GB RAM（Random Access Memory，随机存取存储器）（默认 WSL 15.4 GiB，可调至 24 GiB）、单张共享 GPU（Graphics Processing Unit，图形处理器）8 GB VRAM（Video Random Access Memory，显存） | **同核双后端**：同一套 SpaceMoE Python 规划核心同时驱动「48–100 星（含 `relay` 零显存中继星）真实 OpenSN + PyTorch Top-2 模型测量 TTFT（Time To First Token，首 token 延迟）/ TPOT（Time Per Output Token，单 token 生成时延）」与「1056 星离散时间槽仿真复现论文图表」 |

---

## 3. 文档导航与阅读顺序

| 序号 | 文件 | 核心内容 |
| --- | --- | --- |
| 01 | [`01-paper-algorithm-analysis.md`](01-paper-algorithm-analysis.md) | **论文完整数学模型与算法推导**：空间网络时变图、PPSWOR 激活分布、环向子网与中心网关公式、期望层时延代理、引理 1–2 与定理 1 闭式解、动态规划精确计算初等对称多项式 $e_K$ 的方法及单星多专家扩展。 |
| 02 | [`02-codebase-gap-and-mapping.md`](02-codebase-gap-and-mapping.md) | **代码库逐模块对照与差异分析**：逐文件梳理 `satlab/simulation/`、`satlab/planning/`、`satlab/inference/`、`satlab/models/` 现有能力与 SpaceMoE 需求的精确映射、公式对齐点及本机 8 GB 显存边界核算。 |
| 03 | [`03-implementation-architecture.md`](03-implementation-architecture.md) | **模块化实现架构与接口设计**：同核双后端设计、圆柱星座与角速率/空间天气链路模型、专家激活校准 CLI（Command-Line Interface，命令行界面）工具、`spacemoe` 规划策略与 YAML（YAML Ain't Markup Language，YAML 配置标记语言）字段规范、可选多层链式 `gateway_join` 运行时扩展。 |
| 04 | [`04-roadmap-and-verification.md`](04-roadmap-and-verification.md) | **分阶段实施路线图、实验设计及明确边界**：Phase 1–4 目标与方案详解（明确首期排除单星多专家扩展）、逐文件改动清单、离线单测与端到端实验矩阵及兼容性回归清单。 |
| 05 | [`05-model-selection-and-capacity.md`](05-model-selection-and-capacity.md) | **轻量级 Top-2 少层数模型选型与本机极限容量核算**：3 款真实 Top-2 少层数候选模型（`TinyMixtral-4x248M` 12 层、`TinyMoE-100m-2x8` 10 层等）对比，以及 8 GB 独占显存 + 32 GB 宿主物理内存下的“活跃大模型卫星 + 纯中继卫星”上限公式与档位。 |
| 06 | [`06-python-vs-stk-topology.md`](06-python-vs-stk-topology.md) | **纯 Python 拓扑生成与 STK（Systems Tool Kit，系统工具包）仿真导出拓扑对比及对接方案**：剖析“算拓扑”与“跑网络”的上下游分工、五维保真度与效率差异，以及通过 `orbit_source`（`positions` / `link_trace`）零核心代码改动直接消费 STK 高保真导出拓扑的方法。 |
