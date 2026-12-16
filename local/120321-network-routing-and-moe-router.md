# 网络路由与 MoE Router 实现分析

**文档生成日期**：2026-12-03 21时 ｜ **最后一次修改日期**：2026-12-08 19时

本文只分析现有实现和可扩展方式，不修改代码。这里的“路由”有两层，先分开：

| 层 | 由谁决定 | 决定什么 | 当前实现 |
| --- | --- | --- | --- |
| 网络路由 | `satlab/simulation/routing_policy.py`、`OpenSNController` | 卫星容器之间的 IP（Internet Protocol，网际协议）包下一跳 | 控制器集中计算最短路，向每个容器安装静态 `/32` 路由 |
| MoE（Mixture of Experts，混合专家）Router | S3 上的 `Qwen3MoeTopKRouter` | 每个 token 去哪个专家 | checkpoint 的 top-1 学习型 gate |

本文第 1 节讲网络路由，第 2 节讲 MoE Router；第 3 节给“换路由/每个 MoE Router 卫星用不同规则”的可行性判断。

## 结论速览

- 当前网络路由是**集中式、按单向时延、每源一棵最短路树、每目的单下一跳**的静态转发表安装；不是动态路由协议，也没有等价多路径。
- 想换其他网络路由：**能实现，但不能只改配置文件**；需要替换 `next_hops/install_routes`，并同步配置、规划和校验。
- 想让每个运行 MoE Router 的卫星使用不同**网络**路由规则：**架构上可行但有限制**。`install_routes` 虽然是按源卫星安装转发表，但在纯目的地址 FIB（Forwarding Information Base，转发表）下，单表改写只能控制源节点第一跳，且异构度量可能产生路由环路；要实现按源端到端策略需配合全网无环校验或按源分表策略路由（`ip rule` + 多路由表），且当前没有 per-node policy 配置入口。
- 想让每个 MoE Router 使用不同**专家选择**规则：属于模型侧 gate 改动，和网络路由是两件事；top-k 协议形状部分兼容，但当前没有实现/测试。
- 同源同目的但按流量分类、variable-k、多个 MoE gateway 都需要更大的协议/应用改动，本文不实现。

## 1. 网络路由

### 1.1 参与组件

| 组件 | 作用 |
| --- | --- |
| `constellation.yaml` | 定义卫星数、显式边、T2 的 `switch_link` |
| `network.yaml` | 链路带宽、初始时延、建链门限、切换门限/回差、`routing_mode` |
| `satlab/simulation/topology.py` | 从位置/链路轨迹生成当前可见边 |
| `satlab/simulation/trace.py` | 产生 0–120 秒的拓扑快照 |
| `satlab/simulation/replay.py` | 按快照时间调用 `controller.apply()` |
| `satlab/simulation/opensn_controller.py` | 改 `tc netem/tbf` 链路参数，调用路由安装 |
| `satlab/simulation/routing_policy.py` | 计算下一跳，执行 `ip route replace` |
| `satlab/orchestration/experiment.py` | `run`/`replay`/`cut`/`restore` 的调度入口 |

调用链：

```text
topology/trace snapshot
        │
        ▼
replay / cut / restore
        │
        ▼
OpenSNController.apply(active, hold_ms)
        │
        ├── set_edge()：通过 OpenSN SDK 改每条 vlink 的 netem/tbf
        │
        └── install_routes(names, active, subnet, bus)
                │
                ├── next_hops(src, active)：每个源卫星跑一次 Dijkstra
                └── docker exec ip -batch：写入每个容器的 FIB（Forwarding Information Base，转发表）
```

`OpenSNController.initial()` 在部署时先建 9 个容器、配置所有 vlink 地址，然后安装一次初始路由；之后每个拓扑快照都用 `apply()` 重算。

### 1.2 当前算法

`routing_policy.next_hops(src, active)`：

- 输入是一个源卫星 `src` 和当前有效边 `active`；
- 每条边有 `(delay_us, rate_mbps)`，但**路由只使用 `delay_us`**；
- 边权是 `max(1, delay_us)`，即至少 1 微秒；
- 从 `src` 跑 Dijkstra，得到 `src` 到所有可达目的地的下一跳；
- 等代价路径不替换已选下一跳（使用严格 `<`），因此结果依赖 `active` 边的迭代顺序；
- 不使用带宽、排队、丢包、拥塞、跳数惩罚或卫星负载；
- 不可达目的地在 FIB 里写成 `unreachable`。

`routing_policy.install_routes(names, active, subnet, bus)`：

- 对每个源卫星 `src` 单独计算 FIB；
- 对每个目的卫星 `dest` 安装一条 `/32`：
  `ip route replace 10.251.0.DEST/32 via <peer-ip> src 10.251.0.SRC`；
- 每个容器有一个 `10.251.0.N/32` 的 loopback 地址；
- 每条 vlink 使用 `10.250.x.y/30` 子网，`subnet()` 根据边编号和端点计算 peer 地址；
- 一个源容器里用一次 `ip -batch -` 批量写入所有目的地；
- 没有 ECMP（Equal-Cost Multi-Path，等价多路径），每个目的地只有一个下一跳。

因此当前实现是：

```text
集中式 + 全源最短路 + 目的地址路由 + 每源一份 FIB + 单下一跳
```

不是 OSPF（Open Shortest Path First，开放最短路径优先）/BGP（Border Gateway Protocol，边界网关协议）之类的分布式路由协议，也不是基于流、队列或负载的策略路由。

### 1.3 配置入口与限制

`network.yaml` 当前字段：

```yaml
routing_mode: centralized
link_mbps: 100
delay_us: 2000
return_delay_us: 4000
acquire_km: 1650
switch_acquire_km: 1100
hysteresis_km: 50
```

`satlab/config.py` 只接受：

```text
routing_mode == "centralized"
```

所以当前**不能只改配置文件**就切换成其他路由算法。拓扑边由 `constellation.yaml` 的 `edges/topology/switch_link` 决定；`network.yaml` 只调链路参数和建链/切换门限。

T2 的 S3–S7 断链是拓扑快照变化，不是路由协议探测：

- `switch_link: [3, 7]` 使用 `switch_acquire_km=780` 和 `hysteresis_km=5`；
- 约 100 秒后 S3–S7 不可见，`apply()` 重新安装 FIB；
- A→J 从 1 跳变 3 跳，A→E1 从 2 跳变 4 跳。

### 1.4 可观测性与验证

`OpenSNController.apply()` 写两类事件：

- `link_parameters`：每条 vlink 的 `connect/delay/bandwidth`，以及内核观察到的 qdisc；
- `routes`：本次 `active` 边集合、计划时间、链路应用时间、路由安装时间。

`verify.py` 的 `installed_routes()` 读取 `network-events.jsonl` 的 `routes` 事件，再和 `topology-trace.jsonl` 的快照比较。它验证的是“控制器认为安装了这批链路”，**没有直接从每个容器抓 `ip route` 来核对 FIB**。如果以后换成自定义策略路由，建议在事件里记录每个源的下一跳，或者增加容器 FIB dump 校验。

### 1.5 当前路径例子

T1-12 静态拓扑（`t=0` 时刻）：

| 源 → 目的 | 跳数 | 说明 |
| --- | --- | --- |
| A(S3) → J(S7) | 1 | 直连（805 微秒） |
| E0(S4) → J(S7) | 1 | 直连（1611 微秒） |
| E1(S5) → J(S7) | 1 | 直连（805 微秒） |
| E2(S6) → J(S7) | 1 | 直连（1611 微秒） |
| A(S3) → E0(S4) | 2 | `S3–S7–S4`（2416 微秒，略短于 `S3–S1–S4` 的 2417 微秒） |
| A(S3) → E1(S5) | 2 | `S3–S7–S5`（1610 微秒） |
| A(S3) → E2(S6) | 2 | `S3–S2–S6`（2412 微秒，略短于 `S3–S7–S6` 的 2416 微秒） |

注：T2-12 断链前（`t=0` 时刻）因轨道面倾角和 RAAN（Right Ascension of the Ascending Node，升交点赤经）不同，`A(S3) → E0(S4)` 走 `S3–S1–S4`（4027 微秒），`A(S3) → E2(S6)` 走 `S3–S7–S6`（4112 微秒），注意不要与 T1-12 混淆。

T2-12 断链后（`t=100` 至 `t=120` 秒，S3–S7 断开）：

| 源 → 目的 | 跳数 | 说明 |
| --- | --- | --- |
| A(S3) → J(S7) | 3 | `S3–S1–S4–S7`（`t=100` 时 5769 微秒，短于 `S3–S2–S6–S7`） |
| A(S3) → E1(S5) | 4 | 经 `S3–S1–S4–S8–S5`（`t=100` 时 8309 微秒，短于经 S7 的 8381 微秒，不经过 S7） |
| A(S3) → E0(S4) | 2 | `S3–S1–S4` |
| A(S3) → E2(S6) | 2 | `S3–S2–S6` |
| E0/E1/E2 → J | 1 | 三颗专家星到 J 均仍可直连 |

## 2. MoE Router

### 2.1 当前实现

模型侧使用 `Qwen3MoeTopKRouter`：

```text
router_logits = hidden @ gate.weight.T
router_probs  = softmax(router_logits.float(), dim=-1)
top_values, top_indices = topk(router_probs, config.num_experts_per_tok)
if config.norm_topk_prob:
    top_values /= top_values.sum(dim=-1, keepdim=True)
router_scores = top_values.to(router_logits.dtype)
```

当前 checkpoint：

- `num_experts = 3`；
- `num_experts_per_tok = 1`；
- 因此每个 token 只选 1 个专家；
- top-1 且 `norm_topk_prob` 时，归一化后的权重为 1；
- 这个 gate 的权重来自 checkpoint，不是运行时规则表。

### 2.2 分布式数据路径

S3 的 `Qwen3MoeRouterStage` 执行：

```text
L14 input_layernorm
  → self-attention
  → residual + h
  → post_attention_layernorm → z
  → gate(z) → scores, indices
```

`worker.process_gateway()` 再按专家分组：

- 遍历 `cfg["moe"]["experts"]`，用 **router 的专家下标 0/1/2** 去匹配 `indices`；
- 对每个专家，把 `z` 的对应 token 行发给该专家；
- 把 `h`、每组 token 下标、每组权重发给 J；
- J 等齐后执行 `out = h + Σ w·y`，再算 L15–L19。

数据面已经能表达“一个 token 去多个专家”：

- `indices`/`scores` 是 `[n, top_k]`；
- `groups` 可以包含多个专家；
- J 按每组权重累加；
- `verify` 的专家 token 总数用 `n * top_k` 计算。

但当前 checkpoint 是 top-1，`moe` 配置也不接受 `top_k` 覆盖；top-k 还没有端到端跑过。

### 2.3 能换成其他 MoE 路由吗

分几种情况：

| 需求 | 当前状态 | 需要改什么 | 难度 |
| --- | --- | --- | --- |
| 改 top-k（同 checkpoint） | 协议形状基本兼容，未实现/未测 | 覆盖模型 `num_experts_per_tok`，或让 `moe` 接受 `top_k`；验证权重归一化；跑等价测试 | 中 |
| 换 gate 权重/微调 gate | 不支持直接配置 | 换 checkpoint 或替换 `Qwen3MoeTopKRouter` 的权重；质量会变化 | 中 |
| threshold/variable-k | 不支持 | `indices` 不能保持矩形 `[n,k]`；协议要支持每 token 可变专家数；J/verify 要改 | 高 |
| expert-choice/hash/规则路由 | 不支持 | 替换 gate 输出；保持 `[n,k]` 契约；可能需要请求/租户元数据 | 中到高 |
| 每个 MoE Router 卫星不同 gate | 当前只有一个 `moe` 配置 | 配置改多 gateway、规划/worker/verify 支持多组；A 之间可不同权重/策略 | 高 |

需要强调：

- **改网络路由**不等于改 MoE gate。A 选哪个专家由 gate 决定；网络只决定“发给这个专家的包怎么走”。
- 改 gate 会影响模型输出质量；改网络路由原则上不影响 token 选择，只影响延迟/丢包。
- 当前 `verify` 的 `top_k` 来自 checkpoint 元数据；若做 top-k 覆盖，必须同步改校验口径。

## 3. 换其他路由 / 每个 MoE Router 卫星用不同规则

### 3.1 换网络路由

可以实现，但不是当前配置文件能直接切换的。建议把路由策略做成可插拔接口：

```text
next_hops(src, active, policy, context) -> {dest: next_hop}
install_routes(names, active, subnet, bus, policy, context)
```

可替换的策略：

| 策略 | 改哪里 | 说明 |
| --- | --- | --- |
| 延迟最短路（当前） | `next_hops` | 已实现 |
| 带宽/延迟复合代价 | `next_hops` | 需要定义代价函数和单位 |
| 最少跳数 | `next_hops` | 与延迟最短路不同 |
| k-shortest / 备路径 | `next_hops`/`install_routes` | 需要多下一跳或故障切换 |
| ECMP | `install_routes` | 需要 Linux 多路径路由；当前每条 `/32` 只有一个 `via` |
| 负载/队列感知 | `next_hops` + 遥测 | 需要收集链路/节点负载并反馈给控制器 |
| 策略路由（按源/角色/端口） | `install_routes` + `ip rule` | 需要多路由表、mark、源地址/端口约定 |
| OSPF/BGP/IS-IS（Intermediate System to Intermediate System，中间系统到中间系统） | 额外路由守护进程 | 与当前集中式控制器模型冲突，改动最大 |
| SRv6（Segment Routing over IPv6，IPv6 段路由）/MPLS（Multiprotocol Label Switching，多协议标签交换） | `install_routes` + 数据面 | OpenSN 当前是普通 IP vlink，改动大 |

同时要改：

- `satlab/config.py`：允许 `routing_mode` 的新值，或增加 `routing.policy`；
- `satlab/simulation/opensn_controller.py`：把 `cfg`/角色/策略传给 `install_routes`；
- `satlab/planning/cost.py`：规划器使用同一策略，否则估算和实际 FIB 不一致；
- `satlab/observability/verify.py`：记录/核对实际下一跳，而不只是 `routes` 事件的链路集合；
- 文档和测试。

### 3.2 每个 MoE Router 卫星使用不同网络路由规则

**架构上可以按源安装，但只改单张目的地址 FIB 存在两项硬约束，且当前代码还没有配置入口。**

按源分别算表的结构基础：

- `install_routes()` 本来就是按 `src` 逐颗卫星安装 FIB；
- 若只按目的地址写单张路由表，直接给 A、J、E0/E1/E2 套用异构策略（例如 A 用延迟最短路、J 用带宽优先、专家用跳数优先）会产生两个根本问题：
  1. **只能控制第一跳，不能控制整条路径**：包从 S3 发出到达下一跳（如 S7）后，后续怎么走由中间节点自己的目的地址 FIB 决定，不再听从源卫星的策略；
  2. **异构度量会产生路由环路**：如果 X 按时延觉得去某目的地应经 Y，而 Y 按带宽或跳数觉得去同一目的地应经 X，纯目的地址转发表会形成永久乒乓环路，直到数据包 TTL（Time To Live，生存时间）耗尽被丢弃。
- 因此，如果只用单张目的地址 FIB，必须配合**全网无环校验或兼容的一致受限度量**；若要真正实现**端到端按源卫星差异化路由**（且不改 worker socket 行为），需要结合 Linux `ip rule from 10.251.0.<SRC>` + 多张路由表，让沿途每个中间节点也按源卫星查对应的 FIB。

需要补的代码：

```text
routing:
  default: latency
  per_node:
    "3": latency       # A
    "7": bandwidth     # J
    "4": hop_count     # E0
```

- `install_routes` 读取 `per_node[src]`（并在单表模式下做无环检查，或在多表模式下下发 `ip rule` + 独立路由表）；
- `next_hops` 接受 policy；
- `cost.py` 用同一 policy 估算；
- `verify` 记录每源 FIB 或至少记录 policy。

如果要求“同一个源、同一个目的，但 A→J 的残差流和 A→E 的 token 流走不同路径”，仅靠目的地址 FIB 不够：

- 需要 `ip rule` + 多路由表 + `fwmark`/源端口/源地址分类；
- 当前 worker 使用临时 TCP 端口、单一 `10.251.0.N` 源地址，没有打 mark；
- 因此需要应用层配合（固定端口段、`SO_MARK`、不同源地址，或代理）。

如果“每个 MoE Router 卫星”指未来有多个 A（多层 MoE），网络侧仍可按源卫星分别设策略；但应用侧当前只有一个 `moe` 配置、一个 gateway 角色，需要扩展配置、规划、worker 连接和 verify。

### 3.3 每个 MoE Router 使用不同 gate 规则

这是模型侧，不是网络侧：

- 当前一个 `moe` 配置只描述一个 gateway；
- 多个 gateway 需要 `moe` 变成列表，规划器要生成多个 gateway/专家组，worker 要维护多组连接；
- 每个 gateway 可以加载不同 gate 权重或不同策略；
- 需要重新做数值等价和 token 对照。

### 3.4 可行性结论

| 需求 | 能否实现 | 当前是否已实现 | 主要改动面 |
| --- | --- | --- | --- |
| 换最短路度量 | 能 | 否 | `routing_policy.next_hops` + `cost.py` |
| 每颗源卫星不同网络策略 | 能（需防环或分表） | 否 | `install_routes`（无环校验或 `ip rule` 多表）+ `cost.py` + 配置 |
| 按角色（A/J/专家）不同策略 | 能（需防环或分表） | 否 | 角色表 + 无环校验/`ip rule` 多表 + policy 配置 |
| 同源同目的按流量分类 | 能，但复杂 | 否 | `ip rule`/多表/mark + worker socket 配合 |
| OSPF/BGP 动态路由 | 能，但改动大 | 否 | 额外守护进程/路由注入 |
| top-k MoE gate | 部分兼容 | 否 | 模型配置/`moe.top_k` + 测试 |
| 自定义 gate/规则路由 | 能 | 否 | `qwen3_moe.py` gate + 输出契约 |
| variable-k | 能，但协议要改 | 否 | `indices` 形状/协议/J/verify |
| 多个 MoE gateway | 能，但改动大 | 否 | 配置/规划/worker/verify |

## 4. 代码地图

| 文件/函数 | 作用 |
| --- | --- |
| `satlab/simulation/routing_policy.py:next_hops` | 单源 Dijkstra，返回目的地的下一跳 |
| `satlab/simulation/routing_policy.py:install_routes` | 每源安装 `/32` FIB，批量 `ip route replace` |
| `satlab/simulation/opensn_controller.py:subnet` | 为每条 vlink 计算 `/30` 地址 |
| `satlab/simulation/opensn_controller.py:initial` | 建容器、配地址、初始路由 |
| `satlab/simulation/opensn_controller.py:apply` | 改链路参数，重装路由，写事件 |
| `satlab/simulation/replay.py` | 按拓扑快照时间调用 `apply` |
| `satlab/orchestration/experiment.py` | `run/replay/cut/restore` 调度 |
| `satlab/planning/cost.py:traffic` | 用同一 `next_hops` 估算传输时间 |
| `satlab/observability/verify.py:installed_routes` | 用 `routes` 事件核对拓扑快照 |
| `satlab/config.py` | `routing_mode` 只允许 `centralized`；MoE 的 `top_k` 来自 checkpoint |
| `satlab/models/adapters/qwen3_moe.py:LocalMoEBlock` | 本地 3 专家 top-1 路由 |
| `satlab/models/adapters/qwen3_moe.py:Qwen3MoeRouterStage` | S3 的 attention + gate，输出 `scores/indices` |
| `satlab/inference/worker.py:process_gateway` | 按专家下标分组，发 z/h，等 J 的 ack |
| `satlab/inference/worker.py:accept_residual` | J 等齐专家结果，按权重合并 |

## 5. 一句话总结

- 当前网络路由是**集中式、按单向时延、每源一棵最短路树、每目的单下一跳**的静态 FIB 安装；不是动态路由协议，也没有配置化的策略切换。
- 换其他网络路由**可以**，需要替换 `next_hops/install_routes` 并补配置、规划和校验；每颗 MoE Router 卫星使用不同网络规则可基于按源安装或 `ip rule` 多表实现（纯单表混用异构度量有环路风险），且当前没有配置入口。
- MoE Router 当前是 checkpoint 的 top-1 gate；换 gate/top-k 属于模型侧改动，和网络路由是两件事。
- 同源同目的但按流分类、variable-k、多个 MoE gateway 都属于更大的协议/应用改动，本文不实现。

## 6. 相关文档

- [MoE 专家并行设计](../satellite-inference-main/docs/120315-moe-expert-parallel-design.md)
- [MoE 专家并行改造说明](../satellite-inference-main/docs/120313-moe-expert-parallel-changes.md)
- [MoE 专家并行测试记录](../satellite-inference-main/docs/120316-moe-expert-parallel-test-record.md)
- [MoE 规划演进记录](120221-moe-expert-parallel-plan.md)
