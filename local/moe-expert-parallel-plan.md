# 卫星网络 MoE 专家并行推理改造规划（v2）

> 状态：**待确认**。本文只做规划与对比，尚未修改项目代码。
> 目标：在现有卫星流水线推理平台上，把 **1 个 Transformer 层**的 MoE（Mixture of Experts，混合专家）FFN（Feed-Forward Network，前馈网络）专家拆到多颗卫星；L14 的 attention+router 单独一颗星，3 个专家星的结果直接发给计算 L15 的卫星，由 L15 卫星完成合并。
> 本文根据 2026-12-02 的 5 点反馈重写；v1 已保留在 Git 历史中。

---

## 0. 相对 v1 的关键变化

| 你的反馈 | v1 的做法 | v2 的修改 |
| --- | --- | --- |
| 1. L14 的 attention+router 要单独一颗卫星 | S4 与 L13/L15/L16 共用，只把 L14 的 FFN 外置 | **S3 只承载 L14 attention+router**，不再承载任何完整层 |
| 2. 3 个专家星的结果发给计算 L15 的卫星 | 专家结果回 A，A 合并后继续 | **S4–S6 的结果直接发给 S7（L15 卫星）**；A 另发 post-attention 残差 `h` 与路由权重给 S7；**S7 合并后再算 L15** |
| 3. 按数据流重新编号 | S1–S7 流水线 + S8–S10 专家 | **S1–S9 按数据流编号**：S1–S2 前段、S3=A、S4–S6=专家、S7=J（L15 合并点）、S8–S9 后段 |
| 4. 认真设计新轨道与拓扑 | 保留 7 星 ring_chord，加 3 条星型边 | **3 轨道面 × 3 槽位的 3×3 四邻居网格**；每颗星 4 个邻居；18 条边；局部星群 |
| 5. 当前连接方式是否是“四邻居” | 未回答 | **当前不是**：当前是 ring + 一条弦（7 星 8 边，度数 2–3）；你描述的是 2D 网格。v2 采用四邻居网格，并解释为什么 9 星只能是局部星群、不是全球星座 |

一句话：**9 颗星排成 3×3 网格（3 个轨道面 × 3 个槽位），每颗星连同一行的另外两颗 + 同一列的另外两颗，共 4 个邻居。S3 只算 L14 attention+router；S4–S6 算 3 个专家；S4–S6 的结果和 S3 的残差都发给 S7；S7 合并后算 L15–L19；S8–S9 算 L20–L28。**

---

## 1. 当前项目基线

### 1.1 当前形态

| 维度 | 当前实现 |
| --- | --- |
| 模型 | Qwen3-0.6B，28 层，稠密 FFN |
| 并行方式 | 纯流水线并行 |
| 卫星数 | 7 |
| 每星层数 | 4 层（`balanced`） |
| 拓扑 | `ring_chord`：S1–S2–…–S7–S1，加 S2–S6 弦，共 8 条边 |
| 度数 | S2/S6 为 3，其余为 2；**不是四邻居** |
| 阶段间传输 | 每颗星一个下游 TCP（Transmission Control Protocol，传输控制协议）连接，端口 43106 |
| KV Cache（Key-Value Cache，键值缓存） | 按请求保存在执行对应层的卫星 |
| 指标 | 首 token 延迟（Time To First Token，TTFT）、单 token 生成时延（Time Per Output Token，TPOT）、逐阶段 forward 事件 |

### 1.2 当前拓扑到底长什么样

`satlab/simulation/topology.py` 的 `ring_chord` 在 7 星时生成：

```text
S1 – S2 – S3 – S4 – S5 – S6 – S7
 |                              |
 +------------------------------+      外加 S2 – S6 一条弦
```

8 条边分别是：`1-2, 2-3, 3-4, 4-5, 5-6, 6-7, 1-7, 2-6`。

- 这是**一维逻辑环 + 一条弦**，不是二维网格。
- 每颗星只连 2–3 颗，不是 4 颗。
- 当前 7 星的轨道是 2 个轨道面：S1–S4 在 RAAN=0°，相位 0/5/10/15°；S5–S7 在 RAAN=12°，相位 10/5/0°。同轨相邻约 5°（约 604 km），跨面链路随时延/门限变化；S4–S5 在时间零点就是断开的。
- 所以：**当前项目不是你说的“同轨前后 + 左右相邻”的四邻居架构。** 你说的是二维网格/环面；当前是逻辑环。

---

## 2. 新轨道与拓扑架构

### 2.1 先说结论：9 颗星做不了“全球四邻居”

如果要求每颗星都和同轨前后两颗、左右相邻轨道两颗相连，并且链路仍满足当前项目的 1650 km 建链门限，那么：

- 550 km 高度、1650 km 直线距离，对应地心角约 **13.7°**。
- 同一轨道面要均匀放 K 颗星，相邻间隔 360°/K；要 ≤13.7°，需要 **K ≥ 27**。
- 3 个轨道面就是 **81 颗星**；即使 2 个面也要 54 颗。8 GB GPU 上部署 81 个容器不现实。
- 如果只有 9 颗星、3 个面、每面 3 颗，同轨间隔是 120°，约 13000 km，链路根本不可见/不满足门限。

因此 v2 的选择是：**做一个 3×3 的局部星群（卫星簇），而不是全球均匀星座。** 3 个轨道面 × 3 个槽位，槽位间隔 4°、轨道面间隔 2°（或 6°，见 T2），整个星群跨度约 1000–1500 km。这样每颗星仍然有 4 个邻居，链路全部可见，同时保留多跳最短路径和星间时延。

> 这是本方案最重要的取舍：**四邻居 + 9 颗星 + 1650 km 门限** 三者不能同时用“全球均匀星座”满足，只能用一个局部四邻居星群。若你要求全球四邻居，我们需要把规模提高到几十颗星，或把链路门限/轨道高度改掉；这两种都会显著增加显存或改变物理假设。

### 2.2 3×3 四邻居网格

3 个轨道面（P0/P1/P2）× 3 个槽位（S0/S1/S2）：

```text
             槽位0            槽位1            槽位2
  P0        S1(pre)          S3(A)           S2(pre)
            L1–6             L14 attn+router  L7–13
              │                │                │
  P1        S4(E0)           S7(J)           S6(E2)
            L14 expert0      L15–19          L14 expert2
              │                │                │
  P2        S8(post)         S5(E1)           S9(post)
            L20–24           L14 expert1      L25–28
```

每一行（同一轨道面）是一个三角形：3 颗星两两相连，所以每颗星有 2 个同轨邻居。
每一列（同一槽位、不同轨道面）也是一个三角形：3 颗星两两相连，所以每颗星有 2 个跨轨邻居。
合计每颗星 **4 个邻居**，共 **18 条边**，图是 3×3 的“车图/rook graph”。

为什么是 3 个轨道面，而不是 2 个？2 个面时，同一槽位只有 1 个跨面邻居，加上同轨前后 2 个，总共只有 3 个；要每颗星都有 4 个，至少需要 3 个面，并且这 3 个面两两相邻（三角形排列，不是排成一条线）。3 个节点的一行/列里，“前后/左右”正好是另外两个，所以每一行/列自然构成三角形；这也等价于一个 3×3 的环面网格。

按卫星编号列出 18 条边：

```text
行（同轨）：
  P0: 1-2, 2-3, 3-1
  P1: 4-6, 6-7, 7-4
  P2: 8-5, 5-9, 9-8
列（同槽位、跨轨）：
  slot0: 1-4, 4-8, 8-1
  slot1: 3-7, 7-5, 5-3
  slot2: 2-6, 6-9, 9-2
```

排序后的候选边：

```text
1-2, 1-3, 1-4, 1-8,
2-3, 2-6, 2-9,
3-5, 3-7,
4-6, 4-7, 4-8,
5-7, 5-8, 5-9,
6-7, 6-9,
8-9
```

每颗星的 4 个邻居：

| 卫星 | 角色 | 邻居 1 | 邻居 2 | 邻居 3 | 邻居 4 |
| --- | --- | --- | --- | --- | --- |
| S1 | pre | S2（同轨） | S3（同轨） | S4（同槽） | S8（同槽） |
| S2 | pre | S1（同轨） | S3（同轨） | S6（同槽） | S9（同槽） |
| S3 | A | S1（同轨） | S2（同轨） | S7（同槽） | S5（同槽） |
| S4 | E0 | S6（同轨） | S7（同轨） | S1（同槽） | S8（同槽） |
| S5 | E1 | S8（同轨） | S9（同轨） | S3（同槽） | S7（同槽） |
| S6 | E2 | S4（同轨） | S7（同轨） | S2（同槽） | S9（同槽） |
| S7 | J | S4（同轨） | S6（同轨） | S3（同槽） | S5（同槽） |
| S8 | post | S5（同轨） | S9（同轨） | S1（同槽） | S4（同槽） |
| S9 | post | S8（同轨） | S5（同轨） | S2（同槽） | S6（同槽） |

注意 S7(J) 的 4 个邻居正好是 **A(S3) + E0(S4) + E1(S5) + E2(S6)**：这是把 J 放在 3×3 中心、A 放北、三个专家放东/南/西的直接结果。因此 A→J、E0→J、E1→J、E2→J 都是 1 跳。

### 2.3 数据流编号与角色

| 编号 | 角色 | 层 | 轨道面/槽位 | 说明 |
| --- | --- | --- | --- | --- |
| **S1** | 前段流水线 | L1–L6 | P0/S0 | 入口 + embedding + 调度 |
| **S2** | 前段流水线 | L7–L13 | P0/S2 | 把 L13 输出送给 S3 |
| **S3** | **A：L14 attention+router** | L14 | P0/S1 | **只算 attention、norm、router；不承载其他层** |
| **S4** | 专家 E0 | L14 FFN expert0 | P1/S0 | 只算一个专家 |
| **S5** | 专家 E1 | L14 FFN expert1 | P2/S1 | 只算一个专家 |
| **S6** | 专家 E2 | L14 FFN expert2 | P1/S2 | 只算一个专家 |
| **S7** | **J：L15 合并点** | L15–L19 | P1/S1 | **收 S3 的 h + S4–S6 的结果，合并后算 L15** |
| **S8** | 后段流水线 | L20–L24 | P2/S0 | 继续流水线 |
| **S9** | 后段流水线 | L25–L28 | P2/S2 | norm + lm_head；token 回传 S1 |

层数校验：S1 6 + S2 7 + S3 1 + S7 5 + S8 5 + S9 4 = 28。S3 的 1 层就是 L14，但它的 FFN 由 S4–S6 执行；S7 从 L15 开始。

流水线顺序（`stage_order`）：`[1, 2, 3, 7, 8, 9]`。
专家不在流水线顺序里，它们是 S3 和 S7 之间的分支：`S3 → {S4,S5,S6} → S7`。

### 2.4 轨道参数

#### 方案 T1：静态四邻居（首轮推荐）

3 个轨道面同倾角、同高度，槽位间隔 4°，轨道面间隔 2°：

| 编号 | 角色 | 高度 km | 倾角° | RAAN° | 相位° | 面/槽 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | pre | 550 | 53 | 0 | 0 | P0/S0 |
| S2 | pre | 550 | 53 | 0 | 8 | P0/S2 |
| S3 | A | 550 | 53 | 0 | 4 | P0/S1 |
| S4 | E0 | 550 | 53 | 2 | 0 | P1/S0 |
| S5 | E1 | 550 | 53 | 4 | 4 | P2/S1 |
| S6 | E2 | 550 | 53 | 2 | 8 | P1/S2 |
| S7 | J | 550 | 53 | 2 | 4 | P1/S1 |
| S8 | post | 550 | 53 | 4 | 0 | P2/S0 |
| S9 | post | 550 | 53 | 4 | 8 | P2/S2 |

- 18 条四邻居边的距离约 242–966 km，全部在 1650 km 内，120 秒内基本不变。
- 这是**静态四邻居**：每颗星始终 4 个邻居；没有自然断链。
- 适合首轮验证数据流、最短路径、数值等价；不引入链路变化这个额外变量。

#### 方案 T2：动态四邻居（链路实验推荐）

3 个轨道面用不同倾角，制造相对漂移；四邻居边在 t=0 仍全部可见，但有一条边在窗口内接近门限，可做切换实验：

| 编号 | 角色 | 高度 km | 倾角° | RAAN° | 相位° | 面/槽 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | pre | 550 | 53 | 0 | 0 | P0/S0 |
| S2 | pre | 550 | 53 | 0 | 8 | P0/S2 |
| S3 | A | 550 | 53 | 0 | 4 | P0/S1 |
| S4 | E0 | 550 | 49 | 6 | 0 | P1/S0 |
| S5 | E1 | 550 | 45 | 12 | 4 | P2/S1 |
| S6 | E2 | 550 | 49 | 6 | 8 | P1/S2 |
| S7 | J | 550 | 49 | 6 | 4 | P1/S1 |
| S8 | post | 550 | 45 | 12 | 0 | P2/S0 |
| S9 | post | 550 | 45 | 12 | 8 | P2/S2 |

- t=0 时 18 条边全部可见，距离约 483–1542 km；四邻居完整。
- 同轨边 483/966 km，0–1 和 1–2 跨轨边约 724–808 km，0–2 跨轨边约 1447–1617 km。
- 把 **S3–S5（A–E1）** 设为 `switch_link`，`switch_acquire_km=1500`、`hysteresis_km=50`：t=0 距离 1496 km，链路通；约 78 秒后距离超过 1550 km，链路断；A→E1 的最短路从“直连 S3–S5”改为“S3–S7–S5”。
- 这条边正好在 A→E1 的专家分发路径上；断链后 E1 仍然可以通过 J 收到 token，数据流不会失败，但路径变了。这正好用来观察“最短路重算”对专家并行的影响。
- 代价：断链后 S3/S5 只有 3 个邻居；这是动态实验，不是静态四邻居。首轮建议先用 T1，再用 T2。

### 2.5 T2 的 18 条边距离（t=0，km）

| 边 | 距离 | 边 | 距离 |
| --- | --- | --- | --- |
| S1–S2 | 965.6 | S1–S3 | 483.1 |
| S1–S4 | 724.4 | S1–S8 | 1446.9 |
| S2–S3 | 483.1 | S2–S6 | 773.3 |
| S2–S9 | 1541.8 | S3–S5 | 1496.0 |
| S3–S7 | 749.8 | S4–S6 | 965.6 |
| S4–S7 | 483.1 | S4–S8 | 724.4 |
| S5–S7 | 748.4 | S5–S8 | 483.1 |
| S5–S9 | 483.1 | S6–S7 | 483.1 |
| S6–S9 | 770.9 | S8–S9 | 965.6 |

全部 ≤1542 km，`acquire_km=1650` 时全部可见。

---

## 3. 数据流：A 分发、专家直发 J、J 合并

### 3.1 一次 L14 前向

设 L14 输入为 `x`，A=S3，专家 E0/E1/E2=S4/S5/S6，J=S7：

```text
1. S2 → S3：把 L13 的输出 x 发给 A
2. A: h = x + Attention(LayerNorm1(x))
3. A: z = LayerNorm2(h)
4. A: logits = gate(z); probs = softmax(logits); top1 得到 (expert, score)
5. A → E0/E1/E2：按 expert 分组，发送 z 的 token 行 + token 行号
6. A → J：发送 h（post-attention 残差）+ token 行号 + 每个 token 的 expert/score
7. E0/E1/E2 → J：各专家计算 y = MLP_expert(z_rows)，把 y 和行号直接发给 J
8. J：等齐 h + 所有专家结果后，out = h + scatter_add(score × y)
9. J：用 out 作为 L15 的输入，继续算 L15–L19
10. J → S8：把 L19 输出发到后段流水线
```

关键点：

- **A 必须把 h 发给 J**。专家只返回 `MLP(z)`，没有残差；J 要完成 `h + Σ score·y` 才能还原 L14 的输出。A 不合并、不等待专家，只负责分发。
- **专家结果直接到 J**，不经过 A；J 是 L14 的合并点，也是 L15 的计算点。
- **J 需要路由元数据**：token 行号、每个 token 的 expert/score、每个 expert 的 token 数。A 在 `moe_residual` 帧里一起发。
- **J 的合并是一个 barrier**：它要等 h 和所有非空专家的结果；哪个专家慢，J 就等哪个。
- **KV Cache**：L14 的 attention KV 在 A；L15–L19 的 KV 在 J；专家无状态。
- **数值等价**：使用 checkpoint 的同一份 gate 和专家权重，top-1 时 score=1；J 的 `h + Σ score·y` 与本地 `Qwen3MoeSparseMoeBlock` 的数学结果一致（BF16 误差内）。

### 3.2 最短路：在 18 条边的完整拓扑上计算

应用层不指定下一跳；A/E/J 之间建立 TCP 连接，内核转发表由 `satellite/simulation/routing_policy.py` 的 Dijkstra 按当前 18 条边的最短传播时延安装。因此“最短路”是真实内核路径，不是应用层写死的。

T2 在 t=0 的关键路径：

| 源 → 目的 | 最短路 | 跳数 | 约时延 |
| --- | --- | --- | --- |
| S3(A) → S7(J) 残差 | S3–S7 | 1 | 2.50 ms |
| S4(E0) → S7(J) 结果 | S4–S7 | 1 | 1.61 ms |
| S5(E1) → S7(J) 结果 | S5–S7 | 1 | 2.50 ms |
| S6(E2) → S7(J) 结果 | S6–S7 | 1 | 1.61 ms |
| S3(A) → S4(E0) 分发 | S3–S1–S4 或 S3–S7–S4 | 2 | 约 4.0 ms |
| S3(A) → S5(E1) 分发 | S3–S5 | 1 | 4.99 ms |
| S3(A) → S6(E2) 分发 | S3–S2–S6 或 S3–S7–S6 | 2 | 约 4.0 ms |
| S7(J) → S8 后段 | S7–S4–S8 或 S7–S5–S8 | 2 | 约 4.1 ms |
| S8 → S9 | S8–S9 | 1 | 3.22 ms |

这张表说明了一个重要现象：**四邻居拓扑不是全连接**。A 到 E0/E2 的物理直线距离只有 580/1119 km，但因为它们不在同一行/列，最短路必须绕 2 跳（约 4 ms）；A 到 E1 虽然是 1 跳，但链路长 1496 km（约 5 ms）。因此 L14 的合并等待时间由“分发到最慢专家 + 专家计算 + 结果回 J”决定，E1 往往是最慢分支。

T2 的 S3–S5 断链后，A→E1 变成 S3–S7–S5（2 跳，约 5.0 ms），路径改变但时延接近；这可以用来观察“路由重算”而不是单纯时延增加。这里是 **S7 的内核转发**，不是 S7 应用层转发；S7 的 worker 仍然只处理自己的 L15–L19。

### 3.3 传输帧

在现有 `transport.py` 的 8 字节头 + JSON 头 + 二进制载荷上增加：

| kind | 方向 | 头字段 | 载荷 |
| --- | --- | --- | --- |
| `moe_dispatch` | A → E | `id, pos, expert, indices` | `z` 的 token 行，BF16，`m×hidden` |
| `moe_residual` | A → J | `id, pos, n, indices, experts, scores, counts` | `h`，BF16，`n×hidden` |
| `moe_result` | E → J | `id, pos, expert, indices` | `y`，BF16，`m×hidden` |
| `moe_ack` | J → A | `id, pos` | 空 |
| `release` | A → E/J；J → S8 | `id` | 空 |

- `scores` 只在 A→J 的残差帧里；专家不需要知道权重，只算纯 MLP。
- `counts` 告诉 J 每个专家应该来多少 token；为 0 的专家不会收到 dispatch，也不会有 result。
- A 发完 dispatch/residual 后等 J 的 `moe_ack`，再处理下一个 step。这样 J 的合并状态一次只有一个，release 顺序也确定。
- J 合并完成后先回 ack，再算 L15；A 可以在 J 算 L15 时准备下一步，但不会无限跑远。

### 3.4 启动、release 与失败

- J 先起监听，连下游 S8；专家起监听，连 J；A 起监听，连 J 和三个专家；S2 连 A；S8 连 S9；S9 连 S1。所有连接都带重试。
- A 处理 `release`：清 L14 KV，给三个专家发 release，给 J 发 release；J 清 L15–L19 KV 后把 release 转发给 S8。
- J 如果在等专家结果时收到 release，必须先把当前 step 的合并做完或标记丢弃，不能把半成品传给 L15；v2 用 A 等 ack 的串行化避免这个竞态。
- 任一专家连接断开、帧校验失败、token 行号不匹配：按现有策略 fail-fast，记录 `peer_failure` 并退出，避免 KV 已前进却重放。
- J 的合并等待和 A 的 ack 等待都设置超时（例如 120 秒）；超时按 `peer_failure` 处理，避免某个专家或 J 失效时永久阻塞。

---

## 4. 与当前项目的对比

| 维度 | 当前项目 | v2 |
| --- | --- | --- |
| 模型 | Qwen3-0.6B 稠密 | Huihui-MoE-1B-A0.6B-SFT，Qwen3Moe，28 层，每层 3 专家，top-1 |
| 并行方式 | 纯流水线 | 流水线 + 单层专家并行 |
| 卫星数 | 7 | 9 |
| 编号 | S1–S7 流水线 | **S1–S9 按数据流**：S1–S2 前段、S3=A、S4–S6 专家、S7=J、S8–S9 后段 |
| A 卫星 | 无 | **S3 只承载 L14 attention+router** |
| J 卫星 | 无 | **S7 收 h + 专家结果，合并后算 L15–L19** |
| 专家结果去向 | 无 | **S4–S6 → S7 直发**，不经过 A |
| 切分粒度 | 层 | 层 + 专家；L14 的 attention/router 与 3 个 FFN 分离 |
| 拓扑 | ring_chord，8 边，度数 2–3 | **3×3 四邻居网格，18 边，度数 4** |
| 轨道 | 2 面，5° 同轨间隔，跨面变化 | **3 面 × 3 槽位；T1 静态 4°/2°；T2 动态 4°/6°/12°** |
| 数据流 | S1→…→S7→S1 | S1→S2→S3(A)→{S4,S5,S6}→S7(J)→S8→S9→S1；A 另发 h 给 J |
| KV Cache | 每阶段本段层 | A 存 L14；J 存 L15–L19；专家无状态 |
| 传输 | 每阶段一个下游连接 | A→J、A→E0/E1/E2、E0/E1/E2→J、J→S8；新增 5 类帧 |
| 指标 | TTFT/TPOT/逐阶段 forward | 加 A 的 router/dispatch、J 的 combine/等待、专家负载、路径 |
| 校验 | 层分配、生成步数、链路 | 加角色、A/J 事件、专家 token 数、最短路/链路一致性 |
| 规划 | balanced/manual/evaluate/profiled/orbit_aware | v2 用 **manual** 固定 `[6,7,1,5,5,4]`；高级策略暂不适用于专家粒度 |

---

## 5. 配置变化

### 5.1 主配置

```yaml
# model.yaml
model_path: ../../models/Huihui-MoE-1B-A0.6B-SFT
dtype: bfloat16
layers: auto
```

```yaml
# constellation.yaml（T1 静态四邻居）
satellite_count: 9
orbit_elements:
  - [550, 53, 0, 0]    # S1 P0/S0
  - [550, 53, 0, 8]    # S2 P0/S2
  - [550, 53, 0, 4]    # S3 P0/S1 (A)
  - [550, 53, 2, 0]    # S4 P1/S0 (E0)
  - [550, 53, 4, 4]    # S5 P2/S1 (E1)
  - [550, 53, 2, 8]    # S6 P1/S2 (E2)
  - [550, 53, 2, 4]    # S7 P1/S1 (J)
  - [550, 53, 4, 0]    # S8 P2/S0
  - [550, 53, 4, 8]    # S9 P2/S2
topology: custom
edges:
  - [1, 2, 2000]
  - [1, 3, 2000]
  - [1, 4, 2000]
  - [1, 8, 2000]
  - [2, 3, 2000]
  - [2, 6, 2000]
  - [2, 9, 2000]
  - [3, 5, 2000]
  - [3, 7, 2000]
  - [4, 6, 2000]
  - [4, 7, 2000]
  - [4, 8, 2000]
  - [5, 7, 2000]
  - [5, 8, 2000]
  - [5, 9, 2000]
  - [6, 7, 2000]
  - [6, 9, 2000]
  - [8, 9, 2000]
switch_link: [3, 5]
```

T1 的 S3–S5 只有 483 km，低于默认 `switch_acquire_km=1100`，所以 120 秒窗口内不会断开；这个字段与 T2 共用，T2 才把它设为 1500。

```yaml
# experiment.yaml
extends: ../../configs/base.yaml
components:
  host: host.yaml
  model: model.yaml
  constellation: constellation.yaml
  network: network.yaml
  node_profiles: node_profiles.yaml
  workload: workload.yaml
partition:
  strategy: manual
  window_s: 120
  step_s: 5
  new_tokens: 16
  outage_penalty_ms: 500
stage_order: [1, 2, 3, 7, 8, 9]
layers: [6, 7, 1, 5, 5, 4]
moe:
  layer: 14
  gateway: 3
  experts: [4, 5, 6]
  join: 7
```

### 5.2 配置语义与校验

- `satellite_count=9`：9 个容器。
- `stage_order` 长度 6：流水线阶段 S1,S2,S3(A),S7(J),S8,S9；专家 S4–S6 不在其中。
- `layers` 长度 6，和 `stage_order` 对齐；A 的层数是 1（L14），但只算 attention/router。
- `moe.gateway=3`：A 星。
- `moe.experts=[4,5,6]`：3 个专家星。
- `moe.join=7`：J 星，必须是 `stage_order` 中 gateway 的下一个阶段。
- 校验：
  - `len(experts) == model.num_experts`；
  - `satellites - len(experts) == len(layers) == len(stage_order) == 6`；
  - `stage_order` 是流水线卫星的排列，以 S1 开头；
  - gateway 的层区间恰好 1 层，且等于 `moe.layer`；
  - join 是 gateway 的下一个流水线阶段，`join.begin = gateway.end`；
  - experts 不在 `stage_order`；
  - `stage_count <= 模型层数`；
  - 使用 `moe` 时只允许 `manual` 或 `balanced`；v2 用 manual，因为 A 必须恰好 1 层。
- 没有 `moe` 时，行为退回当前逻辑；旧的 7 星稠密示例保持可用。

### 5.3 T2 动态配置

复制 `constellation.yaml` 为 `constellation-dynamic.yaml`，把 9 行轨道换成 T2 表（倾角 53/49/45，RAAN 0/6/12），并加：

```yaml
switch_link: [3, 5]
switch_acquire_km: 1500
hysteresis_km: 50
```

`network.yaml` 的 `acquire_km: 1650` 不变。T2 的 18 条边在 t=0 仍全部可见；约 78 秒后 S3–S5 按 `switch_acquire_km` 断开。

---

## 6. 代码改动清单

| 文件 | 改动 | 风险/说明 |
| --- | --- | --- |
| `satlab/models/adapters/qwen3_moe.py` | **新增**：`Qwen3MoeStage`（普通）、`Qwen3MoeRouterStage`（A）、`Qwen3MoeJoinStage`（J）、`Qwen3MoeExpertStage`（E） | 核心；需数值等价测试 |
| `satlab/models/registry.py` | 注册 `qwen3_moe`；按 role 选择类 | 保持 dense 分支 |
| `satlab/inference/stage.py` | `build_stage(role, rank, node, cfg, root)` | 调用方只有 worker |
| `satlab/inference/worker.py` | 4 种角色；A 分发/等 ack；专家直发 J；J 多连接合并；release 扇出 | 主要运行时改动；注意死锁/竞态 |
| `satlab/inference/transport.py` | 复用 `frame/send_frame`；新增帧 kind | 不破坏旧格式 |
| `satlab/inference/scheduler.py` | 基本不改（S1 仍是入口） | 低风险 |
| `satlab/config.py` | 新增 `moe.join`；计算 `stage_count`/`roles`；校验 A 恰好 1 层、J 紧随 A | 高风险，需覆盖旧配置 |
| `satlab/planning/plan.py` | `deployment_plan` 用 `stage_count`；输出 `gateway/join/expert_stages/roles` | 影响 plan 结构 |
| `satlab/planning/planner.py` | 用 `len(layers)`；MoE 只允许 manual/balanced | 保持 dense 行为 |
| `deploy/opensn/instance_spec.py` | GPU 选择器数量按 `satellites`，不再按 `layers` | 必改 |
| `satlab/orchestration/deployment.py` | 9 星启动/状态；就绪超时 600s；worker 连接 deadline 600s | 低风险 |
| `satlab/orchestration/experiment.py` | `freeze` 自动带新 plan 字段 | 低风险 |
| `satlab/observability/events.py` | 区分 pipeline/gateway/join/expert；专家事件不要求 forward | 中风险 |
| `satlab/observability/verify.py` | 校验 A 的 `moe_route`、J 的 `moe_combine`、专家 token 数、旧 run 兼容 | 中风险 |
| `examples/local-rtx4060-moe-9sat-ep/` | **新增**：T1 主配置、T2 动态配置、README、请求、checkpoint.sha256 | 交付主入口 |
| `examples/local-rtx4060-moe-7sat-local/` | **新增**：7 星同模型全本地基线 B0 | 对照 |
| `satellite-inference-main/.gitignore` | 增加新模型目录 | 防止 2.26 GB 权重入库 |
| `docs/moe-expert-parallelism.md` | 新增：3×3 拓扑、A/J 数据流、配置、实验 | 文档 |
| `README.md`、`docs/configuration.md`、`docs/partitioning.md` | 更新卫星数/层数语义、MoE 示例、策略限制 | 文档 |
| `local/satlab.ps1` | 增加 9 星 MoE 的 plan/run/demo 入口 | 本机脚本 |
| `tests/` 或 `local/` 脚本 | 单层数值等价、4 邻居度数、最短路径、帧编解码 | 建议新增 |

**明确不改**：`orbits.py` 的轨道公式、`topology.py` 的建链判定（只用 custom 边）、`routing_policy.py` 的 Dijkstra、`opensn_controller.py` 的生命周期、`metrics.py` 的 TTFT/TPOT 定义。

---

## 7. 观测与校验

### 7.1 新增事件

- A（S3）每个 step 一条 `moe_route`：
  - `id, pos, n, counts`（各专家 token 数）、`router_ms, dispatch_ms, ack_wait_ms, bytes_out`
- J（S7）每个 step 一条 `moe_combine`：
  - `id, pos, n, expected_counts, arrived_at`（各专家结果到达时间）、`combine_ms, wait_ms, bytes_in`
- 专家（S4–S6）每个被调用 step 一条 `expert_forward`：
  - `id, pos, expert, tokens, compute_ms, recv_bytes, send_bytes`
- J 继续写 `forward`（L15–L19 的计算），A 没有 `forward`（它不算完整层）。

### 7.2 校验不变量

1. 流水线阶段 S1/S2/S8/S9 的 `ready.layers` 与 `partition-plan.json` 一致；A 的 `ready.layers=[13]`，J 的 `ready.layers=[14..18]`；专家 `ready.layer/expert/gateway/join` 与 `expert_stages` 一致。
2. 每个请求：
   - S1/S2/S8/S9 的 `forward` 次数 = token 数；
   - A 的 `moe_route` 次数 = token 数；
   - J 的 `moe_combine` 次数 = token 数，J 的 `forward` 次数 = token 数；
   - 专家 `expert_forward.tokens` 之和 = A 的 `counts` 之和 = `n`（top-1）。
3. 对每个 `(id,pos,expert)`：`expert_forward.tokens` 等于 A 的 `moe_route.counts[expert]`；没有 token 的专家允许没有事件。
4. 链路更新与 `topology-trace.jsonl` 一致；T2 的 S3–S5 切换在事件中有记录。
5. 旧 run（无 `moe` 字段）跳过 2/3，只做原有校验。

### 7.3 路径核对

- 应用层只记录源/目的（S3→S4、S4→S7 等）；实际路径由 `routing_policy` 安装。
- 可在运行后对关键节点执行 `ip route get <dst>`，或解析 `network-events.jsonl` 的 `routes` 事件，核对 A→E0 是 2 跳、E0→J 是 1 跳、A→J 是 1 跳。
- T2 断链后核对 A→E1 从 1 跳变为 2 跳。

---

## 8. 实验方案

### 8.1 实验矩阵

| 编号 | 模型 | 卫星 | 模式 | 目的 |
| --- | --- | --- | --- | --- |
| A | Qwen3-0.6B 稠密 | 7 | 纯流水线 | 当前项目基线 |
| B0 | Huihui-MoE | 7 | 每层 3 专家全本地 | 同模型、无 EP 的粗对照 |
| B1（可选） | Huihui-MoE | 9 | 同样 9 星拓扑，L14 专家在 A 本地 | 严格 EP 归因 |
| **C1** | **Huihui-MoE** | **9** | **T1 静态四邻居，L14 EP** | **首轮目标** |
| C2 | Huihui-MoE | 9 | T2 动态四邻居，S3–S5 切换 | 链路切换实验 |
| C3 | Huihui-MoE | 9 | 手动 cut S3–S5 / S3–S7 | 故障/重路由 |

- B0 与 C1 的模型相同，但卫星数/拓扑不同；若要严格隔离 EP，做 B1：同样 9 星、同样层分配，唯一区别是 L14 的 3 个专家在 A 本地执行。B1 的 S4–S6 可以空载。
- 首轮先做 A/B0/C1；C2/C3 是第二轮。

### 8.2 实施步骤

1. **离线检查**
   - `./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml`
   - 确认 `satellites=9`、`stage_count=6`、`stage_order=[1,2,3,7,8,9]`、`layers=[6,7,1,5,5,4]`、`moe.gateway=3`、`moe.experts=[4,5,6]`、`moe.join=7`。
   - `./satctl orbit ...` 确认 18 条边、9 个节点、T1 全部可见；T2 的 S3–S5 距离 1496 km、约 78 秒后断。
2. **数值等价**
   - 对 L14 做本地路径（attention+router+3 experts+combine）与分布式路径（A + 3 experts + J combine）对比；BF16 容差内一致。
   - 对 B0 与 C1 的完整 token 序列对比；若分叉，记录首个分叉位置。
3. **部署**
   - `sudo ./satctl up ...`；`status` 应显示 9 容器、9 worker、18 链路；A 有 3 条专家连接；J 有 4 条入连接（A + 3 专家）。
   - `nvidia-smi` 记录显存；若 OOM，走第 9 节回退。
4. **功能与预热**
   - 冷启动一次，预热一次；用固定 3 条请求记录 TTFT/TPOT。
5. **端到端 run**
   - `sudo ./satctl run ...`；`verify`；记录 metrics/events。
6. **链路实验**
   - T1 下 `cut --link 3 5`，观察 A→E1 从 1 跳变 2 跳；`restore`。
   - T2 下等待自然切换，或用 `cut` 做确定性版本。
   - `cut --link 3 7` 断 A→J，观察 J 是否还能通过 S3–S1–S4–S7 等绕行拿到 h；如果绕行成功，说明四邻居的容错；如果失败，记录。
7. **回归**
   - 旧 7 星稠密示例 `plan`/`verify` 不回归。

### 8.3 验收标准

- 9 个 worker 全部 ready，无 OOM，无 `peer_failure`。
- L14 数值等价通过。
- J 的 `moe_combine` 次数 = 每请求 token 数；专家 token 数之和 = A 的 counts 之和。
- `verify` 通过；T1 的 18 条边全部与轨迹一致；T2 的 S3–S5 切换有记录。
- `metrics.json` 有 TTFT/TPOT；事件中有 A 的 dispatch、J 的 wait/combine、专家负载。
- 旧 7 星示例不回归。

### 8.4 预期现象（假设）

- **H1**：A→J 残差是 1 跳，E0/E1/E2→J 结果都是 1 跳；J 的等待主要来自“A→最慢专家的分发 + 专家 MLP”，而不是结果回传。
- **H2**：A→E0/E2 受四邻居约束要绕 2 跳（约 4 ms），A→E1 虽然 1 跳但链路长（约 5 ms）；E1 往往是最慢分支。
- **H3**：T2 的 S3–S5 断开后，A→E1 改走 S3–S7–S5，路径变化但时延接近；这能说明“最短路重算”而不只是链路变慢。
- **H4**：9 个容器的冷启动比 7 个更慢；`run` 的 TTFT 包含冷启动，必须同时报告预热后的 `generate`。
- **H5**：top-1 下单个 decode token 只激活 1 个专家；专家并行度来自不同 token/请求落到不同专家，不是“一个 token 同时算 3 个专家”。

---

## 9. 风险与回退

| 风险 | 触发 | 影响 | 应对 |
| --- | --- | --- | --- |
| **显存不足（Out Of Memory，OOM）** | 9 容器 + 总权重 2.25 GB + 每进程 CUDA 上下文；GPU 8 GB，桌面已占约 1.6 GB | worker 启动失败/推理 OOM | 先空载加载测试；回退：`max_active=1`、`max_context=256`、`max_new_tokens=12` → 改 `PYTORCH_ALLOC_CONF` 为 `expandable_segments:True` → 换 2 专家 0.88B 模型（需重排 8/9 星拓扑） |
| **J 合并状态/ack 复杂** | A 等 ack、J 多连接、release 竞态 | 死锁/半成品/校验失败 | 先用单请求 + 单步测试；J 一次只保留一个 pending step；A 等 ack 后再发下一步；release 后置 |
| **四邻居全局不可行** | 9 星、1650 km、全球均匀星座 | 同轨间隔 120°，链路不可见 | 用 3×3 局部星群；T1/T2；若必须全球，需 81 星或改门限 |
| **局部星群动力学弱** | 相对几何几乎不变 | 没有自然断链 | T1 做静态对照；T2 用不同倾角 + S3–S5 阈值切换；或手动 cut |
| **T2 近门限边** | 0–2 跨轨边 1447–1617 km | 可能抖动/断链 | 只指定 S3–S5 为 switch_link；其余用 1650 门限；T1 更稳 |
| **模型兼容性** | checkpoint 4.52.4 布局，worker 5.17 | 整模型加载不匹配 | 按 per-expert key 加载到自建模块；先做单层测试 |
| **冷启动** | 9 个进程首次 CUDA 初始化 | `run` TTFT 被冷启动主导 | 预热；`run` 与 `generate` 分开报告；超时 600s |
| **专家负载不均** | top-1 router 集中 | J 等待某个专家 | 记录 counts；换提示/并发；后续加均衡 |
| **规划器不适用** | 高级策略按整层计费 | 分层偏差 | v2 只用 manual；高级策略报错 |
| **输出质量** | 第三方 SFT 模型 | 回答不理想 | 固定提示、B/C 对比；只报告系统指标 |

### 9.1 回退方案

1. **T1 静态四邻居**：如果 T2 的近门限边抖动，先用 T1；18 条边 242–966 km，稳定。
2. **2 专家 0.88B 模型**：如果 1.12B 模型 + 9 容器 OOM，换 `Huihui-MoE-0.8B-2E`，并相应改成 2 个专家星；拓扑可以是 3×3 去掉一个角或 2×4 局部网格，需要单独排。
3. **B1 同拓扑本地**：如果 B0/C1 的差异被卫星数/拓扑混淆，做 B1：同样 9 星，L14 专家在 A 本地，S4–S6 空载。
4. **合成 MoE**：如果真实模型加载失败，用 Qwen3-0.6B + 复制专家 + 固定 router 的合成方案；不是真实 MoE，只验证系统机制。

---

## 10. 实施顺序与提交计划

| 步骤 | 内容 | 提交信息（示例） |
| --- | --- | --- |
| 0 | 本文 v2 规划 | `docs: 修订 MoE 专家并行规划为 9 星四邻居架构` |
| 1 | 下载模型、sha256、T1/T2 配置、离线 plan/orbit | `chore: 引入 3 专家 MoE 模型与 9 星四邻居示例` |
| 2 | 配置/角色/阶段数改造 | `feat: 支持 A/J/专家角色与 9 星配置` |
| 3 | Qwen3Moe 四个 stage 类 + 数值等价 | `feat: 新增 Qwen3Moe 路由/专家/合并 stage` |
| 4 | A 分发、专家直发 J、J 合并与 ack | `feat: 实现 L14 专家并行数据流` |
| 5 | 部署/观测/verify 扩展 | `feat: 扩展部署状态与校验到 A/J/专家角色` |
| 6 | 示例、文档、B0 基线 | `docs: 新增 9 星 MoE 专家并行示例与对照` |
| 7 | 实跑 C1/C2、指标、结果 | `experiment: 记录 9 星 MoE 专家并行首轮结果` |
| 8 | 旧 7 星回归 | `fix: 保持稠密 7 星流水线兼容` |

预计工作量：配置/规划 1 天，MoE 四个 stage 1.5–2 天，worker 多连接/ack 2 天，观测/校验 1 天，示例/文档/实验 2 天；合计约 6–8 个工作日。主要不确定性是 9 容器显存与 J 的合并状态机。

---

## 11. 需要你确认的决策

以下默认值按你 5 点反馈选取；如无异议，回复“按 v2 执行”即可。若要调整，请指出编号：

1. **9 星 3×3 四邻居局部星群**：S1/S2 前段，S3=A，S4–S6=专家，S7=J，S8/S9 后段；层 `[6,7,1,5,5,4]`。
2. **A=S3 只承载 L14 attention+router**；J=S7 承载 L15–L19 并合并；专家结果直发 J，A 另发 h+路由元数据。
3. **拓扑 T1 还是 T2**：T1 静态四邻居（首轮推荐）；T2 用不同倾角 + S3–S5 阈值切换做链路实验。两者都保留，先用哪个？
4. **基线**：保留 7 星 B0 粗对照；是否再加 9 星同拓扑 B1（L14 专家在 A 本地）做严格 EP 归因？
5. **动态实验**：T2 自然切换，还是用 `cut --link 3 5` 手动断链做确定性实验？建议先手动 cut，再跑自然切换。
6. **模型下载**：允许下载约 2.26 GB 的 Huihui-MoE-1B-A0.6B-SFT 到 WSL，并固定 revision。
7. **提示词/负载**：沿用当前 3 条中文请求；C2/C3 另加一条在 75 秒到达、生成 128 token 的长请求，以覆盖切换时刻。

确认后我再开始改代码；在确认之前不会改动 `satellite-inference-main/` 下的任何源码。
