# 卫星网络 MoE 专家并行推理改造规划（v3，最终拓扑 T1-12 / T2-12）

**文档生成日期**：2026-12-02 21时 ｜ **最后一次修改日期**：2026-12-03 15时

> 状态：**拓扑已确认，等待开始实施**。本文只做规划与对比，尚未修改项目代码。
> 目标：在现有卫星流水线推理平台上，把 **1 个 Transformer 层**的 MoE（Mixture of Experts，混合专家）FFN（Feed-Forward Network，前馈网络）专家拆到多颗卫星；L14 的 attention+router 单独一颗星，3 个专家星的结果直接发给计算 L15 的卫星，由 L15 卫星完成合并。
> 最终拓扑：**T1-12 / T2-12**，即 3×3 网格中只保留 12 条真正物理相邻的边；不使用 P0–P2、槽位 0–槽位 2 的 6 条环面补边。

---

## 0. 相对 v2 的最终变化

| 项目 | v2 | v3（最终） |
| --- | --- | --- |
| 拓扑 | 18 边环面，每颗星 4 邻居 | **12 边真 3×3 网格**；中心 4 邻居，边 3，角 2 |
| P0–P2 / 槽位 0–槽位 2 | 作为 4 邻居补边 | **不作为主拓扑**；它们能连，但不是物理相邻边 |
| 13/18 边方案 | 可选 | **不采用** |
| 动态切换边 | S3–S5（P0–P2 长边） | **S3–S7（A→J，12 边内真实相邻边）** |
| 部署位置 | J 中心、A 北、专家东/南/西 | **保持不变**；在 12 边下重新核算跳数与距离 |
| 卫星数 | 9 | 9 |
| 层分配 | 6/7/1/5/5/4 | 6/7/1/5/5/4 |
| 模型 | Huihui-MoE-1B-A0.6B-SFT | 同左 |

一句话：**9 颗星排成 12 边真 3×3 网格；J 在中心，A 在北，E0/E1/E2 在西/南/东；A→J 和三个专家→J 都是 1 跳；A→三个专家都是 2 跳。T1-12 静态，T2-12 在约 100 秒时断开 S3–S7（A→J），观察残差路径重算。**

---

## 1. 当前项目基线

| 维度 | 当前实现 |
| --- | --- |
| 模型 | Qwen3-0.6B，28 层，稠密 FFN |
| 并行方式 | 纯流水线 |
| 卫星数 | 7 |
| 每星层数 | 4 层（`balanced`） |
| 拓扑 | `ring_chord`：`1-2-3-4-5-6-7-1` + `2-6`，8 条边 |
| 度数 | S2/S6 为 3，其余为 2；**不是四邻居** |
| 传输 | 每颗星一个下游 TCP（Transmission Control Protocol，传输控制协议）连接 |
| KV Cache（Key-Value Cache，键值缓存） | 按请求保存在执行对应层的卫星 |
| 指标 | TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，单 token 生成时延） |

当前 7 星拓扑：

```text
S1 – S2 – S3 – S4 – S5 – S6 – S7
 |                              |
 +------------------------------+      外加 S2 – S6 一条弦
```

**这不是你描述的“同轨前后 + 左右相邻 = 4 邻居”**；它是一维逻辑环 + 一条弦。v3 改为真正的 3×3 平面网格。

---

## 2. 物理可行性：为什么必须是局部星群

如果要求每颗星都和同轨前后两颗、左右相邻轨道两颗相连，并且链路仍满足当前项目的 1650 km 建链门限：

- 550 km 高度、1650 km 直线距离，对应地心角约 **13.7°**。
- 同一轨道面均匀放 K 颗星，相邻间隔 360°/K；要 ≤13.7°，需要 **K ≥ 27**。
- 3 个轨道面就是 **81 颗星**；即使 2 个面也要 54 颗。8 GB GPU 上部署 81 个容器不现实。
- 如果只有 9 颗星、3 个面、每面 3 颗，同轨间隔是 120°，约 1.2 万 km，链路不可见。

因此 v3 采用 **3 个轨道面 × 3 个槽位的局部星群**，槽位间隔 4°、轨道面间隔 2°（T1）或 6°/12°（T2），整个星群跨度约 500–1500 km。它是“卫星簇/局部网格”，不是全球均匀星座。

**关于 P0–P2 和槽位 0–槽位 2：**

- 它们**可以建链**，因为距离和视线仍满足 1650 km 门限；T1 下 P0–P2 约 483 km、槽位 0–槽位 2 约 966 km；T2 下 P0–P2 约 1447–1542 km。
- 但它们**不是物理相邻边**，而是隔着中间轨道面/隔着一个槽位的长链路。
- 所以 v3 **不把它们放进主拓扑**；主拓扑只用 12 条真正相邻的边。

---

## 3. 最终拓扑：12 边真 3×3 网格

### 3.1 布局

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

12 条边（只连同轨相邻和跨轨相邻）：

```text
同轨相邻：
  1-3, 3-2
  4-7, 7-6
  8-5, 5-9
跨轨相邻：
  1-4, 4-8
  3-7, 7-5
  2-6, 6-9
```

排序后的候选边：

```text
1-3, 1-4,
2-3, 2-6,
3-7,
4-7, 4-8,
5-7, 5-8, 5-9,
6-7, 6-9
```

共 12 条。

### 3.2 每颗星的邻居与度数

| 卫星 | 角色 | 邻居 | 度数 |
| --- | --- | --- | --- |
| S1 | pre | S3, S4 | 2 |
| S2 | pre | S3, S6 | 2 |
| S3 | A | S1, S2, S7 | 3 |
| S4 | E0 | S1, S8, S7 | 3 |
| S5 | E1 | S8, S9, S7 | 3 |
| S6 | E2 | S2, S9, S7 | 3 |
| S7 | J | S3, S4, S5, S6 | **4** |
| S8 | post | S4, S5 | 2 |
| S9 | post | S5, S6 | 2 |

**J 是唯一 4 邻居**，它的 4 个邻居正好是 A(S3) + E0(S4) + E1(S5) + E2(S6)。这是把 J 放中心、A 放北、三个专家放西/南/东的直接结果。

**边界节点只有 2–3 个邻居**。这是“只连物理相邻边”的必然结果：3×3 平面网格的中心是 4 邻居，边是 3，角是 2。要让每颗星都 4 邻居，只能加环面补边，而那就是你质疑的长链路。v3 明确选择前者。

### 3.3 为什么这个布局是“数据流最近”的

数据流的关键约束是：**J 必须同时与 A 和三个专家相邻**，因为 J 要等 A 的残差 `h` 和三个专家的结果。3×3 网格里只有中心有 4 个邻居，所以 J 必须放中心；A 和三个专家占 J 的四个邻居；A 的两个前段 S1/S2 放 A 的两个空位；剩下两个角放 S8/S9。

在“J 必须与 A 和三个专家相邻”的约束下，这个交叉布局是唯一解（旋转/镜像等价）。它带来的结果：

- **J 的四个输入全部 1 跳**：A→J、E0→J、E1→J、E2→J。
- **A 的两个前段输入 S1/S2 全部 1 跳**。
- **A→三个专家都是 2 跳**：A 的 3 个邻居已经被 S1、S2、J 占满，这是 3×3 平面网格的硬约束。
- **J→S8 是 2 跳，S8→S9 是 2 跳**：后段只能走边界。

如果只按加权距离做 9! 种角色排列的穷举，把 A 放中心、J 放边上会略优；但那样 J 只与 2 个专家相邻，合并 barrier 更差。因此 v3 固定 **J 中心、A 北、E0 西、E1 南、E2 东**。

---

## 4. 轨道：T1-12 与 T2-12

### 4.1 T1-12：静态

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

- 12 条边距离约 242–483 km，全部稳定可见。
- 每颗星的度数为 2/3/4，J 为 4。
- 没有自然断链；适合首轮验证数据流、最短路径、数值等价。

### 4.2 T2-12：动态（S3–S7 切换）

3 个轨道面用不同倾角，制造相对漂移；12 条边仍全部在 1650 km 内，但 A→J（S3–S7）会从约 750 km 漂到约 792 km，可在窗口内按阈值断开：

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

- 12 条边在 t=0 约 483–773 km；t=120 约 483–812 km；全部 <1650 km，全部可见。
- 把 **S3–S7（A→J）** 设为 `switch_link`：
  - `switch_acquire_km=780`、`hysteresis_km=5`。
  - t=0 距离 749.8 km，链路通；约 100 秒后距离超过 785 km，链路断。
  - 断链后 A→J 最短路改为 S3–S1–S4–S7（约 1690 km，5.64 ms）或 S3–S2–S6–S7（约 1740 km，5.80 ms）。
  - A→E1 也经过 S3–S7，断链后改为 S3–S1–S4–S7–S5（约 2438 km，8.13 ms），从 5.00 ms 变 8.13 ms。
  - J 仍然能通过绕行拿到残差；数据流不失败，但 J 的合并等待增加约 3.1 ms。
- 这条边是 12 边内的真实相邻边，不是 P0–P2 长边；动态实验不再依赖环面补边。

### 4.3 12 条边的 T1/T2 距离

| 边 | T1 km | T2 t=0 km | T2 t=120 km |
| --- | --- | --- | --- |
| S1–S3 | 483.1 | 483.1 | 483.1 |
| S3–S2 | 483.1 | 483.1 | 483.1 |
| S4–S7 | 483.1 | 483.1 | 483.1 |
| S7–S6 | 483.1 | 483.1 | 483.1 |
| S8–S5 | 483.1 | 483.1 | 483.1 |
| S5–S9 | 483.1 | 483.1 | 483.1 |
| S1–S4 | 241.6 | 724.4 | 770.7 |
| S4–S8 | 241.6 | 724.4 | 768.4 |
| S3–S7 | 241.2 | 749.8 | 792.4 |
| S7–S5 | 241.2 | 748.4 | 789.4 |
| S2–S6 | 241.6 | 773.3 | 811.8 |
| S6–S9 | 241.6 | 770.9 | 808.3 |

T1 全部 ≤483 km；T2 全部 ≤812 km。T2 的 S3–S7 在约 100 秒超过 785 km，触发切换。

---

## 5. 数据流：A 分发、专家直发 J、J 合并

### 5.1 一次 L14 前向

```text
1. S2 → S3：把 L13 的输出 x 发给 A
2. A: h = x + Attention(LayerNorm1(x))
3. A: z = LayerNorm2(h)
4. A: router → top1 得到 (expert, score)
5. A → S4/S5/S6：按 expert 分组发 z 的 token 行 + 行号
6. A → S7：发 h + 行号 + expert/score + counts
7. S4/S5/S6 → S7：各专家发 y = MLP_expert(z_rows)
8. S7：等齐 h + 所有专家结果，out = h + Σ score·y
9. S7：用 out 作为 L15 输入，继续算 L15–L19
10. S7 → S8 → S9
```

- A 不合并、不等待专家；它只算 attention/router 并分发。
- 专家结果直接到 J，不经过 A。
- A 必须把 `h` 发给 J；否则 J 只有专家输出，无法还原 L14 的残差。
- J 需要 `counts` 知道每个专家应该来多少 token；为 0 的专家没有 dispatch/result。
- KV：A 存 L14；J 存 L15–L19；专家无状态。

### 5.2 12 边下的最短路

| 数据流边 | 最短路 | 跳数 | T2 距离 | T2 时延 |
| --- | --- | --- | --- | --- |
| S1→S2 | S1–S3–S2 | 2 | 966 km | 3.22 ms |
| S2→A | 直连 | 1 | 483 km | 1.61 ms |
| A→J 残差 | 直连 S3–S7 | 1 | 750 km | 2.50 ms |
| E0→J | 直连 S4–S7 | 1 | 483 km | 1.61 ms |
| E1→J | 直连 S5–S7 | 1 | 748 km | 2.50 ms |
| E2→J | 直连 S6–S7 | 1 | 483 km | 1.61 ms |
| A→E0 分发 | S3–S1–S4 | 2 | 1207 km | 4.03 ms |
| A→E1 分发 | S3–S7–S5 | 2 | 1498 km | 5.00 ms |
| A→E2 分发 | S3–S7–S6 | 2 | 1233 km | 4.11 ms |
| J→S8 | S7–S4–S8 | 2 | 1207 km | 4.03 ms |
| S8→S9 | S8–S5–S9 | 2 | 966 km | 3.22 ms |

T2 断链后：

| 数据流边 | 断链后最短路 | 跳数 | 距离 | 时延 |
| --- | --- | --- | --- | --- |
| A→J 残差 | S3–S1–S4–S7 或 S3–S2–S6–S7 | 3 | 1690/1740 km | 5.64/5.80 ms |
| A→E1 分发 | S3–S1–S4–S7–S5 或 S3–S2–S6–S7–S5 | 4 | 2438/2487 km | 8.13/8.30 ms |
| A→E2 分发 | S3–S2–S6 | 2 | 1256 km | 4.19 ms |

S3–S7 同时是 **A→J 残差** 和 **A→E1 分发** 的必经边。断开后两者都变长：A→J 从 2.50 ms 变 5.64 ms；A→E1 从 5.00 ms 变 8.13 ms。E1 本来就是最慢分支，所以 J 的合并等待会增加约 3.1 ms；E0/E2 的结果回 J 仍然是 1 跳。这就是“残差路径和 E1 分发路径被断开、E0/E2 结果不受影响”的实验。

### 5.3 传输帧

| kind | 方向 | 头字段 | 载荷 |
| --- | --- | --- | --- |
| `moe_dispatch` | A → E | `id, pos, expert, indices` | `z` 的 token 行，BF16，`m×hidden` |
| `moe_residual` | A → J | `id, pos, n, indices, experts, scores, counts` | `h`，BF16，`n×hidden` |
| `moe_result` | E → J | `id, pos, expert, indices` | `y`，BF16，`m×hidden` |
| `moe_ack` | J → A | `id, pos` | 空 |
| `release` | A → E/J；J → S8 | `id` | 空 |

- A 发完 dispatch/residual 后等 J 的 `moe_ack`，再处理下一步。
- J 合并完成后先回 ack，再算 L15；A 可以在 J 算 L15 时准备下一步，但不会无限跑远。
- J 的合并等待和 A 的 ack 等待都设超时（例如 120 秒），超时按 `peer_failure` 处理。

### 5.4 启动与 release

- J 先起监听，连下游 S8；专家起监听，连 J；A 起监听，连 J 和三个专家；S2 连 A；S8 连 S9；S9 连 S1。所有连接都带重试。
- A 处理 `release`：清 L14 KV，给三个专家发 release，给 J 发 release；J 清 L15–L19 KV 后把 release 转发给 S8。
- A 等 ack 的串行化避免 J 在等专家结果时收到 release 的竞态。
- 任一专家连接断开、帧校验失败、token 行号不匹配：fail-fast，记录 `peer_failure` 并退出。

---

## 6. 模型与配置

### 6.1 模型

- 模型：`huihui-ai/Huihui-MoE-1B-A0.6B-SFT`
- 固定 revision：`f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0`
- 架构：Qwen3MoeForCausalLM，28 层，每层 3 专家，top-1
- 总参数 1.12B，激活约 0.6B，BF16 约 2.25 GB
- 许可证：Apache-2.0
- 模型页：<https://huggingface.co/huihui-ai/Huihui-MoE-1B-A0.6B-SFT>
- 下载约 2.26 GB；模型目录不进仓库。

### 6.2 主配置

```yaml
# model.yaml
model_path: ../../models/Huihui-MoE-1B-A0.6B-SFT
dtype: bfloat16
layers: auto
```

```yaml
# constellation.yaml（T1-12）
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
  - [1, 3, 2000]
  - [1, 4, 2000]
  - [2, 3, 2000]
  - [2, 6, 2000]
  - [3, 7, 2000]
  - [4, 7, 2000]
  - [4, 8, 2000]
  - [5, 7, 2000]
  - [5, 8, 2000]
  - [5, 9, 2000]
  - [6, 7, 2000]
  - [6, 9, 2000]
switch_link: [3, 7]
```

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

### 6.3 T2-12 动态配置

复制 `constellation.yaml` 为 `constellation-dynamic.yaml`，把 9 行轨道换成 T2 表（倾角 53/49/45，RAAN 0/6/12），并加：

```yaml
switch_link: [3, 7]
switch_acquire_km: 780
hysteresis_km: 5
```

`network.yaml` 的 `acquire_km: 1650` 不变。T2 的 12 条边在 t=0 全部可见；约 100 秒后 S3–S7 断开。

### 6.4 校验

- `len(experts) == model.num_experts`。
- `satellites - len(experts) == len(layers) == len(stage_order) == 6`。
- `stage_order` 是流水线卫星的排列，以 S1 开头。
- gateway 的层区间恰好 1 层，且等于 `moe.layer`。
- join 是 gateway 的下一个流水线阶段，`join.begin = gateway.end`。
- experts 不在 `stage_order`。
- `stage_count <= 模型层数`。
- 使用 `moe` 时只允许 `manual` 或 `balanced`；v3 用 manual。
- 没有 `moe` 时，行为退回当前逻辑；旧 7 星稠密示例保持可用。

---

## 7. 与当前项目的对比

| 维度 | 当前项目 | v3 |
| --- | --- | --- |
| 模型 | Qwen3-0.6B 稠密 | Huihui-MoE-1B-A0.6B-SFT，3 专家，top-1 |
| 并行方式 | 纯流水线 | 流水线 + 单层专家并行 |
| 卫星数 | 7 | 9 |
| 编号 | S1–S7 流水线 | **S1–S9 按数据流**：S1–S2 前段、S3=A、S4–S6 专家、S7=J、S8–S9 后段 |
| A 卫星 | 无 | **S3 只承载 L14 attention+router** |
| J 卫星 | 无 | **S7 收 h + 专家结果，合并后算 L15–L19** |
| 专家结果去向 | 无 | **S4–S6 → S7 直发**，不经过 A |
| 切分粒度 | 层 | 层 + 专家；L14 attention/router 与 3 个 FFN 分离 |
| 拓扑 | ring_chord 8 边，度数 2–3 | **12 边真 3×3 网格**；中心 4，边 3，角 2 |
| 数据流 | S1→…→S7→S1 | S1→S2→S3(A)→{S4,S5,S6}→S7(J)→S8→S9→S1；A 另发 h 给 J |
| KV Cache | 每阶段本段层 | A 存 L14；J 存 L15–L19；专家无状态 |
| 传输 | 每阶段一个下游连接 | A→J、A→E0/E1/E2、E0/E1/E2→J、J→S8；新增 5 类帧 |
| 指标 | TTFT/TPOT/逐阶段 forward | 加 A 的 router/dispatch、J 的 combine/等待、专家负载、路径 |
| 校验 | 层分配、生成步数、链路 | 加角色、A/J 事件、专家 token 数、最短路/链路一致性 |
| 规划 | balanced/manual/evaluate/profiled/orbit_aware | v3 用 **manual** 固定 `[6,7,1,5,5,4]`；高级策略暂不适用 |

---

## 8. 代码改动清单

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
| `examples/local-rtx4060-moe-9sat-ep/` | **新增**：T1-12 主配置、T2-12 动态配置、README、请求、checkpoint.sha256 | 交付主入口 |
| `examples/local-rtx4060-moe-7sat-local/` | **新增**：7 星同模型全本地基线 B0 | 对照 |
| `satellite-inference-main/.gitignore` | 增加新模型目录 | 防止 2.26 GB 权重入库 |
| `docs/120315-moe-expert-parallel-design.md` | 新增：12 边网格、A/J 数据流、配置、实验 | 文档 |
| `README.md`、`docs/113010-configuration.md`、`docs/113010-partitioning.md` | 更新卫星数/层数语义、MoE 示例、策略限制 | 文档 |
| `satellite-inference-main/scripts/satlab.ps1` | 增加 9 星 MoE 的 plan/run/demo 入口 | 项目脚本 |
| `tests/` 或 `local/` 脚本 | 单层数值等价、12 边度数、最短路径、帧编解码 | 建议新增 |

**明确不改**：`orbits.py` 的轨道公式、`topology.py` 的建链判定（只用 custom 边）、`routing_policy.py` 的 Dijkstra、`opensn_controller.py` 的生命周期、`metrics.py` 的 TTFT/TPOT 定义。

---

## 9. 观测与校验

### 9.1 新增事件

- A（S3）每个 step 一条 `moe_route`：`id, pos, n, counts, router_ms, dispatch_ms, ack_wait_ms, bytes_out`
- J（S7）每个 step 一条 `moe_combine`：`id, pos, n, expected_counts, arrived_at, combine_ms, wait_ms, bytes_in`
- 专家（S4–S6）每个被调用 step 一条 `expert_forward`：`id, pos, expert, tokens, compute_ms, recv_bytes, send_bytes`
- J 继续写 `forward`（L15–L19 的计算），A 没有 `forward`。

### 9.2 校验不变量

1. 流水线阶段 S1/S2/S8/S9 的 `ready.layers` 与 `partition-plan.json` 一致；A 的 `ready.layers=[13]`，J 的 `ready.layers=[14..18]`；专家 `ready.layer/expert/gateway/join` 与 `expert_stages` 一致。
2. 每个请求：
   - S1/S2/S8/S9 的 `forward` 次数 = token 数；
   - A 的 `moe_route` 次数 = token 数；
   - J 的 `moe_combine` 次数 = token 数，J 的 `forward` 次数 = token 数；
   - 专家 `expert_forward.tokens` 之和 = A 的 `counts` 之和 = `n`（top-1）。
3. 对每个 `(id,pos,expert)`：`expert_forward.tokens` 等于 A 的 `moe_route.counts[expert]`；没有 token 的专家允许没有事件。
4. 链路更新与 `topology-trace.jsonl` 一致；T2 的 S3–S7 切换在事件中有记录。
5. 旧 run（无 `moe` 字段）跳过 2/3，只做原有校验。

### 9.3 路径核对

- 应用层只记录源/目的（S3→S4、S4→S7 等）；实际路径由 `routing_policy` 安装。
- 可在运行后对关键节点执行 `ip route get <dst>`，或解析 `network-events.jsonl` 的 `routes` 事件，核对：
  - A→J 是 1 跳（T1/T2 切换前）；
  - E0/E1/E2→J 是 1 跳；
  - A→E0/E2 是 2 跳；
  - A→E1 是 2 跳（S3–S7–S5）；
  - T2 切换后 A→J 是 3 跳（S3–S1–S4–S7 或 S3–S2–S6–S7）。

---

## 10. 实验方案

### 10.1 实验矩阵

| 编号 | 模型 | 卫星 | 模式 | 目的 |
| --- | --- | --- | --- | --- |
| A | Qwen3-0.6B 稠密 | 7 | 纯流水线 | 当前项目基线 |
| B0 | Huihui-MoE | 7 | 每层 3 专家全本地 | 同模型、无 EP 的粗对照 |
| B1（可选） | Huihui-MoE | 9 | 同样 9 星拓扑，L14 专家在 A 本地 | 严格 EP 归因 |
| **C1** | **Huihui-MoE** | **9** | **T1-12 静态** | **首轮目标** |
| C2 | Huihui-MoE | 9 | T2-12 动态，S3–S7 约 100 秒断开 | 残差路径切换实验 |
| C3 | Huihui-MoE | 9 | 手动 cut S3–S7 | 确定性故障/重路由 |

### 10.2 实施步骤

1. **离线检查**
   - `./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml`
   - 确认 `satellites=9`、`stage_count=6`、`stage_order=[1,2,3,7,8,9]`、`layers=[6,7,1,5,5,4]`、`moe.gateway=3`、`moe.experts=[4,5,6]`、`moe.join=7`。
   - `./satctl orbit ...` 确认 9 个节点、12 条边；T1 全部 242–483 km；T2 全部 483–812 km，S3–S7 约 100 秒断开。
2. **数值等价**
   - 对 L14 做本地路径（attention+router+3 experts+combine）与分布式路径（A + 3 experts + J combine）对比；BF16 容差内一致。
   - 对 B0 与 C1 的完整 token 序列对比；若分叉，记录首个分叉位置。
3. **部署**
   - `sudo ./satctl up ...`；`status` 应显示 9 容器、9 worker、12 链路；A 有 3 条专家连接 + 1 条 J 连接；J 有 4 条入连接（A + 3 专家）。
   - `nvidia-smi` 记录显存；若 OOM，走第 11 节回退。
4. **功能与预热**
   - 冷启动一次，预热一次；用固定 3 条请求记录 TTFT/TPOT。
5. **端到端 run**
   - `sudo ./satctl run ...`；`verify`；记录 metrics/events。
6. **链路实验**
   - C1 下 `cut --link 3 7`，观察 A→J 从 1 跳变 3 跳、A→E1 从 2 跳变 4 跳；`restore`。
   - C2 下等待约 100 秒自然切换；用一条 95 秒到达、生成 128 token 的长请求覆盖切换时刻。
   - 记录 A→J 的 `ack_wait_ms`、J 的 `moe_combine.wait_ms`。
7. **回归**
   - 旧 7 星稠密示例 `plan`/`verify` 不回归。

### 10.3 验收标准

- 9 个 worker 全部 ready，无 OOM，无 `peer_failure`。
- L14 数值等价通过。
- J 的 `moe_combine` 次数 = 每请求 token 数；专家 token 数之和 = A 的 counts 之和。
- `verify` 通过；T1 的 12 条边全部与轨迹一致；T2 的 S3–S7 切换有记录。
- `metrics.json` 有 TTFT/TPOT；事件中有 A 的 dispatch、J 的 wait/combine、专家负载。
- 旧 7 星示例不回归。

### 10.4 预期现象（假设）

- **H1**：J 的四个输入（A、E0、E1、E2）全部 1 跳；J 的等待主要来自“A→最慢专家的 2 跳分发 + 专家 MLP”，而不是结果回传。
- **H2**：A→E1 走 S3–S7–S5，约 5.0 ms；A→E0/E2 走 2 跳，约 4.0–4.1 ms；E1 可能仍是最慢分支。
- **H3**：T2 的 S3–S7 断开后，A→J 从 1 跳变 3 跳（2.50→5.64 ms），A→E1 从 2 跳变 4 跳（5.00→8.13 ms）；J 的 `wait_ms` 增加约 3.1 ms；E0/E2 的结果回 J 仍为 1 跳，E0 的分发不受影响。
- **H4**：9 个容器的冷启动比 7 个更慢；`run` 的 TTFT 包含冷启动，必须同时报告预热后的 `generate`。
- **H5**：top-1 下单个 decode token 只激活 1 个专家；专家并行度来自不同 token/请求落到不同专家。

---

## 11. 风险与回退

| 风险 | 触发 | 影响 | 应对 |
| --- | --- | --- | --- |
| **显存不足（Out Of Memory，OOM）** | 9 容器 + 总权重 2.25 GB + 每进程 CUDA 上下文；GPU 8 GB，桌面已占约 1.6 GB | worker 启动失败/推理 OOM | 先空载加载测试；回退：`max_active=1`、`max_context=256`、`max_new_tokens=12` → 改 `PYTORCH_ALLOC_CONF` 为 `expandable_segments:True` → 换 2 专家 0.88B 模型（需重排拓扑） |
| **J 合并状态/ack 复杂** | A 等 ack、J 多连接、release 竞态 | 死锁/半成品/校验失败 | 先用单请求 + 单步测试；J 一次只保留一个 pending step；A 等 ack 后再发下一步；release 后置 |
| **边界节点只有 2–3 邻居** | 12 边真网格 | 不是所有星 4 邻居 | 这是物理相邻的代价；J（合并点）是 4 邻居；若要全 4，只能加环面长边，已明确不采用 |
| **T2 的 S3–S7 切换** | 约 100 秒距离超过 785 km | A→J 从 1 跳变 3 跳 | 这是目标实验；用长请求覆盖；也可手动 cut 做确定性版本 |
| **局部星群动力学弱** | 相对几何变化小 | 只有 S3–S7 一条边切换 | T1 做静态对照；T2 做 S3–S7 切换；未来可加更多轨道面/更长窗口 |
| **模型兼容性** | checkpoint 4.52.4 布局，worker 5.17 | 整模型加载不匹配 | 按 per-expert key 加载到自建模块；先做单层测试 |
| **冷启动** | 9 个进程首次 CUDA 初始化 | `run` TTFT 被冷启动主导 | 预热；`run` 与 `generate` 分开报告；超时 600s |
| **专家负载不均** | top-1 router 集中 | J 等待某个专家 | 记录 counts；换提示/并发；后续加均衡 |
| **规划器不适用** | 高级策略按整层计费 | 分层偏差 | v3 只用 manual；高级策略报错 |
| **输出质量** | 第三方 SFT 模型 | 回答不理想 | 固定提示、B/C 对比；只报告系统指标 |

### 11.1 回退方案

1. **T1-12 静态**：如果 T2 的 S3–S7 切换影响主实验，先用 T1-12；12 条边 242–483 km，稳定。
2. **2 专家 0.88B 模型**：如果 1.12B 模型 + 9 容器 OOM，换 `Huihui-MoE-0.8B-2E`，并相应改成 2 个专家星；拓扑需单独排。
3. **B1 同拓扑本地**：如果 B0/C1 的差异被卫星数/拓扑混淆，做 B1：同样 9 星，L14 专家在 A 本地，S4–S6 空载。
4. **手动 cut**：如果 T2 自然切换的时间不稳定，用 `cut --link 3 7` 做确定性版本。

---

## 12. 实施顺序与提交计划

| 步骤 | 内容 | 提交信息（示例） |
| --- | --- | --- |
| 0 | 本文 v3 规划 | `docs: 锁定 12 边 T1-12/T2-12 拓扑与部署位置` |
| 1 | 下载模型、sha256、T1-12/T2-12 配置、离线 plan/orbit | `chore: 引入 3 专家 MoE 模型与 9 星 12 边示例` |
| 2 | 配置/角色/阶段数改造 | `feat: 支持 A/J/专家角色与 9 星配置` |
| 3 | Qwen3Moe 四个 stage 类 + 数值等价 | `feat: 新增 Qwen3Moe 路由/专家/合并 stage` |
| 4 | A 分发、专家直发 J、J 合并与 ack | `feat: 实现 L14 专家并行数据流` |
| 5 | 部署/观测/verify 扩展 | `feat: 扩展部署状态与校验到 A/J/专家角色` |
| 6 | 示例、文档、B0 基线 | `docs: 新增 9 星 MoE 专家并行示例与对照` |
| 7 | 实跑 C1/C2、指标、结果 | `experiment: 记录 9 星 MoE 专家并行首轮结果` |
| 8 | 旧 7 星回归 | `fix: 保持稠密 7 星流水线兼容` |

预计工作量：配置/规划 1 天，MoE 四个 stage 1.5–2 天，worker 多连接/ack 2 天，观测/校验 1 天，示例/文档/实验 2 天；合计约 6–8 个工作日。主要不确定性是 9 容器显存与 J 的合并状态机。

---

## 13. 需要你确认的决策

拓扑已经锁定为 **T1-12 / T2-12**，不再使用 13/18 边。剩下的是实施细节：

1. **首轮先跑 T1-12 还是直接 T2-12？** 建议 T1-12（静态）先验证数据流与数值等价，再跑 T2-12（动态）。
2. **基线**：保留 7 星 B0 同模型全本地；是否再加 9 星同拓扑 B1（L14 专家在 A 本地）做严格 EP 归因？
3. **动态实验**：T2-12 自然切换（约 100 秒）还是用 `cut --link 3 7` 手动断链？建议先手动 cut，再跑自然切换。
4. **是否允许下载**约 2.26 GB 的 `Huihui-MoE-1B-A0.6B-SFT` 到 WSL？
5. **C2 是否加一条 95 秒到达、生成 128 token 的长请求**，以覆盖约 100 秒的切换时刻？

确认后我再开始改代码；在确认之前不会改动 `satellite-inference-main/` 下的任何源码。
