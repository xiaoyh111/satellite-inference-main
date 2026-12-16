# MoE 专家并行设计

**文档生成日期**：2026-12-03 15时 ｜ **最后一次修改日期**：2026-12-03 15时

本页说明九星 T1-12 / T2-12 下单层 MoE 专家并行的设计：如何在现有卫星流水线平台上，把 Qwen3Moe 的第 14 层拆成“1 个 attention+router 星 + 3 个专家星”，并由计算 L15 的卫星完成合并。逐文件改动与实验记录见 [改造说明](120313-moe-expert-parallel-changes.md)。

## 拓扑

9 颗星组成 3×3 网格，只保留 12 条物理相邻边：

```text
        S1(pre) —— S3(A) —— S2(pre)
           │         │         │
        S4(E0) —— S7(J) —— S6(E2)
           │         │         │
        S8(post) — S5(E1) — S9(post)
```

- S3 只承载 L14 的 self-attention、两个 LayerNorm 和 router。
- S4/S5/S6 分别承载 L14 的 3 个 FFN 专家。
- S7 接收 S3 的残差 `h` 和 S4–S6 的结果，合并后计算 L15–L19。
- S1/S2 承载 L1–L13；S8/S9 承载 L20–L28。
- 中心 J 是唯一 4 邻居；边 3，角 2。P0–P2、槽位 0–槽位 2 的环面补边不在主拓扑中。

流水线顺序是 `[1, 2, 3, 7, 8, 9]`，层分配 `[6, 7, 1, 5, 5, 4]`；S4–S6 是 A/J 之间的专家分支。

## 数据流

```text
S2 → S3：L13 输出
S3：L14 attention + router
S3 → S4/S5/S6：按专家分组发 z
S3 → S7：发 h + 分组/权重
S4/S5/S6 → S7：各专家发 y
S7：等齐后 out = h + Σ w·y，算 L15–L19
S7 → S8 → S9 → token 回传 S1
```

A→J、E0/E1/E2→J 都是 1 跳；A→E0/E2 是 2 跳；A→E1 是 2 跳（S3–S7–S5）。T2-12 中 S3–S7 在约 100 秒断开，A→J 变 3 跳，A→E1 变 4 跳。

## 配置

```yaml
satellite_count: 9
stage_order: [1, 2, 3, 7, 8, 9]
layers: [6, 7, 1, 5, 5, 4]
moe:
  layer: 14
  gateway: 3
  experts: [4, 5, 6]
  join: 7
```

- `gateway` 必须只拥有 `layer` 这一层。
- `join` 必须是 gateway 的下一个流水线阶段。
- `layers` 长度等于流水线阶段数，不是卫星总数。
- 专家星不在 `stage_order` 中。

## 运行

```bash
./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
```

T2-12：

```bash
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment-dynamic.yaml
```

T2 的 `switch_acquire_km=780`、`hysteresis_km=5`，S3–S7 从约 750 km 漂到约 792 km，约 100 秒断开。

## 校验

`verify` 检查：

- A 的 `ready.layers` 是 L14，J 的 `ready.layers` 是 L15–L19，专家的 `layer/expert/gateway/join` 与计划一致；
- 每个请求的 `moe_route` 次数 = J 的 `moe_combine` 次数 = token 数；
- 专家 `expert_forward.tokens` 之和 = 路由 counts 之和，等于 `prompt_tokens + generated_tokens - 1`（top-1；prefill 一次加每个 decode step 一次）；
- 链路更新与 `topology-trace.jsonl` 一致。

## 本机实测（RTX 5060 8 GB，WSL）

| 运行 | 请求/Token | mean TTFT | mean TPOT | 校验 |
| --- | --- | --- | --- | --- |
| T1-12 `20261203T045147Z-9s-8f4a676e` | 3 / 34 | 100361.9 ms（冷启动） | 199.2 ms | 9 星、3 专家、170 forward、34 route/combine、40 expert、25 快照 |
| T2-12 `20261203T045516Z-9s-7421cf6c` | 4 / 162 | 83758.2 ms（冷启动） | 213.1 ms | 9 星、4 请求、810 forward、162 route/combine、170 expert、25 快照 |

T1-12 预热后单请求：TTFT **188.6 ms**，TPOT **110.2 ms**（同一部署第二次 `generate`；第一次冷启动 TTFT 112073.6 ms、TPOT 436.8 ms）。9 容器加载完成时 GPU 约 6.5 GB。

T2-12 的 95 秒长请求（128 token）TTFT 23.4 s、TPOT 108.0 ms；路由快照 0 有 12 条边且 S3–S7 通，快照 24 只有 11 条边且 S3–S7 断。断链后 A→J 改走 3 跳，长请求的 `ack_wait_ms` 末 4 步约 14–20 ms、`moe_combine.wait_ms` 约 1–7 ms；没有出现 worker 失败。专家负载：T1 为 15/11/14，T2 长请求下为 85/51/34，存在明显不均衡，符合 top-1 router 的预期。

`run` 的 mean TTFT 包含 9 个进程的冷启动，不能当作稳态性能；稳态请用同一部署的第二次 `generate`。

## 限制

- top-1：单个 decode token 只激活 1 个专家；专家并行度来自不同 token/请求。
- 只拆 1 层；其余 27 层仍本地执行 3 专家 MoE。
- 9 星是局部星群，不是全球均匀星座；全球四邻居在当前 1650 km 门限下需要约 81 颗星。
- 9 个容器 + 1.12B 模型在 8 GB GPU 上偏紧；OOM 时降低 `max_active`/`max_context`，或换 2 专家模型。
