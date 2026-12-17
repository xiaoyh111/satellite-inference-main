# MoE 专家并行改造说明

**文档生成日期**：2026-12-03 13时 ｜ **最后一次修改日期**：2026-12-03 19时

本文档说明从原七星星座稠密流水线，到九星单层 MoE（Mixture of Experts，混合专家）专家并行（Expert Parallelism，EP）的完整改动。基线提交为 `ef02f5a`，当前实现提交为 `d21be89`。

## 1. 目标与范围

### 1.1 原项目

原项目做的是卫星网络下的 LLM（Large Language Model，大语言模型）流水线并行推理：

- 每颗卫星承载连续的一段 Transformer 解码层；
- 激活值沿流水线逐段传递，KV（Key-Value，键值）缓存留在执行该段的卫星；
- 请求的 token 从最后一段回到第一段，形成请求级闭环；
- 原示例为七星 Qwen3-0.6B，每颗星承载 4 层。

### 1.2 本次目标

只拆一个 Transformer 层（第 14 层，即 L14），把它拆成：

- 1 个 attention + router 星：S3，记作 A；
- 3 个 FFN（Feed-Forward Network，前馈网络）专家星：S4、S5、S6，记作 E0、E1、E2；
- 1 个合并星：S7，记作 J；J 同时继续计算 L15–L19。

其余层仍按连续流水线部署。这样既保留原流水线的调度和 KV 缓存方式，又能在卫星网络里观察 MoE 的 token 路由、专家分支和残差路径切换。

### 1.3 明确不做

- 不把所有 28 层都 MoE 化；
- 不做 top-k（k>1）路由，当前是 top-1；
- 不做专家张量并行、专家复制或 all-to-all；
- 不改变 OpenSN 的底层网络仿真机制；
- 不把九星局部星群解释成全球均匀星座。

### 1.4 模型选择与“是否换模型”

- **原项目基线**：`Qwen/Qwen3-0.6B`，28 层稠密 FFN；它没有专家权重，也没有 router，因此不能直接做“按专家拆分”。
- **第一次 MoE 规划**：提交 `fd44b17` 已经明确换成 `huihui-ai/Huihui-MoE-1B-A0.6B-SFT`，不是实施到一半临时换的模型。
- **当前模型**：[model.yaml](../examples/local-rtx4060-moe-9sat-ep/model.yaml) 指向 `Huihui-MoE-1B-A0.6B-SFT`，revision `f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0`；Qwen3Moe 架构，28 层，每层 3 个专家，top-1，约 1.12B 总参数 / 0.6B 激活参数，bfloat16 权重约 2.25 GB。
- **所以**：如果“最开始”指原项目，模型确实从稠密 Qwen3-0.6B 换成了 Qwen3Moe 小模型；如果“最开始”指第一次 MoE 规划，型号一直是 Huihui-MoE，真正变化的是拓扑（规划中的 10 星改为最终的 9 星 T1-12/T2-12）。
- **为什么换**：Qwen3-0.6B 稠密模型没有专家；Qwen3-30B-A3B、Qwen1.5-MoE-A2.7B、DeepSeek-V2-Lite、OLMoE-1B-7B 的 bfloat16 权重分别约 60/28/31/14 GB，本机 8 GB 显存放不下；Huihui 的 2.25 GB 能在 9 个容器里加载。
- **没有完成的对照**：计划里的 B0（同一 Huihui 模型、7 星、专家全本地）是计划中的同模型基线，B1（9 星、L14 专家仍在 A 本地）是可选基线；实际跑的是 C1/T1-12、C2/T2-12，以及原有 7 星稠密回归，B0/B1 都还没有跑。因此目前的 T1/T2 数字包含“模型本身从 0.6B 稠密变成 1.12B MoE”的差异，不能单独归因于专家并行。

## 2. 最终方案

### 2.1 拓扑

九颗星组成 3×3 网格，只保留 12 条物理相邻边：

```text
        S1(pre) —— S3(A) —— S2(pre)
           │         │         │
        S4(E0) —— S7(J) —— S6(E2)
           │         │         │
        S8(post) — S5(E1) — S9(post)
```

12 条边：

```text
1-3, 1-4, 2-3, 2-6, 3-7, 4-7, 4-8,
5-7, 5-8, 5-9, 6-7, 6-9
```

角色与层分配：

| 卫星 | 角色 | 承载层 | 说明 |
| --- | --- | --- | --- |
| S1 | pipeline | L1–L6 | 第一段，含 embedding |
| S2 | pipeline | L7–L13 | 把 L13 输出发给 A |
| S3 | gateway/A | L14 attention + router | 只算 attention、两个 LayerNorm 和 router |
| S4 | expert/E0 | L14 expert 0 | 只算一个 FFN |
| S5 | expert/E1 | L14 expert 1 | 只算一个 FFN |
| S6 | expert/E2 | L14 expert 2 | 只算一个 FFN |
| S7 | join/J | L15–L19 | 合并 L14，然后继续流水线 |
| S8 | pipeline | L20–L24 | 后段 |
| S9 | pipeline | L25–L28 | 最后一段，含 norm/head |

流水线阶段顺序：

```yaml
stage_order: [1, 2, 3, 7, 8, 9]
layers: [6, 7, 1, 5, 5, 4]
```

专家星不在 `stage_order` 里；`layers` 的长度是流水线阶段数 6，不是卫星总数 9。

### 2.2 数据流

```text
S2 → S3：L13 的 hidden state
S3：L14 attention + router，得到 h、z、scores、indices
S3 → S4/S5/S6：按专家分组发送 z（只发该专家负责的 token 行）
S3 → S7：发送 h + 每组的 token 下标/权重
S4/S5/S6 → S7：直接发送各专家的 y
S7：等齐后 out = h + Σ w·y，然后执行 L15–L19
S7 → S8 → S9 → token 回传 S1
```

关键点：

- **A 不合并专家结果**，只做 attention、router 和分组；
- **专家结果直接发给 J**，不沿 S4→S5→S6 链式转发；
- **J 同时接收 A 的残差 h 和三个专家的 y**，等齐后合并；
- A 在 J 完成合并并返回 `moe_ack` 后才进入下一步，保证残差与结果属于同一 token/step；
- J 合并后发给 S8 的是普通 `step` 帧，不是 `moe_residual` 帧；
- release 由 A 扇出给三个专家和 J，J 再转发给 S8。

### 2.3 两个拓扑变体

| 变体 | 轨道/链路 | 用途 |
| --- | --- | --- |
| T1-12 | 静态 12 边 | 主实验，验证功能与性能 |
| T2-12 | 动态 12 边，S3–S7 在约 100 秒断开 | 观察 A→J 从 1 跳变 3 跳、A→E1 从 2 跳变 4 跳 |

T2 的断链是场景阈值，不是物理不可见：

- `switch_acquire_km: 780`
- `hysteresis_km: 5`
- S3–S7 在 t=0 约 749.8 km，约 100 秒后超过 785 km，链路断。

## 3. 代码修改

### 3.1 配置与规划

#### `satlab/config.py`

改动：

- 允许顶层 `moe` 配置；
- 校验 `moe.layer`、`moe.gateway`、`moe.experts`、`moe.join`；
- 引入 `stage_count = satellite_count - len(experts)`；
- `pipeline_nodes` 只包含流水线卫星；
- `stage_order` 按 `pipeline_nodes` 解析；
- 为每颗星生成 `roles`；
- gateway 必须只拥有 `moe.layer` 这一层；
- join 必须是 gateway 的下一个流水线阶段；
- 没有 `moe` 时保持原来的稠密逻辑，`stage_count = satellite_count`。

典型配置：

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

#### `satlab/planning/plan.py`

- `order_for(order, nodes)` 改为按“流水线卫星列表”解析，而不是按 1..N；
- `deployment_plan` 增加 `role`、`moe`、`roles`、`expert_stages`；
- 专家阶段记录 `node/expert/layer/gateway/join`。

#### `satlab/planning/planner.py`

- 稠密规划器的阶段数改为 `len(cfg["layers"])`，因为 `layers` 现在可能小于卫星总数；
- 新 MoE 单层拆分只走 `manual/balanced`，高级规划器仍按整层计费，不适用于专家粒度。

### 3.2 模型适配器

#### 新增 `satlab/models/adapters/qwen3_moe.py`

包含四类 stage：

| 类 | 作用 |
| --- | --- |
| `Qwen3MoeStage` | 普通连续流水线段（S1/S2/S8/S9） |
| `Qwen3MoeRouterStage` | 只执行 L14 attention、norm、router（S3） |
| `Qwen3MoeExpertStage` | 只执行 L14 的一个 FFN 专家（S4–S6） |
| `Qwen3MoeJoinStage` | 合并 L14，然后执行 L15–L19（S7） |

实现细节：

- `LocalMoEBlock`：本地 3 专家 + top-1 router，用于未拆分的层；
- `Qwen3MoeLayer`：attention + norm + 本地 MoE block；
- `Qwen3MoeRouterStage.step()` 返回 `(hidden, z, scores, indices)`；
- `Qwen3MoeExpertStage.expert_step()` 只算一个专家的 FFN；
- `Qwen3MoeJoinStage.join_step()` 从 L15 开始继续；
- 按 checkpoint 的 per-expert key 直接加载：
  `model.layers.N.mlp.experts.E.gate_proj/up_proj/down_proj.weight`；
- 不依赖 Transformers 对 fused experts 的转换，避免版本差异；
- 所有 `step` 使用 `torch.inference_mode()`。

#### `satlab/models/registry.py`

- 增加 `qwen3_moe` 适配器；
- 按角色选择 stage：
  - `pipeline` → `Qwen3MoeStage`
  - `gateway` → `Qwen3MoeRouterStage`
  - `expert` → `Qwen3MoeExpertStage`
  - `join` → `Qwen3MoeJoinStage`
- 稠密 `qwen3` 仍走 `QwenStage`。

#### `satlab/models/adapters/qwen3.py`、`base.py`、`stage.py`

- `QwenStage.step` 改为异步，和 MoE stage 统一；
- 协议增加 `dispatch` 参数；
- `build_stage` 支持 `role/rank/node/cfg/root`。

### 3.3 推理运行时

#### `satlab/inference/worker.py`

新增角色：

- `pipeline`：原流水线；
- `gateway`：A；
- `expert`：E；
- `join`：J。

连接关系：

```text
S1 ↔ S2 ↔ S3(A) ↔ S7(J) ↔ S8 ↔ S9
              ├── S4
              ├── S5
              └── S6
S4/S5/S6 ──→ S7
```

具体逻辑：

- A 连接 J 和三个专家；
- 专家只连接 J；
- J 连接 S8；
- A 的 `process_gateway`：
  - 执行 L14 attention + router；
  - 按 **专家下标**（0/1/2）分组，而不是拿专家星编号（4/5/6）去比较 router 输出；
  - 给每个专家发 `moe_dispatch`，payload 是该专家负责的 z 行；
  - 给 J 发 `moe_residual`，包含 h 和每组 token 下标/权重；
  - 等 J 的 `moe_ack` 后再继续。
- 专家的 `process_expert`：
  - 执行一个 FFN；
  - 直接把 `moe_result` 发给 J，不经过其他专家。
- J 的 `peer_join`：
  - 缓冲先到的专家结果；
  - 等 A 的 residual 到齐；
  - 按 `h + Σ w·y` 合并；
  - 给 A 发 `moe_ack`；
  - 执行 L15–L19；
  - 给 S8 发普通 `step`。
- release：
  - A 向三个专家和 J 扇出；
  - J 清理状态并转发给 S8；
  - 专家只清理/记录，不转发。
- 连接超时 600 秒，ack/合并等待 120 秒；
- 失败时写 `peer_failure` 并快速退出，避免静默挂起。

本次修复的运行时问题：

1. `moe_ack` 和 `release` 帧漏传 payload，`send_frame` 直接抛 `TypeError`；
2. A 用专家星编号 4/5/6 去比较 router 的专家下标 0/1/2，导致 `moe_route.counts` 全空；
3. J 把 A 的 `moe_residual` 头原样转发给 S8，S8 不认识这个帧类型；
4. ready 事件里的专家 layer 使用 0-based，计划里是 1-based，`verify` 报 “expert layer differs”；
5. `verify` 的专家 token 总数漏算 prefill，现改为 `prompt_tokens + generated_tokens - 1`（top-1）；
6. 旧稠密运行没有专家，`verify` 不应执行专家 token 校验，已跳过。

### 3.4 部署与拓扑

#### `deploy/opensn/instance_spec.py`

- GPU（Graphics Processing Unit，图形处理器）选择器数量检查从“流水线阶段数”改为“总卫星数”，否则 9 星会被误判为 6 个设备不够。

#### `satlab/orchestration/deployment.py`

- readiness 超时调整为 600 秒，适配 9 个容器加载模型；
- `status` 输出 `roles` 和 `moe`；
- worker 数量由总卫星数决定。

#### OpenSN 侧

- 9 个容器、12 条链路；
- 使用原有的集中式最短路径路由和 `tc netem/tbf`；
- 没有修改 OpenSN 本身。

### 3.5 可观测性与验收

#### `satlab/observability/events.py`

按角色收集事件：

- pipeline：`forward`；
- gateway：`moe_route`；
- expert：`expert_forward`；
- join：`moe_combine` + `forward`。

报告新增：

- `moe_routes`
- `moe_combines`
- `experts`
- `expert_events`

#### `satlab/observability/verify.py`

新增检查：

- A 的 ready layer 是 L14；
- J 的 ready layers 是 L15–L19；
- 专家的 `layer/expert/gateway/join` 与计划一致；
- 每个请求的 `moe_route` 次数 = `moe_combine` 次数 = token 数；
- 专家 `expert_forward.tokens` 之和 = 路由 counts 之和；
- top-1 时专家 token 总数 = `prompt_tokens + generated_tokens - 1`；
- 总卫星数 = 流水线阶段数 + 专家数；
- 旧稠密运行继续可验收，不会被专家检查误伤。

### 3.6 示例、文档与脚本

新增示例：

```text
satellite-inference-main/examples/local-rtx4060-moe-9sat-ep/
├── README.md
├── model.yaml
├── constellation.yaml          # T1-12
├── constellation-dynamic.yaml  # T2-12
├── network.yaml
├── host.yaml
├── node_profiles.yaml
├── workload.yaml
├── workload-switch.yaml
├── requests.jsonl
├── requests-switch.jsonl
├── experiment.yaml
├── experiment-dynamic.yaml
└── checkpoint.sha256
```

文档：

- `docs/120315-moe-expert-parallel-design.md`：设计、拓扑、运行、限制；
- `README.md`：增加 MoE 九星入口；
- `docs/113010-configuration.md`：增加 `moe` 配置说明；
- `docs/113010-partitioning.md`：说明 MoE 只适用 `manual/balanced`；
- `docs/113010-reproduction.md`：增加 Huihui-MoE 模型下载命令。

测试/工具（不再放 `local/`）：

```text
satellite-inference-main/tests/moe/check_plan.py
satellite-inference-main/tests/moe/check_verify.py
satellite-inference-main/tests/moe/check_forward.py
satellite-inference-main/tests/moe/check_layer_equivalence.py
satellite-inference-main/tests/moe/check_stage_loading.py
satellite-inference-main/tests/moe/check_end_to_end_tokens.py
satellite-inference-main/tools/analyze_moe_run.py
```

本机 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）入口：

```text
satellite-inference-main/scripts/satlab.ps1
```

`local/` 现在只保留文档、笔记和问题记录，不再有测试/工具代码。

## 4. 新增与修改文件清单

### 4.1 核心代码

| 文件 | 变更 |
| --- | --- |
| `satlab/config.py` | `moe` 配置、角色、阶段数、校验 |
| `satlab/planning/plan.py` | `order_for`、`deployment_plan` 角色/专家 |
| `satlab/planning/planner.py` | 稠密规划阶段数修正 |
| `satlab/models/adapters/qwen3_moe.py` | 新增四类 MoE stage |
| `satlab/models/adapters/qwen3.py` | 异步 `step` |
| `satlab/models/adapters/base.py` | `dispatch` 协议 |
| `satlab/models/registry.py` | `qwen3_moe` 与角色选择 |
| `satlab/inference/stage.py` | `build_stage` 角色参数 |
| `satlab/inference/worker.py` | 多连接、A 分发、专家直发 J、J 合并/ack、release |
| `satlab/orchestration/deployment.py` | 9 星 readiness/status |
| `deploy/opensn/instance_spec.py` | GPU 数量按总卫星数 |
| `satlab/observability/events.py` | 角色化事件 |
| `satlab/observability/verify.py` | 角色化验收与专家 token 口径 |

### 4.2 配置与文档

| 文件 | 变更 |
| --- | --- |
| `examples/local-rtx4060-moe-9sat-ep/*` | 新增 T1-12/T2-12 示例、请求、拓扑、校验和 |
| `docs/120315-moe-expert-parallel-design.md` | 新增设计/运行/实测文档 |
| `docs/113010-configuration.md` | 增加 `moe` 字段说明 |
| `docs/113010-partitioning.md` | 说明专家粒度不适用高级规划 |
| `docs/113010-reproduction.md` | 增加 Huihui-MoE 下载 |
| `README.md` | 增加九星 MoE 入口 |

### 4.3 测试、工具、脚本

| 路径 | 用途 |
| --- | --- |
| `tests/moe/check_plan.py` | 无 GPU 检查配置/角色/阶段 |
| `tests/moe/check_verify.py` | 无 GPU 用合成事件检查 verify |
| `tests/moe/check_forward.py` | 随机权重单层前向 |
| `tests/moe/check_layer_equivalence.py` | 真实权重 L14 数值等价 |
| `tests/moe/check_stage_loading.py` | 真实加载 A/专家/J |
| `tests/moe/check_end_to_end_tokens.py` | 分布式 run 与单进程全模型的逐 token 对照 |
| `tools/analyze_moe_run.py` | 运行结果分析 |
| `scripts/satlab.ps1` | Windows/WSL 便捷入口，从 `local/` 移入 |
| `.gitignore` | 修正 `models/` 误忽略 `satlab/models` 源码 |

## 5. 实验与验证

> 最新一轮重跑数据见 [MoE 专家并行测试记录](120316-moe-expert-parallel-test-record.md)；本节保留改造完成时的首轮数据。

### 5.1 L14 数值等价

在真实权重下比较：

- 本地 `Qwen3MoeLayer(L14)`；
- A 的 attention/router + 3 个专家 + J 的合并。

结果：

```text
expert token counts: [3, 3, 2]
max abs diff: 0.0
mean abs diff: 0.0
OK: local layer and A+experts+J split agree
```

另外用 `tests/moe/check_end_to_end_tokens.py` 做端到端 token 对照：用同一 checkpoint 在单进程加载完整 28 层，贪心解码，再与分布式 run 的 `responses.jsonl` 逐 token 比较。最新重跑结果 T1-12 为 3/3、T2-12 为 4/4 完全一致（含 128-token 长请求）。参考模型使用同一套自定义 MoE 适配器，因此验证的是“分布式 EP 与本地执行一致”，不是独立 Hugging Face 实现或文本质量。

### 5.2 T1-12

运行：

```text
20261203T045147Z-9s-8f4a676e
```

结果：

| 指标 | 值 |
| --- | --- |
| 请求数 / token 数 | 3 / 34 |
| mean TTFT（Time To First Token，首 token 延迟） | 100361.9 ms（含冷启动） |
| mean TPOT（Time Per Output Token，单 token 生成时延） | 199.2 ms |
| verify 卫星/专家 | 9 / 3 |
| forward / route / combine / expert | 170 / 34 / 34 / 40 |
| 路由快照 | 25 |

预热后同一 T1 部署：

| 指标 | 冷启动 | 预热 |
| --- | --- | --- |
| TTFT | 112073.6 ms | 188.6 ms |
| TPOT | 436.8 ms | 110.2 ms |

### 5.3 T2-12

运行：

```text
20261203T045516Z-9s-7421cf6c
```

结果：

| 指标 | 值 |
| --- | --- |
| 请求数 / token 数 | 4 / 162（含 128-token 长请求） |
| mean TTFT | 83758.2 ms（含冷启动） |
| mean TPOT | 213.1 ms |
| verify 卫星/专家 | 9 / 3 |
| forward / route / combine / expert | 810 / 162 / 162 / 170 |
| 路由快照 | 25 |

切换证据：

- 路由快照 0：12 条边，S3–S7 存在；
- 路由快照 24：11 条边，S3–S7 不存在；
- 95 秒到达的 128-token 长请求：
  - TTFT 23412.4 ms；
  - TPOT 108.0 ms；
  - 断链后最后几步 `ack_wait_ms` 约 14–20 ms；
  - `moe_combine.wait_ms` 约 1–7 ms；
  - 没有 worker 失败。

### 5.4 专家负载

| 运行 | S4 / S5 / S6 |
| --- | --- |
| T1-12 | 15 / 11 / 14 |
| T2-12（含长请求） | 85 / 51 / 34 |

top-1 router 下出现明显不均衡，这是预期现象，也是后续做负载均衡/专家复制的切入点。

### 5.5 兼容性回归

- 旧七星稠密示例 `satctl up` + `generate` 正常；
- 旧 run `20261130T022052Z-7s-c597c0f1` 的 `verify` 通过：7 星、31 token、217 forward；
- `satctl plan` 旧七星仍正常。

### 5.6 资源

- 9 个容器加载完成约 6.5 GB / 8 GB GPU；
- T1/T2 run 的 mean TTFT 包含 9 个进程的冷启动，不能当作稳态性能。

## 6. 兼容性与限制

- **稠密路径未改**：没有 `moe` 时 `stage_count = satellite_count`，旧配置、旧 run、旧 verify 仍可用；
- **只拆一层**：L14 之外的 27 层仍本地执行 3 专家 MoE；
- **top-1**：单个 decode token 只激活一个专家，专家并行度来自不同 token/请求；
- **专家粒度规划未做**：`evaluate/profiled/orbit_aware` 仍按整层计费；
- **T2 切换是阈值场景**：不是物理不可见，约 100 秒断链；
- **九星是局部星群**：不是全球均匀四邻居星座；全球四邻居在当前 1650 km 门限下需要约 81 颗星；
- **显存余量小**：9 容器接近 8 GB，显存不足时可降低 `max_active/max_context` 或换更小模型。

## 7. 提交记录

本次实现相关提交：

| 提交 | 内容 |
| --- | --- |
| `d95ff2e` | 实现九星 MoE 配置、适配器、运行时、示例与文档 |
| `3ece687` | 修正 `.gitignore` 误忽略 `satlab/models`，纳入模型适配器源码 |
| `ed62f05` | 补充 MoE 专家 token 校验口径 |
| `749ee5d` | 修复专家索引、ack 载荷与 J→S8 帧类型 |
| `e964a00` | 记录 T1-12/T2-12 实测指标与校验结果 |
| `6a70f83` | 旧稠密运行跳过专家 token 校验 |
| `d21be89` | 测试、工具、WSL 脚本移出 `local/` |

规划阶段另有 `fd44b17`、`1adfb56`、`0a410bd`、`ef02f5a` 等文档提交，记录需求、九星方案和 T2 路径修正。

## 8. 复现入口

```bash
# 配置/规划
./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml

# T1-12
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"

# T2-12
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment-dynamic.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
```

手动校验：

```bash
cd ~/satellite-inference
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_plan.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_verify.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_layer_equivalence.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_stage_loading.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_end_to_end_tokens.py runtime/runs/<run-id>
```

结果分析：

```bash
PYTHONPATH=. runtime/worker/python/bin/python tools/analyze_moe_run.py runtime/runs/<run-id>
```

## 9. 相关文档

- [MoE 专家并行设计](120315-moe-expert-parallel-design.md)
- [MoE 专家并行测试记录](120316-moe-expert-parallel-test-record.md)
- [九星示例 README](../examples/local-rtx4060-moe-9sat-ep/README.md)
- [手动校验脚本说明](../tests/moe/README.md)
- [MoE 规划演进记录](../../local/120221-moe-expert-parallel-plan.md)
