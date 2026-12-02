# 卫星网络 MoE 专家并行推理改造规划（v1）

> 状态：**待确认**。本文只做规划与对比，尚未修改项目代码。
> 目标：在现有卫星流水线推理平台上，把 **1 个 Transformer 层**的 MoE（Mixture of Experts，混合专家）FFN（Feed-Forward Network，前馈网络）专家拆到多颗卫星上，完成模型部署与推理实验。
> 项目本体路径：`../satellite-inference-main/`；本文所有源码路径均相对于该目录。

---

## 0. 结论摘要

推荐采用“**真实 MoE 小模型 + 单层专家并行**”方案：

1. **保留现有 7 星流水线骨架**：S1–S7，每颗星 4 个解码层，共 28 层。
2. **换用真实 MoE 模型**：`huihui-ai/Huihui-MoE-1B-A0.6B-SFT`。它是基于 Qwen3-0.6B 的 Qwen3Moe 模型，28 层，每层 3 个专家，top-1 路由，总参数约 1.12B，激活参数约 0.6B，BF16 权重约 2.25 GB，可放进本机 8 GB GPU。
3. **只拆第 14 层**（1-based；代码中 0-based 为 13）：S4 负责该层的 self-attention 与 router；新增 S8–S10 三颗专家星，分别放该层的 3 个 FFN 专家。
4. **其余 27 层保持本地 MoE**：每层的 3 个专家仍在该流水线阶段的进程内执行，不拆。
5. **卫星数 7 → 10**；拓扑在原有 ring_chord 骨架上增加 S4–S8、S4–S9、S4–S10 三条专家星型边。
6. **先做 7 星同模型“专家全本地”基线，再做 10 星 EP（Expert Parallelism，专家并行）实验**，用两者差值隔离专家并行本身的开销；现有 7 星稠密 Qwen3 结果继续作为“改造前”的参照。

一句话：**模型从稠密 Qwen3-0.6B 换成真实 3 专家 MoE 小模型；流水线仍是 7 段，但第 14 层的 3 个 FFN 专家被放到 3 颗新卫星上，S4 只保留该层 attention 与 router，形成“流水线 + 单层专家并行”的混合结构。**

---

## 1. 当前项目基线

### 1.1 当前形态

| 维度 | 当前实现 |
| --- | --- |
| 研究目标 | 星间链路变化如何影响稠密 LLM（Large Language Model，大语言模型）流水线推理延迟 |
| 模型 | Qwen3-0.6B，28 个解码层，稠密 FFN，BF16 |
| 并行方式 | 纯流水线并行：按连续层切段 |
| 计算卫星数 | 7 |
| 每星层数 | 28 / 7 = 4 层（`partition.strategy: balanced`） |
| 拓扑 | `ring_chord`：S1–S2–…–S7–S1，加 S2–S6 弦，共 8 条候选边 |
| 阶段顺序 | `stage_order = [1,2,3,4,5,6,7]` |
| 阶段间传输 | 每颗星一个下游 TCP（Transmission Control Protocol，传输控制协议）连接，端口 43106 |
| KV Cache（Key-Value Cache，键值缓存） | 按请求保存在执行对应层的卫星上 |
| 入口/出口 | S1 收请求、调度、embedding；S7 做 norm + lm_head，token 直接回传 S1 |
| 指标 | TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，单 token 生成时延）、queue、逐阶段 forward 事件 |
| 规划 | `balanced / manual / evaluate / profiled / orbit_aware` |
| 部署 | 每颗卫星一个 Docker 容器；OpenSN 建虚拟链路；Linux `tc` 的 `netem/tbf` 施加时延与带宽 |

当前关键代码位置：

- 配置解析与校验：`satlab/config.py`
- 切分计划：`satlab/planning/plan.py`、`satlab/planning/planner.py`
- 模型适配：`satlab/models/adapters/qwen3.py`、`satlab/models/registry.py`
- 推理运行时：`satlab/inference/worker.py`、`scheduler.py`、`transport.py`
- 部署与容器：`satlab/orchestration/deployment.py`、`deploy/opensn/instance_spec.py`
- 拓扑与路由：`satlab/simulation/topology.py`、`routing_policy.py`、`opensn_controller.py`
- 观测与校验：`satlab/observability/events.py`、`metrics.py`、`verify.py`
- 示例：`examples/local-rtx4060-qwen3-7sat/`

### 1.2 当前实现对新需求的硬约束

这些是改造时必须先解除的假设：

1. **只支持稠密 Qwen3**：`models/registry.py` 的 `ADAPTERS` 只有 `qwen3`；`adapters/qwen3.py` 只加载 `Qwen3DecoderLayer`，没有专家概念。
2. **卫星数 = 流水线阶段数**：`config.resolve` 用 `satellite_count` 直接当阶段数，`layers` 长度必须等于卫星数；`deployment_plan` 用 `zip(order, layers)`。
3. **每颗星至少 1 个完整解码层**：`QwenStage` 要求 `min(counts) >= 1`；专家星没有完整层，无法套用。
4. **每个 worker 只有一个下游连接**：`worker.serve` 只打开 `outgoing`；`peer` 只处理 `step/token/release`。没有“一对多扇出、多对一汇聚”的路径。
5. **规划器按“整层”计费**：`cost.py`、`orbit_aware.py` 把一层当作一个不可分单元；没有“attention+router”和“单个 expert”的代价模型。
6. **校验只认完整层**：`verify.py` 用 `ready["layers"]` 与 `plan["stages"]` 对比，专家星没有 `layers`。

---

## 2. 目标形态

### 2.1 一张图

```text
                         ┌──────────────────────────────┐
                         │  S8  E0 (L14 expert 0)        │
                         │  S9  E1 (L14 expert 1)        │
                         │  S10 E2 (L14 expert 2)        │
                         └──────────┬───────────────────┘
                                    │ 星型专家链路
S1 ──► S2 ──► S3 ──► S4 ──► S5 ──► S6 ──► S7 ──► token 回传 S1
 L1-4   L5-8   L9-12  L13-16  L17-20  L21-24  L25-28
                     │
                     ├─ L13 完整层（本地）
                     ├─ L14 attention + router（本地）
                     │    └─ 3 个 FFN 专家 → S8/S9/S10
                     ├─ L15 完整层（本地）
                     └─ L16 完整层（本地）
```

### 2.2 卫星角色

| 卫星 | 角色 | 承载内容 | 说明 |
| --- | --- | --- | --- |
| S1 | 流水线阶段 1 | L1–L4 + embedding + 调度器 | 入口，不变 |
| S2 | 流水线阶段 2 | L5–L8 | 不变 |
| S3 | 流水线阶段 3 | L9–L12 | 不变 |
| **S4** | **MoE 网关阶段** | L13、L15、L16 完整层；L14 attention + router | 只把 L14 的 FFN 外置 |
| S5 | 流水线阶段 5 | L17–L20 | 不变 |
| S6 | 流水线阶段 6 | L21–L24 | 不变 |
| S7 | 流水线阶段 7 | L25–L28 + norm + lm_head | 不变 |
| **S8** | **专家星** | L14 expert 0 的 FFN | 新增 |
| **S9** | **专家星** | L14 expert 1 的 FFN | 新增 |
| **S10** | **专家星** | L14 expert 2 的 FFN | 新增 |

### 2.3 层分配

| 阶段 | 卫星 | 层区间（1-based） | 本地执行 |
| --- | --- | --- | --- |
| 1 | S1 | L1–L4 | 4 个完整 MoE 层 |
| 2 | S2 | L5–L8 | 4 个完整 MoE 层 |
| 3 | S3 | L9–L12 | 4 个完整 MoE 层 |
| 4 | S4 | L13–L16 | L13/L15/L16 完整；L14 只算 attention+router |
| 5 | S5 | L17–L20 | 4 个完整 MoE 层 |
| 6 | S6 | L21–L24 | 4 个完整 MoE 层 |
| 7 | S7 | L25–L28 | 4 个完整 MoE 层 + norm/head |
| 专家 | S8/S9/S10 | L14 | 各 1 个 FFN 专家 |

> 注意：**“1+N 颗卫星”指的是被选中层 L14 的组件分布**：1 颗网关星 S4 + 3 颗专家星 S8–S10。S4 仍然承载同阶段的 L13、L15、L16，这是为了保持 7 段流水线和其他层分配不变，把改动压到最小。若要求 S4 只承载 L14，需要重新分配层并增加卫星，建议放到 v2。

---

## 3. 与当前项目的对比

| 维度 | 当前项目（7 星稠密流水线） | 改造后（10 星 MoE 专家并行） |
| --- | --- | --- |
| 研究目标 | 星间链路对稠密 LLM 流水线推理的影响 | 星间链路对 MoE 专家并行推理的影响 |
| 模型 | Qwen3-0.6B，28 层，稠密 FFN | Huihui-MoE-1B-A0.6B-SFT，Qwen3Moe，28 层，每层 3 专家，top-1；1.12B 总参 / 0.6B 激活 |
| 并行方式 | 纯流水线并行 | 流水线并行 + 单层专家并行 |
| 切分粒度 | 层 | 层 + 专家（仅 L14 的 3 个 FFN） |
| 计算卫星数 | 7 | 10（7 个流水线阶段 + 3 个专家） |
| 拓扑 | 7 节点 ring_chord，8 条边 | 保留 7 节点 ring_chord，另加 S4–S8/S9/S10 三条星型边，共 11 条 |
| 选中层 | 无 | L14（0-based 13），位于 S4 |
| S4 的计算 | L13–L16 四个完整层 | L13/L15/L16 完整层；L14 只算 attention+router |
| L14 的 FFN | 在 S4 本地执行 | 拆成 3 个专家，分别在 S8/S9/S10 |
| 数据流 | S1→…→S7→S1 | S1→S2→S3→S4→S5→S6→S7→S1；S4 在 L14 处扇出到 S8–S10，汇聚后继续 |
| 传输 | 每阶段一个下游连接 | 每阶段一个下游连接；S4 额外维护 3 条专家连接；新增 `expert_step/expert_result` 帧 |
| KV Cache | 每阶段保存本段所有层 KV | S4 保存 L14 attention KV；专家不保存 KV |
| 模型加载 | 每阶段加载连续层 | 普通阶段加载 4 层 × 3 专家；S4 加载 3 完整层 + L14 attention/router；专家各加载 1 个 FFN |
| 配置 | `satellite_count`、`layers`、`stage_order` | 新增 `moe` 段（`layer/gateway/experts`）；`satellite_count=10`；`layers` 长度=7；新增派生 `roles` |
| 规划策略 | balanced/manual/evaluate/profiled/orbit_aware | v1 只支持 balanced/manual；高级策略暂不适用（代价模型按整层计） |
| 运行时 | `QwenStage` 同步前向 | `Qwen3MoeStage` 异步前向；S4 等待专家结果；专家用 `Qwen3MoeExpertStage` |
| 指标 | TTFT/TPOT/queue/逐阶段 forward | 增加专家负载、dispatch/combine 时延、专家收发字节 |
| 校验 | 层分配、生成步数、链路 | 增加角色/专家分配、路由 token 数、专家事件 |
| 部署规模 | 7 容器 | 10 容器；GPU 共享；显存风险更高 |
| 结果解释 | 链路变化→流水线延迟 | 链路变化→专家通信/负载→流水线延迟；可分离 EP 开销 |

### 3.1 有什么变化（行为层面）

1. **L14 的 FFN 不再与 attention 同址**：S4 算完 attention 后，把 router 选中的 token 发给对应专家星，等结果回来再做残差相加。
2. **每个 MoE 层前向多一次网络往返**：decode 时每个 token 只选 1 个专家（top-1），所以是 1 次 RTT（Round-Trip Time，往返时延），不是 3 次；prefill 时多个 token 会分散到不同专家，S4 并行等待多个专家。
3. **S4 成为同步点**：它的单步耗时 = attention + router + 最慢专家 RTT + combine；专家负载不均时会拖尾。
4. **专家星只承载 FFN**：不保存 KV、不参与 token 回传；token 仍由 S7 直接回传 S1。
5. **卫星数、容器数、冷启动时间增加**：7→10 个进程；首次 CUDA 初始化更慢，实验需预热。
6. **模型输出理论上不变**：只要使用同一份 gate 权重、同一组专家权重、同样的 top-1 路由，分布式 L14 与本地 L14 的数学结果一致（BF16 误差内）。这是本方案最重要的可控点：可以先验证“数值等价”，再比较延迟。
7. **模型本身变了**：从稠密 Qwen3-0.6B 换成 1.12B 的 MoE 小模型，所以“当前 7 星稠密”与“10 星 MoE EP”不是只差 EP 的对比；为此额外做 7 星同模型“专家全本地”基线 B，B 与 C 的差值才是纯 EP 开销。

### 3.2 什么不变

- OpenSN 的建网、容器生命周期、veth、`netem/tbf`、集中式路由、轨道传播与拓扑快照格式不变。
- 帧协议的基本格式（8 字节头 + JSON 头 + 二进制载荷）不变；只增加新的 `kind`。
- 调度器语义不变：S1 收请求、排队、prefill、逐 token decode、release。
- TTFT/TPOT 的定义与 `metrics.json` 不变。
- 现有 7 星稠密示例保持可用，作为回归与对照。

---

## 4. 模型选择

### 4.1 为什么不用更大的官方 MoE

本机 GPU 为 RTX 5060，8 GB 显存（见 `local/WSL-ENVIRONMENT.md`）。常见 MoE 模型的 BF16 权重大小：

| 模型 | 总参数 | BF16 权重大致大小 | 8 GB 可行性 |
| --- | --- | --- | --- |
| Qwen3-30B-A3B | 30B | ~60 GB | 不可行 |
| Qwen1.5-MoE-A2.7B | 14B | ~28 GB | 不可行 |
| DeepSeek-V2-Lite | 16B | ~31 GB | 不可行 |
| OLMoE-1B-7B | 7B | ~14 GB | 不可行 |
| **Huihui-MoE-1B-A0.6B-SFT** | **1.12B** | **~2.25 GB** | **可行** |
| Huihui-MoE-0.8B-2E | 0.88B | ~1.76 GB | 可行（备选） |

要在 8 GB 上做“真实 MoE”，`Huihui-MoE-1B-A0.6B-SFT` 是当前最合适的选择。

### 4.2 推荐模型

- 模型：`huihui-ai/Huihui-MoE-1B-A0.6B-SFT`
- 固定 revision：`f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0`
- 架构：`Qwen3MoeForCausalLM`
- 层数：28
- 隐藏维度：1024
- 每层专家数：3
- 每 token 激活专家数：1（top-1）
- 专家中间维度：3072
- 总参数：1,124,618,240（约 1.12B）
- 激活参数：约 0.6B
- 权重：单个 `model.safetensors`，BF16，约 2.25 GB
- 许可证：Apache-2.0
- 来源说明：基于 Qwen3-0.6B，将 MLP 替换为 3 专家 MoE，并在代码/数学/医学数据上做过微调；router 权重直接来自该 checkpoint，不是我们随机初始化（其语义质量不作为本实验目标）。
- 模型页：<https://huggingface.co/huihui-ai/Huihui-MoE-1B-A0.6B-SFT>

它正好符合“真实 MoE + 每层多个 FFN 专家 + 8 GB 可跑”的要求。我们**只拆其中 1 层的 3 个专家**，其余 27 层仍本地执行 3 专家 MoE，符合“不需要拆分所有 MoE 模块”的要求。

### 4.3 下载与校验

在 WSL 工程根目录执行（沿用现有镜像与 `uv` 工具链）：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download \
  huihui-ai/Huihui-MoE-1B-A0.6B-SFT \
  --revision f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0 \
  --local-dir models/Huihui-MoE-1B-A0.6B-SFT
```

下载后新增 `checkpoint.sha256`，记录 `config.json`、`generation_config.json`、`merges.txt`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`chat_template.jinja` 等文件的 SHA-256。外层 `.gitignore` 已忽略 `models/`；项目单独使用时内层 `.gitignore` 只覆盖 Qwen3-0.6B，因此还要在 `satellite-inference-main/.gitignore` 增加 `/models/Huihui-MoE-1B-A0.6B-SFT/`，避免权重入库。

### 4.4 备选方案

1. **Huihui-MoE-0.8B-2E**：0.88B，2 专家，top-1，约 1.76 GB，9 颗卫星。优点是更省显存；缺点是 router 随机初始化、只有 2 个专家，专家并行规模小。作为 10 星方案 OOM 时的回退。
2. **在 Qwen3-0.6B 上做“合成 MoE”**：把某一层的 MLP 复制成 N 份专家，加随机/哈希 router，专家权重完全相同，输出严格等价。优点是无需下载新模型、可自由选 N（如 4，11 星）；缺点是不是真实 MoE，专家没有差异，router 没有语义。作为“真实模型加载失败”时的保底方案，不作为首选。
3. **更大的官方 MoE + 4-bit 量化**：需要 bitsandbytes/量化适配、显存与算子改动，超出“现阶段简单实现”的范围，不建议。

### 4.5 模型局限

- 这是第三方在代码/数学/医学数据上微调的模型，通用对话质量不保证；本实验只关心系统延迟、路由负载与通信开销，不追求回答质量。
- 固定提示词、贪心解码、相同权重下，B（全本地）与 C（EP）的 token 序列应尽量一致；若出现 bf16 非确定性导致的分叉，记录并分析，不强制文本完全一致。
- top-1 意味着单个 decode token 只激活 1 个专家；专家并行度来自“不同 token/不同请求落到不同专家”，不是“一个 token 同时算 3 个专家”。后者是 FFN 张量并行，不是 MoE。

---

## 5. 卫星网络拓扑改造

### 5.1 轨道

保留现有 7 星的轨道要素，新增 3 颗专家星，放在 S4 同一轨道面、相位略靠后，保证与 S4 稳定可见：

| 卫星 | 高度 km | 倾角° | RAAN° | 相位° | 说明 |
| --- | --- | --- | --- | --- | --- |
| S1 | 550 | 53 | 0 | 0 | 原 7 星 |
| S2 | 550 | 53 | 0 | 5 | 原 7 星 |
| S3 | 550 | 53 | 0 | 10 | 原 7 星 |
| S4 | 550 | 53 | 0 | 15 | 原 7 星，MoE 网关 |
| S5 | 550 | 53 | 12 | 10 | 原 7 星 |
| S6 | 550 | 53 | 12 | 5 | 原 7 星 |
| S7 | 550 | 53 | 12 | 0 | 原 7 星 |
| S8 | 550 | 53 | 0 | 16 | 新增专家 0 |
| S9 | 550 | 53 | 0 | 17 | 新增专家 1 |
| S10 | 550 | 53 | 0 | 18 | 新增专家 2 |

S4 与 S8/S9/S10 的直线距离约为 121/242/363 km，单向传播时延约 0.4/0.8/1.2 ms，均在 1650 km 建链门限内；由于同轨道面、相位差固定，120 秒窗口内链路稳定。这样做的目的是**把专家通信控制为短链路**，先验证 EP 机制；要研究专家链路劣化，可后续把专家放到另一轨道面或手动 `cut`。

### 5.2 候选边

使用 `topology: custom`，显式给出 11 条边：

```yaml
topology: custom
edges:
  # 原 7 星 ring_chord 骨架
  - [1, 2, 2000]
  - [2, 3, 2000]
  - [3, 4, 2000]
  - [4, 5, 2000]
  - [5, 6, 2000]
  - [6, 7, 2000]
  - [1, 7, 4000]
  - [2, 6, 2000]
  # 新增专家星型边
  - [4, 8, 2000]
  - [4, 9, 2000]
  - [4, 10, 2000]
switch_link: [4, 5]
```

- `switch_link` 显式设为 `[4,5]`，与当前 7 星示例的切换边一致；否则 10 星时默认中间边会变成 `[5,6]`，破坏对照。
- S4–S5 在时间零点仍然断开（原 7 星起始快照的行为），流水线会走 S4→S3→S2→S6→S5 的绕行；这与当前基线一致，便于比较。
- 专家星只连 S4，不插进主环：专家流量不穿过主流水线，主链路的动态变化仍接近原 7 星基线。

### 5.3 为什么用星型而不是把专家插进环

- **对照清晰**：主流水线 S1–S7 的边和轨道不变，只增加 S4 到专家的短链；EP 的差异主要来自专家通信，而不是主链路被改乱。
- **实现简单**：S4 只需要 3 条额外的持久 TCP 连接；专家不需要知道主环的 next hop。
- **可扩展**：后续可以加 S8–S9–S10 专家环作为备份路径，或把专家放到另一轨道面，都是配置层改动。

---

## 6. 模型切分与执行

### 6.1 L14 的前向

设 L14 的输入为 `x`，A = S4，E = S8/S9/S10：

```text
1. A: h = x + Attention(LayerNorm1(x))
2. A: z = LayerNorm2(h)
3. A: logits = gate(z); probs = softmax(logits); (score, expert) = top1(probs)
4. A: 按 expert 把 z 的 token 行分组，发给对应专家
5. E: y = MLP_expert(z_rows)          # gate_proj/up_proj/down_proj
6. A: out = scatter_add(score * y)    # top-1 时 score=1
7. A: x = h + out
```

- **prefill**：`n` 等于 prompt token 数；router 对每个 token 选 1 个专家；S4 把 token 行按专家分组，并行发给 1–3 个专家，收齐后按原 token 顺序散射回去。
- **decode**：`n=1`；该 token 选 1 个专家，S4 只等这 1 个专家；另外 2 个专家空闲。多个并发请求的 token 可能落到不同专家，从而形成并行。
- **KV Cache**：L14 的 attention KV 留在 S4；专家是无状态的 FFN，不保存 KV。
- **残差**：残差相加在 S4 完成；专家只返回 `MLP(z)`。
- **数值等价**：使用 checkpoint 中同一份 `mlp.gate.weight` 和同一组专家权重，top-1 的 `score` 为 1；分布式路径与本地 `Qwen3MoeSparseMoeBlock` 的数学结果一致，只差 BF16 舍入与网络序列化。

### 6.2 权重加载

- **普通流水线阶段**：每层构造自定义 `Qwen3MoeLayer`，包含 `Qwen3MoeAttention`、两个 `Qwen3MoeRMSNorm`、`Qwen3MoeTopKRouter` 和 3 个 `Qwen3MoeMLP`。按 checkpoint 的 `model.layers.N.mlp.experts.E.*` 键逐个加载。
- **网关阶段 S4**：L13/L15/L16 加载完整 `Qwen3MoeLayer`；L14 只加载 attention、两个 norm 和 router，不加载 3 个专家。
- **专家阶段 S8–S10**：各加载 `model.layers.13.mlp.experts.E` 对应的 1 个 `Qwen3MoeMLP`。
- **不依赖 `from_pretrained` 的整模型加载**：worker 环境是 Transformers 5.17，而 checkpoint 是 4.52.4 时代的 per-expert 权重布局；我们直接用现有 `Weights` 按 key 加载到自建模块，避开整模型权重布局转换问题。
- **输出头**：模型 `tie_word_embeddings: true`，没有独立 `lm_head.weight`；沿用现有 `Weights.load` 的 fallback，用 `model.embed_tokens` 作为输出投影。

### 6.3 传输帧

在现有 `transport.py` 的帧格式上增加两类 `kind`：

| kind | 方向 | 头字段 | 载荷 |
| --- | --- | --- | --- |
| `expert_step` | S4 → S8/S9/S10 | `id, pos, expert, indices, layer` | 被选中 token 的 `z` 行，BF16，`m × hidden` |
| `expert_result` | 专家 → S4 | `id, pos, expert, indices` | 专家输出 `y` 行，BF16，`m × hidden` |
| `release` | S4 → 专家 | `id` | 空；专家无状态，仅记录/忽略 |

- `indices` 是 token 在本次 step 内的行号；S4 用它把结果散射回原顺序。
- `score` 不发给专家，由 S4 在 combine 时乘；top-1 时为 1，top-k 时保留通用性。
- 每颗专家星与 S4 保持 1 条持久连接；S4 用 `asyncio.gather` 并行发送/等待多个专家。
- 单步失败（专家连接断开、帧校验失败）按现有策略 fail-fast：S4 记录 `peer_failure` 并退出，避免 KV 已前进却重放。

### 6.4 启动与就绪

- 专家星：只起监听，不主动连下游；写 `/tmp/satellite.ready`。
- 网关 S4：起监听 → 连下游 S5 → 连 S8/S9/S10 → 就绪。
- 普通阶段：保持现有“监听 → 连下游 → 就绪”。
- 10 个容器的模型加载与 CUDA 初始化更慢：`deployment.start_workers` 的就绪超时从 360 秒提高到 600 秒；`worker.serve` 内部建立下游/专家连接的重试 deadline 从 240 秒提高到 600 秒。

---

## 7. 配置变化

### 7.1 新示例

新增 `examples/local-rtx4060-moe-10sat-ep/`，核心配置：

```yaml
# model.yaml
model_path: ../../models/Huihui-MoE-1B-A0.6B-SFT
dtype: bfloat16
layers: auto
```

```yaml
# constellation.yaml
satellite_count: 10
orbit_elements:
  - [550, 53, 0, 0]    # S1
  - [550, 53, 0, 5]    # S2
  - [550, 53, 0, 10]   # S3
  - [550, 53, 0, 15]   # S4
  - [550, 53, 12, 10]  # S5
  - [550, 53, 12, 5]   # S6
  - [550, 53, 12, 0]   # S7
  - [550, 53, 0, 16]   # S8
  - [550, 53, 0, 17]   # S9
  - [550, 53, 0, 18]   # S10
topology: custom
edges:
  - [1, 2, 2000]
  - [2, 3, 2000]
  - [3, 4, 2000]
  - [4, 5, 2000]
  - [5, 6, 2000]
  - [6, 7, 2000]
  - [1, 7, 4000]
  - [2, 6, 2000]
  - [4, 8, 2000]
  - [4, 9, 2000]
  - [4, 10, 2000]
switch_link: [4, 5]
moe:
  layer: 14
  gateway: 4
  experts: [8, 9, 10]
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
  strategy: balanced
  window_s: 120
  step_s: 5
  new_tokens: 16
  outage_penalty_ms: 500
```

配套文件：

- `host.yaml`：与 7 星示例相同，`gpu_pool: ["0"]`、`gpu_mode: shared`、`reuse_wsl_runtime: true`。
- `network.yaml`：与 7 星示例相同，`link_mbps: 100`、`acquire_km: 1650`、`switch_acquire_km: 1100`、`hysteresis_km: 50`。
- `node_profiles.yaml`：默认 `usable_mib: 700`；S4（网关）给 650，S8–S10（专家）给 200；这些仍是合成规划值，不是实测。
- `workload.yaml`：沿用 3 条请求、`max_active: 2`、`max_pending: 32`、`max_new_tokens: 20`；请求文件里的 `max_new_tokens` 分别覆盖为 16/12/12。
- `requests.jsonl`：与 7 星示例相同，便于 A/B/C 对照。

### 7.2 配置语义

- `satellite_count = 10`：容器总数。
- `layers`：**流水线阶段数** 7 的层数列表（balanced 后 `[4,4,4,4,4,4,4]`），长度不再是 10。
- `stage_order`：7 个流水线卫星的排列，默认 `[1,2,3,4,5,6,7]`；专家星不在其中。
- `moe.layer`：1-based 层号，默认 14。
- `moe.gateway`：承载该层 attention+router 的流水线卫星，默认 4；可由层区间自动推导，配置中显式写出便于阅读。
- `moe.experts`：3 个专家星，顺序对应 expert 0/1/2。
- 派生字段：
  - `stage_count = 10 - 3 = 7`
  - `roles = {"1":"pipeline",...,"4":"moe","8":"expert",...}`
  - `moe.top_k = 1`（来自模型 `num_experts_per_tok`）
  - `moe.num_experts = 3`
- 校验：
  - `len(experts) == model.num_experts`；
  - `satellite_count - len(experts) == len(layers) == len(stage_order)`；
  - `stage_order` 是流水线卫星的排列，且以 S1 开头；
  - `moe.layer` 落在 gateway 阶段的层区间内；
  - 专家星不出现在 `stage_order`；
  - `satellite_count <= 254`；
  - `stage_count <= 模型层数`；
  - 使用 `moe` 时，`partition.strategy` 只允许 `balanced` 或 `manual`；`profiled/evaluate/orbit_aware` 给出明确错误（v1 代价模型按整层计，不适用于专家粒度）。

### 7.3 向后兼容

- 没有 `moe` 字段时，`stage_count = satellite_count`，`roles` 全为 `pipeline`，行为与当前一致。
- 现有 `examples/local-rtx4060-qwen3-7sat/` 不改配置、不改结果格式，继续可 `plan`/`run`/`verify`。
- 旧 run 目录的 `partition-plan.json` 没有 `moe/expert_stages` 时，`verify` 按旧逻辑处理。

---

## 8. 代码改动清单

| 文件 | 改动 | 风险/说明 |
| --- | --- | --- |
| `satlab/models/adapters/qwen3_moe.py` | **新增**：`Qwen3MoeLayer`、`LocalMoEBlock`、`Qwen3MoeStage`、`Qwen3MoeExpertStage` | 核心改动；需数值等价测试 |
| `satlab/models/registry.py` | 注册 `qwen3_moe`；`load_stage` 按 role 选择 dense/MoE/专家类 | 保持 dense 分支不变 |
| `satlab/models/adapters/base.py` | 协议更新为 async `step`，增加 `expert_step` | 仅类型契约，无运行时强制 |
| `satlab/models/checkpoint.py` | 可选：按 expert 拆分权重预算，供规划用 | v1 balanced/manual 不用，可后置 |
| `satlab/inference/stage.py` | `build_stage(role, rank, node, cfg, root)` | 调用方只有 worker |
| `satlab/inference/worker.py` | 角色识别；专家监听/回包；S4 专家连接、扇出/汇聚、release 扇出；就绪日志 | 主要运行时改动 |
| `satlab/inference/transport.py` | 可复用现有 `frame/send_frame`；如需可加 `expert` 帧辅助 | 协议不破坏旧格式 |
| `satlab/inference/scheduler.py` | 基本不改；若 gateway 是 S1，仍走同一 scheduler | 低风险 |
| `satlab/config.py` | 允许 `moe`；计算 `stage_count`、`roles`；校验 layer/gateway/experts；限制策略 | 高风险，需覆盖旧配置 |
| `satlab/planning/plan.py` | `deployment_plan` 用 `stage_count`；`order_for` 支持流水线节点集合；输出 `expert_stages/roles/moe` | 影响 `partition-plan.json` |
| `satlab/planning/planner.py` | 用 `len(layers)` 作为阶段数；MoE 配置拒绝高级策略 | 保持 dense 行为 |
| `deploy/opensn/instance_spec.py` | GPU 选择器数量按 `satellites` 校验，不再按 `layers` | 必改，否则 10 设备对 7 层报错 |
| `satlab/orchestration/deployment.py` | 启动/状态覆盖 10 星；就绪超时提高；状态输出 roles/expert | 低风险 |
| `satlab/orchestration/experiment.py` | `freeze` 自动带上新 plan 字段；其余不变 | 低风险 |
| `satlab/observability/events.py` | `collect` 区分 pipeline/expert；专家事件不要求每个请求都有 forward | 中风险 |
| `satlab/observability/verify.py` | 校验 expert 分配、`moe_route` 与 `expert_forward` 的 token 数、旧 run 兼容 | 中风险 |
| `examples/local-rtx4060-moe-10sat-ep/` | **新增**：10 星 EP 配置、README、请求文件、checkpoint.sha256 | 交付主入口 |
| `examples/local-rtx4060-moe-7sat-local/` | **新增**：同模型 7 星“专家全本地”基线 | 对照实验 |
| `satellite-inference-main/.gitignore` | 增加 `/models/Huihui-MoE-1B-A0.6B-SFT/` | 防止 2.26 GB 权重入库 |
| `docs/moe-expert-parallelism.md` | **新增**：设计、配置、运行、指标、限制 | 文档 |
| `README.md`、`docs/configuration.md`、`docs/partitioning.md` | 更新卫星数/层数语义、MoE 示例、策略限制 | 文档 |
| `local/satlab.ps1` | 增加 MoE 示例的 plan/run/demo 入口，或把配置路径参数化 | 本机便捷脚本 |
| `tests/` 或 `local/` 脚本 | 单层数值等价、router 分组、帧编解码测试 | 建议新增 |

**明确不改**：`satlab/simulation/orbits.py` 的轨道公式、`topology.py` 的建链判定、`routing_policy.py` 的最短路、`opensn_controller.py` 的 OpenSN 生命周期、`metrics.py` 的 TTFT/TPOT 定义、`deploy/worker/Dockerfile` 与 WSL 安装脚本。

---

## 9. 观测与校验

### 9.1 新增事件

- S4 每个 MoE step 一条 `moe_route`：
  - `id, pos, n, top_k, counts`（各专家分到的 token 数）、`router_ms, dispatch_ms, combine_ms, bytes_out, bytes_in`
- 专家每个被调用的 step 一条 `expert_forward`：
  - `id, pos, expert, tokens, compute_ms, recv_bytes, send_bytes`
- S4 的 `forward` 事件继续记录整步耗时；专家不写 `forward`，避免与流水线阶段计数混淆。

### 9.2 校验不变量

1. 每个流水线阶段的 `ready.layers` 与 `partition-plan.json` 的 `stages` 一致；专家星的 `ready.layer/expert/gateway` 与 `expert_stages` 一致。
2. 每个请求在每个流水线阶段的 `forward` 次数 = 该请求生成的 token 数（与当前 `verify` 一致）。
3. 对每个 `moe_route`：`sum(counts.values()) == n * top_k`（top-1 时等于 `n`）。
4. 对每个 `(id, pos, expert)`：`expert_forward.tokens` 等于 `moe_route.counts[expert]`；没有 token 的专家允许没有事件。
5. 旧 run（无 `moe` 字段）跳过 3/4，只做原有校验。

### 9.3 指标

- 原有：`queue_ms, ttft_ms, tpot_ms, token_ns, metrics.json`。
- 新增（从事件聚合，不改 `metrics.json` 主结构）：
  - 每专家 token 数/占比、prefill/decode 分布；
  - `router_ms`、`dispatch_ms`、`combine_ms` 的均值/最大值；
  - 专家 `compute_ms`、收发字节；
  - S4 单步耗时与最慢专家的关系。
- `satctl status` 增加 roles、专家映射；`evidence.json` 增加 experts 段。

### 9.4 预期事件量

以当前 3 个请求、实际生成 31 个 token 为例：

- 流水线 `forward`：7 阶段 × 31 = 217 条（与当前一致）。
- S4 `moe_route`：31 条（每个 pipeline step 一次）。
- 专家 `expert_forward`：通常接近 31 条，但 prefill 一步可能同时命中 3 个专家，因此上限约为 `31 + 2 × prefill 步数`（3 个请求最多约 37 条）；decode 每步只命中 1 个专家。
- 专家 token 总数：等于 31 个 step 的 `n` 之和（prefill 的 prompt token 数 + decode 的 1×步数）。

实际 token 数可能因 EOS 提前结束而不同；`verify` 用实际值。

---

## 10. 实验方案

### 10.1 实验矩阵

| 编号 | 模型 | 卫星数 | 模式 | 目的 |
| --- | --- | --- | --- | --- |
| A | Qwen3-0.6B（稠密） | 7 | 纯流水线 | 当前项目基线 |
| **B** | **Huihui-MoE-1B-A0.6B-SFT** | **7** | **每层 3 专家全本地** | **同模型、无 EP 的对照** |
| **C** | **Huihui-MoE-1B-A0.6B-SFT** | **10** | **L14 的 3 专家在 S8–S10** | **目标方案** |
| C1 | 同 C | 10 | 手动断开 S4–S8 | 专家链路故障/劣化 |
| C2 | 同 C | 10 | 手动断开 S4–S5 | 主流水线链路故障对照 |

B 与 C 的差值用于回答“专家并行本身增加多少 TTFT/TPOT”；A 与 C 的差值用于回答“换模型 + 专家并行的整体变化”。

### 10.2 实施步骤

1. **离线检查**
   - `./satctl plan --config examples/local-rtx4060-moe-10sat-ep/experiment.yaml`
   - 确认 `satellites=10`、`stage_count=7`、`layers=[4,4,4,4,4,4,4]`、`stage_order=[1..7]`、`roles`、`moe.layer=14`、`moe.experts=[8,9,10]`。
   - `./satctl orbit --config ... --duration 120 --step 5` 确认 25 帧、11 条候选边、专家链路可见、S4–S5 起始断开。
2. **数值等价测试**
   - 在 GPU 上对 L14 做两次前向：
     - 本地：`Attention + LocalMoEBlock(gate + 3 experts)`；
     - 分布式：S4 的 attention/router + 3 个专家模块 + combine。
   - 输入同一组随机 hidden states、同一 cache 位置；比较输出，BF16 容差内一致。
   - 再比较 B 与 C 的完整 token 序列；若分叉，记录首个分叉位置与 logits 差异。
3. **部署**
   - `sudo ./satctl up --config examples/local-rtx4060-moe-10sat-ep/experiment.yaml`
   - `sudo ./satctl status`：10 个容器、10 个 worker、11 条链路；S4 有 3 条专家连接。
   - `nvidia-smi` 记录 10 个 worker 的显存占用；若 OOM，走第 11 节回退。
4. **功能与预热**
   - 第一次 `generate` 为冷启动；第二次为预热后。
   - 使用固定 3 条请求（与 B 相同）；记录 TTFT/TPOT、回答、token 数。
5. **端到端 run**
   - `sudo ./satctl run --config ...`
   - `./satctl verify runtime/runs/<run-id>`
   - 记录 `metrics.json`、`responses.jsonl`、`inference-events.jsonl`、`network-events.jsonl`。
6. **链路实验**
   - `sudo ./satctl cut --link 4 8` 后 `generate`，观察选中 expert 0 的请求失败/超时；`restore`。
   - `sudo ./satctl cut --link 4 5` 后 `generate`，观察主流水线绕行；`restore`。
   - 这些是故障模式实验，放在主测量之后，避免影响主结果。
7. **回归**
   - 重新对现有 7 星稠密示例执行 `plan`，并至少跑一次 `run`/`verify`，确认旧路径未被破坏。

### 10.3 验收标准

- `plan` 输出符合 10 星/7 阶段/3 专家/roles 的预期。
- 10 个 worker 全部 ready，无 OOM，无 `peer_failure`。
- L14 数值等价测试通过（BF16 容差内）。
- B 与 C 在同一组提示、贪心解码下 token 序列一致或差异可解释。
- `verify` 通过：层分配、forward 次数、路由 token 数、专家事件、25 帧链路全部一致。
- `metrics.json` 有 3 个请求的 TTFT/TPOT；事件中有专家负载与 dispatch/combine 时延。
- 现有 7 星稠密示例 `plan`/`verify` 不回归。

### 10.4 结果解读（假设，不是承诺）

- **H1**：decode 每步多一次到选中专家的 RTT + 序列化/反序列化；TPOT 相对 B 上升，上升量约等于专家链路 RTT + 框架开销。
- **H2**：prefill 的 token 多、专家并行度高，EP 开销被摊薄；TTFT 的相对增幅可能小于 TPOT。
- **H3**：top-1 路由下专家负载可能不均；某个专家过热会拉高 S4 的尾延迟。用 `moe_route.counts` 验证。
- **H4**：断开专家链路会导致命中该专家的请求失败或超时；断开主链路会触发绕行，影响所有请求。两者可用于说明“专家链路可靠性”和“主链路可靠性”的不同。
- **H5**：10 个容器的冷启动显著慢于 7 个；`run` 的 TTFT 包含冷启动，必须同时报告预热后的 `generate` 数据。

---

## 11. 风险与回退

| 风险 | 触发 | 影响 | 应对 |
| --- | --- | --- | --- |
| **显存不足（Out Of Memory，OOM）** | 10 个容器 + 总权重 2.25 GB（各进程只加载自己那份）+ 每进程 CUDA 上下文；GPU 仅 8 GB，桌面已占约 1.6 GB | worker 启动失败/推理 OOM | 先做空载加载测试；回退顺序：`max_active=1`、`max_context=256`、`max_new_tokens=12` → 把部署环境里的 `PYTORCH_ALLOC_CONF`（当前 `expandable_segments:False`）改为 `True` → 换 2 专家 0.88B 模型（9 星）→ 合并两个流水线阶段（9 星） |
| 模型/Transformers 兼容性 | checkpoint 是 4.52.4 布局，worker 是 5.17 | 整模型 `from_pretrained` 可能不匹配 | 不用整模型加载；按 per-expert key 加载到自建模块；先做单层加载测试 |
| 冷启动过长 | 10 个进程首次 CUDA 初始化 | `run` 的 TTFT 被冷启动主导 | 预热后再测；`run` 与 `generate` 分开报告；就绪超时 600 秒 |
| 专家负载不均 | top-1 router 集中到某个专家 | S4 尾延迟高，EP 收益低 | 记录 `counts`；换提示/并发；后续可加负载均衡或换模型 |
| 专家链路故障 | S4–S8/S9/S10 断链 | 命中该专家的请求失败/超时 | 主实验用短链稳定；故障实验单独做；后续可加专家环备份 |
| 校验复杂 | 专家事件与路由事件不一致 | `verify` 误报/漏报 | 先实现 3 个不变量（层分配、forward 次数、route 汇总），专家逐 token 校验后置 |
| 规划器不适用 | 高级策略按整层计费 | 分层结果偏差 | v1 只用 balanced/manual；高级策略明确报错；v2 再做专家粒度代价模型 |
| 输出质量 | 第三方 SFT 模型 | 回答可能不理想 | 固定提示、同模型 B/C 对比；只报告系统指标，不评价模型能力 |
| 下载/磁盘 | 2.26 GB 模型 | 下载失败/磁盘不足 | 本机 WSL 磁盘充足；固定 revision；失败则用 2 专家模型或合成 MoE |
| 代码回归 | 改动 config/worker/verify | 旧 7 星示例坏掉 | 每步提交；最后跑旧示例 `plan`/`run`/`verify` |

### 11.1 回退方案 A：2 专家模型（9 星）

- 模型换成 `huihui-ai/Huihui-MoE-0.8B-2E`（0.88B，2 专家，top-1，约 1.76 GB）。
- `satellite_count: 9`，`moe.experts: [8,9]`，`layers` 仍是 7 段。
- 拓扑只加 S4–S8、S4–S9 两条星型边。
- 代码不变，只改配置；router 随机初始化，负载可能更不均。

### 11.2 回退方案 B：合成 MoE（不推荐，但保底）

- 继续用 Qwen3-0.6B，把 L14 的 MLP 复制成 N 份专家，加一个固定种子的线性 router；专家权重完全相同，top-k 权重归一化后输出严格等于原 MLP。
- N 可取 4（11 星）或 3（10 星）；不需要下载新模型，显存最省。
- 缺点：不是真实 MoE，专家没有差异，router 没有语义；只能验证系统机制。

---

## 12. 实施顺序与提交计划

| 步骤 | 内容 | 提交信息（示例） |
| --- | --- | --- |
| 0 | 本文规划 | `docs: 新增卫星网络 MoE 专家并行改造规划` |
| 1 | 下载模型、生成 sha256、离线 `plan/orbit` 验证 | `chore: 引入 Huihui 3 专家 MoE 模型与 10 星示例配置` |
| 2 | 配置/角色/阶段数改造（`config.py`、`plan.py`、`planner.py`） | `feat: 支持流水线阶段与专家星分离的配置模型` |
| 3 | Qwen3Moe 适配器 + 单层数值等价测试 | `feat: 新增 Qwen3Moe 单层专家并行适配器` |
| 4 | worker/transport 的专家扇出与汇聚 | `feat: 支持网关星到专家星的专家请求与结果传输` |
| 5 | 部署/观测/verify 扩展 | `feat: 扩展部署状态与运行校验到专家角色` |
| 6 | 10 星 EP 示例、7 星本地基线、文档 | `docs: 新增 10 星 MoE 专家并行示例与对照说明` |
| 7 | 实跑、指标、结果记录 | `experiment: 记录 10 星 MoE 专家并行首轮运行结果` |
| 8 | 旧 7 星回归与修复 | `fix: 保持稠密 7 星流水线兼容` |

预计工作量：配置/规划 0.5–1 天，MoE 适配器 1–1.5 天，worker/传输 1–1.5 天，观测/校验 0.5–1 天，示例/文档/实验 1–2 天；合计约 4–6 个工作日，主要不确定性在 8 GB 显存与 10 容器启动。

---

## 13. 需要你确认的决策

以下默认值按“最小改动、真实 MoE、可对照”选取；如无异议，回复“按计划执行”即可。若要调整，请指出编号：

1. **模型**：使用真实的 `Huihui-MoE-1B-A0.6B-SFT`（3 专家，1.12B，约 2.25 GB），而不是在 Qwen3-0.6B 上做合成 MoE。
2. **专家数 N=3，总卫星 10**：S1–S7 流水线 + S8–S10 专家；被选层 L14 由 S4 + 3 个专家星承载。若你希望 N=4（11 星），需要换 4 专家模型或采用合成 MoE。
3. **选中层 L14（0-based 13），网关 S4**：位于 28 层中间，S4 仍承载 L13/L15/L16。
4. **拓扑用星型**：保留原 7 星 ring_chord，加 S4–S8/S9/S10 三条边；不加专家环。
5. **增加 7 星同模型“专家全本地”基线 B**：用于隔离 EP 开销；现有 7 星稠密基线 A 继续保留。
6. **允许下载 2.26 GB 模型**到 WSL `models/Huihui-MoE-1B-A0.6B-SFT`，并固定 revision。
7. **实验提示词**：先沿用当前 3 条中文请求；若该 SFT 模型输出不稳定，改用模型擅长的数学/代码英文提示，但 A/B/C 三组保持一致。

确认后我再开始改代码；在确认之前不会改动 `satellite-inference-main/` 下的任何源码。
