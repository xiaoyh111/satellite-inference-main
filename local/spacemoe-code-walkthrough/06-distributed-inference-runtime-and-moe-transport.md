# 模块六：分布式推理运行时、二进制帧协议与 Top-2 混合专家同步闭环

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

当模块五在全部活跃卫星容器内加载完分片权重并建立起星间持久连接后，系统进入**分布式推理服务态**。宿主进程经由 Unix 域套接字 `/state/submit.sock` 向入口卫星（`stage_order[0]`，例如 48 星 `TinyMixtral` 的 `S25`）提交推理请求，随后隐藏态张量与控制帧在 8（或 11）颗活跃星之间通过 TCP（Transmission Control Protocol，传输控制协议）跨越多颗 `relay` 纯中继星完成 Prefill、逐 token 自回归 Decode、Top-2 专家扇出/合并及 KV（Key-Value，键值）缓存释放。

```mermaid
sequenceDiagram
    participant Host as 宿主机 submit()
    participant S25 as S25 入口(pipeline rank 1)<br/>Scheduler + L1-L4
    participant S27 as S27 中继段(pipeline rank 2)<br/>L5-L8
    participant S29 as S29 网关(gateway rank 3)<br/>L9 Attn + Top-2 Gate
    participant Exp as 专家星(S22/S30/S37/S21)<br/>L9 单个 FFN
    participant S31 as S31 合并末段(join rank 4)<br/>L9 合并 + L10-L12 + Head

    Host->>S25: submit.sock JSON {prompts, max_new_tokens}
    S25->>S27: step (L4 隐藏态 bytes) [经 S26 路由 2 跳]
    S27->>S29: step (L8 隐藏态 bytes) [经 S28 路由 2 跳]
    par 网关并发扇出(asyncio.gather)
        S29->>Exp: moe_dispatch (选中 token 子集的 z bytes)
        S29->>S31: moe_residual (残差 hidden bytes + groups 路由权重)
    end
    Exp->>S31: moe_result (各专家输出 y bytes)
    Note over S31: 等待 expected 全部到齐<br/>x = hidden + Σ w·y
    S31-->>S29: moe_ack (释放网关进入下一步)
    S31->>S25: token (贪心 argmax token ID)
    Note over S25: 若未达 EOS 且未满 limit:<br/>立刻发下一个 pos 的 decode step
    Note over S25: 生成结束:<br/>沿 S25→S27→S29→{Exp, S31} 级联发 release
    S25-->>Host: submit.sock 返回 {results: [...]}
```

- **上游输入**：`/state/submit.sock` 注入的提示词请求（模块七 `deployment.submit()`）；各容器内核实时维护的最短路转发表（模块四与模块七）。
- **下游输出**：完整的请求生成结果（文本、`token_ids`、纳秒级 `token_ns`、`queue_ms`、`ttft_ms`、`tpot_ms`），以及写入 `inference-events.jsonl` 与 `logs/S<n>.jsonl` 的逐跳微秒级事件流水（交给模块八审计与分析）。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **轻量、粘包安全的跨星二进制张量协议**：在原始 TCP 流上封装定长 8 字节头部（`!II`，大端无符号 32 位整数），把 JSON（JavaScript Object Notation，JavaScript 对象表示法）元数据头与原始 `bfloat16` 张量字节载荷无缝打包，避免 Base64 膨胀或 Pickle 反序列化风险。
2. **入口多请求准入排队与闭环自回归调度**：由入口星上的 `Scheduler` 统一掌控 `max_active` 并发槽位与 `max_pending` 等待队列，确保单请求所有 token 顺序推进、结束时按 FIFO（First-In First-Out，先进先出）顺序先清理下游 KV 缓存再接纳下一个新请求。
3. **跨星 Top-$K$ 专家并发扇出与乱序容错合并**：
   - 在真实动态卫星网络中，某颗近邻专家星的 `moe_result` 帧完全可能**比网关直发给合并星的 `moe_residual` 帧更早抵达**（例如 `S29–S30` 临时断链使残差绕路，而经过左邻轨 `S21` 的分支更快抵达 `S31`）；
   - `Worker` 在合并星侧内置了乱序缓存表 `self.results` 与待合并表 `self.pending`，无论残差帧先到还是专家结果先到都能严格按 `(request_id, pos)` 对齐无损合并。
4. **网关—合并星背压同步（`moe_ack`）**：网关星 `S29` 在发完当前步的所有 `moe_dispatch` 和 `moe_residual` 后，必须等待合并星 `S31` 凑齐全部专家并回发 `moe_ack` 后才推进下一步，防止多步并发交叉污染残差与专家顺序，并精确度量单层 MoE（Mixture of Experts，混合专家）同步阻塞耗时 `ack_wait_ms`。

### 2.2 明确不做什么

- **不做断流自动重放恢复**：[`worker.py:L282-L287`](../../satellite-inference-main/satlab/inference/worker.py#L282-L287) 中，若任一 TCP 连接异常断开导致帧读取失败，进程立即写 `peer_failure` 事件并 `os._exit(1)` 失败退出——因为半途中断可能已推进部分节点的 KV 缓存，静默重传会破坏数学等价性；
- 不参与底层的路由计算或 `tc`（Traffic Control，流量控制）参数更新，只把底层当作标准三层 IP（Internet Protocol，网际协议）网络透明使用。

---

## 3. 源码级实现详解

### 3.1 二进制帧协议与双字节编址：[`satlab/inference/transport.py`](../../satellite-inference-main/satlab/inference/transport.py#L1-L18)

全部 18 行代码定义了星间通信的唯一线缆格式：
- 固定端口 `PORT = 43106`；
- 节点回环地址 `ip(rank) = f"10.251.{rank // 256}.{rank % 256}"`（与模块四 `opensn_controller.py:bus()` 严格一致）；
- **线缆帧结构（`send_frame` L15–L18、`frame` L9–L13）**：
  ```text
  +--------------------+--------------------+------------------------+-------------------------+
  | hsize (4B uint32)  | size (4B uint32)   | JSON Header (hsize B)  | Binary Payload (size B) |
  +--------------------+--------------------+------------------------+-------------------------+
  ```
  - 上限防护：`hsize <= 64 KiB`，`size <= 128 MiB`；
  - 全部 7 种帧类型（由 `header["kind"]` 区分）：
    1. `step`：普通流水段前向激活帧（`id, pos, n` + 隐藏态 bytes）；
    2. `moe_dispatch`：网关发往单个专家星的路由子集帧（`id, pos, expert, indices` + 仅包含被路由到此专家的 token 行 `z[0, tokens]` bytes）；
    3. `moe_residual`：网关发往合并星的残差与路由元数据帧（`id, pos, n, groups` + 完整残差 `hidden` bytes，其中 `groups` 列出每个被激活专家的 `expert`、`indices` 与 Top-$K$ 权重 `weights`）；
    4. `moe_result`：专家星算完后直发合并星的输出帧（`id, pos, expert, indices` + 专家输出 `y` bytes）；
    5. `moe_ack`：合并星汇总完所有专家后回发给网关星的零载荷确认帧（`id, pos`）；
    6. `token`：末段星回传给入口星的贪心生成结果帧（`id, token`）；
    7. `release`：入口星发起、沿流水线与专家扇出级联广播的 KV 缓存清理帧（`id`）。

### 3.2 入口多请求调度器与提示词编码：[`satlab/inference/scheduler.py`](../../satellite-inference-main/satlab/inference/scheduler.py#L1-L100)

1. **三层回退提示词编码：`encode_user_prompt(tokenizer, prompt)`（L11–L23）**：
   - 优先使用分词器自带的 `chat_template`（`Qwen3`、`TinyMoE-100m-2x8-ultrachat` 走此分支）；
   - 若无 `chat_template` 但词表含 `<|im_start|>`/`<|im_end|>`，自动拼接 ChatML 格式；
   - 否则直接调用 `tokenizer.encode(prompt, add_special_tokens=True)`（`TinyMixtral-4x248M-MoE` 基础分词器走此分支，彻底避免因缺少模板报错）。
2. **请求准入与排队计时：`submit()` & `admit()`（L65–L100）**：
   - `submit()` 在收到宿主发来的 JSON 行瞬间记下 `accepted = monotonic_ns()`，校验队列容量（`len(prompts) + len(active) + len(pending) <= max_pending + max_active`）与上下文预算（`len(prompt_ids) + limit <= min(max_context, max_position_embeddings)`）；
   - 将每个请求包装为含 `asyncio.Future` 的记录压入 `self.pending` 双端队列并调用 `admit()`；
   - `admit()` 在 `len(self.active) < max_active` 时从队头弹出请求，记下 `admitted = monotonic_ns()`（由此 `queue_ms = (admitted - accepted) / 1e6`），立即以 `pos=0, n=len(prompt_ids)` 启动 Prefill！
3. **Token 回传闭环：`reply_token(h)`（L42–L63）**：
   - 末段星发回 `token` 帧后，入口星记录 `received_ns` 与 `token` 事件；
   - 若既未命中 EOS（End-of-Sequence，序列结束符）集合又未达到 `limit`（16 token），立刻在 `pos = len(prompt_ids) + len(ids) - 1` 以 `n = 1` 触发下一步 Decode；
   - 若生成完成：立刻弹出本星 KV 缓存、向下游发 `release` 帧、用 `metrics.latency()` 算出 `queue_ms`/`ttft_ms`/`tpot_ms` 写入 `future.set_result(...)`，最后调用 `admit()` 唤醒排队的下一个请求！

### 3.3 卫星工作进程状态机：[`satlab/inference/worker.py`](../../satellite-inference-main/satlab/inference/worker.py#L48-L335)

#### 1) 启动建链拓扑：`serve()`（L291–L331）
所有活跃卫星同时监听自身回环地址 `(ip(self.node), 43106)`，并调用 `connect_pair()`（L76–L86，带 `local_addr=(ip(self.node), 0)` 强制绑定源回环 IP、开启 `TCP_NODELAY=1` 禁用 Nagle 缓冲避免 40 ms 延迟、循环重试 600 秒直到对端监听就绪）按角色建立出向持久连接：
- `pipeline`（含入口与末段）：连向 `self.order[self.rank % self.count]`（末段连回入口星，形成闭环）；
- `gateway`：同时建立到 `join` 的双向连接 `(join_reader, join_writer)`（用来发 `moe_residual` 并读 `moe_ack`），以及到全部 $I$ 颗 `experts` 的独立连接 `expert_writers[expert]`；
- `expert`：连向 `join`（发 `moe_result`）；
- `join`：连向下一流水线段（48 星示例中 `join` 同时是末段，因此直接连回入口星 `stage_order[0]` 发送 `token`！）。
- 连接全部就绪后设置 `self.ready.set()`；仅 `role == "pipeline" and rank == 1` 的入口星启动 Unix 域套接字服务端 `/state/submit.sock`（L313–L316）；最后读取容器内 `/sys/fs/cgroup/{cpu.max, memory.max, cpuset.cpus.effective}`（`read_cgroup_resources()` L17–L45），上报 `ready` 事件并写 `/tmp/satellite.ready`。

#### 2) 网关星 Top-$K$ 路由分发：`process_gateway()`（L112–L145）
1. 调用 `MixtralRouterStage.step()` 得到 `(hidden, z, scores, indices)`；
2. 遍历配置中所有专家 `[E0, E1, ..., E_{I-1}]`，用 `mask = (indices == expert_index)` 筛选出选中该专家的 `(tokens, slots)`：
   - **稀疏跳过（L118–L119）**：Decode 阶段每步只有 1 个 token，Top-2 路由只会命中 2 个专家；其余未命中的专家（`TinyMixtral` 跳过 2 颗，`TinyMoE-8e` 跳过 6 颗）**不发送任何网络帧**，彻底避免零负载通信！
   - 仅将命中 token 对应的 `z[0, tokens]` 转为字节流封装成 `moe_dispatch` 帧；
3. 将完整 `hidden` 与 `groups` 路由权重封装成 `moe_residual` 帧，通过 `await asyncio.gather(*sends)`（L135）**并发**推入所有命中专家与合并星的 TCP 套接字；
4. 挂起等待合并星返回 `moe_ack`（超时 120 秒，L136–L139）；
5. 写入 `moe_route` 事件，精确拆分两段耗时：
   - `dispatch_ms = (dispatch_start - start) / 1e6`（网关本地注意力 + 路由 + 张量打包时间）；
   - `ack_wait_ms = (now() - dispatch_start) / 1e6`（全层并发路由 + 专家计算 + 合并 + `moe_ack` 回传的总阻塞时间）。

#### 3) 专家星计算与直发合并星：`process_expert()`（L146–L155）
收到 `moe_dispatch` 后调用 `self.stage.expert_step()` 计算单专家 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）前向，直接通过 `join_writer` 发送 `moe_result` 给合并星（**不回传网关星，避免多走一趟回头路**），并上报 `expert_forward` 事件（含 `tokens`、`compute_ms`、`recv_bytes`、`send_bytes`）。

#### 4) 合并星乱序对齐、加权求和与延续流水线：`accept_result()` & `accept_residual()`（L157–L233）
- **情况 A（专家结果先于残差帧到达）**：`accept_result()` 发现 `key = (id, pos)` 尚未出现在 `self.pending` 中，自动将 `(indices, y)` 暂存进 `self.results[key][expert]`（L169–L173）；
- **情况 B（残差帧到达）**：`accept_residual()` 创建 `pending` 条目并立刻从 `self.results.pop(key, {})` 取出所有提前到达的专家结果并校验计数；随后挂起在 `pending["event"].wait()`（L203），每当剩余专家结果由 `accept_result()` 抵达，`_maybe_ready()` 检查所有 `expected` 专家是否到齐，到齐即触发 `event.set()` 唤醒合并协程！
- **精确加权残差合并（L204–L213）**：
  ```python
  output = torch.zeros_like(pending["hidden"])
  for expert, (indices, y) in pending["results"].items():
      weights = torch.tensor(group["weights"], dtype=y.dtype, device="cuda")
      rows = torch.tensor(indices, dtype=torch.long, device="cuda")
      output[0, rows] += y * weights[:, None]
  x = pending["hidden"] + output
  ```
  注意 `output[0, rows] += ...` 兼容同一个 token 行被 Top-2 两个不同专家分别贡献加权结果（在 Python 循环里分别加到同一行 `rows` 上），合并完毕立即回发 `moe_ack` 给网关星（L215），记下 `moe_combine` 事件（其中 `wait_ms` 为残差到达到专家全齐的纯等待时间，`combine_ms` 为 GPU（Graphics Processing Unit，图形处理器）加权相加耗时），随后直接调用 `self.stage.join_step()` 完成剩余解码层并发送下一跳 `step` 或 `token`！

#### 5) 级联 KV 缓存释放：`release_gateway()` & `release_join()`（L104–L110, L234–L242）
由于每个容器间是单条有序 TCP 连接，入口星发出 `release` 帧沿 `S25 → S27 → S29(并行扇出给全部专家与 S31) → ...` 传递，严格保证“前一个请求的清理指令一定排在下一个请求的首帧之前”，彻底杜绝 KV 缓存泄漏。

---

## 4. 实际运行效果与真实产物样例

从 48 星（`6×8, H=550 km, raan_span_deg=90°`）`TinyMixtral-4x248M-MoE` 真实归档 `20261215T092826Z-48s-edb85e62/inference-events.jsonl` 抽取一步热态 Decode（`n = 1`）的真实耗时：

- **有效载荷极小，几乎不受带宽瓶颈制约**：每步 Decode 传递 1 个 token 的 `bfloat16` 隐藏态仅 **`2048 B`**（在 `100 Mbps` 激光链路上发送耗时仅 `0.16 ms`），而星间单跳传播耗时为邻轨 `3.3–6.9 ms`、同轨 `17.67 ms`；
- **单步端到端延迟构成（热态中位数）**：
  - `S25`（L1–L4）前向 `7.85 ms` → `S25→S27`（经中继 `S26` 同轨 2 跳）传播 `35.71 ms` → `S27`（L5–L8）前向 `7.70 ms` → `S27→S29`（经中继 `S28` 同轨 2 跳）传播 `35.68 ms`；
  - `S29` 网关路由分发 `2.98 ms` → 并发扇出 2 个选中专家与 `S31` 残差 → `S31` 等齐合并等待 **`8.60 ms`**（对比 `rand_intra_cg` 的 `44.16 ms`，降低 `5.13×`）+ 合并计算 `0.42 ms` → 回发 `moe_ack`（网关总阻塞 `ack_wait_ms = 80.59 ms`）；
  - `S31`（L10–L12 + Head）前向 `4.99 ms` → `S31→S25` 经中继 `S32` 同轨 2 跳回传 `token` 帧 `35.66 ms`；
  - 整步热态 TPOT（Time Per Output Token，单 token 生成时延）实测 **`194.1–233.4 ms`**（均值 **`213.7 ms`**），而全部 102 次远程专家前向调用中无一次乱序错位或连接中断。

---

## 5. 常见疑问解答（FAQ）

1. **既然 `S29` 是通过 `TCP_NODELAY=1` 并发给 2 颗专家星和 `S31` 发帧，为什么 `S29` 还要等 `moe_ack` 回发，而不是发完直接算下一步？**
   在 `max_active > 1`（多请求流水线并发）时，如果网关不等待 `moe_ack` 就放行下一个请求的帧，不同请求或不同步的专家结果可能在动态变路由网络上乱序交错，导致 `S31` 积压多份未合并残差；`moe_ack` 以极小的控制开销换取了严格背压与清晰的逐层同步时间度量（`ack_wait_ms`）。
2. **在 `accept_residual()` 里，`output[0, rows] += y * weights[:, None]` 如果某一步 Prefill 里同一专家被多个 token 命中，会不会出现索引重复覆盖问题？**
   不会。Top-$K$ 路由对单个 token 选出的 $K$ 个专家互不相同，因此针对单个专家 `expert`，`indices` 列表中的 token 行号严格互异，不存在重复索引写入冲突；不同专家是在外层 `for` 循环中依次累加到 `output[0, rows]` 的，因此同一个 token 行的 Top-2 贡献会被准确相加。
3. **为什么 `S25` 请求 #1 的 `ttft_ms` 是 `75 秒`，而请求 #2 和 #3 的 `ttft_ms` 也有 `64.5–67.9 秒`？是不是网络太慢？**
   不是！查看 `responses.jsonl` 的 `queue_ms` 就一目了然：因为 `workload.yaml` 设了 `max_active: 1`（串行执行），请求 #1 的 75 秒冷启动（8 进程首次共享 GPU 编译 CUDA（Compute Unified Device Architecture，统一计算设备架构）算子）把请求 #2 和 #3 挡在了入口队列里，致使它们的 `queue_ms` 就占了 `63.9 s` 与 `67.4 s`；扣掉排队后，热态请求 #2 和 #3 的真实活跃 Prefill 仅 **`0.67 s` 和 `0.44 s`**（8 专家 `TinyMoE` 请求 #3 甚至低至 **`0.37 s`**）。
