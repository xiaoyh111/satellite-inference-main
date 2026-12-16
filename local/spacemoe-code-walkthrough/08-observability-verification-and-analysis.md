# 模块八：结构化事件日志、延迟指标统计、离线六维审计与逐 token 等价校验

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

本模块是 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）实验链路的**质量守门员与数据分析引擎**，分“在线记录”和“离线验证”两个阶段运作：

1. **运行期在线写盘**：推理进行时，模块六中的每个活跃卫星工作进程调用 [`events.py:stage_event()`](../../satellite-inference-main/satlab/observability/events.py#L14-L17) 并发追加事件至 `inference-events.jsonl` 与 `logs/S<n>.jsonl`；模块七的 `deployment.submit()` 收到每个请求结果后调用 [`metrics.py:record_responses()`](../../satellite-inference-main/satlab/observability/metrics.py#L14-L27) 实时写入 `responses.jsonl` 与 `metrics.json`；
2. **运行后离线审计与深度分析**：
   - `./satctl verify <run-dir>` → [`verify.py:verify()`](../../satellite-inference-main/satlab/observability/verify.py#L12-L182)：完全离线、无需容器运行、无需 GPU（Graphics Processing Unit，图形处理器），对归档目录执行 **6 个维度的刚性交叉核验**；
   - `python tools/analyze_moe_run.py <run-dir>`：快速统计单次运行的专家调用次数、解码阶段 `ack_wait_ms` 与 `combine wait_ms` 均值/中位数以及网关—合并星直连情况；
   - `python tests/moe/check_end_to_end_tokens.py <run-dir>`：单进程加载完整参考模型，逐 token 比对分布式生成的每一个 token ID 是否 100% 一致。

- **上游输入**：`runtime/runs/<run-id>/` 目录下的全部冻结输入与运行时产出文件（`partition-plan.json`、`resource-map.json`、`scenario.json`、`workload.jsonl`、`responses.jsonl`、`metrics.json`、`inference-events.jsonl`、`network-events.jsonl`、`topology-trace.jsonl`）。
- **下游输出**：通过/失败的强断言审计摘要 JSON（JavaScript Object Notation，JavaScript 对象表示法）、延迟统计报表、以及逐 token 匹配证明。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **多容器并发写同一日志文件的零行交错**：8–11 个活跃容器同时通过只读/读写挂载的 `/state` 目录往同一个 `inference-events.jsonl` 写事件。借助 POSIX 文件排他锁 `fcntl.flock(..., LOCK_EX)`，保证每条 JSONL（JSON Lines，行分隔 JSON 格式）记录原子落盘，绝不出现半行截断或两行拼在一起。
2. **精确统一的时间口径**：从入口接收请求到末段回传每个 token，全部采用同一宿主机 Linux 内核单调时钟 `time.monotonic_ns()`（跨 Docker 容器共享同一个宿主机内核单调时钟源！），因此可以把不同容器日志中的时间戳直接相减，精确计算跨星单跳微秒延迟！
3. **防止“假成功”的六维离线闭环核验**：确保没有任何中继容器偷偷拉起模型进程、没有一颗活跃卫星加载错层或错专家、没有一次 `cgroup`（Control Group，控制组）限额未生效、没有任何路由快照漏下发、Top-2 路由的专家 token 总量严格守恒。
4. **验证分布式执行的绝对数学正确性**：证明把 12 层或 10 层 `Mixtral` 拆散到 8–11 颗卫星并经由 40 颗中继星跨动态网络转发后，贪心解码产出的每一个 token ID 与单进程本地全模型**分毫不差**。

### 2.2 明确不做什么

- `verify.py` 刻意不连接 Docker、不访问 GPU，确保任何历史实验目录哪怕在数月后拷贝到另一台纯 CPU（Central Processing Unit，中央处理器）机器上依然可以独立复验；
- `check_end_to_end_tokens.py` 验证“分布式执行与本地同权重执行数值等价”，不评价第三方小模型回答内容的自然语言事实质量。

---

## 3. 源码级实现详解

### 3.1 并发安全事件流与证据包：[`satlab/observability/events.py`](../../satellite-inference-main/satlab/observability/events.py#L1-L75)

- **`append_event(path, record)`（L7–L11）**：以追加模式打开文件 → `fcntl.flock(stream, fcntl.LOCK_EX)` 加排他锁 → 写入单行 JSON + `\n` → 立即 `flush()` 后随 `with` 退出释放锁；
- **`stage_event(state, node, event, **fields)`（L14–L17）**：自动打上 `ns = monotonic_ns()` 与 `node` 字段，双写一份到全局合并流 `inference-events.jsonl` 与逐星隔离流 `logs/S<node>.jsonl`；
- **`collect(controller, results)`（L20–L75）**：供 `./satctl evidence` 调用，跳过 `relay` 角色（仅将其编号记录到 `report["relays"]`），聚合全部活跃卫星的 `ready`、前向/路由/合并/专家事件、`status()` 实时内核 `tc`（Traffic Control，流量控制）状态与 `nvidia-smi` 显存快照，输出完整 `evidence.json`。

### 3.2 延迟口径定义与原子聚合：[`satlab/observability/metrics.py`](../../satellite-inference-main/satlab/observability/metrics.py#L1-L27)

- **`latency(accepted, admitted, tokens)`（L8–L11）**：
  - `queue_ms = (admitted - accepted) / 1e6`（入口排队等待时长）；
  - `ttft_ms = (tokens[0] - accepted) / 1e6`（TTFT（Time To First Token，首 token 延迟）= 排队 + 首步 Prefill + 首个 token 沿环回传入口）；
  - `token_intervals_ms = [(b - a) / 1e6 for a, b in zip(tokens, tokens[1:])]`（相邻 token 到达入口的间隔列表）；
  - `tpot_ms = mean(gaps) if gaps else None`（TPOT（Time Per Output Token，单 token 生成时延），等价于 `(tokens[-1] - tokens[0]) / (len(tokens) - 1) / 1e6`；仅生成 1 个 token 时置 `null`）。
- **`record_responses(state, rows)`（L14–L27）**：在 `metrics.lock` 排他锁保护下追加写入 `responses.jsonl`，重新读取全量请求计算算术均值 `mean_ttft_ms` 与 `mean_request_tpot_ms`，再通过临时文件 `metrics.json.tmp` 原子 `replace()` 更新 `metrics.json`。

### 3.3 六维离线闭环审计：[`satlab/observability/verify.py`](../../satellite-inference-main/satlab/observability/verify.py#L12-L182)

`verify(directory)` 逐一检查 6 大不变量，任一项违背即抛出带具体原因的 `ValueError`：

1. **负载与响应完整性核验（L25–L28, L119–L132）**：
   - `workload.jsonl` 与 `responses.jsonl` 的提示词多重集完全相等，无重复 `request_id`，`metrics.json["requests"] == len(responses)`；
   - 核对单调时钟顺序 `accepted_ns <= admitted_ns <= token_ns[0] <= ... <= token_ns[-1]`，并用 `math.isclose()` 重算验算每条请求的 `ttft_ms` 与 `tpot_ms`。
2. **零显存中继静默核验与活跃角色/层位核验（L64–L77）**：
   - **中继静默断言（L64）**：`check(not (relay_nodes & set(ready)), "relay satellite unexpectedly started a model worker")`——只要 40 颗中继星中有任意 1 颗错误拉起了推理进程，立刻拦截！
   - 逐一核对每颗 `pipeline`/`gateway`/`join` 星的 `ready.layers == range(begin, end)` 与 `ready.role` 完全吻合计划；
   - 逐一核对每颗 `expert` 星的 `role == "expert"`、`layer`、`expert` 索引、`gateway`、`join` 与 `partition-plan.json` 毫厘不差；同时一旦日志中出现任何 `peer_failure` 立即判失败（L61–L62）。
3. **容器内核 `cgroup v2` 异构限额核验（L79–L112）**：
   - 对比 `resource-map.json` 计划配额与各活跃星容器内部上报的 `ready.resources`：`memory_max_bytes`、`cpu_period_us`、`cpu_threads`、`cpuset_effective`（含 `auto` 核数与显式核集）；
   - **兼容 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 `systemd` 驱动的 1% 向上取整（L90–L97）**：由于 Docker 在 `systemd` 驱动下会把 `CpuQuota/CpuPeriod` 转为向上取整的 1% 百分比（例如 `5001/5000` 在内核写为 `5050/5000`），核验采用严格区间 `[min_quota, min_quota + ceil(period/100)]`，既兼容 `systemd` 取整又能精准拦截配额错配。
4. **流水线前向、路由与合并步数精确守恒（L133–L146）**：
   - 对每条生成 $T$ 个 token 的请求，每颗普通 `pipeline` 星与 `join` 星必须恰好有 $T$ 次 `forward`，`gateway` 星必须恰好有 $T$ 次 `moe_route`，`join` 星必须恰好有 $T$ 次 `moe_combine`。
5. **Top-$K$ 专家路由 token 守恒（L49–L55, L147–L156）**：
   - 网关每次 `moe_route` 路由出去的各专家 token 计数之和必须严格等于 `n * top_k`（例如 42 token Prefill 在 Top-2 下必为 `84`，1 token Decode 必为 `2`）；
   - 对每条请求，全部专家星 `expert_forward` 累计处理的 token 总数必须严格等于 `(prompt_tokens + gen_tokens - 1) * top_k`，且**每颗专家星实际执行的 token 数与网关分派给它的计数逐星精确相等**！
6. **动态拓扑轨迹逐帧核验（L158–L169）**：
   - 确认 `network-events.jsonl` 中每一条 `link_parameters` 都是 `effective == True`（内核真实生效）；
   - 用 `zip_longest` 将 `network-events.jsonl` 中的全部 `routes` 事件与冻结的 `topology-trace.jsonl` 逐帧比对，要求快照总数一致（48 星 `180 s` 为精确 `37` 帧）且每一帧生效的边集合、微秒延时和双向带宽 100% 吻合。

### 3.4 专项分析与逐 token 等价脚本：[`analyze_moe_run.py`](../../satellite-inference-main/tools/analyze_moe_run.py) & [`check_end_to_end_tokens.py`](../../satellite-inference-main/tests/moe/check_end_to_end_tokens.py)

1. **[`tools/analyze_moe_run.py`](../../satellite-inference-main/tools/analyze_moe_run.py#L1-L76)**：
   - 从 `partition-plan.json` 自动读出当前策略的动态 `gateway` 和 `join` 编号（兼容不同策略每轮换不同网关星）；
   - 专门按 `pos > 0` 过滤出纯 Decode 步骤，分别计算 `decode ack_wait_ms` 与 `decode combine wait_ms` 的**均值与中位数**（排除首步冷启动 Prefill 数秒级异常值干扰，直击真实稳态网络同步代价）；
   - 打印各专家调用次数、token 总数以及首尾快照的活跃边数与 `GW-JN` 直连状态。
2. **[`tests/moe/check_end_to_end_tokens.py`](../../satellite-inference-main/tests/moe/check_end_to_end_tokens.py#L32-L70)**：
   - 从 `<run-dir>/scenario.json` 自动读取 `model_path`、`dtype`、`max_context`，调用 `adapter_type(meta)` 自动识别 `mixtral` 或 `qwen3_moe`；
   - 以单进程全层模式 `load_stage(kind, "pipeline", 1, 1, {"layers": [num_layers], ...}, root)` 加载整模型，用完全相同的 `encode_user_prompt()` 与贪心循环逐个重跑 `responses.jsonl` 中所有提示词，要求输出 `token_ids` 列表与分布式结果逐元素 `==` 相等。

---

## 4. 实际运行效果与真实产物样例

1. **48 星 `TinyMixtral` 归档执行 `./satctl verify runtime/runs/20261215T092826Z-48s-edb85e62` 真实输出**：
   ```json
   {
     "run": "20261215T092826Z-48s-edb85e62",
     "satellites": 48,
     "experts": 4,
     "requests": 3,
     "tokens": 48,
     "forward_events": 144,
     "moe_routes": 48,
     "moe_combines": 48,
     "expert_forward_events": 102,
     "route_snapshots": 37,
     "active_satellites": 8,
     "relay_satellites": 40
   }
   ```
   验算逻辑一目了然：`3 个请求 × 16 token = 48 token`；3 个非网关阶段（`S25, S27, S31`）× `48 = 144` 次 `forward_events`；网关 `S29` 恰好 `48` 次 `moe_routes`；合并星 `S31` 恰好 `48` 次 `moe_combines`；`3 次 Prefill × 4 专家 + 45 次 Decode × 2 专家 = 12 + 90 = 102` 次 `expert_forward_events`！
2. **逐 token 数值等价实测**：
   - 48 星 `TinyMixtral`（`20261215T092826Z-48s-edb85e62`）：`OK: 3 prompt(s) match token-for-token (mixtral)`；
   - 48 星 8 专家 `TinyMoE`（`20261215T094240Z-48s-22a01509`）：`OK: 3 prompt(s) match token-for-token (mixtral)`；
   - 历史 7 星稠密（`20261130T022052Z-7s-c597c0f1`）与 9 星 MoE（Mixture of Experts，混合专家）归档均零改动通过 `verify`。

---

## 5. 常见疑问解答（FAQ）

1. **为什么跨 Docker 容器可以直接拿 `S25` 的 `ns` 去减 `S31` 的 `ns` 算传输耗时？不用担心容器间时钟不同步吗？**
   不会！Docker 容器共享宿主机的同一个 Linux 内核，所有容器内调用 `time.monotonic_ns()` 读的都是同一块宿主机硬件单调时钟计数器，时钟偏差为 **0 纳秒**。
2. **为什么 3 个请求共 48 个 token，而 `expert_forward_events` 在 4 专家模型上是 `102`，在 8 专家模型上是 `114`？**
   因为每个请求的第 1 步是长序列 Prefill（41–49 个 token 同时进来，几乎所有专家都会被至少 1 个 token 命中：4 专家模型 `3 × 4 = 12` 次调用，8 专家模型 `3 × 8 = 24` 次调用），随后 15 步单 token Decode 每步按 Top-2 精准只触发 `2` 颗专家星（`3 × 15 × 2 = 90` 次调用）。合计：`12 + 90 = 102`、`24 + 90 = 114`，精确到每一次调用！
3. **如果运行中某颗活跃星的 `memory.max` 或 `cpu.max` 没有真正生效，怎么发现？**
   `verify.py` 会直接把容器内部读出的 `/sys/fs/cgroup/memory.max` 和 `/sys/fs/cgroup/cpu.max` 与 `resource-map.json` 逐星比对，哪怕差一个字节都会直接报错终止（见 `tests/resources/check_hetero_limits.py` 中的篡改拦截测试）。
