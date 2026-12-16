# 单张共享 GPU 下多容器如何实现模型切分与并行推理

**文档生成日期**：2026-12-08 19时 ｜ **最后一次修改日期**：2026-12-08 19时

很多同学第一次接触本项目时都会产生一个直觉上的困惑：

> 既然所有卫星容器都跑在同一台电脑、同一张物理 GPU（Graphics Processing Unit，图形处理器）上，甚至磁盘上的模型权重也只有一份，那它是怎么做到“每个容器只运行模型的一部分”，并通过通信实现分布式协同推理的？只有一张 GPU，这到底算不算并行？

一句话回答：**“共用一张物理 GPU”不等于“共用同一个进程或同一份显存空间”。** 操作系统、Docker 容器以及 CUDA（Compute Unified Device Architecture，统一计算设备架构）驱动都会按**进程**隔离内存与显存。本项目在软件层面把 1 个大语言模型拆到 N 个独立容器的 N 个推理进程中，让每个进程只加载自己的权重片段、持有自己的 KV（Key-Value，键值）缓存，再通过 OpenSN 虚拟星间网络传递激活张量，从而在单张物理显卡上完整跑出分布式推理架构。

---

## 0. 先建立核心直觉：一栋楼里的 N 间上锁办公室

可以把它们的关系类比成一栋办公楼：

- **1 张物理 GPU** = 1 栋办公楼（大家最终都在这栋楼里占用物理算力和显存容量）；
- **N 个 Docker 容器** = 楼里 N 间互相隔离、各自上锁的办公室（每个容器有独立的进程空间、文件系统视图和虚拟网卡）；
- **只读挂载的模型目录 `/model`（或 `/checkpoint`）** = 楼下公共档案室里的 1 套完整图纸；
- **每个容器里的 `worker` 进程** = 办公室里的工程师，进楼后只按自己的工号去档案室**复印自己负责的那几页图纸**拿回办公室（载入自己进程独享的 CUDA 显存），不会把整套模型搬回屋里；
- **TCP（Transmission Control Protocol，传输控制协议）张量通信** = 办公室之间不允许私自翻墙递纸条，必须把计算结果打成包裹、写上收件 IP（Internet Protocol，网际协议）地址，通过楼里的虚拟走廊网络（受 Linux 流量控制延迟、带宽限制和动态路由约束）发给下一个工程师继续接力。

下面结合项目源码，分四个机制拆解具体实现。

---

## 1. 机制一：每个容器如何做到只加载、只运行模型的一部分？

实现“按容器切分”依靠的是**共享只读磁盘文件 + 按编号认领角色 + 按张量键名切片加载**，而不是把完整模型复制 N 份或全部加载后再裁剪。

### 1.1 磁盘只有一份权重，只读挂给所有容器

在部署阶段，[`deploy/opensn/instance_spec.py`](../satellite-inference-main/deploy/opensn/instance_spec.py) 会为所有卫星容器配置相同的模型只读绑定挂载：

- 普通本地模型目录挂载到容器内 `/model:ro`；
- Hugging Face 缓存快照挂载到 `/checkpoint:ro`。

同时所有容器都共享一个 `/state` 目录（对应宿主的 `runtime/runs/<run-id>/`），里面存放着本次实验冻结好的全局配置 `scenario.json`。所有容器都在 `gpu_mode: shared` 下拿到同一张 GPU（例如 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 环境下统一挂载 `/dev/dxg`，`CUDA_VISIBLE_DEVICES` 设为 `"0"`）。

### 1.2 启动时仅凭“卫星编号”区分身份

当容器启动后，[`satlab/orchestration/deployment.py`](../satellite-inference-main/satlab/orchestration/deployment.py) 会依次对 1 号到 N 号卫星容器执行 `docker exec`，启动同一个入口模块，但传入不同的卫星编号 `n`：

```bash
python -u -m satlab.inference.worker <n>
```

每个容器里的 [`Worker.__init__`](../satellite-inference-main/satlab/inference/worker.py) 拿到自己的编号 `self.node = n` 后，读取 `/state/scenario.json`，从而知道两件决定命运的事：

1. **自己的角色 `self.role`**：可能是普通流水线节点 `pipeline`、MoE（Mixture of Experts，混合专家）路由网关 `gateway`、合并节点 `join` 或专家节点 `expert`；
2. **自己的流水线序号 `self.rank`**：如果是非专家节点，从 `stage_order` 中查出自己排第几段；如果是专家节点，则 `rank` 为空，通过 `moe.experts.index(node)` 查出自己对应第几个专家。

### 1.3 不构造完整模型，按角色只实例化局部子模块

确定角色和序号后，`Worker` 调用 [`build_stage`](../satellite-inference-main/satlab/inference/stage.py) → [`load_stage`](../satellite-inference-main/satlab/models/registry.py)，**根本不会调用通用模型加载器把整个大模型实例化出来**，而是直接构造对应的局部模块：

- **稠密模型七星流水线（[`QwenStage`](../satellite-inference-main/satlab/models/adapters/qwen3.py)）**：
  - 按 `layers` 数组算出自己负责的层区间 `self.indices`（例如七星各分 4 层，S2 只负责第 4–7 层）；
  - 只实例化这几层解码器 `Qwen3DecoderLayer`；
  - 只有 `rank == 1`（首星 S1）才实例化词嵌入层 `embedding`，只有末星（S7）才实例化最终归一化层 `norm` 和输出词表头 `lm_head`。
- **九星单层 MoE 专家并行（[`qwen3_moe.py`](../satellite-inference-main/satlab/models/adapters/qwen3_moe.py)）**：
  - `pipeline` 角色（S1、S2、S8、S9）：实例化 `Qwen3MoeStage`，只加载各自那几层完整解码器；
  - `gateway` 角色（S3）：实例化 `Qwen3MoeRouterStage`，**只加载第 14 层的自注意力、两个层归一化层和门控路由器 `gate`**，根本不实例化 3 个专家的 FFN（Feed-Forward Network，前馈网络）；
  - `expert` 角色（S4、S5、S6）：实例化 `Qwen3MoeExpertStage`，**只加载第 14 层对应的 1 个专家子网络 `Qwen3MoeMLP`**，连自注意力、位置编码和 KV 缓存都没有；
  - `join` 角色（S7）：实例化 `Qwen3MoeJoinStage`，负责接收残差和专家结果合并后，再加载并执行第 15–19 层。

### 1.4 按键名精准读取张量，装入各自独立的 CUDA 显存

模块骨架搭好后，[`Weights.load()`](../satellite-inference-main/satlab/models/loader.py) 利用 `safetensors` 的 `safe_open` 接口按前缀拼接出权重键名（例如 S4 只请求 `model.layers.13.mlp.experts.0.*`），**直接从只读文件中跳读需要的几个张量**，然后执行：

```python
archive.get_tensor(key).to(device="cuda", dtype=dtype)
```

把张量送进当前容器进程自己的 GPU 显存中。

> **为什么 9 个容器在 8 GB 显卡上合占约 6.5 GB，而不是 9 × 2.25 GB？**
>
> 因为每个容器只加载了总权重（约 2.25 GB，BF16（Brain Floating Point 16，脑浮点 16 位）精度）中的**互不重叠的一小块**，9 个容器的权重加起来依然只有约 2.25 GB（没有重复加载）。多出来的约 4.25 GB 主要来自：9 个独立进程各自建立的 CUDA 运行时上下文开销（单进程约数百 MB）、PyTorch 显存缓存分配器预留以及各节点持有的 KV 缓存。

---

## 2. 机制二：都在同一张 GPU 上，容器之间如何通过通信接力？

既然所有进程都在同一张物理 GPU 上，为什么不直接通过 GPU 进程间内存共享传指针，而要绕道网络？原因有两点：

1. **隔离边界**：不同 Docker 容器处于不同的进程命名空间和 PID（Process Identifier，进程标识符）命名空间，操作系统和 CUDA 驱动默认禁止跨进程直接访问彼此的显存地址；
2. **研究目的**：本项目的核心目的正是测量**星间链路延迟、带宽限制与断链重路由**如何影响推理时延，激活张量必须真正经过虚拟星间网络才能受 Linux 流量控制规则的作用。

### 2.1 单次跨容器张量传输的四步全链路

每当一颗卫星完成本阶段的前向计算，激活张量（或路由结果）会按以下路径送达下一颗卫星：

1. **显存 → CPU（Central Processing Unit，中央处理器）主存字节流**：
   在 [`qwen3.py`](../satellite-inference-main/satlab/models/adapters/qwen3.py)（或 [`qwen3_moe.py`](../satellite-inference-main/satlab/models/adapters/qwen3_moe.py)、[`worker.py`](../satellite-inference-main/satlab/inference/worker.py)）中，计算输出的 GPU 张量通过以下链式调用无损转为字节串（不经过浮点格式化，直接按底层内存字节导出）：
   ```python
   x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
   ```
2. **应用层分帧与 TCP 发送**：
   [`satlab/inference/transport.py`](../satellite-inference-main/satlab/inference/transport.py) 监听容器虚拟端口 `43106`（建立连接时关闭 Nagle 算法，启用 `TCP_NODELAY` 降低小包延迟）。每次发送都会打包成定长头+变长载荷格式（使用 JSON（JavaScript Object Notation，JavaScript 对象表示法）与 UTF-8（8-bit Unicode Transformation Format，8 位统一码转换格式）编码元信息）：
   ```text
   [ 4 字节 JSON 头长度 ] [ 4 字节二进制载荷长度 ] [ UTF-8 JSON 元信息头 ] [ 张量原始字节 ]
   ```
   元信息头里写明了帧类型 `kind`（例如 `step`、`moe_dispatch`、`moe_residual`、`moe_result`、`moe_ack`、`token`、`release`）、请求编号 `id`、序列位置 `pos` 和 token 数量 `n` 等。
3. **穿过 OpenSN 虚拟星间网络**：
   [`Worker.connect_pair()`](../satellite-inference-main/satlab/inference/worker.py) 在连接下游时绑定本地环回地址 `10.251.0.<源卫星编号>`，连接目的地址 `10.251.0.<目的卫星编号>`。数据包进入内核后，按 [`routing_policy.py`](../satellite-inference-main/satlab/simulation/routing_policy.py) 写入的 `/32` 静态转发表，经由 OpenSN 创建的一跳或多跳 `10.250.x.y/30` 点对点虚拟网卡（`veth` 对）转发——途中每一跳都会真实经过 Linux `tc`（Traffic Control，流量控制）的 `netem` 传播时延与 `tbf`（Token Bucket Filter，令牌桶过滤器）带宽限速。
4. **CPU 主存字节流 → 接收方进程 CUDA 显存**：
   目标容器通过 `asyncio` 异步网络协程收到完整一帧后，把二进制载荷还原为张量并拷回**接收方进程自己的 GPU 显存**中继续下一层计算：
   ```python
   torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(...).to("cuda")
   ```

### 2.2 KV 缓存留在原地，不随激活张量跨网搬运

每个请求在自回归推理期间产生的 KV 缓存（`transformers.DynamicCache`）**按请求 ID 保存在执行对应注意力层的容器进程显存字典 `self.cache[rid]` 中**。

- 每次 decode（解码）步只传当前 1 个新 token 的隐藏状态激活值（对 1024 维 BF16 而言仅约 2 KB），不需要把庞大的历史 KV 缓存传来传去；
- 请求达到最大生成长度或产生结束符（EOS，End Of Sequence）时，S1 的 [`Scheduler`](../satellite-inference-main/satlab/inference/scheduler.py) 向后发送 `release` 控制帧，沿流水线及 MoE 网关→专家/合并节点逐个从内存字典中弹出并释放对应请求的 KV 缓存。

---

## 3. 机制三：流水线并行与 MoE 专家并行的端到端接力流程

所有容器之间都跑着一套基于事件循环的异步状态机，具体数据流分为两种模式：

### 3.1 纯流水线并行（以七星 Qwen3-0.6B 为例）

```text
客户端 ──(submit.sock)──▶ S1(Scheduler + L1-4)
                            │  TCP: step (激活张量)
                            ▼
                          S2(L5-8) ──▶ ... ──▶ S7(L25-28 + norm + lm_head)
                            ▲                         │
                            └──── TCP: token (4B/JSON)┘
```

1. 入口星 S1 独有 `submit.sock` 套接字和 [`Scheduler`](../satellite-inference-main/satlab/inference/scheduler.py)，负责接收用户请求、按 `max_active` 准入排队、用分词器把提示词转为 token ID，完成第 1–4 层的 prefill（预填充）；
2. 隐藏状态张量逐跳流过 S2→…→S7，S7 通过 `lm_head` 贪心选出下一个 token ID，封装成极小的 `token` 控制帧沿 `S7 → S1` 传回入口星；
3. S1 收到 `token` 帧后记录生成时间戳（用于统计 TTFT（Time To First Token，首 token 延迟）与 TPOT（Time Per Output Token，单 token 生成时延）），若未结束则把该新 token 喂回本地 `self.process`，启动下一轮长度为 1 的 decode 接力。

### 3.2 单层 MoE 专家并行（以九星 Qwen3Moe 为例）

在九星方案中，S1→S2→S3 和 S7→S8→S9→S1 依然走流水线，中间第 14 层展开成“网关扇出 + 专家并发 + 合并汇聚”：

```text
                ┌─(moe_dispatch: z[选定行])─▶ S4(E0) ─┐
                │                                     │(moe_result: y0)
S2 ─(step)─▶ S3(Gateway: L14 Attn+Router) ─(E1)─▶ S5 ─┼─▶ S7(Join: 合并 + L15-19) ─▶ S8 ─▶ S9
                │                                     │(moe_result: y2)
                ├─(moe_dispatch: z[选定行])─▶ S6(E2) ─┘       │
                │                                             │
                └────(moe_residual: 残差 h + 路由分组权重)─────┤
                ▲                                             │
                └──────────────────(moe_ack)──────────────────┘
```

关键协同细节（见 [`worker.py`](../satellite-inference-main/satlab/inference/worker.py)）：

1. **S3 并发扇出**：`process_gateway` 算完第 14 层自注意力与门控路由后，用 `asyncio.gather(*sends)` 同时向被激活的专家（`moe_dispatch`）和合并星 S7（`moe_residual`）发包；在 top-1 路由下，decode 阶段每次只激活 1 颗专家星，prefill 阶段可能同时激活最多 3 颗专家星；
2. **乱序到达与汇聚屏障**：因为不同专家到 S7 的路径延迟不同，`moe_result` 可能比 `moe_residual` 先到 S7。为此 S7 维护了 `self.results` 暂存区和 `self.pending` 屏障字典，无论谁先到达都能对上 `(request_id, pos)`，等齐本步所有被路由专家的结果后，执行 `out = h + Σ w·y`；
3. **回发 `moe_ack` 防止状态竞态**：S7 合并完后立即给 S3 回发 `moe_ack`。S3 收到确认后才返回，确保同一请求不会因为上一步未合并完就推进到错乱状态，同时为观测指标提供精确的 `ack_wait_ms` 与 `wait_ms`。

---

## 4. 机制四：灵魂拷问——只有一张 GPU，这到底算不算“并行”？

把这件事拆成**软件/系统层**和**物理硬件层**来看，答案就非常清晰了：

| 层面 | 实际情况 | 解释 |
| --- | --- | --- |
| **软件与分布式系统层** | **货真价实的分布式并行推理** | 多容器进程隔离、模型按层/按专家切片、各自独立管理 KV 缓存、基于真实网络协议栈和 `tc` 流量控制的路由转发、多请求并发流水线（`max_active > 1`）以及 MoE 扇出汇聚协议全部真实执行。这套代码不改一行推理逻辑，就能直接部署到多张 GPU 或多台物理主机上。 |
| **物理 GPU 硬件层** | **单卡共享调度，而非多卡算力叠加** | 本机单张消费级 GeForce RTX 5060 在 WSL 2 下使用 `gpu_mode: shared`（且不支持 MIG（Multi-Instance GPU，多实例图形处理器）和 MPS（Multi-Process Service，多进程服务））。多个容器提交的 CUDA 计算核最终会汇入同一张物理显卡的调度队列，由显卡驱动在它们之间分时切换或共享执行。 |

### 4.1 它会不会比单进程跑完整模型更快？

**单请求纯计算不会更快，反而会因为分布式开销变慢。**

把 1 个本来能放进单卡的模型硬拆到 7 个或 9 个容器中，额外引入了三类开销：

1. 跨容器传递激活张量时 `GPU → CPU → 网络 → CPU → GPU` 的内存拷贝与序列化开销；
2. 虚拟星间链路人为施加的 `tc netem` 传播时延与 `tbf` 带宽限制；
3. 单卡上多进程切换 CUDA 上下文的调度开销（以及冷启动阶段多进程各自初始化 CUDA 导致的首批延迟大幅上升）。

但它在两个方面仍然存在真实的并发重叠：

- **计算与网络传输的重叠**：当请求 A 的激活张量正在网络链路上“飞行”时（受 `netem` 延迟阻塞），其他卫星容器可以并发处理请求 B 的前向计算（当 `max_active >= 2` 时，流水线里同时有多个请求在接力）；
- **单层多专家任务的解耦**：prefill 阶段多个不同 token 路由到不同专家星后，各专家容器各自异步推进计算与回传，互不阻塞通信调度。

### 4.2 既然单卡不会变快，为什么还要这样做？

因为本项目的定位是**低成本单机可复现的卫星协同推理仿真平台**：

1. **实验可复现且贴近真实系统**：不需要先采购十几台服务器或十几张显卡，就能在一台带单张消费级 GPU 的电脑上，用真实的 PyTorch 推理算子、真实的 Linux 网络协议栈与流量整形工具，测出拓扑切变、不同模型切分方案、路由策略和专家负载均衡对端到端延迟（TTFT / TPOT）的真实影响；
2. **架构平滑外推**：因为运行时已经按独立容器与 IP 网络通信彻底解耦，后续如果迁移到多卡服务器或多节点集群，只需修改主机配置里的 `gpus` 与跨机网络映射，不需要重写推理调度与通信框架。

---

## 5. 源码对照索引

| 模块 / 文件 | 职责 |
| --- | --- |
| [`deploy/opensn/instance_spec.py`](../satellite-inference-main/deploy/opensn/instance_spec.py) | 给每个容器注入 `/model:ro`、`/state` 共享挂载及 GPU 设备配置 |
| [`satlab/orchestration/deployment.py`](../satellite-inference-main/satlab/orchestration/deployment.py) | 按卫星编号 `1..N` 在各容器内启动 `satlab.inference.worker` 进程 |
| [`satlab/inference/worker.py`](../satellite-inference-main/satlab/inference/worker.py) | 读取 `scenario.json` 认领角色、建立星间 TCP 连接、执行流水线与 MoE 收发循环 |
| [`satlab/inference/stage.py`](../satellite-inference-main/satlab/inference/stage.py) | 根据模型元数据与节点角色分发阶段构造器 |
| [`satlab/models/registry.py`](../satellite-inference-main/satlab/models/registry.py) | 映射 `qwen3` 与 `qwen3_moe` 各角色阶段类 |
| [`satlab/models/adapters/qwen3.py`](../satellite-inference-main/satlab/models/adapters/qwen3.py) | 稠密层切分阶段、局部 KV 缓存管理以及张量↔字节转换 |
| [`satlab/models/adapters/qwen3_moe.py`](../satellite-inference-main/satlab/models/adapters/qwen3_moe.py) | MoE 普通段、网关段 `Qwen3MoeRouterStage`、专家段 `Qwen3MoeExpertStage`、合并段 `Qwen3MoeJoinStage` |
| [`satlab/models/loader.py`](../satellite-inference-main/satlab/models/loader.py) | 使用 `safetensors.safe_open` 按键名跳读局部权重并载入当前进程 CUDA 显存 |
| [`satlab/inference/transport.py`](../satellite-inference-main/satlab/inference/transport.py) | 端口 `43106` 上的 `[头长][载荷长][JSON][字节]` 异步 TCP 分帧收发 |
| [`satlab/inference/scheduler.py`](../satellite-inference-main/satlab/inference/scheduler.py) | 入口星 S1 的请求排队、分词、prefill/decode 闭环调度与 `release` 广播 |
