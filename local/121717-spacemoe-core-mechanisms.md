# SpaceMoE 核心工程机制深度解析

**文档生成日期**：2026-12-17 17时 ｜ **最后一次修改日期**：2026-12-17 17时

本文档面向组会答辩与底层原理复盘，结合仓库实际源码，系统拆解 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）实验落地过程中的四项核心机制：
1. 千星离线“四维参数扫描”的物理含义与学术对照价值；
2. 环网 `release` 无限释放消息风暴的源码根因、危害与修复；
3. 独立计算容器的显存/内存占用机理、路线 4 单进程为何双双暴降，以及修改前后容器调用 GPU（Graphics Processing Unit，图形处理器）的完整机制对比；
4. 动态网络刷新从 `serial` 串行改造为 `concurrent` 并发的底层实现路径。

---

## 一、千星离线“四维参数扫描”的含义与研究价值

### 1.1 什么是四维参数扫描？

四维参数扫描本质上是**控制变量法敏感性分析**：以 SpaceMoE 原论文默认千星配置（`1056` 星 `33×32`、轨道高度 `550 km`、32 层 8 专家 Top-2、空间天气链路存活率 `95%`、激光视距角速率门限 `0.12 deg/s`）为基准，**每次仅改变 1 个空间网络物理参数**，在多时隙动态拓扑上比较 `SpaceMoE` 与三组消融基线（`RandIntra-CG`（Central Gateway，中心网关）、`RandIntra`、`RandPlace`）的单 token 端到端时延曲线（直接对应原论文 Figure 7(a)–(d)）：

| 扫描维度 | 参数取值范围 | 物理含义与检验目标 | 核心结论 |
| --- | --- | --- | --- |
| **1. 轨道高度** | `550 / 2000 / 6000 / 12000 km` | 轨道越高，星间弦长越长、光速传播时延越大，检验算法在高传播延迟场景下的收益是否放大 | 高度升至 `12000 km` 时，`RandPlace` 恶化至 `13.415 s`，`SpaceMoE` 仅 `2.645 s`，加速比从 `3.66×` 扩大至 **`5.07×`** |
| **2. 星座规模** | `288 / 544 / 1056 / 2080` 星 | 星座越大，全网拓扑直径越长，检验算法在大规模网络下的扩展性 | `2080` 星时随机放置恶化至 `7.229 s`，`SpaceMoE` 依托更密集局部候选池反而降至 **`1.337 s`**（加速达 **`5.41×`**） |
| **3. 空间天气存活率** | `75% / 85% / 95% / 100%` | 模拟太阳活动等引起的星间链路随机故障率，检验算法在恶劣断链下的鲁棒性 | 即使存活率降至 `75%`，`SpaceMoE` 仍以 `2.543 s` 领先 `RandPlace` 的 `7.071 s`（加速 **`2.78×`**） |
| **4. 激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率门限** | `0.04 / 0.08 / 0.12 / 0.16 deg/s` | 模拟星载激光终端的跟瞄极限，门限越严极区越易失锁断链 | `0.04 deg/s` 低于几乎所有邻轨最小角速率，全网邻轨断光导致四策略退化一致；其余门限全部保持严格单调序（`3.40×–3.73×`） |

### 1.2 它为什么具有不可替代的学术对照价值？

单机真实容器实验受限于宿主机与容器控制面规模，实测范围为 `48–140` 星、固定 `550 km` 轨道与默认环境参数。四维参数扫描依托 [`tools/eval_spacemoe_constellation.py`](../satellite-inference-main/tools/eval_spacemoe_constellation.py) 补齐了两项关键证据：
1. **算法复现一致性验证**：在原论文同规模（`1056` 星）下确认我们的求解器、DP（Dynamic Programming，动态规划）代理时延（误差仅 `1.4%`）和趋势规律与论文完全吻合；
2. **外推边界验证**：回答“当星座继续扩大到千星级别或轨道/空间天气变化时，真机上观察到的加速趋势是否仍然成立”。

---

## 二、环网 `release` 无限释放消息风暴：成因、影响与修复

对应源码位于 [`satlab/inference/worker.py`](../satellite-inference-main/satlab/inference/worker.py)（修复提交 `4d420ca`）。

### 2.1 为什么之前会存在这个问题？

1. **流水线主干是首尾相连的逻辑闭环**：
   在 `Worker.serve()` 中，每个主干阶段的下游连接由 `nxt = self.order[self.rank % self.count]` 确定。因此**最后一段卫星（`rank == count`）的下游 `self.outgoing` 指向的是入口首星（`rank == 1`）**——推理期间该连接用于把生成的 `token` 编号回传给入口星。
2. **正常缓存释放终止条件**：
   请求结束时，入口首星向后发送 `release` 控制帧，沿流水线逐级清理该请求的 KV（Key-Value，键值）缓存；当 `release` 抵达末级阶段（`rank == count`）并完成自身清理后，**必须停止转发**。
3. **为何 9 星未暴露、48 星才触发风暴？**
   - 在早期 9 星 MoE（Mixture of Experts，混合专家）拓扑中，合并星 `join`（S7）之后还有 S8、S9 两段普通 `pipeline` 卫星，`join` 并非末级；而普通 `pipeline` 分支原本已写了终止判断 `if self.rank < self.count: await self.send(h)`，所以 `release` 到 S9 即安全终止。
   - 演进到 48 星实验（例如 `layers: [4, 4, 1, 3]` 或 `[4, 1, 5]`）后，**`join` 合并星本身就是最后一段（`rank == count`）**。旧版 `release_join()` 漏写了 `if self.rank < self.count:`，无条件执行 `await self.send(h)`，导致如下无限回环：

```text
入口首星(rank=1) ──release──▶ 中间段 ──▶ gateway ──┬──▶ 全部专家星(各自记录 release)
       ▲                                            └──▶ 末级 join(rank=count)
       │                                                       │
       └────────────── 旧版漏判 rank < count，无条件回发 ────────┘
                      （就此无限绕圈，直至实验强制停止容器）
```

### 2.2 会带来什么影响？

1. **磁盘 I/O（Input/Output，输入输出）与文件锁竞争爆炸**：旧归档仅 3 条短请求就在几十秒内刷出 **`11,410 ～ 21,573` 条**冗余 `release` 事件；每条事件写入共享 `inference-events.jsonl` 时都需通过 `fcntl.flock` 获取排他文件锁并落盘，造成严重磁盘与锁竞争；
2. **额外污染虚拟星间网络与 CPU（Central Processing Unit，中央处理器）**：每绕一圈控制帧都真实穿过容器 TCP（Transmission Control Protocol，传输控制协议）连接与 Linux `tc`（Traffic Control，流量控制）队列，且 `gateway` 每绕一圈都会再次向所有专家星扇出广播，白白挤占事件循环与容器 CPU；
3. **长跑批量实验风险**：若不修复，进入 8 基准数据集 `65` 条请求、持续十余分钟的实验后，65 路死循环风暴叠加会迅速膨胀日志并拖垮系统。

### 2.3 修复与验证

在 `release_join()`（及 `release_gateway()`）中补齐与普通流水线一致的终止判断 `if self.rank < self.count:` 后，末级阶段清理自身状态即终止转发。2 请求探测实验验证：12 活跃星与 20 活跃星的总 `release` 事件分别精确收敛为 **`24` 条**与 **`40` 条**（每星每请求精确 1 次）。

---

## 三、计算容器显存/内存占用机理、单进程暴降原因与 GPU 调用机制对比

延伸参考早期单卡共享原理笔记：[120819-shared-gpu-distributed-inference.md](120819-shared-gpu-distributed-inference.md)。

### 3.1 独立 PyTorch 计算容器为何存在“固定显存占用”？

GPU 驱动与 CUDA（Compute Unified Device Architecture，统一计算设备架构）对显存空间和执行环境的隔离粒度是**操作系统进程**，而非模型权重体积。每个独立容器启动 `python -m satlab.inference.worker` 并首次将张量迁入 GPU 时，哪怕该卫星只承载极小权重，CUDA 与 PyTorch 也必须为该进程单独开辟一整套固定底座（实测单星约 **`350–450 MiB`**）：

1. **进程级独立 CUDA 上下文（Context）**：驱动为每个进程单独维护虚拟显存页表、命令提交队列、上下文状态结构与核函数代码页；
2. **cuBLAS（CUDA Basic Linear Algebra Subprograms，CUDA 基础线性代数子程序库）句柄与工作区**：执行矩阵乘法 GEMM（General Matrix Multiply，通用矩阵乘法）所需的库句柄和临时显存工作区（每进程独占数十 MiB）；
3. **PyTorch 显存缓存分配器预留池（Caching Allocator）**：PyTorch 向 CUDA 申请显存块后留在当前进程池内复用，不会跨进程共享。

因此，独立容器架构下全网总 VRAM（Video Random Access Memory，显存）遵循：

$$\text{Total VRAM} \approx \text{1 份全模型切片权重} + \text{活跃 KV 缓存} + N_{\text{active}} \times (350\text{–}450\text{ MiB 固定底座})$$

> **实测账本印证**：以 48 星单拆分层 `TinyMixtral`（8 颗活跃星）为例，全模型 BF16（Brain Floating Point 16，16 位脑浮点数）权重切片总和仅 **`1337.16 MiB`**（全网零重复，单颗 `expert` 仅占 **`24.00 MiB`**，`gateway` 仅占 **`5.01 MiB`**），但 8 个进程光固定底座就吃掉约 `3.6 GiB`，令总显存升至 `4.95 GiB`。若扩展到全层拆分所需的 `60–90` 颗活跃星，仅空壳底座就要 `20–40 GiB` 显存，单张 8 GB 显卡必然溢出。

### 3.2 独立计算容器为何同时消耗巨量宿主机内存（RAM）？

尽管所有容器通过只读挂载共享同一份磁盘上的权重与动态库文件（只读代码页可经 Linux 文件页缓存部分复用），但每个独立容器一旦执行 `import torch`、`import transformers`、`import numpy` 并初始化 CUDA，仍会产生大量**按进程私有、无法跨进程共享的 RAM（Random Access Memory，随机存取存储器）开销**：
- 各自独立的 Python 解释器堆内存与数以万计的已导入模块对象元数据；
- C++ 扩展库的私有可写数据段、全局符号表及线程栈；
- CUDA 用户态驱动在主机侧维护的上下文结构与传输缓冲；
- 模型切片加载与反序列化过程中的主机侧临时页。

实测 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 `cgroup`（Control Group，控制组）v2 `memory.peak` 显示：**即便一颗只装几 MB 权重的小专家容器，其内存峰值也高达 `795–963 MiB`**（主干段容器达 `1240–1447 MiB`）。因此任务一 48 星 `TinyMoE` 仅启动 20 颗独立活跃容器，WSL 活跃内存就冲至 **`18.12 GiB`**，叠加约 `5.4 GiB` 文件页缓存与 Windows 宿主系统常驻内存（约 `7 GB`），导致任务管理器整体内存逼近 **`30 / 30.9 GB`** 红线。

### 3.3 为何改用路线 4 共用单进程后，显存与内存双双大幅下降？

1. **显存方面（`N` 份底座坍缩为 `1` 份）**：
   宿主机仅运行唯一 1 个推理进程 [`satlab/inference/gpu_proxy_server.py`](../satellite-inference-main/satlab/inference/gpu_proxy_server.py)，全网只创建 **1 份** CUDA 上下文、**1 份** cuBLAS 工作区与 **1 份** PyTorch 缓存分配器，全模型权重依然只加载 1 份。120 星（60 活跃）峰值显存仅 `3.62 GiB`，140 星（90 活跃）仅 `1.87 GiB`。
2. **内存方面（`18.1 GiB → 4.58 GiB`，降 `4×`）**：
   - 全系统只在宿主机这 1 个进程里导入 PyTorch / Transformers / CUDA 用户态运行库，常驻内存 RSS（Resident Set Size，常驻内存集大小）仅约 **`1.8 GiB`**；
   - 60–90 颗活跃卫星容器内运行的 [`satlab/inference/proxy_worker.py`](../satellite-inference-main/satlab/inference/proxy_worker.py) 通过启动断言与单元测试**严格禁止导入 `torch`、`transformers`、`numpy`**，仅使用纯 Python 标准库（`asyncio`、`socket`、`struct`、`json`），**单容器内存峰值骤降至 `14.8–28.5 MiB`**（较独立 PyTorch 容器缩小约 **`50×`**）；
   - 最终 140 颗星（90 活跃代理 + 50 纯中继）加上宿主机 GPU 服务与 OpenSN（Open Satellite Network，开放卫星网络）守护进程，WSL 总内存峰值仅 **`4.58–4.64 GiB`**。

### 3.4 修改前后容器调用 GPU 的机制对比

```mermaid
flowchart TB
    subgraph Before["修改前：container_gpu（独立容器直调 GPU）"]
        direction LR
        BA["容器 A<br/>挂载 /dev/dxg + 完整 PyTorch<br/>独立 CUDA 上下文（~400 MiB VRAM / ~1 GiB RAM）"]
        BB["容器 B<br/>挂载 /dev/dxg + 完整 PyTorch<br/>独立 CUDA 上下文（~400 MiB VRAM / ~1 GiB RAM）"]
        BA -- "OpenSN 真实网络（veth / tc / 动态路由 TCP）" --> BB
    end

    subgraph After["修改后：shared_gpu_proxy（路线 4 共享单 GPU 代理）"]
        direction TB
        Host["WSL 宿主机唯一进程 SharedGPUProxyServer<br/>1 份 CUDA 底座 + 1 份权重｜按星编号隔离模块与 KV 缓存<br/>线程池 + 独立 CUDA Stream 并发｜严禁内部跨星转发"]
        AA["卫星容器 A（无 /dev/dxg、无 PyTorch）<br/>纯 Python 标准库代理（15–29 MiB RAM）"]
        AB["卫星容器 B（无 /dev/dxg、无 PyTorch）<br/>纯 Python 标准库代理（15–29 MiB RAM）"]
        AA <-- "① UDS 本地二进制 RPC（中位 0.36 ms）" --> Host
        AA -- "② OpenSN 真实多跳网络（veth / tc / 动态路由 TCP）" --> AB
        AB <-- "③ UDS 本地二进制 RPC（中位 0.36 ms）" --> Host
    end
```

| 对比维度 | 修改前：`container_gpu`（独立 GPU 容器） | 修改后：`shared_gpu_proxy`（路线 4 共享单 GPU 代理） |
| --- | --- | --- |
| **容器 GPU 设备挂载** | OpenSN Go 钩子将 `/dev/dxg` 与驱动库挂载进每颗活跃星容器 | 所有卫星容器均返回空 GPU 分配，**完全不挂载 `/dev/dxg`** |
| **算子提交路径** | 容器内 `worker.py` 直接调用 PyTorch/CUDA，向 `/dev/dxg` 提交内核，由驱动跨进程分时调度 | 容器内 `proxy_worker.py` 通过共享挂载的 `/state/gpu-proxy.sock` 走 UDS（Unix Domain Socket，Unix 域套接字）定长二进制 RPC（Remote Procedure Call，远程过程调用）向宿主机借算力 |
| **状态隔离与并发执行** | 操作系统进程级隔离（各自持有模型切片与 KV 缓存） | 宿主机单进程内按卫星编号 `sid` 逻辑隔离 `stages[sid]`、`node_locks[sid]` 与 KV 缓存字典；工作线程池每线程绑定独立 `torch.cuda.Stream` 并发提交算子 |
| **跨星激活张量传输** | 容器 A 显存 → 内存 → OpenSN 真实 IP（Internet Protocol，网际协议）/TCP 网络 → 容器 B | 宿主机**严格“只算不转发”**，算完立即原路退回容器 A；**必须由容器 A 自己**经 OpenSN 真实 `veth`（Virtual Ethernet，虚拟以太网接口）、`tc` `netem`（Network Emulator，网络仿真器）/`tbf`（Token Bucket Filter，令牌桶过滤器）与多跳中继发给容器 B |
| **代理保真度（三笔账）** | 无额外代理开销，但受限于单机容量上限（≤ 20 活跃星） | UDS 走 Linux 内核态纯内存拷贝且免 JSON（JavaScript Object Notation，JavaScript 对象表示法）浮点编码，单次 IPC（Inter-Process Communication，进程间通信）中位仅 **`0.356–0.398 ms`**（占整网 TPOT（Time Per Output Token，单 token 生成时延）`< 3.5%`），GPU 计算约 `6%–8%`，**约 `90%` 以上仍是真实星间多跳网络时延** |

---

## 四、动态网络刷新“串行改并行”的底层实现原理

对应源码位于 [`satlab/simulation/opensn_controller.py`](../satellite-inference-main/satlab/simulation/opensn_controller.py) 与 [`satlab/simulation/routing_policy.py`](../satellite-inference-main/satlab/simulation/routing_policy.py)（提交 `f2c2148`）。

每逢 `5 s` 轨道步长触发动态拓扑演化时，控制器 `OpenSNController.apply()` 需完成两大阶段：**阶段 A（改链路通断/时延/带宽并确认内核生效，`links_apply_ms`）**与**阶段 B（向全部卫星容器重装 Linux 内核转发表，`fib_install_ms`）**。140 星小样本压测中，原 `serial` 模式单次刷新最高达 **`5498.7 ms`**（超出 `5000 ms` 轨道步长），造成持续的“链—路瞬态失配黑洞”。

新增可切换模式 `network_apply_mode: concurrent`（默认仍保留 `serial` 兼容历史基线）后，针对四个串行/重型瓶颈实现了逐点突破：

| 改造环节 | 改造前：`serial` 模式（140 星均值 `3270 ms` / 最大 `5499 ms`） | 改造后：`concurrent` 模式（140 星均值 `234–267 ms`，提速 `12.2×`） | 底层提速原理与实测降幅 |
| --- | --- | --- | --- |
| **① 拓扑清单获取** | 每次刷新调用 OpenSN HTTP（HyperText Transfer Protocol，超文本传输协议）接口 `inventory()` 重拉全部实例与链路表 | 首次拉取后缓存 `self._cached_inventory`，后续快照直接复用 | 省去重复控制面 HTTP 往返 |
| **② 链路参数提交** | `for edge in links:` 逐条同步阻塞调用 OpenSN SDK（Software Development Kit，软件开发工具包）`put_link_parameter()` | `set_edges_batch()` 收集全部变动边后，调用异步接口 `put_link_parameter_async()` **一次性并发投递**，再统一等待 `futures` 完成 | 将 `O(|E|)` 次串行 RPC 往返折叠为 1 轮批量并发提交 |
| **③ 链路生效核验（最大瓶颈）** | 每发完 1 条边，立刻针对**该单条边**派生 `ip -j link show <dev>` + 两端 `tc qdisc show dev <dev>-0/1` 轮询校验（变动 200+ 条边即引发**上千次串行子进程创建**），且逐条打开文件写日志 | 宿主机侧整轮仅执行 **1 次全局 `ip -j link show` + 1 次全局 `tc qdisc show`**，由 `parse_all_qdiscs()` 在内存中按网卡名建哈希表一次性批量校验所有待确认边，全部通过后一次性批量追加日志 | 校验子进程数从 **`O(3|E|)` 骤降至 `O(1)`（通常 2 次）**；140 星 `links_apply_ms` 从 **`~2424 ms` 压降至 `74–85 ms`**（提速近 **`30×`**） |
| **④ 内核 FIB（Forwarding Information Base，转发表）下发** | 虽已使用 12 线程池，但逐容器执行 `docker exec -i <容器> ip -batch -`，每次均需穿越 **Docker CLI（Command-Line Interface，命令行接口）→ Docker 守护进程 API（Application Programming Interface，应用程序编程接口）→ containerd → shim** 重型链路 | 首次用 1 条 `docker inspect` 批量缓存全部容器主 PID（Process Identifier，进程标识符）（`_cached_pids`）；16 线程池直接调用 **`nsenter -t <pid> -n ip -batch -`**，经 Linux `setns()` 系统调用直入目标容器网络命名空间原子灌入路由（无 PID 时自动回退 `docker exec`） | 彻底绕开 Docker 守护进程序列化开销与 CPU 尖峰；140 星 `fib_install_ms` 从 **`~846 ms` 降至 `160–182 ms`**，48 星从 `~300 ms` 降至 **`35 ms`** |

**端到端业务收益**：
- 单次刷新耗时整体提速 **`8.1×–12.2×`**（48 星压至 `60–63 ms`，120 星压至 `180–198 ms`，140 星压至 `234–267 ms`，仅占 `5000 ms` 轨道步长的 `4%–5%`）；
- 彻底消除 120/140 星压测中 **`43.7%–60.2%`** 的 TPOT 失真，并因大幅缩短链—路切换空窗减少大体积 Prefill 激活流的 TCP 重传超时，反哺 48 星任务一活跃 Prefill TTFT（Time To First Token，首 token 延迟）直降 **`32.3%–33.6%`**。

---

## 五、相关源码与延伸文档索引

- **多拆分层与路线 4 正式改造说明**：[121621-spacemoe-multilayer-route4-changes.md](../satellite-inference-main/docs/121621-spacemoe-multilayer-route4-changes.md)
- **多拆分层与路线 4 详细实验记录**：[121621-spacemoe-multilayer-route4-test-record.md](../satellite-inference-main/docs/121621-spacemoe-multilayer-route4-test-record.md)
- **前期 SpaceMoE 改造与千星扫描数据**：[121011-spacemoe-changes.md](../satellite-inference-main/docs/121011-spacemoe-changes.md)
- **单卡共享 GPU 多容器早期原理笔记**：[120819-shared-gpu-distributed-inference.md](120819-shared-gpu-distributed-inference.md)
- **关键源码入口**：
  - 独立容器工作进程与环网释放修复：[`satlab/inference/worker.py`](../satellite-inference-main/satlab/inference/worker.py)
  - 路线 4 宿主机单进程 GPU 服务：[`satlab/inference/gpu_proxy_server.py`](../satellite-inference-main/satlab/inference/gpu_proxy_server.py)
  - 路线 4 纯标准库容器代理：[`satlab/inference/proxy_worker.py`](../satellite-inference-main/satlab/inference/proxy_worker.py)
  - 动态网络刷新与 `nsenter` 并发路由：[`satlab/simulation/opensn_controller.py`](../satellite-inference-main/satlab/simulation/opensn_controller.py)、[`satlab/simulation/routing_policy.py`](../satellite-inference-main/satlab/simulation/routing_policy.py)
