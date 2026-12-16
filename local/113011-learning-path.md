# 学习路径：从零理解 satellite-inference

**文档生成日期**：2026-11-30 11时 ｜ **最后一次修改日期**：2026-12-03 13时

面向第一次接触本项目的同学。目标不是背知识点，而是能回答三个问题：**请求怎么走、时延从哪来、改什么会影响结果**。

## 0. 先用三句话理解项目

1. **把一个大模型切成 7 段**，每段放进一个 Docker 容器（“卫星”），Qwen3-0.6B 的 28 层每星 4 层。
2. **请求像流水线一样逐跳传递**：S1 收请求 → S2 → … → S7，每颗星只算自己那 4 层，算完把中间结果（激活值）通过 TCP 传给下一颗；生成的 token 再逐跳传回 S1。
3. **星间链路是可变的**：这些“卫星”跑在虚拟网络上，链路时延/带宽用 Linux 的 `tc netem + tbf` 模拟；每 5 秒按轨道位置重算拓扑，链路一变就改延迟、重算路由，观察推理时延怎么变。

三个关键词：**模型切分（pipeline parallelism）**、**星间链路仿真**、**时延测量（TTFT/TPOT）**。

---

## 1. 完整知识清单

按优先级从高到低。每项都标了“对应项目哪部分”，学的时候可以随时回代码里对照。

### A. 计算机系统与 Linux（基础，必须）

- [ ] 常用命令：`ls/cd/cp/mv/grep/tar/ps/kill/df`，管道与重定向
- [ ] 用户与权限：`sudo`；为什么 `satctl run` 需要 root（建容器、改路由、配 `tc`、写 iptables）
- [ ] 进程与服务：systemd、`systemctl`、`systemd-run`
- [ ] 网络命令：`ip addr/link/route`、`iptables`、`tc qdisc show`、`ss`
- [ ] 概念：veth 对、网桥、网络命名空间、内核路由表（FIB）

对应：[service.sh](../satellite-inference-main/deploy/opensn/service.sh)、[opensn_controller.py](../satellite-inference-main/satlab/simulation/opensn_controller.py)、[routing_policy.py](../satellite-inference-main/satlab/simulation/routing_policy.py)

### B. Python 工程与异步编程（基础，必须）

- [ ] 语法与工程：类、`pathlib`、`json`、`argparse`、`subprocess`、虚拟环境
- [ ] asyncio：事件循环、`async/await`、`start_server`、`open_connection`、`StreamReader/Writer`、`drain()`
- [ ] Socket 编程：TCP 连接、粘包与分帧（8 字节头 + JSON + 二进制载荷）

对应：[worker.py](../satellite-inference-main/satlab/inference/worker.py)、[scheduler.py](../satellite-inference-main/satlab/inference/scheduler.py)、[transport.py](../satellite-inference-main/satlab/inference/transport.py)

### C. 深度学习与 LLM 推理（核心，必须）

- [ ] 基础：张量、矩阵乘、softmax、attention、Transformer decoder、层归一化
- [ ] tokenizer、prompt tokens、**prefill（一次算完 prompt）** 与 **decode（逐个吐 token）**
- [ ] **KV cache**：每层注意力的历史 K/V，保存在执行该层的卫星上
- [ ] 精度与显存：bf16、参数量与显存、`max_context`
- [ ] 指标：**TTFT**（首 token 延迟）、**TPOT**（token 间隔）、`queue_ms`（排队时间）

对应：[qwen3.py](../satellite-inference-main/satlab/models/adapters/qwen3.py)、[metrics.py](../satellite-inference-main/satlab/observability/metrics.py)

### D. 分布式推理与流水线并行（核心）

- [ ] 为什么要切：单卡显存、协同计算
- [ ] 流水线并行：按层切段、段间传激活、流水线气泡
- [ ] 调度：`max_active`、`max_pending`、请求到达时刻
- [ ] 状态一致性：链路变化/节点故障时 KV cache 与请求怎么办

对应：[planner.py](../satellite-inference-main/satlab/planning/planner.py)、[cost.py](../satellite-inference-main/satlab/planning/cost.py)、[deployment.py](../satellite-inference-main/satlab/orchestration/deployment.py)

### E. 计算机网络与流量整形（核心）

- [ ] TCP/IP：握手、RTT、带宽、重传、`TCP_NODELAY`
- [ ] 路由：最短路、下一跳、路由表写入
- [ ] 链路仿真：`netem delay`、`tbf rate`、丢包、带宽-时延积
- [ ] 容器网络：docker bridge、veth、iptables `physdev` 匹配

对应：[opensn_controller.py](../satellite-inference-main/satlab/simulation/opensn_controller.py)、[replay.py](../satellite-inference-main/satlab/simulation/replay.py)

### F. Docker 与容器化（工具，必须）

- [ ] 镜像/容器/挂载/`docker exec`/`docker inspect`
- [ ] 容器里用 GPU：NVIDIA 容器工具或 WSL 的 `/dev/dxg`
- [ ] 本项目的特殊做法：不重装环境，把宿主 `/usr`、`/lib`、venv、模型目录只读挂进容器

对应：[Dockerfile](../satellite-inference-main/deploy/worker/Dockerfile)、[instance_spec.py](../satellite-inference-main/deploy/opensn/instance_spec.py)

### G. 卫星轨道与动态拓扑（领域知识）

- [ ] 开普勒六要素、轨道周期
- [ ] 轨道传播：给定时刻算位置（SGP4、TLE）
- [ ] 可见性：距离 < 建链门限才连；传播时延 = 距离 / 光速
- [ ] 拓扑快照、建链/断链、回差（hysteresis）

对应：[orbits.py](../satellite-inference-main/satlab/simulation/orbits.py)、[topology.py](../satellite-inference-main/satlab/simulation/topology.py)、[trace.py](../satellite-inference-main/satlab/simulation/trace.py)

### H. OpenSN 仿真框架（工具，可先当黑盒）

- [ ] 它做什么：把一台机器虚拟成“多节点 + 虚拟链路”
- [ ] NodeDaemon（REST 18080）+ etcd（12379）
- [ ] 官方 Python SDK 动态改链路参数

对应：[113010-opensn-integration.md](../satellite-inference-main/docs/113010-opensn-integration.md)、`third_party/opensn/`

### I. 实验方法与可观测性（研究素养）

- [ ] 指标定义与起点/终点、冷启动 vs 稳态、排队时间归属
- [ ] 可复现：冻结配置、输入哈希、拓扑轨迹、逐事件日志
- [ ] 对照实验：固定切分/请求/到达时刻，只改一个变量

对应：[verify.py](../satellite-inference-main/satlab/observability/verify.py)、[experiment.py](../satellite-inference-main/satlab/orchestration/experiment.py)

### J. 工程素养

- [ ] Git（本仓库要求每次修改后提交）
- [ ] YAML 配置与继承（`extends`、`components`）
- [ ] 调试：`journalctl`、`docker logs`、事件日志

### K. 可以先不学的（避免劝退）

Go 与 NodeDaemon 源码、CUDA kernel、Triton、SGP4 数学推导、iptables 底层实现、Docker 存储驱动。**先当黑盒用**。

---

## 2. 精简清单：3 天快速上手

只保留“能跑、能改、能读懂结果”的最小集合。

| 优先级 | 学什么 | 学到什么程度 | 时间 |
| --- | --- | --- | --- |
| 1 | Linux 基本命令、`sudo`、systemd | 能进 WSL、看日志、启停服务 | 2 小时 |
| 2 | Python 语法 + `async/await` + socket 分帧 | 读懂 `worker.py` 的收发循环 | 半天 |
| 3 | LLM 推理：token、prefill/decode、KV cache、TTFT/TPOT | 能解释“为什么首 token 慢、后面快” | 半天 |
| 4 | Docker 镜像/容器/挂载/exec | 能解释 7 个容器怎么跑起来 | 2 小时 |
| 5 | YAML 配置结构 | 会改卫星数、层数、请求 | 2 小时 |
| 6 | TCP/路由/时延/带宽 + `tc netem` 概念 | 能解释链路变化如何影响时延 | 半天 |
| 7 | 轨道与拓扑概念（不用会算） | 知道快照、建链门限、传播时延 | 1 小时 |
| 8 | 读结果文件 | 看懂 `metrics.json`、`responses.jsonl` | 1 小时 |

**明确跳过**：SGP4 推导、OpenSN 源码、Go、CUDA、规划算法数学细节（先用现成策略）。

---

## 3. 动手顺序（最有效的学习方式）

### 第 1 步：跑一遍，建立体感（约 10 分钟）

在仓库根目录（Windows 侧）：

```powershell
.\satellite-inference-main\scripts\satlab.ps1 plan     # 看 28 层怎么分给 7 颗星
.\satellite-inference-main\scripts\satlab.ps1 demo     # up → 两次生成 → down
```

观察：第一次生成 TTFT 约 100 秒，第二次约 80 毫秒。**想明白这个差距**，就理解了冷启动与 CUDA 初始化。

### 第 2 步：按数据流读代码

1. [cli.py](../satellite-inference-main/satlab/cli.py) — 命令入口
2. [config.py](../satellite-inference-main/satlab/config.py) — 配置合并、层怎么分
3. [experiment.py](../satellite-inference-main/satlab/orchestration/experiment.py) — 冻结输入、跑负载、回放
4. [deployment.py](../satellite-inference-main/satlab/orchestration/deployment.py) — 起 OpenSN、起 worker
5. [opensn_controller.py](../satellite-inference-main/satlab/simulation/opensn_controller.py) — 建网、配 `tc`、装路由
6. [worker.py](../satellite-inference-main/satlab/inference/worker.py) — 每颗星的收发循环
7. [scheduler.py](../satellite-inference-main/satlab/inference/scheduler.py) — 排队、prefill、逐 token 生成

配套文档：[113010-architecture.md](../satellite-inference-main/docs/113010-architecture.md) → [113010-configuration.md](../satellite-inference-main/docs/113010-configuration.md) → [113010-partitioning.md](../satellite-inference-main/docs/113010-partitioning.md)。

### 第 3 步：三个小实验（各 5 分钟）

1. **改卫星数**：`.\satellite-inference-main\scripts\satlab.ps1 plan --satellites 5`，看 `layers` 与 `edges` 怎么变。
2. **改请求**：编辑 [requests.jsonl](../satellite-inference-main/examples/local-rtx4060-qwen3-7sat/requests.jsonl)，让多个请求同时到达，重跑并对比 `queue_ms` 与 TTFT。
3. **切链路**：`satctl up` 后 `satctl cut --link 4 5`，再 `generate`，对比延迟；`restore` 恢复。

### 第 4 步：读一次运行结果

打开 `runtime/runs/<run-id>/`：

| 文件 | 看什么 |
| --- | --- |
| `metrics.json` | 汇总 TTFT/TPOT |
| `responses.jsonl` | 每个请求的 token 时间戳、排队时间 |
| `network-events.jsonl` | 链路参数何时生效 |
| `inference-events.jsonl` | 每次前向在哪颗星、耗时多少 |
| `partition-plan.json` | 每段层分给了谁 |

---

## 4. 术语速查

| 术语 | 一句话解释 |
| --- | --- |
| prefill | 一次性把整段 prompt 过一遍模型 |
| decode | 之后每步只算一个新 token |
| KV cache | 注意力用到的历史 K/V，按请求留在执行层所在卫星 |
| TTFT | 从入口卫星收到请求到首个 token 返回（含排队） |
| TPOT | 首 token 之后相邻 token 的平均间隔 |
| pipeline parallelism | 模型按层切段，多节点接力计算 |
| netem / tbf | Linux 流量控制：加延迟 / 限带宽 |
| veth | 成对的虚拟网卡，连接容器与网桥 |
| 拓扑快照 | 某一时刻所有链路的连接状态与时延 |
| 建链门限 | 两颗星距离小于该值才允许连链路 |

---

## 5. 常见误区

- **把冷启动当成稳态性能**：`run` 的 TTFT 含首次 CUDA 初始化，比较方案时应看预热后的数据。
- **改完配置直接跑**：Windows 侧改的是仓库，WSL 跑的是副本，需先 `.\satellite-inference-main\scripts\satlab.ps1 sync`。
- **跑完不清理**：`run` 结束部署仍在，用 `sudo ./satctl down` 释放显存。
- **在 WSL 副本里改源码**：那份没有 Git，下次同步会被覆盖；改 Windows 仓库。

---

## 6. 一句话总结

> 先跑通 + 看懂指标（1 天）→ 读懂“请求怎么一跳一跳走”（1 天）→ 会改配置和链路做对照实验（1 天）→ 再深入规划算法与轨道数学。
