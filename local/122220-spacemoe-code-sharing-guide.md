# SpaceMoE 代码运行讲解与分享指南（面向师姐交流）

**文档生成日期**：2026-12-22 20时 ｜ **最后一次修改日期**：2026-12-22 20时

本套材料专为与师姐一对一沟通“代码到底是怎么跑起来的”而准备，由两个互补文件组成：

1. **主力分享与投屏载体**：[122220-spacemoe-code-walkthrough-interactive.html](122220-spacemoe-code-walkthrough-interactive.html)（单文件离线交互式代码运行图解网页，基于 HTML（HyperText Markup Language，超文本标记语言）与 SVG（Scalable Vector Graphics，可缩放矢量图形）构建，零外部网络依赖，发给师姐双击即可在浏览器打开）；
2. **本文档（你的讲解脚本 + 静态文字速查版）**：包含 10 分钟 / 25 分钟两种口头讲解动线，以及可直接粘贴到聊天窗口或离线对照的静态全景导图。

---

## 一、为什么不直接翻代码或发旧版 9 篇文档？

向还没读过仓库源码的同事讲解分布式系统时，读者最容易卡在三个地方：**分不清代码跑在宿主机还是容器里**、**跟丢多进程/多线程并发时序**、**被细节代码淹没而抓不住主线**。

| 分享方式 | 优点 | 对读者的主要痛点 | 适用时机 |
| --- | --- | --- | --- |
| 直接共享 IDE（Integrated Development Environment，集成开发环境）翻源码 | 细节最全 | 跳转十几个文件后，听众很容易迷失“现在这行代码在宿主机还是卫星容器里执行” | 讨论具体某行实现细节时再点开 |
| 发送 `local/spacemoe-code-walkthrough/`（9 篇长文档） | 逐行深度拆解 | 总篇幅过长，且成文于 12 月 14–15 日，尚未涵盖路线 4 共享单显卡代理、连续多层 `gateway_join` 与并发刷网改造 | 师姐会后想深挖某模块源码时按需查阅 |
| **本次方案：单文件离线交互式网页 + 本讲稿** | **发 1 个文件双击即看；按“全局心智 → 8 步时间线 → Token 漫游剧场 → 代码地图 → 核心问答”递进** | 几乎无门槛，既适合投屏边点边讲，也适合会后自主复习或导出 PDF（Portable Document Format，便携式文档格式） | **明天交流主力方案（会前发、会中点、会后查）** |

> **使用建议**：明天开聊前，可以先把 `122220-spacemoe-code-walkthrough-interactive.html` 发给师姐，交流时你共享浏览器画面，按下面第二节的节奏边点击边讲；若师姐对某个函数感兴趣，再对照网页“第 4 屏代码地图”中的文件路径顺手切去源码定位。

---

## 二、明天怎么讲？两种时间节奏动线

### 节奏 A：10 分钟精讲版（快速建立全局认知）

1. **第 1–2 分钟｜停在网页“第 1 屏：全局心智模型”**
   - 先用一句话定调：在单台 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 + 单张 RTX 5060 8 GB 显卡机器上，用真实 Docker 容器和 OpenSN（Open Satellite Network，开放卫星网络）内核网络仿真 48–140 颗低地球轨道（LEO，Low Earth Orbit）卫星跑 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）大语言模型（LLM，Large Language Model）推理。
   - **关键点击动作**：切一下右上角开关——对比 **模式 A（独立 GPU（Graphics Processing Unit，图形处理器）容器，48 星两层拆分）** 和 **模式 B（路线 4 共享单 GPU 代理，120/140 星全层拆分）**，把“宿主机算力隔离、容器只走真网、纯中继星 0 Python 0 显存”这三条物理边界讲透。
2. **第 3–6 分钟｜停在网页“第 2 屏：八步执行流”**
   - 用键盘 `→` 方向键快速扫过阶段 01 → 07，重点在 **阶段 03（SpaceMoE 双层放置求解）** 和 **阶段 06（双线程池并发推理 + 每 5 秒动态刷网）** 多停半分钟，其它阶段只念“输入 → 干了什么 → 产物”一句话带过，先不展开源码。
3. **第 7–9 分钟｜停在网页“第 3 屏：Token 星际漫游剧场”**
   - 点 **“▶ 自动演示”** 或手动点步骤 ① → ⑥，沿着图讲清一个 token 如何从网关星选出 Top-2 专家、穿过纯中继星并发扇出、经 UDS（Unix Domain Socket，Unix 域套接字）向宿主机借算力后原路退回容器、由合并星加权汇合并干净释放 KV（Key-Value，键值）缓存。
   - 顺手带一句底部的 `serial` vs `concurrent` 对比条：每 5 秒刷网从 `5499 ms`（超步长黑洞）压到 `234 ms`（提速 `12.2×`）。
4. **第 10 分钟｜停在网页“第 6 屏：实测数据快照”**
   - 报三组最核心数字收尾：48 星纯两层 `2.41×–2.43×`、120/140 星全层 TPOT（Time Per Output Token，单 token 生成时延）加速 `4.00×–4.22×`、全部 22 组真实容器运行归档 100% 通过逐 token 数值等价校验。

### 节奏 B：25 分钟深聊版（算法 + 系统实现都聊透）

在节奏 A 的基础上，根据师姐更偏算法还是更偏系统，自然增加两个深挖环节：

- **若师姐偏算法研究**：
  - 在网页“第 2 屏”展开 **阶段 02（四道空间物理断链）**、**阶段 03（环形等分子网 + 定理 1 热门专家反序配对 + 动态规划（DP，Dynamic Programming）理论代理时延）** 与 **阶段 08（1056 星千星离线四维参数扫描）** 的源码骨架；
  - 在网页“第 4 屏代码地图”点击 **`⭐ 算法研究重点 (5)`** 筛选标签，直接带她看 `spacemoe.py`、`orbits.py`、`topology.py` 与 `eval_spacemoe_constellation.py` 的复用关系。
- **若师姐偏系统与工程**：
  - 在网页“第 3 屏”来回切换 **路线 4 代理模式 vs 独立容器模式**，重点解释 `gpu_proxy_server.py`（单进程多线程独立 CUDA（Compute Unified Device Architecture，统一计算设备架构）流、严禁内部转发）与 `proxy_worker.py`（纯 Python 标准库断言、单容器仅占 `15–29 MiB` 内存）；
  - 在网页“第 5 屏核心问答”点开 **Q1（路线 4 三笔账为何不算作弊）**、**Q3（每 5 秒刷网 TCP（Transmission Control Protocol，传输控制协议）为何不断连）** 和 **Q4（六维离线审计 + 逐 token 精确等价）**。

---

## 三、静态全景速查版（可直接转发或对照）

### 3.1 系统分层与路线 4 共享单 GPU 代理架构

```mermaid
flowchart TB
    subgraph Host["单台 WSL2 宿主机（RTX 5060 8 GB VRAM ｜ 24 GiB RAM）"]
        Ctrl["1. 控制面进程（satctl run）<br/>配置两阶段解析 · 轨道仿真 · SpaceMoE 求解<br/>请求提交 (submit.sock) · 每 5s 驱动刷网"]
        OpenSN["2. OpenSN 守护进程（NodeDaemon + etcd）<br/>Go 钩子建 48–140 容器 · 控 veth + tc 链路<br/>concurrent: 异步批量改边 + nsenter 灌路由"]
        GPU["3. 宿主机唯一共享 GPU 服务（gpu_proxy_server.py，路线 4）<br/>1 份 CUDA 底座 + 1 份权重 ｜ 按星编号隔离模块与 KV 缓存<br/>铁律：只算不转发，算完立刻原路退回发起容器"]
        Ctrl --> OpenSN
    end

    subgraph Net["OpenSN 真实 Linux 容器网络（10.251.0.x/32 业务地址 · 10.250.x.y/30 点对点链路）"]
        SatA["4. 活跃计算星 A（gateway / gateway_join）<br/>纯标准库 proxy_worker · 无 GPU · 15–29 MiB"]
        Relay["5. 纯中继星（/bin/sleep infinity）<br/>0 Python · 0 显存 · 内核 ip_forward=1 转发"]
        SatB["4. 活跃计算星 B（expert / join）<br/>纯标准库 proxy_worker · 无 GPU · 15–29 MiB"]
        SatA -- "OpenSN 真实多跳 TCP (43106)" --> Relay --> SatB
    end

    SatA <-- "本地 UDS 二进制 RPC（中位 0.36 ms）" --> GPU
    SatB <-- "本地 UDS 二进制 RPC（中位 0.36 ms）" --> GPU
```

> 注：表中首次出现的缩写说明——VRAM（Video Random Access Memory，显存）、RAM（Random Access Memory，随机存取存储器）、veth（Virtual Ethernet，虚拟以太网接口）、tc（Traffic Control，流量控制）、RPC（Remote Procedure Call，远程过程调用）。

### 3.2 一条命令的 8 阶段全链路速查

| 阶段 | 核心模块文件 | 一句话说清做了什么 | 关键产物 |
| :---: | --- | --- | --- |
| **01** | `satlab/cli.py`、`satlab/config.py` | 递归合并层级 YAML（YAML Ain't Markup Language，YAML 配置格式）配置；对 SpaceMoE 执行“先建候选网络，求完角色后再回填 GPU 与限额”的两阶段解析 | 完整配置字典 `cfg` |
| **02** | `satlab/simulation/orbits.py`、`topology.py`、`trace.py` | 计算极轨三维位置/速度，逐边执行地球遮挡、距离滞回、激光指向-捕获-跟踪（PAT，Pointing-Acquisition-Tracking）视距角速率与确定性空间天气四重判定 | `topology-trace.jsonl` 及 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）摘要 |
| **03** | `satlab/planning/planner.py`、`strategies/spacemoe.py` | 沿轨道环等分子网、选中心网关、按真实内核转发表（FIB，Forwarding Information Base）算期望路径时延，以定理 1 将热门专家反序配对至优质卫星，并用 $O(IK)$ DP 算代理时延 | `partition-plan.json`（含 `roles`、`stage_order`、`moe.splits`） |
| **04** | `orchestration/experiment.py`、`deploy/opensn/instance_spec.py`、`opensn_controller.py` | 冻结全部输入与哈希，经 Go 钩子建 48–140 个容器（中继星与路线 4 不挂 `/dev/dxg`），配置回环业务 IP（Internet Protocol，网际协议）与首帧内核链路/路由 | 全网连通的隔离容器集群 |
| **05** | `orchestration/deployment.py`、`models/loader.py`、`adapters/mixtral.py`、`gpu_proxy_server.py` | 仅在活跃星起工作进程（路线 4 先在宿主机起唯一共享 GPU 服务，容器跑纯标准库 `proxy_worker.py`），按键只加载各星所属权重切片并建立星间 TCP 长连接 | 各星 `ready` 事件与入口 `submit.sock` |
| **06** | `experiment.py`、`worker.py`/`proxy_worker.py`、`replay.py`、`routing_policy.py` | 以统一单调时钟原点并发运行两线程池：一边提交 65 条提示词完成 Top-2 混合专家（MoE，Mixture of Experts）扇出/合并与单趟 `release`；一边每 5 秒 `concurrent` 并发改边并用 `nsenter` 直灌 FIB | `responses.jsonl`、`inference-events.jsonl`、`network-events.jsonl`、`metrics.json` |
| **07** | `opensn_controller.py`、`observability/verify.py`、`tools/analyze_spacemoe_benchmark.py`、`tests/moe/check_end_to_end_tokens.py` | 批量 `docker kill` 秒级回收容器；离线执行六维闭环审计、纯拆分层与路线 4 三笔账剥离统计、以及单进程参考模型 65/65 逐 token 精确比对 | 六维审计报告与 100% 数值等价证明 |
| **08** | `tools/eval_spacemoe_constellation.py`（离线分支） | 100% 复用阶段 02/03 物理层与求解器，脱离容器上限在 288–2080 星（默认 1056 星）× 32 层全 MoE 星座上完成四维物理参数扫描与蒙特卡洛评估 | 复现原论文千星敏感性曲线 |

### 3.3 读源码的“最短路径”（按研究关注点分类）

- **只想看核心算法与物理建模（共 4 个核心文件）**：
  1. [orbits.py](../satellite-inference-main/satlab/simulation/orbits.py) — 极轨圆柱网格位置/速度解析计算；
  2. [topology.py](../satellite-inference-main/satlab/simulation/topology.py) — 四重空间物理断链判定与光速时延；
  3. [spacemoe.py](../satellite-inference-main/satlab/planning/strategies/spacemoe.py) — 双层放置、定理 1 反序配对、三组消融基线、$O(IK)$ PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）代理与抽样；
  4. [eval_spacemoe_constellation.py](../satellite-inference-main/tools/eval_spacemoe_constellation.py) — 1056 星四维参数扫描脚本。
- **只想看分布式推理与单机跑百星工程突破（共 6 个核心文件）**：
  1. [experiment.py](../satellite-inference-main/satlab/orchestration/experiment.py) — 冻结输入、并发回放与负载编排主线；
  2. [deployment.py](../satellite-inference-main/satlab/orchestration/deployment.py) — 宿主机 GPU 服务与活跃星容器拉起；
  3. [gpu_proxy_server.py](../satellite-inference-main/satlab/inference/gpu_proxy_server.py) — 路线 4 宿主机唯一共享 GPU 服务（按星隔离、多线程独立流、只算不转发）；
  4. [proxy_worker.py](../satellite-inference-main/satlab/inference/proxy_worker.py) — 容器内纯 Python 标准库代理（真实星间 TCP 转发 + UDS 借算力）；
  5. [opensn_controller.py](../satellite-inference-main/satlab/simulation/opensn_controller.py) & [routing_policy.py](../satellite-inference-main/satlab/simulation/routing_policy.py) — `concurrent` 异步批量改边、全局 $O(1)$ 内核校验与 `nsenter` 并发灌路由；
  6. [verify.py](../satellite-inference-main/satlab/observability/verify.py) — 六维离线闭环核验。

### 3.4 关键实测亮点速记（方便口头引用）

- **四策略严格单调且与理论高度一致**：全部 4 组真机场景严格满足 `spacemoe < rand_intra_cg < rand_intra < rand_place`；120 星（`TinyMixtral` 全 12 层）TPOT 加速 **`4.22×`**（首 token 延迟 TTFT（Time To First Token，首 token 延迟）加速 **`6.63×`**），140 星（`TinyMoE` 全 10 层）TPOT 加速 **`4.00×`**（TTFT 加速 **`5.36×`**）。
- **路线 4 资源与保真度**：140 星（90 活跃 + 50 中继）峰值显存仅 **`1.87 GiB`**、WSL 总内存峰值仅 **`4.58 GiB`**（相比 20 独立容器的 `18.12 GiB` 下降 `4×`）；单次本地进程间通信（IPC，Inter-Process Communication）中位仅 **`0.356–0.398 ms`**（占整网 TPOT `< 3.5%`），超过 **`90%`** 仍是真实星间多跳网络时延。
- **并发动态刷新收益**：140 星单次刷网耗时从 `3270 ms`（最大 `5499 ms` 超 5 秒步长）压降至 **`234–267 ms`**（提速 **`12.2×`**），消除 `43.7%–60.2%` TPOT 失真。
- **延伸参考文档**：若师姐会后想深挖某一细节，可直接参阅 [121717-spacemoe-core-mechanisms.md](121717-spacemoe-core-mechanisms.md)（四项核心工程机制深度解析）与 [121621-spacemoe-multilayer-route4-summary.md](../satellite-inference-main/docs/121621-spacemoe-multilayer-route4-summary.md)（全量真机实验结果总览）。
