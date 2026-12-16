# SpaceMoE 实验代码全链路分模块深度解析

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

本目录以 **SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）** 完整实验为唯一主线，严格按照**代码真实执行先后顺序**将整个项目拆分为 **9 个前后衔接的模块**。每份模块文档均围绕以下五个维度展开源码级拆解，力求你在阅读代码时无需反复来回跳查即可独立看懂每一行实现：

1. **模块定位与执行时机**：上游输入是什么、从哪一行代码被触发、产物交给谁；
2. **核心功能与职责边界**：解决什么问题、设计上刻意不做什么；
3. **源码级实现详解**：逐文件、逐函数、逐行号、逐数据结构与协议帧拆解，附关键算法公式与工程权衡；
4. **实际运行效果与真实产物样例**：结合 48 星真实 OpenSN 容器实验（`TinyMixtral-4x248M-MoE` 与 `TinyMoE-100m-2x8-ultrachat`）以及 1056 星离线扫描的真实配置、日志片段与延迟/显存实测结果；
5. **常见疑问预解答**：提前回答读这段代码时最容易困惑的关键问题。

---

## 1. SpaceMoE 实验全链路执行流程图

当你运行一次完整的 48 星 SpaceMoE 实验（例如 `sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment.yaml --strategy spacemoe`），随后执行 `./satctl verify`、`tools/analyze_moe_run.py` 与 `sudo ./satctl down` 时，控制流与数据流严格按如下 9 个模块依次推进：

```mermaid
flowchart TD
    M0["预备：离线激活概率校准<br/>tools/profile_moe_activations.py"] --> M1
    M1["模块一：CLI 入口与配置两阶段解析<br/>satctl → cli.py → config.py"] --> M2
    M2["模块二：极轨圆柱星座轨道与动态链路仿真<br/>orbits.py → topology.py → trace.py"] --> M3
    M3["模块三：SpaceMoE 双层放置求解器<br/>planner.py → strategies/spacemoe.py"] --> M4
    M4["模块四：异构/零显存资源映射与 OpenSN 建网<br/>devices/limits/placement → instance_spec.py → opensn_controller.py → routing_policy.py"] --> M5
    M5["模块五：活跃卫星分片加载与 Mixtral Top-2 适配器<br/>deployment.py → loader.py → adapters/mixtral.py"] --> M6
    M6["模块六：分布式推理运行时与 MoE 扇出/合并闭环<br/>transport.py → scheduler.py → worker.py"] --> M7
    M7["模块七：实验生命周期编排、动态拓扑回放与容器回收<br/>experiment.py → replay.py → stop_deployment"] --> M8
    M8["模块八：结构化事件日志、离线六维审计与逐 token 校验<br/>events.py → metrics.py → verify.py → analyze_moe_run.py"]
    M2 -.复用物理层.-> M9["模块九：1056 星千星级离线评测与四维参数扫描<br/>tools/eval_spacemoe_constellation.py"]
    M3 -.复用求解器.-> M9
```

---

## 2. 九大模块执行顺序与文档导航

| 顺序 | 文档 | 模块名称 | 核心源码文件 | 一句话概括核心职责 |
| :---: | --- | --- | --- | --- |
| **01** | [01-cli-and-config-resolution.md](01-cli-and-config-resolution.md) | 命令行入口与配置两阶段解析 | `satctl`、`cli.py`、`config.py`、`satlab.ps1`、`spacemoe_matrix.sh` | 解析命令行参数、递归合并层级 YAML（YAML Ain't Markup Language，YAML 配置格式）组件，完成 SpaceMoE“先建网后回填角色与资源”的两阶段解析 |
| **02** | [02-orbit-and-space-link-simulation.md](02-orbit-and-space-link-simulation.md) | 极轨圆柱星座轨道与空间链路仿真 | `nodes.py`、`orbits.py`、`topology.py`、`trace.py` | 生成 48 星/1056 星极轨圆柱网格候选边，计算三维位置/速度、地球遮挡、PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率断链与空间天气确定性断链 |
| **03** | [03-spacemoe-placement-and-activation-profiling.md](03-spacemoe-placement-and-activation-profiling.md) | 激活概率校准与 SpaceMoE 双层放置求解器 | `profile_moe_activations.py`、`planner.py`、`plan.py`、`strategies/spacemoe.py` | 离线采集各层专家激活概率，基于内核最短路计算期望路径时延，完成层间中心网关选举、定理 1 层内最优专家配对及三组消融基线求解 |
| **04** | [04-resource-allocation-and-opensn-provisioning.md](04-resource-allocation-and-opensn-provisioning.md) | 异构与零显存资源映射及 OpenSN 建网 | `devices.py`、`limits.py`、`placement.py`、`instance_spec.py`、`service.sh`、`opensn_controller.py`、`routing_policy.py` | 校验宿主机容量、生成逐星配额与 Go 钩子配置，拉起 48 容器（活跃星挂载 GPU（Graphics Processing Unit，图形处理器），中继星跳过 GPU 挂载），构建 88 条 `veth` + `tc`（Traffic Control，流量控制）链路并并发安装转发表 |
| **05** | [05-model-loading-and-mixtral-role-adapters.md](05-model-loading-and-mixtral-role-adapters.md) | 权重按键分片加载与 Mixtral Top-2 适配器 | `deployment.py`、`checkpoint.py`、`loader.py`、`registry.py`、`adapters/mixtral.py`、`stage.py` | 仅在活跃卫星容器内拉起工作进程，按 `pipeline`/`gateway`/`expert`/`join` 四角色只加载所属张量至共享显卡，并上报实测 `cgroup`（Control Group，控制组）配额 |
| **06** | [06-distributed-inference-runtime-and-moe-transport.md](06-distributed-inference-runtime-and-moe-transport.md) | 分布式推理运行时与 Top-2 MoE（Mixture of Experts，混合专家）通信闭环 | `transport.py`、`scheduler.py`、`worker.py` | 建立卫星间 TCP（Transmission Control Protocol，传输控制协议）长连接与二进制定长帧协议，完成入口排队、Prefill/Decode 流水线接力及网关—专家—合并星并发同步 |
| **07** | [07-experiment-orchestration-dynamic-replay-and-teardown.md](07-experiment-orchestration-dynamic-replay-and-teardown.md) | 实验编排、动态拓扑回放与秒级容器回收 | `experiment.py`、`replay.py`、`opensn_controller.py`、`deployment.py` | 冻结全部输入与 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）摘要，以统一单调时钟原点并发驱动请求提交与每 5 秒一次的动态拓扑回放，并在结束时批量 `docker kill` 快速回收容器 |
| **08** | [08-observability-verification-and-analysis.md](08-observability-verification-and-analysis.md) | 可观测事件、延迟指标、离线审计与逐 token 校验 | `events.py`、`metrics.py`、`verify.py`、`analyze_moe_run.py`、`check_end_to_end_tokens.py` | 通过文件锁汇聚全网结构化事件，计算 TTFT（Time To First Token，首 token 延迟）与 TPOT（Time Per Output Token，单 token 生成时延），完成六维离线闭环核验与单进程参考模型逐 token 精确比对 |
| **09** | [09-large-scale-constellation-offline-evaluator.md](09-large-scale-constellation-offline-evaluator.md) | 1056 星千星级离线评测与四维参数扫描 | `eval_spacemoe_constellation.py`、`spacemoe.py`（全星座函数）、`tests/spacemoe/check_*.py` | 脱离容器数量上限，在 288–2080 星 × 32 层全 MoE 星座上执行 PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）蒙特卡洛评估与四维参数扫描，并串联全套离线单元测试 |

---

## 3. 进程与运行边界总览（阅读前建立全局视角）

整个 SpaceMoE 实验在单台 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 宿主机上运行时，实际存在 **4 类相互隔离的执行上下文**：

| 执行上下文 | 进程形态 | 所属模块 | 关键通信媒介 |
| --- | --- | --- | --- |
| **1. 控制面宿主进程** | `sudo ./satctl run`（运行在 `runtime/opensn/python`） | 模块一、二、三、四、七、八 | 调用 OpenSN REST（Representational State Transfer，表述性状态转移）接口（`127.0.0.1:18080`）、OpenSN Python SDK（Software Development Kit，软件开发工具包）、`docker exec`、Unix 域套接字 `submit.sock` |
| **2. OpenSN 宿主机守护进程** | `opensn-satlab-etcd`（`127.0.0.1:12379`）与 `opensn-satlab-daemon`（`NodeDaemon`） | 模块四、七 | 经由 Go overlay 钩子读取 `satellite.json`，调用宿主机 Docker 守护进程创建容器、配置内核 `veth` 网桥与 `tc netem`/`tbf`（Token Bucket Filter，令牌桶过滤器）队列 |
| **3. 活跃计算卫星容器（8 或 11 个）** | 容器内 `satlab.inference.worker`（运行在 `runtime/worker/python`，挂载共享 RTX 5060） | 模块五、六 | 通过业务回环网段 `10.251.0.<id>/32:43106` 建立持久 TCP 连接传输隐藏态张量；入口星额外监听 `/state/submit.sock`；共享挂载 `/state` 目录写事件日志 |
| **4. 纯中继卫星容器（40 或 37 个）** | 容器内仅运行 `/bin/sleep infinity`（**无 Python、无 GPU 挂载、0 MiB 显存**） | 模块四、六 | 仅依托 Linux 内核 `net.ipv4.ip_forward=1` 与模块四安装的路由表，把途经本星的活跃卫星 TCP 流量经由 `10.250.x.y/30` 激光链路逐跳转发 |

---

## 4. 推荐阅读顺序

- **首次通读**：直接按编号 `01` → `09` 顺序阅读，可完整建立“配置文件 → 轨道几何 → 放置算法 → 容器建网 → 权重加载 → 张量转发 → 动态回放 → 离线核验 → 千星评测”的因果闭环。
- **聚焦算法研究**：重点读 `02`（空间物理链路）、`03`（PPSWOR 与定理 1 求解器）、`09`（1056 星蒙特卡洛评估与参数扫描）。
- **聚焦系统与分布式推理工程**：重点读 `04`（零显存中继与并发路由）、`05`（Mixtral 按键分片加载）、`06`（TCP 帧协议与 Top-2 扇出合并）、`07`（并发回放与快速回收）。
- **配合实验结论阅读**：可随时对照项目正式文档 [SpaceMoE 改造说明](../../satellite-inference-main/docs/121011-spacemoe-changes.md) 与 [SpaceMoE 实验记录与深度分析](../../satellite-inference-main/docs/121011-spacemoe-test-record.md)。
