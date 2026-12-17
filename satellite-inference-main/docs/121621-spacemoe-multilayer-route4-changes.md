# SpaceMoE 连续多拆分层、可切换并发刷新与路线 4 全层拆分改造说明

**文档生成日期**：2026-12-16 21时 ｜ **最后一次修改日期**：2026-12-17 14时

本文档记录在 48 星单拆分层 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）基线之上完成的三大核心工程演进：
1. **任务一**：独立 PyTorch GPU（Graphics Processing Unit，图形处理器）容器架构升级为支持**连续多拆分层**（链式 `gateway_join` 角色）、角色化 `cgroup`（Control Group，控制组）v2 内存配额标定、轨道动态轨迹循环取模回放（`trace_loop`）、论文 8 个标准基准数据集防泄漏接入，以及“剥离未拆分层、仅统计拆分两层”的专用观测工具；
2. **动态网络刷新加速（可切换）**：新增 `network_apply_mode: serial | concurrent` 配置与 CLI（Command-Line Interface，命令行接口）覆盖参数，在 100% 保留原有串行刷新口径的同时，提供异步批量链路参数下发 + `nsenter` 并发 `ip -batch -` 内核转发表安装模式，解决百星级动态刷新超周期失真问题；
3. **任务二（路线 4）**：新增独立执行模式 `execution_mode: shared_gpu_proxy`（宿主机单进程共享 GPU 引擎 + 卫星容器纯 Python 标准库 IPC（Inter-Process Communication，进程间通信）与网络代理），实现与论文第 IV 节完全同构的**全层闭环拆分**（无未拆分流水线段）及每层子网沿轨道方向 2 槽位（$y_\Delta = 2$）的 `120` 星（`5×24`）与 `140` 星（`7×20`）零地球遮挡新星座。

- **改造前基线提交**：`bbbba2f`（48 星 `6×8, H=550 km, raan_span_deg=90°` 单拆分层基线及文档）
- **核心代码提交序列**：`4d420ca`、`537edfd`、`4dd4add`、`5829f4a`、`c961e56`、`df90a24`、`f2c2148`（详见第 5 节）
- **关联文档**：
  - 快速阅读总览：[多拆分层与路线 4 实验总览（精简版）](121621-spacemoe-multilayer-route4-summary.md)
  - 完整实测与现象记录：[多拆分层与路线 4 详细实验记录与现象分析](121621-spacemoe-multilayer-route4-test-record.md)
  - 前期单拆分层基线：[SpaceMoE 改造说明](121011-spacemoe-changes.md) · [配置字段手册](113010-configuration.md)

---

## 1. 目标与不做范围

### 1.1 改造前基线局限

在提交 `bbbba2f` 时，平台存在以下六项主要局限：
1. **仅支持单个拆分 MoE（Mixture of Experts，混合专家）层**：`moe.layer` 为标量整数，角色集合仅含 `pipeline`、`gateway`、`expert`、`join`、`relay`，无法表达前一层专家输出直接汇聚至下一层网关的链式拓扑，更无法完成模型全部解码层的完整闭环拆分；
2. **评测负载规模小且轨迹单窗定格**：前期 48 星仅使用 3 条自定义短提示词，且动态网络回放结束于 `trace_window_s = 180 s` 后即定格在最后一张快照，无法支撑覆盖 8 个标准基准数据集的多分钟连续动态测试；
3. **缺少拆分层剥离指标**：全模型 TTFT（Time To First Token，首 token 延迟）与 TPOT（Time Per Output Token，单 token 生成时延）混杂了前后未拆分普通流水线段的计算与环网传输耗时，无法直接对照拆分两层的理论规划时延；
4. **独立 PyTorch 容器显存/主存瓶颈**：每颗活跃容器需独立加载 CUDA（Compute Unified Device Architecture，统一计算设备架构）与 PyTorch 运行时（单星约 `300–450 MiB` VRAM（Video Random Access Memory，显存）与 `800–1600 MiB` RAM（Random Access Memory，随机存取存储器）），单张 8 GB 显卡最多容纳约 20 颗活跃星，无法直接运行 `60`–`90` 颗活跃星的全层拆分拓扑；
5. **环网 `release` 释放风暴隐患**：旧版 `satlab/inference/worker.py` 的 `release_join()` 未判断 `self.rank < self.count`，当末级阶段执行 `release` 时会向首阶段继续回发，形成环形无限释放消息风暴；
6. **大规模串行动态刷新耗时过长**：原 `opensn_controller.py` 逐条阻塞调用 `put_link_parameter` 并对每条链路单独执行 `docker exec ... ip link` + `tc qdisc` 校验，且逐容器经由 `docker exec` 安装 FIB（Forwarding Information Base，转发表）；在 48 星上单次刷新约 `489–611 ms`，在 140 星上最高飙升至 `5498.7 ms`（超过 `5000 ms` 轨道步长），造成持续路由失配与 TPOT 失真。

### 1.2 本次改造目标

1. **连续多拆分层与链式 `gateway_join` 架构**：扩展配置、规划器、`MixtralForCausalLM` 适配器、分布式工作进程与离线核验器，支持 `moe.layers: [l1, l2, ...]` 与 `moe.layers: all`，同时 100% 向下兼容旧字段 `moe.layer` 与历史归档；
2. **防泄漏论文 8 数据集接入与周期循环回放**：构建可复现的 8 基准数据集离线缓存脚本，严格区分离线激活概率校准集与在线评测集，实现按 `trace_window_s` 取模循环的动态轨迹回放（`trace_loop: true`）与顺序无排队提交（`workload_pacing: sequential`）；
3. **角色化内存配额与两拆分层剥离观测**：支持按角色设定容器限额（`role_limits`）并依据 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）`cgroup` v2 实测峰值标定；新增 `tools/analyze_spacemoe_benchmark.py`，独立输出纯拆分两层闭合耗时、纯网络占比与 DP（Dynamic Programming，动态规划）理论误差；
4. **可切换动态网络刷新模式**：支持 `network_apply_mode: serial | concurrent`，不破坏历史实验复现能力，同时将 48/120/140 星动态刷新耗时压降至 `60–270 ms`；
5. **路线 4 共享单 GPU 代理与全层拆分新星座**：实现 `execution_mode: shared_gpu_proxy` 独立实验组，严守“宿主机只算不转发、容器侧纯标准库无 PyTorch”纪律，并在 `5×24=120` 星（`TinyMixtral`）与 `7×20=140` 星（`TinyMoE`）零地球遮挡 $y_\Delta = 2$ 星座上完成完整 8 数据集端到端验证。

### 1.3 明确不做范围

- **不破坏任务一独立容器直跑模式**：`execution_mode: container_gpu` 继续作为默认执行模式保留，所有 7 星、9 星与 48 星历史配置及归档回归零破坏；
- **不做单星多专家同驻折叠变体**：严格保持论文主线“单颗活跃计算卫星至多承载 1 个网关或 1 个专家 FFN（Feed-Forward Network，前馈网络）”；
- **不改动 OpenSN（Open Satellite Network，开放卫星网络）上游源码**：`deploy/opensn/instance_spec.py` 的 Go 钩子在既有“无 GPU 挂载跳过 `/dev/dxg`”机制上天然兼容路线 4 纯标准库容器，本轮无需重新编译 `NodeDaemon`。

---

## 2. 方案设计与配置/接口变化

### 2.1 连续多拆分层与全层闭环拓扑（链式 `gateway_join` 角色）

在既有角色（`pipeline`、`gateway`、`expert`、`join`、`relay`）基础上，新增第六种角色 **`gateway_join`**，用于承载连续两个拆分层之间的衔接节点：它既作为前一层拆分 MoE（$\ell_{k-1}$）的合并节点（等待并加权汇总前一层被激活专家输出 + 前一层残差），又在同一容器内紧接着执行本层（$\ell_k$）的归一化、自注意力与 Top-$K$ 门控路由，将隐藏态与残差并发派发至本层专家星及下一合并节点。

```mermaid
flowchart LR
    subgraph Task1["任务一：48 星连续两层拆分（如 L8–L9）"]
        P1["S1: pipeline (L1–L7)"] --> G1["S2: gateway (L8 Attn+Router)"]
        G1 --> E1["L8 Experts (4/8 颗)"]
        G1 -.残差.-> GJ["S3: gateway_join (L8 Join + L9 Attn+Router)"]
        E1 --> GJ
        GJ --> E2["L9 Experts (4/8 颗)"]
        GJ -.残差.-> J1["S4: join (L9 Join + L10–L12)"]
        E2 --> J1
        J1 -.Token 回传.-> P1
    end
```

当 `moe.layers: all`（即所有 $L$ 层全部拆分，无未拆分普通流水线段）时，全部 $L$ 个阶段均采用 `gateway_join` 构成与 SpaceMoE 论文第 IV 节 100% 同构的**全层闭环**：
- **第 1 阶段网关（`rank = 1`，`is_first = True`）**：在首步前向时执行 `embed_tokens` + 第 1 层注意力与路由；在完成整环后接收第 $L$ 层专家输出与残差，执行第 $L$ 层合并 + 最终 `norm` + `lm_head` 生成下一 token，实现 `in_layer = L, out_layer = 1` 的无缝闭环；
- **第 $2 \dots L$ 阶段网关（`rank = k`）**：接收第 $k-1$ 层专家输出与残差（`in_layer = k-1`），合并后立即执行第 $k$ 层注意力与路由（`out_layer = k`）；
- **专家星**：全网共 $L \times I$ 颗独立专家星（`TinyMixtral` 为 $12 \times 4 = 48$ 颗，`TinyMoE` 为 $10 \times 8 = 80$ 颗），每颗仅承载单层单个 FFN（Feed-Forward Network，前馈网络）。

配置层面新增 `moe.layers`（支持整数列表 `[8, 9]` 或关键字 `"all"`），解析后统一归一化为 `moe.splits` 列表；若仅提供旧字段 `moe.layer: 9`，自动转换为单元素 `moe.splits`，保证 100% 向下兼容。

### 2.2 角色化内存限额、环网释放修复与循环轨迹回放

1. **角色化容器资源配额（`role_limits` / `proxy_limits`）**：
   - 在 `satlab/resources/limits.py` 中新增按节点角色优先级解析限额：`node_limits[sid]` > 角色限额（`role_limits[role]` / `proxy_limits` / `relay_limits`） > `container_limits`。
   - 新增 `worker_env` 字段，支持向推理容器统一注入 `CUBLAS_WORKSPACE_CONFIG=:16:8` 与 `PYTORCH_ALLOC_CONF=expandable_segments:False,max_split_size_mb:64`，收紧多进程共享 RTX 5060 时的显存保留池并保证多进程与单进程参考实现使用相同的 cuBLAS（CUDA Basic Linear Algebra Subprograms，CUDA 基础线性代数子程序库）GEMM（General Matrix Multiply，通用矩阵乘法）分块策略（消除 BF16（Brain Floating Point 16，16 位脑浮点数）下 1 ULP（Unit in the Last Place，末位精度单位）尾差）。
2. **修复环网 `release` 无限消息风暴（关键缺陷修复）**：
   - 旧版 `worker.py` 在 `release_join()` 中无条件向 `self.outgoing` 转发释放包；由于末级阶段的 `outgoing` 指向首阶段，导致单次请求结束触发数千至两万余条环网释放风暴。
   - 修复为仅在 `self.rank < self.count` 时向下游转发释放包，并将该层所有专家释放一次；实测 2 请求探测的 `release` 事件由上万条精确回落至 `24`（12 活跃星）与 `40`（20 活跃星）。
3. **动态轨迹循环取模回放与顺序评测调度**：
   - `satlab/simulation/replay.py` 支持 `trace_loop: true`：当 8 数据集运行时间超过 `trace_window_s`（`180 s`）时，回放器按 `trace_step_s`（`5 s`）无缝循环重放规划窗口内的全部轨道快照，并在 `network-events.jsonl` 记录 `cycle` 与 `trace_index`，既避免后期冻结在静态快照，又使实际经历的拓扑分布与规划期时间平均统计严格同分布；
   - `satlab/orchestration/experiment.py` 新增 `workload_pacing: sequential`（每条请求等待上一条完成后再提交，消除无关排队时延）与 `submit_timeout_s`（支持长跑批场景调大单请求控制面超时）；
   - `satlab/observability/verify.py` 适配 `gateway_join` 阶段校验、多拆分层 `moe_routes`/`moe_combines` 计数、`trace_loop` 多周期回放长度校验及路线 4 代理事件核验。

### 2.3 可切换动态网络刷新模式（`network_apply_mode: serial | concurrent`）

在 120/140 星压测中发现原有动态网络更新（`opensn_controller.py::apply()`）存在两大串行瓶颈：一是逐条同步调用 `put_link_parameter` 并对每条边分别 `docker exec` 执行 `ip link` 与 `tc`（Traffic Control，流量控制）校验（140 星 260 条边触发 520+ 次串行进程派生，耗时 ~`2420 ms`）；二是对全部卫星容器并发经由 `docker exec` 客户端/守护进程通道下发转发表（140 星耗时 ~`846 ms`）。

为此在 `network.yaml` 与 `satctl plan | up | run` 中新增可切换选项 **`network_apply_mode`**（默认 **`serial`** 以严格兼容历史基线，可选 **`concurrent`**）：

| 刷新阶段 | `serial`（默认历史模式） | `concurrent`（加速模式） |
| --- | --- | --- |
| 链路参数下发 | 逐条 `put_link_parameter` 同步阻塞 | `put_link_parameter_async` 批量异步投递 + `asyncio.gather` 汇总等待 |
| 链路生效校验 | 每条边两端各 `docker exec ip link` + `tc qdisc`（$4|E|$ 次子进程） | 缓存各容器主 PID（Process Identifier，进程标识符），每颗变动卫星并发 1 次 `nsenter -t <pid> -n` 批量 `ip -j link show` + `tc qdisc show` 校验（$\le N$ 次轻量直入命名空间） |
| 内核 FIB 下发 | `ThreadPoolExecutor` + `docker exec -i <cid> ip -batch -` | `ThreadPoolExecutor` + `nsenter -t <pid> -n ip -batch -` 绕过 Docker API（Application Programming Interface，应用程序编程接口）序列化开销 |
| 可观测性记录 | `network-events.jsonl` 记录 `apply_total_ms`、`fib_install_ms` | 额外记录 `network_apply_mode`、`links_apply_ms`、`fib_install_ms`、`apply_total_ms` |

### 2.4 路线 4 共享单 GPU 代理架构（`execution_mode: shared_gpu_proxy`）

为在单张 8 GB 显卡与 24 GiB WSL 内存内验证 120–140 星全层拆分，设计独立的路线 4 执行模式：

```mermaid
flowchart TB
    subgraph Host["WSL 宿主机（单张 RTX 5060）"]
        GPU["SharedGPUProxyServer 单进程<br/>1 份 CUDA 底座 + 1 份完整权重<br/>按卫星编号隔离 Module 与 KV Cache<br/>多线程 + 按需 CUDA Stream（只算不转发！）"]
    end

    subgraph OpenSN["OpenSN 真实容器网络（120/140 个独立 Linux 网络命名空间 + tc netem/tbf）"]
        GW1["网关容器 S_g1<br/>纯 Python 标准库代理（~21–29 MiB）"]
        R1["纯中继容器 Relay<br/>零 Python 进程（~7 MiB）"]
        EX1["专家容器 S_e1<br/>纯 Python 标准库代理（~15–17 MiB）"]
        GW2["下一层网关容器 S_g2<br/>纯 Python 标准库代理"]
    end

    GW1 <-- "1. UDS IPC（发送输入张量→取回注意力+路由结果）" --> GPU
    GW1 -- "2. 真实星间 TCP 多跳转发" --> R1
    R1 -- "3. 经受动态 ISL 传播时延/带宽/断链" --> EX1
    EX1 <-- "4. UDS IPC（发送专家输入→取回 FFN 输出）" --> GPU
    EX1 -- "5. 真实星间 TCP 多跳回传" --> GW2
    GW2 <-- "6. UDS IPC（合并残差 + 下一层注意力）" --> GPU
```

核心纪律与实现要点：
1. **宿主机引擎（[`satlab/inference/gpu_proxy_server.py`](../satlab/inference/gpu_proxy_server.py)）**：通过宿主机 UDS（Unix Domain Socket，Unix 域套接字）`state/gpu-proxy.sock` 监听请求，使用定长二进制帧协议（避免 JSON（JavaScript Object Notation，JavaScript 对象表示法）序列化张量拷贝）；按 `node_id` 索引独立子模块与逐请求 KV（Key-Value，键值）缓存字典，使用线程池 + 每个节点/请求按需 CUDA Stream 并发执行算子，**严格禁止在宿主机内部将某颗卫星的输出直接交给另一颗卫星**；
2. **容器侧代理（[`satlab/inference/proxy_worker.py`](../satlab/inference/proxy_worker.py)）**：纯 Python 标准库实现（`socket`、`struct`、`threading`、`http.server` 等），挂载 `state/gpu-proxy.sock` 且**不挂载 `/dev/dxg`**，经由 OpenSN 真实容器 TCP（Transmission Control Protocol，传输控制协议）网络收发隐藏态与残差，启动后通过运行时断言与单元测试验证进程 `sys.modules` 中不存在 `torch`/`transformers`/`numpy`；
3. **三笔账独立埋点**：每次代理算子调用精确记录 `ipc_ms`（UDS 端到端往返减去 GPU 计算时间）、`ipc_queue_ms`（宿主机等待排队时间）与 `gpu_compute_ms`（纯 GPU 执行时间），使得“纯 GPU 计算”、“IPC 代理开销”与“真实 OpenSN 星间网络传输”完全可分。

### 2.5 路线 4 全层拆分 $y_\Delta = 2$ 新星座几何设计

遵循 SpaceMoE 原论文轨道参数（$H = 550\text{ km}$、倾角 $i = 87.0^\circ$、含反向接缝 `seam: true`、PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）最大 LoS（Line-of-Sight，视距）角速率 `0.12 deg/s`、空间天气存活率 `0.95`），并满足**每层环形子网沿轨道方向保留 2 个槽位（$y_\Delta = 2$）**以及**全轨道周期（`5740 s`）全部候选边 100% 零地球遮挡**的几何约束：

设地球半径 $R_E = 6371\text{ km}$、轨道半径 $r = R_E + H = 6921\text{ km}$，无地球遮挡的星间最大视距弦长为：
$$d_{\max} = 2\sqrt{r^2 - R_E^2} \approx 5402.8\text{ km}$$
对于同轨相邻星（面内角距 $\Delta u = 360^\circ / N_y$）与邻轨相邻星（升交点赤经间距 $\Delta\Omega = \text{raan\_span\_deg} / N_x$、相位偏移 $\Delta u_F = 360^\circ F / (N_x N_y)$），选取 $\Delta\Omega = 15^\circ$、$F = 2$、$N_y = 2L$：

| 配置项 | `TinyMixtral`（12 层、4 专家） | `TinyMoE`（10 层、8 专家） |
| --- | --- | --- |
| 星座网格 $N_x \times N_y$ | **`5 × 24 = 120` 星** | **`7 × 20 = 140` 星** |
| 子网轨向槽位数 $y_\Delta = N_y / L$ | **`2`**（每子网 `5×2 = 10` 颗星） | **`2`**（每子网 `7×2 = 14` 颗星） |
| 活跃星 / 纯中继星分布 | `12` 网关 + `48` 专家 = **`60` 活跃** + `60` 中继 | `10` 网关 + `80` 专家 = **`90` 活跃** + `50` 中继 |
| 单子网专家候选冗余空间 | 除网关外 `9` 颗候选星选 `4` 专家（冗余 `5` 颗） | 除网关外 `13` 颗候选星选 `8` 专家（冗余 `5` 颗） |
| 轨道面中心对称性 | 奇数 $N_x=5$，中心轨道面 $x_c = 2$ 严格居中 | 奇数 $N_x=7$，中心轨道面 $x_c = 3$ 严格居中 |
| RAAN（Right Ascension of the Ascending Node，升交点赤经）跨度 / 间距 | `75.0°` / `15.0°`（Walker 相位 $F=2$） | `105.0°` / `15.0°`（Walker 相位 $F=2$） |
| 静态候选 ISL（Inter-Satellite Link，星间链路）数 | `216` 条 | `260` 条 |
| 全轨道周期地球遮挡率（`check_route4_proxy.py` 实测） | **`0 / 216`（0.00%）** | **`0 / 260`（0.00%）** |

---

## 3. 逐文件改动清单

以下列出相对基线提交 `bbbba2f` 新增与修改的全部 40 个代码/配置/测试文件及本轮新增文档：

### 3.1 核心平台与运行时模块

| 文件路径 | 变更类型 | 核心职责与改动内容 |
| --- | --- | --- |
| [`satlab/config.py`](../satlab/config.py) | 修改 | 支持 `moe.layers`（列表或 `"all"`）并向下兼容 `moe.layer`；新增 `execution_mode`、`proxy_limits`、`role_limits`、`trace_loop`、`workload_pacing`、`submit_timeout_s`、`worker_env`、`network_apply_mode` 校验与默认值解析 |
| [`satlab/cli.py`](../satlab/cli.py) | 修改 | 为 `plan`/`up`/`run` 新增 `--network-apply-mode {serial,concurrent}` 命令行覆盖参数 |
| [`satlab/planning/plan.py`](../satlab/planning/plan.py) | 修改 | 支持 `layers: auto`（全层拆分自动推导为全 1 序列）、多拆分层与 `execution_mode` 传递 |
| [`satlab/planning/strategies/spacemoe.py`](../satlab/planning/strategies/spacemoe.py) | 修改 | 扩展 `plan_pipeline_spacemoe` 支持任意连续多拆分层及全层闭环 `gateway_join` 放置；适配四策略（`spacemoe`/`rand_intra_cg`/`rand_intra`/`rand_place`）输出 `per_split_layer_metrics` 与 `surrogate_split_layers_total_ms` |
| [`satlab/models/adapters/mixtral.py`](../satlab/models/adapters/mixtral.py) | 修改 | 新增 `MixtralGatewayJoinStage`（支持普通中间 `gateway_join` 及全层闭环首节点 `is_first` 含 `embed_tokens` + 末层合并 + `norm`/`lm_head`）；优化按角色精简加载权重 |
| [`satlab/models/registry.py`](../satlab/models/registry.py) | 修改 | 注册 `gateway_join` 角色构建入口 |
| [`satlab/inference/worker.py`](../satlab/inference/worker.py) | 修改 | 支持 `gateway_join` 链式前向、残差与专家输出同步合并、`in_layer`/`out_layer` 事件埋点；**修复 `release_join()` 仅在 `rank < count` 转发以消除环网 `release` 风暴** |
| [`satlab/inference/scheduler.py`](../satlab/inference/scheduler.py) | 修改 | 适配全层闭环首节点完成 `norm + lm_head` 产出 token 后的步进调度与单请求 `meta` 元数据透传 |
| [`satlab/inference/gpu_proxy_server.py`](../satlab/inference/gpu_proxy_server.py) | **新增** | 路线 4 宿主机单进程共享 GPU 推理服务（UDS 二进制帧 RPC（Remote Procedure Call，远程过程调用）、单份权重、按节点逻辑隔离模块与 KV 缓存、多线程并发 CUDA 流、严禁内部跨星转发、`ipc_queue_ms`/`gpu_compute_ms` 统计） |
| [`satlab/inference/proxy_worker.py`](../satlab/inference/proxy_worker.py) | **新增** | 路线 4 卫星容器侧纯 Python 标准库代理进程（禁止导入 `torch`/`transformers`/`numpy`，经由 OpenSN 真实容器 TCP 收发隐藏态与残差，经 UDS 调用宿主机算子，记录 `ipc_ms` 并支持全部角色与全层闭环） |
| [`satlab/resources/devices.py`](../satlab/resources/devices.py) | 修改 | `shared_gpu_proxy` 模式下对所有卫星容器返回空 GPU 分配（跳过 `/dev/dxg` 挂载） |
| [`satlab/resources/limits.py`](../satlab/resources/limits.py) | 修改 | 新增 `role_limits` 与 `proxy_limits` 优先级解析逻辑 |
| [`satlab/resources/placement.py`](../satlab/resources/placement.py) | 修改 | 在路线 4 模式下标注代理卫星角色与宿主机共享 GPU 元数据 |
| [`satlab/orchestration/deployment.py`](../satlab/orchestration/deployment.py) | 修改 | 支持 `start_gpu_proxy()`/`stop_gpu_proxy()` 生命周期管理、UDS 目录只读/读写挂载、容器侧 `proxy_worker` 启动、`worker_env` 透传、每请求 `meta` 传递与 `cgroup` v2 `memory.peak` 自动采集归档 |
| [`satlab/orchestration/experiment.py`](../satlab/orchestration/experiment.py) | 修改 | 支持 `trace_loop` 循环回放线程与停止信号、`workload_pacing: sequential`、`submit_timeout_s`、以及 `down`/重建时安全停止 `gpu_proxy_server` |
| [`satlab/simulation/opensn_controller.py`](../satlab/simulation/opensn_controller.py) | 修改 | 实现可切换 `network_apply_mode: serial | concurrent`：异步批量 `put_link_parameter_async`、基于宿主机 `nsenter` 的单次批量 `ip -j link` + `tc qdisc` 校验、细粒度 `links_apply_ms`/`fib_install_ms`/`apply_total_ms` 事件埋点 |
| [`satlab/simulation/routing_policy.py`](../satlab/simulation/routing_policy.py) | 修改 | 支持 `nsenter -t <pid> -n ip -batch -` 并发批量安装内核 FIB（同步保留 `docker exec` 串行兼容路径） |
| [`satlab/simulation/replay.py`](../satlab/simulation/replay.py) | 修改 | 支持 `loop=True` 按轨道窗口循环取模回放并记录 `cycle` 与 `trace_index` |
| [`satlab/observability/events.py`](../satlab/observability/events.py) | 修改 | 扩展事件记录字段以支持 `gateway_join`、多拆分层层号、`ipc_ms`/`ipc_queue_ms`/`gpu_compute_ms` |
| [`satlab/observability/verify.py`](../satlab/observability/verify.py) | 修改 | 支持多拆分层、全层闭环、`gateway_join`、`trace_loop` 多周期回放及路线 4 代理运行归档的完整离线一致性审计 |

### 3.2 工具、测试与实验配置

| 文件路径 | 变更类型 | 核心职责与改动内容 |
| --- | --- | --- |
| [`tools/prepare_spacemoe_datasets.py`](../tools/prepare_spacemoe_datasets.py) | **新增** | 下载并离线缓存论文 8 个标准基准数据集（支持 `https://hf-mirror.com`），执行严格防泄漏校准/评测划分，生成标准多选/问答提示词 JSONL（JSON Lines，按行分隔的 JSON 格式）与含 SHA-256（Secure Hash Algorithm 256-bit，256 位安全散列算法）的 `manifest.json` |
| [`tools/analyze_spacemoe_benchmark.py`](../tools/analyze_spacemoe_benchmark.py) | **新增** | 汇总全模型与分 8 数据集指标、独立剥离计算“纯拆分两层”Prefill/热态 Decode 端到端与纯网络占比及 DP 误差、统计逐层明细、路线 4 `ipc_ms`/`gpu_compute_ms`、动态刷新耗时及分角色 `cgroup` 内存峰值 |
| [`tests/spacemoe/check_mixtral_adapter.py`](../tests/spacemoe/check_mixtral_adapter.py) | 修改 | 扩展验证连续 2 层链式与 4 层全闭环拆分与单进程整模型参考前向达到 `max_abs_diff = 0.0` |
| [`tests/spacemoe/check_spacemoe_plan_verify.py`](../tests/spacemoe/check_spacemoe_plan_verify.py) | 修改 | 扩展覆盖 2 层拆分规划、`role_limits`、`trace_loop` 循环回放校验及 `network_apply_mode` 解析 |
| [`tests/spacemoe/check_route4_proxy.py`](../tests/spacemoe/check_route4_proxy.py) | **新增** | 验证 `proxy_worker.py` 零第三方依赖纯标准库导入、20 节点 UDS 并发 CUDA 流全层拆分逐 token 等价性，以及 `5×24=120` 与 `7×20=140` 星座全周期零地球遮挡 |
| [`tests/moe/check_end_to_end_tokens.py`](../tests/moe/check_end_to_end_tokens.py) | 修改 | 自动在 `import torch` 之前继承归档 `scenario.json["worker_env"]["CUBLAS_WORKSPACE_CONFIG"]`，保证单进程参考模型与分布式容器使用一致的 cuBLAS 核 |
| [`examples/local-rtx4060-spacemoe-48sat/`](../examples/local-rtx4060-spacemoe-48sat/) | 新增 7 文件 | `activation-profile-tinymixtral-8bench.json`、`activation-profile-tinymoe-8bench.json`、`host-2layer-tinymixtral.yaml`、`host-2layer-tinymoe.yaml`、`experiment-2layer-tinymixtral.yaml`、`experiment-2layer-tinymoe-8e.yaml`、`workload-8bench-16tok.yaml` |
| [`examples/local-rtx4060-spacemoe-fullsplit/`](../examples/local-rtx4060-spacemoe-fullsplit/) | **新增目录（8 文件）** | `host-proxy.yaml`、`constellation-5x24-120sat.yaml`、`constellation-7x20-140sat.yaml`、`network.yaml`、`workload-8bench-12tok.yaml`、`experiment-tinymixtral-120sat.yaml`、`experiment-tinymoe-140sat.yaml`、`README.md` |
| [`docs/spacemoe-multilayer-route4-*.md`](121621-spacemoe-multilayer-route4-summary.md) | **新增 3 文档** | 精简总览（`summary.md`）、本改造说明（`changes.md`）与详细实验记录（`test-record.md`），并同步更新 [`docs/113010-configuration.md`](113010-configuration.md)、[`docs/121011-spacemoe-changes.md`](121011-spacemoe-changes.md) 与 [`README.md`](../README.md) |

---

## 4. 验证与实测结果摘要

全部离线单测、历史回归与真实容器端到端实验均在 WSL 2（Ubuntu 26.04 + RTX 5060）通过验证（详表见 [详细实验记录](121621-spacemoe-multilayer-route4-test-record.md)）：

1. **离线单元测试（6/6 全部通过）**：
   - `tests/spacemoe/check_mixtral_adapter.py`：单层、2 层链式、4 层全闭环均实现 `max_abs_diff = 0.0`；
   - `tests/spacemoe/check_spacemoe_plan_verify.py`：48 星单/双拆分层规划、`role_limits`、`trace_loop` 与 `network_apply_mode` 全部通过；
   - `tests/spacemoe/check_route4_proxy.py`：纯标准库静态/动态校验、20 节点 UDS 并发 CUDA 流逐 token 100% 等价、`120`/`140` 星全周期 `0` 地球遮挡全部通过；
   - `tests/resources/check_hetero_limits.py`、`tests/moe/check_plan.py`、`tests/moe/check_verify.py` 全部回归通过。
2. **历史归档兼容性回归（26/26 全部通过）**：
   - 对 7 星稠密（`20261130T022052Z-7s-c597c0f1`）、9 星单层 MoE 及异构资源（6 组归档）及 48 星单拆分层四策略（19 组归档）逐一执行 `./satctl verify`，全部通过零回归。
3. **任务一真实容器 8 数据集完整四策略与刷新对照（10 组完整归档，均通过 `./satctl verify` 与 65/65 逐 token 等价）**：
   - **动态刷新前后对比（`spacemoe`）**：`TinyMixtral`（L8–L9，12 活跃）刷新耗时 `489.4 → 60.1 ms`（`8.1×`），活跃 Prefill TTFT `2014.7 → 1337.6 ms`（`-33.6%`）；`TinyMoE`（L5–L6，20 活跃）刷新耗时 `611.3 → 62.6 ms`（`9.8×`），活跃 Prefill TTFT `1081.9 → 732.2 ms`（`-32.3%`），稳态 TPOT `223.0 → 209.8 ms`（`-5.9%`），纯拆分两层纯网络均值 `100.03 ms` vs DP `100.16 ms`（误差 `-0.13%`）；
   - **完整四策略对照（`concurrent` 模式，`spacemoe / rand_intra_cg / rand_intra / rand_place`）**：`TinyMixtral` 稳态 TPOT 为 `209.1 / 276.3 / 325.5 / 361.0 ms`（`1.73×`），纯拆分两层纯网络为 `99.7 / 160.4 / 193.8 / 240.2 ms`（**`2.41×`**）；`TinyMoE` 稳态 TPOT 为 `209.8 / 260.6 / 342.7 / 368.3 ms`（`1.76×`），纯拆分两层纯网络为 `100.0 / 140.9 / 198.9 / 243.2 ms`（**`2.43×`**）。
4. **任务二路线 4 真实容器全层拆分 8 数据集完整四策略（8 组完整归档 + 4 组压测归档，全部通过 `./satctl verify` 与 100% 逐 token 等价）**：
   - **`TinyMixtral` `5×24=120` 星（全 12 层，60 活跃 + 60 中继）**：四策略活跃 Prefill TTFT 为 `2839.1 / 4207.7 / 5737.8 / 18825.2 ms`（**`6.63×`**），稳态 TPOT 为 `386.1 / 533.5 / 657.3 / 1629.5 ms`（**`4.22×`**，vs DP 理论 `4.50×`）；四策略峰值 VRAM `3377–3821 MiB`，WSL 峰值内存 `4.06–4.14 GiB`，并发刷新均值 `180.2–184.6 ms`，中位 IPC `0.356–0.387 ms`，CPU（Central Processing Unit，中央处理器）中位负载 `1.0%–3.1%`；
   - **`TinyMoE` `7×20=140` 星（全 10 层，90 活跃 + 50 中继）**：四策略活跃 Prefill TTFT 为 `1662.3 / 3151.1 / 3816.8 / 8918.0 ms`（**`5.36×`**），稳态 TPOT 为 `376.2 / 563.0 / 702.3 / 1506.5 ms`（**`4.00×`**，vs DP 理论 `3.77×`）；四策略峰值 VRAM `1826–2097 MiB`，WSL 峰值内存 `4.58–4.64 GiB`，并发刷新均值 `234.1–248.4 ms`，中位 IPC `0.359–0.398 ms`，CPU 中位负载 `1.2%–3.6%`。

---

## 5. 兼容性、限制与复现入口

### 5.1 兼容性与已知限制

1. **默认行为完全向后兼容**：`execution_mode` 默认为 `container_gpu`，`network_apply_mode` 默认为 `serial`，`trace_loop` 默认为 `false`，`moe.layer` 单层语法持续受支持，既有配置无需修改即可原样运行；
2. **`concurrent` 模式宿主前提**：`nsenter` 快速通道需要宿主机以 `root`（`sudo ./satctl`）运行且容器 PID 位于同一宿主 PID 命名空间（标准 Linux 与 WSL 2 Docker 均默认满足）；若无法获取容器 PID，系统自动安全回退到 `docker exec`；
3. **数据集缓存不入库**：`runtime/datasets/spacemoe-8bench/` 位于 `.gitignore` 排除的 `runtime/` 目录下，首次在新环境复现需通过 `tools/prepare_spacemoe_datasets.py` 下载并校验 SHA-256；
4. **路线 4 宿主机 CPU/容器规模边界**：实测 `140` 星（`90` 活跃代理）总容器启动 + 建网仅约 `30 s`、回收 `40 s`、WSL 内存仅 `4.58 GiB`，若未来向 `300+` 星扩展，建议适当增大 `network_apply_mode: concurrent` 的并发工作线程数并继续监测 `apply_total_ms` 与 `trace_step_s` 的比值。

### 5.2 Git 提交序列与复现命令

| 提交哈希 | 提交内容摘要 |
| --- | --- |
| `4d420ca` | 连续多拆分层 `gateway_join`、角色化内存限额、循环轨迹回放、纯拆分层剥离分析工具，修复环网 `release` 风暴 |
| `537edfd` | 论文 8 数据集离线下载、防泄漏切分与标准提示词格式化脚本 `tools/prepare_spacemoe_datasets.py` |
| `4dd4add` | 8 数据集校准集激活概率统计文件与 48 星连续两层拆分实验配置 |
| `5829f4a` | 按 WSL `cgroup` v2 实测峰值标定 48 星连续两层拆分 `host-2layer-*.yaml` 配额 |
| `c961e56` | 路线 4 共享单 GPU 代理服务端、纯标准库容器代理、`y_delta=2` 全层拆分 120/140 星新星座与单元测试 |
| `df90a24` | `check_end_to_end_tokens.py` 自动继承 `CUBLAS_WORKSPACE_CONFIG` 保证单进程参考核一致 |
| `f2c2148` | 可切换动态网络刷新模式 `network_apply_mode`（`serial`/`concurrent`）及 CLI 覆盖支持 |

Windows 侧同步与 WSL 侧全套离线验证命令：

```powershell
# Windows PowerShell：同步代码到 WSL 运行副本
.\satellite-inference-main\scripts\satlab.ps1 sync
```

```bash
# WSL 终端（/home/satlab/satellite-inference）：运行全部离线单元测试
./runtime/worker/python/bin/python tests/spacemoe/check_mixtral_adapter.py
./runtime/worker/python/bin/python tests/spacemoe/check_spacemoe_plan_verify.py
./runtime/worker/python/bin/python tests/spacemoe/check_route4_proxy.py
python3 tests/resources/check_hetero_limits.py
python3 tests/moe/check_plan.py
python3 tests/moe/check_verify.py

# 任务一：48 星连续两层拆分（可切换 serial / concurrent 对比）
sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymixtral.yaml --network-apply-mode serial
sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymixtral.yaml --network-apply-mode concurrent
sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymoe-8e.yaml --network-apply-mode serial
sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymoe-8e.yaml --network-apply-mode concurrent

# 任务二：路线 4 共享单 GPU 代理全层拆分（120 星 / 140 星，默认 concurrent）
sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymixtral-120sat.yaml
sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymoe-140sat.yaml
```
