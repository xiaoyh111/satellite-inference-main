# satellite-inference 仓库构成与运作机制分析

**文档生成日期**：2026-11-30 21时 ｜ **最后一次修改日期**：2026-12-03 13时

> 本文面向第一次上手本项目的同学，目标是「看懂这个仓库是怎么组织的、它运行时到底在做什么」。
> 不追求逐行解释代码，而是建立一张可随时对照代码的地图。配套的**学习清单**见 [113011-learning-path.md](113011-learning-path.md)，**本机运行环境**见 [113010-WSL-ENVIRONMENT.md](113010-WSL-ENVIRONMENT.md)。
> 文中所有相对路径均以本文件所在目录 `local/` 为起点，项目本体一律以 `../satellite-inference-main/...` 表示。

---

## 1. 一句话定位

**这是一个研究「星间链路动态变化如何影响大模型推理延迟」的分布式推理平台。**

具体做法：把一个大模型（默认 Qwen3-0.6B，28 个解码层）按层切成若干段，每一段放进一个 Docker 容器当作一颗「计算卫星」；多颗卫星组成一条流水线接力推理，段与段之间通过虚拟网络上的 TCP 传输激活张量，最终 token 逐跳回传。星间链路的**时延 / 带宽 / 通断**会随时间（轨道位置）变化，平台用 Linux 的 `tc`（`netem` 加时延、`tbf` 限带宽）真实地施加到网络里，再测量 TTFT / TPOT 如何随之变化。

三个关键词：**流水线并行（pipeline parallelism）**、**星间链路仿真（link emulation）**、**推理时延测量（TTFT / TPOT）**。

---

## 2. 仓库的物理构成（三层）

当前 Git 仓库根目录是 `E:\Git\projects\satellite-inference-main\`（`main` 分支）。它刻意分成了两个语义不同的部分：

```
E:\Git\projects\satellite-inference-main\
├── satellite-inference-main\   # 项目本体：源码 + 配置 + 文档 + OpenSN 第三方源码
├── local\                      # 本机文档：学习笔记、环境说明（与本文件同层）
├── .gitignore / .gitattributes # 外层仓库的忽略规则与行尾约定
└── .git\                       # 唯一的一个 Git 仓库（在顶层）
```

- **`satellite-inference-main/`** 是与上游（`github.com/Hongjw393/satellite-inference`）保持一致的**项目本体**，实验运行的对象就是它。
- **`local/`** 是**只属于本机、不属于上游**的文档目录：本分析文档、`113011-learning-path.md`（学习清单）、`113010-WSL-ENVIRONMENT.md`（环境说明）。测试、分析工具和 Windows 便捷脚本已移到 `satellite-inference-main/tests/`、`tools/` 和 `scripts/`。
- 外层 `.gitattributes` 统一了行尾（源码 `LF`、`.ps1` 用 `CRLF`），`.gitignore` 排除了 `runtime/`、`models/`、`__pycache__/` 等运行时产物。项目本体内部还有一份更细的 `.gitignore`（同样排除 `runtime/` 与模型权重）。

> 理解这一分层很重要：**改项目本身 → 改 `satellite-inference-main/`；记文档/笔记 → 放 `local/`；测试、工具和可执行脚本 → 放 `satellite-inference-main/tests/`、`tools/`、`scripts/`。** 模型权重、Python 环境、运行记录只存在于 WSL 内，不进仓库。

### 项目本体的目录地图

```
satellite-inference-main/
├── satctl                      # shell 启动器：定位 Python 解释器并 exec `python -m satlab.cli`
├── pyproject.toml              # 包元数据、运行依赖（torch/transformers 等拆到 worker extra）
├── README.md                   # 主文档（快速开始 / 配置 / 结果 / 结构）
├── configs/
│   ├── base.yaml               # 公共默认值（时间窗口、并发、上下文等）
│   └── templates/              # 七类组件模板：experiment/host/model/constellation/network/node_profiles/workload
├── examples/
│   └── local-rtx4060-qwen3-7sat/   # 已验证的「单卡七星」示例（实验配置 + 请求）
├── docs/                       # architecture / configuration / partitioning / opensn-integration / reproduction
├── deploy/
│   ├── wsl/                    # WSL 环境安装脚本 + 锁定依赖清单（controller / worker 各一份）
│   ├── opensn/                 # OpenSN 构建脚本、Go overlay、系统服务脚本
│   └── worker/Dockerfile       # 原生 Linux 的 CUDA 推理镜像
├── satlab/                     # ★ 核心 Python 包（见第 4 节）
└── third_party/
    ├── opensn/                 # 固定版本的 OpenSN 仿真框架源码（Go + Python SDK）
    └── opensn-commit.json      # 记录固定的上游 commit（548b2433...）
```

---

## 3. 核心概念模型

在深入代码前，先建立四个心智模型。几乎所有模块都能用它们解释。

### 3.1 「卫星」= 一个 Docker 容器

每颗计算卫星 `S1..SN` 对应 OpenSN 创建的一个 Docker 容器（实例名 `satellite_<id>`）。容器里跑一个 `satlab.inference.worker` 进程，只加载属于自己那几层的模型权重和 KV cache。卫星编号是物理身份（`S1..SN`），与流水线顺序（`stage_order`）是两个概念——默认一致，但可以被规划器重排。

### 3.2 流水线并行：按层切段、段间传激活

模型的前向传播被切成 N 段连续的解码层区间：

```
请求 → S1(embedding + 层0..3) → S2(层4..7) → ... → S7(层24..27 + norm + lm_head) → token 回传 S1
```

- 首星（`rank==1`）额外负责 embedding 和**接收请求、调度**；
- 末星额外负责 RMSNorm + `lm_head`，算出下一个 token 后**逐跳回传**给首星；
- 中间星只做自己那几层，把输出激活张量通过 TCP 发给下游。

### 3.3 KV cache 留在「执行该层的卫星」上

每个请求的 KV cache（`transformers.DynamicCache`）保存在**执行对应层的那颗卫星**的进程内存里，key 是请求 ID。所以断链/切星都不需要搬 KV——因为每颗星的权重和它的 KV 是绑定在同一容器的。

### 3.4 链路是可变的，且是「真」施加到网络

星间链路的通断、时延、带宽不是纯数学模拟，而是**真实地**通过 Linux 流量控制作用在容器网卡上：

- `tc qdisc netem` → 加时延（`delay`）；
- `tc qdisc tbf` → 限带宽（`rate`）；
- 断开 → 把链路 `connect=0`（veth 置 DOWN）。

链路状态由「轨道位置 → 拓扑快照」推导而来，随时间变化，回放器按时间把这些变化逐条提交给 OpenSN。

---

## 4. 源码模块地图（satlab 包）

`satlab/` 是核心，按职责分八个子包。下面逐个说明「它是干什么的、关键文件、对外接口」。

### 4.1 入口与配置

| 文件 | 职责 |
| --- | --- |
| `cli.py` | argparse 命令入口。子命令：`configure / plan / up / run / orbit / verify / down / status / cut / restore / replay / generate / evidence`。`read_scenario()` 加载并 resolve 配置，`plan` 直接打印解析结果。 |
| `config.py` | 配置加载与解析的核心。`load_profile()` 递归合并 YAML/JSON（`extends` 继承 + `components` 引用六类组件），`resolve()` 校验字段、确定卫星数/层数/GPU/边/轨道、必要时调用规划器。也定义了 `RUNTIME / RUNS / ACTIVE` 等路径常量。 |

**配置模型**：一个实验 = 顶层 `experiment.yaml`，它 `extends` 公共默认值，用 `components` 引用 `host / model / constellation / network / workload / node_profiles` 六个文件；相对路径从**声明它的文件所在目录**解析。命令行参数（如 `--satellites`、`--strategy`）覆盖顶层。

### 4.2 编排（orchestration）

| 文件 | 职责 |
| --- | --- |
| `experiment.py` | **主协调器**。`freeze()` 把一次 run 的输入（配置、拓扑轨迹、切分计划、资源映射、输入哈希）归档到运行目录；`provision()` 建/复用部署；`run_workload()` 并发跑「网络回放」和「请求提交」；`execute()` 做命令分发 + 文件锁。 |
| `deployment.py` | 贴近 Docker/进程层。`validate_host()` 检查 OpenSN 产物、WSL GPU、镜像、MPS；`start_workers()` 起 OpenSN 服务并在容器内 `docker exec` 启动 worker 进程；`submit()` 通过 Unix socket 提交请求；`status()` 收集容器/进程/链路状态。 |

### 4.3 资源（resources）

| 文件 | 职责 |
| --- | --- |
| `devices.py` | `selectors()`：把 `gpu_pool`（轮询）或显式 `gpus`（按卫星编号）解析成每星一个 GPU 选择器；`validate_mode()`：校验 `shared / mps / mig` 三种共享模式。 |
| `nodes.py` | 数值/卫星数的校验工具（`integer`、`number`、`satellite_count`，上限 254）。 |
| `placement.py` | `resource_map()`：产出 `S1..SN → {host, gpu, mode}`，即「哪颗卫星跑在哪张物理 GPU 上」。 |

### 4.4 规划（planning）

| 文件 | 职责 |
| --- | --- |
| `planner.py` | 切分入口。`initial_layers()`：`auto` → 均分，否则手工层数；`choose()`：对 `profiled / orbit_aware / evaluate` 三种研究型策略做搜索。 |
| `plan.py` | `order_for()` 校验 stage 顺序（必须是 `S1` 开头的 1..N 排列）；`deployment_plan()` 把 `stage_order + layers` 展开成 `stages`（每段 `begin/end/next_node`）。 |
| `cost.py` | `traffic()`：按时间加权的**通信代价模型**（最短路传播时延 + 瓶颈带宽发送时间），并计算轨迹哈希；`load_hardware()`：读 `node_profiles.yaml` 得到每星算力/显存预算。 |
| `strategies/balanced.py` | 均分层数（余数往中间放）。 |
| `strategies/manual.py` | 手工层数校验（N 个正整数，和为总层数）。 |
| `strategies/orbit_aware.py` | `solve_order()`：**动态规划**求满足显存预算、优化目标下的最优连续层边界。 |

**策略语义**（`partition.strategy`）：

- `balanced`：均分层，默认。
- `manual`：显式给 `layers` 列表。
- `evaluate`：对给定 `layers + stage_order` 打分。
- `profiled / orbit_aware`：在候选 stage 顺序里搜索最优分层。

### 4.5 模型（models）

| 文件 | 职责 |
| --- | --- |
| `registry.py` | 模型架构注册表：`{"qwen3": ("...adapters.qwen3", "QwenStage")}`。`adapter_type()` 校验 `model_type` 并拒绝滑动窗口注意力（只支持 dense 全注意力 Qwen3）。 |
| `checkpoint.py` | `weight_sizes()`：**只读 safetensors 文件头**（不加载权重），按实际 dtype 估算每层/首尾权重字节数，供规划器算显存。 |
| `loader.py` | `Weights`：按 `weight_map` 从分片 safetensors 里只加载本段所需张量，先在 `meta` 设备建模块再赋值上 GPU（省显存）。 |
| `adapters/base.py` | `DecoderStage` Protocol：一段常驻的连续解码层的接口契约（`step()`）。 |
| `adapters/qwen3.py` | `QwenStage`：真正执行前向的类。`__init__` 只加载本段层 + （首星）embedding /（末星）norm+head / rotary；`step()` 做 prefill 或单步 decode，返回激活字节或末级 token。 |

> **扩展点**：新增模型架构 = 在 `adapters/` 实现一个 Stage + 在 `registry.py` 注册。新增切分算法 = 在 `planning/strategies/` 接入 `planner.py`。

### 4.6 推理运行时（inference）

| 文件 | 职责 |
| --- | --- |
| `worker.py` | **每颗星一个进程**。`serve()` 起 TCP listener（`10.251.0.<rank>:43106`），连到下游，`rank==1` 额外起 Unix socket 接请求；`peer()` 循环收发帧：`step`（前向）/ `token`（末级回传）/ `release`（释放 KV）。 |
| `scheduler.py` | **只有 rank==1 存在**。持 tokenizer，管理 `pending` 队列与 `active` 集合，控制 `max_active / max_pending`；`submit()` 接请求、`admit()` 放行 prefill、`reply_token()` 逐 token 驱动 decode，收尾发 `release` 并结算结果。 |
| `stage.py` | `build_stage()`：按 `config.json` 的 model_type 构造对应 Stage。 |
| `transport.py` | 星间帧协议：固定端口 `43106`、地址 `ip(rank)=10.251.0.<rank>`、`frame/send_frame` 分帧（8 字节头 `[header_len, payload_len]` + JSON 头 + 二进制载荷）。 |

### 4.7 仿真（simulation）

| 文件 | 职责 |
| --- | --- |
| `orbits.py` | `make_orbits()` 合成圆轨道（双轨道面）；`position()` 二体圆轨道位置；`tle_positions()` 用 SGP4 从 TLE 传播。 |
| `topology.py` | `make_edges()` 建候选边（`ring / ring_chord / custom`）；`geometry()` 算距离与地球遮挡；`from_positions()` 按建链门限 + 断链回差生成链路快照。 |
| `trace.py` | `snapshots()` 产出一串带时间戳的全量有效边快照（可来自圆轨道 / 外部 positions / TLE / 外部 link_trace）；`encode/emit` 输出。 |
| `routing_policy.py` | `next_hops()` Dijkstra 最短路（按传播时延）；`install_routes()` 用 `iproute2` 批量把转发表写进每个容器的内核路由。 |
| `replay.py` | `link_state()` 解析快照；`replay()` 按时间轴把每帧链路状态 `apply` 给控制器。 |
| `opensn_controller.py` | **OpenSN 唯一的接入点**。封装生命周期 API（建拓扑/启停实例）、官方 Python SDK（`put_link_parameter` 改链路）、内核观测校验、路由安装。 |

### 4.8 可观测性（observability）

| 文件 | 职责 |
| --- | --- |
| `events.py` | `append_event()` 带文件锁写 JSONL；`stage_event()` 同时写 `inference-events.jsonl` 与每星 `logs/S<n>.jsonl`；`collect()` 生成 `evidence.json`。 |
| `metrics.py` | `latency()` 算 `queue_ms / ttft_ms / tpot_ms`；`record_responses()` 追加响应并重算 `metrics.json`。 |
| `verify.py` | **离线验收**：核对实际加载层、逐请求生成步数、时间戳单调性、TTFT/TPOT 一致性、链路更新与轨迹是否吻合。 |

---

## 5. 端到端运作机制

下面是「一次完整 run 到底发生了什么」，按数据流串联所有模块。

### 5.1 配置解析：`satctl → load_profile → resolve`

1. `satctl`（shell）定位 `runtime/opensn/python`（不存在则退回 `python3`），`exec python -B -m satlab.cli`。
2. `cli.read_scenario()`：`load_profile()` 递归合并（`extends` 继承 → `components` 六类组件 → 顶层覆盖 → 命令行覆盖），`resolve()` 做最终校验与派生：
   - 读 `config.json` 拿 `num_hidden_layers`，`adapter_type()` 确认是支持的 dense Qwen3；
   - 确定卫星数、层数分配、GPU 选择器、候选边、默认 `switch_link`；
   - 若策略是 `profiled / orbit_aware / evaluate`，调用 `planner.choose()` 搜索分层。

`plan` 命令到此为止，把解析结果（含切分计划）以 JSON 打印出来——这是不碰 Docker/GPU、纯离线可跑的一步。

### 5.2 规划：轨道 → 拓扑 → 通信代价 → 分层

1. `trace.snapshots()` 从轨道（合成圆轨道 / TLE / 外部位置 / 外部链路轨迹）生成 0..120s、步长 5s 的**拓扑快照序列**。
2. `planning.cost.traffic()` 对每个时间窗口，用 `routing_policy.next_hops()` 重建最短路，算时间加权通信代价，同时算出轨迹哈希（用于后续一致性校验）。
3. `strategies.orbit_aware.solve_order()` 用动态规划，在「每星显存预算」约束下，求满足优化目标（`bottleneck / serial_prefill / serial_decode`）的连续层边界。

产出：`stage_order`（物理节点顺序）、`layers`（按该顺序每段层数）、`stages`（每段的区间/下游/内存/时间明细）。

### 5.3 部署：冻结输入 → OpenSN 建网 → 起 worker

1. `experiment.freeze()` 把输入归档到 `runtime/runs/<run-id>/`（`scenario.json`、`topology-trace.jsonl`、`partition-plan.json`、`resource-map.json`、`resolved-config.yaml`、`input-hashes.json`）。
2. `deploy.opensn.instance_spec.configure()` 生成 `satellite.json`（容器挂载清单 + GPU 映射 + WSL 标志）——这是 OpenSN Go 侧 overlay 读取的配置。
3. `opensn_controller.initial()`：
   - 通过 REST API（`127.0.0.1:18080`）导入拓扑（N 个 `satellite` 实例 + N-1 条 `vlink`），启停实例；
   - 给每个容器 `lo` 配 `10.251.0.<n>/32`（星间「总线」地址），给每条边配一个 `/30` 子网（`10.250.x.y`）；
   - 打开 veth、关掉 `rp_filter`，配 `netem/tbf` 初始参数，`install_routes()` 写入最短路转发表。
4. `deployment.start_workers()`：`service.sh` 用 `systemd-run` 起 `etcd`（12379）+ `NodeDaemon`（18080），再对每个容器 `docker exec` 启动 `python -m satlab.inference.worker <n>`，等 `/tmp/satellite.ready` 与 `submit.sock` 出现（超时 360s）。

关键设计：**容器内不重新安装推理环境**。WSL 模式把宿主 `/usr`、`/lib`、`/etc/ld.so.cache`、venv、模型目录、`/app/satlab` 只读挂进容器，容器只提供一个最小文件系统布局 + `/dev/dxg` GPU 直通。

### 5.4 推理请求生命周期（一个请求怎么走）

```
宿主 submit ──(unix socket)──▶ S1 Scheduler
                                │ tokenize + 排队(pending)
                                │ 放行(admit) → prefill
                                ▼
        S1.embedding + 层0..3 ──(TCP 激活)──▶ S2 层4..7 ──▶ ... ──▶ S7 norm+head
                                                                      │ 算出 token
        S1 ◀────────────────(token 逐跳回传)──────────────────────────┘
        S1 判断 EOS/长度 → 继续 decode 或 发 release 逐跳清 KV → 结算 TTFT/TPOT
```

关键细节（都在 `scheduler.py` / `worker.py` / `qwen3.py`）：

- **prefill**：`pos=0`，一次把整段 prompt 的 token 送进 pipeline，n=prompt 长度；
- **decode**：之后每步 `pos` 递增，只送一个新 token，n=1；
- 段间传的是**激活张量**（bf16，末级之前），末级只回传 1 个 int token；
- 每颗星维护 `self.cache[rid] = (期望位置, DynamicCache)`，位置对不上就报错（保证 KV 一致性）；
- 帧格式：`struct.pack("!II", hlen, plen) + JSON header + 二进制 payload`，header 上限 64KB、payload 上限 128MB。

### 5.5 动态链路与回放

1. `run_workload()` 先 `apply` 初始快照，写 `workload_origin` 事件作为时间原点；
2. 一个线程跑 `replay()`：按轨迹逐帧 `sleep` 到计划时刻 → `controller.apply(active, hold_ms)`；
3. `apply()` → `set_edge()`：用官方 SDK `put_link_parameter(connect, delay, bandwidth, loss)` 提交完整参数，再读内核 `ip link` 状态与两个 veth 的 `tc qdisc` 做**观测校验**（`matches_shape` 匹配延迟/带宽），每次更新记录「提交时间 / 观测时间 / 是否生效」；
4. 链路集合变化后，`install_routes()` 按新拓扑重算并写入每颗星的转发表（可配 `hold_ms` 切换保持时间）。

### 5.6 指标与校验

- `metrics.latency()`：`queue_ms`（收到→放行）、`ttft_ms`（收到→首 token）、`tpot_ms`（首 token 后相邻间隔均值，单 token 为 `null`）；
- 所有事件用 `time.monotonic_ns()` 单调时钟打点，跨星在同宿主机上可直接对齐；
- `verify.py` 离线重放：核对「实际加载层 == 切分计划」「每请求生成步数 == 事件数」「时间戳单调」「TTFT/TPOT 与 token 时间戳一致」「每次链路更新都被内核确认且与轨迹一致」。

---

## 6. 关键设计决策与技巧

1. **不重装环境的容器**：WSL 模式把宿主整套用户态只读挂进容器，避免在容器里重复下载 PyTorch/CUDA，冷启动和体积都大幅下降（见 `instance_spec.py`）。
2. **按需加载权重**：`checkpoint.py` 只读 safetensors 头算大小（规划用）；`loader.py` 每星只加载自己那几层（`meta` 设备 → GPU），其余权重根本不进内存。
3. **KV cache 与层同址**：KV 留在执行层的卫星，避免搬 KV 的复杂度；代价是「运行时重切分」需要权重迁移 + KV 搬移（文档明确列为未来工作）。
4. **单一 OpenSN 接入点**：`opensn_controller.py` 是唯一碰 OpenSN 的地方，其余代码只面向它的抽象（`edges / apply / current / inventory`），方便替换仿真后端。
5. **可复现性优先**：`input-hashes.json` 冻结输入哈希、`trace_sha256 / profile_sha256` 校验「规划后输入没变」、单调时钟 + 事件日志 + 离线 `verify`，让一次 run 可被事后完整复盘。
6. **两层身份分离**：`S1..SN`（物理卫星、GPU 绑定、容器）与 `stage_order`（流水线顺序）解耦，规划器可以只重排顺序或只改层数，分别做对照实验。

---

## 7. 依赖与外部组件

| 组件 | 角色 | 位置 / 版本 |
| --- | --- | --- |
| **OpenSN** | 虚拟网络仿真框架：把一台机器虚拟成「多实例 + 虚拟链路」，提供 REST API（18080）+ etcd（12379）+ Go 版 NodeDaemon | `third_party/opensn/`，固定 commit `548b2433...` |
| **Docker** | 容器运行时；每个卫星一个容器 | WSL 内 Docker Engine |
| **WSL2 + NVIDIA** | 运行宿主；`/dev/dxg` GPU 直通 | Ubuntu 26.04 + RTX 5060 |
| **PyTorch / Transformers / safetensors** | 推理栈（worker 环境） | torch 2.13.0+cu130、transformers 5.17.0、safetensors 0.8.0 |
| **uv** | 环境管理 | 0.12.23 |
| **Go + etcd** | 构建 NodeDaemon 及其状态存储 | Go 1.26.8、etcd 3.5.16 |
| **sgp4 / huggingface-hub / etcd3 / grpcio** | 控制器环境依赖（`deploy/wsl/controller-py312.txt`） | 版本锁定 |

OpenSN 的接入细节见 [`../satellite-inference-main/docs/113010-opensn-integration.md`](../satellite-inference-main/docs/113010-opensn-integration.md)：宿主机 = 一个 OpenSN Node，每个卫星容器 = 一个 Instance；平台通过生命周期 API 建网/启停实例、通过 Python SDK 更新链路、通过内核状态核对结果。

---

## 8. 一次 `run` 的完整时间线

```
satctl run --config <experiment.yaml>
 └─ cli.read_scenario            # 合并配置 + resolve（含规划）
     └─ execute("run")
         └─ provision(fresh=True)
             ├─ validate_host    # 检查 OpenSN / WSL GPU / 镜像 / MPS
             ├─ freeze           # 归档 scenario/trace/plan/resource/hash
             ├─ OpenSNController # 建网：容器、veth、IP、netem/tbf、路由
             └─ start_workers    # docker exec 起 N 个 worker 进程
         └─ run_workload
             ├─ apply 初始快照 + 写 workload_origin
             ├─ [线程1] replay：逐帧 apply 链路状态
             └─ [线程2] 按 arrival_ms 提交请求 → 收集响应
         └─ record_responses     # 写 responses.jsonl + metrics.json
```

之后可用 `satctl verify <run_dir>` 离线核对，用 `cat metrics.json / responses.jsonl` 看结果，用 `satctl status` 看容器/进程/链路，最后 `satctl down` 释放容器与显存。

---

## 9. 上手建议（衔接学习清单）

本机环境已装好、全流程已跑通（见 [113010-WSL-ENVIRONMENT.md](113010-WSL-ENVIRONMENT.md)）。建议按这个顺序把「概念地图」落成「肌肉记忆」：

1. **跑一遍建立体感**：`.\satellite-inference-main\scripts\satlab.ps1 plan`（看 28 层怎么分给 7 星）→ `.\satellite-inference-main\scripts\satlab.ps1 demo`（up → 两次 generate → down，对比冷/热 TTFT）。
2. **按数据流读代码**（与本文第 5 节一一对应）：
   `cli.py` → `config.py` → `experiment.py` → `deployment.py` → `opensn_controller.py` → `worker.py` → `scheduler.py` → `qwen3.py`。
3. **三个小实验**：改卫星数（`plan --satellites 5`）、改请求并发、`cut/restore` 断链对比延迟。
4. **读一次运行结果**：`runtime/runs/<run-id>/` 下的 `metrics.json / responses.jsonl / network-events.jsonl / inference-events.jsonl / partition-plan.json`。

完整的知识清单（计算机系统 / asyncio / LLM 推理 / 分布式 / 网络 / Docker / 轨道 / OpenSN）见 [113011-learning-path.md](113011-learning-path.md)，其中明确标注了「可以先不学的」（Go 源码、CUDA kernel、SGP4 推导等先当黑盒）。

---

## 10. 术语速查

| 术语 | 一句话解释 |
| --- | --- |
| 卫星 / Instance | 一个 Docker 容器 + 一个 worker 进程，承载一段模型层 |
| stage / 阶段 | 流水线中的一段连续层区间 |
| prefill | 一次性把整段 prompt 过一遍模型 |
| decode | 之后每步只生成一个新 token |
| KV cache | 注意力历史 K/V，按请求留在执行层所在卫星 |
| TTFT | 入口卫星收到请求 → 首个 token 返回（含排队） |
| TPOT | 首 token 之后相邻 token 的平均间隔 |
| 拓扑快照 | 某一时刻所有链路通断 + 时延 |
| netem / tbf | Linux 流量控制：加时延 / 限带宽 |
| 建链门限 / 回差 | 距离小于阈值才连链路 / 断开时额外容忍的缓冲 |
| OpenSN | 把单机虚拟成多节点 + 虚拟链路的仿真框架 |
| FIB / 转发表 | 内核路由表，平台用集中式最短路写入 |
