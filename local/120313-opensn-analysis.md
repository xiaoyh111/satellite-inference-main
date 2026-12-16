# OpenSN 分析与使用指南

**文档生成日期**：2026-12-03 13时 ｜ **最后一次修改日期**：2026-12-03 13时

> 本文解释 `satellite-inference` 所依赖的第三方仿真框架 **OpenSN**：它是什么、内部怎么运作、在本项目里起什么作用、以及怎么用它。
> 源码位置：`../satellite-inference-main/third_party/opensn/`（固定在上游 commit `548b243355c61d62ef06d7cca53c018b1ec8ac00`，MIT License）。
> 阅读建议：先看「一、简要解释」建立直觉，再按需读「三、完整分析」与「四、如何使用」。

---

## 一、简要解释（TL;DR）

**OpenSN（Open Satellite Network，开源卫星网络仿真框架，上游仓库为 `OpenSN-Library/OpenSN-Library`）是一个「把若干台物理机虚拟成一个由卫星节点和星间链路组成的网络」的平台。**

它的核心能力只有三件事：

1. **造节点**：把卫星、地面站等抽象成一个个 Docker 容器（OpenSN 里叫 Instance，实例），由后台服务 `NodeDaemon` 帮你创建/启动/停止/删除。
2. **连链路**：在任意两个实例之间拉一条虚拟链路（Link），底层用 Linux 的 veth（Virtual Ethernet，虚拟以太网设备）对 + 网桥（bridge）实现，跨物理机时用 VXLAN（Virtual eXtensible Local Area Network，虚拟可扩展局域网）。
3. **改链路特性**：动态修改每条链路的四个参数——**通断（connect）、时延（delay）、丢包（loss）、带宽（bandwidth）**，底层用 Linux 流量控制工具 `tc`（traffic control，流量控制）的 `netem`（Network Emulator，网络仿真器）和 `tbf`（Token Bucket Filter，令牌桶过滤器）真实地施加到内核网络栈上。

所有状态（有哪些节点、有哪些实例、有哪些链路、链路参数是什么）都存在 **etcd**（一个分布式键值存储）里；`NodeDaemon` 通过监听（watch）etcd 的键变化，把这些「期望状态」翻译成对 Docker 和内核网络的真实操作。使用者通过一套 **REST API（Representational State Transfer，表述性状态转移）** 或一个 **Python SDK（Software Development Kit，软件开发工具包）** 来读写这些状态。

**一句话总结：OpenSN = etcd（状态中枢）+ NodeDaemon（执行引擎）+ Docker（造节点）+ netlink/tc（造链路）+ REST/SDK（控制入口）。**

在本项目中，`satellite-inference` 把 OpenSN 当作「**可动态改时延/带宽的虚拟网络基础设施**」来用：它只借用 OpenSN 的 Instance（容器）和 Link（链路整形），而把容器里跑什么（大模型 worker）、路由怎么装（自己的最短路算法）全部自己做主。

---

## 二、它是什么：定位与作用

### 2.1 定位

OpenSN 属于 **网络仿真（network emulation）** 而非纯模拟（simulation）工具：

- **模拟（simulation）**：用数学公式推演网络行为，速度快但不承载真实流量；
- **仿真（emulation）**：把真实的应用/协议跑在**被限制过的真实内核网络**上，流量是真的，时延/带宽是真的，只是底层拓扑是虚拟的。

OpenSN 属于后者——它在真实 Linux 内核里创建真实的网络设备和排队规则，因此跑在容器里的程序（比如本项目的大模型推理 worker）**无需任何改造**，就能感受到「链路断了」「时延变高」「带宽变窄」的真实效果。这正是 `satellite-inference` 研究「星间链路变化如何影响推理延迟」所需要的。

### 2.2 作用（它帮我们解决什么问题）

| 诉求 | OpenSN 提供的答案 |
| --- | --- |
| 把 N 颗「卫星」跑在一台/多台机器上 | 每颗卫星 = 一个 Docker 容器（Instance），由 `NodeDaemon` 统一管理 |
| 卫星之间要能互相通信 | 任意两实例间建 `vlink`（veth+bridge），分配 IP |
| 星间链路时延/带宽要随轨道变化 | 用 `put_link_parameter` 动态下发 `delay/bandwidth/loss/connect`，`tc` 立即生效 |
| 断链/重连 | `connect=0/1` 控制网桥 up/down |
| 多台物理机协同仿真超大星座 | master/servant 多节点架构 + VXLAN 跨机链路 |
| 需要一个统一控制入口 | REST API + Python SDK |

### 2.3 本项目只用到了它的一小部分

`satellite-inference` **没有**使用 OpenSN 自带的参考节点镜像（`satellite-router`/`ground-station`，它们内置 FRR 路由套件）和轨道传播编排器（`Standard/`），而是：

- 用 OpenSN 创建 7 个 `satellite` 类型容器 + 若干条 `vlink`；
- 用 OpenSN 的 `put_link_parameter` 动态改每条链路的时延/带宽/通断；
- 容器里跑**自己的** `satlab.inference.worker`，路由由**自己的** `routing_policy.py` 计算并写入容器内核转发表（FIB，Forwarding Information Base，转发表）。

也就是说，OpenSN 在这个项目里被当成一块「**可编程的虚拟二层网络 + 容器生命周期管理**」积木，而不是完整的卫星仿真解决方案。

---

## 三、完整分析

### 3.1 总体架构

```
                       ┌────────────────────────────────────────────┐
  控制面               │  REST API (gin, 默认 :8080/本项目 :18080)   │
  （你的代码/脚本）      │  Python SDK (EmulatorOperator)             │
   ────────────────────┴───────────────┬────────────────────────────┘
                                        │ 读写
                                        ▼
                          ┌──────────────────────────┐
                          │   etcd (分布式键值存储)    │  ← 唯一的「事实来源」
                          │  /nodes /node_*/instances │
                          │  /node_*/links /...       │
                          └──────────────────────────┘
                                        │ watch（监听变化）
                                        ▼
                 ┌──────────────────────────────────────────────┐
  执行引擎        │  NodeDaemon（Go 二进制，每台物理机跑一个）       │
  （数据面）       │   ┌ InstanceManagerModule → Docker 增删容器   │
                 │   ├ LinkManagerModule      → netlink 建/拆链路 │
                 │   ├ LinkParameterModule    → tc netem/tbf 整形 │
                 │   ├ ConfigWriteModule      → 写配置文件进容器   │
                 │   ├ MasterNodeModule       → HTTP 服务         │
                 │   └ MonitorModule(可选)     → InfluxDB 指标     │
                 └──────────────┬───────────────────────────────┘
                                │ docker API / netlink / tc
                                ▼
                 ┌──────────────────────────────────────────────┐
  数据面          │  Docker 容器(实例) + Linux 网桥/veth/VXLAN + tc │
                 └──────────────────────────────────────────────┘
```

关键设计：**控制器与执行引擎解耦，靠 etcd 做异步消息总线**。你写 etcd 一个键，对应主机上的 `NodeDaemon` 模块 watch 到变化后，自己把「期望状态」落成真实的 Docker/网络操作。这天然支持「一次下发、多机各自执行」。

### 3.2 核心概念：Node / Instance / Link / 参数

| 概念 | 含义 | 对应实体 |
| --- | --- | --- |
| **Node（节点）** | 一台物理机。`node_index` 从 0 开始分配，0 号即 master。 | 一个 `NodeDaemon` 进程 |
| **Instance（实例）** | 网络里的一个端点（卫星/地面站/终端），本质是一个 Docker 容器。 | 容器 `type_instanceID` |
| **Link（链路）** | 两个实例之间的一条（可整形）连接。 | 网桥 + 一对 veth / VXLAN |
| **TypeConfig（类型配置）** | 每种实例类型对应一个镜像 + 资源限额 + 环境变量。 | `emulation_config` |
| **Parameter（链路参数）** | 每条链路的 4 个整形参数：`connect/delay/loss/bandwidth`。 | etcd 键 |

实例容器在 OpenSN 侧有几个固定特征（见 `daemon/pkg/module/instance_module.go` 的 `CreateContainer`）：

- 容器名固定为 `<type>_<instanceID>`；
- `NetworkMode: none`（**没有默认网络**，完全由 OpenSN 用 veth 手动接线）；
- `Privileged: true`（特权容器，允许操作网络命名空间）；
- 每个实例被钉（pin）到一个 CPU 核心（`CpusetCpus`），并按 `nano_cpu`/`memory_byte` 限额资源；
- 挂载一个共享目录 `/share`（宿主机 `MountShareData`）。

### 3.3 源码结构

```
third_party/opensn/
├── LICENSE / Makefile           # MIT 许可；顶层构建脚本（make build 全量构建）
├── daemon/                      # ★ 核心：NodeDaemon（Go）
│   ├── main.go                  # 入口：初始化 → 起各模块 → 等信号
│   ├── config/                  # config.json 解析（端口/网卡/etcd/influxdb 等）
│   ├── model/                   # 数据模型：Instance / Link / Node / Position / EmulationConfig
│   ├── model/ginmodel/          # REST 请求/响应结构体
│   ├── pkg/
│   │   ├── module/              # 各后台模块（watch etcd → 执行动作）
│   │   ├── link/                # 链路实现：vlink / fplink / mplink
│   │   ├── handler/             # REST API 处理函数（gin）
│   │   ├── arranger/            # 把实例调度到有剩余容量的节点
│   │   ├── synchronizer/        # etcd 读写封装
│   │   └── initializer/         # 启动初始化（分配 node_index、探测网卡）
│   ├── utils/                   # etcd / docker / influxdb 客户端封装
│   └── share/                   # key（etcd 键名）、dir、signal、static（Web 前端）
├── TopoConfigurators/
│   ├── opensn/                  # ★ Python SDK：EmulatorOperator + model + synchronizer + const
│   └── Standard/                # 上游参考编排器：读 TLE 轨道 → 算位置/时延 → 周期性改链路参数
├── container-base/              # 上游参考节点镜像：build-base / ground-station / satellite-router（内置 FRR）
└── dependencies/                # 附带的 code-server 镜像
```

### 3.4 NodeDaemon 的模块与工作流程

`main.go` 启动后，按顺序创建并运行这些模块（每个都是一个 watch etcd 的 goroutine）：

| 模块 | 监听的 etcd 键 | 做什么 |
| --- | --- | --- |
| `InstanceManagerModule` | `/node_<n>/instances` | 对比新旧实例，调用 `CreateContainer / StartContainer / StopContainer / RemoveContainer` |
| `LinkManagerModule` | `/node_<n>/links` | 对比新旧链路，调用 `Create / Enable / Disable / Destroy`（网桥+veth） |
| `LinkParameterModule` | `/node_<n>/link_parameter` | 对比新旧参数，调用 `SetParameters`（tc 整形） |
| `ConfigWriteModule` | `/instance_config/node_<n>` | 把「拓扑信息」JSON 写到宿主机目录，供容器内程序读取 |
| `MasterNodeModule` | （仅 master） | 起 gin HTTP 服务，暴露 REST API + Web 前端 |
| `MonitorModule` | （可选） | 采集资源指标写 InfluxDB（时间序列数据库） |

工作流程举例（**改一条链路的时延**）：

1. 你调用 `EmulatorOperator.put_link_parameter(node_index, link_id, {"delay": 5000, ...})`；
2. SDK 把参数 JSON 写入 etcd 键 `/node_<n>/link_parameter/<link_id>`；
3. 那台机器上的 `LinkParameterModule` watch 到变化；
4. 取出旧参数，解析出该链路（`vlink`），调用 `VethLink.SetParameters(old, new)`；
5. `SetParameters` 发现 `delay` 变了（dirty），用 netlink 把 `netem` 队列规则（qdisc）替换到两个 veth 上；
6. 内核立即对经过该链路的数据包施加新时延——**无需重启任何东西**。

### 3.5 链路如何被创建与整形

这是 OpenSN 最核心、也最值得理解的部分（`daemon/pkg/link/virtual_link.go`）。

**链路类型**（`link_parser.go` 里注册）：

- `vlink`（virtual link，虚拟链路）：纯软件实现，两端都是容器；
- `fplink`（fixed physical link，固定物理链路）：一端绑定真实物理网卡；
- `mplink`（multiplex physical link，复用物理链路）：本仓库中是空壳（stub）。

`satellite-inference` 只用 `vlink`。

**`vlink` 的创建（同机）**：

1. `Create()`：建一个 Linux **网桥**（bridge），名字就是 `link_id`，并 `up`；
2. `Enable()` → `enableSameMachine()`：对链路两端各建一个 **veth 对**，一端命名为 `<link_id>-0` / `<link_id>-1` 挂在网桥上，另一端（peer）塞进对方容器的网络命名空间（用容器 PID 定位）；
3. `SetParameters({}, parameter)`：给两个 veth 套上初始的 `netem`（时延/丢包）和 `tbf`（带宽）队列规则。

**`vlink` 的跨机（VXLAN）**：当两端 `node_index` 不同，`enableCrossMachine()` 改为建 **VXLAN** 隧道（UDP 端口 4789，VNI 用 `LinkIndex`）把两端网桥连通，同样套上 tc 整形。

**四个链路参数的语义与落点**（`SetParameters`）：

| 参数 | 含义 | 落点 | 单位 |
| --- | --- | --- | --- |
| `connect` | 通断（0=断，1=连） | 网桥 `LinkSetUp` / `LinkSetDown` | 0/1 |
| `delay` | 单向时延 | `netem` 的 `Latency`（代码里 `+1` 微秒） | **微秒（µs）** |
| `loss` | 丢包 | `netem` 的 `Loss`（代码里 `value/100`） | 百分比相关 |
| `bandwidth` | 带宽上限 | `tbf` 的 `Rate`（同时 `Limit`=value、`Buffer`=value/8） | **字节/秒（bytes/s）** |

> ⚠️ **重要坑点**：`bandwidth` 参数直接赋给 netlink TBF 的 `Rate` 字段，而该字段是**字节/秒**，不是常见的比特/秒。所以 `satellite-inference` 的 `opensn_controller.py` 里显式做了换算：`bandwidth = round(rate_mbps * 1e6 / 8)`，把「兆比特/秒」转成「字节/秒」再下发。你在自己使用 SDK 时也要注意这个单位。

**`DefinitionFrac` 字段**：`VirtualLinkParameterMap` 里每个参数还带 `MinVal / MaxVal / DefinitionFrac / DefaultVal`，这是给 Web 前端做数值显示/校验用的元数据（例如 `delay` 的 `DefinitionFrac=1e9` 表示 UI 按纳秒展示），**实际落盘用的是原始值**，两者不完全一致属上游遗留。

### 3.6 REST API 一览

路由全部注册在 `daemon/pkg/module/master_node_module.go` 的 `RegisterHandlers`，前缀 `/api`。核心端点（本项目实际用到的加粗）：

| 方法+路径 | 作用 |
| --- | --- |
| `GET /api/platform/status` | 平台就绪探测（SDK 初始化时调用） |
| `GET /api/platform/address/etcd` | 返回 etcd 地址/端口（SDK 初始化时调用） |
| `POST /api/emulation/update` | **配置实例类型**（镜像/环境变量/资源限额） |
| `POST /api/emulation/topology` | **一次性导入拓扑**（实例列表 + 链路列表） |
| `POST /api/emulation/start` | **启动仿真**（把所有实例 `Start=true`、链路 `Enable=true`） |
| `POST /api/emulation/stop` | 停止仿真 |
| `POST /api/emulation/reset` | 清空所有实例与链路 |
| `GET /api/instance/` | **列出所有实例**（SDK/本项目 inventory 用） |
| `GET /api/link/` | 列出所有链路 |
| `GET /api/link_parameter/` | 列出所有链路参数 |
| `POST /api/link_parameter/:node_index/:link_id` | 更新某条链路参数（等价于 SDK 的 `put_link_parameter`） |
| `GET /api/node/` | 列出节点 |
| `GET /api/position/:instance_id` / `POST ...` | 查询/写入实例位置 |
| `/api/webshell/*`、`/api/file/*`、`/api/database/*`、`/api/resource/*` | 附加功能：Web 终端、文件上传、键值数据库、资源监控 |

所有响应统一为 `{"code": 0, "msg": "...", "data": ...}` 结构（`JsonResp`），`code==0` 表示成功。

### 3.7 Python SDK（EmulatorOperator）

位于 `TopoConfigurators/opensn/operator/emulator_operator.py`，是本项目直接依赖的类。

**初始化**（`EmulatorOperator(addr, port)`）：
1. `GET /api/platform/status` 探测平台就绪；
2. `GET /api/platform/address/etcd` 拿 etcd 地址；
3. 建立 `etcd3` 客户端直连 etcd（**大部分操作不走 HTTP，而是直接写 etcd**）；
4. 创建一个线程池（默认 128 线程）用于异步操作。

**关键方法**：

| 方法 | 作用 |
| --- | --- |
| `get_instance / get_instance_map` | 查实例 |
| `get_link / get_link_map` | 查链路 |
| `get_node / get_node_map` | 查节点 |
| `put_link_parameter(node_index, link_id, parameter)` | **改链路参数（本项目核心调用）** |
| `put_link_parameter_async(...)` | 异步版 |
| `put_instance / put_instance_async` | 写实例 |
| `enable_link_between(...)` | 在两实例间建链路并写实例连接关系 |
| `disable_link_between(...)` | 拆除两实例间链路 |
| `put_position / get_position` | 写/读实例位置 |
| `put_emulation_config` | 写仿真配置 |
| `put_instance_config(...)` | 写「拓扑信息配置」到容器（供内置镜像的 FRR 消费） |

`put_link_parameter` 的实现非常薄：它只是把参数 JSON 写到 etcd 键 `/node_<n>/link_parameter/<link_id>`（见 `synchronizer/sync_link.py`），剩下的交给 `NodeDaemon` 的 `LinkParameterModule`。**这解释了为什么本项目 `opensn_controller.py` 在调用 SDK 后还要自己读内核 `tc qdisc` 做「观测校验」——因为 SDK 只保证「写进去了」，不保证「数据面已经生效」。**

### 3.8 etcd 数据模型

etcd 是 OpenSN 的「单一事实来源」。键名约定在 `daemon/share/key/data_keys.go`（Go 侧）与 `TopoConfigurators/opensn/const/etcd_key.py`（Python 侧）：

| 键 | 内容 |
| --- | --- |
| `/nodes/<index>` | 节点信息（`free_instance`、CPU 核数、IP/MAC 等） |
| `/node_<n>/instances/<id>` | 实例信息（镜像、资源、连接关系、`start` 状态） |
| `/node_<n>/links/<id>` | 链路信息（两端、类型、地址、参数初始值、`enable`） |
| `/node_<n>/link_parameter/<id>` | 链路参数（connect/delay/loss/bandwidth） |
| `/emulation_config` | 类型配置（每类实例的镜像+资源限额）与 `running` 状态 |
| `/instance_config/node_<n>/<id>` | 写给容器内程序的「拓扑信息」JSON |
| `/position/<instance_id>` | 实例位置（经纬高） |
| `/next_node_index`、`/next_link_index` | 自增序号（分配 node_index / link_index 用，用 etcd 事务 STM 保证唯一） |

对状态更新，Go 侧大量使用 etcd 的 **STM（Software Transactional Memory，软件事务内存）**（`concurrency.NewSTM`）实现「读-改-写」的原子性。

### 3.9 本项目中 OpenSN 被改了什么

`satellite-inference` 没有改 OpenSN 源码，而是在**构建期用一个 Go overlay 打了两个补丁**（见 `../satellite-inference-main/deploy/opensn/instance_spec.py`）：

1. **给容器加挂载和 GPU**：在 `instance_module.go` 的 `ContainerCreate` 前插入一段 `GO_HOOK`，当实例类型是 `satellite` 时，读取宿主机 `config/satellite.json`，把模型目录、代码目录（`/app/satlab`）、运行目录（`/state`）、Python 环境、以及 GPU 设备（WSL 用 `/dev/dxg`，原生 Linux 用 NVIDIA 设备请求）追加到 `HostConfig.Binds / Devices / DeviceRequests`。这是 OpenSN 原生「只给空容器」和本项目「容器里要跑大模型推理」之间的桥。
2. **把监听地址从 `0.0.0.0` 改成 `127.0.0.1`**：`listener.go` 里把 `master_node_module.go` 的监听地址改成只绑本机回环，避免把控制端口暴露到局域网。

`instance_spec.py` 的 `build()` 生成 `overlay.json`（`{"Replace": {...}}`），`install.sh` 用 `go build -overlay` 在编译时应用这两个替换。此外 `configure()` 运行时生成 `satellite.json`，把「每个 `S<n>` 挂载哪些目录、绑定哪张 GPU」交给上面的 hook 消费。

### 3.10 satellite-inference 是如何用 OpenSN 的

把上面的点串起来，本项目的集成边界是（详见 `../satellite-inference-main/satlab/simulation/opensn_controller.py`）：

1. **启动宿主服务**：`deploy/opensn/service.sh` 用 `systemd-run` 起 `etcd`（127.0.0.1:12379）和 `NodeDaemon`（127.0.0.1:18080）。
2. **配置类型**：`api("emulation/update", {"satellite": {image, container_envs, resource_limit}})`。
3. **导入拓扑**：`api("emulation/topology", topology_spec())`，声明 N 个 `satellite` 实例 + N-1 条 `vlink`。
4. **启动实例**：`api("emulation/start")`，OpenSN 创建/启动 N 个容器。
5. **容器内配置 IP/路由**：`opensn_controller.initial()` 给每个容器 `lo` 配 `10.251.0.<n>/32`（星间总线地址），给每条边的两个 veth 配 `/30` 子网，关掉 `rp_filter`，然后 `install_routes()` 用 `iproute2` 批量写入集中式最短路 FIB。
6. **起 worker**：`deployment.start_workers()` 对每个容器 `docker exec` 启动 `python -m satlab.inference.worker <n>`。
7. **动态改链路**：`replay.py` 按时间轴调用 `controller.apply()` → `set_edge()` → `sdk.put_link_parameter(...)`，然后读内核 `ip link` + `tc qdisc` 观测校验生效，再重装路由。

> 关键点：**OpenSN 负责「容器 + 二层链路 + 链路整形」，satellite-inference 自己负责「三层路由 + 应用进程 + 推理调度」**。OpenSN 自带的内置镜像（FRR 路由器）和轨道编排器（Standard）本项目一概不用。

---

## 四、如何使用

### 4.1 通用使用流程（上游视角，独立于本项目的用法）

如果你想抛开 `satellite-inference`、单独用 OpenSN 搭一个卫星网络仿真，标准步骤是：

```text
① 构建/启动 NodeDaemon（需要 Go、Docker、etcd）
② 通过 REST 配置「实例类型」（镜像 + 资源限额）
③ 通过 REST 一次性导入拓扑（实例 + 链路）
④ 启动仿真（OpenSN 建容器、建链路）
⑤ 运行你的「拓扑配置器」（循环：算轨道位置 → 算时延 → put_link_parameter 改链路）
⑥ 停止 / 复位仿真
```

上游的参考实现就是 `TopoConfigurators/Standard/main.py`：它每隔 5 秒读一次 TLE（Two-Line Element set，双行轨道根数）算每颗卫星位置（用 ephem），算两两距离 → 传播时延，选地面站最近的卫星做切换（handover），然后 `put_link_parameter` 下发 `delay/bandwidth/loss/connect`，并用 `put_instance_config` 把拓扑信息写进内置的 FRR 路由镜像。**这是理解 OpenSN 设计意图的最佳示例**——但注意它依赖 `ephem` 等额外依赖，且内置镜像需要先用 `make build` 构建。

### 4.2 在本项目里使用（结合 satctl，推荐路线）

`satellite-inference` 已经把 OpenSN 封装好了，你**不需要直接碰 OpenSN 的 API**，只要走 `satctl`：

```bash
cd ~/satellite-inference
# 首次：构建 OpenSN 宿主程序（install.sh 内部做 go build + overlay）
bash deploy/opensn/install.sh

# 之后每次实验，satctl 会自动：
#   up/run → service.sh 起 etcd+NodeDaemon → 导入拓扑 → 起容器 → 起 worker
sudo ./satctl up --config examples/local-rtx4060-qwen3-7sat/experiment.yaml
sudo ./satctl status                 # 看容器、worker、tc qdisc
sudo ./satctl cut --link 4 5         # 手工断开 S4–S5 链路（等价 connect=0）
sudo ./satctl restore --link 4 5     # 恢复
sudo ./satctl replay --planned       # 按归档轨迹回放链路变化
sudo ./satctl down                   # 停部署、清容器
```

如果你只想直接对 OpenSN 动手（调试、理解），可以：

```bash
# 直接看 OpenSN 的 REST 状态
curl -s http://127.0.0.1:18080/api/instance/ | python3 -m json.tool
curl -s http://127.0.0.1:18080/api/link/ | python3 -m json.tool
curl -s http://127.0.0.1:18080/api/link_parameter/ | python3 -m json.tool

# 看宿主服务日志
journalctl -u opensn-satlab-daemon -u opensn-satlab-etcd -n 80
```

### 4.3 最小示例（直接调用 SDK 改一条链路）

```python
# 前提：etcd + NodeDaemon 已在运行，且已导入拓扑（存在一条 link_id 为 "abcd1234" 的 vlink）
from opensn.operator.emulator_operator import EmulatorOperator

cli = EmulatorOperator("127.0.0.1", 18080)      # 连平台，自动定位 etcd
try:
    # node_index 一般是 0（单机 master）；参数单位见下表
    cli.put_link_parameter(0, "abcd1234", {
        "connect": 1,          # 连通
        "delay": 5000,         # 5 ms = 5000 µs
        "bandwidth": 12_500_000,  # 100 Mbit/s = 12.5 MByte/s（注意是字节/秒！）
        "loss": 0,             # 0 丢包
    })
finally:
    cli.close()
```

| 参数 | 单位 | 说明 |
| --- | --- | --- |
| `connect` | 0/1 | 断/连 |
| `delay` | 微秒 | 单向时延 |
| `bandwidth` | **字节/秒** | 上限；兆比特/秒 × 125000 |
| `loss` | — | 丢包（代码里 `value/100` 写入 netem） |

REST 等价调用：

```bash
curl -s -X POST http://127.0.0.1:18080/api/link_parameter/0/abcd1234 \
  -H 'Content-Type: application/json' \
  -d '{"connect":1,"delay":5000,"bandwidth":12500000,"loss":0}'
```

### 4.4 常见问题与坑

| 现象 | 原因 / 处理 |
| --- | --- |
| `put_link_parameter` 返回了但时延没变 | SDK 只写 etcd，生效是异步的；要读 `tc qdisc show dev <link_id>-0` 验证（本项目 `opensn_controller.py` 就是这么做的） |
| 带宽不对，实际比预期小 8 倍 | `bandwidth` 是**字节/秒**，忘了 ×1e6/8 的换算 |
| `docker exec` 进容器没有网络 | OpenSN 容器 `NetworkMode: none`，网络完全由 veth 手工接入；检查 veth 是否 `up`、`rp_filter` 是否已关 |
| 建链路报「not enabled」 | 先 `Enable()`（网桥+veth 起来）再 `Connect()` |
| 跨机链路不通 | 确认两端 `node_index` 不同时走的是 VXLAN（UDP 4789），检查防火墙/MTU |
| 链路被本机 iptables 挡 | OpenSN 的网桥流量会经过 Docker 的 `DOCKER-USER` 链；本项目 `opensn_controller.py` 的 `bridge_filter()` 专门给每个 vlink 加 `physdev` ACCEPT 规则 |

---

## 五、一句话总结

**OpenSN 是一套「以 etcd 为状态中枢、以 NodeDaemon 为执行引擎、以 Docker 造节点、以 Linux netlink+tc 造可整形链路、以 REST+Python SDK 为控制入口」的开源卫星网络仿真框架；它让跑在容器里的真实程序无需改造就能感受链路通断/时延/带宽的动态变化。** 在 `satellite-inference` 中，它扮演「可编程虚拟二层网络 + 容器生命周期管理」的底座角色——项目借用了它的容器和链路整形能力，而把路由算法、推理 worker、调度与指标测量全部实现在 `satlab/` 自己手里。
