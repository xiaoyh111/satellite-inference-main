# SDK 是什么？——从通识，到 OpenSN，到本项目的卫星仿真

**文档生成日期**：2026-12-03 13时 ｜ **最后一次修改日期**：2026-12-03 13时

> 这份文档分三部分：
> **第一部分（§0–§8）脱离本项目**，只讲 SDK 这个东西本身：它是什么、解决什么问题、里面装了什么、有哪两种截然不同的形态、和 API/库/框架怎么区分、什么时候该用它、什么时候该绕开它。
> **第二部分（§9–§12）**用第一部分的框架去定位 `third_party/opensn/TopoConfigurators/`，说清它和 OpenSN 的关系。
> **第三部分（§13–§15）**回到「这个项目怎么仿真卫星」，以及「导师那句话该怎么读」。
>
> 路径约定：以本文件所在目录 `local/` 为起点，项目本体写作 `../satellite-inference-main/...`。
> 相关阅读：[120118-orbit-topology.md](120118-orbit-topology.md)（轨道→拓扑的完整推导）、[113021-repository-analysis.md](113021-repository-analysis.md)（仓库全貌）。

---

# 第一部分：SDK 本身

## 0. 一句话

> **SDK = 别人把「干这件事的本事」，连同「怎么用」的说明书和样例，打包成一个盒子交给你。**

拆开三个词，每个词都在传递信息：

| 词 | 含义 | 排除了什么 |
| --- | --- | --- |
| **Software** | 软件 | 不是硬件（对比：开发板那套叫 dev kit / EVB） |
| **Development** | 给**开发者**在开发阶段用 | 不是给最终用户用的成品软件 |
| **Kit** | 一**套**，不是一件 | 不是"一个库"，而是一整套东西 |

「Kit」这个词最容易被忽略，但它决定了 SDK 和库的分界线：**库是一堆函数，SDK 是库 + 文档 + 示例 + 工具 + 约定。**

IBM 的定义是「针对特定平台的一组软件构建工具」，并列出典型清单：编译器、代码示例、代码库、测试和分析工具、文档、调试器，而且「通常至少还会包含一个 API」。

---

## 1. 为什么会有 SDK：没有它的时候有多麻烦

不要从定义入手，从**痛点**入手最快。

假设你要调用一个远程 HTTP 服务（比如发起一笔支付）。不借助 SDK，你要自己写这些东西：

```
1. 拼 URL 和方法             POST https://api.example.com/v1/charges
2. 鉴权                     Authorization: Bearer sk_live_xxx
3. 序列化                   amount=2000&currency=usd&metadata[order]=A1
                            （嵌套字段怎么编码？表单还是 JSON？）
4. 超时                     连不上要等多久？读超时要单独设吗？
5. 重试                     429 要退避多久？5xx 能不能重试？4xx 呢？
6. 错误处理                 网络错误、业务错误、参数错误，怎么区分？
7. 幂等                     重试会不会扣两次钱？幂等键怎么生成？
8. 分页                     列表接口怎么翻页？游标还是 offset？
9. 版本                     API 升级了，我的代码会不会挂？
10. 可观测性                出问题怎么打印出真实的请求和响应？
```

这是**六七十行胶水代码，每一行都可能写错**，而且每个接入方都要重写一遍。

SDK 把这些**重复的、易错的、有最佳实践的胶水**提前写好，你只需要：

```python
charge = client.charges.create(amount=2000, currency="usd", metadata={"order": "A1"})
```

**所以 SDK 的本质不是"技术"，是"把接入成本打包卖掉"。** 它卖的是省下来的时间和踩过的坑。

---

## 2. SDK 里到底装了什么

不同 SDK 差别很大，但可以按"核心 / 工程化 / 外围"三层来解剖：

### 第一层：核心（几乎必有）

| 组件 | 作用 | 缺了会怎样 |
| --- | --- | --- |
| **语言绑定** | 把底层接口包装成目标语言的函数/类 | 你只能自己拼字符串 |
| **传输层** | HTTP 客户端、gRPC、串口、DLL 调用… | 你得自己管连接 |
| **序列化** | JSON / Protobuf / 表单 / 二进制结构体 | 你得自己编码解码 |

### 第二层：工程化（好 SDK 才有，也是分水岭）

鉴权与凭证刷新 · 超时 · 重试与退避 · 错误码映射成异常 · 分页迭代器 · 幂等键 · 并发与连接池 · 日志与链路追踪 · 限流 · 缓存

**这一层是"能跑"和"敢上生产"的差别。**

### 第三层：外围（决定好不好上手）

文档 · 可运行的示例 · CLI 工具 · 调试/抓包开关 · Mock/沙箱 · 类型标注（`.pyi`、`.d.ts`）· 版本策略与弃用公告 · 变更日志

> **注意一个常见错位**：IBM 那份清单（编译器、调试器、测试工具）描述的是**平台型 SDK**（Android SDK、iOS SDK、JDK）——那类 SDK 是用来"造一个跑在某个平台上的程序"。而**服务型 SDK**（AWS、支付、本文要讨论的 OpenSN）清单完全不同：它没有编译器和调试器，核心是"传输 + 鉴权 + 重试"。
>
> 用平台型 SDK 的清单去套服务型 SDK，就会觉得"这东西怎么这么单薄"——因为它本来就不是同一类东西。

---

## 3. 关键：SDK 有两种，混在一起就永远说不清

这是全篇最重要的一节。

同样是"SDK"这个词，市面上至少有两种完全不同的东西：

| | **能力型 SDK（本地计算）** | **通道型 SDK（远程客户端）** |
| --- | --- | --- |
| 包里装的是 | **本事** | **电话机** |
| 干活的那部分代码在哪跑 | 你的机器上 | 服务端 |
| 装上就能用吗 | 能，不联网也行 | 不能，必须连服务端 |
| 会不会过时 | 不会（物理/算法是定的） | 会（服务端一升级就可能失效） |
| 出问题看哪里 | 看库的源码/文档 | 看服务端日志和网络请求 |
| 典型代表 | Orekit、Ansys STK Components、SGP4 库、OpenCV、TensorRT、FFmpeg | AWS SDK、Stripe SDK、微信支付 SDK、Kubernetes client-go、**TopoConfigurators** |

**判据一句话：断网之后还能不能用？**

- 能用 → **能力型**。它把算法、模型、协议栈装在包里，装完就有本事。
- 不能用 → **通道型**。它只是个客户端，本事在对面。

**这个区分直接决定"用 SDK 做轨道仿真"该怎么读：**

- 如果导师指的是**能力型**（STK / Orekit 这类）→ SDK 真的在算轨道，这句话字面成立。
- 如果指的是**通道型**（TopoConfigurators）→ SDK 只是把算好的数字送进模拟器，轨道不是它算的。

一句话记住：**能力型 SDK 卖的是「本事」，通道型 SDK 卖的是「省事」。**

---

## 4. SDK / API / 库 / 框架，四者怎么分

| 概念 | 一句话 | 谁调用谁 | 判断方法 |
| --- | --- | --- | --- |
| **API** | 约定：怎么说话（端点、参数、错误码） | 你按约定发请求 | 它只是一份"能调什么"的说明 |
| **库** | 代码：现成的函数，你主动调 | **你调它** | `import` 进来，挑函数用 |
| **SDK** | 套装：库 + API + 文档 + 示例 + 工具 | 你调它 | 除了代码，还有文档/示例/命令行工具 |
| **框架** | 骨架：它规定你的目录结构和生命周期 | **它调你** | 你得按它的规矩填代码，它来调度你 |

包含关系：

```
        ┌───────────────── SDK ─────────────────┐
        │  库(library)   API  文档  示例  工具  │
        └───────────────────────────────────────┘
                    框架(framework) 可能被打进 SDK，
                    但框架的特征是"控制反转"——它调你。
```

### 四个常见混淆

| 说法 | 对不对 | 为什么 |
| --- | --- | --- |
| "SDK 就是一个 jar 包 / 一个 pip 包" | ✗ | 那只是**库**。SDK 还含文档、示例、工具、约定 |
| "有 API 文档就算是 SDK" | ✗ | 那只是 **API**。SDK 是把 API 包装好的**代码** |
| "SDK 一定需要联网" | ✗ | 只有**通道型**才需要；能力型不联网 |
| "用了 SDK 就不用懂 API" | ✗ | 反了。SDK 是 API 的封装，出问题时必须回到底层 API 才能定位 |

---

## 5. 为什么厂商愿意免费送 SDK

不是做慈善，有四条商业动机：

1. **降低接入成本 → 提高采用率。** 接入从三天变三小时，用的人就多。
2. **控制"正确用法" → 降低支持成本。** 把最佳实践写进代码，用户就不容易用错，客服工单就少。
3. **提高迁移成本 → 形成锁定。** 你的代码里到处是 `client.xxx()`，换平台要重写。
4. **掌握节奏与数据。** SDK 里可以埋版本号、埋点、强制升级。

**这四条也解释了为什么"通道型 SDK"往往比"能力型 SDK"更积极地更新**——服务端在变，客户端必须跟上。

---

## 6. SDK 的代价：什么时候应该绕开它

SDK 不是免费的午餐。知道代价，才知道什么时候该"直接打 API"：

| 代价 | 表现 |
| --- | --- |
| **版本地狱** | SDK 版本 ≠ API 版本，升级 SDK 可能引入 breaking change |
| **黑盒** | 出问题看不到真实请求，只能猜 |
| **过度封装** | 你要的字段/参数它没暴露，只能绕 |
| **依赖膨胀** | 为了一个功能拖进几十个传递依赖 |
| **供应链安全** | SDK 被投毒、被弃维护，是很现实的风险 |
| **抽象错位** | SDK 假设的用法和你的场景不匹配，越用越别扭 |

所以「**不用 SDK，直接打 HTTP**」是一个**正当的工程选择**，不是偷懒。判断标准很简单：**SDK 替你省下的胶水，值不值得你付出的抽象代价。**

本项目在这一点上做了一个很典型的选择（§12 详述）：建网这么核心的动作，宁可自己拼 JSON 打 HTTP，也不用 SDK 封装好的方法。

---

## 7. 航天 / 轨道领域的 SDK 地图

现在把上面的框架用到你导师那句话的语境里。这个领域的"SDK"至少有六类：

| 类型 | 代表 | 能力在本地？ | 你能拿它干什么 |
| --- | --- | --- | --- |
| **商业系统级仿真** | Ansys STK（原 AGI 的 Satellite Tool Kit）及其 SDK / STK Components | ✅（需 license） | 轨道预报、覆盖分析、链路计算、可视化、任务规划 |
| **开源轨道力学库** | Orekit（CNES 主导，Java） | ✅ | 高精度传播、定轨、坐标与时间系统、事件检测 |
| **算法实现库** | `python-sgp4` 及各种 SGP4/SDP4 实现 | ✅ | 从 TLE 快速算 TEME 位置速度 |
| **三维可视化** | CesiumJS | ✅（前端） | 3D 地球、星座轨道展示 |
| **任务分析** | NASA GMAT、FreeFlyer | ✅ | 任务设计、轨道优化、序列仿真 |
| **仿真平台配套 SDK** | **OpenSN 的 TopoConfigurators** | ❌ | 驱动仿真平台改节点、改链路、改容器配置 |

**前五类是"能力型"，最后一类是"通道型"。**

所以「用 SDK 做轨道仿真」这句话，**只有落在前五类上才字面成立**——那些 SDK 里真的装着轨道力学。落在最后一类上，只能理解为「用 SDK 把算好的轨道结果推给模拟器」。

> 补充一句术语：STK 全称是 **Satellite Tool Kit**，2020 年被 Ansys 收购（原 AGI 公司）。它的 Python 接口通常通过 COM（`comtypes`）调用，安装时需勾选"开发工具包"并把 SDK 路径加进 `PYTHONPATH`。这类 SDK 是典型的"能力型 + 商业 license"。

---

## 8. 拿到一个 SDK，四问定性

以后不管谁跟你说"我们用某某 SDK"，问这四个问题就能定性：

1. **它替你干什么活？**（算轨道？传参数？调模型？）
2. **这个活在哪台机器上干？**（本地 / 远端）
3. **它封装的是「能力」还是「通道」？**
4. **拔掉它，你的程序还能跑吗？**（能 → 你只是用它省事；不能 → 它是硬依赖）

---

# 第二部分：OpenSN 和它的 SDK

## 9. 官方文档自己就把「平台」和「SDK」分开了

这一节是全文的证据基础。OpenSN 的官方仓库（对应 IEEE TPDS 2025 论文 *OpenSN: An Open Source Library for Emulating LEO Satellite Networks*）写得很清楚。

**安装前要准备四件物料**（原文）：

1. 守护进程可执行文件与配置文件
2. 依赖服务容器镜像
3. **拓扑规则控制器**
4. 虚拟网络节点需要使用的镜像

**源码目录的注释**（原文）：

```
OpenSN
├── Makefile
├── TopoConfigurators # 示例拓扑规则控制器
├── container-base    # 示例容器网络镜像构建目录
├── daemon            # 守护进程代码子目录
├── dependencies      # 依赖服务镜像构建目录
├── ui                # Web界面代码子目录
└── tools             # 自动化工具
```

**官方对两者的定义**（原文）：

> `Topology Configurator` 定义了模拟过程中的控制逻辑，决定模拟环境中的各类网络节点、链路的变化方式和变化触发条件。
>
> `OpenSN SDK For Python` 是基于 Python 语言的 OpenSN SDK，利用这一 SDK，用户可以通过 Python 语言控制 OpenSN 模拟环境内的节点、链路、地理位置信息、容器配置等对象。

**官方列出的三个扩展点**（原文）：容器镜像 / 拓扑控制器 / 静态配置文件。

**结论很清楚**，官方自己把东西分成了三层：

| 层 | 是什么 | 谁提供 | 能不能换 |
| --- | --- | --- | --- |
| **平台** | NodeDaemon（Go），建容器、改内核 | OpenSN | 不能（这是本体） |
| **控制器** | 决定"何时、把哪条链路改成什么"的逻辑 | **用户自己写** | 完全可以，这是官方给的扩展点 |
| **SDK** | 写控制器时用的 Python 库 | OpenSN 附带 | 可以换语言（上游还有 Go / Rust 实验版） |

**SDK 是「用户侧」的东西，和平台本体是并列的四件物料之一，不是平台的一部分。**

### 9.1 平台本体长什么样

```
┌──────────────────────────────────────────────────────────────┐
│ NodeDaemon（Go 二进制，监听 127.0.0.1:18080）                  │
│  ├─ HTTP API：/api/emulation/*  /api/instance/  /api/link/    │
│  ├─ LinkParameterModule：watch etcd，收到参数就改内核 qdisc     │
│  └─ 调 Docker API 创建/启停容器                                 │
├──────────────────────────────────────────────────────────────┤
│ etcd（127.0.0.1:12379）：平台的"共享内存"/配置总线              │
│  /node_0/links/<id>            链路定义                        │
│  /node_0/link_parameter/<id>   链路参数（delay/bandwidth/loss）│
│  /position                     实例位置（给 UI 用）             │
├──────────────────────────────────────────────────────────────┤
│ 数据面：每颗卫星 = 1 个 Docker 容器                              │
│  容器间 = veth pair + Linux bridge（link_id / link_id-0 / -1） │
│  链路上 = tc qdisc netem（时延、丢包）+ tbf（限速）             │
└──────────────────────────────────────────────────────────────┘
```

宿主机 = 一个 OpenSN **Node**；每颗卫星 = 一个 **Instance**；每条星间链路 = 一个 **vlink**（veth pair + bridge）。这些术语在 `docs/113010-opensn-integration.md:3` 有说明。

---

## 10. 那份 SDK 属于哪一型：通道型，而且是极薄的一层

用 §3 的框架去套 `third_party/opensn/TopoConfigurators/opensn/`：

- **断网还能用吗？** 不能。它唯一的作用就是往运行中的平台发请求。
- **它算什么吗？** 不算。整个目录里没有一行传播代码，没有 `ephem` / `sgp4` 依赖。
- **结论：通道型。**

它只有两条通道：

| 通道 | 用什么 | 干什么 |
| --- | --- | --- |
| **控制面** | HTTP REST（`requests` → `:18080/api/`） | 探活、问出 etcd 地址 |
| **数据面** | 直连 etcd（`etcd3` 客户端） | 改链路参数、写位置、下发实例配置 |

构造 `EmulatorOperator(addr, port)` 时做两件事（`emulator_operator.py:30-39`）：先 GET `/api/platform/status` 探活，再 GET `/api/platform/address/etcd` **问出 etcd 地址**，然后自己建 etcd 客户端。这就是为什么它能绕过 HTTP 直接写 etcd——etcd 地址是运行时问出来的。

再用 §2 的三层解剖它：

| 层 | 它有没有 | 具体情况 |
| --- | --- | --- |
| 核心（绑定/传输/序列化） | ✅ 有 | `requests` 打 HTTP、`etcd3` 直连 etcd、`json` 序列化 |
| 工程化（超时/重试/鉴权/分页/错误映射） | ❌ **几乎没有** | 见下 |
| 外围（文档/示例/CLI/类型标注） | ❌ 基本没有 | 目录里没有 README、没有测试、没有类型标注 |

工程化这一层的缺失很具体，可以直接看代码：

```python
# emulator_operator.py:31,34 —— requests.get 没有 timeout
response = requests.get("http://%s:%s/api/platform/status" % (addr, port))
response = requests.get("http://%s:%s/api/platform/address/etcd" % (addr, port))

# sync_link.py:32-35 —— put_link_parameter 的全部实现
def put_link_parameter(etcd_client, node_index, link_id, parameter):
    key = "/node_%d/link_parameter/%s" % (node_index, link_id)
    etcd_client.put(key, json.dumps(parameter))
```

没有超时、没有重试、没有鉴权、没有错误码映射、没有分页、没有日志。**它更像"一份示例代码"，而不是"一个产品级 SDK"。**

这也解释了本项目的一个选择：**只借它一行，其余全部自己写**。因为一个没有重试、没有超时、没有观测的薄封装，在需要"精确控制每次链路变更时刻"的实验里，帮助有限，风险反而更大。

---

## 11. 它和 OpenSN 的关系：依赖，不是归属

四条证据（都在仓库里可以自己验）：

1. **平台本体零引用。** `grep -rn "TopoConfigurators\|opensn.operator" daemon --include=*.go` 返回**空**。daemon 从编译到运行全程不知道 SDK 存在。两者唯一的接触面是**进程外接口**：HTTP `:18080` 和 etcd 的 key 约定。
2. **官方把四件物料分开列。** 守护进程、依赖镜像、拓扑控制器、节点镜像——SDK 只是"写控制器用的库"，不是"平台的运行时组件"。
3. **上游本来就有多语言客户端。** `third_party/opensn/.gitignore` 的 `[Experiment]` 段列着 `TopoConfigurators/opensn-go` 和 `opensn-rust`。同一个平台配三种语言的客户端，说明 SDK 是**可替换的客户端**。
4. **SDK 被当作"开发材料"分发。** `dependencies/custom-codeserver/Makefile` 把整个 `TopoConfigurators` 拷进一个 Web IDE 镜像，当作用户工作区。官方文档也写明 CodeServer 是「Topology Configurator 的 Web 界面编辑器，非必需」。

反方向也成立——**OpenSN 不需要这个 SDK 也能被完整驱动**，本项目自己就是反例：建网走裸 HTTP `emulation/topology`（`opensn_controller.py:134`），启停走 `emulation/start`，配 IP 走 `docker exec`，装路由走 `ip route`。

所以准确的说法是：

> **SDK 是「能驱动 OpenSN 的客户端之一」；本项目用了它，仅此而已。**

至于「这个项目里的 OpenSN 用到了它」——再精确一格：**用它的不是 OpenSN，是本项目的 `satlab/simulation/opensn_controller.py`**。OpenSN 那边只是被动地收 HTTP 请求、被 etcd watch 触发，它并不知道调用方是 Python、Go，还是人手动敲的 `curl`。

---

## 12. 本项目怎么用它（以及为什么用得这么少）

### 12.1 只用了 3 行

`satlab/simulation/opensn_controller.py` 全文只有四处碰 SDK：

| 行 | 代码 | 作用 |
| --- | --- | --- |
| `:46-51` | `sdk_class()` 插 `sys.path` + `import EmulatorOperator` | 惰性导入，没装 SDK 时 `satctl plan` 也能跑 |
| `:83` | `sdk_class()("127.0.0.1", 18080)` | 首次改链路时构造，探活 + 问出 etcd 地址 |
| `:92` | `put_link_parameter(row["node_index"], dev, params)` | **唯一真正干活的调用** |
| `:76` | `operator.close()` | 关 etcd 连接 |

`params` 长这样（`:90`）：

```python
dict(connect=int(new is not None), delay=delay, bandwidth=bandwidth, loss=0)
```

### 12.2 这一次调用背后发生了什么

通道型 SDK 的价值就在这一段——它把"改链路"这件抽象的事，变成了"写一个 key"：

```
Python: put_link_parameter(0, "a1b2c3d4", {connect, delay, bandwidth, loss})
   │  etcd put
   ▼
etcd: /node_0/link_parameter/a1b2c3d4
   │  Watch（前缀监听，带 PrevKV）
   ▼
daemon: pkg/module/link_parameter_module.go:25-86
   解析 old/new 两份参数 → 取 link_id → 查 /node_0/links/<id> → VethLink.SetParameters
   ▼
daemon: pkg/link/virtual_link.go:311-409
   connect 变     → Connect()/Disconnect()（bridge 置 UP/DOWN）
   delay/loss 变  → netlink.QdiscReplace(NewNetem{Latency: delay+1 µs, Loss: loss/100 %})
   bandwidth 变   → netlink.QdiscReplace(Tbf{Rate: bandwidth 字节/秒})
   ▼
内核：tc qdisc 真的挂在 link_id-0 / link_id-1 上
```

四个参数的单位（容易踩坑）：

| 参数 | 单位 | 落到哪里 |
| --- | --- | --- |
| `connect` | 0/1 | bridge 设备 UP/DOWN。**断链不删 veth，只把桥置 DOWN** |
| `delay` | **微秒** | `netem Latency = delay + 1` |
| `bandwidth` | **字节/秒**（不是 bit/s） | `tbf Rate`。项目里 `×1e6/8` 换算过（`opensn_controller.py:87`） |
| `loss` | 万分比（150 → 1.5%） | `netem Loss = loss/100` |

### 12.3 其余动作全都绕开了 SDK

| 动作 | 通道 | 代码位置 |
| --- | --- | --- |
| 配置实例类型/镜像/资源 | HTTP `emulation/update` | `:133` |
| 声明星座与链路 | HTTP `emulation/topology` | `:134` |
| 启停/清空 | HTTP `emulation/start / stop / reset` | `:138, :196, :199` |
| 回读库存做一致性校验 | HTTP `instance/`、`link/` | `:114, :119` |
| 容器内配 IP / sysctl | `docker exec` | `:141-149` |
| 桥内转发放行 | `iptables` | `:37-44` |
| 改链路时延/带宽/通断 | **SDK `put_link_parameter`** | `:92` |
| 改路由 | `docker exec ip -batch` | `routing_policy.py:36` |
| 生效校验 | `ip -j link show` + `tc qdisc show` | `:95-101` |

> 建网这一段同时是 §11 那条结论的**反证**：建网这么核心的动作都能绕开 SDK 直接打 HTTP，说明 SDK 与 OpenSN 之间只是接口约定，不是"缺了它就不转"的绑定关系。

---

# 第三部分：这个项目怎么仿真卫星

## 13. 四步流水线：算 → 判 → 存 → 推

`satlab/simulation/` 一共 6 个文件，职责非常清晰：

| 文件 | 职责 | 关键函数 |
| --- | --- | --- |
| `orbits.py` | 轨道传播：t 时刻 → XYZ 坐标（km） | `position`、`tle_positions`、`make_orbits` |
| `topology.py` | 候选边 + 遮挡判定 + 门限 → 链路快照 | `make_edges`、`geometry`、`from_positions` |
| `trace.py` | 把上面两步串成「带时间戳的快照序列」，输出确定性 JSONL | `snapshots`、`external`、`encode`、`emit` |
| `replay.py` | 按计划时刻把快照逐帧推给控制器 | `link_state`、`replay` |
| `opensn_controller.py` | 与 OpenSN 平台交互：建网、改链路、装路由 | `initial`、`apply`、`set_edge` |
| `routing_policy.py` | 集中式最短路 → 写各容器内核转发表 | `next_hops`、`install_routes` |

数据流是一根直线：

```
constellation.yaml (orbit_elements / orbit_source)
        │
        ▼
orbits.py ──► 每颗星在 t 时刻的 XYZ（ECI，km）
        │
        ▼
topology.py ──► 每帧 {t_s, links:[{nodes, km, one_way_ms, rate_mbps}]}
        │            （距离/光速 得时延；地球遮挡 + 门限 决定通断）
        ▼
trace.py ──► topology-trace.jsonl（25 帧，确定性 JSON，可哈希）
        │
        ├──► 规划侧：planning/cost.py 用最短路算通信代价 → 决定模型怎么切
        └──► 运行侧：replay.py 按时刻逐帧 ──► opensn_controller.apply()
                                                    │
                                                    ├─ SDK.put_link_parameter（时延/带宽/通断）
                                                    └─ ip route replace（重算路由）
```

**关键认知：这个项目的"卫星仿真"不是数值仿真。** 它没有在 Python 里模拟一个"虚拟的 TCP"，而是用 Docker 容器当卫星、用 Linux 内核的 `tc` 当星间链路，让真实的 TCP 流量真的经历 20 ms 时延和 100 Mbps 带宽。所以它才能测出真实的 TTFT/TPOT。

| 层次 | 干什么 | 谁来干 | 是"算"还是"真跑" |
| --- | --- | --- | --- |
| ① 轨道传播 | 给定时刻 t，算出每颗星的 XYZ 位置 | 本项目自己写的 `orbits.py`（或外部输入） | 算 |
| ② 拓扑判定 | 距离、地球遮挡、建链门限 → 哪些边此刻通 | 本项目自己写的 `topology.py` | 算 |
| ③ 网络仿真 | 把「时延/带宽/通断」真实施加到网络 | OpenSN 平台（Docker + veth + `tc`） | **真跑**（真内核、真 TCP） |
| ④ 推理实测 | 真模型跑真请求，测 TTFT/TPOT | `satlab/inference/` | **真跑**（真 GPU、真权重） |

### 13.1 四种轨道输入

| 输入 | 配置 | 说明 |
| --- | --- | --- |
| 合成圆轨道（默认） | `orbit_elements: auto` | 550 km / 53° / 两个轨道面，纯二体公式，`t=0` 即实验起点 |
| 自定义圆轨道 | `orbit_elements: [[alt,inc,raan,phase], ...]` | 每星一行，仍用二体公式 |
| TLE | `orbit_source.kind: tle` | `sgp4` 库从 `epoch_utc` 传播，输出 TEME 公里坐标 |
| 外部位置 / 外部链路 | `orbit_source.kind: positions / link_trace` | 完全绕过轨道计算；`link_trace` 连遮挡判定都跳过 |

注意最后一行：**这个项目允许你完全不用轨道**，直接给一串"第几秒哪些边通、时延多少"。这本身就说明：轨道计算是"可替换的前端"，不是系统的核心。

### 13.2 算：`orbits.py`

两种传播器：

```python
# 二体圆轨道（默认）：位置解析解，无迭代、无摄动、无历元
r = EARTH_KM + alt
u = phase + t * sqrt(MU / r**3)        # ω = √(μ/r³)
x, y = r*cos(u), r*sin(u)
# 再按 RAAN、倾角旋转到 ECI
```

```python
# TLE / SGP4：从 epoch_utc 起传播，输出 TEME 公里坐标
satellite = Satrec.twoline2rv(line1, line2)
error, xyz, _ = satellite.sgp4(jd, frac)
```

默认路径是**为"研究链路切换"设计的合成场景**（`t=0` 就是实验起点，两个轨道面反向编号制造出确定的断链事件），TLE 路径才是"真实星历"。两者输出统一为**地心三维坐标（km）**，后面的代码不关心来源。

### 13.3 判：`topology.py`

比"极区规则"多三件东西：

1. **候选边**（`make_edges`）：`ring` / `ring_chord` / `custom`。只有候选边才可能通。
2. **真实遮挡**（`geometry`）：算两星连线到地心的最近距离，`> 6371 km` 才算视线不被地球挡住。
3. **门限 + 回差**（`from_positions`）：

```python
limit = switch_acquire_km if edge == switch else acquire_km   # 1100 / 1650
if visible and km <= limit + (hysteresis_km if edge in retained else 0):
    通
```

`hysteresis_km=50` 是**断链回差**：已连上的边，门限放宽 50 km 才断，避免门限附近抖动。`switch_link` 单独给更小的门限（1100 vs 1650），**故意制造"最先断、最后连"的切换事件**。

时延仍是最朴素的物理：`one_way_ms = 1000 * km / C_KM_S`。

### 13.4 存：`trace.py`

每行一个快照：

```json
{"links":[{"km":1423.6,"nodes":[4,5],"one_way_ms":4.748,"rate_mbps_each_direction":100}],"t_s":0}
```

关键在 `encode()`：`json.dumps(sort_keys=True, separators=(",",":"))` —— **键排序、无空格**，保证同一份配置每次生成的字节完全一致。于是可以算 `sha256` 当指纹（`experiment.py:59-61`）：规划时算一次写进 `partition-plan.json`，部署时重算比对，回放前再校验。

**这是上游示例完全没有的东西：链路轨迹被冻结成了可校验的输入。**

### 13.5 推：`replay.py`

不是"睡 5 秒推一帧"，而是**对准绝对时刻**（`replay.py:30-32`）：

```python
planned = start + round(t*1e9)
time.sleep(max(0, (planned - time.monotonic_ns())/1e9))
controller.apply(active, hold_ms, planned)
```

`start` 是 `workload_origin`——**和推理请求共用同一个时间原点**（`experiment.py:155-160`）。所以"第 30 秒断链"和"第 30 秒发出请求"是真的对齐的。

`apply()` 做三件事（`opensn_controller.py:166-184`）：改链路（SDK）→ 等内核确认生效（`matches_shape`，读 `ip link` + `tc qdisc`，容差 0.5%，超时 10 s 报错）→ 重算路由。每次结果写 `network-events.jsonl`。

> 这个"提交后回读内核"的校验是上游没有的。它的意义是：**你测到的延迟变化，可以证明是链路真的变了，而不是代码以为变了。**

---

## 14. 和上游示例的对照，以及两种范式

### 14.1 上游 `Standard` 示例怎么用 SDK

`third_party/opensn/TopoConfigurators/Standard/` 是官方给的**控制器示例**，就是"用 SDK 做轨道仿真"这句话指的东西。它的主循环（`main.py:47-207`）：

```
while True:
    1. 读所有 node / instance / link（SDK get_* 系列）
    2. 给地面站和卫星 put_position（只为 UI）
    3. 处理地面站重连（挑最近的星，enable/disable_link_between）
    4. 对每条 link：
         connect  = 跨轨道面 + 任一端 |纬度|>66.5° → 0
         delay    = ephem 星下点经纬高 → 球面距离 / 光速（微秒）
         bandwidth= 1000000（硬编码，字节/秒 = 8 Mbps）
         loss     = 150（硬编码，1.5%）
         cli.put_link_parameter(...)
    5. put_instance_config_if_not_exist（下发拓扑给容器内 FRR）
    6. sleep(5)          # step_second = 5
```

轨道部分在 `trajectory.py`：`ephem.readtle()` → `sublat`/`sublong`/`elevation` → 球面转直角 → 欧氏距离 → `/c`。**它不用几何遮挡，用"极区规则"**（跨面且任一端进极圈就断）。

顺便三个"demo 级"痕迹，方便你和导师讨论时心里有数：

1. `bandwidth` 硬编码 `1_000_000`，不跟卫星数/场景走；
2. `loss` 硬编码 1.5%，正常星间链路不该有固定丢包；
3. `calculate_postion` 里地面站高度用了 `deg2rad(...)`（`trajectory.py:30`），而 `main.py:68` 同样的字段又没转——两处不一致。

### 14.2 对照表

| 维度 | 上游 `Standard` 示例 | 本项目 `satlab/simulation/` |
| --- | --- | --- |
| **SDK 用途** | 全流程：`get_*`、`put_position`、`enable/disable_link_between`、`put_link_parameter`、`put_instance_config` | **仅** `put_link_parameter`（+ `close`） |
| **轨道传播** | `ephem` 读 TLE → 星下点经纬高 | 自写二体圆轨道（ECI 三维）/ `sgp4` / 外部输入 |
| **坐标系** | 球面经纬高 | 地心直角坐标（km） |
| **通断判据** | 跨轨道面 + \|纬度\|>66.5°（经验规则） | 候选边 + 地球遮挡 + 距离门限 + 断链回差（几何判据） |
| **时间模型** | `while True` + `sleep(5)`，跟墙钟 | 离线 25 帧确定性快照，`sha256` 冻结，对准 `workload_origin` |
| **可复现性** | 无（每次星历时刻都不同） | 强（轨迹哈希在规划/部署/回放三处校验） |
| **带宽 / 丢包** | 硬编码 8 Mbps / 1.5% | 配置 `link_mbps`（默认 100）/ 固定 0 |
| **路由** | 容器内 FRR（分布式） | 宿主集中式 Dijkstra + `ip route replace` |
| **位置数据** | `put_position` 写 etcd 给 UI 看 | **完全不写**，OpenSN 的 `/position` 始终为空 |
| **建网方式** | 星座需预先在平台侧建好，脚本只做在线维护 | `emulation/topology` 一次性声明整个星座，并回读校验 |
| **生效确认** | 无（写完就睡） | 回读 `ip link` + `tc qdisc`，0.5% 容差比对 |
| **容器内容** | 通用 router 镜像 | 注入模型权重、GPU 设备、`/state` 挂载（`deploy/opensn/instance_spec.py`） |

### 14.3 本质差别：在线闭环 vs 离线冻结回放

```
上游范式（在线闭环）：
    真实时钟 ──► 现算轨道 ──► 现推参数 ──► 网络变化
    （算和跑耦合；想复现"第 37 秒的状态"做不到）

本项目范式（离线冻结 → 按时回放）：
    算一次 ──► 冻结成 trace.jsonl（哈希） ──► 规划用它 ──► 回放用它
                                    │
                       推理请求也用同一个 t=0
    （算和跑解耦；任何一次实验都能精确重放）
```

为什么这么改？因为这个项目要回答的是**"链路在第 30 秒断了，正在生成的请求会多花多少毫秒"**。这要求：

- 链路事件和 token 事件**在同一时间轴上**（→ 共用 `workload_origin`）；
- 对照组只差一个变量（→ 轨迹哈希校验）；
- 规划阶段和运行阶段看**同一份拓扑**（→ 冻结 + 哈希）。

上游那种"每 5 秒 `datetime.now()` 现算"的做法，天生做不到这三点。

---

## 15. 导师那句话，三种可能的读法

| 读法 | 指的东西 | 对应本项目的哪块代码 | 字面成立吗 |
| --- | --- | --- | --- |
| **A. 用 SDK 把轨道结果推给模拟器** | `TopoConfigurators`（通道型） | `opensn_controller.py` 的 `put_link_parameter` | 成立，但"算轨道"不在 SDK 里 |
| **B. 用 SDK 算轨道** | STK / Orekit 这类（能力型） | 对应 `orbits.py`（本项目自己实现了这一职能） | 成立，但和 OpenSN 无关 |
| **C. 泛指"用现成的库算轨道"** | 实验室内部工具、MATLAB 工具箱等 | 同上 | 取决于具体是什么 |

问三个问题就能定：

1. **哪个包 / 哪个厂商？**（TopoConfigurators？STK？Orekit？还是所里自己的？）
2. **输入是什么？**（TLE 两行根数？还是已经算好的链路时延？）
3. **输出是什么？**（卫星 XYZ / 经纬高？还是"第几秒哪条链路多长时延"？）

- 输入根数、输出位置 → 是 **B/C**，真正的轨道 SDK。
- 输入位置、输出链路参数 → 是 **A**，或者说"用 A 把轨道结果灌进模拟器"。

本项目现在的做法是：**自己承担 B 的职能**（`orbits.py` 里二体公式 + `sgp4` 库），**只借用 A 的一个写参数方法**。所以不管导师指的是 A 还是 B，分工都能对上——差别只在"算"和"推"分别由谁承担。

---

## 16. 自己动手验证

```bash
# 1) 只看轨道→拓扑，不碰平台（普通用户即可）
cd ~/satellite-inference
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml
./satctl orbit --config "$cfg" --duration 120 --step 5 | head -3

# 2) 看 SDK 到底被调了几次（全项目只有一处）
grep -rn "put_link_parameter\|EmulatorOperator" satlab/

# 3) 看 SDK 里有没有轨道代码（答案：没有）
grep -rn "ephem\|sgp4\|kepler" third_party/opensn/TopoConfigurators/opensn/ || echo "无"

# 4) 看平台本体有没有引用 SDK（答案：没有）
grep -rn "TopoConfigurators\|opensn.operator" third_party/opensn/daemon --include=*.go || echo "无"

# 5) 运行中看内核里真实的 qdisc（"仿真真的生效"的铁证）
sudo ./satctl status
#    或手动：tc qdisc show dev <link_id>-0   应看到 netem(delay) + tbf(rate)

# 6) 跑完看事件日志
run_dir="runtime/runs/$(cat runtime/active-run)"
grep link_parameters "$run_dir/network-events.jsonl" | head -3
```

第 5 步是回答"这到底是仿真还是真跑"的最直接证据：**`tc qdisc` 里能看到的东西，就是真实的 Linux 流量控制。**

---

## 17. 收尾：三句话

1. **SDK 是一套"打包好的本事 + 说明书"**，卖的是省下来的接入成本。它分两种：**能力型**（包里装本事，本地算）和**通道型**（包里装电话机，远程调）。
2. **本仓库里的 `TopoConfigurators` 是通道型，而且极薄**：它不算轨道、不算距离、不管路由，只负责把 `{connect, delay, bandwidth, loss}` 写进 etcd。官方文档自己就把它和平台本体列为并列的四件物料。
3. **用它的不是 OpenSN，是本项目的 `opensn_controller.py`，而且只用了一个方法。** 所以「SDK 与 OpenSN 没有必然关系」这个判断成立；「用 SDK 做轨道仿真」这句话，只有把它理解成"用脚本算轨道、用 SDK 把结果送进模拟器"时才对。

---

## 附：文件索引

| 想看什么 | 去哪 |
| --- | --- |
| SDK 入口类 | `../satellite-inference-main/third_party/opensn/TopoConfigurators/opensn/operator/emulator_operator.py` |
| SDK 写 etcd 的实现 | `.../opensn/synchronizer/sync_link.py`、`sync_position.py` |
| SDK 的数据模型 | `.../opensn/model/{instance,link,position,node}.py` |
| etcd key 约定 | `.../opensn/const/etcd_key.py` |
| 参数名与单位 | `.../opensn/const/dict_fields.py`、`daemon/pkg/link/virtual_link.go:20-40` |
| etcd → 内核的桥接 | `.../daemon/pkg/module/link_parameter_module.go` |
| netem/tbf 实际下发 | `.../daemon/pkg/link/virtual_link.go:311-409` |
| 官方示例控制器（"用 SDK 做轨道仿真"原版） | `.../TopoConfigurators/Standard/{main.py,trajectory.py}` |
| 平台生命周期 API | `.../daemon/pkg/handler/emulate_handler.go` |
| 本项目轨道传播 | `../satellite-inference-main/satlab/simulation/orbits.py` |
| 本项目拓扑判定 | `../satellite-inference-main/satlab/simulation/topology.py` |
| 本项目快照生成 | `../satellite-inference-main/satlab/simulation/trace.py` |
| 本项目回放 | `../satellite-inference-main/satlab/simulation/replay.py` |
| 本项目 SDK 调用点 | `../satellite-inference-main/satlab/simulation/opensn_controller.py:46-107` |
| 本项目路由 | `../satellite-inference-main/satlab/simulation/routing_policy.py` |
| 官方对 SDK 的说明 | `../satellite-inference-main/docs/113010-opensn-integration.md` |
| 轨道→拓扑的完整推导 | [120118-orbit-topology.md](120118-orbit-topology.md) |

## 参考

- IBM，《SDK 与 API：有什么区别？》—— SDK 的定义、典型组成、与 API 的关系：<https://www.ibm.com/cn-zh/think/topics/api-vs-sdk>
- OpenSN 官方仓库与文档（四件物料、拓扑控制器与 SDK 的分工、三个扩展点）：<https://gitee.com/vanadium-shen/OpenSN-Library>
- W. Lu, Z. Wang, H. Zhang, S. Zhang, H. Luo, "OpenSN: An Open Source Library for Emulating LEO Satellite Networks," *IEEE TPDS*, vol. 36, no. 8, pp. 1574–1590, 2025. doi: 10.1109/TPDS.2025.3575920
- Orekit（开源航天动力学库，CNES 主导）：<https://www.orekit.org/>
- Ansys STK（原 AGI Satellite Tool Kit）及其 SDK / STK Components：<https://www.ansys.com/products/missions/ansys-stk>
