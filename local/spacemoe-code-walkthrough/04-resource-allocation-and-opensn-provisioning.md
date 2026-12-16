# 模块四：异构与零显存资源映射、OpenSN 容器建网与并发路由下发

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

在模块三求出全部 48 颗卫星的角色表 `roles`（活跃星 vs `relay` 纯中继星）后，本模块负责把“纸面方案”变成宿主机上真实运行的 **48 个 Docker 容器 + 88 条 Linux 虚拟激光链路 + 48 张内核路由表**。其执行横跨两个紧邻节点：

1. **配置收尾与准入检查**：[`config.py:L318-L336`](../../satellite-inference-main/satlab/config.py#L318-L336) 调用 `devices.selectors()` 与 `limits.resolve_satellite_limits()`、`resolve_link_limits()` 算出逐星资源表，随后 [`experiment.py:L88`](../../satellite-inference-main/satlab/orchestration/experiment.py#L88) 调用 [`deployment.py:validate_host()`](../../satellite-inference-main/satlab/orchestration/deployment.py#L15-L27) 做宿主机容量准入核验；
2. **容器配置注入与建网启动**：[`experiment.py:L110,L116`](../../satellite-inference-main/satlab/orchestration/experiment.py#L110-L116) 依次调用：
   - [`deploy/opensn/instance_spec.py:configure()`](../../satellite-inference-main/deploy/opensn/instance_spec.py#L57-L109) 生成 OpenSN Go 钩子读取的 `satellite.json`；
   - [`deploy/opensn/service.sh`](../../satellite-inference-main/deploy/opensn/service.sh) 拉起私有 `opensn-satlab-etcd` 与 `opensn-satlab-daemon`；
   - [`opensn_controller.py:OpenSNController.initial()`](../../satellite-inference-main/satlab/simulation/opensn_controller.py#L139-L172) 创建 48 容器、配置 `10.251.x.y/32` 回环与 `10.250.x.y/30` 点对点链路、下发初始 `tc`（Traffic Control，流量控制）延时/带宽规则，并调用 [`routing_policy.py:install_routes()`](../../satellite-inference-main/satlab/simulation/routing_policy.py#L24-L50) 并发灌入 48 个容器内核转发表。

- **上游输入**：包含真实 `roles`、`edges`、`container_limits`、`relay_limits`、`node_limits`、`link_limits`、`gpu_pool` 的完整 `cfg` 以及新建运行目录 `state`。
- **下游输出**：48 个已就绪、全网三层 IP（Internet Protocol，网际协议）可达且受 Linux `cgroup`（Control Group，控制组）v2 与 `tc netem`/`tbf`（Token Bucket Filter，令牌桶过滤器）精确约束的卫星容器，外加归档产物 `resource-map.json` 与 `opensn-topology.json`。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **零显存 `relay` 纯中继容器的硬件级隔离**：仅向活跃计算卫星（`pipeline`/`gateway`/`join`/`expert`）分配物理 GPU（Graphics Processing Unit，图形处理器）选择器并在创建容器时挂载 `/dev/dxg`；对 40 颗（或 37 颗）`relay` 中继星将设备设为空字符串 `""`，OpenSN Go 钩子跳过 GPU 设备注入，同时把其配额收敛至 `200M` CPU（Central Processing Unit，中央处理器）、`128M` RAM（Random Access Memory，随机存取存储器）与免绑核（`unpinned`），使单张 8 GB 显卡得以承载 48 颗真实容器。
2. **逐星/逐链路异构资源解析与宿主机容量准入**：支持 `container_limits`、`relay_limits`、`node_limits`、`link_limits` 四层优先级合并与 `resource_policy`（`allow` / `warn` / `forbid`）超卖控制。
3. **无侵入定制 OpenSN 上游源码**：不直接修改 `third_party/opensn/` 上游文件，而是在安装构建期通过 Go `-overlay` 机制把挂载点、GPU 透传与逐星 `CPUQuota`/`Memory`/`CpusetCpus` 补丁注入 `NodeDaemon`。
4. **大规模星座双层 IP 编址与并发控制面**：
   - 节点业务回环地址 `10.251.{n // 256}.{n % 256}/32` 支持最多 8192 颗卫星；
   - 链路点对点地址 `10.250.{offset // 256}.{offset % 256}/30` 支持最多 16384 条边；
   - 节点初始化、网卡初始化、路由安装全部使用 12 线程并发批处理，避免 48 星串行超时。

### 2.2 明确不做什么

- 本模块建完的容器默认执行 `CMD ["/bin/sleep", "infinity"]`，**不启动 PyTorch 推理进程**（那是模块五 `start_workers()` 的职责）；
- 不执行后续时间步的动态链路回放（那是模块七 `replay.py` 的职责）。

---

## 3. 源码级实现详解

### 3.1 GPU 选择器分配：[`satlab/resources/devices.py`](../../satellite-inference-main/satlab/resources/devices.py#L1-L62)

- **`selectors(cfg, n, roles=None)`（L2–L47）**：
  - 检测到 `roles` 中含 `"relay"` 时（L5–L7），将 `relay` 位置固定填为 **`""`**（空字符串），仅按 `gpu_pool` 轮询为非中继的活跃卫星分配 `"0"`（L15–L23）；
  - 若用户显式传 `gpus` 列表，既支持按全部 `n` 颗星填写，也支持只按活跃卫星数填写（L26–L30）；
- **`validate_mode(cfg)`（L50–L62）**：过滤掉 `relay` 的空字符串后校验 `active_gpus` 非空，再按 `shared` / `mps` / `mig` 检查对应约束。

### 3.2 逐星/逐链路配额解析与 `cpuset` 分配：[`satlab/resources/limits.py`](../../satellite-inference-main/satlab/resources/limits.py#L1-L350)

1. **单位解析与 OpenSN 配额公式（L24–L46）**：
   - `parse_dec_number()` 用十进制（`1G = 10^9`, `200M = 2×10^8`）解析 `nano_cpu`；`parse_bin_number()` 用二进制（`2G = 2×2^30`, `128M = 128×2^20`）解析 `memory_byte`；
   - `cpu_quota_for(nano_cpu) = max(1001, nano_cpu * 5000 // 10^9 + 1)` 严格对齐 OpenSN `CreateContainer` 在 `CPUPeriodUs = 5000` 下的配额计算公式（例如 `1G` 得 `5001` 微秒，`200M` 得 `1001` 微秒）。
2. **四层合并与 `relay_limits` 接入：`resolve_satellite_limits()`（L101–L183）**：
   - 默认 `relay_limits = {"nano_cpu": "200M", "memory_byte": "128M", "cpuset": "unpinned"}`（L113）；
   - 对每颗星 `sid = 1..n`，判断 `is_relay = (roles.get(sid) == "relay")`（L147）：中继星以 `relay_limits` 为基底，活跃星以 `container_limits` + `cpuset: "auto"` 为基底，再叠加可选的逐星 `node_limits[sid]` 覆写；
   - `cpu_threads` 默认取 `max(1, nano_int // 10^9)`（1 核及以下为 1 线程，2 核为 2 线程）。
3. **逐链路带宽/延时合并：`resolve_link_limits()`（L198–L255）**：
   - 带宽优先级：`link_limits["a-b"].link_mbps` > `min(node[a].link_mbps, node[b].link_mbps)` > 全局 `link_mbps`；
   - 延时模式支持 `delay_ms`（固定模式）与 `extra_delay_ms`（在轨道传播延时上叠加），二者互斥。
4. **多核绑核分配：`allocate_cpusets()`（L258–L280）**：
   - `unpinned` 返回 `("", True)`（明确通知 Go 钩子清空 `CpusetCpus` 解除 OpenSN 默认单核绑定，避免 40 颗中继星抢占固定物理核）；
   - `auto` 按 `need = min(host_cpus, max(1, ceil(nano_cpu / 10^9)))` 连续轮询分配宿主机逻辑核（8 颗 `1G` 活跃星轮流绑定到 12 核宿主机上的核 `0..7`）。
5. **宿主机容量准入：`check_host_capacity()`（L296–L350）**：
   - 单星超过宿主机总核数、总 RAM 或显式核号越界时**一律报错**；
   - 汇总超卖（如 48 星 `TinyMixtral` 合计 `8×1.0 + 40×0.2 = 16.0 核 > 12 核`）按 `resource_policy` 处理：`warn` 打印告警并放行、`forbid` 拒绝启动、`allow` 静默放行。
6. **归档映射：[`satlab/resources/placement.py:resource_map()`](../../satellite-inference-main/satlab/resources/placement.py#L2-L29)**：将每颗星的 `role`、`gpu`（中继为 `null`）、`mode`（中继为 `"none"`）与全部 CPU/RAM/网络配额写入 `resource-map.json`，供模块八 `satctl verify` 离线核对。

### 3.3 OpenSN Go Overlay 钩子与运行时注入：[`deploy/opensn/instance_spec.py`](../../satellite-inference-main/deploy/opensn/instance_spec.py#L14-L130)

1. **构建期补丁（`build()` L111–L128）**：
   - 仅在 `bash deploy/opensn/install.sh`（或 `satlab.ps1 rebuild-opensn`）时执行；
   - 将 `GO_HOOK` 插入 `third_party/opensn/daemon/pkg/module/instance_module.go` 的 `ContainerCreate` 调用前，将监听地址改为 `127.0.0.1:18080`（防外网暴露），输出 `runtime/opensn/overlay.json` 供 `go build -overlay` 编译出定制版 `NodeDaemon`。
2. **容器创建时实时生效的 `GO_HOOK`（L14–L50）**：
   - 每次 OpenSN 创建 `type == "satellite"` 的 Docker 容器前，钩子读取 `config/satellite.json`，按 `instance.Extra["sat"]`（如 `"S29"`）查表覆写 `hostConfig`：
     - 追加只读绑定卷 `spec.Binds`（代码 `/app/satlab`、运行态 `/state`、模型 `/model` 或 `/checkpoint`，以及 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）下只读挂载宿主机虚拟环境与 `/usr/lib` 等系统共享库）；
     - 覆写 `CPUQuota`、`Memory` 与 `CpusetCpus`（仅当 `CpusetOverride[name]` 为真时覆写）；
     - **零显存中继关键判断（L42–L48）**：`if gpu != ""` 才在 WSL 下挂载 `/dev/dxg` 设备（或在原生 Linux 下添加 `nvidia` `DeviceRequests`）。当 `gpu == ""`（40 颗中继星）时直接跳过，容器内根本看不到 GPU 设备！
3. **每次部署前生成 `satellite.json`（`configure()` L57–L109）**：
   - 首次在 WSL 运行时还会用宿主机空目录骨架打包 `rootfs.tar` 导入极简基础镜像 `local/satlab-wsl:ubuntu26.04`（镜像 `CMD` 为 `["/bin/sleep", "infinity"]`），容器启动零拷贝开销；
   - 更新 `daemon/config/config.json` 中的 `app.instance_capacity = cfg["satellites"]`（使 OpenSN 支持 48 乃至更多实例）。

### 3.4 宿主机守护进程拉起与 OpenSN 网络初始化：[`service.sh`](../../satellite-inference-main/deploy/opensn/service.sh) & [`opensn_controller.py`](../../satellite-inference-main/satlab/simulation/opensn_controller.py#L139-L172)

1. **[`deploy/opensn/service.sh`](../../satellite-inference-main/deploy/opensn/service.sh#L15-L30)**：
   - 用 `systemd-run --collect` 启动私有 `opensn-satlab-etcd`（`127.0.0.1:12379`）与 `opensn-satlab-daemon`（`127.0.0.1:18080`），轮询健康接口直到就绪。
2. **[`OpenSNController.initial()`](../../satellite-inference-main/satlab/simulation/opensn_controller.py#L139-L172)** 严格按 7 步把 48 星虚拟星座点亮：
   - **建拓扑（L140–L142）**：调用 REST（Representational State Transfer，表述性状态转移）API（Application Programming Interface，应用程序编程接口）`emulation/update` 注册镜像与默认资源，再发 `emulation/topology` 传入 48 个 `satellite` 实例与 88 条 `vlink`；
   - **起容器（L144–L146）**：等待全部 48 个容器创建完毕（超时已放宽至 `180 s`，L29），调用 `emulation/start` 启动；
   - **并发配回环与开内核转发（L147–L154）**：用 12 线程并发在 48 个容器内执行 `ip addr replace 10.251.{n//256}.{n%256}/32 dev lo` 并开启 `net.ipv4.ip_forward=1`、关闭反向路径过滤 `rp_filter=0`（星间非对称路由必需）；
   - **并发配 176 个链路网卡端点（L156–L165）**：为 88 条边的两端（共 176 个端点）分配不重叠的 `/30` 地址 `10.250.{offset//256}.{offset%256}/30` 并 `ip link set <dev> up`；
   - **放行网桥转发（L166–L167）**：`bridge_filter()` 在宿主机 `iptables DOCKER-USER` 链为每对 `veth` 网桥两端放行转发；
   - **下发初始 `tc` 整形并核验内核状态（L168–L169, `set_edge()` L87–L115）**：通过 OpenSN Python SDK（Software Development Kit，软件开发工具包）的 `EmulatorOperator.put_link_parameter()` 下发 `connect`、`delay`（微秒）、`bandwidth`（字节/秒 = `round(rate_mbps * 1e6 / 8)`），然后轮询宿主机 `ip -j link show` 与 `tc qdisc show dev <dev>-0/-1`，利用正则 `matches_shape()`（L55–L63）确认 `netem` 延时和 `tbf` 速率均在 `0.5%` 误差内真正落入内核，并把事件写入 `network-events.jsonl`；
   - **安装全网最短路转发表（L170–L171）**：调用 `install_routes()` 并持久化当前活跃链路到 `links.json`。

### 3.5 最短路计算与并发批量路由安装：[`satlab/simulation/routing_policy.py`](../../satellite-inference-main/satlab/simulation/routing_policy.py#L7-L50)

- **`next_hops(src, active)`（L7–L21）**：以边单向传播微秒延时 `max(1, delay)` 为边权跑堆优化 Dijkstra，返回 `{dest: first_hop_neighbor}` 下一跳映射（注意：模块三的规划器调用的就是**完全同一个函数**！）；
- **`install_routes(names, active, subnet, bus)`（L24–L50）**：
  - 为每颗源卫星 `src` 生成 47 条 `iproute2` 批处理指令：可达目标写 `route replace 10.251.x.y/32 via <peer_veth_ip> src 10.251.u.v`，不可达目标写 `route replace unreachable 10.251.x.y/32`；
  - 当容器数 `> 2` 时，通过 12 线程 `ThreadPoolExecutor` 并发执行 `docker exec -i <container> ip -batch -`，一次性将整张转发表原子写入容器内核。

---

## 4. 实际运行效果与真实产物样例

1. **48 星容器实测开销（`TinyMixtral`：`20261215T092826Z-48s-edb85e62`）**：
   - `opensn-topology.json` 中精确声明 `48` 个 `satellite` 实例、`88` 条 `vlink`；
   - 8 颗活跃星（`S21, S22, S25, S27, S29, S30, S31, S37`）分配到 `gpu: "0"`, `cpu_quota_us: 5001`, `memory_byte_int: 2147483648`（2 GiB），各自轮询绑定 1 个物理核；
   - 40 颗 `relay` 星全部 `gpu: null`, `mode: "none"`, `cpu_quota_us: 1001`, `memory_byte_int: 134217728`（128 MiB），`cpuset: "unpinned"`；
   - 宿主机总 RAM 实测仅占用约 **`9.3 / 23.5 GiB`**，GPU 显存 `4953 / 8151 MiB`，40 颗中继容器占用 **`0 MiB`** 显存。
2. **并发路由更新速度**：
   - 在全部 7 次 `6×8, 550 km` 48 星运行中，每 5 秒刷新 48 个容器共 `48 × 47 = 2256` 条内核路由的中位耗时仅 **`259.9–298.7 ms`**，未发生一次超时或路由丢包。

---

## 5. 常见疑问解答（FAQ）

1. **为什么业务通信全部走回环地址 `10.251.x.y/32`，而不是直接连点对点网卡地址 `10.250.x.y/30`？**
   因为卫星链路会动态断链与切换！如果 TCP（Transmission Control Protocol，传输控制协议）连接绑在某条 `veth` 网卡的 `10.250.x.y` 上，该链路一断开连接就彻底失效；而绑在永不宕机的回环接口 `lo`（`10.251.x.y/32`）上，当底层 `vlink` 断开时，内核路由表只需把 `10.251.x.y/32` 的下一跳 `via` 切换到另一条可用邻轨 `veth`，上层 PyTorch 的 TCP 长连接就能无感绕路继续传输，完全不中断！
2. **为什么中继容器内不跑任何业务程序，还能转发其他卫星的推理张量？**
   因为模块四在每个容器内开启了 Linux 内核路由转发（`sysctl net.ipv4.ip_forward=1`）并安装了到达全部 47 颗卫星的转发表。当 `S25` 发往 `S27` 的 TCP 数据包经由 `veth` 抵达同轨中继星 `S26` 时，Linux 内核网络协议栈直接在内核态查路由表、经由出向 `veth` 和宿主机 `tc netem`/`tbf` 队列转发出去，既 100% 真实经历了中继星的传播时延与带宽整形，又省去了用户态 Python 与 GPU 显存开销。
3. **为什么 `deploy/opensn/instance_spec.py` 改过之后必须在 WSL 里重跑 `rebuild-opensn`？**
   因为 `GO_HOOK` 是编译期嵌入 Go 二进制文件 `runtime/opensn/bin/NodeDaemon` 的代码，仅靠 `satlab.ps1 sync` 同步 Python 脚本不会重新编译 Go 程序；必须执行 `satlab.ps1 rebuild-opensn`（即 `bash deploy/opensn/install.sh`）重新生成 `NodeDaemon`。
