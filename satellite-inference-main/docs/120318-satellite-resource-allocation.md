# 卫星资源分配分析

**文档生成日期**：2026-12-03 18时 ｜ **最后一次修改日期**：2026-12-08 20时

本文分析当前实现如何把“卫星数量”变成容器数量，以及每个容器实际拿到哪些 CPU（Central Processing Unit，中央处理器）、内存、GPU（Graphics Processing Unit，图形处理器）、存储和网络资源。

结论先说：**卫星数量决定容器数量；CPU、主存和网络链路带宽/延时支持通过 `node_limits`、`link_limits` 与 `resource_policy` 做逐星和逐边异构配置（未配置时回落到全局 `container_limits` 与 `link_mbps`）；GPU 统一保持单卡共享；存储主要是共享只读挂载，不是每容器独立配额。**

> **本机硬件限制与项目决策（GPU 不做异构）**
>
> - **当前做法**：所有卫星容器全部共享同一张物理 GPU（`gpu_mode: shared`、`gpu_pool: ["0"]`，本机为单张 8 GB NVIDIA GeForce RTX 5060）。
> - **硬件与环境事实**：本机 GeForce RTX 5060 为消费级显卡，**硬件上明确不支持 MIG**（Multi-Instance GPU，多实例 GPU）；同时本机运行的 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 环境**不支持 MPS**（Multi-Process Service，多进程服务）（即便未来迁到原生 Linux，消费级卡启用 MPS 也只是软件/计算并发共享，无法提供硬件级算力和显存隔离）。
> - **明确结论**：在本机环境下**不可能实现卫星之间的 GPU 资源异构**。因此**本项目明确不考虑 GPU 资源异构，保持所有卫星共享同一张物理 GPU 的做法**；后续若需做卫星资源差异化，只考虑 CPU、主存或网络链路参数。

## 0. 先看这里（不需要懂参数）

### 0.1 五句话说明白

1. **几颗卫星，就起几个容器。** 九星就是 9 个容器；专家星也是卫星，所以也算一个容器。
2. **每个容器的 CPU 和内存上限是一样的。** 默认每个容器约 1 个 CPU 核、4 GiB 内存；不能给 S1 配 2 核、S2 配 1 核。
3. **所有容器共享同一张 GPU。** 九星示例只有一张 8 GB 显卡，9 个容器都往上放；没有“每颗星独立 1 GB 显存”这种硬切分。
4. **存储不是每颗星独立分配的。** 模型和代码在宿主上只有一份，9 个容器只读共享；日志和运行状态也放在同一个共享目录里。
5. **网络带宽和延迟是按“链路”设置的，不是按“容器”设置的。** 一条链路 100 Mbps，不代表每个容器只能分到 100 Mbps。

一句话总结：

> **容器数量按卫星数分；CPU/内存按容器平均分；GPU 按卫星选卡但默认共享；存储和网络不按容器独立切分。**

### 0.2 九星示例到底是什么样

| 项目 | 实际结果 | 直白解释 |
| --- | --- | --- |
| 容器 | 9 个 | 9 颗卫星，一颗一个容器 |
| 每个容器 CPU | 默认约 1 核 | 所有容器一样，不能单独改 |
| 每个容器内存 | 默认 4 GiB | 这是宿主内存上限，不是显存 |
| GPU | 9 个容器都用 GPU 0 | 只有一张卡，大家一起用 |
| 显存 | 不按容器切分 | 一个容器用多了，其他容器可能不够 |
| 模型权重 | 宿主一份，只读共享 | 不是每个容器复制 2.25 GB |
| 运行目录 | 9 个容器共享 `/state` | 日志文件名不同，但目录是一个 |
| 磁盘配额 | 没有 | 没有限定每个容器最多用多少磁盘 |
| 网络 | 12 条链路 | 带宽/延迟按链路设置，不按容器 |
| `node_profiles.usable_mib` | 只是规划估算 | 不是运行时显存限制 |

### 0.3 只需要记住这 4 个参数

| 参数 | 大白话 |
| --- | --- |
| `satellite_count` | 几颗卫星，就起几个容器 |
| `container_limits.nano_cpu` | 每个容器最多用多少 CPU；默认约 1 核，所有容器相同 |
| `container_limits.memory_byte` | 每个容器最多用多少内存；默认 4 GiB，所有容器相同；不是显存 |
| `gpu_pool` / `gpus` | 每颗卫星用哪张 GPU；九星示例所有卫星都用 GPU 0 |

其他参数的作用：

- `gpu_mode`：`shared` 是共享整张卡；`mps` 是共享计算；`mig` 才能把卡切成独立实例。
- `node_profiles.usable_mib`：给规划器看的“估算显存”，不是 Docker 或 GPU 的真实限制。
- `container_limits`：只控制 CPU 和内存，不控制显存、磁盘和网络。
- `resource-map.json`：只是记录“哪颗星用哪张卡”，不是调度器。

### 0.4 最容易误解的三件事

1. **“每个容器分配 4 GiB”不是“分配 4 GiB 显存”。**
   这 4 GiB 是宿主内存上限，显卡显存是另外一整套账。

2. **“每个容器分配 GPU”不等于“每个容器有独立 GPU”。**
   九星示例是 9 个容器抢同一张 8 GB 卡；`shared` 模式没有显存硬隔离。

3. **“存储分配”目前主要是共享，不是独立配额。**
   模型、代码、`/state` 都是共享的；每颗星没有自己的磁盘上限。

> 下面的第 1–11 节是代码级细节和参数来源。如果只想理解“资源到底怎么分”，读完第 0 节就够了；需要改代码时再看后面的部分。

## 1. 配置到容器的总流程

```text
constellation.yaml  satellite_count: N
        │
        ▼
config.resolve
  ├─ satellites = N
  ├─ gpus = selectors(host.gpu_pool / host.gpus, N)
  ├─ container_limits = {nano_cpu, memory_byte}
  └─ container_model_path = /model 或 /checkpoint/snapshots/...
        │
        ▼
experiment.provision
  ├─ freeze：写 resource-map.json、scenario.json、partition-plan.json
  └─ instance_spec.configure
        ├─ runtime/opensn/daemon/config/satellite.json
        │    ├─ Binds
        │    ├─ GPUs: {S1: gpu1, ..., SN: gpuN}
        │    └─ WSL: true/false
        └─ runtime/opensn/daemon/config/config.json
             └─ instance_capacity = N
        │
        ▼
OpenSNController.initial
  ├─ emulation/update：image + container_envs + resource_limit
  ├─ emulation/topology：N 个 satellite 实例 + 链路
  └─ daemon CreateContainer × N
        │
        ▼
deployment.start_workers
  └─ docker exec × N：设置 worker 环境并启动 satlab.inference.worker
```

关键代码：

- `satlab/config.py`：解析卫星数量、GPU 选择器、`container_limits`、模型容器路径；
- `satlab/resources/devices.py`：展开 `gpu_pool` 或校验 `gpus`；
- `satlab/orchestration/experiment.py`：冻结输入并调用部署；
- `deploy/opensn/instance_spec.py`：写 `satellite.json`、设置 `instance_capacity`、打补丁注入 GPU；
- `satlab/simulation/opensn_controller.py`：把 image/resource_limit/topology 交给 OpenSN；
- `third_party/opensn/daemon/pkg/handler/emulate_handler.go`：解析 CPU/内存字符串；
- `third_party/opensn/daemon/pkg/module/instance_module.go`：真正创建 Docker 容器并设置 cgroup（control group，控制组）；
- `satlab/orchestration/deployment.py`：给每个 worker 设置 `docker exec` 环境。

## 2. 卫星数量如何决定容器数量

`constellation.yaml` 的 `satellite_count` 被解析成 `cfg["satellites"]`。OpenSN 的 topology 为每个节点生成一个 `satellite` 实例：

```python
# satlab/simulation/opensn_controller.py
instances = [
    dict(type="satellite", extra={"sat": f"S{i}"}, device_need={})
    for i in self.nodes
]
```

同时在 `satellite.json` 中固定：

```json
{
  "GPUs": {"S1": "0", "S2": "0", "...": "0", "S9": "0"},
  "Binds": ["...", "..."]
}
```

并把 daemon 的 `instance_capacity` 设为卫星数：

```python
daemon["app"]["instance_capacity"] = cfg["satellites"]
```

因此：

- 卫星数 N → topology 中 N 个 `satellite` 实例；
- 每个实例对应一个 Docker 容器，名字形如 `satellite_<instance_id>`；
- 容器数量与流水线阶段数无关。九星 MoE 仍然是 9 个容器，只是其中 3 个是专家星。

## 3. CPU 和主存怎么分配

### 3.1 配置入口

`host.yaml` 或顶层配置可以写：

```yaml
container_limits:
  nano_cpu: "1G"
  memory_byte: "4G"
```

`config.resolve` 的默认值也是：

```python
limits = cfg.get("container_limits", {"nano_cpu": "1G", "memory_byte": "4G"})
```

`container_limits` 只允许这两个键，值必须是非空字符串。

注意：`OpenSNController.initial()` 只在当前没有已有实例时发送 `emulation/update`。如果复用上一次仍在运行的部署，新的 `container_limits` 不会重新应用，容器沿用原有 cgroup 限制。

### 3.2 CPU 的解析和限制

先记结论：默认 `1G` 约等于 1 个 CPU，且每个容器实际只绑一个核；下面的公式只是换算过程，可以跳过。

OpenSN 把字符串解析成整数：

- `nano_cpu: "1G"` 走十进制解析，`1G = 1e9`，即 1 个 CPU；
- `memory_byte: "4G"` 走二进制解析，`4G = 4 × 2^30` 字节，即 4 GiB。

在容器创建时：

```go
Resources: container.Resources{
    Memory:     instance.Resource.MemoryByte,
    CPUPeriod:  CPUPeriodUs,
    CPUQuota:   Max(1001, instance.Resource.NanoCPU*CPUPeriodUs/1e9+1),
    CpusetCpus: fmt.Sprintf("%d", localCpuCoreIndex),
}
```

其中 `CPUPeriodUs = 5000`。对默认 `1G`：

```text
CPUQuota = 1e9 * 5000 / 1e9 + 1 = 5001
CPUQuota / CPUPeriod = 5001 / 5000 ≈ 1.0002 CPU
```

但还有一个更硬的上限：`CpusetCpus` 只给每个容器一个 CPU 核。`GetCPUCoreIndex()` 在宿主 CPU 核之间轮询分配，所以每个容器实际被绑定到一个核。

另外，worker 启动时设置了：

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
```

因此当前容器的 CPU 计算基本是单核模式；`nano_cpu` 主要用于 cgroup 的 CPU 配额，但 cpuset 只有一个核。

### 3.3 主存限制

`memory_byte` 直接作为 Docker `Resources.Memory`，是宿主主存的 cgroup 上限，不是 GPU 显存上限。

默认每个容器 4 GiB。9 个容器意味着 9 个 4 GiB 的 cgroup 上限，但实际使用量由进程决定，不是预先占满 36 GiB。

需要注意：

- 所有卫星共用同一个 `container_limits`，**没有按卫星单独配置 CPU/主存**；
- `node_profiles.yaml` 里的 `usable_mib` 是**规划预算**，不是这里的主存限制，也不是 GPU 显存限制；
- 如果卫星数超过宿主 CPU 核数，`GetCPUCoreIndex()` 会回绕，多个容器可能共享同一个核，但代码不会报错。

### 3.4 Worker 运行环境

容器创建时的 `container_envs` 是空对象；真正的 worker 环境在 `deployment.start_workers()` 里通过 `docker exec -e` 设置：

```text
PYTHONPATH=/app
PYTHONDONTWRITEBYTECODE=1
PYTHONUNBUFFERED=1
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
HF_HUB_OFFLINE=1
HF_HOME=/tmp/hf
HOME=/tmp
CUDA_MODULE_LOADING=LAZY
TOKENIZERS_PARALLELISM=false
TRITON_CACHE_DIR=/state/triton-cache
PYTORCH_ALLOC_CONF=expandable_segments:False
```

WSL 模式额外设置：

```text
CUDA_VISIBLE_DEVICES=<该卫星的 gpu 选择器>
LD_LIBRARY_PATH=/usr/lib/wsl/lib
```

MPS 模式额外设置：

```text
CUDA_MPS_PIPE_DIRECTORY=/mps
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=<mps_percent>
```

这些是**进程级环境**，不是容器级 CPU/内存配额；线程数固定为 1，避免一个 worker 在单核 cpuset 上过度抢占。

## 4. GPU 怎么分配

### 4.1 `gpu_pool` 与 `gpus`

`host.yaml` 有两种写法：

```yaml
# 方式一：轮询池
gpu_pool: ["0", "1"]
```

```yaml
# 方式二：逐星精确指定
gpus: ["0", "0", "1", "1", "0", "0", "1", "1", "0"]
```

`satlab/resources/devices.py` 的规则：

- `gpus` 和 `gpu_pool` 不能同时出现；
- 没有 `gpus` 时，按 `pool[i % len(pool)]` 为第 i 颗星选 GPU；
- 最终数量必须正好等于卫星数 N；
- 每个值必须是非空字符串。

九星示例只有一张 GPU：

```yaml
gpu_mode: shared
gpu_pool: ["0"]
```

所以 S1–S9 全部映射到 GPU 0。

### 4.2 映射结果

`satlab/resources/placement.py` 生成：

```json
{
  "S1": {"host": "localhost", "gpu": "0", "mode": "shared"},
  "S2": {"host": "localhost", "gpu": "0", "mode": "shared"}
}
```

写入 `runtime/runs/<run>/resource-map.json`。

这个文件是**资源映射记录**，不是运行时调度器；真正生效的是 `cfg["gpus"]` 和 `satellite.json` 中的 `GPUs`。

### 4.3 容器如何拿到 GPU

`instance_spec.py` 生成 `satellite.json`：

```json
{
  "Binds": ["...", "..."],
  "GPUs": {"S1": "0", "S2": "0", "...": "0"},
  "WSL": true
}
```

OpenSN 的 Go 代码在 `ContainerCreate` 前读取这个文件，按实例的 `sat` 标签取 GPU：

- WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）模式：挂载 `/dev/dxg`；
- 原生 Linux：设置 `DeviceRequests`，使用 `nvidia` 驱动和对应 device ID；
- `gpu_mode: mps`：额外挂载 MPS（Multi-Process Service，多进程服务）管道，并设置 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`；
- `gpu_mode: mig`：`gpus` 必须是预先配置的 MIG（Multi-Instance GPU，多实例 GPU）UUID（Universally Unique Identifier，通用唯一识别码），且只能用于原生 Linux。

### 4.4 GPU 显存有没有按容器分配

**共享模式下没有。**

`gpu_mode: shared` 让多个容器看到同一张 GPU，Docker 只做设备暴露，不做显存硬隔离。`container_limits.memory_byte` 限制的是宿主主存，不是显存。

可以做到的隔离方式：

- `mps`：按线程百分比共享计算，不是显存硬限制；
- `mig`：把 GPU 切成 MIG 实例，能提供更明确的显存/计算隔离，但需要原生 Linux 和预先创建好的 MIG UUID，WSL 不支持。

九星示例是 `shared` + 单张 8 GB GPU，所以 9 个容器共享同一张卡；实测加载完成约 6.5 GB，剩余空间很小。

## 5. 存储怎么分配

当前实现**没有给每个容器分配独立的存储配额**。它使用三类挂载：

```text
/app/satlab          ← 项目源码，只读
/model 或 /checkpoint ← 模型权重，只读
/state               ← 本次 run 的状态目录，读写，所有容器共享
```

OpenSN 自己还会在 `instance_module.go` 中把宿主的共享目录挂到容器的 `/share`。这是 OpenSN 的共享目录，不是每颗卫星独立的存储。

### 5.1 镜像和可写层

所有卫星容器使用同一个 `image`。Docker 给每个容器一个可写层，但这个层没有设置磁盘配额，也没有单独的 volume。

WSL 模式为了复用宿主运行环境，会额外只读挂载：

- 配置的 `venv`；
- Python 解释器；
- `/usr/bin`、`/usr/sbin`、`/usr/lib`、`/usr/lib64`、`/usr/libexec`；
- `/usr/include`、`/usr/share/zoneinfo`；
- `/etc/ld.so.cache`。

如果基础镜像不存在，`instance_spec.py` 会从宿主根文件系统生成 `rootfs.tar` 并 `docker import`。这部分是**所有容器共享的镜像**，不是每容器复制一份。

### 5.2 模型权重

模型路径由 `model.yaml` 的 `model_path` 决定。`config.resolve` 生成 `container_model_path`：

- 普通目录：宿主机模型目录挂到 `/model:ro`；
- Hugging Face 缓存快照：挂载整个 snapshots 父目录到 `/checkpoint:ro`，worker 读取 `/checkpoint/snapshots/<hash>`。

所以模型权重在宿主上只有一份，9 个容器只读共享。宿主的 page cache 也可以被多个容器复用。

### 5.3 `/state` 是共享的

`instance_spec.configure` 把同一个 `state` 目录挂到所有容器的 `/state`：

```python
binds = [f"{APP}:/app/satlab:ro", f"{state}:/state", model_bind]
```

`state` 是 `runtime/runs/<run-id>`。因此：

- 所有容器共享 `scenario.json`、`logs/`、`triton-cache` 等；
- worker 日志按卫星写成 `/state/logs/S<n>.log`，文件不同但目录共享；
- `TRITON_CACHE_DIR=/state/triton-cache` 也是共享的；
- `/tmp/satellite.ready`、`HOME=/tmp`、`HF_HOME=/tmp/hf` 在各自容器的可写层里，不共享。

`/state` 共享简化了日志和状态收集，但也意味着没有按容器隔离的持久化目录。

### 5.4 没有磁盘配额

当前没有设置：

- Docker `StorageOpt`；
- 每容器 volume 大小；
- `/state` 的 quota；
- 日志轮转或磁盘上限。

如果模型或日志持续增长，占用的是宿主磁盘。对“每颗星独立存储配额”的需求，当前实现不满足。

## 6. 网络资源怎么分配

容器的 Docker 配置是：

```go
Privileged:  true,
NetworkMode: "none",
```

也就是说，Docker 不提供 bridge 网络；OpenSN 在容器启动后创建 veth 链路、配置 IP（Internet Protocol，网际协议）地址、路由和 `tc`（traffic control，流量控制）规则。

`network.yaml` 控制：

```yaml
link_mbps: 100
delay_us: 2000
return_delay_us: 4000
acquire_km: 1650
switch_acquire_km: 1100
hysteresis_km: 50
```

每条链路使用 `tc netem` 设置延迟/丢包，用 `tbf` 设置速率；每个方向单独设置。链路级资源是：

- 带宽：`link_mbps`；
- 延迟：`delay_us` / `return_delay_us`；
- 是否建链：距离、遮挡、`acquire_km`；
- 路径：集中式最短路径路由。

这不是“每个容器分配 100 Mbps”的容器级带宽配额；同一个容器的不同链路可以有不同的延迟/速率。当前也没有按容器设置网络优先级或 CPU 中断隔离。

## 7. `node_profiles.yaml` 是规划资源，不是运行时资源

`node_profiles.yaml` 的字段：

```yaml
defaults:
  usable_mib: 700
  prefill_ms_per_layer: 1.6
  decode_ms_per_layer: 0.55
  embed_prefill_ms: 0.2
  embed_decode_ms: 0.12
  head_prefill_ms: 0.8
  head_decode_ms: 0.8
```

`satlab/planning/cost.py` 会：

- 把每个卫星的 `usable_mib` 按 GPU 汇总；
- 如果配置了 `device_budget_mib`，检查同一 GPU 上所有卫星的逻辑显存之和；
- `orbit_aware` 在搜索层区间时检查 `memory_mib <= nodes[node]["usable_mib"]`。

但这些只是**规划约束**：

- 不会写入 Docker `container_limits`；
- 不会限制 GPU 显存；
- 不会自动把卫星放到不同 GPU；
- `manual` 或 `balanced` 分层不会走这套规划器，九星 MoE 示例是 `manual`，所以它的 `node_profiles.yaml` 实际上只被归档，不参与分配。

真正的运行时 GPU 映射仍然只由 `gpu_pool`/`gpus` 决定。

## 8. 九星 MoE 示例的实际分配

`examples/local-rtx4060-moe-9sat-ep/host.yaml`：

```yaml
host: localhost
image: local/satlab-wsl:ubuntu26.04
reuse_wsl_runtime: true
venv: ../../runtime/worker/python
gpu_mode: shared
gpu_pool: ["0"]
```

推导结果：

| 资源 | 实际值 |
| --- | --- |
| 容器数 | 9 |
| 每个容器 CPU | 默认 `1G`，约 1 CPU；cpuset 单核 |
| 每个容器主存上限 | 默认 `4G`，4 GiB |
| 9 个容器主存上限合计 | 36 GiB（cgroup 上限，不等于实际占用） |
| GPU | 9 个容器都映射到 GPU 0 |
| GPU 显存隔离 | 无，shared 模式 |
| 模型权重 | 宿主一份，只读挂载 |
| `/state` | 9 个容器共享同一个 run 目录 |
| 每容器独立磁盘配额 | 无 |
| 网络 | 12 条链路，按 `network.yaml` 设置 `tc` |
| `node_profiles.usable_mib` | 规划/归档值，不参与实际分配 |

如果宿主 CPU 核数少于 9，`CpusetCpus` 会回绕，部分容器共享 CPU 核；代码不会阻止这种情况。

## 9. 当前实现的限制

1. **CPU/主存不能按卫星差异化**：`container_limits` 是全局的，所有卫星容器相同。
2. **`node_profiles` 不落到运行时**：它是规划输入，不是 cgroup/GPU 配额。
3. **共享 GPU 没有显存硬隔离**：`shared` 模式下所有容器竞争同一张卡；`mps` 也只是计算共享。
4. **存储没有按容器配额**：模型和源码只读共享，`/state` 共享，Docker 可写层无上限。
5. **网络没有容器级带宽配额**：带宽和延迟是链路级的。
6. **cpuset 固定单核**：即使 `nano_cpu` 设置大于 1，cpuset 仍只给一个核。
7. **`resource-map.json` 不是调度器**：它记录 S→GPU 映射，实际注入由 `satellite.json` 和 OpenSN Go hook 完成。
8. **MIG 仅原生 Linux**：WSL 示例不能用 MIG；MPS 需要外部服务。
9. **磁盘/日志无轮转**：长时间实验可能占用宿主磁盘。
10. **容器以 privileged 启动**：`instance_module.go` 设置了 `Privileged: true`，便于 OpenSN 操作网络命名空间；这也意味着容器拥有较高宿主权限，生产环境需要额外限制。

## 10. 如果要支持“每颗星独立资源”

需要改动的方向：

1. **per-instance resource**：让 `topology_spec` 的每个 `satellite` 实例带自己的 `nano_cpu`/`memory_byte`，而不是使用类型级的 `resource_limit`；
2. **per-satellite GPU/显存**：在 `satellite.json` 中增加每颗星的 GPU/MIG 信息，并在 Go hook 中注入；
3. **per-container storage**：为每颗星创建独立 state/volume，设置 `StorageOpt` 或 quota；
4. **per-container network**：如果要做容器级带宽，需要在 veth/tc 之外增加 cgroup 网络或每容器 qdisc；
5. **规划与运行时统一**：把 `node_profiles.usable_mib` 与实际 GPU 配额关联，而不是只做离线估算；
6. **资源校验**：启动前检查 N 与宿主 CPU 核数、GPU 数、内存总量，而不是只检查 GPU selector 数量。

## 11. 三个常见问题

### 11.1 能不能给每颗卫星分配不同的 CPU、内存、GPU、显存？

先给结论：

| 资源 | 当前能不能按卫星不同 | 说明 |
| --- | --- | --- |
| CPU | **可以** | 全局默认 `container_limits` + `node_limits[id].{nano_cpu,cpuset,cpu_threads}` 通过 OpenSN Go 钩子逐星覆写 cgroup |
| 内存 | **可以** | `node_limits[id].memory_byte` 逐星覆写容器宿主内存上限，非显存 |
| 网络带宽与延时 | **可以** | 支持 `node_limits[id].{link_mbps,extra_delay_ms}` 与 `link_limits["A-B"].{link_mbps,extra_delay_ms,delay_ms}` |
| 用哪张 GPU | **可以（多卡时）** | `gpus` 按卫星顺序写，本机单卡下所有星共享 GPU 0 |
| 每颗星多张 GPU | **不能，需要改** | 现在 `GPUs` 的每个值是单个 GPU |
| 显存与 GPU 算力异构 | **本机不可能** | 仅 MIG 可硬切分；本机无 MIG/MPS 条件，**本项目明确不做 GPU 资源异构** |
| 存储 | **不能按容器配额** | 目前是共享只读模型 + 共享 `/state` |

#### CPU、内存与网络：已通过“逐实例覆盖”落地

当前平台已按上述**做法 A** 完成落地：

- **解析与容量准入**：`satlab/resources/limits.py` 解析 `node_limits`、`link_limits` 与 `resource_policy`（`allow` / `warn` / `forbid`），并在 `deploy/opensn/instance_spec.py` 中按 `auto` / `unpinned` / 显式核心列表生成每星 `CPUQuota`、`MemoryByte`、`Cpuset` 与 `CpusetOverride` 写入 `satellite.json`。
- **Go 钩子覆写与线程同步**：`GO_HOOK` 按卫星标签将逐星资源写入容器 `hostConfig.Resources`，`satlab/orchestration/deployment.py` 与 `satlab/inference/worker.py` 同步设置进程线程数并上报容器 `cgroup v2` 实际生效值，由 `satlab/observability/verify.py` 离线核验。
- **链路异构**：`satlab/simulation/topology.py` 与 `OpenSNController` 支持逐边差异化带宽与固定/叠加延时（见示例 `examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml`）。

以下保留该设计决策的背景对比：OpenSN 上游的 `AddTopologyHandler` 会给每个实例使用**类型级** `ResourceLimit`：

```go
Resource: typeConfig.ResourceLimit
```

所以即使 topology 里给某个实例写了不同资源，也会被类型配置覆盖。当前项目的 `container_limits` 正是这个类型级配置，所有 `satellite` 实例相同。

要按卫星区分，推荐两种做法：

**做法 A：扩展现有的 GPU hook（改动最小）**

`instance_spec.py` 已经在生成 `satellite.json`，Go hook 也已经按 `sat` 标签读取每颗星的 GPU。可以在同一个文件里增加：

```json
{
  "GPUs": {"S1": "0", "S2": "0"},
  "CPUQuota": {"S1": 5001, "S2": 10001},
  "MemoryByte": {"S1": 4294967296, "S2": 8589934592},
  "Cpuset": {"S1": "0", "S2": "1-2"}
}
```

然后在 Go hook 里覆盖：

```go
name := instance.Extra["sat"]
hostConfig.Resources.CPUQuota = spec.CPUQuota[name]
hostConfig.Resources.Memory = spec.MemoryByte[name]
hostConfig.Resources.CpusetCpus = spec.Cpuset[name]
```

同时需要：

- 在 Python 配置里增加逐星资源字段，例如 `node_limits`；
- 在 `config.resolve` 校验每颗星都有值，并检查 N 个值；
- 在 `instance_spec.configure` 把值写进 `satellite.json`；
- 重新生成并编译 OpenSN 的 `instance.go` 与 `NodeDaemon`（由 `deploy/opensn/install.sh` 完成；`deploy/wsl/setup.sh` 只安装 Python 虚拟环境，不会编译 OpenSN）；
- 如果给某颗星分配多核（如上例 `S2` 配额 2 核且 `Cpuset` 为 `"1-2"`），还必须同步放开 `satlab/orchestration/deployment.py` 中的 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 以及 `satlab/inference/worker.py` 末尾硬编码的 `torch.set_num_threads(1)`，否则单个 worker 在 CPU 侧仍是单线程运行；
- 注意 cpuset 不要重复分配同一个核，除非你就是要超卖。

**做法 B：按资源档位拆多个实例类型**

`emulation/update` 可以注册多个类型，例如：

```json
{
  "satellite_small": {"resource_limit": {"nano_cpu": "1G", "memory_byte": "4G"}},
  "satellite_large": {"resource_limit": {"nano_cpu": "2G", "memory_byte": "8G"}}
}
```

topology 里每颗星选择不同 `type`。代价是：

- Go hook 里 `instance.Type == "satellite"` 要改成前缀匹配；
- `inventory()` 以及 `stop_deployment()`（`satlab/simulation/opensn_controller.py` 中写死了 `r["type"] != "satellite"`）对 `type` 的检查都要放宽，否则清理部署时会报错；
- 资源档位是离散的，不如做法 A 灵活。

**做法 C：改 OpenSN 上游协议**

让 `AddTopologyReq` 支持每个实例自带 `resource`，并让 `AddTopologyHandler` 不再无条件使用类型配置。这是最干净的长期方案，但要改 OpenSN 的数据模型和接口。

#### GPU：每颗星用不同卡，已经可以

例如两张卡：

```yaml
gpus: ["0", "1", "0", "1", "0", "1", "0", "1", "0"]
```

第 i 个值对应 S(i+1)。这会写进 `satellite.json` 的 `GPUs`，并在原生 Linux 上变成每个容器的 `DeviceRequests`。

如果每颗星需要**多张 GPU**，还要改：

- `gpus` 支持每项是列表；
- `satellite.json` 的 `GPUs` 值改成数组；
- Go hook 的 `DeviceIDs` 从 `[]string{gpu}` 改成数组；
- WSL 的 `/dev/dxg` 只有一个设备节点，不能按容器切多张卡，最终仍要靠 `CUDA_VISIBLE_DEVICES` 选择。

#### 显存：共享模式下没有“每容器固定显存”

`shared` 模式只是把整张卡暴露给多个容器，没有显存配额。`memory_byte` 管的是宿主内存，不是显存。

如果一定要“每颗星固定显存”，只有两条路：

1. **MIG（推荐，硬隔离）**：每个容器拿一个 MIG 实例，显存和 SM 都是固定的；需要支持 MIG 的数据中心 GPU，且在原生 Linux 上预先创建 MIG 实例。
2. **进程级软限制**：在每个 worker 里调用
   `torch.cuda.set_per_process_memory_fraction(...)`。这只能限制该 PyTorch 进程的分配器，不是驱动级隔离；进程可以绕过，多个进程之间也不保证总和。

### 11.2 MPS 和 MIG 是什么？迁移到原生 Linux 能固定 GPU 计算资源和显存吗？

#### MPS

MPS（Multi-Process Service，多进程服务）是 NVIDIA 的软件服务，让多个 CUDA（Compute Unified Device Architecture，统一计算设备架构）进程共享同一张 GPU。它主要解决多进程各自创建 CUDA 上下文、频繁上下文切换的问题。

特点：

- MPS 支持多进程在多组 SM（Streaming Multiprocessor，流式多处理器）上**空间并发执行**以减少上下文切换开销，而不是严格把固定的物理 SM 或 CUDA 核心绑定给某个容器；
- `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 限制的是活跃线程百分比，不是固定的 CUDA 核数；
- 较新架构上 MPS 支持通过 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 设置软件级的每进程显存上限（本项目未接入），但不提供类似 MIG 的硬件级显存分区、显存带宽与二级缓存硬隔离；
- **WSL 2 不支持 MPS**，本机环境无法启用；
- 适合提高利用率，不适合做严格的硬件资源异构或性能隔离。

当前项目支持：

```yaml
gpu_mode: mps
mps_percent: 50
```

并要求外部已经启动 MPS 服务，设置 `CUDA_MPS_PIPE_DIRECTORY`；`instance_spec.py` 会把 pipe 挂到 `/mps`。

#### MIG

MIG（Multi-Instance GPU，多实例 GPU）是硬件级切分。它把一张支持的 GPU 切成多个独立实例，每个实例有：

- 固定的 SM 数量，也就是固定的一部分 CUDA 核心；
- 固定的显存切片；
- 独立的内存带宽和 L2（Level 2，二级缓存）缓存；
- 独立的 MIG UUID，可单独分配给容器。

特点是：

- **计算和显存都是硬隔离**；
- 不能把 MIG 实例再“超卖”出超过物理显存的容量；
- 仅 A100/A30/H100 等支持 MIG 的数据中心 GPU 可用；**GeForce RTX 5060 这类消费级显卡硬件上明确不支持 MIG**；
- 需要管理员预先创建 MIG 实例；
- WSL 不支持 MIG，必须原生 Linux。

#### 迁移到原生 Linux 后能不能固定？

**原生 Linux 是必要条件，但不是充分条件。**

- 如果 GPU 支持 MIG，并且已经创建好 MIG 实例：可以做到每个容器固定 SM/CUDA 资源 + 固定显存。一个容器分配一个 MIG UUID，隔离性最好。
- 如果 GPU 不支持 MIG：原生 Linux 也只能共享整张卡；可以用 MPS 做时分共享，但**不是固定 CUDA 核数，也不是固定显存**。
- `CUDA_VISIBLE_DEVICES` 只是“选哪张卡/哪个 MIG 设备”，不是“分多少计算能力”。

所以：

```text
要固定 GPU 计算资源 + 显存：
  原生 Linux + 支持 MIG 的 GPU + 预先创建的 MIG 实例 + 一容器一 MIG

只做共享：
  shared 或 MPS，都是共享/时分，不是硬分区
```

当前代码已经支持 `gpu_mode: mig` 的校验（要求原生 Linux、`gpus` 是 `MIG-...` UUID），但**不会自动创建 MIG 实例**；MIG 实例需要事先由管理员创建。

**本机项目决策**：由于当前计算机为单张消费级 GeForce RTX 5060 且运行在 WSL 2 下，既不具备 MIG 硬件条件也不支持 MPS（即便迁移到原生 Linux，单张消费级卡也只能软件共享而不能硬件级异构切分），因此**本项目不考虑卫星的 GPU 资源异构，所有卫星统一共享同一张物理 GPU（`gpu_mode: shared`）**。

### 11.3 所有容器的资源之和超过宿主实际资源，还能正常运行吗？

先区分两件事：

- **限制之和**超过宿主：可以启动，因为 Docker 的限制是“上限”，不是“预留”；
- **实际使用之和**超过宿主：可能 OOM（Out Of Memory，内存/显存不足）、被杀、变慢，不能保证正常运行。

| 资源 | 超卖后的行为 |
| --- | --- |
| CPU | cgroup 配额 + cpuset 调度；会争抢 CPU、变慢，但通常不会直接崩 |
| 内存 | Docker `Memory` 是上限不是预留；实际用量超过宿主会触发 OOM killer，可能杀进程/容器 |
| 共享 GPU 显存 | 没有每容器上限；CUDA 分配失败会报 OOM，worker 可能退出 |
| MIG 显存 | 每个 MIG 固定；不能创建超过物理容量的 MIG；单个 MIG 内超了会 OOM |
| MPS | 计算和显存都共享；会争抢，可能 OOM |
| 磁盘 | 没有配额；写满宿主磁盘会导致日志/结果/容器失败 |
| 网络 | 链路 `tc` 限速；超卖表现为排队、延迟升高，通常不是直接崩溃 |

几个具体例子：

- 9 个容器各 4 GiB 内存上限，合计 36 GiB；宿主只有 32 GiB。**可以启动**，因为不是预留；但如果 9 个进程实际各用 3.5 GiB，就会 OOM。
- 9 个容器共享一张 8 GB 卡；当前加载完约 6.5 GB。**能跑**，但再多一个请求或更大上下文就可能 CUDA OOM。
- 9 个容器各 1 核，宿主只有 8 核；cpuset 会回绕，两个容器共享一个核，**能跑但变慢**。
- 磁盘写满：没有配额，日志和模型缓存可能把宿主写满，随后容器/结果写入失败。

当前代码没有做“总量不得超过宿主”的准入检查：

- `validate_host` 在 WSL 模式下只检查 `/dev/dxg` 与 Python 虚拟环境，在原生 Linux 模式下只检查 Docker 镜像，并不校验宿主机物理 GPU 设备或 MIG UUID 是否存在；
- `instance_spec` 只检查 GPU 选择器数量是否等于卫星数；
- `node_profiles.device_budget_mib` 是可选规划检查，不是运行时限制；
- 没有检查 N × CPU/内存是否超过宿主，也没有检查 N 个容器的显存总和。

所以答案是：

> **CPU 超卖通常还能跑，只是变慢；内存/显存超卖可能 OOM 或杀进程，不能保证正常运行；磁盘写满会直接失败；网络超卖主要是延迟变差。**

要稳定运行，应该：

1. 让 `container_limits` 的总和小于宿主实际资源，并留余量；
2. 显存用 MIG 做硬分区，或限制并发/上下文；
3. 启动前做宿主 CPU、内存、GPU 容量检查；
4. 监控实际使用量，而不是只看配置上限；
5. 不要把 `node_profiles.usable_mib` 当成真实显存限制。

## 12. 相关代码与文档

| 文件 | 作用 |
| --- | --- |
| [satlab/config.py](../satlab/config.py) | 卫星数、GPU、`container_limits`、`node_limits`、`link_limits`、模型路径解析 |
| [satlab/resources/limits.py](../satlab/resources/limits.py) | 逐星计算/主存与逐链路带宽/延时异构解析及容量校验 |
| [satlab/resources/devices.py](../satlab/resources/devices.py) | `gpu_pool`/`gpus` 选择与 `gpu_mode` 校验 |
| [satlab/resources/placement.py](../satlab/resources/placement.py) | S→GPU 及逐星计算/主存/网络资源映射 |
| [satlab/orchestration/experiment.py](../satlab/orchestration/experiment.py) | 冻结、run 目录、provision |
| [deploy/opensn/instance_spec.py](../deploy/opensn/instance_spec.py) | 挂载、`satellite.json`、GPU/资源覆盖 hook、capacity |
| [satlab/simulation/opensn_controller.py](../satlab/simulation/opensn_controller.py) | `emulation/update`、topology、容器启动 |
| [instance_module.go](../third_party/opensn/daemon/pkg/module/instance_module.go) | Docker cgroup/cpuset 实际创建 |
| [emulate_handler.go](../third_party/opensn/daemon/pkg/handler/emulate_handler.go) | CPU/内存字符串解析 |
| [deployment.py](../satlab/orchestration/deployment.py) | worker 环境、`CUDA_VISIBLE_DEVICES`、启动 |
| [node_profiles.yaml](../examples/local-rtx4060-moe-9sat-ep/node_profiles.yaml) | 规划用节点性能/显存预算 |
| [120820-satellite-resource-heterogeneity-changes.md](120820-satellite-resource-heterogeneity-changes.md) | 卫星计算/主存/网络异构改造说明与实测记录 |
| [113010-configuration.md](113010-configuration.md) | 配置字段总览 |
| [113010-architecture.md](113010-architecture.md) | 系统架构与数据流 |
