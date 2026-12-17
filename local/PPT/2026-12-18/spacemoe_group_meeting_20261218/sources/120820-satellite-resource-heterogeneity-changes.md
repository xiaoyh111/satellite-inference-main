# 卫星资源异构改造说明

**文档生成日期**：2026-12-08 20时 ｜ **最后一次修改日期**：2026-12-08 20时

本文档说明在九星单层 MoE（Mixture of Experts，混合专家）专家并行基线之上，新增**逐星计算（CPU（Central Processing Unit，中央处理器）配额、绑核集合、线程数）、宿主主存上限及逐星/逐链路网络（带宽与单向延时）异构能力**的完整改动。基线提交为 `01f32c8`，实现提交为 `e715e80` 与 `5bb469a`。

---

## 1. 目标与范围

### 1.1 改造前基线

- **CPU 与主存同构**：所有卫星容器共用全局 `container_limits`（默认 `nano_cpu: "1G"`、`memory_byte: "4G"`），不能按卫星区分配置；
- **单核绑核与单线程**：OpenSN `CreateContainer` 按物理核轮询把每个容器固定绑到 1 个 CPU 核，且 [deployment.py](../satlab/orchestration/deployment.py) 与 [worker.py](../satlab/inference/worker.py) 硬编码单线程；
- **网络同构**：[network.yaml](../examples/local-rtx4060-moe-9sat-ep/network.yaml) 仅支持全局 `link_mbps`，各条星间链路传播时延完全由轨道距离与光速决定，不支持逐星或逐边自定义带宽与附加/固定延时；
- **缺乏容量准入**：启动前不检查总 CPU 核数与总主存是否超出宿主机实际资源。

### 1.2 本次目标

- **逐星计算与主存异构**：支持通过 `node_limits` 为每颗卫星单独配置 `nano_cpu`、`memory_byte`、`cpuset` 与 `cpu_threads`，真实落入容器 Linux `cgroup`（Control Group，控制组）v2，并同步修改工作进程线程数；
- **逐星/逐链路网络异构**：支持在 `node_limits` 配置节点默认 `link_mbps` 与 `extra_delay_ms`，并通过 `link_limits` 按候选边覆盖 `link_mbps`、叠加延时 `extra_delay_ms` 或固定延时 `delay_ms`，真正下发到 Linux `tc`（Traffic Control，流量控制）的 `netem` 与 `tbf`（Token Bucket Filter，令牌桶过滤器）规则；
- **宿主机容量准入**：新增 `resource_policy`（`allow` / `warn` / `forbid`），在部署前校验单星与整体是否超卖宿主机核心数和主存；
- **闭环核验与向下兼容**：worker 在 `ready` 事件上报容器内部实际生效的 `cgroup` 参数，由 `satctl verify` 离线核对；旧有七星与九星配置无需修改即可继续运行。

### 1.3 明确不做

- **不做 GPU（Graphics Processing Unit，图形处理器）资源异构**：受本机单张消费级 GeForce RTX 5060 硬件不支持 MIG（Multi-Instance GPU，多实例图形处理器）与 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 不支持 MPS（Multi-Process Service，多进程服务）的限制，所有卫星继续统一通过 `gpu_mode: shared` 共享同一张物理 GPU 0；
- **不做单容器磁盘配额**：WSL 2 的 `overlayfs` 存储驱动不支持 Docker 单容器磁盘配额；
- **不直接修改 `third_party/opensn/` 上游源码**：保持通过 Go overlay 补丁注入定制逻辑。

---

## 2. 方案设计与配置语法

### 2.1 配置字段与解析优先级

在 `experiment.yaml` / `host.yaml` 中新增三个可选配置项（未填写时退回原有全局默认值）：

```yaml
resource_policy: forbid   # allow | warn(默认) | forbid
node_limits:
  "1":
    nano_cpu: "2G"        # 十进制，>= 200M
    memory_byte: "2G"     # 二进制，>= 64M
    cpuset: "auto"        # "auto"(默认) | "unpinned" | 如 "0-1"
    cpu_threads: 2        # 可选，默认 max(1, nano_cpu // 1e9)
    link_mbps: 200        # 节点默认链路带宽
    extra_delay_ms: 0.0   # 节点附加单向时延（ms）
link_limits:
  "3-7":
    link_mbps: 200
    extra_delay_ms: 0.0
  "5-7":
    link_mbps: 50
    delay_ms: 8.0         # 固定单向时延，与 extra_delay_ms 互斥
```

优先级规则：
- **卫星资源**：`node_limits[id]` 覆盖全局 `container_limits` 与 `link_mbps`；
- **链路带宽**：`link_limits["a-b"].link_mbps` > `min(node_limits[a].link_mbps, node_limits[b].link_mbps)` > 全局 `link_mbps`；
- **链路时延**：若 `link_limits` 指定 `delay_ms`，则采用固定单向时延（不再随轨道距离变化）；否则采用 `轨道传播时延 + extra_delay_ms`，其中 `extra_delay_ms` 优先取 `link_limits` 指定值，否则取两端节点 `extra_delay_ms` 之和。

### 2.2 关键工程实现细节

1. **多核绑核分配（`cpuset: "auto"`）**：
   - 依据 `min(host_cpus, max(1, ceil(nano_cpu / 1e9)))` 为每颗星连续轮询分配对应数量的物理逻辑核，修复了此前“配 2 核配额仍只绑 1 个核”的问题；
   - 通过 `satellite.json` 中的 `CpusetOverride` 布尔映射区分“未配置”与“显式不绑核 `unpinned`（空字符串）”。
2. **Docker `systemd` 驱动 `cpu.max` 1% 取整兼容**：
   - 在 WSL 2 的 `systemd` cgroup v2 驱动下，Docker 会把 `CpuQuota / CpuPeriod` 转成向上取整到 1% 的百分比（例如 `period=5000` 微秒、`quota=10001` 微秒会被写成 `10050` 微秒，相对偏差不超过 `period / 100`）。
   - [verify.py](../satlab/observability/verify.py) 对内核 `cpu_quota_us` 采用 `[expected_quota, expected_quota + ceil(period / 100)]` 范围校验，既兼容 `cgroupfs` 精确值也兼容 `systemd` 取整，同时能严格区分 0.5 核、1 核与 2 核。

---

## 3. 逐文件改动清单

### 3.1 核心代码与 OpenSN 钩子

| 文件 | 类型 | 改动说明 |
| --- | --- | --- |
| [`satlab/resources/limits.py`](../satlab/resources/limits.py) | 新增 | 解析十进制/二进制资源单位、合法性边界、`node_limits`/`link_limits` 合并、`cpuset` 自动分配与宿主机容量准入校验 |
| [`satlab/config.py`](../satlab/config.py) | 修改 | 允许 `node_limits`、`link_limits`、`resource_policy`，生成 `cfg["satellite_limits"]` 与 `cfg["resolved_links"]` |
| [`satlab/resources/placement.py`](../satlab/resources/placement.py) | 修改 | 扩展 `resource-map.json`，在保持 GPU 共享信息的同时归档每星计算/主存/网络配额 |
| [`satlab/simulation/topology.py`](../satlab/simulation/topology.py) | 修改 | `from_positions()` 按 `resolved_links` 应用逐边差异化带宽及固定/叠加单向时延 |
| [`satlab/simulation/opensn_controller.py`](../satlab/simulation/opensn_controller.py) | 修改 | 新增 `edge_defaults()`，初始建网按每条边的异构默认值配置带宽和延时 |
| [`satlab/orchestration/experiment.py`](../satlab/orchestration/experiment.py) | 修改 | `restore` 命令恢复链路时改用 `ctrl.edge_defaults(edge)` |
| [`deploy/opensn/instance_spec.py`](../deploy/opensn/instance_spec.py) | 修改 | `configure()` 写入逐星 `CPUQuota`/`MemoryByte`/`Cpuset`/`CpusetOverride` 到 `satellite.json`；扩展 `GO_HOOK` 覆写 `hostConfig.Resources` |
| [`satlab/orchestration/deployment.py`](../satlab/orchestration/deployment.py) | 修改 | `validate_host()` 调用宿主机容量检查；`start_workers()` 按星注入线程数环境变量；`status()` 通过 `docker inspect` 回报各容器实际资源 |
| [`satlab/inference/worker.py`](../satlab/inference/worker.py) | 修改 | 从 `SATLAB_CPU_THREADS` 设置 `torch.set_num_threads()`；读取 `/sys/fs/cgroup/{cpu.max,memory.max,cpuset.cpus.effective}` 并在 `ready` 事件上报 `resources` |
| [`satlab/observability/verify.py`](../satlab/observability/verify.py) | 修改 | 离线比对 `ready.resources` 与 `resource-map.json`，对无 `resources` 字段的旧运行目录自动跳过 |

### 3.2 示例、测试、脚本与文档

| 文件 | 类型 | 改动说明 |
| --- | --- | --- |
| [`examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml`](../examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml) | 新增 | 九星不超卖异构对照实验（合计 10 核 ≤ 12 核、13.5 GiB ≤ 15 GiB RAM（Random Access Memory，随机存取存储器），`resource_policy: forbid`，链路 40–200 Mbps） |
| [`tests/resources/check_hetero_limits.py`](../tests/resources/check_hetero_limits.py) | 新增 | 无 GPU 单元测试：单位解析、互斥/越界校验、`cpuset` 分配、三种超卖策略、链路计算及篡改内存/配额/核数的 `verify` 拦截测试 |
| [`scripts/satlab.ps1`](../scripts/satlab.ps1) | 修改 | 新增 `rebuild-opensn` 与 `moe-hetero` 快捷子命令 |
| [`docs/113010-configuration.md`](../docs/113010-configuration.md) | 修改 | 补充 `node_limits`、`link_limits`、`resource_policy` 说明 |
| [`docs/120318-satellite-resource-allocation.md`](../docs/120318-satellite-resource-allocation.md) | 修改 | 更新现状结论表与第 11.1 节落地说明 |
| [`examples/local-rtx4060-moe-9sat-ep/README.md`](../examples/local-rtx4060-moe-9sat-ep/README.md) | 修改 | 在文件索引表中登记 `experiment-hetero.yaml` |

---

## 4. 验证与实测记录

### 4.1 离线单元测试与回归

- `tests/resources/check_hetero_limits.py`：全部通过；
- `tests/moe/check_plan.py`、`tests/moe/check_verify.py`：全部通过；
- `./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml` 与 `./satctl orbit`：验证 `5-7` 为固定 `8.0 ms` / `50 Mbps`，`6-7` 为轨道时延叠加 `6.0 ms` / `40 Mbps`，`3-7` 为 `200 Mbps`。

### 4.2 端到端实跑（WSL 2，AMD Ryzen 5 9600X 12 核 / 15 GiB RAM + NVIDIA GeForce RTX 5060 8 GB）

1. 运行 `bash deploy/opensn/install.sh` 重编 `NodeDaemon`，输出 `all modules verified`；
2. 执行 `experiment-hetero.yaml`，生成运行目录 `20261208T123011Z-9s-a22ec5fe`（3 个请求共生成 34 个 token，`mean_ttft_ms = 103065.08 ms`（含冷启动），`mean_request_tpot_ms = 181.62 ms`）；
3. 逐星内核 `cgroup v2` 与容器属性实测结果：

| 卫星 | 角色 | 计划 CPU / 内存 | `docker inspect` (`CpuQuota` / `Memory` / `Cpuset`) | 容器内 `ready.resources` (`cpu.max` / `memory.max` / `cpuset.effective` / 线程) |
| --- | --- | --- | --- | --- |
| S1 | pipeline | `2G` / `2G` | `10001` / `2147483648` / `0,1` | `10050` / `2147483648` / `0-1` / `2` |
| S2 | pipeline | `2G` / `2G` | `10001` / `2147483648` / `2,3` | `10050` / `2147483648` / `2-3` / `2` |
| S3 | gateway | `1G` / `1536M` | `5001` / `1610612736` / `4` | `5050` / `1610612736` / `4` / `1` |
| S4 | expert 0 | `1G` / `1G` | `5001` / `1073741824` / `5` | `5050` / `1073741824` / `5` / `1` |
| S5 | expert 1 | `500M` / `1G` | `2501` / `1073741824` / `6` | `2550` / `1073741824` / `6` / `1` |
| S6 | expert 2 | `500M` / `1G` | `2501` / `1073741824` / `7` | `2550` / `1073741824` / `7` / `1` |
| S7 | join | `2G` / `2G` | `10001` / `2147483648` / `8,9` | `10050` / `2147483648` / `8-9` / `2` |
| S8 | pipeline | `1G` / `1536M` | `5001` / `1610612736` / `10` | `5050` / `1610612736` / `10` / `1` |
| S9 | pipeline | `1G` / `1536M` | `5001` / `1610612736` / `11` | `5050` / `1610612736` / `11` / `1` |

4. 代表性链路 Linux `tc qdisc` 实测结果：
   - `(3, 7)`：`delay 796us`、`rate 200Mbit`
   - `(1, 3)`：`delay 2.11ms`、`rate 150Mbit`
   - `(4, 8)`：`delay 1.8ms`、`rate 100Mbit`
   - `(5, 7)`：`delay 8ms`、`rate 50Mbit`
   - `(6, 7)`：`delay 7.61ms`、`rate 40Mbit`
5. `./satctl verify runtime/runs/20261208T123011Z-9s-a22ec5fe` 通过（9 星、3 专家、34 token、170 forward、34 route/combine、40 expert_forward、25 路由快照）；
6. `tests/moe/check_end_to_end_tokens.py` 逐 token 对照 **3/3 完全一致**；
7. 旧七星归档 `20261130T022052Z-7s-c597c0f1` 与旧九星归档 `20261203T082544Z-9s-64c0d457` 执行 `./satctl verify` 均兼容通过。

---

## 5. 兼容性、限制与复现入口

- **兼容性**：未设置 `node_limits`、`link_limits` 时行为与改造前完全一致；`resource_policy` 默认为 `warn`，因此既有 `9 × 4 GiB`（合计 36 GiB）示例在本机 15 GiB 内存下会打印超卖警告但继续正常启动。
- **当前限制**：
  - 高级切分规划器（`evaluate`、`profiled`、`orbit_aware`）仍以 `node_profiles.yaml` 为规划输入，尚未自动从 `node_limits` 反向同步算力或延时；
  - 容器内存下限不建议低于 `1G`（PyTorch 运行时与 CUDA（Compute Unified Device Architecture，统一计算设备架构）上下文需一定宿主主存缓冲）。
- **复现命令**：

```powershell
# Windows PowerShell 侧同步并重编 OpenSN（首次或修改 Go 钩子后执行）
.\satellite-inference-main\scripts\satlab.ps1 sync
.\satellite-inference-main\scripts\satlab.ps1 rebuild-opensn

# 运行离线单元测试
.\satellite-inference-main\scripts\satlab.ps1 wsl "PYTHONPATH=. runtime/worker/python/bin/python tests/resources/check_hetero_limits.py"

# 运行九星异构实验并验证、清理
.\satellite-inference-main\scripts\satlab.ps1 moe-hetero
.\satellite-inference-main\scripts\satlab.ps1 down
```

- **对应 Git 提交**：
  - `e715e80`：`feat: 实现卫星计算、主存与网络带宽/延时异构资源配置与核验`
  - `5bb469a`：`docs: 补充逐星与逐链路异构资源配置与落地说明`
