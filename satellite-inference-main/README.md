# 动态卫星网络协同推理平台

`satellite-inference` 用于研究动态星间链路变化如何影响大语言模型分布式推理延迟。每颗卫星对应一个独立的 OpenSN（Open Satellite Network，开放卫星网络）Docker 容器与 Linux 网络命名空间，激活张量与返回 token 严格经由真实星间 TCP（Transmission Control Protocol，传输控制协议）网络与动态内核转发表多跳传输。平台同时支持两种执行模式：

- **独立容器直跑模式（`execution_mode: container_gpu`，默认）**：活跃计算卫星在各自容器内运行 PyTorch 与 Hugging Face Transformers 执行连续模型层或单个 MoE（Mixture of Experts，混合专家）专家 FFN（Feed-Forward Network，前馈网络），每个请求的 KV（Key-Value，键值）缓存保存在对应卫星容器内；纯中继星（`role: relay`）不挂载 GPU（Graphics Processing Unit，图形处理器）、零 VRAM（Video Random Access Memory，显存）占用。
- **路线 4 共享单 GPU 代理模式（`execution_mode: shared_gpu_proxy`）**：宿主机常驻唯一共享 GPU 推理进程（按卫星编号逻辑隔离权重子模块与 KV 缓存，**只算不转发**），卫星容器不挂载 GPU 且仅运行纯 Python 标准库网络与 UDS（Unix Domain Socket，Unix 域套接字）IPC（Inter-Process Communication，进程间通信）代理，单张 8 GB 显卡即可承载 `120–140` 颗卫星的全层闭环拆分真实容器实验。

对轨道或星历输入，平台按星间三维几何计算单向传播时延、地球遮挡、激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率门限与空间天气断链，并按 `network_apply_mode`（`serial` / `concurrent`）更新各星内核 FIB（Forwarding Information Base，转发表）。

---

## 快速运行（Windows PowerShell）

本机采用 **Windows 侧编辑源码（`E:\Git\projects\satellite-inference-main`）+ WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 运行副本（`Ubuntu-26.04`，`/home/satlab/satellite-inference`）** 工作流。以下命令全部在 **Windows PowerShell** 的仓库根目录 `E:\Git\projects\satellite-inference-main` 下直接执行，通过辅助脚本 [scripts/satlab.ps1](scripts/satlab.ps1) 自动调用 WSL 内环境。

### 1. 修改代码后先同步到 WSL

```powershell
# 同步 Windows 源码到 WSL 运行副本（自动保留 WSL 内的 models/ 与 runtime/）
.\satellite-inference-main\scripts\satlab.ps1 sync

# 仅当修改了 deploy/opensn/instance_spec.py 中的 Go 钩子时，再重新编译 OpenSN NodeDaemon
.\satellite-inference-main\scripts\satlab.ps1 rebuild-opensn
```

### 2. 经典示例一键运行（7 星稠密 / 9 星单层 MoE / 48 星单层）

```powershell
# 七星 Qwen3-0.6B 交互演示（启动 -> 推理 2 条 -> 自动回收释放显存）
.\satellite-inference-main\scripts\satlab.ps1 demo

# 完整端到端实验（自动 run + verify + 输出指标，跑完记得执行 down 释放容器）
.\satellite-inference-main\scripts\satlab.ps1 run            # 7 星 Qwen3-0.6B 稠密流水线
.\satellite-inference-main\scripts\satlab.ps1 moe-run        # 9 星单层 MoE 静态拓扑（T1-12）
.\satellite-inference-main\scripts\satlab.ps1 moe-dynamic    # 9 星单层 MoE 动态断链（T2-12）
.\satellite-inference-main\scripts\satlab.ps1 moe-hetero     # 9 星异构 CPU/内存/链路资源

# 48 星单拆分层 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）3 提示词四策略矩阵
# 注意：不要在外层套 sudo，脚本内部已按需提权
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-plan spacemoe
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-run spacemoe rand_intra_cg rand_intra rand_place
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-run-8e spacemoe rand_intra_cg rand_intra rand_place

# 1056 星（33×32）离线参数扫描（不启动容器）
.\satellite-inference-main\scripts\satlab.ps1 spacemoe-eval --sweep all

# 查看当前部署状态 / 停止全部卫星容器并释放显存
.\satellite-inference-main\scripts\satlab.ps1 status
.\satellite-inference-main\scripts\satlab.ps1 down
```

### 3. 最新实验：48 星连续两层拆分与 120/140 星路线 4 全层拆分（论文 8 数据集）

`--strategy` 可选 `spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place`；`--network-apply-mode` 可选 `serial`（默认历史模式）或 `concurrent`（异步改边 + `nsenter` 并发刷新，推荐）。

```powershell
# （可选）离线规划检查，不启动容器
.\satellite-inference-main\scripts\satlab.ps1 wsl './satctl plan --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymixtral-120sat.yaml --strategy spacemoe'

# 任务一 A：48 星独立容器连续两层拆分（TinyMixtral 拆 L8–L9，12 活跃 + 36 中继）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymixtral.yaml --strategy spacemoe --network-apply-mode concurrent'

# 任务一 B：48 星独立容器连续两层拆分（TinyMoE 拆 L5–L6，20 活跃 + 28 中继）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymoe-8e.yaml --strategy spacemoe --network-apply-mode concurrent'

# 任务二 A：路线 4 共享单 GPU 代理全层闭环拆分（5×24=120 星 TinyMixtral 全 12 层，配置已默认 concurrent）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymixtral-120sat.yaml --strategy spacemoe'

# 任务二 B：路线 4 共享单 GPU 代理全层闭环拆分（7×20=140 星 TinyMoE 全 10 层，配置已默认 concurrent）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymoe-140sat.yaml --strategy spacemoe'
```

### 4. 实验后标准收尾、核验与逐 token 等价检验

```powershell
# 停止全部卫星容器并释放显存 -> 离线一致性审计 -> 输出分 8 数据集与纯拆分层指标 -> 65/65 逐 token 等价校验
.\satellite-inference-main\scripts\satlab.ps1 wsl 'run_dir="runtime/runs/$(cat runtime/active-run)"; sudo ./satctl down; ./satctl verify "$run_dir"; python3 tools/analyze_spacemoe_benchmark.py "$run_dir"; ./runtime/worker/python/bin/python tests/moe/check_end_to_end_tokens.py "$run_dir"'
```

### 5. 交互式部署、自定义提问与手动断链

```powershell
# 按初始拓扑启动部署 -> 提交自定义提示词 -> 回放归档轨迹 -> 手动断链/恢复 -> 停止释放
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl up --config examples/local-rtx4060-qwen3-7sat/experiment.yaml'
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl generate "用一句话介绍月球。" "给出三个质数。" --tokens 32'
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl replay --planned'
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl cut --link 4 5'
.\satellite-inference-main\scripts\satlab.ps1 wsl 'sudo ./satctl restore --link 4 5'
.\satellite-inference-main\scripts\satlab.ps1 down

# 查看全部 satctl 子命令帮助或直接进入 WSL 交互终端
.\satellite-inference-main\scripts\satlab.ps1 wsl './satctl --help'
.\satellite-inference-main\scripts\satlab.ps1 shell
```

---

## 首次环境准备、模型权重与数据集下载（Windows PowerShell）

如果是在全新 WSL 2（Ubuntu 26.04 + Docker Engine + NVIDIA GPU 驱动 + systemd + `uv`）主机上首次部署，按顺序执行以下 PowerShell 命令；当前已配置好的本机无需重复执行。[新主机复现步骤与实测版本](docs/113010-reproduction.md) · [Worker Dockerfile](deploy/worker/Dockerfile) · [OpenSN 接入](docs/113010-opensn-integration.md)

```powershell
# 1. 同步代码并安装 WSL 控制器/工作进程 Python 环境与 OpenSN 宿主服务
.\satellite-inference-main\scripts\satlab.ps1 sync
.\satellite-inference-main\scripts\satlab.ps1 wsl 'bash deploy/wsl/setup.sh && bash deploy/opensn/install.sh'

# 2. 下载七星稠密示例模型 Qwen3-0.6B 并校验 SHA-256（Secure Hash Algorithm 256-bit，256 位安全散列算法）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B && sha256sum -c examples/local-rtx4060-qwen3-7sat/checkpoint.sha256'

# 3. 下载 48/120/140 星 SpaceMoE 两款 Top-2 模型并校验
.\satellite-inference-main\scripts\satlab.ps1 wsl 'HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download Isotonic/TinyMixtral-4x248M-MoE --revision 1e3516176a6279ce93923060fcad848dc043af79 --local-dir models/TinyMixtral-4x248M-MoE && sha256sum -c examples/local-rtx4060-spacemoe-48sat/checkpoint-tinymixtral.sha256'
.\satellite-inference-main\scripts\satlab.ps1 wsl 'HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download FlameF0X/TinyMoE-100m-2x8-ultrachat --revision b48908dcb449d033a488597fb0561e4bd9a1646a --local-dir models/TinyMoE-100m-2x8-ultrachat && sha256sum -c examples/local-rtx4060-spacemoe-48sat/checkpoint-tinymoe.sha256'

# 4. 下载并离线缓存论文 8 个标准基准数据集（严格隔离校准集与评测集）
.\satellite-inference-main\scripts\satlab.ps1 wsl 'uv run --python 3.12 --with huggingface-hub==1.33.0 --with pyarrow tools/prepare_spacemoe_datasets.py --endpoint https://hf-mirror.com'
```

本地模型目录 `models/` 与数据集缓存 `runtime/datasets/` 均已加入 Git 忽略规则。原生 Linux 可使用含 CUDA（Compute Unified Device Architecture，统一计算设备架构）与 PyTorch 的镜像，在 `host.yaml` 中设置 `reuse_wsl_runtime: false`、镜像名及镜像内 Python 路径。

---

## 本机已验证实验基线（RTX 5060 8 GB / WSL 2 24 GiB 内存）

宿主机硬件：单张 NVIDIA GeForce RTX 5060（`8151 MiB` 显存，`gpu_mode: shared`）、AMD Ryzen 5 9600X CPU（Central Processing Unit，中央处理器，6 核 12 线程）、WSL 2 RAM（Random Access Memory，随机存取存储器）`24 GiB`。全部最新 16 组并发刷新主实验均通过 `./satctl verify` 与 **65/65（100%）逐 token 等价校验**（BF16（Brain Floating Point 16，16 位脑浮点数）精度）：

| 实验场景与部署规模 | 策略 | 活跃 Prefill TTFT（Time To First Token，首 token 延迟）均值 (ms) | 稳态 TPOT（Time Per Output Token，单 token 生成时延）均值 (ms) | 拆分层/全模型实测加速比 | 峰值显存 / WSL 内存 |
| --- | --- | --- | --- | --- | --- |
| **任务一**：48 星 `TinyMixtral`（拆 L8–L9，12 活跃 + 36 中继，`concurrent`） | `spacemoe` vs `rand_place` | `1337.6` vs `2952.4` | `209.1` vs `361.0` | 纯两层纯网 **`2.41×`** / 全模型 TPOT `1.73×` | `4652 MiB` / `12.20 GiB` |
| **任务一**：48 星 `TinyMoE`（拆 L5–L6，20 活跃 + 28 中继，`concurrent`） | `spacemoe` vs `rand_place` | `732.2` vs `1926.4` | `209.8` vs `368.3` | 纯两层纯网 **`2.43×`** / 全模型 TPOT `1.76×` | `4095 MiB` / `18.05 GiB` |
| **任务二（路线 4）**：`5×24=120` 星 `TinyMixtral`（全 12 层，60 活跃 + 60 中继） | `spacemoe` vs `rand_place` | `2839.1` vs `18825.2` | `386.1` vs `1629.5` | TTFT **`6.63×`** / TPOT **`4.22×`** | `3624 MiB` / `4.11 GiB` |
| **任务二（路线 4）**：`7×20=140` 星 `TinyMoE`（全 10 层，90 活跃 + 50 中继） | `spacemoe` vs `rand_place` | `1662.3` vs `8918.0` | `376.2` vs `1506.5` | TTFT **`5.36×`** / TPOT **`4.00×`** | `1868 MiB` / `4.58 GiB` |

完整四策略数据、改造前后（`serial` vs `concurrent`）对照与现象分析见：
- **精简快速总览**：[121621-spacemoe-multilayer-route4-summary.md](docs/121621-spacemoe-multilayer-route4-summary.md)
- **详细实测记录**：[121621-spacemoe-multilayer-route4-test-record.md](docs/121621-spacemoe-multilayer-route4-test-record.md)
- **架构改造说明**：[121621-spacemoe-multilayer-route4-changes.md](docs/121621-spacemoe-multilayer-route4-changes.md)

---

## 配置实验与典型场景

一个实验由 `experiment.yaml` 引用各组件文件。`extends` 继承公共配置，相对路径从声明它的文件所在目录解析。需要新场景时，可在 `examples/` 下复制示例目录或填写通用模板。[配置模板](configs/templates/) · [配置字段与轨道输入格式](docs/113010-configuration.md) · [卫星资源分配分析](docs/120318-satellite-resource-allocation.md)

| 要改变的实验条件 | 文件 | 关键字段与行为 |
| --- | --- | --- |
| 卫星数量及轨道 | `constellation.yaml` | `satellite_count`（上限 8192）、`constellation_grid`、`orbit_elements` 或 `orbit_source`。支持极轨圆柱网格、合成圆轨道、TLE（Two-Line Element，两行轨道根数）、采样位置或链路轨迹。普通流水线每星至少承载一个解码层；MoE 专家星承载一个 FFN；`relay` 纯中继星不加载模型。 |
| 执行模式、GPU 与容器限额 | `host.yaml` | `execution_mode` 可选 `container_gpu`（默认）或 `shared_gpu_proxy`（路线 4）。`gpu_pool`/`gpus` 分配设备；`role_limits`/`proxy_limits`/`relay_limits`/`node_limits` 精细配置各角色 CPU 与内存上限；`worker_env` 透传统一环境变量。MPS（Multi-Process Service，多进程服务）需已有服务，原生 Linux 的 MIG（Multi-Instance GPU，多实例 GPU）模式需预先分配的 UUID（Universally Unique Identifier，通用唯一识别码）。 |
| 模型与精度 | `model.yaml` | `model_path` 或本地已缓存的 `model_id`、`dtype`、`layers`。当前适配器支持稠密 Qwen3、Qwen3Moe 与 Mixtral Top-K MoE 模型（含单拆分层、连续多拆分层及 `moe.layers: all` 全层闭环拆分）。 |
| 节点能力与切分放置 | `node_profiles.yaml`、`experiment.yaml` | `partition.strategy` 支持 `manual`、`balanced`、`evaluate`、`profiled`、`orbit_aware` 及 SpaceMoE 四策略（`spacemoe`/`rand_intra_cg`/`rand_intra`/`rand_place`）。 |
| 链路物理与动态刷新 | `network.yaml` | 初始链路时延、带宽、建链距离、断链回差、激光 PAT 视距角速率门限与空间天气存活率。`network_apply_mode` 默认 `serial`（兼容历史基线）；设为 `concurrent` 时启用异步批量改边与宿主机 `nsenter` 并发 `ip -batch -` 内核转发表安装（提速 `8×–12×`）。 |
| 并发、回放与请求 | `workload.yaml`、`requests.jsonl` | `max_active`/`max_pending` 控制并发；每行 JSONL（JSON Lines，按行分隔的 JSON 格式）指定 `arrival_ms`、`prompt` 及可选 `max_new_tokens`。支持 `trace_loop: true` 周期循环动态回放与 `workload_pacing: sequential` 顺序无排队提交。 |

### 离线切分与规划策略对比（PowerShell）

```powershell
# 沿用七星示例对 8 颗卫星做离线规划，或比较 evaluate / orbit_aware 切分策略
.\satellite-inference-main\scripts\satlab.ps1 wsl './satctl plan --config examples/local-rtx4060-qwen3-7sat/experiment.yaml --satellites 8'
.\satellite-inference-main\scripts\satlab.ps1 wsl './satctl plan --config examples/local-rtx4060-qwen3-7sat/experiment.yaml --strategy evaluate'
.\satellite-inference-main\scripts\satlab.ps1 wsl './satctl plan --config examples/local-rtx4060-qwen3-7sat/experiment.yaml --strategy orbit_aware'
```

`evaluate` 给当前层分配和节点顺序计分，`orbit_aware` 根据预测拓扑、节点耗时和显存约束搜索连续层区间及承载卫星。[切分算法、代价模型与对照实验](docs/113010-partitioning.md)

### 各阶段示例目录索引

- **7 星稠密流水线**：[`examples/local-rtx4060-qwen3-7sat/`](examples/local-rtx4060-qwen3-7sat/)（Qwen3-0.6B，28 层均衡切分）
- **9 星单层 MoE 专家并行与异构资源**：[`examples/local-rtx4060-moe-9sat-ep/`](examples/local-rtx4060-moe-9sat-ep/)（静态 T1-12、动态断链 T2-12 与异构资源）· [设计](docs/120315-moe-expert-parallel-design.md) · [改造说明](docs/120313-moe-expert-parallel-changes.md) · [测试记录](docs/120316-moe-expert-parallel-test-record.md) · [异构资源改造](docs/120820-satellite-resource-heterogeneity-changes.md)
- **48 星 SpaceMoE（单拆分层 & 连续两层拆分）**：[`examples/local-rtx4060-spacemoe-48sat/`](examples/local-rtx4060-spacemoe-48sat/README.md)（`6×8, H=550 km, raan_span_deg=90°` 零地球遮挡；单层见 `experiment.yaml` / `experiment-tinymoe-8e.yaml`，连续两层见 `experiment-2layer-tinymixtral.yaml` / `experiment-2layer-tinymoe-8e.yaml`）· [SpaceMoE 改造说明](docs/121011-spacemoe-changes.md) · [单层实测分析](docs/121011-spacemoe-test-record.md)
- **120/140 星路线 4 全层闭环拆分**：[`examples/local-rtx4060-spacemoe-fullsplit/`](examples/local-rtx4060-spacemoe-fullsplit/README.md)（`5×24=120` 星 `TinyMixtral` 全 12 层与 `7×20=140` 星 `TinyMoE` 全 10 层，$y_\Delta=2$ 零地球遮挡）· [精简总览](docs/121621-spacemoe-multilayer-route4-summary.md) · [改造说明](docs/121621-spacemoe-multilayer-route4-changes.md) · [详细实测记录](docs/121621-spacemoe-multilayer-route4-test-record.md)

---

## 结果与指标

每次 `run` 的输入和输出位于同一个 `runtime/runs/<run-id>/` 目录（位于 WSL 副本下）：

| 文件 | 用途 |
| --- | --- |
| `resolved-config.yaml`、`workload.jsonl`、`input-hashes.json` | 查看实际配置、请求到达计划，核对归档输入的哈希。 |
| `resource-map.json`、`partition-plan.json` | 分别查看卫星由哪张物理 GPU 承载（或路线 4 代理映射）、每段模型或专家在哪颗卫星执行。 |
| `opensn-topology.json`、`topology-trace.jsonl` | 查看初始建网拓扑和随时间变化的计划快照。 |
| `network-events.jsonl` | 查看链路参数提交、内核观测、路由安装耗时（`links_apply_ms`/`fib_install_ms`/`apply_total_ms`）与负载时间原点 `workload_origin`。 |
| `inference-events.jsonl`、`logs/S*.log`、`logs/gpu-proxy.log` | 按请求编号对齐各节点前向计算、MoE 路由/合并、`ipc_ms`/`gpu_compute_ms` 与 token 返回事件，并查看容器或路线 4 宿主机代理日志。 |
| `responses.jsonl`、`metrics.json` | 查看逐请求结果与汇总指标。 |

**TTFT** 从入口卫星收到请求计至首个 token 返回，包含入口排队时间（`queue_ms` 单独记录等待耗时；`tools/analyze_spacemoe_benchmark.py` 同时报告扣除排队后的活跃 Prefill TTFT）。**TPOT** 是同一请求首个 token 之后相邻 token 返回间隔的平均值，只生成一个 token 时为 `null`。

---

## 工程结构与扩展入口

```text
satctl                      命令行入口
configs/                    公共默认值与配置模板
examples/                   可复现的实验配置（7 星 / 9 星 / 48 星 / 120・140 星路线 4）
scripts/                    Windows PowerShell 辅助脚本（satlab.ps1）与 48 星单层矩阵脚本
tools/                      8 数据集缓存、激活概率校准、基准剥离分析与 1056 星离线评估器
tests/                      单元测试、路由/限额/路线 4 核验与逐 token 等价校验脚本
models/                     本地下载的模型权重（Git 忽略，存放于 WSL 运行副本）
satlab/
  orchestration/            串联规划、部署（含路线 4 代理生命周期）、推理、回放和归档
  resources/                逻辑卫星到物理 GPU / 代理及分角色容器配额映射
  simulation/               轨道传播、链路物理模型、动态路由（serial/concurrent）与 OpenSN 控制器
  planning/                 切分代价模型、策略（含 SpaceMoE 多层/全层求解）与阶段计划
  models/                   检查点读取、分片加载与模型架构适配（含 Mixtral gateway_join）
  inference/                节点 worker、路线 4 gpu_proxy_server / proxy_worker 与 TCP 张量传输
  observability/            结构化网络与推理事件、延迟指标与离线 verify 审计
deploy/                     OpenSN 构建、Go overlay 挂载钩子、WSL 安装脚本与推理镜像
third_party/opensn/         固定版本的 OpenSN 源码及官方 Python SDK（Software Development Kit，软件开发工具包）
docs/                       按月日时自然排序的架构、配置、改造说明与实验记录文档
runtime/
  datasets/                 论文 8 数据集离线缓存与防泄漏划分（Git 忽略）
  opensn/                   OpenSN 宿主程序、依赖和服务状态
  runs/                     按运行编号归档的输入、日志与结果
  legacy/layout-v1/         迁移前的代码与六星记录
```

开发新切分算法时，从 `satlab/planning/strategies/` 接入 `planner.py`，输出流水段顺序、层区间和卫星编号。新增模型架构时，在 `satlab/models/adapters/` 实现阶段执行，并在 `satlab/models/registry.py` 注册。OpenSN 接入集中在 `satlab/simulation/opensn_controller.py`，通过生命周期 API（Application Programming Interface，应用程序编程接口）建网和启停实例，通过官方 Python SDK（Software Development Kit，软件开发工具包）更新链路（支持 `netem`（Network Emulator，网络仿真器）与 `TBF`（Token Bucket Filter，令牌桶过滤器）整形），并通过内核状态核对更新结果。[系统架构与数据流](docs/113010-architecture.md) · [OpenSN 集成边界](docs/113010-opensn-integration.md) · [OpenSN 上游许可证](third_party/opensn/LICENSE)

---

## 故障排查

| 现象 | 检查位置（Windows PowerShell） |
| --- | --- |
| `plan` 提示找不到模型或不支持 `model_type` | 核对 `model.yaml` 路径、权重 `config.json` 与模型注册表；确认模型位于 WSL 副本 `/home/satlab/satellite-inference/models/` 下。 |
| 容器已创建，worker 加载失败或显存不足 | 执行 `.\satellite-inference-main\scripts\satlab.ps1 wsl 'ls runtime/runs/$(cat runtime/active-run)/logs'` 查看 `logs/S*.log` 或 `logs/gpu-proxy.log`，核对 GPU 选择器、角色内存配额与 `max_active`/`max_context`。 |
| OpenSN 启动或链路参数生效超时 | 执行 `.\satellite-inference-main\scripts\satlab.ps1 wsl 'journalctl -u opensn-satlab-daemon -u opensn-satlab-etcd -n 80'` 查看宿主服务日志，并对照 `network-events.jsonl` 中的目标参数与内核观测值。 |
