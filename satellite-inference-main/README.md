# 动态卫星网络协同推理平台

`satellite-inference` 用于研究星间链路变化如何影响大模型推理延迟。每颗计算卫星对应一个 Docker 容器。PyTorch 和 Hugging Face Transformers 在各容器内执行连续的模型层，阶段间的激活张量和末级返回的 token 通过 OpenSN 虚拟网络上的 TCP 连接传输。每个请求的 KV Cache 保存在执行相应模型层的卫星上。

对轨道或星历输入，平台根据星间距离计算单向传播时延，并对各方向设置带宽限制。链路状态改变后，平台按新拓扑更新各卫星的转发表。

同一套程序从配置读取卫星数量、物理 GPU、模型、轨道和请求负载。已验证的本地用例在一张 RTX 4060 上运行七颗卫星，共同执行 Qwen3-0.6B 的 28 个解码层。[七星示例](examples/local-rtx4060-qwen3-7sat/)

## 快速开始

### 获取代码和模型

克隆私有工程后，在工程根目录执行下面的**一行模型下载命令**。命令使用复现环境所需的 uv，从 Hugging Face 镜像获取 Qwen 官方固定版本的权重、分词器、配置和许可证。七星示例直接读取 `models/Qwen3-0.6B/`。[uv 安装与宿主准备](docs/113010-reproduction.md#1-准备宿主机) · [Qwen 官方模型版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```bash
git clone https://github.com/Hongjw393/satellite-inference.git
cd satellite-inference
```

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
```

下载后可执行 `sha256sum -c examples/local-rtx4060-qwen3-7sat/checkpoint.sha256`，核对权重及推理需要的配置和分词文件。本地模型目录已加入 Git 忽略规则。已有旧版克隆的用户如需复用权重，可在更新代码前把模型目录复制到工程外，更新后放回原位置并执行校验。[从零复现步骤](docs/113010-reproduction.md)

### 在已配置的 WSL 主机上运行端到端测试

以下命令在 Ubuntu WSL 终端执行。`plan` 可用普通用户运行，用来核对层数、GPU 映射及候选链路。`run` 需要管理容器和 Linux 网络的权限。同一宿主机同时承载一个活动部署，每次 `run` 会切换当前部署，并建立独立的结果目录。

```bash
cd ~/satellite-inference   # 或进入你的实际检出目录
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml

./satctl plan --config "$cfg"
sudo ./satctl run --config "$cfg"
```

示例在 0 ms 提交两个请求，100 ms 后提交第三个，允许两个请求同时执行。网络回放持续 120 秒，步长为 5 秒。命令会等待请求和网络回放都完成，再输出运行编号与指标文件路径。

```bash
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"           # 核对实际分片、各请求生成步与网络回放
cat "$run_dir/metrics.json"          # 应看到 requests 为 3，以及 TTFT、TPOT 均值
cat "$run_dir/responses.jsonl"       # 每个请求的回答、结束原因、排队时间及 token 时间戳
sudo ./satctl status                # 查看卫星容器、推理进程与链路队列状态
```

查阅结果后，用 `sudo ./satctl down` 停止当前部署、释放显存。运行记录保存在 `runtime/runs/<run-id>/`，之后仍可按编号查阅。

### 已验证的运行记录

本机运行 `20261119T072505Z-7s-a33eb25c` 采用 BF16、普通 CUDA 多进程共享和均衡切分，每颗卫星执行 4 层。3 个请求共生成 31 个 token，事件日志记录了 217 次阶段前向。按请求平均的 TTFT 为 **4944.11 ms**，TPOT 为 **74.79 ms**。其中一个请求排队约 5.04 秒，该时间计入它的 TTFT。

这次运行的起始快照在请求到达前断开 S4–S5，实测转发路径为 `S4 → S3 → S2 → S6 → S5`。要测量**推理途中**切换链路的额外开销，可让请求横跨后续切换时刻，再用相同模型切分、请求与到达时刻运行一组固定拓扑对照。

## 环境与安装

七星参考环境使用 x86_64 WSL 2、Ubuntu 26.04、同一发行版内的 Docker Engine 和 NVIDIA GPU。先准备 systemd、支持 netem/TBF 的 Linux 内核与 uv。从新检出的工程根目录以普通用户执行以下命令。

```bash
bash deploy/wsl/setup.sh
bash deploy/opensn/install.sh
```

第一条命令安装隔离的控制器与 worker 环境，并实际执行 GPU 运算、打开模型权重和加载分词器。第二条命令从随工程固定的 OpenSN 源码构建宿主服务。七星示例的权重和 worker 路径随检出目录解析。原生 Linux 可使用含 CUDA、PyTorch 的基础镜像构建 worker 镜像，在主机配置中设置 `reuse_wsl_runtime: false`、镜像名及镜像内的 Python 路径。[新主机复现步骤与实测版本](docs/113010-reproduction.md) · [Worker Dockerfile](deploy/worker/Dockerfile) · [OpenSN 接入](docs/113010-opensn-integration.md)

## 配置实验

一个实验由 `experiment.yaml` 引用各组件文件。`extends` 继承公共配置，相对路径从声明它的文件所在目录解析。需要新场景时，可在 `examples/` 下复制七星目录并修改对应组件，或填写通用模板。[配置模板](configs/templates/) · [配置字段与轨道输入格式](docs/113010-configuration.md) · [卫星资源分配分析](docs/120318-satellite-resource-allocation.md)

| 要改变的实验条件 | 文件 | 关键字段与行为 |
| --- | --- | --- |
| 卫星数量及轨道 | `constellation.yaml` | `satellite_count`（上限 8192）、`constellation_grid`、`orbit_elements` 或 `orbit_source`。支持极轨圆柱网格、合成圆轨道、TLE、采样位置或链路轨迹。普通流水线每星至少承载一个解码层；MoE 专家星承载一个 FFN；`relay` 纯中继星不加载模型。 |
| GPU 与容器 | `host.yaml` | `gpu_pool` 轮询分配设备，`gpus` 按卫星编号指定设备，`relay_limits` 配置零显存纯中继卫星的轻量 CPU/主存配额。示例用 `gpu_mode: shared`。MPS 需已有服务，原生 Linux 的 MIG 模式需预先分配的 MIG 实例 UUID。 |
| 模型与精度 | `model.yaml` | `model_path` 或本地已缓存的 `model_id`、`dtype`、`layers`。当前适配器支持稠密 Qwen3、Qwen3Moe 与 Mixtral Top-K MoE 模型。 |
| 节点能力与切分 | `node_profiles.yaml`、`experiment.yaml` | 节点显存预算及 prefill、decode 耗时供规划器使用。`partition.strategy` 选择均衡、手工、轨道感知或 `spacemoe`（含 `rand_intra_cg`/`rand_intra`/`rand_place` 基线）切分放置。示例的性能参数与轨道均为合成数据。 |
| 链路与路由 | `network.yaml` | 初始链路时延、带宽、建链距离、断链回差、激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）视距角速率门限与空间天气存活率。集中式路由根据有效链路和传播时延并发更新各容器的内核转发表。 |
| 并发与请求 | `workload.yaml`、`requests.jsonl` | `max_active` 控制活跃请求数，`max_pending` 控制等待容量。每行请求指定 `arrival_ms`、`prompt`，可覆盖 `max_new_tokens`。 |

### 单层 MoE 专家并行（九星示例）

`examples/local-rtx4060-moe-9sat-ep/` 使用 Qwen3Moe 小模型，只拆第 14 层：S3 只算 attention 与 router，S4–S6 是 3 个 FFN 专家，S7 合并后算 L15–L19；9 颗星组成 12 条物理相邻边的 3×3 网格。T1-12 为静态拓扑，T2-12 在约 100 秒断开 S3–S7。

```bash
./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
```

T2-12 使用 `experiment-dynamic.yaml` 和 `requests-switch.jsonl`（含一条 95 秒到达的长请求）。详细拓扑、配置和限制见 [MoE 专家并行设计](docs/120315-moe-expert-parallel-design.md)；逐文件改动见 [MoE 专家并行改造说明](docs/120313-moe-expert-parallel-changes.md)；本轮测试结果见 [MoE 专家并行测试记录](docs/120316-moe-expert-parallel-test-record.md)。

### SpaceMoE 大规模星座放置（48 星真实容器与 1056 星离线评估）

`examples/local-rtx4060-spacemoe-48sat/` 实现论文 *SpaceMoE* 的双层放置算法（层间环形子网中心网关 + 层内定理 1 专家概率—路径时延反序配对）及三组消融基线（`rand_intra_cg`、`rand_intra`、`rand_place`）。48 颗极轨圆柱网格卫星（6 轨道面 × 每面 8 星，高度 `550 km` 对齐原论文、倾角 `87.0°`、RAAN（Right Ascension of the Ascending Node，升交点赤经）区域跨度 `90.0°`、88 条激光候选链路且全程零地球遮挡，启用 PAT 视距角速率门限 `0.10 deg/s` 与空间天气随机断链）中，仅活跃计算卫星挂载 GPU（`TinyMixtral-4x248M-MoE` 为 8 颗活跃星 + 40 颗零显存 `relay` 纯中继容器；8 专家 `TinyMoE-100m-2x8-ultrachat` 为 11 颗活跃星 + 37 颗纯中继容器），可在单张 8 GB 显卡上直接运行四策略端到端容器对照：

```bash
cfg=examples/local-rtx4060-spacemoe-48sat/experiment.yaml
./satctl plan --config "$cfg" --strategy spacemoe
sudo bash scripts/spacemoe_matrix.sh "$cfg"
PYTHONPATH=. runtime/worker/python/bin/python tools/eval_spacemoe_constellation.py --sweep all
```

模型下载、算法细节、48 星真实容器实测数据与 1056 星参数扫描结果见 [48 星示例说明](examples/local-rtx4060-spacemoe-48sat/README.md)、[SpaceMoE 改造说明](docs/121011-spacemoe-changes.md) 和 [SpaceMoE 实验记录与深度分析](docs/121011-spacemoe-test-record.md)。

### 连续两层拆分、并发刷新与路线 4 全层拆分（48 星 / 120 星 / 140 星）

在 48 星单拆分层基线上，平台进一步支持连续多拆分层（链式 `gateway_join` 角色）、论文 8 个标准基准数据集防泄漏评测、`network_apply_mode: serial | concurrent` 可切换并发刷新加速，以及路线 4 共享单 GPU 代理模式（`execution_mode: shared_gpu_proxy`，宿主机单进程共享 GPU 只算不转发 + 卫星容器纯 Python 标准库代理）下的 120/140 星全层闭环拆分：

- **48 星连续两层拆分**：`examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymixtral.yaml`（L8–L9，12 活跃 + 36 中继）与 `experiment-2layer-tinymoe-8e.yaml`（L5–L6，20 活跃 + 28 中继）；
- **120/140 星路线 4 全层闭环拆分**：[`examples/local-rtx4060-spacemoe-fullsplit/`](examples/local-rtx4060-spacemoe-fullsplit/README.md)（`5×24=120` 星 `TinyMixtral` 全 12 层与 `7×20=140` 星 `TinyMoE` 全 10 层，$y_\Delta = 2$，零地球遮挡）。
- **文档导航**：[实验总览（精简版）](docs/121621-spacemoe-multilayer-route4-summary.md) · [多拆分层与路线 4 改造说明](docs/121621-spacemoe-multilayer-route4-changes.md) · [多拆分层与路线 4 详细实验记录](docs/121621-spacemoe-multilayer-route4-test-record.md)。

例如，沿用七星示例的模型和 GPU，对八颗卫星做离线规划，或在同一七星场景比较两种切分方案。

```bash
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml
./satctl plan --config "$cfg" --satellites 8
./satctl plan --config "$cfg" --strategy evaluate
./satctl plan --config "$cfg" --strategy orbit_aware
```

`evaluate` 给当前层分配和节点顺序计分。`orbit_aware` 根据预测拓扑、节点耗时和显存约束搜索连续层区间及承载卫星。计划中的时间为估算值，端到端实测指标由 `run` 产生。[切分算法、代价模型与对照实验](docs/113010-partitioning.md)

## 交互式运行

需要单独检查部署、提交自定义请求时可用 `up`。它先按配置中的初始链路建网并加载模型。使用 `replay --planned` 回放归档轨迹。实验中需要让请求与轨迹共用时间原点时，使用快速开始中的 `run`。

```bash
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml
sudo ./satctl up --config "$cfg"
sudo ./satctl generate '用一句话介绍月球。' '给出三个质数。' --tokens 32
sudo ./satctl replay --planned
sudo ./satctl down
```

查看全部子命令用 `./satctl --help`。手动链路切换使用 `cut --link A B` 和 `restore --link A B`，其中 A、B 是已配置候选边的两个卫星编号。

## 结果与指标

每次 `run` 的输入和输出位于同一个 `runtime/runs/<run-id>/` 目录。

| 文件 | 用途 |
| --- | --- |
| `resolved-config.yaml`、`workload.jsonl`、`input-hashes.json` | 查看实际配置、请求到达计划，核对归档输入的哈希。 |
| `resource-map.json`、`partition-plan.json` | 分别查看卫星由哪张物理 GPU 承载、每段模型在哪颗卫星执行。 |
| `opensn-topology.json`、`topology-trace.jsonl` | 查看初始建网拓扑和随时间变化的计划快照。 |
| `network-events.jsonl` | 查看链路参数提交、内核观测和路由安装时间，并找到负载时间原点 `workload_origin`。 |
| `inference-events.jsonl`、`logs/S*.log` | 通过请求 ID 对齐各节点前向计算与 token 返回事件，按卫星查看进程日志。 |
| `responses.jsonl`、`metrics.json` | 查看逐请求结果与汇总指标。 |

**TTFT** 从入口卫星收到请求计至首个 token 返回，包含入口排队时间。`queue_ms` 单独给出从收到请求到获准执行的时间。**TPOT** 是同一请求首个 token 之后相邻 token 返回间隔的平均值。只生成一个 token 时为 `null`。`metrics.json` 的 `mean_request_tpot_ms` 对具有有效 TPOT 的请求取算术平均。分析一次断链时，可将 `responses.jsonl` 中的 `token_ns` 与网络事件的单调时钟时间戳对齐。

## 工程结构与扩展入口

```text
satctl                    命令行入口
configs/                  公共默认值与配置模板
models/Qwen3-0.6B/        从模型源下载到本地的检查点（Git 忽略）
examples/                 可复现的实验配置与请求
satlab/
  orchestration/          串联规划、部署、推理、回放和归档
  resources/              逻辑卫星到物理 GPU 的映射
  simulation/             轨道传播、链路快照、路由、回放与 OpenSN 控制器
  planning/               切分代价模型、策略与阶段计划
  models/                 检查点读取、分片加载与模型架构适配
  inference/              节点 worker、多请求调度和 TCP 张量传输
  observability/          网络与推理事件、延迟指标
deploy/                   OpenSN 构建、实例挂载与推理镜像
third_party/opensn/       固定版本的 OpenSN 源码及官方 Python SDK
docs/                     架构、配置、OpenSN 接入和切分研究文档
runtime/opensn/           OpenSN 宿主程序、依赖和服务状态
runtime/runs/             按运行编号归档的输入、日志与结果
runtime/legacy/layout-v1/ 迁移前的代码与六星记录
```

开发新切分算法时，从 `satlab/planning/strategies/` 接入 `planner.py`，输出流水段顺序、层区间和卫星编号。新增模型架构时，在 `satlab/models/adapters/` 实现阶段执行，并在 `satlab/models/registry.py` 注册。OpenSN 接入集中在 `satlab/simulation/opensn_controller.py`。宿主机对应 OpenSN Node，卫星容器对应 Instance。控制器通过生命周期 API 建网和启停实例，通过官方 Python SDK 更新链路，通过内核状态核对更新结果。[系统架构与数据流](docs/113010-architecture.md) · [OpenSN 集成边界](docs/113010-opensn-integration.md) · [OpenSN 上游许可证](third_party/opensn/LICENSE)

## 故障排查

| 现象 | 检查位置 |
| --- | --- |
| `plan` 提示找不到模型或不支持 `model_type` | 核对 `model.yaml` 解析后的路径、检查点中的 `config.json` 与模型注册表。通过 `model_id` 选择权重时，需要执行该命令的用户能访问相应的本地缓存。 |
| 容器已创建，worker 加载失败或显存不足 | 查看本次运行的 `logs/S*.log`，核对 GPU 选择器、推理环境和模型挂载。同卡多容器共享物理显存，KV 缓存还受 `max_active` 及 `max_context` 影响。 |
| OpenSN 启动或链路参数生效超时 | 用 `journalctl -u opensn-satlab-daemon -u opensn-satlab-etcd -n 80` 查看宿主服务日志，再对照 `network-events.jsonl` 中的目标参数与内核观测值。 |
