# 实验配置

`experiment.yaml` 通过 `extends` 继承默认值，通过 `components` 引用主机、模型、星座、节点性能、网络与负载。相对路径从声明它的文件所在目录解析。顶层字段覆盖组件，命令行覆盖顶层。JSON 配置也可读取。保留的六星配置在 `runtime/legacy/layout-v1/configs/`。

| 位置 | 修改内容 |
| --- | --- |
| host.yaml | 单宿主机 `localhost`。用 `gpu_pool` 轮询分配，或 `gpus` 按物理卫星编号精确指定。容器启动与 stage 顺序无关。 |
| model.yaml | 选择本地 `model_path`，也可使用已缓存的 HF `model_id` 和 `revision`。支持的架构列在 `models/registry.py`。 |
| constellation.yaml | `satellite_count` 为 2 至模型深度，上限 254。每颗星承载至少一个解码层。支持环、带弦环及显式候选边。 |
| node_profiles.yaml | 设置默认算力、显存预算和按卫星编号覆盖的值。正式实验应记录性能测量来源。 |
| network.yaml | 拓扑门限、传播时间、各方向带宽。当前路由模式为 `centralized`。 |
| workload.yaml | 选择请求 JSONL、最大活跃与等待数、最大上下文和输出长度。每行写 `arrival_ms`、`prompt`，可覆盖 `max_new_tokens`。 |

宿主配置允许通过 `container_limits.nano_cpu` 和 `container_limits.memory_byte` 调整 OpenSN 容器的 CPU 及主存资源，沿用 OpenSN 的字符串单位。模型权重使用 HF 缓存快照时，部署器挂载对应缓存仓库，使快照内的权重符号链接也能在容器中解析。

普通共享选 `gpu_mode: shared`。MPS 使用外部配置好的服务，设置 `gpu_mode: mps`、`mps_percent`，并向宿主部署命令传入 `CUDA_MPS_PIPE_DIRECTORY`。原生 Linux 的 A100 可使用已分配的 MIG UUID、`gpu_mode: mig` 和 `reuse_wsl_runtime: false`。GPU 选择器和规划器的逻辑显存预算分别配置，普通共享模式不提供显存硬隔离。

替换轨道可给出圆轨道要素，或配置 `orbit_source.kind` 为 `positions`、`tle`、`link_trace`，并提供 `path` 和 `source`。位置输入需声明地心坐标系 `frame` 与 UTC 历元 `epoch_utc`。TLE 按 S1 至 SN 排列，每颗星两行根数，可带名称行；SGP4 从 `epoch_utc` 起传播，输出同一时刻的 TEME 公里坐标。距离、地球遮挡和建链门限由同一拓扑模块计算。

`configs/templates/` 为需要填写的模板。复制到新场景时调整 `extends` 路径并提供请求文件。可从 `examples/` 的完整用例开始替换参数。
