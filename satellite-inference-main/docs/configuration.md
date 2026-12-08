# 实验配置

`experiment.yaml` 通过 `extends` 继承默认值，通过 `components` 引用主机、模型、星座、节点性能、网络与负载。相对路径从声明它的文件所在目录解析。顶层字段覆盖组件，命令行覆盖顶层。JSON 配置也可读取。保留的六星配置在 `runtime/legacy/layout-v1/configs/`。

| 位置 | 修改内容 |
| --- | --- |
| host.yaml | 单宿主机 `localhost`。用 `gpu_pool` 轮询分配，或 `gpus` 按物理卫星编号精确指定。容器启动与 stage 顺序无关。 |
| model.yaml | 选择本地 `model_path`，也可使用已缓存的 HF `model_id` 和 `revision`。支持的架构列在 `models/registry.py`。 |
| constellation.yaml | `satellite_count` 为总卫星数，上限 254。普通流水线中每颗星至少承载一个解码层；MoE 专家星只承载一个 FFN。支持环、带弦环及显式候选边。 |
| node_profiles.yaml | 设置默认算力、显存预算和按卫星编号覆盖的值。正式实验应记录性能测量来源。 |
| network.yaml | 拓扑门限、传播时间、各方向带宽。当前路由模式为 `centralized`。 |
| workload.yaml | 选择请求 JSONL、最大活跃与等待数、最大上下文和输出长度。每行写 `arrival_ms`、`prompt`，可覆盖 `max_new_tokens`。 |

宿主配置允许通过 `container_limits.nano_cpu` 和 `container_limits.memory_byte` 调整 OpenSN 容器的默认 CPU 及主存资源，沿用 OpenSN 的字符串单位。在此基础上，还支持逐星与逐链路异构资源配置：

- **`node_limits`**：按卫星编号（`"1".."N"`）覆盖每颗星的 `nano_cpu`、`memory_byte`、`cpuset`（`"auto"`、`"unpinned"` 或如 `"0-1"` 的核列表）、`cpu_threads`（工作进程线程数）、默认链路带宽 `link_mbps` 以及节点附加单向时延 `extra_delay_ms`。
- **`link_limits`**：按候选边（如 `"3-7"`、`"5-7"`）覆盖每条星间链路的 `link_mbps`、附加时延 `extra_delay_ms`（在轨道传播时延上叠加）或固定单向时延 `delay_ms`（二者互斥）。未在 `link_limits` 中指定的边，其带宽取两端 `node_limits` 带宽的最小值，附加时延取两端附加时延之和。
- **`resource_policy`**：宿主机容量超卖策略，支持 `allow`、`warn`（默认，告警但放行以兼容旧配置）与 `forbid`（总核数或总内存超过宿主机时直接拒绝启动）；单颗星超出宿主机上限或显式 `cpuset` 核号越界时一律报错。

模型权重使用 HF 缓存快照时，部署器挂载对应缓存仓库，使快照内的权重符号链接也能在容器中解析。容器级 CPU、主存、GPU、存储与网络的完整分配流程见 [卫星资源分配分析](satellite-resource-allocation.md)。

普通共享选 `gpu_mode: shared`。MPS 使用外部配置好的服务，设置 `gpu_mode: mps`、`mps_percent`，并向宿主部署命令传入 `CUDA_MPS_PIPE_DIRECTORY`。原生 Linux 的 A100 可使用已分配的 MIG UUID、`gpu_mode: mig` 和 `reuse_wsl_runtime: false`。GPU 选择器和规划器的逻辑显存预算分别配置，普通共享模式不提供显存硬隔离。

替换轨道可给出圆轨道要素，或配置 `orbit_source.kind` 为 `positions`、`tle`、`link_trace`，并提供 `path` 和 `source`。位置输入需声明地心坐标系 `frame` 与 UTC 历元 `epoch_utc`。TLE 按 S1 至 SN 排列，每颗星两行根数，可带名称行；SGP4 从 `epoch_utc` 起传播，输出同一时刻的 TEME 公里坐标。距离、地球遮挡和建链门限由同一拓扑模块计算。

### 单层 MoE 专家并行

`experiment.yaml` 可以增加 `moe` 段，把某一层的 FFN 专家拆到额外卫星：

```yaml
stage_order: [1, 2, 3, 7, 8, 9]
layers: [6, 7, 1, 5, 5, 4]
moe:
  layer: 14
  gateway: 3
  experts: [4, 5, 6]
  join: 7
```

- `satellites` 是总卫星数；`layers` 和 `stage_order` 只描述流水线阶段，长度等于 `satellites - len(experts)`。
- `gateway` 必须只拥有 `moe.layer` 这一层，且只执行该层的 attention 与 router。
- `join` 必须是 gateway 的下一个流水线阶段；它接收 gateway 的残差与专家结果，合并后从 `layer+1` 开始计算。
- 专家星不在 `stage_order` 中；`moe.experts` 的顺序对应模型的 expert 0/1/2。
- 使用 `moe` 时只支持 `manual` 或 `balanced` 分层；当前 9 星示例使用 `manual`。

完整用例见 [`examples/local-rtx4060-moe-9sat-ep/`](../examples/local-rtx4060-moe-9sat-ep/) 和 [MoE 专家并行设计](moe-expert-parallel-design.md)。

`configs/templates/` 为需要填写的模板。复制到新场景时调整 `extends` 路径并提供请求文件。可从 `examples/` 的完整用例开始替换参数。
