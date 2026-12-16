# 实验配置

**文档生成日期**：2026-11-30 10时 ｜ **最后一次修改日期**：2026-12-16 21时

`experiment.yaml` 通过 `extends` 继承默认值，通过 `components` 引用主机、模型、星座、节点性能、网络与负载。相对路径从声明它的文件所在目录解析。顶层字段覆盖组件，命令行覆盖顶层。JSON 配置也可读取。保留的六星配置在 `runtime/legacy/layout-v1/configs/`。

| 位置 | 修改内容 |
| --- | --- |
| host.yaml | 单宿主机 `localhost`。用 `gpu_pool` 轮询分配，或 `gpus` 按物理卫星编号精确指定。容器启动与 stage 顺序无关。`relay_limits` 设置纯中继卫星的 CPU 与主存配额（见下文 SpaceMoE 一节）。 |
| model.yaml | 选择本地 `model_path`，也可使用已缓存的 HF `model_id` 和 `revision`。支持的架构列在 `models/registry.py`。 |
| constellation.yaml | `satellite_count` 为总卫星数，上限 8192。普通流水线中每颗星至少承载一个解码层；MoE 专家星只承载一个 FFN；`relay` 中继星不加载模型。支持环、带弦环、显式候选边，以及 `constellation_grid` + `topology: cylindrical_grid` 的极轨圆柱网格。 |
| node_profiles.yaml | 设置默认算力、显存预算和按卫星编号覆盖的值。正式实验应记录性能测量来源。 |
| network.yaml | 拓扑门限、传播时间、各方向带宽。当前路由模式为 `centralized`。可选 `max_los_angular_rate_deg_s`（或 `_rad_s`）与 `space_weather_survival_prob`、`space_weather_seed` 两类链路可用性约束。 |
| workload.yaml | 选择请求 JSONL、最大活跃与等待数、最大上下文和输出长度。每行写 `arrival_ms`、`prompt`，可覆盖 `max_new_tokens`。 |

宿主配置允许通过 `container_limits.nano_cpu` 和 `container_limits.memory_byte` 调整 OpenSN 容器的默认 CPU 及主存资源，沿用 OpenSN 的字符串单位。在此基础上，还支持逐星与逐链路异构资源配置：

- **`node_limits`**：按卫星编号（`"1".."N"`）覆盖每颗星的 `nano_cpu`、`memory_byte`、`cpuset`（`"auto"`、`"unpinned"` 或如 `"0-1"` 的核列表）、`cpu_threads`（工作进程线程数）、默认链路带宽 `link_mbps` 以及节点附加单向时延 `extra_delay_ms`。
- **`link_limits`**：按候选边（如 `"3-7"`、`"5-7"`）覆盖每条星间链路的 `link_mbps`、附加时延 `extra_delay_ms`（在轨道传播时延上叠加）或固定单向时延 `delay_ms`（二者互斥）。未在 `link_limits` 中指定的边，其带宽取两端 `node_limits` 带宽的最小值，附加时延取两端附加时延之和。
- **`resource_policy`**：宿主机容量超卖策略，支持 `allow`、`warn`（默认，告警但放行以兼容旧配置）与 `forbid`（总核数或总内存超过宿主机时直接拒绝启动）；单颗星超出宿主机上限或显式 `cpuset` 核号越界时一律报错。

模型权重使用 HF 缓存快照时，部署器挂载对应缓存仓库，使快照内的权重符号链接也能在容器中解析。容器级 CPU、主存、GPU、存储与网络的完整分配流程见 [卫星资源分配分析](120318-satellite-resource-allocation.md)。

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
- 使用 `moe` 时，手工方案只支持 `manual` 或 `balanced` 分层，当前 9 星示例使用 `manual`；由规划器自动放置 gateway 与专家时，使用下一节的 SpaceMoE 系列策略。

完整用例见 [`examples/local-rtx4060-moe-9sat-ep/`](../examples/local-rtx4060-moe-9sat-ep/) 和 [MoE 专家并行设计](120315-moe-expert-parallel-design.md)。

### SpaceMoE 多卫星放置（圆柱网格、Top-2、纯中继卫星）

本节字段对应论文 *SpaceMoE: Realizing Distributed Mixture-of-Experts Inference over Space Networks* 的放置算法，逐文件改动与实测见 [SpaceMoE 改造说明](121011-spacemoe-changes.md)。

**星座与链路。** `constellation_grid` 生成极轨 LEO（Low Earth Orbit，低地球轨道）Walker 星座，并替代 `orbit_elements`：

```yaml
constellation_grid:
  planes: 6            # 轨道面数 N_x
  sats_per_plane: 8    # 每面卫星数 N_y，planes × sats_per_plane 必须等于 satellite_count
  phasing: 1           # Walker 相位因子 F
  altitude_km: 550.0   # 对齐 SpaceMoE 原论文 550 km 极轨高度
  inclination_deg: 87.0
  raan_span_deg: 90.0  # RAAN（Right Ascension of the Ascending Node，升交点赤经）区域跨度，相邻轨道面间隔 15°
  seam: true           # 首末轨道面反向运行，形成接缝
topology: cylindrical_grid   # 每星 4 条候选星间链路（接缝边界 3 条）：6×8 含接缝共 88 条候选边，全程零地球遮挡
```

- 卫星编号按 `sid = x × sats_per_plane + y + 1` 排列，`x` 为轨道面，`y` 为面内序号。
- `max_los_angular_rate_deg_s` 是 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）终端可跟踪的 LoS（Line-of-Sight，视距）最大角速率；某时刻两星连线角速率超过阈值即视为该 ISL（Inter-Satellite Link，星间链路）不可用。论文正文写作 0.12 rad/s，但其图 7(d) 横轴与实际轨道几何都对应 deg/s 量级，因此推荐使用 `_deg_s`（48 星 `550 km` 区域网格示例取 `0.10 deg/s`、`acquire_km: 6000`）。
- `space_weather_survival_prob` 为每条链路每个时隙的伯努利存活概率；`space_weather_seed` 让断链序列可复现。

**MoE 段。** 使用 SpaceMoE 系列策略时，`moe` 只需给出被拆分层和激活概率，`gateway`、`experts`、`join` 与 `stage_order` 由规划器求出：

```yaml
layers: [4, 4, 1, 3]   # 流水线阶段的层数，必须有一段只含 moe.layer
partition:
  strategy: spacemoe   # spacemoe | rand_intra_cg | rand_intra | rand_place
  window_s: 180        # 规划窗口，应覆盖冷启动与全部请求的解码时段
  step_s: 5
  outage_penalty_ms: 500
  placement_seed: 42   # 随机基线的种子
moe:
  layer: 9
  activation_profile: activation-profile-tinymixtral.json   # 或直接给 activation_probs: [...]
```

- 激活概率文件由 [`tools/profile_moe_activations.py`](../tools/profile_moe_activations.py) 在真实提示上统计生成；Top-K 路由下各专家的边缘激活概率之和为 K。
- 星座总数大于 `len(layers) + 专家数` 时，其余卫星自动成为 `relay` 中继星。中继星不挂载 GPU（Graphics Processing Unit，图形处理器）、不启动推理进程、不占 VRAM（Video Random Access Memory，显存），只做内核转发；其 CPU 与主存由 `host.yaml` 的 `relay_limits` 指定（示例为 `200M` CPU、`128M` 主存、`cpuset: unpinned`）。
- `trace_window_s` 结束后默认回放保持最后一个快照；当多数据集评测时长超过单个规划窗口时，可开启 `trace_loop: true` 按窗口长度循环取模重放动态轨迹。

### 连续多拆分层、可切换并发刷新与路线 4 共享单 GPU 代理

在单拆分层基础上，平台进一步支持连续多拆分层（含全层闭环拆分）、角色化内存配额、可切换动态网络刷新及路线 4 共享单 GPU 代理模式，详见 [多拆分层与路线 4 改造说明](121621-spacemoe-multilayer-route4-changes.md) 与 [实验总览（精简版）](121621-spacemoe-multilayer-route4-summary.md)：

- **多拆分层与全层拆分（`moe.layers` / `layers: auto`）**：`moe.layers` 支持传入连续层号列表（如 `[8, 9]`）或 `"all"`（拆分全部解码层，无未拆分普通流水线段，可配合 `layers: auto`），同时保持对旧标量字段 `moe.layer` 100% 向下兼容；相邻拆分层之间自动分配链式 `gateway_join` 角色。
- **角色化配额与工作环境变量（`role_limits` / `proxy_limits` / `worker_env`）**：在 `host.yaml` 中可通过 `role_limits` 为 `pipeline`/`gateway`/`gateway_join`/`join`/`expert` 分别设定精细的 `memory_byte` 与 `nano_cpu` 配额（优先级高于 `container_limits`、低于逐星 `node_limits`）；通过 `worker_env` 向推理工作进程注入统一环境变量（如 `CUBLAS_WORKSPACE_CONFIG=:16:8`、`PYTORCH_ALLOC_CONF`）。
- **循环回放与顺序评测控制（`trace_loop` / `workload_pacing` / `submit_timeout_s`）**：`trace_loop: true` 启用周期取模循环动态拓扑回放；`workload_pacing: sequential` 令请求按顺序逐条提交以消除排队干扰；`submit_timeout_s` 控制单请求控制面超时（默认 `480` 秒）。
- **可切换动态网络刷新模式（`network_apply_mode`）**：在 `network.yaml` 或命令行 `--network-apply-mode {serial,concurrent}` 中选择动态拓扑刷新实现。默认为 `serial`（兼容历史基线）；设为 `concurrent` 时采用异步批量链路更新 + 宿主机 `nsenter` 单次校验与并发 `ip -batch -` 内核转发表安装，可将 48–140 星单次动态刷新耗时提速 `8×`–`12×`。
- **路线 4 共享单 GPU 代理执行模式（`execution_mode: shared_gpu_proxy`）**：在 `host.yaml` 中启用后，宿主机常驻单进程共享 GPU 推理服务（按卫星编号逻辑隔离权重子模块与 KV（Key-Value，键值）缓存，多线程并发流，**只算不转发**），卫星容器不挂载 `/dev/dxg` 且仅运行纯 Python 标准库网络与 UDS（Unix Domain Socket，Unix 域套接字）IPC（Inter-Process Communication，进程间通信）代理（通过 `proxy_limits` 限额，实测单容器内存 `< 30 MiB`）。完整 120/140 星全层拆分示例见 [`examples/local-rtx4060-spacemoe-fullsplit/`](../examples/local-rtx4060-spacemoe-fullsplit/)。

完整用例见 [`examples/local-rtx4060-spacemoe-48sat/`](../examples/local-rtx4060-spacemoe-48sat/) 与 [`examples/local-rtx4060-spacemoe-fullsplit/`](../examples/local-rtx4060-spacemoe-fullsplit/)。

`configs/templates/` 为需要填写的模板。复制到新场景时调整 `extends` 路径并提供请求文件。可从 `examples/` 的完整用例开始替换参数。
