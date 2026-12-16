# 用轨道和节点性能研究模型切分

**文档生成日期**：2026-11-30 10时 ｜ **最后一次修改日期**：2026-12-10 10时

> 单层 MoE（Mixture of Experts，混合专家）专家并行可以用 `partition.strategy: manual` 固定分层和专家位置，也可以用 `spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place` 由规划器在大星座中放置 gateway 与专家（见文末「SpaceMoE 放置策略」）。`evaluate/profiled/orbit_aware` 目前按整层计费，不适用于专家粒度。见 [MoE 专家并行设计](120315-moe-expert-parallel-design.md)。

## 内置参数的来源

`examples/local-rtx4060-qwen3-7sat/constellation.yaml` 配置 `orbit_elements: "auto"`。`satlab/simulation/orbits.py` 中的 `make_orbits` 人为构造两个轨道面，高度 550 km，倾角 53°，升交点赤经分别为 0° 和 12°。第一面按 5° 间隔给定初始相位，第二面反向编号。六星时 S1–S3 的相位为 0°、5°、10°，S4–S6 为 10°、5°、0°。时间零点是实验起点。该预设没有卫星目录编号、观测历元或测轨数据。

`satlab/simulation/topology.py` 用球形地球和二体圆轨道计算三维位置、地球遮挡和直线距离，并在场景给定的候选边上生成链路快照。传播时延取距离除以光速。1650 km 普通建链门限、1100 km 指定边门限、50 km 断链回差和 100 Mbit/s 都是场景假设。普通 `up` 先按 `edges` 建网，默认 2/4 ms；动态时延从执行 `replay` 的时刻开始生效。

## 换成自己的轨道输入

以下入口共用同一套路由与分片接口。

- **给定圆轨道要素**。在场景 JSON 写 `orbit_elements`，每颗星一行 `[高度km, 倾角deg, 升交点赤经deg, 时间零点的相位deg]`。
- **给定星历位置**。在场景配置 `orbit_source`。位置文件每行一个 JSON，字段为 `t_s` 和 `positions_km`，后者按 S1 至 SN 顺序给出同一时刻、同一地心参考系下的 N 个 XYZ 三元组。规划器与轨迹输出复用圆轨道模式的遮挡、距离门限和带宽规则。对于 TLE 可直接指定 `orbit_source.kind=tle`、来源和 UTC 历元，由 SGP4 传播。OMM 可先转换为统一时刻的地心位置。CelesTrak 的 GP 数据基于 SGP4 平均根数。[CelesTrak 格式说明](https://celestrak.org/NORAD/documentation/gp-data-formats.php)
- **给定链路预测或测量**。将 `kind` 设为 `link_trace`。每行形如 `{"t_s":0,"links":[{"nodes":[1,2],"one_way_ms":3.2,"rate_mbps_each_direction":80}]}`。该行表示这一时刻完整的可用候选边集合。不同边和时间可使用不同速率。

下面是接入位置文件时应加入场景的字段。替换为实际文件、来源、历元和参考系：

```json
{
  "orbit_source": {
    "kind": "positions",
    "path": "data/positions.jsonl",
    "source": "源数据版本、卫星编号映射及传播方法",
    "epoch_utc": "2026-01-01T00:00:00Z",
    "frame": "GCRF"
  }
}
```

路径相对定义该字段的配置文件解析。外部文件的首个 `t_s` 为 0，时间严格递增，覆盖整个规划窗口；采样间按上一快照保持，采样频率由输入文件决定。候选边由场景的 `topology` 或 `edges` 指定。真实星座如允许其他星对建链，应一并调整候选集。位置文件的公里单位、坐标参考系和编号映射需在导出时统一。

## 节点性能和工作负载

`examples/local-rtx4060-qwen3-7sat/experiment.yaml` 使用 `examples/local-rtx4060-qwen3-7sat/node_profiles.yaml`。后者全部是为演示安排的假设数值。用实验数据替换时，记录测量来源、模型、dtype、设备和共享方式，并明确以下字段。

| 字段 | 物理意义 |
|---|---|
| `prompt_tokens`、`decode_context_tokens` | 得到性能曲线采样点时采用的提示长度和参考解码上下文。 |
| `prefill_ms_per_layer` | 在指定提示长度下，该节点执行一个解码层完成整个 prefill 的耗时。 |
| `decode_ms_per_layer` | 在参考上下文下，该节点执行一个解码层生成一步的耗时。 |
| `embed_*_ms`、`head_*_ms` | 首级嵌入、末级归一化与输出投影的附加开销，可分别给出两阶段数值。 |
| `usable_mib` | 分给该节点的权重和 KV 预算。先扣除 CUDA 上下文、临时激活、工作区及预留空间。 |
| `device_budget_mib` | 可选。按物理设备选择器校验各逻辑节点的预算总和，适用于 4060 上同卡多容器。 |

时间字段作为优化器输入。部署时实际算子仍在映射的 GPU 上执行；为研究真实星载算力，需用相应硬件或已校准的资源配置获取性能。模型参数量从本地 safetensors 的张量形状读取，按实际部署 dtype 估算权重字节数，分别计入首尾权重。每层 KV 的保守预留为 `2 × KV头数 × head_dim × dtype字节 × max_context × max_active`。

## 运行和比较

```bash
cd ~/satellite-inference   # 或进入你的实际检出目录
./satctl plan --config examples/local-rtx4060-qwen3-7sat/experiment.yaml --strategy evaluate
./satctl plan --config examples/local-rtx4060-qwen3-7sat/experiment.yaml --strategy profiled
```

`evaluate` 对场景给定的 `layers` 与 `stage_order` 计分。默认取均分层数和物理编号顺序。`profiled` 在候选顺序中搜索；对每个顺序，用动态规划求满足各星内存预算的连续分层。默认候选是编号顺序、固定 S1 后反向的顺序、按窗口通信成本贪心生成的顺序。也可在 `partition.candidate_orders` 给出候选列表，或通过顶层 `stage_order` 固定顺序。S1 作为入口，每星至少一个解码层，末级将 token 回传 S1。全局最优性只适用于固定节点顺序、当前代理目标和模型约束下的层边界。

`partition.objective` 支持以下目标：

| 选择 | 优化量 |
|---|---|
| `bottleneck`（默认） | 取每级“prefill 计算与发送 + (输出 token 数 − 1) × 单步 decode 计算与发送”的最大值。相同最优瓶颈内再降低总服务时间。用于比较多请求流水线的瓶颈。 |
| `serial_prefill` | 各级单请求 prefill 计算与传输耗时之和，包括首 token 回传。用于估计 TTFT 中的服务时间。 |
| `serial_decode` | 各级单步 decode 计算与传输耗时之和，包括 token 回传。用于估计 TPOT 中的服务时间。 |

每个采样时刻按 Linux 转发表安装使用的传播时延最短路重建路径。通信代价取路径传播时延之和，加上按路径瓶颈带宽计算的发送时间；按各快照覆盖时长加权。BF16 Qwen3-0.6B 的 decode 边界载荷是 2048 B，64 token 的 prefill 是 131072 B。反馈报文按 96 B 估算。若设置 `outage_penalty_ms`，断连期间用给定代价计分，并报告每段断连时间占比；省略时，要求候选流水线在采样覆盖的整个窗口可达。排队、TCP 退避、转发表逐节点安装、同卡争用与跨请求链路竞争的影响由后续真实运行测量。

计划输出的 `stage_order` 为物理节点顺序；`layers` 按该顺序给出每段层数；`stages` 给出半开区间 `[begin,end)`、下游节点、内存预算占用和各项时间。设备表 `gpus` 仍按物理 S1 至 SN 编号。接入自己的优化器时，可输出顶层 `layers` 和 `stage_order`，再用 `evaluate` 进行相同口径的比较。

需要实跑某个候选时执行：

```bash
sudo ./satctl up --config examples/local-rtx4060-qwen3-7sat/experiment.yaml --strategy profiled
sudo ./satctl replay --planned
```

`up` 会切换活动部署。它在运行目录冻结 `scenario.json`、`node-profiles.yaml` 和 `topology-trace.jsonl`。`replay --planned` 校验轨迹哈希后开始回放；在另一个终端按相同到达时刻提交相同负载，用 `generate --out` 和 `evidence` 保存 TTFT、逐 token 时间和逐星记录。做对照时统一模型、输入、并发、轨迹、时间原点、预热和路由收敛设置。可依次做均分、固定顺序只改层数、联合改层数和节点顺序三组。以上规划针对部署前选定的时间窗口；运行中重新切分还涉及权重迁移、KV 搬移和暂停时间。

## SpaceMoE 放置策略

`satlab/planning/strategies/spacemoe.py` 实现论文 SpaceMoE 的两级放置，以及论文中的三组消融基线。各策略共用同一个代价：在规划窗口内，按 Linux 转发表实际使用的最短路计算任意两星间的期望单 token 传输时延（传播 + 发送，断连时按 `outage_penalty_ms` 计），并按快照覆盖时长加权。

| 策略 | 层间：流水线阶段与 gateway 位置 | 层内：专家到卫星的映射 |
| --- | --- | --- |
| `spacemoe` | 按轨道面把圆柱网格切成 `len(layers)` 个环形子网，每段取子网中心星；非网格拓扑取图中心点 | 按定理 1：候选星按期望路径时延 `gateway→星→join` 升序排列，专家按激活概率降序排列，一一配对 |
| `rand_intra_cg` | 同 `spacemoe` | 在同一候选池内随机映射 |
| `rand_intra` | 各子网内随机选一颗星 | 在候选池内随机映射 |
| `rand_place` | 全星座随机选阶段星 | 全星座随机选专家星 |

定理 1 的最优性来自 Top-K 路由下单层时延取激活专家路径的最大值：把概率大的专家放在路径短的卫星上，按 PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）模型下的期望最大值最小。规划器用 `O(IK)` 动态规划计算该期望值（`I` 为专家数，`K` 为 Top-K），写入计划的 `spacemoe_metrics.surrogate_moe_layer_ms`；另有 `backbone_ring_decode_ms` 记录主干流水线的解码环路时延。

```bash
cfg=examples/local-rtx4060-spacemoe-48sat/experiment.yaml
for s in spacemoe rand_intra_cg rand_intra rand_place; do ./satctl plan --config "$cfg" --strategy "$s"; done
sudo bash scripts/spacemoe_matrix.sh "$cfg"            # 四种策略依次实跑并汇总
python tools/eval_spacemoe_constellation.py --sweep all  # 1056 星离线评估与参数扫描
```

离线评估器和真实容器实验的结果见 [SpaceMoE 改造说明](121011-spacemoe-changes.md)。
