# 卫星轨道与拓扑：生成原理与使用方法

**文档生成日期**：2026-12-01 18时 ｜ **最后一次修改日期**：2026-12-01 19时

> 本文单独讲清楚一件事：**卫星轨道和星间拓扑是怎么生成的，又是如何真正作用于推理延迟的**。
> 分三部分：先简要解释（建立直觉），再完整分析（落到源码与公式），最后给使用方法（怎么改、怎么跑）。
> 项目整体结构见 [113021-repository-analysis.md](113021-repository-analysis.md)，学习清单见 [113011-learning-path.md](113011-learning-path.md)。
> 文中相对路径以本文件所在目录 `local/` 为起点，项目源码一律写作 `../satellite-inference-main/...`。

---

## 第一部分：简要解释

**轨道 → 位置 → 建链判定 → 拓扑快照 → 施加到网络**，五步就完了。

1. **轨道**给每颗卫星一个初始轨道参数（高度、倾角、升交点赤经、相位）。默认用一套**合成圆轨道**：550 km 高、53° 倾角、两个轨道面，各星相位差 5°。
2. 给定时刻 `t`，用**二体圆轨道公式**（或 TLE（Two-Line Element，两行轨道根数）的 SGP4（Simplified General Perturbations，简化通用摄动模型））算出每颗星此刻的**三维位置**（地心惯性系，公里）。
3. 对每对「候选边」上的两颗星，算**直线距离**，并判断这条视线是否**被地球挡住**；距离小于**建链门限**（普通 1650 km、切换边 1100 km）且可见 → 这条边此刻**通**，否则**断**。传播时延 = 距离 / 光速，带宽取配置值（默认 100 Mbps（Megabits per second，兆比特每秒））。
4. 每 5 秒拍一帧，得到一串**拓扑快照**（120 秒共 25 帧）：每帧是「该时刻所有连通边 + 各自时延/带宽」。
5. 这串快照被两处消费：
   - **规划侧**：按最短路算时间加权通信代价，决定模型怎么切、顺序怎么排；
   - **运行时**：回放器按时间把每帧真实施加到网络（`tc netem` 加时延、`tbf` 限带宽、断链置 DOWN），并重算内核路由表。于是星间 TCP（Transmission Control Protocol，传输控制协议）传输变慢/绕路，最终改变 TTFT（Time To First Token，首 token 延迟）/ TPOT（Time Per Output Token，单 token 生成时延）。

一句话：**轨道决定了每颗星在哪、两两之间能不能连、连上有多慢，进而决定了推理要绕多远、传多慢。**

---

## 第二部分：完整分析

全部代码集中在 `../satellite-inference-main/satlab/simulation/` 四个文件，外加运行时消费它的两个文件。

### 1. 轨道的生成 `orbits.py`

#### 1.1 合成圆轨道（默认）`make_orbits`

[orbits.py#L5-L16](../satellite-inference-main/satlab/simulation/orbits.py#L5-L16)：

```python
def make_orbits(cfg, n):
    elements = cfg.get("orbit_elements","auto")
    if elements == "auto":
        first = (n+1)//2
        elements = [[550,53,0,5*i] for i in range(first)]
        elements += [[550,53,12,5*i] for i in reversed(range(n-first))]
    ...
    return elements
```

每行是 `[高度km, 倾角°, RAAN（Right Ascension of the Ascending Node，升交点赤经）°, 相位°]`。规则：

- 卫星分成**两个轨道面**，第一面 `first = (n+1)//2` 颗、RAAN=0°，第二面 RAAN=12°；
- 第一面按 0°,5°,10°… 顺序给相位，第二面**反向编号**（让两个面「背道而驰」）；
- 七星（n=7，first=4）具体为：

| 星 | 高度 | 倾角 | RAAN | 相位 |
| --- | --- | --- | --- | --- |
| S1 | 550 | 53° | 0° | 0° |
| S2 | 550 | 53° | 0° | 5° |
| S3 | 550 | 53° | 0° | 10° |
| S4 | 550 | 53° | 0° | 15° |
| S5 | 550 | 53° | 12° | 10° |
| S6 | 550 | 53° | 12° | 5° |
| S7 | 550 | 53° | 12° | 0° |

两个面反向编号导致 **S4 与 S5 在时间零点相距最远**，这就是 README 里「起始快照断开 S4–S5」的原因。

若显式给 `orbit_elements`，则跳过生成、只校验：每星一行 4 个数、值有限、高度 >0（L11-L15）。

#### 1.2 圆轨道位置公式 `position`

[orbits.py#L17-L25](../satellite-inference-main/satlab/simulation/orbits.py#L17-L25)：

```python
EARTH_KM, MU, C_KM_S = 6371.0, 398600.4418, 299792.458   # 地球半径、地心引力常数、光速
def position(elements, t):
    alt, inc, raan, phase = elements
    inc, raan, phase = map(math.radians, (inc, raan, phase))
    r = EARTH_KM + alt                       # 轨道半径
    u = phase + t * math.sqrt(MU / r**3)     # 角速度 ω=√(μ/r³)，相位随时间线性推进
    x, y = r*math.cos(u), r*math.sin(u)      # 轨道平面内坐标
    return (x*math.cos(raan) - y*math.cos(inc)*math.sin(raan),
            x*math.sin(raan) + y*math.cos(inc)*math.cos(raan),
            y*math.sin(inc))                 # 按 RAAN、倾角旋转到 ECI（Earth-Centered Inertial，地心惯性系）
```

这是**简化二体圆轨道**：匀速圆周运动（角速度 `ω = √(μ/r³)`），再经一次坐标旋转把轨道平面转到三维空间。**没有摄动、没有真实历元**，`t=0` 就是实验起点——它是「为研究链路切换而设计的合成场景」，不是真实星历。

#### 1.3 TLE / SGP4 `tle_positions`

[orbits.py#L27-L53](../satellite-inference-main/satlab/simulation/orbits.py#L27-L53)：读 TLE 两行根数（可带名称行），用 `sgp4.api.Satrec.twoline2rv` 建轨道对象，从 `epoch_utc` 起传播到每个采样时刻，输出 TEME（True Equator Mean Equinox，真赤道平春分点坐标系）公里坐标。TLE 按 S1..SN 顺序排列，数量必须等于 `satellite_count`。

#### 1.4 外部位置 / 链路轨迹 `trace.external`

[`trace.py#L10-L39`](../satellite-inference-main/satlab/simulation/trace.py#L10-L39) 读外部 JSONL（JSON Lines，逐行 JSON 格式），两种形态：

- **`positions`**：每行 `{"t_s": 0, "positions_km": [[x,y,z], ...]}`，N 个 XYZ 三元组按 S1..SN 排列，要求同一地心参考系；
- **`link_trace`**：每行直接给该时刻完整链路集合 `{"t_s":0, "links":[{"nodes":[1,2],"one_way_ms":3.2,"rate_mbps_each_direction":80}]}`，**跳过轨道与建链判定**。

要求首行 `t_s=0`、时间严格递增、覆盖整个窗口。

### 2. 候选边的生成 `topology.py: make_edges`

[topology.py#L14-L48](../satellite-inference-main/satlab/simulation/topology.py#L14-L48) 决定**哪些星对之间允许建链**（候选边，未必每帧都连通）。三种模式：

| 模式 | 边集合 | 说明 |
| --- | --- | --- |
| `ring` | `1-2, 2-3, …, (n-1)-n` + 闭合边 `1-n`（n>2） | 首尾闭合环 |
| `ring_chord`（默认） | ring 基础上，n≥5 加弦 `2-(n-1)` | 多一条「捷径」 |
| `custom` | 显式 `edges` 数组 | 完全自定义 |

边上的 `delay_us`：默认 `delay_us=2000`（µs），闭合边用 `return_delay_us=4000`。七星 `ring_chord` 共 8 条边：`1-2,2-3,3-4,4-5,5-6,6-7`（2000µs）+ `1-7`（4000µs）+ `2-6`（2000µs）。

最后校验：图必须连通（L38-L45），边数 ≤16384（受 `10.250.0.0/16` 地址池限制，L46-L47）。

> 关键点：候选边只表示「允许连」，**每帧通不通由轨道位置决定**。`delay_us` 是初始建网时的时延，动态时延则按「距离/光速」实时重算。

### 3. 从轨道到链路快照 `from_positions` + `geometry`

#### 3.1 距离与地球遮挡 `geometry`

[topology.py#L49-L53](../satellite-inference-main/satlab/simulation/topology.py#L49-L53)：

```python
def geometry(a, b):
    delta = [y-x for x, y in zip(a, b)]           # 两星位置差向量
    squared = sum(x*x for x in delta)
    f = min(1, max(0, -sum(x*d for x, d in zip(a, delta))/squared)) if squared else 0
    return math.sqrt(squared), math.sqrt(sum((x+f*d)**2 for x, d in zip(a, delta))) > EARTH_KM
```

返回 `(直线距离, 是否可见)`。`f` 是线段上离地心最近的点对应的参数（clamp 到 [0,1]），计算该最近点到地心的距离；**大于 6371 km 则视线不穿过地球 → 可见**，否则被地球遮挡 → 断链。

#### 3.2 建链门限 + 断链回差 `from_positions`

[topology.py#L55-L69](../satellite-inference-main/satlab/simulation/topology.py#L55-L69)：

```python
def from_positions(cfg, positions):
    switch = tuple(cfg["switch_link"])
    retained = set()
    for t, coords in positions:
        links = []
        for a, b, _ in cfg["edges"]:
            edge = (a, b)
            km, visible = geometry(coords[a-1], coords[b-1])
            limit = cfg["switch_acquire_km"] if edge == switch else cfg["acquire_km"]
            if visible and km <= limit + (cfg["hysteresis_km"] if edge in retained else 0):
                retained.add(edge)
                links.append(dict(nodes=edge, km=km,
                                  one_way_ms=1000*km/C_KM_S,
                                  rate_mbps_each_direction=cfg["link_mbps"]))
            else:
                retained.discard(edge)
        yield dict(t_s=t, links=links)
```

每个时刻、每条候选边：

- **门限**：`switch_link`（默认中间那条边）用 `switch_acquire_km=1100`，其余用 `acquire_km=1650`；
- **回差**：若该边上一帧已连通，则门限额外 `+50 km`，避免在门限附近抖动；
- **判定**：可见 且 距离 ≤ 门限 → 通；否则断；
- **产出**：`one_way_ms = 1000 × km / C_KM_S`（传播时延 = 距离/光速），`rate_mbps_each_direction = link_mbps`。

`switch_link` 默认取**中间那条边** `(mid, mid+1)`（mid=(n+1)//2），若不在候选集则取最小边（config.py L118-L122）。把它设成更小的门限，是为了制造一个「最先断、最后连」的**链路切换事件**，供实验观察切换开销。

### 4. 快照序列 `trace.py: snapshots`

[`snapshots()`](../satellite-inference-main/satlab/simulation/trace.py#L42-L58) 按 `trace_window_s`（默认 120）、`trace_step_s`（默认 5）生成 0,5,…,120 秒共 **25 帧**，根据轨道来源分流：

```python
source = cfg.get("orbit_source")
if source and source['kind'] == 'tle':
    yield from from_positions(cfg, tle_positions(...))     # TLE → SGP4 → 建链判定
    return
if source:
    rows = external(cfg, source, duration)
    if source["kind"] == "link_trace":
        yield from rows                                   # 直接用外部链路
    else:
        yield from from_positions(cfg, rows)              # 外部位置 → 建链判定
    return
# 默认：圆轨道
positions = ((t, [position(o,t) for o in cfg["orbit_elements"]]) for t in times)
yield from from_positions(cfg, positions)
```

相邻帧之间**采样保持**（上一帧状态维持到下一帧），`encode()`（L61-L62）用 `json.dumps(sort_keys=True, separators=(",",":"))` 输出**确定性的、可哈希的**一行 JSON（JavaScript Object Notation，JavaScript 对象表示法）——这是后续 `trace_sha256` 一致性校验的基础。

`emit()`（L65-L67）是 `satctl orbit` 命令的输出：把快照逐行打印到 stdout。

### 5. 快照如何「起作用」——两条消费路径

#### 路径 A：规划侧（只算数）

[`planning/cost.py: traffic`](../satellite-inference-main/satlab/planning/cost.py#L9-L47) 遍历全部快照，对每帧：

1. 用 [`routing_policy.next_hops`](../satellite-inference-main/satlab/simulation/routing_policy.py#L6-L20) 跑 **Dijkstra 最短路**，边权 `max(1, delay)`（按传播时延）；
2. 对每对星，求「路径传播时延之和 + 按瓶颈带宽的发送时间」（prefill / decode / 96B 回传三种载荷各算一遍）；
3. 按每帧覆盖时长加权平均 → 时间加权通信代价，同时计算轨迹哈希。

这个代价喂给 [`planning/orbit_aware.py` 的 `solve_order`](../satellite-inference-main/satlab/planning/strategies/orbit_aware.py#L4-L59)，在显存预算约束下用动态规划求最优连续层边界——**轨道在这里决定的是「切分决策」**。

#### 路径 B：运行时（真实改网络）

`run_workload` 起一个线程跑 [`replay()`](../satellite-inference-main/satlab/simulation/replay.py#L17-L32)：

1. 逐帧 `sleep` 到计划时刻（`start + round(t*1e9)`，与请求共用 `workload_origin` 时间原点）；
2. 把该帧 links 解析成 `{edge: (delay_us, rate_mbps)}`（`link_state`，L6-L14）；
3. 调 [`controller.apply(active, hold_ms)`](../satellite-inference-main/satlab/simulation/opensn_controller.py#L166-L184)。

`apply()` 做三件事：

1. **改链路** [`set_edge`](../satellite-inference-main/satlab/simulation/opensn_controller.py#L79-L107)：对每条边调 OpenSN 官方 SDK（Software Development Kit，软件开发工具包）`put_link_parameter(connect, delay, bandwidth, loss)`，其中 `bandwidth = round(rate*1e6/8)`（字节/秒）。底层 Go 实现落到容器的 `tc`：
   - `qdisc netem delay` → 时延；
   - `qdisc tbf rate` → 带宽；
   - `connect=0` → veth 置 DOWN（断链，但保留上次形状）。
   提交后读 `ip link` 的 UP 状态 + 两个 veth 的 `tc qdisc` 做**内核观测校验**（`matches_shape`，L54-L62，容忍 0.5% 误差），确认真的生效才继续；每步记录提交/观测时间与是否生效。

2. **重算路由** [`install_routes`](../satellite-inference-main/satlab/simulation/routing_policy.py#L23-L36)：链路集合变化后重跑最短路，用 `iproute2` 批量把转发表写进每个容器（`route replace <dest> via <peer> src <self>`，不可达则 `unreachable`）。若链路集合改变且配了 `hold_ms`，先 sleep 再装路由（模拟切换保持时间）。

3. **记录事件**：每次更新写 `network-events.jsonl`（提交时间、内核观测时间、路由安装时间）。

结果：星间 TCP 连接实际经历的时延/带宽被真实改变，多跳时绕道（如 README 记录的 S4→S3→S2→S6→S5），**最终反映到 TTFT / TPOT**。

---

## 第三部分：使用方法

### 1. 默认合成轨道（零配置）

什么都不改，直接用七星示例即可。它用 `orbit_elements: auto` 生成上面的双轨道面。

```bash
# WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统）内，工程根目录
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml
./satctl orbit --config "$cfg" --duration 120 --step 5   # 直接看 25 帧拓扑快照
./satctl plan --config "$cfg"                             # 看轨道如何影响切分计划
sudo ./satctl run --config "$cfg"                         # 端到端：回放链路 + 推理
```

### 2. 自定义圆轨道

在 `constellation.yaml`（或场景 JSON）里写 `orbit_elements`，每星一行 `[高度km, 倾角°, RAAN°, 相位°]`：

```yaml
satellite_count: 7
orbit_elements:
  - [550, 53, 0, 0]
  - [550, 53, 0, 5]
  - [550, 53, 0, 10]
  - [550, 53, 0, 15]
  - [550, 53, 12, 10]
  - [550, 53, 12, 5]
  - [550, 53, 12, 0]
topology: ring_chord
```

也可临时用命令行覆盖（`satctl orbit` 的 `--elements` 接一个 JSON 数组文件）：

```bash
./satctl orbit --config "$cfg" --elements /tmp/orbits.json --duration 1800 --step 5
```

### 3. 真实轨道：TLE（SGP4）

在场景里配置 `orbit_source`，指向按 S1..SN 排列的 TLE 文件，并给出 UTC（Coordinated Universal Time，协调世界时）历元：

```json
{
  "orbit_source": {
    "kind": "tle",
    "path": "data/constellation.tle",
    "source": "CelesTrak 某某星历，日期，卫星编号映射",
    "epoch_utc": "2026-01-01T00:00:00Z"
  }
}
```

TLE 文件格式：每颗星两行根数（第一行以 `1 ` 开头、第二行以 `2 ` 开头），可带名称行。SGP4 从 `epoch_utc` 起传播，输出同一时刻的 TEME 公里坐标；距离、遮挡、门限仍由 `topology.py` 统一计算。

### 4. 外部位置序列

不想自己算轨道，直接提供每时刻各星位置：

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

文件每行：`{"t_s": 0, "positions_km": [[x,y,z], ..., N 个]}`。要求首行 `t_s=0`、严格递增、覆盖整个窗口、同一地心参考系（如 GCRF，Geocentric Celestial Reference Frame，地心天球参考系）。

### 5. 外部链路轨迹（完全跳过轨道计算）

如果已有链路预测/测量，直接给链路集合：

```json
{
  "orbit_source": {
    "kind": "link_trace",
    "path": "data/links.jsonl",
    "source": "链路预测来源与版本"
  }
}
```

文件每行：`{"t_s":0, "links":[{"nodes":[1,2], "one_way_ms":3.2, "rate_mbps_each_direction":80}]}`。每行是该时刻的**完整有效候选边集合**，不同边/时间可用不同速率。候选集仍由 `topology`/`edges` 限定。

### 6. 改变拓扑形态与建链参数

在 `network.yaml` 或 `constellation.yaml` 里改：

| 字段 | 位置 | 作用 | 默认 |
| --- | --- | --- | --- |
| `topology` | constellation | `ring` / `ring_chord` / `custom` | `ring_chord` |
| `edges` | 顶层（custom 时） | 显式候选边 `[[a,b,delay_us],...]` | — |
| `link_mbps` | network | 每条链路的带宽（双向） | 100 |
| `delay_us` / `return_delay_us` | network | ring 拓扑初始时延 / 闭合边时延 | 2000 / 4000 |
| `acquire_km` | network | 普通边建链门限 | 1650 |
| `switch_acquire_km` | network | 切换边建链门限 | 1100 |
| `hysteresis_km` | network | 断链回差 | 50 |
| `switch_link` | 顶层 | 指定哪条边作为「切换边」`[A,B]` | 中间边 |

> 示例：把 `acquire_km` 调小 → 更多链路更早断开；把 `switch_acquire_km` 设为接近 `acquire_km` → 切换边不再提前断；把 `hysteresis_km` 设为 0 → 门限附近开始抖动。

### 7. 手动改链路（交互实验）

部署起来后，可以不靠轨道、手动切/恢复某条边：

```bash
sudo ./satctl up --config "$cfg"
sudo ./satctl cut --link 4 5        # 断开 S4–S5（等价于观察轨道切换的中间态）
sudo ./satctl generate '用一句话介绍月球。' --tokens 32   # 对比延迟
sudo ./satctl restore --link 4 5
sudo ./satctl replay --planned      # 回放归档的 25 帧快照
sudo ./satctl down
```

`cut/restore` 的 `--hold-ms` 控制切换保持时间（`cut` 默认 200ms），对应链路集合变化后的路由重装延迟。

### 8. 验证链路真的生效了

- 运行中：`sudo ./satctl status` 看每条链路的 `tc qdisc`（`netem` 的 delay、`tbf` 的 rate）；
- 运行后：`network-events.jsonl` 里每条 `link_parameters` 记录的 `effective` 字段为 `true` 表示内核确认生效；`satctl verify <run_dir>` 会核对「实际应用的链路 == 拓扑轨迹」。
