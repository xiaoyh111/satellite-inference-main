# 模块二：极轨圆柱星座轨道动力学、激光视距角速率与空间天气拓扑仿真

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

本模块位于配置解析之后、SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）规划与动态拓扑回放之前，是整个平台**唯一的空间几何与链路物理事实来源**。它在整条 SpaceMoE 实验链路中会被**三次调用**，且因完全确定性而保证三次产出的动态链路序列逐字节一致：

1. **配置静态初始化期**：[`config.py:L233,L244`](../../satellite-inference-main/satlab/config.py#L233-L244) 调用 `make_edges()` 生成静态候选星间链路表，调用 `make_orbits()` 生成所有卫星的开普勒圆轨道要素；
2. **SpaceMoE 规划求解期**：[`spacemoe.py:L554`](../../satellite-inference-main/satlab/planning/strategies/spacemoe.py#L554) 调用 `trace.snapshots(cfg, window_s, step_s)`，遍历 $t = 0, 5, \dots, 180\text{ s}$ 共 37 个时隙快照以计算期望最短路与 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）摘要；
3. **实验冻结归档期**：[`experiment.py:L64-L69`](../../satellite-inference-main/satlab/orchestration/experiment.py#L64-L69) 再次调用 `trace.snapshots()` 将轨迹写入 `topology-trace.jsonl` 并核对哈希与规划阶段完全一致，随后交由模块七按实墙时钟回放到 Linux 内核。

- **上游输入**：`cfg` 中的 `constellation_grid`（或外部 `orbit_source`）、`topology`、`acquire_km`、`hysteresis_km`、`max_los_angular_rate_deg_s`、`space_weather_survival_prob`、`space_weather_seed`、`resolved_links`。
- **下游输出**：按时间步长严格递增的快照生成器，每个快照为 `{"t_s": t, "links": [{"nodes": (a, b), "km": d, "one_way_ms": ms, "rate_mbps_each_direction": bw}, ...]}`。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **突破 254 星限制，原生表达极轨圆柱网格星座**：将卫星总数上限放宽到 `8192`（[`nodes.py:L15-L19`](../../satellite-inference-main/satlab/resources/nodes.py#L15-L19)），用 `(x, y)` 二维网格坐标生成任意 $N_x \times N_y$ 极轨 Walker 星座（如 48 星 `6×8` 或论文 1056 星 `33×32`），并在 `seam: true` 时自动剔除首末反向旋转轨道面的跨接缝激光链路。
2. **引入三维速度矢量与激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）终端物理约束**：不仅计算三维 ECI（Earth-Centered Inertial，地心惯性坐标系）位置，还精确解析三维速度矢量（圆轨道闭式求导、TLE（Two-Line Element，两行轨道根数）/ SGP4（Simplified General Perturbations 4，简化常规摄动模型 4）原生速度输出、或外部位置文件的有限差分速度），从而计算星间 LoS（Line-of-Sight，视距）相对旋转角速率 $\dot{\theta}_{u,v}(t)$，复现卫星飞越极区时因 PAT 跟瞄超限导致的邻轨断链。
3. **引入可复现的空间天气随机断链模型**：在每一时隙、每一条候选 ISL（Inter-Satellite Link，星间链路）上基于确定性密码学哈希抽取伯努利存活事件，保证 `spacemoe` 与三组基线承受完全相同的随机断链序列。
4. **统一内外轨道接口**：内置纯 Python 二体圆轨道模型与外部星历文件（`orbit_source.kind` 为 `tle`、`positions` 或 STK（Systems Tool Kit，系统工具包）导出的 `link_trace`）共用同一套快照输出格式。

### 2.2 明确不做什么

- 不做 J2 摄动或大气阻力高精度数值积分（需要高精度星历时，通过 `orbit_source: positions` 或 `link_trace` 无缝导入外部仿真结果，详见 [`local/spacemoe/06-python-vs-stk-topology.md`](../spacemoe/06-python-vs-stk-topology.md)）；
- 不直接下发任何 Linux 路由或 `tc`（Traffic Control，流量控制）命令，仅产出纯数学/物理快照流。

---

## 3. 源码级实现详解

### 3.1 规模与数值基础校验：[`satlab/resources/nodes.py`](../../satellite-inference-main/satlab/resources/nodes.py#L1-L19)

- `integer(value, name, minimum=1)`（L4–L7）：严格使用 `type(value) is not int`（注意 Python 中 `isinstance(True, int)` 为真，用 `type(...) is not int` 可拦截布尔值混入）；
- `number(value, name, minimum=0)`（L10–L13）：要求有限浮点数或整数，拦截 `NaN` 与 `inf`；
- `satellite_count(value)`（L15–L19）：强制 $2 \le N \le 8192$（配合双字节回环段 `10.251.0.0/16` 与 `10.250.0.0/16` 最多 `16384` 条 `/30` 边网段）。

### 3.2 极轨圆柱网格与三维轨道运动学：[`satlab/simulation/orbits.py`](../../satellite-inference-main/satlab/simulation/orbits.py#L1-L183)

1. **网格坐标与物理编号双射（L7–L12）**：
   - `grid_to_sid(x, y, ny) = x * ny + y + 1`（轨道面 $x \in [0, N_x-1]$，面内相位序号 $y \in [0, N_y-1]$，卫星编号从 `1` 到 $N_x N_y$）；
   - `sid_to_grid(sid, ny) = divmod(sid - 1, ny)`。
   - **实例**：在 48 星（`6×8`）星座中，中央轨道面 $x = 3$ 的 8 颗星即为 `S25–S32`，其左侧轨道面 $x = 2$ 为 `S17–S24`，右侧轨道面 $x = 4$ 为 `S33–S40`。
2. **Walker 极轨要素生成：`make_cylindrical_orbits(grid)`（L59–L73）**：
   - 轨道面 $x$ 的 RAAN（Right Ascension of the Ascending Node，升交点赤经）均匀分布：
     $$\Omega_x = \left(\Omega_0 + \frac{\text{raan\_span\_deg} \cdot x}{N_x}\right) \bmod 360^\circ$$
   - 卫星 $(x, y)$ 的初始轨道相位角（升交点角距）包含 Walker 相位因子 $F$（`phasing`）：
     $$u_{x,y}(0) = \left(u_0 + \frac{360^\circ \cdot y}{N_y} + \frac{360^\circ \cdot F \cdot x}{N_x N_y}\right) \bmod 360^\circ$$
   - 注意：`parse_constellation_grid()`（L36–L39）当 `seam=True` 时默认 `raan_span_deg = 180.0`，同时支持按场景显式覆盖（例如 SpaceMoE 论文 Walker `1056/33/13` 全球星座设为 `360.0`，而 48 星 `550 km` 区域星座设为 `90.0`，使相邻轨道面间隔 `15°` 且全周期零地球遮挡）。
3. **三维 ECI 位置与速度矢量闭式解：`state_vector(elements, t)`（L104–L125）**：
   - 物理常量（L93）：地球平均半径 $R_E = 6371.0\text{ km}$，地心引力常数 $\mu = 398600.4418\text{ km}^3/\text{s}^2$，真空光速 $c = 299792.458\text{ km/s}$。
   - 给定高度 $H$、倾角 $i$、升交点赤经 $\Omega$、初相 $u_0$，轨道半径 $r = R_E + H$，圆轨道角速度 $\omega = \sqrt{\mu / r^3}$，时刻 $t$ 的瞬时幅角 $u(t) = u_0 + \omega t$。
   - 先在轨道平面坐标系求位置 $(r\cos u, r\sin u)$ 与速度 $(-r\omega\sin u, r\omega\cos u)$，再乘以旋转矩阵 $R_z(\Omega) R_x(i)$ 投影至三维 ECI 坐标系得到 `pos = (X, Y, Z)`（km）和 `vel = (Vx, Vy, Vz)`（km/s）。
4. **外部 TLE 速度支持：`tle_states()`（L156–L183）**：
   - 使用 `sgp4.api.Satrec` 直接返回 SGP4 传播出的 `(xyz, vxyz)`，保证外部 TLE 输入同样支持激光 PAT 角速率过滤。

### 3.3 候选边构建、地球遮挡、角速率与空间天气过滤：[`satlab/simulation/topology.py`](../../satellite-inference-main/satlab/simulation/topology.py#L1-L162)

1. **圆柱网格候选边生成：`make_edges(cfg, n)`（L21–L56）**：
   - **同轨边（L33–L40）**：对每个轨道面 $x$、每颗星 $y$，连接 `(x, y)` 与 `(x, (y + 1) % ny)`，形成 $N_x$ 个闭合轨道环，共 $N_x N_y$ 条同轨边；
   - **邻轨边（L41–L48）**：对 $x \in [0, N_x - 2]$、每颗星 $y$，连接 `(x, y)` 与 `(x + 1, y)`，共 $(N_x - 1) N_y$ 条邻轨边；
   - **接缝判定（L49–L56）**：仅当 `seam == False` 且 $N_x \ge 3$ 时，才把首面 $x = 0$ 与末面 $x = N_x - 1$ 闭合连边；当 `seam == True`（默认）时跨缝不连边，总候选边数严格为 $2 N_x N_y - N_y$（48 星 `6×8`：`2×48 - 8 = 88` 条；1056 星 `33×32`：`2×1056 - 32 = 2080` 条）；
   - **连通性与地址池校验（L77–L86）**：深度优先搜索确认静态候选图全网连通，并验证边数不超过 `16384`（`10.250.0.0/16` 每条边占 `/30` 即 4 个 IP（Internet Protocol，网际协议）地址）。
2. **地球遮挡与星间弦长：`geometry(a, b)`（L88–L92）**：
   - 设两星位置向量为 $\mathbf{a}, \mathbf{b}$，向量差 $\boldsymbol{\delta} = \mathbf{b} - \mathbf{a}$；求线段 $\mathbf{a} + f\boldsymbol{\delta}$ ($f \in [0, 1]$) 上距地心最近点的参数 $f = \text{clip}(-\frac{\mathbf{a}\cdot\boldsymbol{\delta}}{\|\boldsymbol{\delta}\|^2}, 0, 1)$；
   - 返回 `(弦长 km, 最近点距地心 > 6371.0 km)`。
3. **三维视线角速率：`los_angular_rate(pos_a, vel_a, pos_b, vel_b)`（L95–L105）**：
   - 设相对位置 $\Delta\mathbf{r} = \mathbf{r}_b - \mathbf{r}_a$、相对速度 $\Delta\mathbf{v} = \mathbf{v}_b - \mathbf{v}_a$，则激光指向矢量旋转角速率为：
     $$\dot{\theta}_{a,b} = \frac{\|\Delta\mathbf{r} \times \Delta\mathbf{v}\|}{\|\Delta\mathbf{r}\|^2} \quad (\text{rad/s})$$
   - **重要物理现象**：同轨两星因角速度相同、相对位置沿轨道同步旋转，其 $\dot{\theta}$ 恒等于轨道角速度本身（$550\text{ km}$ 轨道恒为 `0.0628 deg/s`，显著低于 `0.10 deg/s` 门限，故同轨链路永不因 PAT 断链）；而邻轨两星在赤道附近间距宽、相对角速率低（`0.0303 deg/s`），飞越南北极区时两轨道面交汇、$\|\Delta\mathbf{r}\|$ 骤缩导致 $\dot{\theta}$ 急剧飙升至 `0.1304 deg/s` 突破阈值，自然触发高纬极区邻轨断链！
4. **空间天气确定性伯努利存活：`space_weather_alive(seed, t_s, a, b, survival_prob)`（L108–L117）**：
   - 将规范化无向键 `f"{seed}:{t_s}:{min(a,b)}:{max(a,b)}"` 送入 8 字节 `hashlib.blake2b` 哈希，除以 $2^{64}$ 映射到 $[0, 1)$ 均匀分布；小于 `survival_prob` 则链路存活；
   - **为何不用 `random.Random` 顺序抽样？** 如果用全局伪随机数流顺序抽样，一旦某条边因距离或 PAT 提前短路跳过，就会改变后续所有边的随机数序列；而基于 `(seed, t_s, u, v)` 的无状态哈希让每一条边在每一时刻的空间天气独立且绝对可复现。
5. **四重串联过滤与异构延时合成：`from_positions(cfg, positions)`（L120–L162）**：
   - 对每个时隙的每条候选边依次检查：`visible`（无地球遮挡）→ `km <= limit + hysteresis`（建链距离与断链回差，用 `retained` 集合记忆上一时隙状态）→ `los_angular_rate <= max_rate` → `space_weather_alive`；
   - 通过全部检查后，结合 `resolved_links` 计算单向传播时延：若该边配置了固定 `delay_ms` 则取固定值，否则取光速传播时延 `1000 * km / C_KM_S` 叠加 `extra_delay_ms`。

### 3.4 时间步进与多源路由分发：[`satlab/simulation/trace.py`](../../satellite-inference-main/satlab/simulation/trace.py#L1-L100)

- `snapshots(cfg, duration, step)`（L64–L91）根据 `max_los_angular_rate_*` 是否配置决定 `need_vel` 标志：
  - 若是内置圆轨道且 `need_vel=True`，调用 `state_vector(o, t)` 生成 `(t, coords, vels)` 三元组；否则仅调 `position(o, t)` 节省计算；
  - 若是外部 `orbit_source.kind == "positions"` 且 `need_vel=True`，调用 `_with_finite_diff_velocities()`（L42–L61）用中心差分（端点用前/后向差分）自动估算三维速度矢量；
  - 若是外部 `orbit_source.kind == "link_trace"`（如 STK 直接导出的链路通断与延时表），直接校验边合法性与时间戳递增后透传产出。
- `encode(row)`（L94–L95）：以 `sort_keys=True, separators=(",", ":"), allow_nan=False` 输出规范化 JSONL（JSON（JavaScript Object Notation，JavaScript 对象表示法）Lines，行分隔 JSON 格式）行，确保任何时刻的 SHA-256 哈希校验零歧义。

---

## 4. 实际运行效果与真实产物样例

1. **48 星区域极轨圆柱网格（`6×8`, $H=550\text{ km}, i=87.0^\circ$, `raan_span_deg=90.0°`, `PAT=0.10 deg/s`, $P^{\text{sw}}=0.95$）**：
   - 静态候选边精确 `88` 条（48 条同轨边 + 40 条邻轨边，接缝 `x=0` 与 `x=5` 之间 8 条跨缝边被剔除），全轨道周期零地球遮挡；
   - 同轨单跳弦长恒为 `5297.1 km`（弦中点高于地面 `+23.2 km`），对应单向光速传播时延 **`17.67 ms`**、视线角速率恒为 `0.0628 deg/s`；邻轨单跳随纬度在 **`991.9–2059.0 km`**（单向传播 **`3.31–6.87 ms`**，弦中点最低高出地面 `+473.0 km`）间动态变化，角速率分布在 `0.0303–0.1304 deg/s`；
   - 在 `180 s`（37 个快照）的真实归档 `20261215T092826Z-48s-edb85e62/topology-trace.jsonl` 中，纯 PAT 约束下活跃边数为 `80–82` 条（均值 `80.6` 条，48 条同轨边 100% 存活），叠加空间天气后有效边数在 **`70–80` 条**（均值 `76.8` 条）间动态波动；网关 `S29` 经桥接星 `S30` 至合并星 `S31` 的同轨两跳（`S29–S30`、`S30–S31`）在全部 `37/37` 个快照中保持连通。
2. **1056 星论文星座（`33×32, F=13`, $H=550\text{ km}, i=87^\circ$）**：
   - 静态候选边精确 `2080` 条；三维物理算出的邻轨 LoS 角速率区间为 **`0.0262–0.1509 deg/s`**，完美印证论文图 7(d) `[0.04, 0.16] deg/s` 扫描区间（同时发现并纠正了论文正文第 VII-A1 节将 `0.12 deg/s` 误写为 `0.12 rad/s` 的单位笔误）。

---

## 5. 常见疑问解答（FAQ）

1. **为什么 48 星示例采用 `6×8` 网格与 `raan_span_deg = 90°`，就能直接对齐原论文 `550 km` 高度且全程零地球遮挡？**
   在 $H = 550\text{ km}$ 高度下，两星不被地球遮挡的最大圆心夹角为 $2\arccos(6371 / 6921) = 45.99^\circ$。若采用早期的 `8×6`（每面仅 6 星），同轨相邻相位差 $60^\circ > 45.99^\circ$，弦线会穿过地球导致同轨全断（因此早期版本不得不把轨道抬高至 `1200 km`）；改为 **`6×8`（每面 8 星）** 后，同轨相位差降至 $45^\circ < 45.99^\circ$，弦中点距地面 `+23.2 km` 实现同轨全环无遮挡；同时令 6 个轨道面沿赤道 `90°` 区域排开（相邻面间隔 $15^\circ$），邻轨弦中点最低距地面 `+473.0 km`（同样零遮挡），且极区邻轨角速率恰为 `0.0303–0.1304 deg/s`，配合 `0.10 deg/s` 门限即可真实复现极区 PAT 断链。
2. **为什么在 `from_positions()` 里既能看到 `retained` 断链回差，又能看到空间天气随机断链？**
   `hysteresis_km` 用于避免卫星恰好在 `acquire_km` 边界来回抖动建/断链（继承自原 7 星/9 星项目）；空间天气和 PAT 角速率则是独立叠加在几何可视之后的物理门限——当 `space_weather_survival_prob` 未配置时，它们完全不生效，保证对既有 7 星/9 星实验 100% 向下兼容。
3. **如果以后导师要求把纯 Python 轨道换成 STK 导出的真实拓扑，本模块要改代码吗？**
   **一行代码都不用改**。只需在 `constellation.yaml` 中去掉 `constellation_grid`，改为配置 `orbit_source: {kind: "link_trace", path: "...", source: "STK"}`（或 `kind: "positions"` 配合 `frame` 与 `epoch_utc`），[`trace.py:L75-L81`](../../satellite-inference-main/satlab/simulation/trace.py#L75-L81) 就会自动接管快照流并无缝送入 SpaceMoE 规划器与 OpenSN 回放器。
