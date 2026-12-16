# 06 — 纯 Python 卫星拓扑生成与 STK（Systems Tool Kit，系统工具包）导出拓扑对比及对接方案

**文档生成日期**：2026-12-09 17时 ｜ **最后一次修改日期**：2026-12-09 17时

本文专门说明当前项目 `satellite-inference-main` 中卫星网络拓扑的真实生成与执行机制，系统对比**“纯 Python 解析拓扑生成”**与**“使用 STK（航天工业标准仿真分析软件）进行网络仿真并导出拓扑”**在物理保真度、系统分工和实验效率上的核心区别，并给出在当前项目中零核心代码改动直接导入 STK 拓扑的标准对接方案。

---

## 1. 当前项目卫星网络机制澄清：“算拓扑”与“跑网络”上下分层

在理解两者的关系前，需要先区分当前项目中卫星网络的**上半段（拓扑轨迹计算）**与**下半段（网络数据面执行）**：

1. **上半段：轨道与时变拓扑快照生成（默认由纯 Python 计算）**
   - 默认配置下，[`satlab/simulation/orbits.py`](../../satellite-inference-main/satlab/simulation/orbits.py) 使用纯 Python 标准库按**理想二体正圆轨道公式**计算每颗卫星在每个采样时刻的三维位置；[`satlab/simulation/topology.py`](../../satellite-inference-main/satlab/simulation/topology.py) 在候选星对上判断视线是否被正球体地球遮挡、星间直线距离是否小于建链门限，并按“距离 ÷ 光速”算出单向传播时延，每隔固定步长（如 5 秒）输出一帧快照，保存为 `topology-trace.jsonl`（基于 JSON（JavaScript Object Notation，JavaScript 对象表示法）按行组织的 JSONL（JSON Lines，行分隔 JSON 格式）轨迹文件）。
   - 此外，`orbits.py` 也内置了读取真实卫星 TLE（Two-Line Element，两行轨道根数）并调用 SGP4（Simplified General Perturbations 4，简化常规摄动模型 4）计算位置的入口。
2. **下半段：网络数据面传输（真实 Linux 内核网络仿真，而非纯 Python 假算数字）**
   - 当执行 `satctl up / run / replay` 运行真实容器实验时，[`satlab/simulation/opensn_controller.py`](../../satellite-inference-main/satlab/simulation/opensn_controller.py) 会按时间轴读取 `topology-trace.jsonl`，实时调用 Linux 内核 `tc`（Traffic Control，流量控制）中的 `netem`（Network Emulator，网络仿真器）与 `tbf`（Token Bucket Filter，令牌桶过滤器）修改各卫星容器虚拟网卡的传播延迟、带宽上限与链路通断（断链置 `DOWN`），并通过 `ip route` 刷新各容器内核 IP（Internet Protocol，网际协议）转发表。
   - 分布式推理进程之间发送的真实 TCP（Transmission Control Protocol，传输控制协议）张量报文会实实在在地经历上述链路延迟、带宽排队与断链多跳绕行，最终真实反映到 TTFT（Time To First Token，首 token 延迟）与 TPOT（Time Per Output Token，单 token 生成时延）上。

> **一句话总结**：STK 替代的是**上半段（如何更逼真地算出每一时刻哪两条星能连上、时延多少、带宽多少）**，产出的拓扑轨迹正好喂给本项目的**下半段（SpaceMoE 放置优化器 + OpenSN 真实容器推理平台）**消费。

---

## 2. 纯 Python 解析拓扑生成 vs. STK 仿真导出拓扑的五维对比

| 对比维度 | 当前项目纯 Python 拓扑生成（含 SpaceMoE 扩展） | 使用 STK 进行网络仿真并导出拓扑 |
| --- | --- | --- |
| **1. 轨道动力学精度** | 默认采用**理想二体正圆轨道 + 正球体地球**（无地球非球形引力 $J_2/J_4$ 摄动、无高层大气阻力、无日月第三体引力与太阳光压）；长时段下轨道面不会自然进动。 | 支持 **HPOP（High-Precision Orbit Propagator，高精度轨道预报器）**、$J_2/J_4$ 长期摄动、WGS84（World Geodetic System 1984，1984 世界大地坐标系）椭球地球及精确天文历元，在数小时至数天尺度或异轨相对漂移分析中高度贴近真实在轨卫星。 |
| **2. 激光建链与姿态/云台机构约束** | 采用**解析几何与标量阈值抽象**：球体地表遮挡（6371 km）+ 最大距离门限 + 两星 LoS（Line-of-Sight，视距）相对旋转角速率上限 $\dot{\theta}_{u,v}(n) \le \dot{\theta}_\delta$（用以表征激光 ISL（Inter-Satellite Link，星间链路）的 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）硬件跟踪极限）。 | 可建立**工程级三维姿态与激光通信终端云台（Gimbal）机构模型**：包括云台方位角/俯仰角机械转动视场限位（Field-of-Regard）、最大角速度与角加速度、**稠密大气层切线高度遮挡**（激光束不仅不能穿地表，还需避开 80–100 km 以下大气湍流与散射层）以及**日凌规避角（Sun Exclusion Angle）**（光学探测器不能直视太阳）。 |
| **3. 通信物理层与空间环境** | 链路速率通常取配置值，空间天气与辐射诱发的瞬时断链按 SpaceMoE 论文第 II-B 节抽象为独立同分布的伯努利存活概率 $P^{\text{sw}}$（**与 SpaceMoE 原论文数学假设 100% 严格一致**）。 | 配合通信与激光模块可计算**完整物理层链路预算（Link Budget）**：发射激光功率、光学天线增益、指向抖动损耗、多普勒频移、目标 BER（Bit Error Rate，误码率）门限下的动态可达传输速率，以及 SAA（South Atlantic Anomaly，南大西洋地磁异常区）等真实地理空间辐射带分布。 |
| **4. 批量参数扫描效率与可复现性** | **极高**：开源免商业许可证，在 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）命令行下无图形界面秒级生成；适合做论文图 7 的大规模受控变量扫描（如横扫 8 组轨道高度、4 种星座规模至 2080 星、10 组角速率阈值），且输出具备严格的 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）指纹一致性。 | **较重**：Windows 平台大型商业软件（需授权），计算百星至千星全对全激光链路预算较耗时；批量改参数需编写 COM（Component Object Model，组件对象模型）自动化脚本，更适合精调并导出若干组高可信度的代表性真实星座基准场景。 |
| **5. 在完整实验链路中的角色定位** | 既可自产解析拓扑用于算法快速迭代与原论文对齐，也负责驱动下游模型切分与容器回放。 | **STK 只负责产出“轨道星历与时变物理链路拓扑表”**，本身不运行 MoE（Mixture of Experts，混合专家）大模型推理，也不运行 Linux 容器网络协议栈；因此必须“从 STK 导出拓扑”，再交给下游算法与网络回放平台使用。 |

---

## 3. 当前项目原生对接 STK 导出拓扑的两条标准路径

查看 [`satlab/simulation/trace.py`](../../satellite-inference-main/satlab/simulation/trace.py)（第 10–58 行）与 [`docs/113010-partitioning.md`](../../satellite-inference-main/docs/113010-partitioning.md)（第 11–33 行），当前项目在架构设计时**已经原生内置了 `orbit_source` 外部轨迹接口**，支持两种对接 STK 导出 CSV（Comma-Separated Values，逗号分隔值）报表的方式：

### 3.1 方式 A：导入 STK 高精度星历位置（`orbit_source.kind: "positions"`）

- **适用情形**：希望利用 STK 的 HPOP / $J_2$ 摄动传播获取高精度三维坐标，但仍使用项目内的建链参数（如扫描不同的角速率门限 $\dot{\theta}_\delta$ 或空间天气存活率 $P^{\text{sw}}$）。
- **数据格式**：从 STK 导出所有卫星在同一采样步长、同一地心惯性参考系（如 GCRF（Geocentric Celestial Reference Frame，地心天球参考系）/ J2000）及起始 UTC（Coordinated Universal Time，协调世界时）历元下的 `(x, y, z)` 坐标（单位：km），转换为每行一个时间槽的 `positions.jsonl`：
  ```json
  {"t_s": 0, "positions_km": [[6921.0, 0.0, 0.0], [6815.8, 1201.4, 32.1]]}
  {"t_s": 5, "positions_km": [[6919.7, 15.2, 381.0], [6810.1, 1214.9, 412.8]]}
  ```
- **场景 YAML（YAML Ain't Markup Language，YAML 配置标记语言）配置**：
  ```yaml
  orbit_source:
    kind: positions
    path: data/stk_positions.jsonl
    source: "STK 12 HPOP polar constellation export"
    epoch_utc: "2026-01-01T00:00:00Z"
    frame: GCRF
  ```

### 3.2 方式 B（最推荐、最契合导师方案）：直接导入 STK 时变链路拓扑（`orbit_source.kind: "link_trace"`）

- **适用情形**：在 STK 内直接完成星座建模、大气切线高度遮挡、激光终端云台视场/角速率约束以及物理层链路预算，由 STK 完整决定“每一时刻哪些星间链路连通、单向传播时延是多少、双向可用速率是多少”。
- **数据格式**：将 STK 导出的链路可见性（Access）与距离/速率报表转换为 `links.jsonl`，每行给出当前时刻 $t_s$（从 `0` 开始严格递增，覆盖整个实验窗口）全网所有处于连通状态的候选边、单向时延 `one_way_ms` 与单向速率 `rate_mbps_each_direction`（卫星 ID（Identifier，标识符）按 `1..N` 编号）：
  ```json
  {"t_s": 0, "links": [{"nodes": [1, 2], "one_way_ms": 4.53, "rate_mbps_each_direction": 1000.0}, {"nodes": [1, 33], "one_way_ms": 2.20, "rate_mbps_each_direction": 1000.0}]}
  {"t_s": 5, "links": [{"nodes": [1, 2], "one_way_ms": 4.53, "rate_mbps_each_direction": 1000.0}]}
  ```
- **场景 YAML 配置**：
  ```yaml
  topology: custom
  edges:               # 所有在窗口内可能出现过的候选星对并集 [[a, b, 初始时延微秒], ...]
    - [1, 2, 4530]
    - [1, 33, 2200]
  orbit_source:
    kind: link_trace
    path: data/stk_links.jsonl
    source: "STK 12 Optical ISL Access + Link Budget export"
  ```
- **零改动无缝兼容原理**：
  1. 配置 `kind: link_trace` 后，`trace.snapshots()` **完全跳过 Python 内部的圆轨道与建链判定逻辑**，直接逐帧吐出 STK 的真实拓扑；
  2. SpaceMoE 论文第 V-C 节专门指出，定理 1 将卫星运动与链路中断全部吸收进一般加权时变图上的期望最短路时延 $\bar{\tau}_{\ell, s} = \mathbb{E}_{\mathcal{G}}[D_{\phi_\ell^\star, s}(n) + D_{s, \phi_{\ell+1}^\star}(n)] + T_{\ell, s}^{\text{cmp}}$ 中——因此**我们的 SpaceMoE 规划求解器、千星离线评估器以及 OpenSN 真实容器动态回放器无需修改一行核心算法代码，即可直接在 STK 导出的高保真拓扑上运行和验收**！

---

## 4. 科研与工程结合路线建议（两步走策略）

结合 SpaceMoE 论文复现与导师对 STK 高保真仿真的要求，最优的推进策略不是“二选一”，而是**“先纯 Python 对齐论文基准与自动化消融，再接 STK 拓扑做高保真鲁棒性验证”**：

1. **阶段 A（算法开发、单元测试与原论文对齐）——使用纯 Python 解析拓扑**：
   - SpaceMoE 原论文本身并非基于 STK 数据，而是基于第 II 节的正圆极轨圆柱网格 + 角速率阈值公式 (2) + 伯努利存活概率公式 (3)。使用我们在 Phase 1 实现的纯 Python 拓扑生成器，可以 100% 对齐原论文数学设定，在数秒内跑完四维参数敏感性横扫与自动化回归单测。
2. **阶段 B（对接导师要求与实验拔高）——导入 STK 高保真导出拓扑**：
   - 当你在 Windows 侧使用 STK 建立真实极轨或 Walker 星座场景并导出 CSV 链路报表后，我们可在 `satellite-inference-main/tools/` 下提供一个轻量级转换工具 `convert_stk_to_link_trace.py`（自动完成 STK 卫星名称到 `1..N` 的映射、提取候选边并集 `edges`、按固定步长离散化生成 `stk_links.jsonl`）；
   - 随后直接调用同一套 `satctl plan / run / verify` 与 `eval_spacemoe_constellation.py`，即可获得一组极具说服力的交叉验证实验：**对比 SpaceMoE 在“论文理想解析圆轨道拓扑”与“STK 高保真摄动 + 激光云台物理约束拓扑”下的时延降低幅度与算法鲁棒性**。
