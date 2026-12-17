<!-- ppt-master-schema: design-spec/v1 -->
# spacemoe_group_meeting_20261218 - Design Spec

## I. Project Information

| Item | Value |
| --- | --- |
| Project Name | spacemoe_group_meeting_20261218 |
| Canvas Format | PPT 16:9 (1280×720) |
| Page Count | 12 |
| Primary Language | zh-CN |
| Target Audience | 课题组导师与同门研究生，熟悉大语言模型与计算机网络基础，关注论文算法复现的严谨性及单卡百星真实系统工程突破 |
| Communication Intent | 以平台演进总览切入，系统汇报 SpaceMoE 论文物理建模、两级放置算法与千星/百星复现效果，并阐释单张 8 GB 消费级显卡攻克容器显存内存瓶颈（路线 4 共享单 GPU 代理）与百星动态网络并发刷新瓶颈的工程方案及 8 数据集全四策略真机实测结果 |
| Desired Audience Outcome | 听众清晰把握从 7 星到 140 星的平台演进脉络，认同两级放置算法在真实容器 8 数据集上的三级消融收益，并信服路线 4 代理架构与并发刷新的高保真度、低代理开销与 100% 逐 token 数值一致性 |
| Core Message / Ask / Action | 依托零显存中继、路线 4 共享单 GPU 代理（内存降 4 倍、单次本地进程间通信开销占单 token 时延不足 3.5%）与并发动态网络刷新（提速 8.1 至 12.2 倍），我们在单张 8 GB 消费级显卡上跑通 120/140 星全层闭环真实容器推理，在论文 8 个标准基准数据集上实测验证 SpaceMoE 较随机放置取得 4.00–4.22 倍稳态单 token 时延加速与 5.36–6.63 倍首 token 延迟加速 |
| Delivery Context | 主要为 2026 年 12 月 18 日课题组会现场投影汇报（逻辑清晰、图表直观、关键信息突出而不堆砌文字）；次要为会后可供导师与组员翻阅核对核心指标与架构原理的汇报材料 |
| Artifact Afterlife | 作为本阶段科研进展归档与会前/会后继续修订的演示文稿底稿（封面信息暂空，便于汇报前自行补充） |
| Reading Mode | balanced |
| Content Strategy | 平衡重组（默认）；严格遵循已商定的 11 页结构与实测数据，删去模块一泛泛背景与环网 release 风暴细节，四维参数扫描简要带过，重点突出路线 4 GPU 调用机制对比与动态网络串行改并行优化 |
| Design Style | 学术极简栅格（swiss-minimal + data-journalism，深空学术蓝） |
| AI Image Acquisition Path | not applicable |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — final Stage-2 proactive policy |
| Custom Animations | disabled — final Stage-2 proactive policy |
| Narration Audio | disabled — final Stage-2 proactive policy |
| Created Date | 2026-12-17 |

## II. Canvas Specification

| Property | Value |
| --- | --- |
| Format | PPT 16:9 |
| Dimensions | 1280 × 720 |
| viewBox | `0 0 1280 720` |
| Margins | 48 px left/right, 36 px top, 32 px bottom |
| Content Area | x = 48..1232 (1184 px), y = 36..688 (652 px) |

## III. Visual Theme

### Theme Style

- **Mode**: custom
- **Mode References**: pyramid
- **Mode Behavior**: 以 pyramid 作为唯一目录基底，按已商定的 11 页顺序推进：每页标题直接陈述核心结论或突破结果，紧接关键数据图表或架构对照作为证据支撑，模块间由上一阶段实测暴露的瓶颈自然引出下一阶段工程破局。
- **Visual style**: custom
- **Visual Style References**: swiss-minimal, data-journalism
- **Visual Style Behavior**: 由 swiss-minimal 主导严格模块栅格、精准列对齐、直角与极微圆角几何及充沛留白，由 data-journalism 负责多子图编排、发丝分隔线、语义数据着色与精简脚注；纯白画布零冗余装饰、无阴影无渐变，以图表、架构线框与对比字重承载视觉层级。
- **Theme**: 学术清爽浅色风——深空学术蓝与精密数据图排版；跨页母题为顶部发丝轨道刻度线、左上章节眉标与右下深空蓝页码索引，保持 11 页严谨连贯
- **Tone**: 克制、精确、学术可信、投影高对比度

### Color Scheme

| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #FFFFFF | 主画布纯白底色，保证投影最高清晰度 |
| Secondary background | #F4F7FA | 浅灰蓝信息托底区、表头与架构分区底色 |
| Primary | #0F2E5A | 深空学术蓝主色：页面主标题、核心节点、SpaceMoE 主系列 |
| Accent | #1D64C8 | 科技蓝强调色：核心高亮结论、关键连线、RandIntra-CG / 次主系列 |
| Secondary accent | #0D9488 | 学术青绿：正向优化指标、加速收益、路线 4 / concurrent 改善系列 |
| Body text | #1E293B | 深岩灰正文与数据主文字 |
| Secondary text | #52647A | 副标题、图注、坐标轴与来源脚注 |
| Divider | #D6DFE9 | 顶部发丝线、表格边框与区域分隔线 |
| Grid | #E8EEF5 | 图表淡网格线 |
| Warning | #D9483B | 瓶颈告警、5000 ms 步长红线、RandPlace 基线与极区高风险热点 |
| Amber | #D97706 | 中间对照档位（RandIntra / 页缓存与次级风险强调） |

## IV. Typography System

### Font Plan

| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | Clean modern grotesque sans | Microsoft YaHei | Arial | sans-serif |
| Body | Clean modern grotesque sans | Microsoft YaHei | Arial | sans-serif |
| Data | Crisp tabular lining figures for charts & tables | Arial | Arial | sans-serif |
| Display | High-contrast hero numerals & cover display | Microsoft YaHei | Arial | sans-serif |

- **Role rationale**: `Data` uses `Arial` for clean lining numerals and axis precision across 9 data charts; `Display` keeps `Microsoft YaHei` bold alignment for cover headline and hero speedup figures.
- **Title stack**: Microsoft YaHei, Arial, sans-serif
- **Body stack**: Microsoft YaHei, Arial, sans-serif
- **Data stack**: Arial, Microsoft YaHei, sans-serif
- **Display stack**: Microsoft YaHei, Arial, sans-serif

### Font Size Hierarchy

| Purpose | Anchor Size (px) |
| --- | ---: |
| Cover Title | 52 |
| Hero Number | 42 |
| Title | 38 |
| Subtitle | 30 |
| Lead | 24 |
| Body | 22 |
| Annotation | 18 |
| Chart Label | 14 |
| Footnote | 14 |

## V. Layout Principles

### Deck-wide Direction

- **Hierarchy direction**: 自上而下（眉标 + 结论式主标题 → 核心图表或机制对比主体 → 底部精简结论条与来源页码）；左右对照页遵循“左机理/改前 → 右实测/改后”阅读流
- **Composition tendency**: 瑞士栅格主导的非对称两栏与图为主体（65%–70% 视觉区 + 30%–35% 结构要点），每页围绕 1 组核心图/表展开，零装饰性卡片堆砌
- **Cross-page continuity**: 顶部发丝规则线与模块编号眉标（01–06）、右下角页码（02/11–11/11）以及统一四策略配色映射（SpaceMoE 深空蓝 / RandIntra-CG 科技蓝 / RandIntra 琥珀橙 / RandPlace 告警红）贯穿全套实验页
- **Spacing posture**: 随页面节奏切换（P01/P11 `anchor` 大留白，P02/P10 `breathing` 舒朗，P03–P09 `dense` 紧凑清晰栅格）
- **Spacing anchors**: page margin 48 px, block gap 20 px, column gutter 24 px, corner radius 4 px, body leading 1.4

## VI. Icon Usage Specification

- **Primary bundled library**: tabler-outline
- **Stroke Width**: 2

| Icon Path | Suitable Scenarios |
| --- | --- |
| `tabler-outline/satellite` | 卫星节点、星座演进与极轨网格 |
| `tabler-outline/cpu` | 计算单元、GPU 算子与硬件配置 |
| `tabler-outline/server` | 宿主机共享单 GPU 服务与容器宿主机 |
| `tabler-outline/network` | OpenSN 虚拟星间网络与多跳转发 |
| `tabler-outline/bolt` | 并发加速、性能突破与核心加速比 |
| `tabler-outline/route` | 路由转发表 FIB 与星间路径 |
| `tabler-outline/refresh` | 动态网络拓扑周期刷新 |
| `tabler-outline/chart-bar` | 实验统计与消融对照 |
| `tabler-outline/shield-check` | 逐 token 精确等价与闭环审计 |
| `tabler-outline/alert-triangle` | 内存冲顶、刷新超步长与极区断链告警 |
| `tabler-outline/stack` | 多层拆分与架构分层 |
| `tabler-outline/target` | 核心研究目标与指标对齐 |

## VII. Visualization Reference List

| Page | Family | Template | Usage |
| --- | --- | --- | --- |
| P03 | table | feature_matrix | Compare enabled optimization mechanisms across the four ablation strategies |
| P04 | chart | line_chart | Compare four placement strategies across four space-network sweep dimensions on 1056 satellites |
| P05 | chart | stacked_bar_chart | Decompose host RAM growth and container memory bottlenecks under independent GPU containers |
| P06 | chart | horizontal_bar_chart | Contrast host RAM reduction and single-token latency decomposition under Route 4 shared GPU proxy |
| P07 | chart | grouped_bar_chart | Contrast serial vs concurrent dynamic refresh latency and TTFT/TPOT improvements |
| P08 | chart | grouped_bar_chart | Compare measured pure-network latency of split layers against DP theory on 48 satellites |
| P09 | chart | grouped_bar_chart | Compare four placement strategies on TPOT and Prefill TTFT across 120/140-satellite full-layer split |
| P10 | chart | column_chart | Show per-layer hot Decode latency L1–L10 on 140 satellites highlighting polar L7/L8 peaks |

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## IX. Content Outline

### Part 1: 封面与演进总览

#### Slide 01 - 封面

- **Audience move**: 听众进入组会汇报 → 简洁明了地锁定本次汇报主题与主要工作范围
- **Relationships**: 主标题（核心研究主题）与副标题（三大工作范围）为主从关系；封面保持极简居中留白，不堆砌指标卡片或装饰图形，个人信息留空
- **Composition**: 纯白画布极简居中排布：顶部发丝规则线 + 短居中强调线 + 居中大标题 + 平实学术副标题 + 英文缩写全称注记；汇报人/单位/日期区域留空
- **Cover impact**: 极简居中留白的学术组会封面，平实呈现本次工作主题
- **Title**: 动态卫星网络下的 SpaceMoE 协同推理
- **Core message**: 围绕动态卫星网络下的 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）协同推理，汇报论文算法复现、百星容器部署优化与真机评测
- **Content**:
  - 主标题：动态卫星网络下的 SpaceMoE 协同推理（居中）
  - 副标题：论文算法复现 · 百星容器部署优化与真机评测
  - 缩写注记：SpaceMoE：Space Mixture-of-Experts（面向空间网络的分布式混合专家）
  - 封面汇报人/单位/日期区域：严格留空（用户明确要求“封面信息先空着”）

#### Slide 02 - 平台演进与近期工作总览

- **Audience move**: 知道主题但缺乏演进坐标 → 快速建立从 7 星稠密基线演进至 140 星全层闭环的四阶段全局地图，明确本次汇报“算法复现 + 系统攻坚”双主线
- **Relationships**: 四个阶段按时间与规模呈严格顺序递进（order：阶段一 9 星单层 MoE → 阶段二资源异构 → 阶段三 48 星/千星 SpaceMoE → 阶段四 120/140 星全层闭环）；前两阶段为简述铺垫，后两阶段为本次核心对比焦点
- **Composition**: 顶部断言式标题 + 中部宽幅横向四阶段演进路线图（含规模曲线 `7 → 9 → 48 → 140` 星与每阶段 2 条精炼标签）+ 底部“算法复现 × 系统突破”双主线导航条
- **Title**: 从 7 星稠密流水线演进至 140 星全层闭环真机验证平台
- **Core message**: 围绕动态卫星网络仿真平台 OpenSN（Open Satellite Network，开放卫星网络），逐步跨越规模与架构四道台阶，实现论文算法复现与单卡百星工程突破双闭环
- **Content**:
  - 起点基线：`7 星` 稠密流水线（Qwen3-0.6B）
  - 阶段一（11-30～12-03，简述）：`9 星` 3×3 网格单层 MoE（Mixture of Experts，混合专家）EP（Expert Parallelism，专家并行），打通 `gateway/expert/join` 协议与逐 token 100% 等价
  - 阶段二（12-08，简述）：逐星 CPU（Central Processing Unit，中央处理器）/ RAM（Random Access Memory，随机存取存储器）与逐链路带宽/延时异构及闭环核验
  - 阶段三（12-09～12-15，核心）：复现 SpaceMoE 空间物理层与双层放置求解器，完成 `1056 星` 离线扫描与 `48 星` 零显存中继单拆分层真机验证
  - 阶段四（12-16～12-17，核心）：`48 星` 连续两层拆分 + 动态刷新并发提速（`8.1×–12.2×`）+ 路线 4 共享单 GPU 代理解锁 `120 / 140 星` 全层闭环，完成论文 8 数据集全四策略真机收官

### Part 2: 算法复现与千星离线验证

#### Slide 03 - SpaceMoE 空间物理建模与双层放置算法

- **Audience move**: 了解工作总览但还不清楚论文算法细节与四个对比策略的含义 → 清晰看懂三维空间链路约束、两级解耦放置机制及四策略消融对照关系
- **Relationships**: 物理约束（地球遮挡/PAT 角速率/空间天气）约束动态拓扑 → 支撑层间环形子网与中心网关放置（parent）→ 再收敛至层内定理 1 热门专家反序配对（order）；右侧四策略呈逐级剥离对照（contrast）
- **Composition**: 左大右小非对称两栏——左侧上方为三维空间链路约束三要点（含角速率单位纠偏注记），左侧下方为极轨圆柱网格两级放置矢量原理图；右侧为四策略消融特征矩阵表
- **Title**: 复现三维空间链路物理层、两级解耦放置算法与四策略消融口径
- **Core message**: 通过“层间环形子网中心网关 + 层内定理 1 热门专家反序配对”两级解耦优化，显著压缩动态星间多跳同步等待时延
- **Content**:
  - 空间物理层：极轨 LEO（Low Earth Orbit，低地球轨道）圆柱网格（含反向接缝，上限扩至 `8192` 星），联合过滤地球遮挡/距门、激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率门限与确定性空间天气断链；实算三维轨道速度核实论文正文 `0.12 rad/s` 系笔误，真实量级为 `deg/s`（`0.026–0.151 deg/s`）
  - 层间放置：沿轨道方向均匀划分环形子网并选定中心网关 CG（Central Gateway，中心网关），主干沿低抖动同轨链路推进
  - 层内放置（定理 1）：经 PPSWOR（Probability-Proportional-to-Size Sampling Without Replacement，不放回按规模比例抽样）权重反演与 `O(IK)` DP（Dynamic Programming，动态规划）评估期望同步等待时延，将热门专家按激活概率降序反序配对至近邻低时延星
  - 四策略消融矩阵：`SpaceMoE`（全开）vs `RandIntra-CG`（去定理 1）vs `RandIntra`（再去中心网关）vs `RandPlace`（再去子网局部性）
- **Visualization**: `ablation-matrix`（table/feature_matrix：4 策略 × 3 机制开关矩阵）+ 极轨圆柱网格两级放置原理示意图（未命名定性矢量图）
- **Native-ready**: `ablation-matrix=yes`

#### Slide 04 - 千星级离线复现与四维参数扫描（简要带过）

- **Audience move**: 理解算法原理但待确认其在大规模星座与多变空间环境下的复现精度 → 通过千星基准数与 2×2 四维趋势图快速建立算法复现准确且规模越大优势越强的信心
- **Relationships**: 顶部 1056 星基准结论总领下方 4 组并列单变量扫描曲线（membership：高度 / 规模 / 天气 / 角速率），每张子图均呈四策略严格单调对照（contrast）
- **Composition**: 顶部精炼结论指标带（3 枚关键数字）+ 下方整齐 2×2 四子图折线图网格（共享统一顶部图例，紧凑标注 `5.07×` / `5.41×` 等关键倍率）
- **Title**: 千星离线复现吻合论文规律：1056 星提速 3.65×，2080 星达 5.41×
- **Core message**: 在原论文同口径 `1056` 星（`33×32`，`550 km`，32 层 8 专家 Top-2）配置下，四维空间参数扫描全部呈现严格单调序，DP 代理与蒙特卡洛真值误差仅 `1.4%`
- **Content**:
  - 200 时隙主对照：`SpaceMoE` 单 token 时延 `1.642 s`（较 `RandPlace` `5.995 s` 加速 `3.65×`，较 `RandIntra-CG` `4.067 s` 加速 `2.48×`），DP 理论 `1.619 s`（误差 `1.4%`）
  - 轨道高度扫描（`550–12000 km`）：传播时延放大后加速比从 `3.66×` 增至 `5.07×`（`2.645` vs `13.415 s`）
  - 星座规模扫描（`288–2080` 星）：`2080` 星时随机放置恶化至 `7.229 s`，`SpaceMoE` 反而降至 `1.337 s`（加速 **`5.41×`**）
  - 空间天气（`75%–100%`）与 LoS 角速率（`0.04–0.16 deg/s`）：非退化区全线单调占优（`0.04 deg/s` 邻轨全断退化至统一惩罚上界 `8.781 s`）
- **Visualization**: `sweep-altitude`（chart/line_chart：轨道高度 4 策略曲线）、`sweep-scale`（chart/line_chart：星座规模 4 策略曲线）、`sweep-weather`（chart/line_chart：空间天气 4 策略曲线）、`sweep-los`（chart/line_chart：LoS 角速率 4 策略曲线）
- **Native-ready**: `sweep-altitude=yes; sweep-scale=yes; sweep-weather=yes; sweep-los=yes`

### Part 3: 系统架构演进与百星工程攻坚

#### Slide 05 - 迈向百星全层拆分的资源瓶颈

- **Audience move**: 认同千星离线算法收益，疑惑为何不能直接拉起百星独立容器跑真机 → 看清独立 PyTorch 容器的进程级固定显存底座与私有内存膨胀机理，自然期待路线 4 破局
- **Relationships**: 左侧先交代 48 星双层拆分的两项基础升级（零显存 `relay` + 链式 `gateway_join`）→ 右侧实测堆叠图揭示独立容器显存/内存随活跃星数线性失控的瓶颈（contrast & cause）
- **Composition**: 左文（基础升级 + 显存/内存占用机理两段剖析）右图（实测 WSL 活跃内存与页缓存逼近 30.9 GB 宿主红线堆叠柱图 + 显存底座公式注释）
- **Title**: 独立容器进程级固定底座触顶 30.9 GB 宿主内存，阻断百星全层拆分
- **Core message**: 48 星连续两层拆分虽引入零显存中继与链式 `gateway_join`，但独立 PyTorch 进程的固定显存底座与私有内存随活跃星数线性膨胀，无法承载全层拆分所需的 60–90 颗活跃星
- **Content**:
  - 48 星基础升级：新增零 VRAM（Video Random Access Memory，显存）`relay` 纯中继容器（跳过 GPU 挂载，单星仅 `6–8 MiB`）与链式 `gateway_join` 角色（打通连续多层与全层闭环），按 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 实测标定角色化内存限额
  - 显存瓶颈机理：CUDA（Compute Unified Device Architecture，统一计算设备架构）按进程隔离上下文、cuBLAS 工作区与 PyTorch 缓存池，单活跃进程固定底座约 `350–450 MiB`（`TinyMixtral` 8 星总权重仅 `1.34 GiB`，底座却占 `~3.6 GiB`）；60–90 活跃星仅空壳底座即需 `20–40 GiB` 显存
  - 内存冲顶实测：单 PyTorch 容器私有堆与运行库峰值达 `800–1450 MiB`；48 星 `TinyMoE` 仅 20 活跃星，WSL 活跃 RAM 达 `18.12 GiB` + 页缓存 `~5.4 GiB` + Windows 系统 `~7 GB`，宿主机逼近 **`30 / 30.9 GB`** 极限
- **Visualization**: `container-memory-chart`（chart/stacked_bar_chart：8 活跃星 / 12 活跃星 / 20 活跃星下的宿主机内存拆解对比，配 `30.9 GB` 宿主机上限标线）
- **Native-ready**: `container-memory-chart=yes`

#### Slide 06 - 工程突破一：路线 4 共享单 GPU 代理架构与调用机制对比

- **Audience move**: 看到独立容器内存显存双撞墙，最关心“单进程共享 GPU 怎么保证真实星间网络不作弊、保真度如何” → 一眼看懂改前/改后 GPU 调用机制差异，并被“内存降 4×、IPC 仅 < 3.5%”硬数据说服
- **Relationships**: 左侧上下分栏直接对照修改前 `container_gpu` 与修改后 `shared_gpu_proxy` 调用链路（contrast）；右侧上下双图定量印证内存降维与三笔账高保真（evidence）
- **Composition**: 左宽（60%：修改前 vs 修改后容器调用 GPU 机制对比架构图 + 新星座参数条）右窄（40%：上为 4× 内存对比横向柱图，下为单 token 时延三笔账堆叠条形图）
- **Title**: 路线 4 共享单 GPU 代理：内存降 4×、代理开销 < 3.5%，解锁 140 星全层闭环
- **Core message**: 将 `N` 份独立 PyTorch/CUDA 进程收敛为宿主机唯一共享计算服务（严格“只算不转发”），容器仅跑纯 Python 标准库代理，所有激活张量 100% 经 OpenSN 真实容器网络多跳传输
- **Content**:
  - 改前（`container_gpu`）：每活跃容器挂载 `/dev/dxg` 直调 CUDA，多进程分时竞争且线性复制底座（单容器 `800–1450 MiB` RAM）
  - 改后（`shared_gpu_proxy`）：容器彻底移除 `/dev/dxg` 与 PyTorch/NumPy，仅跑纯标准库代理（`14.8–28.5 MiB`，缩 **`50×`**）；宿主机单进程加载 1 份底座与权重，按星编号隔离模块与 KV（Key-Value，键值）缓存，多线程配独立 CUDA Stream 经本地 UDS（Unix Domain Socket，Unix 域套接字）二进制 RPC（Remote Procedure Call，远程过程调用）提供算力，算完原路退回容器经 OpenSN 真实多跳网络发送
  - 新星座（每层 2 槽位、全周期零地球遮挡）：`5×24=120` 星（`TinyMixtral` 全 12 层，60 活跃 + 60 中继）与 `7×20=140` 星（`TinyMoE` 全 10 层，90 活跃 + 50 中继）
  - 量化收益：140 星 WSL 总内存降至 **`4.58 GiB`**（降 **`4×`**，峰值显存 `1.87–3.62 GiB`）；单次 IPC（Inter-Process Communication，进程间通信）中位仅 `0.36 ms`，单 token 三笔账为 IPC `2.9%–3.3%` + GPU 计算 `5.7%–7.6%` + **真实星间多跳网络 `89.5%–91.0%`**
- **Visualization**: `ram-comparison-chart`（chart/horizontal_bar_chart：48 星独立容器 18.12 GiB vs 120 星路线 4 4.11 GiB vs 140 星路线 4 4.58 GiB）、`latency-breakdown-chart`（chart/horizontal_bar_chart：120/140 星单 token 三笔账占比堆叠横条）+ 改前/改后 GPU 调用机制矢量对比图
- **Native-ready**: `ram-comparison-chart=yes; latency-breakdown-chart=yes`

#### Slide 07 - 工程突破二：动态网络刷新串行改并行

- **Audience move**: 知道路线 4 解决了内存瓶颈，接着看到 140 星压测时暴露的新控制面瓶颈 → 清晰掌握“异步批量改边 + O(1) 全局核验 + nsenter 绕过 Docker”四步机制及其 `8.1×–12.2×` 实测提速
- **Relationships**: 左侧呈现从压测熔断现象到四步并发改造的因果与对照（cause & contrast）；右侧上下双图先证控制面刷新耗时压回 `5000 ms` 安全区，再证业务侧 TPOT/TTFT 显著改善（order）
- **Composition**: 左栏（45%：140 星串行爆表问题 + 四项串行改并行机制精炼对照块）右栏（55%：上为 48/120/140 星刷新耗时 `serial` vs `concurrent` 分组柱图配 `5000 ms` 红线，下为 TTFT/TPOT 改善对照柱图）
- **Title**: 动态网络刷新并发化提速 8.1×–12.2×，消除百星路由黑洞与时延失真
- **Core message**: 通过 SDK 异步批量改边、`O(1)` 全局内核校验与 `nsenter` 绕过 Docker 守护进程直装路由，将 140 星单次刷新从最高 `5498.7 ms`（超 5 s 步长）压至 `234–267 ms`
- **Content**:
  - 压测熔断现象：140 星 `serial` 刷新均值 `3269.8 ms`、最大 **`5498.7 ms`**（超 `5000 ms` 轨道步长），造成“链—路瞬态失配黑洞”，稳态 TPOT（Time Per Output Token，单 token 生成时延）虚高至 `919.7 ms`
  - 串行改并行四项核心优化（可切换 `network_apply_mode: concurrent`）：① 缓存拓扑清单省去重复查询；② SDK（Software Development Kit，软件开发工具包）`put_link_parameter_async` 一次性并发提交改边；③ 宿主机全局仅执行 `1 次 ip + 1 次 tc`（Traffic Control，流量控制）内存哈希批量核验，替代 `O(3|E|)` 上千次逐边子进程（140 星改边 `~2424 → 74–85 ms`，快近 `30×`）；④ 缓存容器主 PID（Process Identifier，进程标识符）并用 16 线程 `nsenter -t <pid> -n ip -batch -` 直入网络命名空间装 FIB（Forwarding Information Base，转发表），绕开 Docker 守护进程（`~846 → 160–182 ms`）
  - 端到端收益：48/120/140 星刷新提速 **`8.1×–12.2×`**；消除 120/140 星 **`43.7%–60.2%`** TPOT 失真，并反哺 48 星活跃 Prefill TTFT（Time To First Token，首 token 延迟）直降 **`32.3%–33.6%`**
- **Visualization**: `refresh-latency-chart`（chart/grouped_bar_chart：48/120/140 星 `serial` vs `concurrent` 单次刷新均值对比 + `5000 ms` 步长警示标注）、`perf-gain-chart`（chart/grouped_bar_chart：48 星 TTFT 降幅与 120/140 星 TPOT 失真消除对照）
- **Native-ready**: `refresh-latency-chart=yes; perf-gain-chart=yes`

### Part 4: 真机 8 数据集收官验证与总结

#### Slide 08 - 真机评测规范 & 任务一（48 星连续两层拆分）理论对齐验证

- **Audience move**: 系统瓶颈已清零，准备审视真机实验数据 → 先认可防泄漏 8 数据集评测规范的严谨性，再通过 48 星纯拆分层“实测 vs DP 理论误差 < 10%”确认平台高保真对齐
- **Relationships**: 顶部评测规范约束下方全部真机实验（parent）；主图表并列对比双模型 × 四策略的“实测纯网络”与“DP 理论”（contrast），验证二者高度重合
- **Composition**: 顶部紧凑三栏评测规范信息带 + 中下部主宽幅分组柱状图（70% 宽：双模型四策略实测纯网络 vs DP 理论）+ 右侧 3 条核心量化结论卡（30% 宽）
- **Title**: 论文 8 数据集防泄漏评测：48 星纯拆分层实测与 DP 理论误差 < 10%
- **Core message**: 剥离前后未拆分层后，48 星独立容器连续两层拆分的热态 Decode 纯网络占比达 `89.4%–97.2%`，实测与 DP 理论高度吻合，四策略严格单调且纯网络加速 `2.41×–2.43×`
- **Content**:
  - 统一评测规范：单张 8 GB 显卡（WSL 2 `24 GiB` RAM）；双 Top-2 模型（`TinyMixtral` 12 层 4 专家、`TinyMoE` 10 层 8 专家）；论文 8 个标准英文推理与问答数据集严格防泄漏切分（`128` 条训练集校准激活概率，互不相交 `64` 条测试/验证集 + `1` 条预热在线评测，开启轨道循环回放）
  - `TinyMixtral`（48 星 L8–L9，12 活跃）：纯拆分两层纯网络均值 vs DP 理论——`spacemoe 99.7 vs 94.6 (+5.4%)`、`rand_intra_cg 160.4 vs 149.7`、`rand_intra 193.8 vs 179.2`、`rand_place 240.2 vs 219.3`（实测纯网络加速 **`2.41×`**，DP `2.32×`；全模型 TPOT `1.73×`）
  - `TinyMoE`（48 星 L5–L6，20 活跃）：`spacemoe 100.0 vs 100.2 (-0.13%)`、`rand_intra_cg 140.9 vs 130.3`、`rand_intra 198.9 vs 183.2`、`rand_place 243.2 vs 241.9 (+0.51%)`（实测纯网络加速 **`2.43×`**，DP `2.42×`；全模型 TPOT `1.76×`）
- **Visualization**: `split-layer-validation-chart`（chart/grouped_bar_chart：双模型 × 四策略共 8 组纯拆分层实测纯网络 vs DP 理论柱状对比）
- **Native-ready**: `split-layer-validation-chart=yes`

#### Slide 09 - 任务二（120/140 星全层闭环拆分）核心结果与消融拆解

- **Audience move**: 确认 48 星部分拆分理论对齐后，迎来全层闭环拆分的最终大考 → 直观感受 SpaceMoE 在 120/140 星全层拆分下爆发的 `4.00×–4.22×` TPOT 与 `5.36×–6.63×` TTFT 加速，并看清三级消融各自的定量贡献
- **Relationships**: 上方左右双主图并行呈现 TPOT 与 Prefill TTFT 的四策略严格单调阶梯（contrast）；下方三步递进归因条将总加速定量拆解为三级优化贡献（order & part-to-whole）
- **Composition**: 中上部对称双栏核心分组柱状图（左：120/140 星稳态 TPOT + 三级阶梯倍率标注；右：120/140 星活跃 Prefill TTFT + 加速标注）+ 底部三栏三级消融定量归因带
- **Title**: 120/140 星全层拆分实测：TPOT 加速 4.00×–4.22×，TTFT 加速 5.36×–6.63×
- **Core message**: 全层闭环拆分彻底放大 SpaceMoE 两级放置优势，双模型四策略在论文 8 数据集上全部严格单调，实测加速比与 DP 理论高度一致
- **Content**:
  - `TinyMixtral 120 星`（全 12 层，60 活跃）：稳态 TPOT `386.1 / 533.5 / 657.3 / 1629.5 ms`（较 `rand_place` 加速 **`4.22×`**，DP 理论 `4.50×`）；活跃 Prefill TTFT `2839 / 4208 / 5738 / 18825 ms`（加速 **`6.63×`**）
  - `TinyMoE 140 星`（全 10 层，90 活跃）：稳态 TPOT `376.2 / 563.0 / 702.3 / 1506.5 ms`（加速 **`4.00×`**，DP 理论 `3.77×`）；活跃 Prefill TTFT `1662 / 3151 / 3817 / 8918 ms`（加速 **`5.36×`**）
  - 三级消融定量拆解：① 层内定理 1 热门专家反序配对（`spacemoe` vs `rand_intra_cg`）贡献 **`1.38×–1.50×`** TPOT 加速；② 子网中心网关选址（`rand_intra_cg` vs `rand_intra`）累计推进至 **`1.70×–1.87×`**；③ 层间环形子网局部性（`rand_intra` vs `rand_place`）在全层闭环下起决定性作用，将总加速跃升至 **`4.00×–4.22×`**
- **Visualization**: `fullsplit-tpot-chart`（chart/grouped_bar_chart：120/140 星四策略稳态 TPOT 对比）、`fullsplit-ttft-chart`（chart/grouped_bar_chart：120/140 星四策略活跃 Prefill TTFT 对比）
- **Native-ready**: `fullsplit-tpot-chart=yes; fullsplit-ttft-chart=yes`

#### Slide 10 - 极区物理现象溯源与全套一致性审计

- **Audience move**: 看完总体大结果后，检验平台是否真正还原了空间物理特性且数据经得起最严苛审计 → 通过极区 L7/L8 断链长尾与离线预测精准吻合 + 22 组 100% 逐 token 精确等价，彻底夯实平台可信度
- **Relationships**: 左侧逐层柱图对比 L1–L10 中极区 L7/L8 热点与常规层的显著差异（contrast），并关联实测 2 例瞬态长尾的物理归因；右侧 3 枚独立审计指标卡并列证明正确性、兼容性与长跑稳定性（membership）
- **Composition**: 左宽（62%：140 星 L1–L10 逐层 DP 理论与实测 `ack_wait` 柱图，告警色高亮极区 L7/L8 + 物理溯源注记框）右窄（38%：纵向 3 枚大数字审计 KPI 卡）
- **Title**: 真实还原极区动态断链物理特征，22 组真机归档 100% 逐 token 精确等价
- **Core message**: 140 星实测捕获的极区长尾事件与离线 DP 热点预测完全吻合，且全套实验通过严格数值等价、历史回归与 40 分钟长跑稳定性审计
- **Content**:
  - 极区物理溯源（`TinyMoE 140 星` L1–L10）：离线 DP 表标出 L7（`39.3 ms`）与 L8（`43.6 ms`）显著高于其余 8 层（`25.9–30.3 ms`）；实测 64 条评测请求中仅 2 条恰在 L7/L8 遇高纬 PAT 失锁叠加空间天气随机断链触发 `7.4–8.6 s` 等待，随后由 TCP（Transmission Control Protocol，传输控制协议）指数退避在下一 `5 s` 快照自动恢复、零错误
  - 审计指标卡 ①：`22 / 22` 组本轮真实容器归档全部通过 `./satctl verify` 与 **`65 / 65`（100%）逐 token 精确等价校验**
  - 审计指标卡 ②：`26 / 26` 组历史归档（7 星稠密 / 9 星 MoE / 48 星单层）离线核验回归零破坏
  - 审计指标卡 ③：`40 min / 477 次刷新`（120 星 `rand_place` 覆盖 13 个轨道周期）：WSL 内存恒定 `4.14 GiB`、刷新均值 `184.6 ms`、全程零漂移
- **Visualization**: `per-layer-decode-chart`（chart/column_chart：140 星 L1–L10 逐层 DP 理论与实测 `ack_wait` 柱状图，高亮 L7/L8 极区峰值）
- **Native-ready**: `per-layer-decode-chart=yes`

#### Slide 11 - 核心工作总结

- **Audience move**: 听完完整技术与实验脉络 → 清晰带走“算法复现完备、单卡系统突破、平台严谨可信”三大核心收获
- **Relationships**: 三大成果维度呈平等三支柱结构（membership：算法复现 / 系统突破 / 可信底座），每柱以 1 组核心量化数字锚定结论
- **Composition**: 瑞士三栏平衡结语页：顶部总括断言标题 + 中部三张舒朗留白的垂直支柱面板（图标 + 大号锚定数字 + 3 条极简要点）+ 底部核心收束金句条
- **Closing impact**: 绑定收束——以单张 8 GB 消费级显卡完成从千星离线到 140 星全层闭环真机的 SpaceMoE 完整复现与工程突破，沉淀出 100% 数值可验的高保真卫星协同推理底座；参考构图为等宽三支柱数字锚定结语页
- **Title**: 核心工作总结：算法完备复现、单卡百星突破与可信实验底座
- **Core message**: 围绕 SpaceMoE 实现了从理论算法复现、消费级硬件系统破局到论文 8 数据集百星全层真机实证的完整闭环
- **Content**:
  - 支柱一（算法复现完备）：构建极轨圆柱网格物理层（纠偏 PAT 角速率单位）与两级解耦放置求解器；千星离线最高 **`5.41×`**，120/140 星真机 8 数据集验证 **`4.00×–4.22×` TPOT** 与 **`5.36×–6.63×` TTFT** 加速及三级消融贡献
  - 支柱二（系统瓶颈攻克）：零显存中继 + 路线 4 共享单 GPU 代理（内存降 **`4×`**、IPC **`< 3.5%`**、真实网络占比 **`~90%`**）+ 并发动态网络刷新（提速 **`8.1×–12.2×`**），单张 8 GB 显卡解锁 140 星全层闭环
  - 支柱三（平台严谨可信）：全部 **`22 / 22`** 组真机归档通过离线审计与 **`65 / 65`（100%）逐 token 精确等价**，历史 `26` 组零回归，真实还原极区动态断链与长跑零漂移特性

#### Slide 12 - 存在问题与改进方向

- **Audience move**: 听完工作总结后，了解汇报人对当前仿真与论文算法局限的批判性思考及下一步研究切入点
- **Relationships**: 四个改进维度按“仿真与评测保真（上排：① STK 拓扑、② 连续轨道滚动规划）→ 星座与算法改进（下排：③ 极轨扩展至倾斜轨、④ 消除中心网关逆向回传）”呈 2×2 结构化网格并列对照（membership + contrast）
- **Composition**: 2×2 四卡栅格（上排 2 张聚焦仿真与回放机制，下排 2 张聚焦极轨优势/现实偏差与中心网关回传对比示意图）+ 底部致谢与 `12 / 12` 页码
- **Closing impact**: 反思收尾——既坦诚指出当前仿真保真度与循环回放的边界，又提出针对论文网关选址公式 (18) 逆向回传缺陷的具体算法改进点，自然引出后续研究与组会讨论
- **Title**: 当前局限与改进方向：从仿真保真度到网关放置策略优化
- **Core message**: 从 STK 高精度拓扑、连续整轨滚动重规划、倾斜轨/多层异构星座适配与消除沿轨逆向回传四个维度推进下一阶段研究
- **Content**:
  - ① Python 简化圆轨道仿真 → 接入 STK（卫星仿真工具包）导出的高精度星历与链路拓扑
  - ② 180 s 规划窗口循环回放存在首尾非物理跳变且未覆盖跨窗口重规划 → 接入连续长时/整轨动态拓扑与在线专家迁移
  - ③ 极轨星座（网格规整、闭环契合自回归、极区覆盖与持续采光优势）与现实主流倾斜轨（如 Starlink 53°）存在差异 → 拓展至 Walker-Delta 倾斜轨与多层异构星座
  - ④ 子网沿轨槽位数 `y_Δ ≥ 3` 时几何中心网关引发上游槽位逆轨道回传（如 `y0` 多走 `+2` 跳）→ 保持跨轨居中并将沿轨网关前移至子网入口边界（`y = (ℓ-1)y_Δ`），消除回传
- **Native-ready**: none

## X. Speaker Notes Requirements

- **Generation**: enabled
- **Filename**: match each SVG filename under `notes/`
- **Content**: 每页演讲稿紧扣最终 SVG 页面内容与已导入实测文档，采用结论先行、口语自然、衔接流畅的中文学术汇报表达，包含向下一页的过渡语句，不编造任何额外数据
- **Total duration**: 10–15 分钟
- **Notes style**: formal, conclusion-first academic group-meeting delivery
- **Presentation purpose**: 以平台演进总览切入，系统汇报 SpaceMoE 论文物理建模、两级放置算法与千星/百星复现效果，并阐释单张 8 GB 消费级显卡攻克容器显存内存瓶颈（路线 4 共享单 GPU 代理）与百星动态网络并发刷新瓶颈的工程方案及 8 数据集全四策略真机实测结果
