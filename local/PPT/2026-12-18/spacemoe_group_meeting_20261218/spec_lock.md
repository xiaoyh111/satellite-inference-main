<!-- ppt-master-schema: spec-lock/v1 -->
# Execution Lock

## canvas
- format: PPT 16:9
- viewBox: 0 0 1280 720

## communication
- primary_language: zh-CN
- audience: 课题组导师与同门研究生，熟悉大语言模型与计算机网络基础，关注论文算法复现严谨性及单卡百星真实系统工程突破
- objective: 以平台演进总览切入，系统汇报 SpaceMoE 算法千星离线与百星真机复现效果及路线 4 代理与并发刷新工程突破，使听众清晰理解演进脉络、认同三级消融收益并信服平台高保真度与 100% 逐 token 数值一致性
- core_message: 依托零显存中继、路线 4 共享单 GPU 代理（内存降 4 倍、IPC 占比小于 3.5%）与并发动态网络刷新（提速 8.1 至 12.2 倍），在单张 8 GB 消费级显卡上跑通 120/140 星全层闭环真实容器推理，8 数据集实测 SpaceMoE 较随机放置取得 4.00–4.22 倍 TPOT 加速与 5.36–6.63 倍 TTFT 加速
- consumption_mode: balanced

## mode
- mode: custom
- mode_references: pyramid
- mode_behavior: 以 pyramid 作为唯一目录基底，按已商定的 11 页顺序推进：每页标题直接陈述核心结论或突破结果，紧接关键数据图表或架构对照作为证据支撑，模块间由上一阶段实测暴露的瓶颈自然引出下一阶段工程破局。

## visual_style
- visual_style: custom
- visual_style_references: swiss-minimal, data-journalism
- visual_style_behavior: 由 swiss-minimal 主导严格模块栅格、精准列对齐、直角与极微圆角几何及充沛留白，由 data-journalism 负责多子图编排、发丝分隔线、语义数据着色与精简脚注；纯白画布零冗余装饰、无阴影无渐变，以图表、架构线框与对比字重承载视觉层级。

## colors
- background: #FFFFFF
- secondary_bg: #F4F7FA
- primary: #0F2E5A
- accent: #1D64C8
- secondary_accent: #0D9488
- body_text: #1E293B
- secondary_text: #52647A
- divider: #D6DFE9
- grid: #E8EEF5
- warning: #D9483B
- amber: #D97706

## typography
- font_family: Microsoft YaHei, Arial, sans-serif
- title_family: Microsoft YaHei, Arial, sans-serif
- body_family: Microsoft YaHei, Arial, sans-serif
- data_family: Arial, Microsoft YaHei, sans-serif
- display_family: Microsoft YaHei, Arial, sans-serif
- cover_title: 52
- hero_number: 42
- title: 38
- subtitle: 30
- lead: 24
- body: 22
- annotation: 18
- chart_label: 14
- footnote: 14

## icons
- library: tabler-outline
- stroke_width: 2
- inventory: tabler-outline/satellite, tabler-outline/cpu, tabler-outline/server, tabler-outline/network, tabler-outline/bolt, tabler-outline/route, tabler-outline/refresh, tabler-outline/chart-bar, tabler-outline/shield-check, tabler-outline/alert-triangle, tabler-outline/stack, tabler-outline/target

## page_rhythm
- P01: anchor
- P02: breathing
- P03: dense
- P04: dense
- P05: dense
- P06: dense
- P07: dense
- P08: dense
- P09: dense
- P10: breathing
- P11: anchor

## page_visualizations
- P03: table/feature_matrix
- P04: chart/line_chart
- P05: chart/stacked_bar_chart
- P06: chart/horizontal_bar_chart
- P07: chart/grouped_bar_chart
- P08: chart/grouped_bar_chart
- P09: chart/grouped_bar_chart
- P10: chart/column_chart

## pptx_structure
- mode: flat

## forbidden
- `mask`, `<style>`, `class`, external CSS, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<set>`, `<script>` / event attributes, `<iframe>`
- HTML named entities in text; write typography as raw Unicode and escape XML reserved characters
- 封面信息先空着 (user)
- PPT内容上环网 release 风暴精简掉 (user)
- 后续计划页暂不讨论 (user)
