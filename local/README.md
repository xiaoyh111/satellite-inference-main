# local/ — 本机文档与笔记

**文档生成日期**：2026-11-30 11时 ｜ **最后一次修改日期**：2026-12-17 17时

本目录只放**文档、笔记和问题记录**，不再放测试/工具代码。测试与辅助脚本已经移到项目目录：

| 内容 | 位置 |
| --- | --- |
| MoE 手动校验脚本 | [`../satellite-inference-main/tests/moe/`](../satellite-inference-main/tests/moe/) |
| 运行结果分析工具 | [`../satellite-inference-main/tools/analyze_moe_run.py`](../satellite-inference-main/tools/analyze_moe_run.py) |
| Windows/WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）便捷入口 | [`../satellite-inference-main/scripts/satlab.ps1`](../satellite-inference-main/scripts/satlab.ps1) |

| 文件 | 用途 |
| --- | --- |
| [113010-WSL-ENVIRONMENT.md](113010-WSL-ENVIRONMENT.md) | 本机 WSL 运行环境的安装、验证与排障 |
| [113011-learning-path.md](113011-learning-path.md) | 从零理解项目的学习清单与上手顺序 |
| [113021-repository-analysis.md](113021-repository-analysis.md) | 仓库构成与端到端运作机制的详细分析 |
| [120118-orbit-topology.md](120118-orbit-topology.md) | 卫星轨道与拓扑的生成原理、完整分析与使用方法 |
| [120313-opensn-analysis.md](120313-opensn-analysis.md) | 第三方仿真框架 OpenSN 的原理、作用与使用方法 |
| [120221-moe-expert-parallel-plan.md](120221-moe-expert-parallel-plan.md) | 九星 MoE（Mixture of Experts，混合专家）专家并行的规划与演进记录 |
| [120321-network-routing-and-moe-router.md](120321-network-routing-and-moe-router.md) | 网络路由与 MoE Router 的实现分析、替换方案和可行性 |
| [120819-shared-gpu-distributed-inference.md](120819-shared-gpu-distributed-inference.md) | 单张共享 GPU（Graphics Processing Unit，图形处理器）下多容器模型切分、通信接力与并行推理原理 |
| [121717-spacemoe-core-mechanisms.md](121717-spacemoe-core-mechanisms.md) | SpaceMoE 核心工程机制深度解析（四维参数扫描、环网释放风暴、容器显存/内存机理与路线 4 GPU 调用、并发网络刷新） |
| [spacemoe/](spacemoe/README.md) | SpaceMoE 论文算法拆解、代码库差异映射与分阶段实现方案（含圆柱星座、定理 1 排序放置与双后端设计） |
| [spacemoe-code-walkthrough/](spacemoe-code-walkthrough/README.md) | SpaceMoE 实验代码全链路分模块深度解析（按真实执行顺序拆分 9 大模块，逐函数剖析功能、实现与实测效果） |
| [PPT/2026-12-18/](PPT/2026-12-18/) | 2026-12-18 组会汇报 PPTX（PowerPoint Open XML Presentation，幻灯片演示文稿）与完整可编辑工程目录 |

## 不属于这里的

- **项目本体**（源码、配置、上游文档、测试、工具、脚本）：`../satellite-inference-main/`
- **实验结果**（`runtime/runs`）、模型权重、Python 环境：WSL 内的 `~/satellite-inference/`

## 约定

- 本机新增的**文档/笔记**放这里；
- 测试、分析工具和可执行脚本放 `satellite-inference-main/tests/`、`tools/` 或 `scripts/`；
- 修改项目本身请改 `satellite-inference-main/`，并且在同一个仓库里提交。
