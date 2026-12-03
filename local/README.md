# local/ — 与项目无关的本机资料

本目录只放**既不是项目源码修改、也不是实验结果**的文件。目的是让 `satellite-inference-main/` 保持与上游一致，方便对比、同步和提交。

| 文件 | 用途 |
| --- | --- |
| [WSL-ENVIRONMENT.md](WSL-ENVIRONMENT.md) | 本机 WSL 运行环境的安装、验证与排障 |
| [satlab.ps1](satlab.ps1) | Windows 侧便捷入口（plan / run / demo / sync / status / down） |
| [learning-path.md](learning-path.md) | 从零理解项目的学习清单与上手顺序 |
| [repository-analysis.md](repository-analysis.md) | 仓库构成与端到端运作机制的详细分析 |
| [orbit-topology.md](orbit-topology.md) | 卫星轨道与拓扑的生成原理、完整分析与使用方法 |
| [opensn-analysis.md](opensn-analysis.md) | 第三方仿真框架 OpenSN 的原理、作用与使用方法 |

## 不属于这里的

- **项目本体**（源码、配置、上游文档）：`../satellite-inference-main/`
- **实验结果**（`runtime/runs`）、模型权重、Python 环境：WSL 内的 `~/satellite-inference/`

## 约定

- 本机新增的学习笔记、环境说明、辅助脚本放这里；
- 修改项目本身请改 `satellite-inference-main/`，并且在同一个仓库里提交。
