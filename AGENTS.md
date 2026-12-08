# satellite-inference-main 项目级约定

本文件对本仓库生效，与全局规则叠加执行。

## 1. 代码修改后的正式文档要求（强制）

1. 每次完成实质性代码修改（包括新增功能、架构改造、模块重构或关键缺陷修复）后，**必须在项目内编写或更新正式的修改说明文档**，并与修改一同提交到 Git 仓库：
   - 修改说明文档统一放在 `satellite-inference-main/docs/` 下，命名建议沿用 `*-changes.md`（例如 [moe-expert-parallel-changes.md](satellite-inference-main/docs/moe-expert-parallel-changes.md)、[satellite-resource-heterogeneity-changes.md](satellite-inference-main/docs/satellite-resource-heterogeneity-changes.md)）。
   - 如果改动属于跨多轮演进的较大功能，可追加章节到对应主题的 `*-changes.md` 并同步更新 [satellite-resource-allocation.md](satellite-inference-main/docs/satellite-resource-allocation.md)、[configuration.md](satellite-inference-main/docs/configuration.md) 等总览文档。
2. 会话目录（`brain/<conversation-id>/`）下的 `walkthrough.md` 仅用于当前对话内的结果展示，**不得替代项目仓库内的正式修改说明文档**。
3. 每份修改说明文档应至少包含：
   - **目标与不做范围**：说明修改前基线、本次改造目标与明确排除的范围；
   - **方案与配置/接口变化**：关键设计、配置字段变化或数据结构说明；
   - **逐文件改动清单**：列明新增、修改、删除的文件路径及其职责；
   - **验证与实测结果**：离线测试、端到端实测指标与兼容回归情况；
   - **兼容性、限制与复现入口**：可复制执行的验证命令及对应的 Git 提交记录。

## 2. 目录分工与 WSL 同步约定

- `satellite-inference-main/`：项目本体（源码、测试 `tests/`、分析工具 `tools/`、脚本 `scripts/`、正式文档 `docs/`）。
- `local/`：仅存放本机学习笔记、专题调研与原理说明。
- Windows 侧修改源码或脚本后，需通过 `.\satellite-inference-main\scripts\satlab.ps1 sync` 同步到 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）运行副本再进行验证。
- 涉及 `deploy/opensn/instance_spec.py` 中 Go 钩子修改时，同步后需在 WSL 内重新运行 `bash deploy/opensn/install.sh`（或使用 `.\satellite-inference-main\scripts\satlab.ps1 rebuild-opensn`）重新编译 `NodeDaemon`。

## 3. 写作格式提醒

- 文中首次出现任何英文缩写（例如 CPU（Central Processing Unit，中央处理器）、GPU（Graphics Processing Unit，图形处理器）、MoE（Mixture of Experts，混合专家）等）时，必须给出完整英文原词及其中文含义。
