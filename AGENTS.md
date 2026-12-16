# satellite-inference-main 项目级约定

本文件对本仓库生效，与全局规则叠加执行。

## 1. 代码修改后的正式文档要求（强制）

1. 每次完成实质性代码修改（包括新增功能、架构改造、模块重构或关键缺陷修复）后，**必须在项目内编写或更新正式的修改说明文档**，并与修改一同提交到 Git 仓库：
   - 修改说明文档统一放在 `satellite-inference-main/docs/` 下，命名建议沿用 `MMDDHH-*-changes.md`（例如 [120313-moe-expert-parallel-changes.md](satellite-inference-main/docs/120313-moe-expert-parallel-changes.md)、[120820-satellite-resource-heterogeneity-changes.md](satellite-inference-main/docs/120820-satellite-resource-heterogeneity-changes.md)）。
   - 如果改动属于跨多轮演进的较大功能，可追加章节到对应主题的 `*-changes.md` 并同步更新 [120318-satellite-resource-allocation.md](satellite-inference-main/docs/120318-satellite-resource-allocation.md)、[113010-configuration.md](satellite-inference-main/docs/113010-configuration.md) 等总览文档。
2. 会话目录（`brain/<conversation-id>/`）下的 `walkthrough.md` 仅用于当前对话内的结果展示，**不得替代项目仓库内的正式修改说明文档**。
3. 每份修改说明文档应至少包含：
   - **目标与不做范围**：说明修改前基线、本次改造目标与明确排除的范围；
   - **方案与配置/接口变化**：关键设计、配置字段变化或数据结构说明；
   - **逐文件改动清单**：列明新增、修改、删除的文件路径及其职责；
   - **验证与实测结果**：离线测试、端到端实测指标与兼容回归情况；
   - **兼容性、限制与复现入口**：可复制执行的验证命令及对应的 Git 提交记录。

## 2. 文档日期标注与自然排序命名规范（强制，同时适用于 `docs/` 与 `local/`）

1. **文档生成日期与最后一次修改日期（强制）**：
   - `satellite-inference-main/docs/` 与 `local/` 下的所有 Markdown 说明文档（包括 `01-`/`02-` 系列文档及目录索引 `README.md`），必须在正文一级标题（`# ...`）正下方写入文档生成日期与最后一次修改日期，**仅精确到小时**，统一格式：
     `**文档生成日期**：YYYY-MM-DD HH时 ｜ **最后一次修改日期**：YYYY-MM-DD HH时`
   - 后续对文档进行内容更新时，保持「文档生成日期」不变，同步将「最后一次修改日期」刷新为本次修改所在小时。
2. **文件名前缀按月日时自然排序（强制）**：
   - `satellite-inference-main/docs/` 与 `local/` 下的说明文档，若文件名开头**没有** `01-`、`02-` 等两位数字序号编号（且非目录索引文件 `README.md`），必须在文件名开头加上文档生成日期的**月日时**前缀 `MMDDHH-`（例如 `121621-spacemoe-multilayer-route4-summary.md`），以便按生成时间自然排序。
   - 已有 `01-`、`02-` 等序号编号的系列文档（如 `local/spacemoe/01-*.md`、`local/spacemoe-code-walkthrough/01-*.md`）保持原有编号命名，不额外添加日期前缀。

## 3. 目录分工与 WSL 同步约定

- `satellite-inference-main/`：项目本体（源码、测试 `tests/`、分析工具 `tools/`、脚本 `scripts/`、正式文档 `docs/`）。
- `local/`：仅存放本机学习笔记、专题调研与原理说明。
- Windows 侧修改源码或脚本后，需通过 `.\satellite-inference-main\scripts\satlab.ps1 sync` 同步到 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）运行副本再进行验证。
- 涉及 `deploy/opensn/instance_spec.py` 中 Go 钩子修改时，同步后需在 WSL 内重新运行 `bash deploy/opensn/install.sh`（或使用 `.\satellite-inference-main\scripts\satlab.ps1 rebuild-opensn`）重新编译 `NodeDaemon`。

## 4. 写作格式提醒

- 文中首次出现任何英文缩写（例如 CPU（Central Processing Unit，中央处理器）、GPU（Graphics Processing Unit，图形处理器）、MoE（Mixture of Experts，混合专家）等）时，必须给出完整英文原词及其中文含义。
