# 模块一：命令行入口、实验配置加载与全局参数解析

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

本模块是每一次 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）实验的**第一道入口**。无论用户在 Windows PowerShell 侧运行 `.\satellite-inference-main\scripts\satlab.ps1 spacemoe-run`，还是在 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）终端直接执行 `./satctl plan` / `sudo ./satctl run`，代码都严格按以下链路启动：

```text
Windows: scripts/satlab.ps1  ──(wsl.exe + bash)──►  scripts/spacemoe_matrix.sh（可选批跑封装）
                                                          │
                                                          ▼
WSL:     satctl (Shell 包装器)  ──►  python -B -m satlab.cli  ──►  cli.py:main()
                                                                      │
                                                                      ▼
                                                            cli.py:read_scenario()
                                                           ┌──────────┴──────────┐
                                                           ▼                     ▼
                                                 config.py:load_profile()   config.py:resolve()
                                                                                 │
                                           ┌────────────────────┬────────────────┴───────────────┐
                                           ▼                    ▼                                ▼
                                    模块二：轨道与拓扑     模块三：SpaceMoE 求解器        模块四：资源/设备二次回填
```

- **上游输入**：命令行参数（`--config`、`--strategy`、`--satellites`、`--gpu-pool`）以及磁盘上分层的 YAML（YAML Ain't Markup Language，YAML 配置格式）配置文件（[`configs/base.yaml`](../../satellite-inference-main/configs/base.yaml) 与 [`examples/local-rtx4060-spacemoe-48sat/`](../../satellite-inference-main/examples/local-rtx4060-spacemoe-48sat/) 下的各组件文件）。
- **下游输出**：一份经过完整类型检查、路径绝对化、默认值补全、规划求解回填的扁平化配置字典 `cfg`，直接交付给 `./satctl plan` 打印、或交付给模块七 [`experiment.py:execute()`](../../satellite-inference-main/satlab/orchestration/experiment.py#L177-L219) 冻结并执行部署。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **隔离控制器与工作进程的 Python 运行环境**：宿主机控制面只需要轻量的 PyYAML、SGP4（Simplified General Perturbations 4，简化常规摄动模型 4）和 OpenSN SDK（Software Development Kit，软件开发工具包），不需要导入沉重的 PyTorch/CUDA（Compute Unified Device Architecture，统一计算设备架构）库；[`satctl`](../../satellite-inference-main/satctl) 自动选中 `runtime/opensn/python/bin/python` 以确保 CLI（Command-Line Interface，命令行界面）秒级响应。
2. **组件化配置继承与相对路径锚定**：把宿主机、模型、星座、网络、负载拆成独立 YAML 文件，通过 `extends` + `components` 自由复用；同时保证所有相对路径（如 `model_path`、`activation_profile`、`requests_file`）都相对**声明它的那个文件所在目录**解析，避免换工作目录运行报错。
3. **SpaceMoE“先建网后回填”的两阶段解析**：在传统手工配置里，用户在写 YAML 时就填好了谁是 `gateway`、谁是 `experts`、谁是 `join`；但在 SpaceMoE 中，这些角色必须先算完拓扑和轨道轨迹后由求解器决定，然后再反过来决定哪些卫星是 `relay` 纯中继星（不分配 GPU（Graphics Processing Unit，图形处理器）、套用 `relay_limits`）。本模块专门协调了这次“鸡生蛋”顺序。
4. **跨平台便捷封装**：通过 [`scripts/satlab.ps1`](../../satellite-inference-main/scripts/satlab.ps1) 解决 Windows PowerShell 5.1 向 WSL 传参时的引号转义、CRLF（Carriage Return Line Feed，回车换行符）与 UTF-8（8-bit Unicode Transformation Format，8 位统一码转换格式）BOM（Byte Order Mark，字节顺序标记）编码陷阱，以及通过 [`scripts/spacemoe_matrix.sh`](../../satellite-inference-main/scripts/spacemoe_matrix.sh) 实现四策略串行无干扰批跑与 TSV（Tab-Separated Values，制表符分隔值）自动汇总。

### 2.2 明确不做什么

- 不触发任何 Docker 容器、OpenSN 守护进程或 GPU 显存操作（`./satctl plan` 甚至无需 `sudo`，可以在纯 CPU（Central Processing Unit，中央处理器）环境下离线完成）；
- 不自己实现轨道动力学或定理 1 排序算法，而是通过清晰接口调用模块二与模块三。

---

## 3. 源码级实现详解

### 3.1 外层入口包装：`satctl`、`scripts/satlab.ps1` 与 `scripts/spacemoe_matrix.sh`

1. **[`satctl`](../../satellite-inference-main/satctl#L1-L7)**（7 行 POSIX Shell 包装器）：
   - 自动解析自身绝对目录 `root`，优先使用 `$root/runtime/opensn/python/bin/python`（不存在时回退系统 `python3`）；
   - 设置 `PYTHONPATH="$root"`，以 `-B`（禁止生成 `__pycache__` 污染同步目录）执行 `exec "$python" -B -m satlab.cli "$@"`。
2. **[`scripts/satlab.ps1`](../../satellite-inference-main/scripts/satlab.ps1#L41-L185)**：
   - `Invoke-Satlab`（L41–L65）将待执行的 bash 脚本统一替换为 LF 换行并以无 BOM UTF-8 写入 `%TEMP%\satlab-<guid>.sh`，再通过 `wsl.exe -d Ubuntu-26.04 -- bash /mnt/c/...` 执行，彻底避免 PowerShell 管道转义破坏内层引号与环境变量。
   - `sync`（L68–L78）使用 `tar ... --exclude='./models' --exclude='./runtime' --exclude='./.git' | tar -C /home/satlab/satellite-inference -xf -` 将 Windows 仓库增量覆写到 WSL 运行副本，同时保留 WSL 本地数 GB 的模型权重与归档日志。
   - SpaceMoE 快捷子命令（L159–L171）：`spacemoe-plan`、`spacemoe-run`、`spacemoe-run-8e`、`spacemoe-eval` 分别对应 48 星规划、4 专家矩阵、8 专家矩阵和 1056 星离线扫描。
3. **[`scripts/spacemoe_matrix.sh`](../../satellite-inference-main/scripts/spacemoe_matrix.sh#L1-L36)**：
   - 串行遍历 `spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place`（或命令行指定子集），每一轮严格执行 `sudo ./satctl run` → 读取 `nvidia-smi` 峰值显存 → `./satctl verify` → `tools/analyze_moe_run.py` → 写入 `runtime/spacemoe-matrix-<UTC>.tsv` → `sudo ./satctl down` 清理容器，确保策略之间零显存/CPU 争用。

### 3.2 命令行参数解析与覆写优先级：[`satlab/cli.py`](../../satellite-inference-main/satlab/cli.py)

- **`parse()`（L18–L51）**：
  - 为 `configure`、`plan`、`up`、`run`、`orbit` 注册通用参数 `--config`、`--satellites`、`--gpu-pool`；
  - 为 `plan`、`up`、`run` 注册 `--strategy`，合法枚举共 9 项：`manual`、`balanced`、`evaluate`、`profiled`、`orbit_aware` 以及 SpaceMoE 新增的 **`spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place`**；
  - 注册运维与分析子命令：`verify`、`down`、`status`、`cut`、`restore`、`replay`、`generate`、`evidence`。
- **`read_scenario(args)`（L58–L72）**：
  - 先调用 `load_profile(path)` 组装静态 YAML 树；
  - 再把命令行覆写压入 `raw`：注意 L63–L65 当传入 `--gpu-pool` 时会先 `raw.pop("gpus", None)`，防止与文件里的显式 `gpus` 列表冲突；L66–L69 将 `--strategy` 写入 `raw["partition"]["strategy"]`；
  - 最后调用 `resolve(raw, path.parent, plan=args.command != "orbit")`——注意 `orbit` 命令仅输出轨道轨迹，显式传 `plan=False` 跳过规划求解。
- **`main()`（L74–L105）**：
  - `verify` 走快速分支，直接调用 `satlab.observability.verify.verify()` 打印 JSON（JavaScript Object Notation，JavaScript 对象表示法）摘要；
  - `plan` 在 `read_scenario()` 返回后直接把完整的 `cfg` 以缩进 JSON 打印到标准输出并返回；
  - `up`/`run`/`down`/`status` 等交给模块七 `experiment.execute(args, cfg)`。

### 3.3 层级 YAML 合并机制：[`satlab/config.py:merge()` & `load_profile()`](../../satellite-inference-main/satlab/config.py#L32-L70)

以 [`examples/local-rtx4060-spacemoe-48sat/experiment.yaml`](../../satellite-inference-main/examples/local-rtx4060-spacemoe-48sat/experiment.yaml) 为例，`load_profile()` 的合并顺序是**从基类到组件再到顶层，后写覆盖前写**：

1. **环检测（L46–L47）**：用元组 `parents` 记录递归路径，防止 `extends`/`components` 出现循环引用；
2. **加载 `extends`（L50–L51）**：先读取 `../../configs/base.yaml`（拿到通用默认值 `trace_window_s: 120, max_active: 2, max_context: 512, ...`）；
3. **依次加载 `components`（L52–L61）**：限定仅允许 `host`、`model`、`constellation`、`network`、`workload`、`node_profiles` 六类组件。其中 `node_profiles` 作为特殊项，仅记录文件路径到 `partition.profiles_file`（延迟到规划器按需读取），其余五类递归调用 `load_profile()` 并深度合并；
4. **互斥字段自动清理（`merge()` L32–L41）**：
   - 子配置声明 `gpus` 时自动清除父配置里的 `gpu_pool`，反之亦然；
   - 子配置将 `topology` 设为 `ring` / `ring_chord` / `cylindrical_grid` 时自动清除父配置可能遗留的静态 `edges` 数组；
   - 嵌套字典递归合并（例如 `partition`、`moe`、`container_limits`），列表和标量直接整体替换；
5. **字段别名与相对路径绝对化（L62–L69）**：
   - 将 `satellite_count` 规范化为内部键名 `satellites`；
   - 将 `model_path`、`venv`、`requests_file` 以及嵌套键 `orbit_source.path`、`partition.profiles_file`、`moe.activation_profile` 全部相对**当前 YAML 文件所在目录** `path.parent` 解析为绝对路径。

### 3.4 SpaceMoE“两阶段延迟解析”的核心流程：[`satlab/config.py:resolve()`](../../satellite-inference-main/satlab/config.py#L73-L339)

`resolve()` 是整个配置层最关键的函数（共 267 行），理解它的**两阶段顺序**就看懂了 SpaceMoE 接入架构的精髓：

#### 第一阶段：白名单校验、网格推导与“临时占位”（L74–L308）

1. **字段白名单校验（L75–L78）**：严格核对 `cfg.keys()` 必须全部落在 46 个合法顶层字段集合内，拼错任意字段名（例如把 `max_los_angular_rate_deg_s` 拼成 `max_los_rate`）立刻抛出 `ValueError`，杜绝静默失效。
2. **从 `constellation_grid` 自动推导星座规模（L79–L88）**：
   - 调用 `parse_constellation_grid()` 校验 `planes`、`sats_per_plane`、`phasing`、`altitude_km`、`inclination_deg`、`raan_span_deg`、`seam`；
   - 若用户未显式写 `satellite_count`，自动推导 `n = planes * sats_per_plane`（48 星示例中为 `6 × 8 = 48`）；若同时写了两者但不一致，立即报错。
   - 调用 `satellite_count(n)` 检查 `2 <= n <= 8192`。
3. **模型元数据预检与容器路径映射（L93–L116）**：
   - 读取模型目录 `config.json`（只读几 KB 的文本，不加载权重），调用 `adapter_type(meta)` 验证 `model_type` 属于 `qwen3` / `qwen3_moe` / `mixtral`；
   - 识别是否为 HF（Hugging Face，Hugging Face 模型社区）缓存快照布局（`snapshots/<rev>` + 同级 `blobs/` 目录）：普通本地目录映射为容器内 `/model`，缓存快照映射为 `/checkpoint/snapshots/<rev>`，确保容器内符号链接也能正常解析。
4. **MoE（Mixture of Experts，混合专家）配置分支（L128–L222）**：
   - 判定 `is_spacemoe_auto = (moe is not None) and (strategy in SPACEMOE_STRATEGIES)`（L129）。
   - **当 `is_spacemoe_auto` 为真时（L146–L165）**：
     - 此时尚未计算轨道和链路，还不知道哪几颗星是活跃星、哪几颗星是 `relay` 中继星！
     - 先确定各流水线阶段的层数列表 `layers`：若 `layers: auto` 则调用 `default_moe_stage_layers(total, layer)` 自动生成；若如 48 星示例显式给出 `layers: [4, 4, 1, 3]` 则校验总和等于模型层数 `12`；
     - 校验 `stage_count + model_experts <= n`（`TinyMixtral` 为 `4 + 4 = 8 <= 48`，`TinyMoE-8e` 为 `3 + 8 = 11 <= 48`）；
     - 构造**临时占位** `pipeline_nodes = [1..stage_count]`，并在 L232 和 L278 传入 `roles=None` 临时生成占位 `devices` 与 `satellite_limits`（等规划器跑完后再用真实 `roles` 覆写！）。
   - **当 `is_spacemoe_auto` 为假时（L166–L209，兼容 9 星手工 MoE）**：
     - 强制校验 `moe.gateway`、`moe.experts`、`moe.join` 均已显式填写且互不重叠，校验 `gateway` 独占 `moe.layer`、`join` 紧跟 `gateway`。
5. **构建候选边、圆轨道与空间链路物理参数（L233–L279）**：
   - 调用 `make_edges(cfg, n)`（L233）与 `make_orbits(cfg, n)`（L244）——详见模块二；
   - 校验并换算角速率门限（L260–L267）：`max_los_angular_rate_deg_s` 与 `max_los_angular_rate_rad_s` 二选一互斥，若给了 `_deg_s`（如 `0.10`），同时自动计算并保存 `max_los_angular_rate_rad_s = math.radians(0.10) ≈ 0.0017453`；
   - 校验 `space_weather_survival_prob ∈ [0.0, 1.0]` 与非负整数 `space_weather_seed`；
   - 校验 `resource_policy ∈ ("allow", "warn", "forbid")`。

#### 第二阶段：调用 SpaceMoE 规划器并按真实角色二次回填资源（L308–L339）

当 `plan=True` 且策略属于 `SPACEMOE_STRATEGIES` 时：
1. 调用 `result = choose(cfg, meta, opt, layers)`（L312）——进入模块三求解出真实的 `roles`、`stage_order`、`moe`（含 `gateway`、`experts`、`join`）与 `spacemoe_metrics`；
2. **关键的二次回填（L317–L336）**：
   - 拿到真实 `roles`（例如 8 颗活跃星 + 40 颗 `relay`）；
   - **修复过的关键细节（L319–L322）**：从原始 `raw` 重新提取 `gpus` / `gpu_pool`，并先从 `cfg` 剥离第一阶段临时写入的 `gpus` 键再调用 `selectors(gpu_input, n, roles=roles)`——否则 `selectors()` 会同时看到 `gpus` 和 `gpu_pool` 而报互斥错误！
   - 重新调用 `resolve_satellite_limits(cfg, n, roles=roles)`（让 40 颗 `relay` 正式切换为 `200M` CPU / `128M` RAM（Random Access Memory，随机存取存储器） / `unpinned`，8 颗活跃星保持 `1G` CPU / `2G` RAM / `auto`）；
   - 重新调用 `resolve_link_limits(cfg, cfg["edges"], satellite_limits)`；
   - 将真实 `stage_order`、`pipeline_nodes`、`roles`、`moe`、`gpus`、`satellite_limits`、`resolved_links`、`partition_plan` 一次性写回 `cfg`，再跑一次 `validate_mode(cfg)` 确认至少有一颗活跃星拿到了合法 GPU 选择器。

---

## 4. 实际运行效果与真实产物样例

对 [`examples/local-rtx4060-spacemoe-48sat/experiment.yaml`](../../satellite-inference-main/examples/local-rtx4060-spacemoe-48sat/experiment.yaml) 执行 `./satctl plan --config ... --strategy spacemoe` 时，6 个分散的 YAML 文件被本模块折叠为如下核心字段（摘自真实运行归档 `20261215T092826Z-48s-edb85e62/scenario.json`）：

```json
{
  "satellites": 48,
  "stage_count": 4,
  "layers": [4, 4, 1, 3],
  "stage_order": [25, 27, 29, 31],
  "pipeline_nodes": [25, 27, 29, 31],
  "trace_window_s": 180,
  "trace_step_s": 5,
  "max_los_angular_rate_deg_s": 0.1,
  "max_los_angular_rate_rad_s": 0.0017453292519943296,
  "space_weather_survival_prob": 0.95,
  "space_weather_seed": 2026,
  "moe": {
    "layer": 9,
    "gateway": 29,
    "experts": [22, 30, 37, 21],
    "join": 31,
    "num_experts": 4,
    "top_k": 2
  },
  "gpus": ["", "", ..., "0", ..., ""],
  "roles": {"1": "relay", ..., "21": "expert", "22": "expert", "25": "pipeline", "27": "pipeline", "29": "gateway", "30": "expert", "31": "join", "37": "expert", ..., "48": "relay"}
}
```

可以看到：
- 48 项的 `gpus` 数组中，**恰好只有 8 个索引位置为 `"0"`**（对应 `S21, S22, S25, S27, S29, S30, S31, S37`），其余 40 个位置全部为空字符串 `""`；
- 在 [`examples/local-rtx4060-spacemoe-48sat/experiment-tinymoe-8e.yaml`](../../satellite-inference-main/examples/local-rtx4060-spacemoe-48sat/experiment-tinymoe-8e.yaml) 中，无需修改任何代码，仅把 `model` 指向 `model-tinymoe-8e.yaml`、`layers` 改为 `[4, 1, 5]`、`moe.layer` 改为 `5`，同一套解析器就自动产出 **11 个 `"0"` + 37 个 `""`** 的配置。

---

## 5. 常见疑问解答（FAQ）

1. **为什么 `config.py` 里要对 `selectors()` 和 `resolve_satellite_limits()` 调用两次？**
   因为 SpaceMoE 规划器 `plan_pipeline_spacemoe()` 需要先知道每条边的带宽和时延（`resolved_links`）才能算出期望最短路，而 `resolved_links` 又依赖 `satellite_limits`；但只有等规划器算完后，我们才知道哪 40 颗星是 `relay` 角色。因此第一遍用 `roles=None` 跑通链路默认值，规划完再用真实 `roles` 做第二遍精确回填。
2. **为什么带 `relay` 卫星的星座允许入口卫星不是 `S1`（例如 `stage_order = [25, 27, 29, 31]`）？**
   在早期的 7 星/9 星配置里，`order_for()` 强制要求 `stage_order[0] == 1`；但在 48 星（`6×8`）极轨圆柱网格上，SpaceMoE 的层间环形子网中心星位于中央轨道面（$x_c = \lfloor 6/2 \rfloor = 3$，对应 `S25, S27, S29, S31`），远离接缝（$x=0$ 与 $x=5$）。因此 [`config.py:L201-L202`](../../satellite-inference-main/satlab/config.py#L201-L202) 与 [`plan.py:L1-L9`](../../satellite-inference-main/satlab/planning/plan.py#L1-L9) 引入了 `require_s1 = not has_relays`，只要存在中继星就放开入口卫星编号限制。
3. **为什么不直接把 `partition.strategy` 改在 YAML 里，而是经常用 `--strategy rand_place` 覆写？**
   通过 `cli.py:L66-L69` 的命令行覆写，4 组对照策略可以共享**完全同一份** `experiment.yaml`、`constellation.yaml`、`network.yaml` 和 `requests.jsonl`，从根源上保证实验对照的唯一变量只有放置算法。
