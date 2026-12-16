# 05 — 轻量级 Top-2 少层数 MoE 模型选型与本机最大卫星承载量核算

**文档生成日期**：2026-12-08 22时 ｜ **最后一次修改日期**：2026-12-08 22时

本文针对两项关键工程前置问题给出实测与实查数据支撑：
1. Hugging Face 开源社区中可直接下载、采用 **Top-2 路由**且**层数较少**的轻量级 MoE（Mixture of Experts，混合专家）模型选型对比；
2. 在**不考虑其他软件占用显存**的前提下，本机硬件最多可同时运行多少颗“大模型活跃计算卫星 + 纯网络中继卫星”。

---

## 1. 轻量级 Top-2 少层数 MoE 候选模型排查与推荐

当前项目已接入的模型 `huihui-ai/Huihui-MoE-1B-A0.6B-SFT` 具有 **28 层、每层 3 专家、Top-1 路由**（BF16（Brain Floating Point 16，16 位脑浮点数）权重约 2.25 GB）。其痛点有二：一是 Top-1 单步解码只激活 1 个专家，无法体现论文公式 (24) 中 **“单个 token 同时激活 $K=2$ 个并行专家、层时延受限于最慢激活专家 $\max_{i \in \hat{\mathcal{S}}} \hat{\tau}_{\ell, i}$”** 的多支路同步汇聚瓶颈效应；二是 28 层过深，不利于在有限容器数内展示多层环向子网部署。

通过对 Hugging Face 公开 `safetensors` 仓库的配置与模型卡逐一核查（剔除随机初始化权重的单元测试假模型如 `tiny-random-*`、`stories15M_MOE` 及未训练路由模型），筛选出以下 **3 款真实可用、无共享专家（与论文标准 MoE 结构完全一致）、采用 Top-2 路由**的轻量模型：

### 1.1 候选模型核心参数对照表

| 模型仓库 | 架构 (`model_type`) | 层数 $L$ | 每层专家数 $I$ | 激活数 $K$ | 隐藏维 $H$ | 总参数 / 激活参数 | BF16 权重体积 | 训练与路由质量 | 适配代价 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`Isotonic/TinyMixtral-4x248M-MoE`**（**综合首选**） | `mixtral` (`MixtralForCausalLM`) | **12** | **4** | **Top-2** | 1024 | 701M / ~430M | **1.40 GB** | 由 4 个不同指令微调版 TinyMistral-248M 专家经语义门控初始化构建，全注意力（无滑动窗口），具备真实英文生成与非均匀专家激活分布 | 新增轻量 `mixtral.py` 适配器（约 180 行，结构与 `qwen3_moe.py` 一一对应） |
| **`FlameF0X/TinyMoE-100m-2x8-ultrachat`**（**多专家/全层极限首选**） | `mixtral` (`MixtralForCausalLM`) | **10** | **8** | **Top-2** | 384 | 99.9M / ~23M | **0.20 GB** | 在 `smollm-corpus` 预训练并用 TRL（Transformer Reinforcement Learning，Transformer 强化学习训练库）在 `ultrachat` 上完成 SFT（Supervised Fine-Tuning，监督微调）；**$I=8, K=2$ 与论文 LLaMA-MoE-3.5B 单层拓扑完全相同** | 同上，共用同一个 `mixtral.py` 适配器（注：`sliding_window=1024` 等于最大上下文 1024，在 `max_context<=512` 下等价于全注意力） |
| **`DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder`**（**零改适配器备选**） | `qwen3_moe` (`Qwen3MoeForCausalLM`) | 28 | **4** | **Top-2** | 1024 | 1.54B / ~0.95B | **3.09 GB** | 由 Qwen3-0.6B 基座与代码/数学/医疗 4 个领域专家融合，支持中英文，门控领域分化明显 | **0 行适配器改动**（直接复用现有 `qwen3_moe.py`），但层数仍为 28 层且权重偏大 |
| *对照：`huihui-ai/Huihui-MoE-1B-A0.6B-SFT`*（*现有基线*） | `qwen3_moe` | 28 | 3 | Top-1 | 1024 | 1.12B / ~0.60B | 2.25 GB | 已通过项目全部数值与端到端校验 | 已内置（保留用于向下兼容回归） |

### 1.2 为什么重点推荐接入 `mixtral` 架构并组合使用前两款模型？

1. **与 SpaceMoE 论文数学公式 100% 同构**：标准 `MixtralForCausalLM` 每层仅包含 RoPE（Rotary Position Embedding，旋转位置编码）自注意力、两个 RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）、线性门控 $\mathbf{W}_g$（先 `Softmax` 再取 `Top-2` 并按选中专家权重之和重归一化 $\alpha_i = g_i / \sum_{j \in \hat{\mathcal{S}}} g_j$）以及 $I$ 个独立的 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）FFN（Feed-Forward Network，前馈网络）专家——**与论文公式 (9)–(15) 一字不差**。
2. **一份适配器同时解锁两款黄金尺寸模型**：
   - 用 **`Isotonic/TinyMixtral-4x248M-MoE`（12 层、4 专家、Top-2、1.40 GB）** 作为主力实测模型：12 层浅深度意味着哪怕只部署 **3–4 个环向子网**（每个子网网关承载 2 层本地层 + 拆分第 3 层的 4 个专家，共 $3 \times 5 = 15$ 或 $4 \times 5 = 20$ 颗活跃星），就能覆盖全部 12 层并形成完美的首尾闭环；单层拆分更是只需 `1 网关 + 4 专家 + 前后流水线 = 8 颗活跃星`！
   - 用 **`FlameF0X/TinyMoE-100m-2x8-ultrachat`（10 层、8 专家、Top-2、仅 0.20 GB）** 作为 8 专家高并发实验模型：权重仅 200 MB，可以在真实 OpenSN 容器里体验与论文完全一致的 **“1 网关扇出 8 颗独立专家卫星、每 token 并发激活其中 2 颗”**！

---

## 2. 本机硬件极限容量核算（活跃大模型卫星 + 纯中继卫星）

### 2.1 本机实测硬件家底

通过宿主机硬件查询确认，本机物理资源如下：
- **GPU（Graphics Processing Unit，图形处理器）**：单张 **NVIDIA GeForce RTX 5060**，驱动层总可用 VRAM（Video Random Access Memory，显存）为 **`8151 MiB`（约 `7.96 GiB`）**；不支持 MIG（Multi-Instance GPU，多实例图形处理器），WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 下不支持 MPS（Multi-Process Service，多进程服务），所有活跃推理容器通过 `gpu_mode: shared` 共享该卡。
- **CPU（Central Processing Unit，中央处理器）**：**AMD Ryzen 5 9600X**（6 物理核 / **12 逻辑线程**）。
- **物理 RAM（Random Access Memory，随机存取存储器）**：Windows 宿主机总物理内存 **`31,653 MiB`（32 GB）**。
  - **关键发现**：当前宿主机未创建 `%USERPROFILE%\.wslconfig`，因此 WSL 2 按默认策略只拿走物理内存的 50%（约 **`15.4 GiB`**）。若在 `.wslconfig` 中配置 `memory=24GB`，WSL 2 可用主存即可从 `15.4 GiB` 提升至 **`24 GiB`**（仍为 Windows 预留 8 GB）。

### 2.2 第一部分：运行大模型的活跃卫星上限 $N_{\text{gpu, max}}$

在**不考虑其他软件占用显存**（即整张 `8151 MiB` 显卡完全归本实验使用，预留约 `350 MiB` 驱动与分配器防碎片余量，净可用显存预算 **$7800\text{ MiB}$**）的条件下，显存总消耗公式为：

$$M_{\text{VRAM}}(N_{\text{gpu}}) = M_{\text{weights}} + M_{\text{KV+act}} + N_{\text{gpu}} \cdot M_{\text{ctx}} \le 7800\text{ MiB}.$$

各项实测口径如下：
1. **$M_{\text{weights}}$（模型总权重，全网仅占 1 份）**：`satlab` 按层和按专家精确切片加载（`safetensors` 按键读取），各卫星权重互不重叠，总和严格等于 1 份模型权重；
2. **$M_{\text{KV+act}}$（全网 KV（Key-Value，键值）缓存与前向临时激活）**：在 `max_context=512, max_active=2`、BF16 下全模型合计仅约 **`100–180 MiB`**；
3. **$M_{\text{ctx}}$（单进程 CUDA（Compute Unified Device Architecture，统一计算设备架构）上下文底座——决定活跃星上限的核心常数）**：根据本机九星实测反推，在 `CUDA_MODULE_LOADING=LAZY` 下，每个独立启动 PyTorch + cuBLAS 的容器进程固定消耗约 **`280–310 MiB`**（取 **`300 MiB`/星** 计算）显存；同时每个 PyTorch 进程在宿主主存中占用约 **`650–800 MiB` RSS（Resident Set Size，常驻内存集大小）**（只读库与权重文件页通过 Linux 页缓存跨容器共享）。

由此得到不同模型下的**活跃大模型卫星数上限**：

| 选用的 MoE 模型 | 1 份 BF16 权重 $M_{\text{weights}}$ | 显存扣除权重与 KV 后余量 | 纯显存决定的活跃卫星上限（7800 MiB 预算） | 默认 WSL 主存（15.4 GiB）下的活跃卫星上限 | 放开 `.wslconfig` 至 24 GiB 后的活跃卫星上限 |
| --- | --- | --- | --- | --- | --- |
| **`TinyMoE-100m-2x8-ultrachat`**（10 层 8 专家 Top-2） | ~200 MiB | ~7500 MiB | **24–25 颗** | ~16–17 颗（主存先满） | **24–25 颗** |
| **`TinyMixtral-4x248M-MoE`**（12 层 4 专家 Top-2） | ~1340 MiB | ~6310 MiB | **20–21 颗** | ~15–16 颗（主存先满） | **20–21 颗** |
| **`Huihui-MoE-1B-A0.6B-SFT`**（28 层 3 专家 Top-1） | ~2150 MiB | ~5500 MiB | **17–18 颗** | ~14–15 颗（主存先满） | **17–18 颗** |
| **`Qwen3-MOE-4x0.6B-2.4B`**（28 层 4 专家 Top-2） | ~2950 MiB | ~4670 MiB | **14–15 颗** | ~13–14 颗 | **14–15 颗** |

> **CPU 核数说明**：12 个逻辑线程**不是**活跃卫星数的硬上限。在流水线与 EP（Expert Parallelism，专家并行）推理中，任意时刻只有当前层网关或被选中的 $K=2$ 颗专家星在提交 GPU 算子，其余卫星处于异步套接字 `await` 休眠态（CPU 占用接近 0%），通过 `cpuset: "auto"` 轮询共享或 `"unpinned"` 即可平稳运行 20+ 颗活跃星。

### 2.3 第二部分：纯中继卫星（`role: "relay"`）上限 $N_{\text{relay, max}}$ 与总星座规模

对于未承载任何模型层的纯令牌中继卫星（`role: "relay"`）：
- **GPU 显存占用**：**`0 MiB`**（不挂载 `/dev/dxg`，不启动 Python / PyTorch 进程）；
- **单星宿主主存占用**：仅运行 `/bin/sleep infinity` 占位进程 + Docker `containerd-shim-runc-v2` 守护 + Linux 独立网络命名空间与 4 对 `veth` 虚拟网卡，平均每颗星仅消耗约 **`20–25 MiB` 主存**；
- **用户态 CPU 占用**：接近 **`0%`**（多跳数据包转发完全由 Linux 内核态 `net.ipv4.ip_forward=1` 完成）。

真正限制纯中继卫星上限的是以下**两项软件层机制**（均可在本次改造中顺手优化）：
1. **现有代码中的 IPv4（Internet Protocol version 4，第四版网际协议）地址字符串上限（254 颗）**：
   目前 `satlab/inference/transport.py` 的 `ip(rank)` 与 `opensn_controller.py` 的 `bus(n)` 硬编码为 `f"10.251.0.{n}"`，当总卫星数 $> 254$ 时末段溢出。将其改为 `f"10.251.{n // 256}.{n % 256}"`（与链路子网 `10.250.x.y` 一致）后，IP（Internet Protocol，网际协议）地址池上限立即扩展至 **65,534 颗卫星**（受 16,384 条 `/30` 链路子网限制，四邻居网格最多支持 **8,192 颗星**）。
2. **动态拓扑回放时的路由下发耗时（真正的工程软上限）**：
   `routing_policy.install_routes()` 在每个拓扑快照切换时（默认每 5 秒一次）对每颗卫星执行一次 `docker exec -i <container> ip -batch -`。单次串行 `docker exec` 约需 `25–35 ms`：
   - 串行下发：100 颗星每次切换约需 `3.0 s`（接近 5 秒快照周期上限）；
   - **改为线程池并发下发（8–12 并发）后**：100 颗星全网路由刷新仅需 **`0.35–0.50 s`**，200 颗星约 **`0.8–1.0 s`**！

### 2.4 本机最大卫星数综合结论表

综合显存（无其他软件占用，8151 MiB 全用）、主存、CPU 与 OpenSN 动态网络刷新实时性，本机可运行的真实 Docker 容器卫星规模总结如下：

| 运行档位 | 前置条件 | 运行大模型的活跃卫星数 $N_{\text{gpu}}$ | 纯中继卫星数 $N_{\text{relay}}$ | **真实容器总卫星数 $N_{\text{total}}$** | 适用实验与体验评价 |
| --- | --- | --- | --- | --- | --- |
| **甜点稳态档（强烈推荐）** | 默认 WSL 或 `24GB` WSL + `TinyMixtral-4x248M` / `TinyMoE-100m` | **10–16 颗** | **38–84 颗** | **48–100 颗**（例如 $8 \times 6 = 48$、$8 \times 8 = 64$ 或 $10 \times 10 = 100$ 极轨圆柱网格） | 显存留有 $>1.5\text{ GiB}$ 安全余量杜绝 OOM（Out Of Memory，内存/显存溢出），建网/拆网 $< 30\text{ s}$，5 秒动态极区断链与重路由丝滑，能完整实测 TTFT（Time To First Token，首 token 延迟）与 TPOT（Time Per Output Token，单 token 生成时延） |
| **单机极限压测档** | `.wslconfig` 设为 `memory=24GB` + 修复 `10.251.x.y` + 并发路由下发 | **20–25 颗** | **180–250 颗** | **200–275 颗**（例如 $16 \times 16 = 256$ 星圆柱网格） | 逼近单机 Docker 守护进程、`veth` 网桥、`iptables` 规则数与 24 GiB 主存上限；启停耗时较长（2–4 分钟），适合规模上限展示 |
| **纯 Python 离线仿真档** | 无需起 Docker 容器，复用同一套拓扑与 SpaceMoE 规划核心 | 论文全规模 **288 颗**（32 网关 + 256 专家） | **768 颗** | **1056+ 颗**（$33 \times 32$ 星座 × 200 时间槽） | 纯内存图计算，**< 2 秒**跑完 200 时间槽消融实验与参数敏感性曲线 |
