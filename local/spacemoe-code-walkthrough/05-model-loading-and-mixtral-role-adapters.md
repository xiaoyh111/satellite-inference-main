# 模块五：模型检查点读取、Mixtral Top-2 角色化分片加载与张量前向计算

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

在模块四把 48 个容器和 88 条虚拟激光链路全部拉起并连通网络后，[`deployment.py:start_workers()`](../../satellite-inference-main/satlab/orchestration/deployment.py#L32-L68) 立即接管，只在**活跃计算卫星**（`TinyMixtral` 为 8 颗、`TinyMoE-8e` 为 11 颗）容器内通过 `docker exec -d` 启动 `python -u -m satlab.inference.worker <node>`，完全跳过 40（或 37）颗 `relay` 纯中继星。

每个工作进程启动后，在 `Worker.__init__()`（[`worker.py:L57-L58`](../../satellite-inference-main/satlab/inference/worker.py#L57-L58)）中按如下顺序完成本地模型分片构建与 GPU（Graphics Processing Unit，图形处理器）显存加载：

```text
deployment.py:start_workers() ──(docker exec -d，仅活跃星)──► worker.py:Worker.__init__()
                                                                     │
                                                                     ▼
                                                           inference/stage.py:build_stage()
                                                                     │
                                                                     ▼
                                                           models/registry.py:load_stage()
                                                                     │
                     ┌─────────────────────┬─────────────────────────┼─────────────────────────┐
                     ▼                     ▼                         ▼                         ▼
             MixtralStage          MixtralRouterStage       MixtralExpertStage        MixtralJoinStage
           (pipeline 阶段星)          (gateway 网关星)         (expert 专家星)           (join 合并星)
                     └─────────────────────┴─────────────────────────┴─────────────────────────┘
                                                       │
                                                       ▼
                                         models/loader.py:Weights.load()
                                    (safetensors 按需直读对应张量到 CUDA 显卡)
```

- **上游输入**：容器内只读挂载的模型目录（`/model` 或 `/checkpoint/snapshots/<rev>`）、`/state/scenario.json` 中的 `roles`、`layers`、`stage_order`、`moe`、`dtype`、`max_context`。
- **下游输出**：常驻 GPU 显存的角色化推理引擎实例 `self.stage`，以及写入 `/tmp/satellite.ready` 与 `inference-events.jsonl` 的 `ready` 事件（包含实际显存权重字节数和容器内部 `cgroup`（Control Group，控制组）v2 实测配额）。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **真正的“零冗余”按键分片加载**：每颗卫星容器只从 `safetensors` 文件里读取自己负责的那几层（或单个专家的 `w1/w2/w3` 矩阵）并直接搬入 CUDA（Compute Unified Device Architecture，统一计算设备架构）显存，不加载整模型再裁剪。这使得 8–11 个容器共享单张 8 GB RTX 5060 显卡时，总权重显存严格等于单份模型权重大小（`TinyMixtral` 仅 `1337.2 MiB`，`TinyMoE-8e` 仅 `191.5 MiB`）。
2. **兼容 `transformers 5.x` 的 Mixtral Top-$K$ 角色化拆分**：新版 `transformers`（WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）环境为 `5.17.0`）移除了旧版独立类 `MixtralBlockSparseTop2MLP` 而改为融合张量存储 `MixtralExperts`，但 Hugging Face 开源权重文件仍按独立键 `model.layers.{l}.block_sparse_moe.experts.{i}.{w1,w2,w3}.weight` 存放。本模块手写轻量的 `MixtralExpertMLP` 与 `LocalMixtralSparseMoeBlock`，既复用官方 `MixtralAttention`、`MixtralRMSNorm`、`MixtralRotaryEmbedding`、`MixtralTopKRouter`，又彻底解耦上游 API（Application Programming Interface，应用程序编程接口）变动。
3. **单层拆分与整层计算 100% 数值等价**：拆分层在数学上严格保持与未拆分整层相同的算子顺序（`input_layernorm → self_attn → residual add → post_attention_layernorm → Top-K gate → SwiGLU experts → weighted sum → residual add`），实测分布式与单进程误差 `max_abs_diff = 0.0`。
4. **控制面与计算依赖解耦**：[`models/registry.py`](../../satellite-inference-main/satlab/models/registry.py#L1-L33) 在宿主控制器进程中仅提供纯 Python 的 `adapter_type(metadata)` 校验，绝不导入 `torch` 或 `transformers`；直到进入容器工作进程调用 `load_stage()` 时才用 `import_module()` 延迟导入适配器。

### 2.2 明确不做什么

- 不负责网络收发、请求排队与多专家同步等待（那是模块六 `worker.py` 与 `scheduler.py` 的职责）；
- 不支持滑窗注意力小于 `max_context` 的截断缓存（遇到时显式抛出异常提示）。

---

## 3. 源码级实现详解

### 3.1 活跃卫星工作进程拉起与环境变量注入：[`satlab/orchestration/deployment.py:start_workers()`](../../satellite-inference-main/satlab/orchestration/deployment.py#L32-L68)

1. **精准过滤中继星（L34–L35）**：
   `active_nodes = [n for n in NODES if roles.get(str(n), "pipeline") != "relay"]`。
   48 星中只有 8（或 11）个编号进入 `active_nodes`，其余 40（或 37）个 `relay` 容器自始至终保持安静的 `/bin/sleep infinity`。
2. **逐星线程与 CUDA 内存环境变量（L48–L59）**：
   - 读取 `satellite_limits[str(n)]["cpu_threads"]` 注入 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`SATLAB_CPU_THREADS`（`worker.py:L334` 入口处同步调用 `torch.set_num_threads(...)`）；
   - 设置 `HF_HUB_OFFLINE="1"`（完全离线）、`CUDA_MODULE_LOADING="LAZY"`（按需延迟加载 CUDA 内核，大幅降低 8–11 个进程并发初始化显存峰值）、`PYTORCH_ALLOC_CONF="expandable_segments:False"`（WSL 2 下稳定显存分配器）、`LD_LIBRARY_PATH="/usr/lib/wsl/lib"` 与 `CUDA_VISIBLE_DEVICES=CFG["gpus"][n-1]`；
   - 以 `docker exec -d` 后台拉起 `exec <python> -u -m satlab.inference.worker <n> >> /state/logs/S<n>.log 2>&1`。
3. **带快速失败检测的就绪等待（L60–L67）**：
   - `ready()` 轮询每个活跃容器：一旦某容器日志已生成但进程 `pgrep` 已退出，立即截断输出最后 `2200` 字符报错终止，不傻等 600 秒超时；
   - 全部活跃星写出 `/tmp/satellite.ready` 且入口控制套接字 `/state/submit.sock` 创建完毕后，才宣告部署就绪。

### 3.2 零整模型拷贝的 `safetensors` 按需加载：[`satlab/models/loader.py`](../../satellite-inference-main/satlab/models/loader.py#L8-L27) & [`checkpoint.py`](../../satellite-inference-main/satlab/models/checkpoint.py#L6-L27)

- **`Weights.__init__(root)`（L9–L16）**：优先读取分片索引 `model.safetensors.index.json` 获取 `{tensor_name: shard_filename}` 映射表；单文件检查点则仅打开文件头列出键名，**不加载任何权重数据**；
- **`Weights.load(module, prefix, dtype, fallback=None)`（L18–L27）**：
  - 只遍历当前小模块 `module.state_dict()` 需要的张量键（例如某专家星只包含 `w1.weight`、`w2.weight`、`w3.weight` 三个键）；
  - 用 `safe_open(...).get_tensor(key).to(device="cuda", dtype=dtype)` 直接内存映射读取并转换精度（BF16（Brain Floating Point 16，16 位脑浮点数）），通过 `module.load_state_dict(state, assign=True)` 原地替换空参数（避免先在 CPU（Central Processing Unit，中央处理器）分配双倍内存再拷贝），最后设为 `.eval()` 模式；
  - `fallback` 参数用于支持 `tie_word_embeddings=True` 时 `lm_head` 复用 `model.embed_tokens.weight`。
- **`checkpoint.py:weight_sizes()`（L6–L27）**：供规划器在不加载权重、不导入 PyTorch 的前提下，仅用 `struct.unpack("<Q", f.read(8))` 解析 `safetensors` 头部 JSON（JavaScript Object Notation，JavaScript 对象表示法）精确核算每层与首尾嵌入层字节数。

### 3.3 `MixtralForCausalLM` 四类角色适配器详解：[`satlab/models/adapters/mixtral.py`](../../satellite-inference-main/satlab/models/adapters/mixtral.py#L1-L288)

首先通过 `_prepare_mixtral_config()`（L14–L24）读取 `config.json`、强制 `c._attn_implementation = "eager"`（确保自定义显式因果掩码与 `DynamicCache` 行为跨版本稳定），并在 `sliding_window >= max_context` 时关闭滑窗截断。随后定义了 2 个基础子模块与 4 个角色阶段类：

#### 基础子模块
1. **`MixtralExpertMLP`（L27–L37）**：标准 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）前馈网络，三个无偏置线性层 `w1`、`w2`、`w3` 精确对应检查点键 `block_sparse_moe.experts.{i}.{w1,w2,w3}.weight`，前向公式：
   $$\text{MLP}(x) = W_2\big(\text{SiLU}(W_1 x) \odot (W_3 x)\big)$$
2. **`LocalMixtralSparseMoeBlock`（L40–L62）**：用于**未拆分**的本地 MoE（Mixture of Experts，混合专家）层（例如 `TinyMixtral` 的 L1–L8 和 L10–L12）。调用官方 `MixtralTopKRouter` 得到 `(logits, scores, indices)`（Top-2 下 `scores` 和 `indices` 形状均为 `[n_tok, 2]`），遍历本地所有专家，用 `torch.where(indices == expert_index)` 抽出路由到该专家的 token 行与槽位，再通过 `output.index_add_(0, tokens, expert_out * scores[tokens, slots, None])` 累加加权输出。

#### 四类分布式角色阶段类

| 角色类（行号） | 承担角色 | 加载的权重子集 | `step` 输入 → 输出 | 维护 KV（Key-Value，键值）缓存？ |
| --- | --- | --- | --- | :---: |
| **`MixtralStage`**（L92–L150） | 普通连续流水线段（`pipeline`），如 `S25`(L1–L4)、`S27`(L5–L8) | 区间 `self.indices` 内的完整 `MixtralLayer`；若 `rank==1` 额外加载 `embed_tokens`；若 `rank==last` 额外加载 `norm` + `lm_head` | 首段收 token ID 列表；中间段收原始 `uint8` 字节流 → 非末段返回 `uint8` 字节流；末段返回贪心 `argmax` 整型 token ID | 是（`self.cache[rid] = (pos, DynamicCache)`） |
| **`MixtralRouterStage`**（L153–L204） | 拆分层网关星（`gateway`），如 `S29`(仅 L9) | 仅加载第 `moe.layer - 1` 层的 `self_attn`、`input_layernorm`、`post_attention_layernorm` 与 `block_sparse_moe.gate`（**不加载任何专家权重**） | 收上一阶段隐藏态字节流 → 执行自注意力与残差相加得 `hidden`，再过 `post_attention_layernorm` 得 `z`，送入 `gate` 得 `(scores, indices)`，返回四元组 `(hidden, z, scores, indices)` | 是（保存拆分层注意力 KV） |
| **`MixtralExpertStage`**（L264–L282） | 专家星（`expert`），如 `S22/S30/S37/S21`（单专家） | 仅加载 `model.layers.{layer}.block_sparse_moe.experts.{expert}` 的单个 `MixtralExpertMLP`（`TinyMixtral` 单专家仅约 **`24 MiB`**！） | `expert_step(data, count, hidden)` 收 `[count, hidden]` 字节流 → 执行 `self.mlp(x)` → 返回同形状字节流 | **否**（专家 FFN（Feed-Forward Network，前馈网络）无状态） |
| **`MixtralJoinStage`**（L207–L261） | 合并与后段延续星（`join`），如 `S31`(L10–L12) | 加载 `gateway` 之后的连续若干个完整 `MixtralLayer`；若为末段（如 48 星示例中的 `S31` / `S29`）同时加载 `norm` + `lm_head` | `join_step(rid, pos, n, x)` 直接接收模块六合并好的 GPU 张量 `x = hidden + Σ w·y` → 顺序执行后续解码层 → 若为末段直接返回下一个贪心 token ID | 是（保存后段解码层 KV） |

#### 值得注意的细节实现
- **字节流零拷贝序列化（L136, L150, L280, L282）**：因为 NumPy 原生不支持 `bfloat16`，张量在转网络字节前先做 `.contiguous().view(torch.uint8).cpu().numpy().tobytes()`；接收端用 `torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(...)` 按位原样还原为 `bfloat16`，全程零精度损失！
- **严格 KV 位置推进校验（L126–L132）**：每次 `step()` 都检查 `expected == pos`（Prefill 必须 `pos == 0` 且 `rid` 不重复；Decode 必须连续递增），杜绝因乱序或重传导致的隐性缓存错位。
- **RoPE（Rotary Position Embedding，旋转位置编码）与因果掩码（L137–L143）**：Prefill（`n > 1`）构造 `[1, 1, n, pos + n]` 上三角负无穷掩码；Decode（`n == 1`）因新 token 关注全部历史 KV，`mask = None` 直接免除掩码构造开销。

---

## 4. 实际运行效果与真实产物样例

在 48 星 `TinyMixtral-4x248M-MoE` 真实运行（`20261215T092826Z-48s-edb85e62`）中，8 颗活跃卫星加载完毕后上报的 `ready` 事件权重分布如下（40 颗 `relay` 无进程、无 `ready` 事件）：

| 卫星 | 角色 | 承载层 / 专家 | `weight_bytes`（精确加载权重） | 容器 `cgroup` 实测（`cpu.max` / `memory.max` / 核 / 线程） |
| --- | --- | --- | ---: | --- |
| `S25` | `pipeline` (rank 1) | `embed` + L1–L4 | `466.55 MiB` | `5050 / 5000`, `2 GiB`, 1 核, `1` 线程 |
| `S27` | `pipeline` (rank 2) | L5–L8 | `404.05 MiB` | `5050 / 5000`, `2 GiB`, 1 核, `1` 线程 |
| `S29` | `gateway` (rank 3) | 仅 L9 `attn + gate` | `5.01 MiB` | `5050 / 5000`, `2 GiB`, 1 核, `1` 线程 |
| `S22, S30, S37, S21` | `expert` (E0–E3) | 各仅 1 个 L9 FFN | **各 `24.00 MiB`**（`25165824 B`） | `5050 / 5000`, `2 GiB`, 1 核, `1` 线程 |
| `S31` | `join` (rank 4, last) | L10–L12 + `norm + head` | `365.54 MiB` | `5050 / 5000`, `2 GiB`, 1 核, `1` 线程 |
| 其余 40 颗星 | `relay` | 无 | **`0 B`** | 未启动 worker，`128 MiB` 容器上限，`0 MiB` 显存 |

- **总权重合计**：`1337.16 MiB`（与单份模型完全一致，零重复加载）；
- **单步实测算力**：热态解码阶段每个专家星 `expert_step` 计算中位耗时仅 **`0.58 ms`**（区间 `0.49–0.89 ms`），流水线段前向仅 **`4.99–7.85 ms`**。

---

## 5. 常见疑问解答（FAQ）

1. **为什么 8 个活跃进程总权重才 `1.31 GiB`，但 `nvidia-smi` 显示总显存占用了 `~4.95 GiB`（`4946–4960 MiB`）？**
   因为每个独立的 Linux 容器进程都会初始化一份自己的 CUDA 上下文、PyTorch 算子库与缓存池（在 RTX 5060 + PyTorch 2.13 + `CUDA_MODULE_LOADING=LAZY` 下每个进程固定基础开销约 `450 MiB`）。`8 × 450 MiB + 1.31 GiB ≈ 4.9 GiB`，再加上 KV 缓存与激活缓冲区恰为实测的 `~4.95 GiB`。这也反向说明：如果没有模块四的零显存 `relay` 设计，48 个进程单是 CUDA 上下文就会消耗 `~22 GiB` 显存，远超 8 GB 物理上限。
2. **为什么 `MixtralStage` 里 `layers` 参数和 `ready` 事件中的 `layers` 是从 0 开始，而配置文件 `moe.layer` 是从 1 开始？**
   配置文件和论文习惯用 1-based（例如 12 层模型的第 9 层写 `moe.layer: 9`）；PyTorch 内部权重键 `model.layers.8.*` 是 0-based。因此适配器在构造时做 `self.layer = cfg["moe"]["layer"] - 1`，而在上报 `ready` 事件的 `layer` 字段时（[`worker.py:L318-L319`](../../satellite-inference-main/satlab/inference/worker.py#L318-L319)）会再 `+1` 转回 1-based 以便与 `partition-plan.json` 严格对齐。
3. **为什么不直接用 `transformers` 里的 `MixtralForCausalLM` 整类而是自己拼 `MixtralLayer`？**
   官方整类默认把所有 12 层全部实例化并一次性加载整模型权重，而且无法把第 9 层的 `self_attn`、`gate`、4 个 `experts` 和残差合并拆散到 6 个不同容器进程里跨 TCP（Transmission Control Protocol，传输控制协议）执行。自定义四类角色适配器既能复用官方精确的注意力与旋转位置编码实现，又能按张量粒度精准切分权重与数据流。
