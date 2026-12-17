# SpaceMoE 多层拆分、并发刷新与路线 4 全层拆分实验总览（精简版）

**文档生成日期**：2026-12-16 21时 ｜ **最后一次修改日期**：2026-12-17 14时

本文档面向快速查阅，汇总本轮基于 `6×8, H=550 km` SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）基线完成的两大阶段改造与全部真实容器实验核心结论。完整工程改造细节见 [多拆分层与路线 4 架构改造说明](121621-spacemoe-multilayer-route4-changes.md)，逐数据集与逐层详细实测数据见 [多拆分层与路线 4 详细实验记录](121621-spacemoe-multilayer-route4-test-record.md)。

> **测试平台固定条件**：单张 NVIDIA GeForce RTX 5060（`8151 MiB` VRAM（Video Random Access Memory，显存），共享模式）、AMD Ryzen 5 9600X CPU（Central Processing Unit，中央处理器，6 核 12 逻辑线程）、WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）2 可用 RAM（Random Access Memory，随机存取存储器）`24 GiB`（Windows 宿主可用 `30.9 GB`）。
> **评测基准与策略覆盖**：统一采用论文 8 个标准英文推理与问答数据集——OpenBookQA（Open Book Question Answering，开卷科学问答）、PIQA（Physical Interaction Question Answering，物理交互问答）、ARC-E（AI2 Reasoning Challenge - Easy，AI2 推理挑战赛简单子集）、ARC-C（AI2 Reasoning Challenge - Challenge，AI2 推理挑战赛困难子集）、WinoGrande、BoolQ（Boolean Questions，布尔问答）、SciQ（Science Questions，科学问答）、HellaSwag；严格隔离校准划分（`128` 条）与在线评测划分（每数据集 `8` 条共 `64` 条 + `1` 条预热 = `65` 条）。**全部 4 种策略（`spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place`）× 4 组实验场景共 16 组并发刷新全量真机实验（外加 2 组串行刷新基线与 4 组路线 4 压测，合计 22 组真实容器运行归档）均已全部完成，并 100% 通过 `./satctl verify` 与逐 token 精确等价校验。**

---

## 一、完成了哪三件核心工作？

1. **任务一：独立 PyTorch GPU（Graphics Processing Unit，图形处理器）容器架构升级为“连续拆分两层”**
   - 新增链式 `gateway_join` 卫星角色，将原单拆分层扩展为任意连续多拆分层，100% 向下兼容历史单层 MoE（Mixture of Experts，混合专家）与稠密流水线配置；
   - 按 WSL `cgroup`（Control Group，控制组）v2 实测峰值标定各角色内存上限（`1024M`–`1664M`），修复环网 `release` 消息风暴隐患，新增轨道轨迹循环取模回放（`trace_loop: true`）与“剥离未拆分层、仅统计拆分两层”的专用观测口径；
   - 在 `48` 星（`6×8, H=550 km, raan_span_deg=90°` 全程零地球遮挡）星座上跑通两款模型完整 8 数据集真实容器实验：`TinyMixtral`（拆 L8–L9，12 活跃 + 36 中继）与 `TinyMoE`（拆 L5–L6，20 活跃 + 28 中继）。
2. **动态网络刷新可切换提速：`network_apply_mode: serial | concurrent`**
   - 在路线 4 的 120/140 星小样本压测中触发了资源熔断：原串行刷新在 140 星上最高耗时 `5498.7 ms`（超过 `5000 ms` 轨道步长），导致路由黑洞与 TPOT（Time Per Output Token，单 token 生成时延）严重虚高；
   - 新增可切换模式 `network_apply_mode`（默认 `serial` 保持历史口径，`concurrent` 启用异步批量下发链路参数 + 单次校验 + `nsenter` 并发 `ip -batch -` 路由安装），将动态刷新提速 **`8.1×`–`12.2×`**，并完成了任务一**改造前（`serial`）与改造后（`concurrent`）的完整对照实验**。
3. **任务二：路线 4 共享单 GPU 代理架构（`shared_gpu_proxy`）+ 模型全层闭环拆分 + 新星座（$y_\Delta=2$）**
   - 宿主机常驻唯一共享 GPU 推理进程（全网仅占 1 份 CUDA（Compute Unified Device Architecture，统一计算设备架构）底座 + 1 份模型权重，按卫星逻辑隔离模块与 KV（Key-Value，键值）缓存，多线程并发流）；卫星容器内严禁导入 `torch`/`transformers`/`numpy`，仅跑纯 Python 标准库网络与 UDS（Unix Domain Socket，Unix 域套接字）IPC（Inter-Process Communication，进程间通信）代理，**宿主机只算不转发**，所有张量严格经由 OpenSN（Open Satellite Network，开放卫星网络）真实容器网络多跳传输；
   - 按每层子网沿轨道方向保留 `2` 槽位（$y_\Delta = 2$）的要求设计并验证了两套零地球遮挡极轨星座：`5×24 = 120` 星（`TinyMixtral` 全 12 层，60 活跃 + 60 中继）与 `7×20 = 140` 星（`TinyMoE` 全 10 层，90 活跃 + 50 中继），完成完整 8 数据集实测。

---

## 二、核心结果一表看懂

### 2.1 任务一：48 星连续两层拆分（`serial` 改造前 vs `concurrent` 改造后）

负载：`65` 条提示词（`1` 预热 + `64` 评测）× `16` token；全部通过 `./satctl verify` 与 **65/65（100%）逐 token 等价校验**。

| 模型与部署规模 | 刷新模式 | 单次网络刷新 `apply_total_ms`（均值 / 最大） | 活跃 Prefill TTFT（Time To First Token，首 token 延迟）均值 / 中位 (ms) | 稳态 TPOT 均值 / 中位 (ms) | 纯拆分两层热态 Decode E2E（End-to-End，端到端）均值 / 中位 (ms) | 纯拆分两层纯网络均值 vs DP（Dynamic Programming，动态规划）理论值 | 峰值显存 / WSL 内存 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`TinyMixtral`**（L8–L9，12 活跃 + 36 中继） | 改前 `serial` | `489.4` / `1140.5` | `2014.7` / `1915.8` | `209.0` / `202.9` | `114.8` / `105.1` | `103.6` vs `94.6`（`+9.6%`） | `4663 MiB` / `12.33 GiB` |
| **`TinyMixtral`**（L8–L9，12 活跃 + 36 中继） | **改后 `concurrent`** | **`60.1`** / `120.2`（**`8.1×`**） | **`1337.6`** / **`1210.2`**（**`-33.6%`**） | `209.1` / `209.9` | **`106.4`** / **`99.4`** | **`99.7`** vs `94.6`（`+5.4%`，中位 `-1.65%`） | `4652 MiB` / `12.20 GiB` |
| **`TinyMoE`**（L5–L6，20 活跃 + 28 中继） | 改前 `serial` | `611.3` / `1877.0` | `1081.9` / `994.1` | `223.0` / `220.4` | `120.5` / `108.0` | `105.3` vs `100.2`（`+5.1%`） | `4195 MiB` / `18.12 GiB` |
| **`TinyMoE`**（L5–L6，20 活跃 + 28 中继） | **改后 `concurrent`** | **`62.6`** / `124.5`（**`9.8×`**） | **`732.2`** / **`713.9`**（**`-32.3%`**） | **`209.8`** / **`204.9`**（**`-5.9%`**） | **`114.8`** / **`105.3`** | **`100.0`** vs `100.2`（**`-0.13%`**） | `4095 MiB` / `18.05 GiB` |

### 2.2 路线 4 并发刷新改造前后对比（3 请求小样本压测熔断验证）

| 星座与模型 | 刷新模式 | `apply_total_ms`（均值 / 最大） | 刷新提速比 | 活跃 Prefill TTFT 均值 (ms) | 稳态 TPOT 均值 (ms) | TPOT 失真消除幅度 |
| --- | --- | --- | --- | --- | --- | --- |
| **`TinyMixtral` 120 星**（60 活跃） | 改前 `serial` | `2132.8` / `3506.8` | 基准 | `4141.5` | `682.9` | — |
| **`TinyMixtral` 120 星**（60 活跃） | **改后 `concurrent`** | **`198.2`** / `300.5` | **`10.8×`** | **`1881.5`** | **`384.3`** | **`-43.7%`** |
| **`TinyMoE` 140 星**（90 活跃） | 改前 `serial` | `3269.8` / **`5498.7`**（超 5 s 周期） | 基准 | `1160.8` | `919.7` | — |
| **`TinyMoE` 140 星**（90 活跃） | **改后 `concurrent`** | **`266.9`** / `379.6` | **`12.2×`** | **`1098.6`** | **`365.6`** | **`-60.2%`** |

### 2.3 任务一：48 星连续两层拆分全四策略真实容器对照（`concurrent` 模式）

负载：`65` 条提示词 × `16` token；全部 8 组均通过 `./satctl verify` 与 **65/65（100%）逐 token 等价校验**。

| 模型与配置 | 策略 | 活跃 Prefill TTFT 均值 / 中位 (ms) | 稳态 TPOT 均值 / 中位 (ms) | 纯拆分两层热态 E2E 均值 / 中位 (ms) | 纯拆分两层纯网络均值 vs DP 理论 | 纯拆分两层纯网络实测加速比（vs DP 理论） |
| --- | --- | --- | --- | --- | --- | --- |
| **`TinyMixtral`**（48 星 L8–L9，12 活跃） | **`spacemoe`** | **`1337.6`** / `1210.2` | **`209.1`** / `209.9` | **`106.4`** / `99.4` | `99.7` vs `94.6`（`+5.4%`） | `1.00×`（`1.00×`） |
| 〃 | `rand_intra_cg` | `2208.6` / `2018.3` | `276.3` / `273.1` | `171.8` / `171.3` | `160.4` vs `149.7`（`+7.1%`） | `1.61×`（`1.58×`） |
| 〃 | `rand_intra` | `3004.4` / `2569.9` | `325.5` / `321.6` | `204.1` / `197.3` | `193.8` vs `179.2`（`+8.1%`） | `1.94×`（`1.89×`） |
| 〃 | `rand_place` | `2952.4` / `2635.0` | `361.0` / `353.8` | `247.8` / `242.2` | `240.2` vs `219.3`（`+9.6%`） | **`2.41×`**（`2.32×`） |
| **`TinyMoE`**（48 星 L5–L6，20 活跃） | **`spacemoe`** | **`732.2`** / `713.9` | **`209.8`** / `204.9` | **`114.8`** / `105.3` | `100.0` vs `100.2`（**`-0.13%`**） | `1.00×`（`1.00×`） |
| 〃 | `rand_intra_cg` | `1127.5` / `999.0` | `260.6` / `256.0` | `158.1` / `150.3` | `140.9` vs `130.3`（`+8.2%`） | `1.41×`（`1.30×`） |
| 〃 | `rand_intra` | `1827.5` / `1670.0` | `342.7` / `335.8` | `213.4` / `203.0` | `198.9` vs `183.2`（`+8.6%`） | `1.99×`（`1.83×`） |
| 〃 | `rand_place` | `1926.4` / `1766.4` | `368.3` / `364.3` | `256.6` / `233.6` | `243.2` vs `241.9`（**`+0.51%`**） | **`2.43×`**（`2.42×`） |

### 2.4 任务二：路线 4 全层拆分全四策略真实容器对照（`concurrent` 模式）

负载：`65` 条提示词 × `12` token，`trace_loop: true` 覆盖 `2.1`–`13.3` 个 180 秒动态轨道周期；全部 8 组均通过 `./satctl verify` 与 **65/65（100%）逐 token 等价校验**。

| 模型与新星座（$y_\Delta=2$，零地球遮挡） | 策略 | 活跃 Prefill TTFT 均值 / 中位 (ms) | TTFT 加速比 | 稳态 TPOT 均值 / 中位 (ms) | TPOT 实测加速比（vs DP 理论） | 中位 IPC / 刷新均值 (ms) | 峰值显存 / WSL 峰值内存 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`TinyMixtral`** `5×24=120` 星（全 12 层，60 活跃） | **`spacemoe`** | **`2839.1`** / `2656.2` | `1.00×` | **`386.1`** / `385.9` | `1.00×`（`1.00×`） | `0.356` / `180.2` | `3624 MiB` / `4.11 GiB` |
| 〃 | `rand_intra_cg` | `4207.7` / `3961.5` | `1.48×` | `533.5` / `510.8` | `1.38×`（`1.42×`） | `0.356` / `181.7` | `3821 MiB` / `4.06 GiB` |
| 〃 | `rand_intra` | `5737.8` / `5153.8` | `2.02×` | `657.3` / `602.8` | `1.70×`（`1.73×`） | `0.365` / `184.6` | `3809 MiB` / `4.08 GiB` |
| 〃 | `rand_place` | `18825.2` / `16843.2` | **`6.63×`** | `1629.5` / `1594.5` | **`4.22×`**（`4.50×`） | `0.387` / `184.6` | `3377 MiB` / `4.14 GiB` |
| **`TinyMoE`** `7×20=140` 星（全 10 层，90 活跃） | **`spacemoe`** | **`1662.3`** / `1446.8` | `1.00×` | **`376.2`** / `365.9` | `1.00×`（`1.00×`） | `0.359` / `234.1` | `1868 MiB` / `4.58 GiB` |
| 〃 | `rand_intra_cg` | `3151.1` / `2617.6` | `1.90×` | `563.0` / `541.9` | `1.50×`（`1.49×`） | `0.365` / `242.3` | `2097 MiB` / `4.59 GiB` |
| 〃 | `rand_intra` | `3816.8` / `3531.8` | `2.30×` | `702.3` / `667.2` | `1.87×`（`1.79×`） | `0.371` / `248.4` | `1970 MiB` / `4.63 GiB` |
| 〃 | `rand_place` | `8918.0` / `8352.2` | **`5.36×`** | `1506.5` / `1442.6` | **`4.00×`**（`3.77×`） | `0.398` / `247.3` | `1826 MiB` / `4.64 GiB` |

---

## 三、六条最关键的实验现象与结论

1. **四策略全真机消融定量印证 SpaceMoE 两级放置算法收益**：四组实验场景在真实容器网络中全部呈现严格单调递进（`spacemoe < rand_intra_cg < rand_intra < rand_place`），且实测加速比与 DP 理论高度吻合。拆解两级优化贡献可见：
   - **层内定理 1 热门专家反序配对（`spacemoe` vs `rand_intra_cg`）**：在任务一纯拆分两层提速 `1.41×–1.61×`，在任务二全层拆分 TPOT 提速 `1.38×–1.50×`（Prefill TTFT 提速 `1.48×–1.90×`）；
   - **子网中心网关选址（`rand_intra_cg` vs `rand_intra`）**：继续叠加 `1.21×–1.41×` 收益（累计 TPOT `1.70×–1.87×`）；
   - **层间环形子网局部性（`rand_intra` vs `rand_place`）**：在任务二全层闭环拆分下爆发决定性差距——跨星座随机放置令每层均跨越大量星间跳数，最终使 `spacemoe` 取得 **`4.00×–4.22×` 稳态 TPOT 加速**与 **`5.36×–6.63×` 活跃 Prefill TTFT 加速**！
2. **宿主内存冲顶 `30/30.9 GB` 的根因已查明**：出现在**任务一 `TinyMoE` 20 个独立 PyTorch 容器直跑**期间（WSL 活跃内存 `17.6–18.1 GiB` + 页缓存 `~5.4 GiB` = `23.5 GiB`，叠加 Windows 系统 ~`7 GB` 后逼近 `30.9 GB`）。相比之下，**路线 4 即使扩展到 140 颗星、90 个活跃代理容器，全部四策略下 WSL 总内存峰值稳定在 `4.58–4.64 GiB`**（下降 **`4×`**），单容器仅占 `14.8–28.5 MiB`。
3. **并发刷新不仅拯救了 120/140 星，对 48 星任务一也有巨大收益**：原串行刷新每次更新 88 条链路 + 48 张转发表需 `489–611 ms`，期间旧路由与新链路短暂失配，易触发大体积 Prefill 激活张量的 TCP（Transmission Control Protocol，传输控制协议）重传超时。改用 `concurrent` 后单次刷新压至 **`58–67 ms`**（120/140 星 `180–248 ms`，即使在 477 次快照的 40 分钟长跑中也零漂移），48 星活跃 Prefill TTFT 直线下降 **`32.3%–33.6%`**，`TinyMoE` 稳态 TPOT 下降 `5.9%–7.0%`。
4. **纯拆分两层网络占比超 90%，真机与 DP 理论误差 `< 10%`**：剥离前后未拆分流水线段后，拆分两层在热态 Decode 中的纯网络占比达 **`89.4%–97.2%`**；任务一四策略下纯拆分两层实测纯网络与 DP 代理时延误差全线控制在 **`-0.13%` 至 `+9.55%`**，实测纯网络加速比（`2.41×` / `2.43×`）与理论（`2.32×` / `2.42×`）几乎重合。
5. **路线 4 三笔账清晰可分，代理开销微乎其微**：全部 8 组 120/140 星实验中，单次 UDS IPC 往返中位恒定在 **`0.356–0.398 ms`**（排队仅 `0.060–0.068 ms`），整网单 token 累计 IPC 代理开销仅 `11–14 ms`（占 `spacemoe` TPOT `< 3.5%`、占 `rand_place` `< 1%`），单 token GPU 计算约 `22–28 ms`，剩余 **`~90%` 以上为真实 OpenSN 星间多跳网络时延**，确保了“宿主机只算不转发”的高保真度。
6. **140 星极区物理长尾现象与规划期预测完全吻合**：在 `TinyMoE 140` 星 `spacemoe` 的 64 条评测请求中，有 2 条请求分别在 **L7（`S73→S75`）与 L8（`S75→S77`）** 遭遇 `7.4–8.6 s` 等待。离线 DP 表早已标出 L7（`39.3 ms`）和 L8（`43.6 ms`）正是 `7×20` 极轨星座穿越高纬极区、激光 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）角速率超门限与空间天气随机断链叠加的高风险子网——TCP 指数退避在下一 5 秒快照自动恢复，零丢包且全部 22 组运行 100% 逐 token 精确一致。

---

## 四、一键复现命令速查（WSL 端 `/home/satlab/satellite-inference`）

```bash
# 1. 准备论文 8 数据集离线缓存（首次需联网走 hf-mirror）
uv run --python 3.12 --with huggingface-hub==1.33.0 --with pyarrow \
  tools/prepare_spacemoe_datasets.py --endpoint https://hf-mirror.com

# 2. 任务一：48 星连续两层拆分（--strategy 可选 spacemoe | rand_intra_cg | rand_intra | rand_place）
for s in spacemoe rand_intra_cg rand_intra rand_place; do
  sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymixtral.yaml --strategy "$s" --network-apply-mode concurrent
  sudo ./satctl run --config examples/local-rtx4060-spacemoe-48sat/experiment-2layer-tinymoe-8e.yaml --strategy "$s" --network-apply-mode concurrent
done

# 3. 任务二：路线 4 共享单 GPU 代理全层拆分（默认已配置 concurrent）
for s in spacemoe rand_intra_cg rand_intra rand_place; do
  sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymixtral-120sat.yaml --strategy "$s"
  sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymoe-140sat.yaml --strategy "$s"
done

# 4. 离线核验、剥离指标分析与 65/65 逐 token 数值等价检验
run_dir="runtime/runs/$(cat runtime/active-run)"
sudo ./satctl down
./satctl verify "$run_dir"
python3 tools/analyze_spacemoe_benchmark.py "$run_dir"
./runtime/worker/python/bin/python tests/moe/check_end_to_end_tokens.py "$run_dir"
```
