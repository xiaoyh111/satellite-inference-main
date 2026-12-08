# 九星 MoE 单层专家并行示例（T1-12 / T2-12）

本示例在 `Qwen3Moe` 小模型上只拆第 14 层：

- S3 只承载 L14 的 self-attention、两个 LayerNorm 和 router；
- S4/S5/S6 分别承载 L14 的 3 个 FFN 专家；
- S7 接收 S3 的残差 `h` 与 S4–S6 的专家结果，合并后计算 L15–L19；
- S1/S2 承载 L1–L13，S8/S9 承载 L20–L28；
- 9 颗星组成 12 条物理相邻边的 3×3 网格：中心 J、北 A、西/南/东三个专家、左上/右上 pre、左下/右下 post。

T1-12 静态；T2-12 在约 100 秒断开 S3–S7（A→J），A→J 变 3 跳，A→E1 变 4 跳。

## 文件

| 文件 | 用途 |
| --- | --- |
| `experiment.yaml` | T1-12 静态拓扑主实验 |
| `experiment-dynamic.yaml` | T2-12 动态拓扑；S3–S7 在约 100 秒断开 |
| `experiment-hetero.yaml` | 九星 CPU/主存/网络带宽与延时异构对照实验（单张共享 GPU） |
| `constellation.yaml` / `constellation-dynamic.yaml` | T1/T2 轨道与 12 条边 |
| `requests.jsonl` / `requests-switch.jsonl` | 3 条短请求 / 加一条 95 秒到达的长请求 |
| `node_profiles.yaml` | 合成规划参数，S3/S4–S6 单独覆盖 |

模型需要先下载到 `models/Huihui-MoE-1B-A0.6B-SFT`（约 2.26 GB）：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download \
  huihui-ai/Huihui-MoE-1B-A0.6B-SFT \
  --revision f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0 \
  --local-dir models/Huihui-MoE-1B-A0.6B-SFT
sha256sum -c examples/local-rtx4060-moe-9sat-ep/checkpoint.sha256
```

## 运行

```bash
./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
./satctl orbit --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml --duration 120 --step 5
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
```

T2-12：

```bash
./satctl plan --config examples/local-rtx4060-moe-9sat-ep/experiment-dynamic.yaml
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment-dynamic.yaml
```

T2 的 S3–S7 在约 100 秒后断开；A→J 从 1 跳变 3 跳，A→E1 从 2 跳变 4 跳。可先用 `sudo ./satctl cut --link 3 7` 做确定性版本。

## 本机结果

- T1-12 `20261203T045147Z-9s-8f4a676e`：3 请求、34 token，`mean_ttft_ms=100361.9`（冷启动）、`mean_request_tpot_ms=199.2`；预热后 TTFT 188.6 ms、TPOT 110.2 ms。
- T2-12 `20261203T045516Z-9s-7421cf6c`：4 请求、162 token（含 128-token 长请求），`mean_ttft_ms=83758.2`（冷启动）、`mean_request_tpot_ms=213.1`；长请求 TTFT 23.4 s、TPOT 108.0 ms。
- 两次 `verify` 均通过；T2 的路由快照从 12 条边变为 11 条，S3–S7 断开。
