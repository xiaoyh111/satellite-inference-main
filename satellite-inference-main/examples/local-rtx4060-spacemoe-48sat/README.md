# 48 星极轨圆柱网格 SpaceMoE 真实容器推理示例

本示例在 **48 颗真实 OpenSN 卫星容器**（6 个轨道面 × 每轨 8 颗星，轨道高度 `550 km` 对齐原论文、倾角 `87.0°`、RAAN（Right Ascension of the Ascending Node，升交点赤经）区域跨度 `90.0°`，含反向旋转接缝的极轨 LEO（Low Earth Orbit，低地球轨道）圆柱网格，88 条双工激光候选链路且全程零地球遮挡，建链距离门限 `6000 km`，启用 PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）LoS（Line-of-Sight，视距）角速率阈值 `0.10 deg/s` 与空间天气伯努利存活率 `0.95`）上，部署轻量级 Top-2 少层数 MoE（Mixture of Experts，混合专家）模型，并支持通过 `--strategy` 一键切换论文中的四组放置策略（`spacemoe`、`rand_intra_cg`、`rand_intra`、`rand_place`）：

- **主实验（`experiment.yaml`）**：采用 `Isotonic/TinyMixtral-4x248M-MoE`（12 层、4 专家/层、Top-2 路由，BF16（Brain Floating Point 16，16 位脑浮点数）约 1.40 GB），按 `layers: [4, 4, 1, 3]` 拆第 9 层（**8 颗活跃 GPU（Graphics Processing Unit，图形处理器）卫星 + 40 颗零 VRAM（Video Random Access Memory，显存）`relay` 纯中继卫星 = 48 颗卫星**）。
- **8 专家扩展实验（`experiment-tinymoe-8e.yaml`）**：采用 `FlameF0X/TinyMoE-100m-2x8-ultrachat`（10 层、8 专家/层、Top-2 路由，约 0.20 GB），按 `layers: [4, 1, 5]` 拆第 5 层（**11 颗活跃 GPU 卫星 + 37 颗零显存 `relay` 纯中继卫星 = 48 颗卫星**，单层拓扑与论文 LLaMA-MoE-3.5B 的 $I=8, K=2$ 完全一致）。

## 模型下载与校验

```bash
# 1) Isotonic/TinyMixtral-4x248M-MoE (12L, 4E, Top-2, ~1.40 GB)
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download \
  Isotonic/TinyMixtral-4x248M-MoE \
  --revision 1e3516176a6279ce93923060fcad848dc043af79 \
  --local-dir models/TinyMixtral-4x248M-MoE
sha256sum -c examples/local-rtx4060-spacemoe-48sat/checkpoint-tinymixtral.sha256

# 2) FlameF0X/TinyMoE-100m-2x8-ultrachat (10L, 8E, Top-2, ~0.20 GB)
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download \
  FlameF0X/TinyMoE-100m-2x8-ultrachat \
  --revision b48908dcb449d033a488597fb0561e4bd9a1646a \
  --local-dir models/TinyMoE-100m-2x8-ultrachat
sha256sum -c examples/local-rtx4060-spacemoe-48sat/checkpoint-tinymoe.sha256
```

## 规划与端到端实跑

```bash
cfg=examples/local-rtx4060-spacemoe-48sat/experiment.yaml

# 对比四组策略的离线放置计划与代理时延
./satctl plan --config "$cfg" --strategy spacemoe
./satctl plan --config "$cfg" --strategy rand_intra_cg
./satctl plan --config "$cfg" --strategy rand_intra
./satctl plan --config "$cfg" --strategy rand_place

# 运行 48 星真实容器实验并离线核验
sudo ./satctl run --config "$cfg" --strategy spacemoe
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_end_to_end_tokens.py "$run_dir"
sudo ./satctl down
```
