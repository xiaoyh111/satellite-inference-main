# MoE 手动校验脚本

这些是**手动运行的 WSL/GPU 校验脚本**，不是 pytest 自动收集的单元测试。它们依赖本机的 `runtime/worker/python` 环境和 `models/Huihui-MoE-1B-A0.6B-SFT`。

在 WSL 工程根目录执行（`~/satellite-inference`）：

```bash
# 不依赖 GPU：检查配置、角色、阶段、专家分配
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_plan.py

# 不依赖 GPU：用合成事件检查 verify 的 MoE 口径
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_verify.py

# 需要 GPU/权重：随机初始化单层前向
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_forward.py

# 需要 GPU/权重：本地 L14 与 A + 3 专家 + J 的数值等价
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_layer_equivalence.py

# 需要 GPU/权重：真实加载 A/专家/J 三个 stage 并跑一次
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_stage_loading.py
```

运行结果分析：

```bash
PYTHONPATH=. runtime/worker/python/bin/python tools/analyze_moe_run.py runtime/runs/<run-id>
```

这些脚本的路径都相对工程根目录解析，不再依赖 `local/`。
