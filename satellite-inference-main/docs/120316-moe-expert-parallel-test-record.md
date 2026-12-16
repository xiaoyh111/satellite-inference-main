# MoE 专家并行测试记录

**文档生成日期**：2026-12-03 16时 ｜ **最后一次修改日期**：2026-12-03 19时

本记录覆盖 MoE（Mixture of Experts，混合专家）专家并行在 2026-12-03 重新执行的一轮测试：T1/T2 于 16:25–16:31（Asia/Shanghai）完成，端到端 token 对照于同日晚间补跑。测试时代码提交为 `5884c25`。

## 1. 环境

| 项目 | 值 |
| --- | --- |
| 运行环境 | WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）Ubuntu-26.04 |
| GPU（Graphics Processing Unit，图形处理器） | NVIDIA GeForce RTX 5060，8 GB |
| 模型 | `huihui-ai/Huihui-MoE-1B-A0.6B-SFT`，revision `f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0` |
| 架构 | Qwen3Moe，28 层，每层 3 专家，top-1 路由 |
| 权重 | bfloat16，约 2.25 GB |
| 容器 | 9 个 OpenSN 卫星容器 |
| 部署 | S3=A，S4–S6=E0–E2，S7=J；T1-12 静态，T2-12 动态 |

## 2. 手动校验脚本

命令均在 WSL 工程根目录执行：

```bash
cd ~/satellite-inference
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_plan.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_verify.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_forward.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_layer_equivalence.py
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_stage_loading.py
```

| 检查 | 结果 | 关键输出 |
| --- | --- | --- |
| `check_plan.py` | 通过 | 9 星、6 个流水线阶段、3 个专家；`roles` 与 `expert_stages` 正确 |
| `check_verify.py` | 通过 | 合成事件：9 星、3 专家、1 请求、2 token、10 forward、2 route、2 combine、4 expert、1 快照 |
| `check_forward.py` | 通过 | 输出 `torch.Size([1, 8, 1024])` |
| `check_layer_equivalence.py` | 通过 | 专家 token 计数 `[3, 3, 2]`；`max abs diff = 0.0`；`mean abs diff = 0.0` |
| `check_stage_loading.py` | 通过 | router 输出 `[1,8,1024]`、scores/indices `[8,1]`；join 输出 16384 字节 |

其中 `check_layer_equivalence.py` 重新验证了真实权重下：

```text
本地 L14（第 14 层） == S3 attention/router + S4/S5/S6 专家 + S7 合并
```

`max abs diff` 为 0.0，说明拆分后数值路径与本地层一致。

## 3. T1-12 完整运行

命令：

```bash
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
```

运行 ID：

```text
20261203T082544Z-9s-64c0d457
```

`verify` 结果：

| 指标 | 值 |
| --- | --- |
| 卫星数 / 专家数 | 9 / 3 |
| 请求数 / token 数 | 3 / 34 |
| forward | 170 |
| `moe_route` | 34 |
| `moe_combine` | 34 |
| `expert_forward` | 40 |
| 路由快照 | 25 |

`metrics.json`：

| 指标 | 值 |
| --- | --- |
| mean TTFT（Time To First Token，首 token 延迟） | 95479.0 ms |
| mean TPOT（Time Per Output Token，单 token 生成时延） | 195.0 ms |

请求级结果：

| 请求 | prompt token | 生成 token | TTFT | TPOT |
| --- | --- | --- | --- | --- |
| 写出三个质数 | 17 | 12 | 88963.8 ms | 259.2 ms |
| 用一句话介绍月球 | 18 | 16 | 105504.5 ms | 226.0 ms |
| 中国的首都是哪里 | 17 | 6 | 91968.7 ms | 99.9 ms |

附加统计：

- 专家负载 S4/S5/S6：15 / 11 / 14；
- `moe_route.dispatch_ms` 均值/最大：467.8 / 15770.3 ms；
- `moe_route.ack_wait_ms` 均值/最大：776.0 / 12792.8 ms；
- `moe_combine.wait_ms` 均值/最大：296.6 / 8460.5 ms；
- `moe_combine.combine_ms` 均值/最大：99.5 / 3370.3 ms；
- 路由快照 0 和 24 都是 12 条边，S3–S7 保持连通。

## 4. T2-12 动态运行

命令：

```bash
sudo ./satctl run --config examples/local-rtx4060-moe-9sat-ep/experiment-dynamic.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
```

运行 ID：

```text
20261203T082901Z-9s-81691f86
```

`verify` 结果：

| 指标 | 值 |
| --- | --- |
| 卫星数 / 专家数 | 9 / 3 |
| 请求数 / token 数 | 4 / 162（含 128-token 长请求） |
| forward | 810 |
| `moe_route` | 162 |
| `moe_combine` | 162 |
| `expert_forward` | 170 |
| 路由快照 | 25 |

`metrics.json`：

| 指标 | 值 |
| --- | --- |
| mean TTFT | 74506.7 ms |
| mean TPOT | 178.3 ms |

请求级结果：

| 请求 | prompt token | 生成 token | TTFT | TPOT |
| --- | --- | --- | --- | --- |
| 写出三个质数 | 17 | 12 | 88435.1 ms | 253.7 ms |
| 用一句话介绍月球 | 18 | 16 | 104944.5 ms | 216.0 ms |
| 中国的首都是哪里 | 17 | 6 | 91343.4 ms | 120.2 ms |
| 长请求 | 20 | 128 | 13303.9 ms | 123.4 ms |

切换证据：

| 快照 | 边数 | S3–S7 |
| --- | --- | --- |
| 0 | 12 | 连通 |
| 24 | 11 | 断开 |

长请求在断链后的尾部统计：

- `moe_route.ack_wait_ms` 末 4 步：18.4 / 18.6 / 13.2 / 13.0 ms；
- `moe_combine.wait_ms` 末 4 步：5.7 / 5.8 / 0.6 / 0.5 ms；
- 没有出现 worker 失败。

附加统计：

- 专家负载 S4/S5/S6：85 / 51 / 34；
- `moe_route.dispatch_ms` 均值/最大：103.7 / 16226.7 ms；
- `moe_route.ack_wait_ms` 均值/最大：174.8 / 12467.3 ms；
- `moe_combine.wait_ms` 均值/最大：63.9 / 8543.4 ms；
- `moe_combine.combine_ms` 均值/最大：21.2 / 3378.1 ms。

## 5. 端到端 token 对照

单层数值等价只覆盖 L14。为了验证“整条分布式推理是否和本地推理一致”，新增并执行：

```bash
PYTHONPATH=. runtime/worker/python/bin/python tests/moe/check_end_to_end_tokens.py runtime/runs/<run-id>
```

参考模型：

- 用同一个 `Huihui-MoE-1B-A0.6B-SFT` checkpoint；
- 在单进程里加载完整 28 层（`Qwen3MoeStage(1, {"layers": [28]})`）；
- 使用与分布式调度相同的 chat template、EOS 集合和贪心解码；
- 对分布式 `responses.jsonl` 里的每个 prompt，逐 token 比较。

结果：

| 运行 | 请求数 | token 对照 |
| --- | --- | --- |
| T1-12 `20261203T082544Z-9s-64c0d457` | 3 | 3/3 完全一致 |
| T2-12 `20261203T082901Z-9s-81691f86` | 4 | 4/4 完全一致（含 128-token 长请求） |

例如 T1 的“中国的首都是哪里？”两边都是：

```text
[105538, 59975, 100132, 68990, 1773, 151645]
```

T2 的 128-token 长请求也逐 token 一致。

这个对照说明：分布式 A + 3 专家 + J 的 EP 路径没有改变贪心生成的 token 序列。需要说明的是，参考模型使用的是同一份 checkpoint 和同一套自定义 MoE 适配器，不是独立的 Hugging Face `generate` 实现；它验证的是“分布式执行与本地执行一致”，不是第三方 SFT 模型的事实正确性或文本质量。人工质量评估不在本轮范围内。

## 6. 旧稠密回归

命令：

```bash
./satctl verify runtime/runs/20261130T022052Z-7s-c597c0f1
```

结果：

| 指标 | 值 |
| --- | --- |
| 卫星数 / 专家数 | 7 / 0 |
| 请求数 / token 数 | 3 / 31 |
| forward | 217 |
| 路由快照 | 25 |

旧七星稠密运行仍能通过当前 `verify`，说明 MoE 改造没有破坏原路径。

## 7. 结论

- 单层数值等价：通过，`max abs diff = 0.0`。
- 端到端 token 对照：T1 3/3、T2 4/4 完全一致（参考为同 checkpoint 的单进程全 28 层贪心解码）。
- T1-12：通过，9 星、34 token、34 次 route/combine。
- T2-12：通过，9 星、162 token、162 次 route/combine；S3–S7 在快照之间从 12 边变 11 边。
- 旧七星稠密：通过。
- 本轮 T1/T2 的 mean TTFT 仍包含 9 个进程的冷启动，不能当作稳态性能；本轮没有重新执行预热对照。

## 8. 相关文档

- [MoE 专家并行设计](120315-moe-expert-parallel-design.md)
- [MoE 专家并行改造说明](120313-moe-expert-parallel-changes.md)
- [手动校验脚本说明](../tests/moe/README.md)
- [九星示例 README](../examples/local-rtx4060-moe-9sat-ep/README.md)
