# 路线 4：共享单 GPU 代理全层拆分示例（120 星 / 140 星）

**文档生成日期**：2026-12-16 21时 ｜ **最后一次修改日期**：2026-12-16 21时

本目录提供 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）**路线 4（`execution_mode: shared_gpu_proxy`）**的完整配置，用于在一张 8 GB 消费级显卡与 24 GiB WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）内存内运行与论文第 IV 节 100% 同构的**模型全层闭环拆分**（所有解码层全部拆分，不存在未拆分普通流水线段）。

## 架构要点与实验纪律

- **宿主机唯一共享 GPU（Graphics Processing Unit，图形处理器）推理进程**：常驻单张显卡，全网仅占 1 份 CUDA（Compute Unified Device Architecture，统一计算设备架构）底座与 1 份完整模型权重，内部按卫星编号严格逻辑隔离各星子模块与 KV（Key-Value，键值）缓存，支持多线程 + 按需 CUDA Stream 并发算子执行；
- **卫星容器纯 Python 标准库代理**：所有活跃计算卫星容器不挂载 `/dev/dxg`、严禁导入 `torch`/`transformers`/`numpy`，仅通过宿主机 UDS（Unix Domain Socket，Unix 域套接字）IPC（Inter-Process Communication，进程间通信）调用算子，单容器内存峰值仅 `14–29 MiB`；
- **只算不转发纪律**：宿主机引擎绝不在进程内部跨星短路传递张量；每颗卫星容器算完必须取回输出字节流，再由该容器通过 OpenSN（Open Satellite Network，开放卫星网络）真实 Linux 网络命名空间与动态星间路由转发至下一跳容器。

## 文件清单与新星座规格（$y_\Delta = 2$，零地球遮挡）

| 文件 | 用途 | 关键参数 |
| --- | --- | --- |
| `host-proxy.yaml` | 路线 4 宿主机与轻容器限额 | `execution_mode: shared_gpu_proxy`，`proxy_limits: 128M`，`relay_limits: 64M` |
| `network.yaml` | 动态空间激光链路与并发刷新 | `network_apply_mode: concurrent`，`max_los_angular_rate_deg_s: 0.12`，`space_weather_survival_prob: 0.95` |
| `constellation-5x24-120sat.yaml` | `TinyMixtral` 12 层全拆分星座 | `5×24 = 120` 星（`60` 活跃 + `60` 中继），$H=550\text{ km}, i=87^\circ$、RAAN（Right Ascension of the Ascending Node，升交点赤经）跨度 `75°`、$F=2$、$y_\Delta=2$，216 条链路零遮挡 |
| `constellation-7x20-140sat.yaml` | `TinyMoE` 10 层全拆分星座 | `7×20 = 140` 星（`90` 活跃 + `50` 中继），$H=550\text{ km}, i=87^\circ$、RAAN 跨度 `105°`、$F=2$、$y_\Delta=2$，260 条链路零遮挡 |
| `workload-8bench-12tok.yaml` | 论文 8 数据集评测负载 | `1` 预热 + `64` 评测（每数据集 `8` 条）× `12` token |
| `experiment-tinymixtral-120sat.yaml` | 120 星全 12 层实验入口 | `moe.layers: all`，`layers: auto`，`trace_loop: true`，`workload_pacing: sequential` |
| `experiment-tinymoe-140sat.yaml` | 140 星全 10 层实验入口 | `moe.layers: all`，`layers: auto`，`trace_loop: true`，`workload_pacing: sequential` |

## 运行与核验命令（WSL 端 `/home/satlab/satellite-inference`）

```bash
# 1. 离线规划校验（普通用户可执行）
./satctl plan --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymixtral-120sat.yaml
./satctl plan --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymoe-140sat.yaml

# 2. 端到端真实容器评测（默认使用 network_apply_mode: concurrent）
sudo ./satctl run --config examples/local-rtx4060-spacemoe-fullsplit/experiment-tinymixtral-120sat.yaml
run_dir="runtime/runs/$(cat runtime/active-run)"
sudo ./satctl down

# 3. 离线一致性审计、三笔账与分数据集统计、65/65 逐 token 等价校验
./satctl verify "$run_dir"
python3 tools/analyze_spacemoe_benchmark.py "$run_dir"
./runtime/worker/python/bin/python tests/moe/check_end_to_end_tokens.py "$run_dir"
```

更多架构细节与完整 8 数据集实测数据见 [多拆分层与路线 4 实验总览（精简版）](../../docs/121621-spacemoe-multilayer-route4-summary.md)、[改造说明](../../docs/121621-spacemoe-multilayer-route4-changes.md) 与 [详细实验记录](../../docs/121621-spacemoe-multilayer-route4-test-record.md)。
