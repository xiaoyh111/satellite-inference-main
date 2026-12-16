# 单卡七星多请求示例

从工程根目录执行以下命令可查看切分计划。

```bash
./satctl plan --config examples/local-rtx4060-qwen3-7sat/experiment.yaml
```

七星与 GPU 0 的绑定分别在 `constellation.yaml` 和 `host.yaml`。轨道参数与性能曲线均为合成数据。`node_profiles.yaml` 的默认值按实际星数展开，`requests.jsonl` 规定每个请求相对实验原点的到达时刻。两个请求在 0 ms 到达，第三个在 100 ms 到达。

修改 `satellite_count` 或给命令添加 `--satellites N` 即可改变计算卫星数量。显存预算应在正式实验前按设备实测。该用例从工程的 `runtime/worker/python/` 加载锁定版本的 Transformers 环境。[环境安装与验收](../../docs/113010-reproduction.md)
