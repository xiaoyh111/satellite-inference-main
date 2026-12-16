# 在另一台 WSL 主机复现七星实验

**文档生成日期**：2026-11-30 10时 ｜ **最后一次修改日期**：2026-12-03 12时

本流程针对 x86_64 WSL 2、Ubuntu 26.04 和 NVIDIA GPU。宿主时延、冷启动时间和并发排队会随机器和负载变化。验收以实际分片执行、网络回放和归档时间戳为依据。

## 参考环境

| 组件 | 实测配置 |
| --- | --- |
| 宿主 | Ubuntu 26.04.1 LTS，WSL 内核 `6.18.40.1-microsoft-standard-WSL2` |
| GPU | GeForce RTX 4060，8188 MiB，Windows 驱动 616.56，普通 CUDA 多进程共享 |
| 容器与网络 | 本发行版内的 Docker Engine 29.9.3、systemd 259、iproute2 6.19.0、iptables 1.8.11 |
| 构建与源码 | Go 1.26.8，etcd 3.5.16，OpenSN 提交 `548b243355c61d62ef06d7cca53c018b1ec8ac00` |
| Python 与推理 | CPython 3.12.15，uv 0.12.23，PyTorch 2.13.0+cu130，CUDA 13.0，Transformers 5.17.0，safetensors 0.8.0 |

控制器和 GPU worker 各自使用独立的虚拟环境。参考用例的 Linux/Python 依赖按版本锁定，Go 模块由上游 `go.mod` 和 `go.sum` 描述。迁移到原生 Linux、多卡或 MIG 时，还需按目标主机准备推理镜像及设备配置。[控制器依赖](../deploy/wsl/controller-py312.txt) · [worker 依赖](../deploy/wsl/worker-cu130-py312.txt) · [资源配置](113010-configuration.md)

## 1. 准备宿主机

使用 WSL 的 Linux 文件系统存放工程，例如 `~/satellite-inference`。Windows 主机须安装支持 WSL GPU 计算的 NVIDIA 驱动。Linux 发行版内启用 systemd，安装并启动**同一发行版内**的 Docker Engine。OpenSN 需要从这个网络命名空间操作实际的容器、网桥与 veth。首次安装时，Ubuntu 软件源须提供 `golang-1.26-go`、`golang-1.26-src`、`etcd-server`，宿主需要访问 GitHub、Hugging Face 模型镜像、PyPI、PyTorch wheel 索引及 Go 模块源。[WSL systemd 配置](https://learn.microsoft.com/en-us/windows/wsl/systemd) · [Ubuntu Docker Engine 安装](https://docs.docker.com/engine/install/ubuntu/)

```bash
sudo apt-get update
sudo apt-get install -y git pipx curl iproute2 iptables kmod procps util-linux ca-certificates
pipx install 'uv==0.12.23'
export PATH="$HOME/.local/bin:$PATH"

ps -p 1 -o comm=                       # systemd
sudo systemctl is-active docker        # active
sudo docker version                    # 应显示 Server 部分
/usr/lib/wsl/lib/nvidia-smi            # 应显示目标显卡
sudo modprobe sch_netem
sudo modprobe sch_tbf
```

若内核报告找不到队列模块，请先为正在运行的 WSL 内核准备匹配的模块或启用相应内核配置。拓扑还使用 bridge、veth，以及 Docker iptables 后端上的 `physdev` 匹配。uv 也可通过独立安装器获取。[uv 安装方式](https://docs.astral.sh/uv/getting-started/installation/)

## 2. 取得代码、权重与 Python 环境

使用能读取该私有工程的 GitHub 账户克隆代码。模型由公开的 Qwen 模型源独立提供。复现实验时记录工程提交号和下载命令中的模型 revision，随后核对参考用例的七个推理文件。

```bash
git clone https://github.com/Hongjw393/satellite-inference.git
cd satellite-inference
git rev-parse HEAD
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
sha256sum -c examples/local-rtx4060-qwen3-7sat/checkpoint.sha256
# MoE 九星示例另需（约 2.26 GB）：
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download huihui-ai/Huihui-MoE-1B-A0.6B-SFT --revision f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0 --local-dir models/Huihui-MoE-1B-A0.6B-SFT

bash deploy/wsl/setup.sh
bash deploy/opensn/install.sh
```

以普通用户执行两条构建命令。新检出目录下，`setup.sh` 使用 uv 提供的 CPython 3.12.15，在 `runtime/opensn/python` 和 `runtime/worker/python` 分别安装依赖，并检查 OpenSN SDK、模型文件、分词器以及 BF16 CUDA 运算。可通过 `UV=/absolute/path/to/uv` 指定 uv 可执行文件。`install.sh` 在 `runtime/opensn/` 解包 Ubuntu 软件包并从工程内的 OpenSN 源码构建 NodeDaemon。默认 Go 模块源不可达且镜像可访问时，脚本会使用 `goproxy.cn`，保留 Go 校验并执行 `go mod verify`。也可以通过 `GOPROXY` 指定团队的模块源。构建后首次 `run` 会按本发行版的文件系统生成并缓存 WSL worker 镜像。

## 3. 运行并验收

```bash
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml
./satctl plan --config "$cfg"
sudo ./satctl run --config "$cfg"
run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"
cat "$run_dir/metrics.json"
sudo ./satctl down
```

`plan` 应解析到当前检出目录中的 `models/Qwen3-0.6B` 和 `runtime/worker/python`。均衡方案将 28 个解码层分成七段，每段 4 层。一次完整的 `run` 包含 3 个请求和 25 个路由快照（0–120 秒）。`verify` 离线核对实际加载的层、逐请求生成步数、TTFT/TPOT 与时间戳、内核观测的链路更新以及每个快照的应用结果，发现不一致会返回非零退出码。请在向同次部署追加交互请求或手工修改链路之前执行验收。

将 Git 提交号、`resolved-config.yaml`、`input-hashes.json`、`partition-plan.json`、`responses.jsonl`、`metrics.json` 和两类事件日志一起保存，可复查同一输入和切分策略。验证其他设备时同时记录 GPU、驱动和并发配置。
