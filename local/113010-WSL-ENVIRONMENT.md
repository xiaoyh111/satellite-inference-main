# satellite-inference 本机运行环境（已配置完成）

**文档生成日期**：2026-11-30 10时 ｜ **最后一次修改日期**：2026-12-03 13时

本机为 Windows 11 + RTX 5060。项目要求的运行环境（WSL2 / Ubuntu / systemd / Docker / GPU 直通 / 控制器与 worker 虚拟环境 / OpenSN / 模型权重）已经全部装好，并跑通了 `plan → run → verify` 全流程。

## 1. 环境放在哪里

| 内容 | 位置 |
| --- | --- |
| WSL 发行版磁盘 | `E:\WSL\Ubuntu-26.04\ext4.vhdx`（13.4 GB，动态扩容；已从 C 盘迁到 E 盘） |
| 工程（运行用副本） | WSL 内 `~/satellite-inference`（即 `\\wsl.localhost\Ubuntu-26.04\home\satlab\satellite-inference`） |
| Windows 原始工程 | `E:\Git\projects\satellite-inference-main\satellite-inference-main`（未改动） |
| 模型权重 | `~/satellite-inference/models/Qwen3-0.6B`（1.5 GB，7 个文件已通过 sha256 校验） |
| 控制器环境 | `~/satellite-inference/runtime/opensn/python` |
| worker 环境 | `~/satellite-inference/runtime/worker/python` |
| OpenSN 二进制 | `~/satellite-inference/runtime/opensn/bin/NodeDaemon` |
| 运行记录 | `~/satellite-inference/runtime/runs/<run-id>/` |

WSL 发行版名：`Ubuntu-26.04`，默认用户 `satlab`（免密 sudo，已加入 `docker` 组）。

整个发行版只占一个动态 VHDX 文件：系统、`~/satellite-inference`（含模型与两个 Python 环境）、Docker 的镜像/容器数据都在里面。2026-11-30 用 `wsl --manage Ubuntu-26.04 --move E:\WSL\Ubuntu-26.04` 从 C 盘迁到 E 盘，迁移后 `satctl plan/verify`、Docker、GPU 直通均正常。

仓库里只有两类内容：

- `satellite-inference-main/`：项目源码、配置、文档与 OpenSN 第三方源码（实验运行的对象）
- `local/`：与项目代码和实验结果无关的本机文档——本说明与 `113011-learning-path.md` 等；`satlab.ps1` 已移到 `satellite-inference-main/scripts/`

模型、Python 环境和 `runtime/runs` 运行记录只存在于 WSL，不进仓库。

## 2. 已安装组件与版本

| 组件 | 版本 |
| --- | --- |
| WSL | 2.6.3.0，默认版本 2，`systemd=true` |
| Ubuntu | 26.04.1 LTS（resolute），内核 `6.6.87.2-microsoft-standard-WSL2` |
| GPU | NVIDIA GeForce RTX 5060，8 GB，Windows 驱动 621.01，WSL 内 `nvidia-smi` 可见，`/dev/dxg` 存在 |
| Docker | 29.1.3（Engine，systemd cgroup + overlayfs），Compose 2.40.3 |
| Python | 3.12.15（uv 管理），uv 0.12.23（`~/.local/bin/uv`） |
| 推理栈 | PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 5.17.0、safetensors 0.8.0、triton 3.7.1 |
| 构建 | Go 1.26.8、etcd 3.5.16（从 Ubuntu 源下载 .deb 解包到 `runtime/opensn/deps`） |

内核模块已写入 `/etc/modules-load.d/satlab.conf`：`sch_netem`、`sch_tbf`、`br_netfilter`、`veth`、`bridge`。

## 3. 安装过程（便于重建）

```bash
# 1) WSL 发行版（Windows 侧，无需管理员）
wsl --install -d Ubuntu-26.04 --no-launch
# 建用户、写 /etc/wsl.conf（[boot] systemd=true、[user] default=satlab），wsl --terminate 后生效

# 2) 宿主依赖
sudo apt-get update
sudo apt-get install -y git pipx curl iproute2 iptables kmod procps util-linux \
  ca-certificates build-essential python3 python3-venv python3-dev jq socat unzip xz-utils wget \
  docker.io docker-compose-v2
sudo usermod -aG docker satlab

# 3) uv
pipx install 'uv==0.12.23'

# 4) 工程与模型
#    从 Windows 用 tar 管道复制到 ~/satellite-inference（保留 LF 行尾）
cd ~/satellite-inference
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
  uv tool run --python 3.12 --from huggingface-hub==1.33.0 hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
sha256sum -c examples/local-rtx4060-qwen3-7sat/checkpoint.sha256   # 全部 OK

# 5) 控制器 + worker 环境
bash deploy/wsl/setup.sh
# 6) 构建 OpenSN 宿主程序
bash deploy/opensn/install.sh
```

### 关于 torch / triton 的下载

`uv pip install --torch-backend cu130` 在本机从 PyTorch 索引下载 triton/torch 时只有几十 KB/s。实际做法是把两个大 wheel 用 curl 从镜像直接下载后本地安装（哈希与官方索引一致）：

```bash
curl -L -o /tmp/wheels/torch-2.13.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl \
  "https://download.pytorch.org/whl/cu130/torch-2.13.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"
curl -L -o /tmp/wheels/triton-3.7.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
  "https://pypi.tuna.tsinghua.edu.cn/packages/c4/6f/fb96d15db6f36d6eae4cafb998c2e0353bf59d7c4ea1662d7497f269134a/triton-3.7.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
./runtime/worker/python/bin/python -m pip install --no-deps /tmp/wheels/*.whl   # 或 uv pip install --no-deps
bash deploy/wsl/setup.sh    # 再跑一次补齐其余依赖并做 GPU 校验
```

如果重建环境时 PyPI 同样很慢，可在执行 `setup.sh` 前导出 `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`（torch/nvidia 仍走 `--torch-backend cu130`）。

## 4. 怎么运行

在 WSL 终端里（Windows 侧命令：`wsl -d Ubuntu-26.04`）：

```bash
cd ~/satellite-inference
cfg=examples/local-rtx4060-qwen3-7sat/experiment.yaml

./satctl plan --config "$cfg"          # 只做解析/规划，不需要 root
sudo ./satctl run --config "$cfg"      # 完整端到端实验（3 个请求 + 120 秒网络回放）

run_dir="runtime/runs/$(cat runtime/active-run)"
./satctl verify "$run_dir"             # 离线核对分片、生成步、时间戳、链路更新
cat "$run_dir/metrics.json"
sudo ./satctl down                     # 释放容器与显存
```

`run` 实测结果（run id `20261130T015106Z-7s-b6a597cf`）：

```json
{"requests": 3, "mean_ttft_ms": 101567.99, "mean_request_tpot_ms": 94.53}
```

`verify` 输出 `satellites=7, requests=3, tokens=31, forward_events=217, route_snapshots=25`，与 README 记录的参考运行一致。三个回答分别为「月球是地球的天然卫星…」「三个质数可以是：2, 3,」「中国的首都是北京。」

### 冷启动与预热

第一次推理会有一次性的初始化开销（7 个进程各自首次加载 CUDA 模块 / cuBLAS 句柄），实测：

| 场景 | TTFT | TPOT |
| --- | --- | --- |
| 部署后第一次生成 | 109.5 s | 110 ms |
| 同一部署第二次生成 | **79 ms** | 68.7 ms |
| 第三次生成 | 76.6 ms | 68.6 ms |
| 预热后另一次生成 | 107.9 ms | 78.0 ms |

也就是说 `run` 指标里的 ~100 s TTFT 是冷启动造成的，预热后单 token 约 70–80 ms，与参考环境（RTX 4060，TTFT 4.9 s / TPOT 74.8 ms）的稳态水平相当。

### 交互式运行

```bash
sudo ./satctl up --config "$cfg"       # 建网 + 启动 7 个容器 + 加载模型
sudo ./satctl status
sudo ./satctl generate '用一句话介绍月球。' '给出三个质数。' --tokens 32
sudo ./satctl replay --planned
sudo ./satctl down
```

> ⚠️ 本机 WSL 发行版在**最后一个 wsl 会话退出约 1 分钟后会被回收**（systemd 与容器随之重启）。所以 `up`、`generate`、`down` 要在**同一个 WSL 会话**里连续执行；跨会话时容器会消失（`satctl down` 会安全返回 `{"running": false}`）。需要跨会话时用`satellite-inference-main\scripts\satlab.ps1 demo`，它在一次调用里完成整条链路。

## 5. Windows 侧便捷脚本

`E:\Git\projects\satellite-inference-main\satellite-inference-main\scripts\satlab.ps1`：

```powershell
.\satellite-inference-main\scripts\satlab.ps1 sync                 # 把 Windows 工程同步到 WSL（不含 models/runtime）
.\satellite-inference-main\scripts\satlab.ps1 plan                 # satctl plan
.\satellite-inference-main\scripts\satlab.ps1 run                  # 完整 run + verify + 打印 metrics / responses
.\satellite-inference-main\scripts\satlab.ps1 demo                 # up + 两次 generate + down（一个会话内完成）
.\satellite-inference-main\scripts\satlab.ps1 status | down | shell
.\satellite-inference-main\scripts\satlab.ps1 wsl 'nvidia-smi'     # 在工程目录执行任意命令
```

`demo` 使用英文提示词（`Introduce the moon in one sentence.` / `List three prime numbers.`），避免脚本文件里的中文在 Windows PowerShell 5.1 下被按 ANSI 解码。需要中文提示时直接在 WSL 终端里执行 `sudo ./satctl generate '用一句话介绍月球。'`。

## 6. 排查提示

| 现象 | 处理 |
| --- | --- |
| `docker: permission denied` | 已把 `satlab` 加入 docker 组；如仍报错，`wsl --terminate Ubuntu-26.04` 后重进 |
| `modprobe sch_netem` / `sch_tbf` 失败 | 需要 root：`sudo modprobe sch_netem sch_tbf`；重启后由 `systemd-modules-load` 自动加载 |
| OpenSN 启动超时 / 链路参数不生效 | `journalctl -u opensn-satlab-daemon -u opensn-satlab-etcd -n 80` |
| 容器建好但 worker 起不来 | 看 `runtime/runs/<run-id>/logs/S*.log` |
| 首次推理很慢 | 属冷启动（见上表），同一部署内第二次起恢复正常 |
| WSL 内看不到 GPU | Windows 侧 `nvidia-smi` 正常即可；WSL 内执行 `nvidia-smi` 验证 `/dev/dxg` |
