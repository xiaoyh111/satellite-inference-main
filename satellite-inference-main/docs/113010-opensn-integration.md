# OpenSN 接入

**文档生成日期**：2026-11-30 10时 ｜ **最后一次修改日期**：2026-11-30 10时

上游固定在 `548b243355c61d62ef06d7cca53c018b1ec8ac00`。源码位于 `third_party/opensn/`，Python SDK 在其 `TopoConfigurators/opensn/` 子目录。一个 OpenSN Node 对应宿主机，每个卫星容器对应一个 Instance。

`simulation/opensn_controller.py` 通过官方生命周期 API 导入拓扑、启停实例，使用 Python SDK 的 `EmulatorOperator.put_link_parameter` 提交完整的 connect、delay、bandwidth、loss 字典。delay 采用微秒，当前固定版本的 Go 实现将 bandwidth 直接赋给 netlink TBF 的字节每秒速率。每次写入后读取桥的管理状态和两个 veth 上的内核 qdisc；记录由宿主机观察到的时间，实际生效时刻位于上一次观测与本次观测之间。观测超时将报告失败。平台自己安装容器内的 IP 地址和集中式最短路，路由保持时间由场景给定。

`deploy/opensn/instance_spec.py` 在构建 OpenSN 时通过 Go overlay 添加模型、计算包、状态目录和 GPU 的挂载。上游源码保持原样。编排器在已创建的容器中启动模型进程。容器内 `/app/satlab` 为只读代码，`/model` 为模型只读挂载，`/state` 为当次运行目录。

宿主控制环境位于 `runtime/opensn/python/`。在新检出的 WSL 工程内以普通用户执行 `bash deploy/wsl/setup.sh` 和 `bash deploy/opensn/install.sh`。前者锁定 Python 及 SDK 依赖，包括 etcd3 所需的 protobuf 版本；后者从随工程的源码构建宿主程序。系统服务由 `service.sh` 管理。原生 CUDA 推理镜像使用 `deploy/worker/Dockerfile` 构建，`BASE_IMAGE` 需包含 CUDA 和 PyTorch。[WSL 复现环境与验收](113010-reproduction.md)
