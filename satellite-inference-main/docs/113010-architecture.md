# 系统架构

**文档生成日期**：2026-11-30 10时 ｜ **最后一次修改日期**：2026-12-03 18时

`satctl → config → orchestration.experiment` 是主入口。规划侧将 `resources` 展开的物理 GPU、卫星配置和节点性能分开传给 `planning`。部署侧再用 `node → GPU` 和 `stage → node` 两份结果统一生成容器参数。模型适配器在 worker 进程内按 HF 架构加载，只读取本段所需权重。容器级 CPU、主存、GPU、存储与网络的分配细节见 [卫星资源分配分析](120318-satellite-resource-allocation.md)。

`simulation.orbits → topology → trace` 产生带时间戳的全量有效边快照。规划器按窗口计算通信代价，部署时冻结相同快照，回放器读取归档并提交给 OpenSN。每次动态更新记录 SDK 提交、本机内核观测和路由表安装时间。集中式路由可设置切换保持时间。

`scheduler → stage → transport → 下一颗星` 是每个请求的执行路径。入口星只通过 Unix socket 接受宿主机的请求，阶段间激活和末级 token 通过指定星间 IP 发送。同一宿主机的网络、推理、token 事件使用单调时钟，逐 token 间隔、TTFT 和请求平均 TPOT 可与链路变化对齐。跨主机时钟同步需另行实现。

每次 `run` 在 `runtime/runs/<run-id>/` 写入实际配置、分层计划、资源映射、拓扑及轨迹、输入校验值、网络和推理事件、响应和指标。工作进程日志在 `logs/`。单请求只生成一个 token 时 TPOT 记为 null。已有历史运行继续使用当时的文件格式。
