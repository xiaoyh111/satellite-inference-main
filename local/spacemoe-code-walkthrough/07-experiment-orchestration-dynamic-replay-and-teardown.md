# 模块七：实验全生命周期编排、动态拓扑并发回放与大规模容器秒级回收

**文档生成日期**：2026-12-14 19时 ｜ **最后一次修改日期**：2026-12-15 18时

## 1. 模块定位与执行时机

本模块是整个 SpaceMoE（Space Mixture-of-Experts，面向空间网络的分布式混合专家）实验的**总指挥中枢**，由 [`cli.py:L97`](../../satellite-inference-main/satlab/cli.py#L97) 调用 [`experiment.py:execute(args, cfg)`](../../satellite-inference-main/satlab/orchestration/experiment.py#L177-L219) 进入，负责把前面模块一到模块六严密串联成一个可复现、防篡改、无并发冲突的单宿主机实验闭环：

```text
execute(args, cfg)
  ├─ 获取排他锁 runtime/deployment.lock (防止两个终端同时操作宿主机 OpenSN)
  ├─ [cmd == "run" / "up"]
  │    └─ provision(cfg, fresh=(cmd=="run"))
  │         ├─ 1. deployment.validate_host(cfg)            ← 宿主机容量准入校验
  │         ├─ 2. freeze(cfg, tmp_dir)                     ← 冻结配置、轨迹、激活分布与 SHA-256 摘要
  │         ├─ 3. 若已有旧部署：复用(仅 up 且哈希一致) 或 stop_deployment() 清理
  │         ├─ 4. 原子创建 runtime/runs/<UTC>-48s-<hex>/ 并更新 active-run 指针
  │         ├─ 5. instance_spec.configure(cfg, state)      ← 生成 satellite.json
  │         └─ 6. deployment.start_workers(controller)     ← 拉起 48 容器 + 88 链路 + 活跃星 worker
  ├─ [cmd == "run"]
  │    └─ run_workload(ctrl)
  │         ├─ 1. 强校验 topology-trace.jsonl 哈希，立即应用 t=0 初始动态链路快照
  │         ├─ 2. 锚定统一单调时钟原点 origin = time.monotonic_ns()，记入 network-events.jsonl
  │         └─ 3. 双线程池并发执行：
  │              ├─ 线程 A (network): replay.py:replay() 按 t=5,10,...,180s 实时更新内核 tc 与 48 星路由
  │              └─ 线程 B (clients): 按 arrival_ms=0,500,1000ms 调用 deployment.submit() 注入请求
  └─ [cmd == "down"]
       └─ ctrl.stop_deployment() → 批量 docker kill + OpenSN stop/reset + 停 systemd 服务 + 删 active-run
```

- **上游输入**：模块一解析出的 `cfg` 与 CLI（Command-Line Interface，命令行界面）命令参数 `args`。
- **下游输出**：位于 `runtime/runs/<run-id>/` 下不可篡改的完整实验归档目录（含冻结输入、网络与推理全量事件、逐请求响应与汇总 `metrics.json`），供模块八离线审计。

---

## 2. 核心功能与职责边界

### 2.1 本模块解决什么问题

1. **实验可复现性与输入防篡改（冻结机制）**：在启动容器之前，先在临时目录把 `scenario.json`、`resolved-config.yaml`、`partition-plan.json`、`resource-map.json`、`workload.jsonl`、`activation-profile.json`、`topology-trace.jsonl` 一次性生成完毕，逐一核对 SHA-256（Secure Hash Algorithm 256-bit，256 位安全哈希算法）摘要并汇总写入 `input-hashes.json`，杜绝“规划时用一套拓扑、实跑时变了另一套拓扑”。
2. **网络演进与请求注入的严格时间原点对齐**：动态卫星实验最核心的要求是“请求在 $t = 80\text{ s}$ 解码时，底层网络恰好处于轨道 $t = 80\text{ s}$ 的真实断链与延时状态”。本模块先应用 $t = 0$ 快照，随后在单点记下 `origin = time.monotonic_ns()`，让回放线程和客户端提交线程共享同一个单调时钟基准（不受系统墙钟 NTP（Network Time Protocol，网络时间协议）跳变影响）。
3. **动态拓扑实时应用与中断自愈**：每 5 秒调用 `OpenSNController.apply()` 增量更新发生变化的链路 `tc`（Traffic Control，流量控制）参数并并发重算 48 个容器转发表；若前一次更新因异常中断留下 `network-update.pending` 标记，下一次自动强制全量下发恢复一致态。
4. **48 容器秒级安全回收**：解决基础镜像 PID（Process Identifier，进程标识符）1 `sleep infinity` 忽略 `SIGTERM`（Signal Terminate，终止信号）导致 OpenSN 停止 48 容器超时 >120 秒的工程顽疾，实现 **12–13 秒**干净销毁。

### 2.2 明确不做什么

- 不在单台宿主机上同时运行两个相互独立的 OpenSN 星座部署（强制通过 `deployment.lock` 与 `active-run` 维护“单宿主机单活动部署”模型，避免虚拟网桥和端口冲突）；
- 不在 `satctl run` 结束后自动执行 `down`（保留现场以便用户随即运行 `satctl status` 或检查容器内部状态，由用户或 `spacemoe_matrix.sh` 显式调用 `satctl down` 回收）。

---

## 3. 源码级实现详解

### 3.1 锁管理与输入冻结：[`satlab/orchestration/experiment.py`](../../satellite-inference-main/satlab/orchestration/experiment.py#L25-L119)

1. **两级文件锁（`locked()` L25–L30、L179、L194）**：
   - `runtime/deployment.lock`：`up`/`down`/`run` 持排他锁（`LOCK_EX`），`generate`/`status`/`cut` 等读操作持共享锁（`LOCK_SH`）；
   - `<run_dir>/control.lock`：对 `status`/`down`/`run`/`replay`/`cut`/`restore` 串行化，防止用户在回放期间手动 `cut` 引发 `links.json` 竞态。
2. **输入冻结与双重哈希防篡改：`freeze(cfg, directory)`（L42–L75）**：
   - 校验 `profiles_file` 与 `activation_profile`（L45–L61）的当前磁盘字节 SHA-256 必须与 `partition_plan` 中记录的规划期摘要一致，并复制归档到运行目录；
   - 重新调用模块二 `snapshots(cfg, window_s, step_s)` 写出 `topology-trace.jsonl`（L62–L66），立即校验其摘要与 `plan["trace_sha256"]` 完全一致（L67–L69）——若有人修改了轨道或空间天气参数会当场拦截；
   - 写出 `partition-plan.json`、`resource-map.json`、`scenario.json`、`resolved-config.yaml`，最后对所有冻结文件统一生成 `input-hashes.json` 并创建 `logs/` 目录。
3. **原子部署切换：`provision(cfg, fresh=False)`（L87–L118）**：
   - 注意 `cmd == "run"` 传 `fresh=True`，强制每次 `run` 都建立独立的新运行目录 `<UTC>-<N>s-<8位随机hex>`（如 `20261215T092826Z-48s-edb85e62`），绝不覆写历史实验归档；而 `cmd == "up"` 传 `fresh=False`，若旧部署 `input-hashes.json` 字节完全相同且有 `online` 标记，可直接秒级复用已启动容器；
   - 通过写 `.tmp` 后 `replace()` 原子更新 `runtime/active-run` 指针（L111–L113）；最后只有当全部容器与活跃 worker 就绪后才创建 `online` 标记文件（L117）。

### 3.2 双线程池并发执行：[`run_workload()`](../../satellite-inference-main/satlab/orchestration/experiment.py#L154-L175) & [`replay.py`](../../satellite-inference-main/satlab/simulation/replay.py#L1-L32)

1. **初始快照先行生效（L157–L164）**：
   - `planned_trace(state)` 再次校验 `topology-trace.jsonl` 与 `input-hashes.json` 一致；
   - 读取首行 `t_s == 0` 快照，通过 `controller.apply(link_state(first), cfg["hold_ms"])` 把第 0 秒的动态空间链路（例如 88 条边中生效的 80 条）真实落入内核；
   - 紧接着采样 `origin = time.monotonic_ns()` 并写入 `network-events.jsonl` 的 `workload_origin` 事件——**这标志着 $t = 0$ 正式发令枪响**。
2. **并发回放线程（`replay.py:replay()` L17–L32）**：
   - 单工作线程 `network` 执行 `replay(controller, trace, hold_ms, origin, skip_initial=True)`；
   - 跳过已生效的 `t == 0` 行，对后续每一行（`t = 5, 10, ..., 180 s`）计算目标触发时刻 `planned = origin + round(t * 1e9)`，精准休眠 `max(0, (planned - time.monotonic_ns()) / 1e9)` 后调用 `controller.apply(active, hold_ms, planned)`；
   - **关键设计**：当 `t = 180 s` 的最后一个快照应用完毕后，回放器退出，**内核永久保持最后一次安装的拓扑与转发表**（这也是为什么我们在 48 星实验中发现 `60 s` 窗口会导致 `t = 70–100 s` 解码冻结在快照 #12，并据此把窗口修正为 `180 s` 的根因）。
3. **并发请求注入线程池（L165–L174）**：
   - 主线程按 `arrival_ms` 升序遍历 `workload.jsonl`（`0 ms, 500 ms, 1000 ms`），在 `origin + arrival_ms` 到达时检查回放线程是否抛异常，随后把 `deployment.submit(state, [prompt], tokens)` 提交给 `clients` 线程池（最大并发 `max_pending + max_active`）；
   - `deployment.submit()`（[`deployment.py:L70-L83`](../../satellite-inference-main/satlab/orchestration/deployment.py#L70-L83)）通过 Unix 域套接字向入口星发送单条请求并阻塞等待 JSON（JavaScript Object Notation，JavaScript 对象表示法）响应（超时 `480 s`），拿到结果后立即调用模块八 `record_responses()` 持久化到 `responses.jsonl` 与 `metrics.json`；
   - 最后主线程依次 `task.result()` 与 `clock.result()`，确保**所有请求全部完成且全部 180 秒动态轨迹回放完毕**后，`satctl run` 才返回成功。

### 3.3 增量链路切换与路由原子更新：[`OpenSNController.apply()`](../../satellite-inference-main/satlab/simulation/opensn_controller.py#L183-L201)

每 5 秒被回放线程触发一次：
1. 从 `links.json` 读出上一快照状态 `old`，校验新状态 `active` 全部边合法且延时非负、带宽为正；
2. 创建 `network-update.pending` 中断检测标记；
3. 遍历全部 88 条链路调用 `self.set_edge(row, old.get(edge), active.get(edge), force=interrupted)`——**增量优化**：`set_edge()` 首行判定 `if old == new and not force: return`，未发生变化的同轨链路直接跳过（免去无谓的 SDK（Software Development Kit，软件开发工具包）调用与 `tc` 重配）；有变化的链路则通过 OpenSN SDK 下发新参数并轮询内核 `ip link`/`tc qdisc` 验证生效；
4. 若边集合发生变化且配置了 `hold_ms > 0`，短暂保持模拟路由收敛延迟；
5. 调用模块四 `install_routes()` 用 12 线程并发刷新 48 个容器转发表；
6. 原子覆写 `links.json`、删除 `network-update.pending`，并向 `network-events.jsonl` 追加一条 `routes` 事件，同时记录 `planned_ns`、`start_ns`、`links_applied_ns`、`routes_installed_ns` 与完整 `links` 列表（精确量化每轮切换的控制面延迟）。

### 3.4 48 容器秒级回收：[`OpenSNController.stop_deployment()`](../../satellite-inference-main/satlab/simulation/opensn_controller.py#L203-L230)

当执行 `sudo ./satctl down` 时：
1. 若 `opensn-satlab-daemon` 正在运行，查询全部 `satellite` 实例与链路，先移除宿主机 `iptables DOCKER-USER` 链上的网桥放行规则；
2. **48 容器防超时关键修复（L213–L215）**：
   ```python
   running = [n for n in names if run("docker","inspect","-f","{{.State.Running}}",n,check=False)=="true"]
   if running:
       run("docker","kill",*running,check=False)
   ```
   先一次性向全部 48 个运行中容器发送 `SIGKILL`（Signal Kill，强制终止信号），绕开 PID 1 `sleep infinity` 忽略 `SIGTERM` 造成的每批 10 秒等待，使 48 个容器在 `< 0.5 s` 内全部进入退出态；
3. 随后再依次调用 OpenSN `emulation/stop`（清理 `veth` 与内核网桥）→ 等待所有 `veth` 卸载 → 调用 `emulation/reset` 删除容器记录；
4. 停止 `opensn-satlab-daemon` 与 `opensn-satlab-etcd` 两个 systemd 服务；
5. 兜底清理：扫描宿主机上可能因 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）异常重启残留且挂载了本 `state` 目录的 `satellite_*` 容器并 `docker rm -f`，最后清理 `submit.sock` 与 `active-run`。

---

## 4. 实际运行效果与真实产物样例

1. **完整 180 秒动态轨迹精准对齐**：
   - 在全部 7 次 `6×8, 550 km`（`180 s` 窗口）正式 48 星运行中，`network-events.jsonl` 均准确记录了 `1` 条 `workload_origin`、`37` 条 `routes`（对应 `t = 0, 5, ..., 180 s`）以及数百条 `effective: true` 的 `link_parameters` 内核核验记录；
   - 48 星单次全网路由切换中位耗时 **`259.9–298.7 ms`**，每 5 秒稳定推进，期间正在传输的 8–11 个活跃容器 TCP（Transmission Control Protocol，传输控制协议）长连接零中断。
2. **回收速度提升对比**：
   - 修复前（未加批量 `docker kill`）：48 容器回收触发 OpenSN `parallel_num=4` × `12 批 × 10 s = 120 s`，直接报 `TimeoutError: stop containers`；
   - 修复后（提交 `83ed13e`）：全部 13 次 48 星实验回收耗时稳定在 **`12–13 秒`**，零残留容器与零残留虚拟网卡。

---

## 5. 常见疑问解答（FAQ）

1. **为什么在 `satctl run` 结束后不要对着同一个归档目录继续调用 `satctl generate`？**
   查看 [`deployment.py:L82`](../../satellite-inference-main/satlab/orchestration/deployment.py#L82) 可知，每次 `satctl generate` 都会把新结果追加进活动目录的 `responses.jsonl` 并重写 `metrics.json`；而离线审计 `satctl verify` 会强校验 `responses.jsonl` 中的提示词集合必须与冻结的 `workload.jsonl` 完全一致！因此，若想保留归档目录永久可通过 `satctl verify`，就不要向已完成的 `run` 目录追加 `generate`；做交互式预热测试请用 `satctl up` + `satctl generate`。
2. **为什么 `run_workload()` 里既要等 `task.result()`（推理结束），又要等 `clock.result()`（180 秒回放结束）？**
   即使 3 条请求在第 100 秒就全部生成完毕，`run_workload()` 仍会继续跑完剩余 80 秒的拓扑回放直至第 37 个快照（`t = 180 s`）落盘——这是为了保证 `network-events.jsonl` 中的 `routes` 数量与 `topology-trace.jsonl` 的 37 行一一对应，从而满足模块八 `satctl verify` 的全轨迹一致性核验。
3. **如果一次实验因某种原因中途 `Ctrl+C` 中断了，宿主机残留了半截容器和 `veth` 怎么办？**
   直接执行 `sudo ./satctl down`（或 `.\satellite-inference-main\scripts\satlab.ps1 down`）即可。`stop_deployment()` 专门做了“半初始化与异常退出兜底回收”（L224–L230），会自动清理 OpenSN 服务、残留容器和 `submit.sock`。
