# 01 — SpaceMoE 论文数学模型与算法完整拆解

**文档生成日期**：2026-12-08 21时 ｜ **最后一次修改日期**：2026-12-08 21时

本文对论文 ***SpaceMoE: Realizing Distributed Mixture-of-Experts Inference over Space Networks***（arXiv:2605.00515v2）中的网络模型、MoE（Mixture of Experts，混合专家）概率激活模型、两级放置架构以及最优专家放置定理进行系统梳理，并给出工程实现可直接落地的数值计算公式。

---

## 1. 空间网络与时变链路建模（论文第 II 节）

### 1.1 极轨圆柱网格星座与轨道接缝（Seam）

论文考虑由 $N_x$ 个轨道面、每个轨道面 $N_y$ 颗卫星组成的极轨 LEO（Low Earth Orbit，低地球轨道）星座，总卫星数 $|\mathcal{V}| = N_x N_y$。以二维网格坐标 $(x, y)$ 标识第 $x$ 个轨道面内的第 $y$ 颗卫星：

$$\mathcal{V} = \{(x, y) \mid x \in \{0, \dots, N_x - 1\},\ y \in \{0, \dots, N_y - 1\}\}.$$

关键拓扑特征（论文图 1 与图 5）：

- **同轨方向（Intra-orbit / Ring direction，$y$ 轴）是周期闭环**：同一轨道面内卫星首尾相连，$y$ 与 $(y \pm 1) \bmod N_y$ 物理相邻；
- **跨轨方向（Inter-orbit direction，$x$ 轴）存在反向旋转轨道接缝（Seam），是非周期开区间**：极轨星座（Walker-Star 构型，如 $N_x$ 个轨道面的 RAAN（Right Ascension of the Ascending Node，升交点赤经）分布在 $[0^\circ, 180^\circ)$ 区间）在 $x=0$ 与 $x=N_x-1$ 交界处两侧卫星南北运动方向相反，相对速度高达约 $2 v_{\text{orb}}$，无法维持稳定激光跟踪，因此跨轨方向只允许 $x$ 与 $x \pm 1$（$0 \le x \pm 1 \le N_x - 1$）建链。
- 由此构成的静态候选连接图是**圆柱网格（Cylindrical Mesh）**而非环面（Torus）：每颗内部卫星最多拥有 4 条双工激光 ISL（Inter-Satellite Link，星间链路）（同轨前后 2 条 + 跨轨左右 2 条），接缝两侧边界轨道（$x=0$ 与 $x=N_x-1$）最多拥有 3 条双工激光 ISL。

### 1.2 时变网络拓扑与激光链路可行性

将轨道演化划分为离散时间槽 $n \in \{1, \dots, N_T\}$，第 $n$ 个时间槽的网络拓扑记为静态无向图 $\mathcal{G}(n) = (\mathcal{V}, \mathcal{E}(n))$。对于圆柱网格上的任意一对相邻卫星 $u = (x_1, y_1)$ 与 $v = (x_2, y_2)$，其 ISL 可行性指示变量 $E_{u,v}(n) \in \{0, 1\}$ 由两类物理因素共同决定（公式 2–3）：

$$E_{u,v}(n) = \begin{cases} \xi_{u,v}(n), & \dot{\theta}_{u,v}(n) \le \dot{\theta}_\delta, \\ 0, & \text{otherwise}, \end{cases}$$

其中：

1. **PAT（Pointing-Acquisition-Tracking，指向-捕获-跟踪）角速率约束**：窄波束激光通信要求两星 LoS（Line-of-Sight，视距）方向的角速率差 $\dot{\theta}_{u,v}(n)$ 不超过硬件跟踪能力阈值 $\dot{\theta}_\delta$（论文第 VII 节默认 $\dot{\theta}_\delta = 0.12\text{ rad/s} \approx 6.88^\circ/\text{s}$）。在 ECI（Earth-Centered Inertial，地心惯性坐标系）下，若两星瞬时位置与速度矢量分别为 $(\mathbf{r}_u, \mathbf{v}_u)$ 和 $(\mathbf{r}_v, \mathbf{v}_v)$，令相对位置 $\mathbf{d} = \mathbf{r}_v - \mathbf{r}_u$、相对速度 $\dot{\mathbf{d}} = \mathbf{v}_v - \mathbf{v}_u$，则单位视距矢量 $\hat{\mathbf{d}} = \mathbf{d}/\|\mathbf{d}\|$ 的旋转角速率为：
   $$\dot{\theta}_{u,v}(n) = \left\|\frac{\mathrm{d}\hat{\mathbf{d}}}{\mathrm{d}t}\right\| = \frac{\|\mathbf{d}(n) \times \dot{\mathbf{d}}(n)\|}{\|\mathbf{d}(n)\|^2}.$$
   当极轨卫星运动至南北极区附近时，相邻轨道面发生交叉，$\|\mathbf{d}\|$ 缩短而横向相对速度增大，$\dot{\theta}_{u,v}(n)$ 急剧升高并突破 $\dot{\theta}_\delta$，自然复现极区跨轨激光断链现象（论文图 1）。
2. **空间天气与辐射存活概率**：$\xi_{u,v}(n) \sim \mathrm{Bernoulli}(P_{u,v}^{\text{sw}}(n))$，以存活概率 $P_{u,v}^{\text{sw}}(n) \in [0, 1]$ 取 $1$，否则因空间辐射引发瞬时中断而取 $0$（论文实验默认各链路独立同分布，$P_{u,v}^{\text{sw}}(n) = 0.95$）。

### 1.3 单跳与多跳 Token 通信时延模型

- **单跳通信时延**（公式 4–6）：对于 $\mathcal{E}(n)$ 中的可行邻边 $(u, v)$，发送一个 $M$ 维（即 `hidden_size`）、$Q_B$ 比特量化（例如 FP16（16-bit Floating Point，16 位半精度浮点数）下 $Q_B = 16$）的 token 嵌入向量的单跳时延为传播时延与发送时延之和：
  $$\hat{T}_{u,v}(n) = T_{u,v}^{\text{pr}}(n) + T_{u,v}^{\text{tx}}(n),$$
  $$T_{u,v}^{\text{pr}}(n) = \frac{2(H + R_E)\sin(\theta_{u,v}(n)/2)}{c} = \frac{\|\mathbf{r}_u(n) - \mathbf{r}_v(n)\|}{c}, \qquad T_{u,v}^{\text{tx}}(n) = \frac{M Q_B}{R_{u,v}},$$
  其中 $H$ 为轨道高度，$R_E$ 为地球平均半径，$\theta_{u,v}(n)$ 为两星地心夹角，$c$ 为光速，$R_{u,v}$ 为链路传输速率（高速激光 ISL 速率 $\ge 100\text{ Gbps}$ 时，单 token 载荷仅数千字节，$T^{\text{tx}}$ 在微秒以下，通信时延由毫秒级传播时延 $T^{\text{pr}}$ 主导；在中低带宽场景下 $T^{\text{tx}}$ 则不可忽略）。
- **多跳最短路路由时延**（公式 7）：在时间槽 $n$ 的全星座可行图 $\mathcal{G}(n)$ 上，由 Dijkstra 算法求得任意源星 $u$ 到目的星 $v$ 的最短路径路由时延矩阵 $\mathbf{D}(n) = [D_{u,v}(n)] \in \mathbb{R}^{|\mathcal{V}| \times |\mathcal{V}|}$：
  $$D_{u,v}(n) = \min_{p \in \mathcal{P}_{u \to v}(n)} \sum_{h=1}^{H_p} \hat{T}_{i_{h-1}, i_h}(n), \qquad D_{u,u}(n) = 0.$$

---

## 2. MoE 推理与无放回不等概率专家激活分布（论文第 III 节）

考虑包含 $L$ 个堆叠 MoE 层的 LLM（Large Language Model，大语言模型），以自回归方式逐 token 生成输出序列：

1. **带 KV（Key-Value，键值）缓存的自注意力**（公式 9–10）：每层保留历史全部 token 的键值缓存 $\mathbf{K}_{1:t}, \mathbf{V}_{1:t}$，仅对当前新 token 计算查询、键、值投影并更新缓存，输出上下文表征 $\mathbf{u}_t \in \mathbb{R}^d$。
2. **Top-$K$ 门控与专家加权聚合**（公式 11、15）：设每层包含专家集合 $\mathcal{I} = \{1, \dots, I\}$，门控网络输出得分向量 $\mathbf{g} = \mathrm{Softmax}(\mathbf{W}_g \mathbf{u}) \in \mathbb{R}^I$，激活得分最高的 $K$ 个专家组成集合 $\hat{\mathcal{S}} \subseteq \mathcal{I}$（$|\hat{\mathcal{S}}| = K$）。每个激活专家独立执行其 FFN（Feed-Forward Network，前馈网络）$\mathbf{y}_i = \mathrm{FFN}_i(\mathbf{u})$，按重归一化门控权重聚合后叠加残差：
   $$\hat{\mathbf{y}} = \sum_{i \in \hat{\mathcal{S}}} \alpha_i \mathbf{y}_i, \qquad \alpha_i = \frac{g_i}{\sum_{j \in \hat{\mathcal{S}}} g_j}\ (\forall i \in \hat{\mathcal{S}}).$$
3. **计算时延模型**（公式 16）：记节点执行的浮点运算工作量为 $W_{\text{cmp}}$（单位：FLOPs（Floating-Point Operations，浮点运算次数）），星载处理器有效算力为 $f$（单位：FLOPS（Floating-Point Operations Per Second，每秒浮点运算次数）），则计算耗时为 $T_{\text{cmp}} = W_{\text{cmp}} / f$。
4. **PPSWOR（Probability Proportional to Size Without Replacement，按大小成比例无放回抽样）激活分布模型**（公式 12–14）：
   为刻画不同专家在真实语料下激活频率的异构性，给专家 $i \in \mathcal{I}$ 赋予正的重要性权重 $\omega_i > 0$，大小为 $K$ 的激活子集 $\hat{\mathcal{S}}$ 的 PMF（Probability Mass Function，概率质量函数）建模为：
   $$\Pr(\hat{\mathcal{S}} = \mathcal{U}) = \frac{\prod_{i \in \mathcal{U}} \omega_i}{e_K(\omega_1, \dots, \omega_I)}, \qquad \forall \mathcal{U} \subseteq \mathcal{I},\ |\mathcal{U}| = K,$$
   其中 $e_K(\omega_1, \dots, \omega_I) \triangleq \sum_{\mathcal{U} \subseteq \mathcal{I}, |\mathcal{U}|=K} \prod_{i \in \mathcal{U}} \omega_i$ 为 $K$ 阶初等对称多项式。由此导出第 $i$ 个专家被选中的边缘激活概率：
   $$P_i = \Pr(i \in \hat{\mathcal{S}}) = 1 - \frac{e_K(\omega_1, \dots, \hat{\omega}_i, \dots, \omega_I)}{e_K(\omega_1, \dots, \omega_I)}.$$
   **关键性质**：$P_i$ 是关于 $\omega_i$ 的严格单调递增函数（即 $\omega_i > \omega_j \iff P_i > P_j$）。这意味着**按重要性权重 $\omega_i$ 排序与按经验边缘激活概率 $P_i$ 排序完全等价**——在工程落地时无需反解多项式求 $\omega_i$，只需统计校准集上各专家的经验激活概率 $P_i$ 即可直接执行最优放置。

---

## 3. SpaceMoE 两级架构与问题形式化（论文第 IV 节）

### 3.1 两类计算角色与全网令牌中继

受限于单星内存与算力（例如传统宇航级 SBC（Single-Board Computer，单板计算机）RAD5545 仅配备 4 GB DDR3（Double Data Rate 3，第三代双倍数据率同步动态随机存取存储器）RAM（Random Access Memory，随机存取存储器）与 3.7 GFLOPS（Giga Floating-Point Operations Per Second，每秒十亿次浮点运算）算力），主模型假设**单颗卫星最多承载一个子网络（1 个网关模块或 1 个专家 FFN，二者互斥）**：

- **网关卫星（Gateway Satellite，$\phi_\ell$，共 $L$ 颗）**：第 $\ell$ 层网关卫星负责：(i) 聚合第 $\ell-1$ 层 $K$ 个激活专家发来的输出并完成残差与层归一化；(ii) 执行第 $\ell$ 层的带板上 KV 缓存自注意力与门控打分；(iii) 根据当前网络拓扑 $\mathcal{G}(n)$ 将 token 沿最短路分发至第 $\ell$ 层选中的 Top-$K$ 专家卫星（同时在第 $L$ 层网关处检查终止条件或将新生成 token 回传至第 $1$ 层网关）。
- **专家卫星（Expert Satellite）**：承载某一层的单个专家 $\mathrm{FFN}_{\ell, i}$，对网关发来的 token 执行前馈变换后，**直接沿最短路将输出发往下一层网关卫星 $\phi_{\ell+1}$**（当 $\ell = L$ 时发往首层网关 $\phi_1$）。
- **令牌中继（Token Relay）**：星座中所有卫星（包括未分配模型权重的空闲星）均在网络层根据包头与当前拓扑转发多跳数据包，无需解包应用层张量。

> **工程细节注记（残差传递）**：标准 Transformer 层的输出为 $\mathbf{h}_{\text{out}} = \mathbf{h} + \sum_{i \in \hat{\mathcal{S}}_\ell} \alpha_i \mathrm{FFN}_i(\mathrm{LN}(\mathbf{h}))$。当第 $\ell$ 层专家直接发往第 $\ell+1$ 层网关 $\phi_{\ell+1}$ 时，$\phi_{\ell+1}$ 还需要注意力后的残差向量 $\mathbf{h}$ 与门控权重 $\alpha_i$。由 $\phi_\ell \to \phi_{\ell+1}$ 直接并行发送残差包（最短路时延 $D_{\phi_\ell, \phi_{\ell+1}}(n)$），根据最短路三角不等式必有 $D_{\phi_\ell, \phi_{\ell+1}}(n) \le D_{\phi_\ell, s}(n) + D_{s, \phi_{\ell+1}}(n)$，因此残差直发路径永远不会晚于最慢专家支路到达，不改变公式 (22) 的层瓶颈时延结构——这与当前项目 `worker.py` 中 `A → J` 发送 `moe_residual`、`A → E → J` 发送专家结果的机制完全吻合！

### 3.2 第一级：环向分层子网划分与中心网关放置

利用圆柱网格在同轨方向（$y$ 轴）的环形周期结构（前提 $N_y \ge L$ 且 $N_x \lfloor N_y / L \rfloor \ge I + 1$），令环向均匀跨度 $y_\Delta = \lfloor N_y / L \rfloor$，将星座划分为 $L$ 个互不相交的环对齐子网 $\mathcal{N}_\ell = (\mathcal{V}_\ell, \mathcal{E}_\ell)$（公式 17）：

$$\mathcal{V}_\ell = \left\{(x, y) \;\middle|\; x \in \{0, \dots, N_x - 1\},\ y \in \{(\ell - 1)y_\Delta, \dots, \ell y_\Delta - 1\}\right\}, \qquad \ell = 1, \dots, L.$$

如此划分后，相邻层 $\ell$ 与 $\ell+1$ 的子网在轨向物理相邻，且末层子网 $\mathcal{V}_L$ 与首层子网 $\mathcal{V}_1$ 在轨道环上直接相邻（当 $N_y$ 整除 $L$ 时紧邻，否则仅隔 $N_y - L y_\Delta$ 跳），消除了自回归解码首尾回传的长距离跨星座开销。

在子网 $\mathcal{V}_\ell$ 内部，利用圆柱网格跨轨方向的对称性，将第 $\ell$ 层网关卫星固定放置在子网几何中心（公式 18）：

$$\phi_\ell^\star = \left(\left\lfloor \frac{N_x}{2} \right\rfloor,\ (\ell - 1)y_\Delta + \left\lfloor \frac{y_\Delta - 1}{2} \right\rfloor\right), \qquad \forall \ell \in \{1, \dots, L\}.$$

剔除网关星后，第 $\ell$ 层可用于放置专家的候选卫星集合为 $\mathcal{V}_\ell^{\text{ex}} \triangleq \mathcal{V}_\ell \setminus \{\phi_\ell^\star\}$，候选星数量 $V_\ell^e = |\mathcal{V}_\ell^{\text{ex}}| = N_x y_\Delta - 1 \ge I$。

### 3.3 第二级：子网内专家放置的 0-1 规划形式化

引入单射二进制放置矩阵 $\mathbf{X}_\ell = [X_{\ell, i, s}] \in \{0, 1\}^{I \times V_\ell^e}$（公式 19–20a）：

$$\sum_{s \in \mathcal{V}_\ell^{\text{ex}}} X_{\ell, i, s} = 1\ (\forall i \in \mathcal{I}_\ell), \qquad \sum_{i \in \mathcal{I}_\ell} X_{\ell, i, s} \le 1\ (\forall s \in \mathcal{V}_\ell^{\text{ex}}).$$

对任意候选卫星 $s \in \mathcal{V}_\ell^{\text{ex}}$，其在拓扑快照 $\mathcal{G}(n)$ 下的**路径时延**（Path Latency）定义为网关与专家计算时延加上「当前网关 $\to s \to$ 下一层网关」的两段多跳最短路路由时延之和（公式 21–22）：

$$\tau_{\ell, s}^{(n)} \triangleq T_{\ell, s}^{\text{cmp}} + T_{\ell, s}^{\text{rou}}(n), \qquad T_{\ell, s}^{\text{rou}}(n) = \begin{cases} D_{\phi_\ell^\star, s}(n) + D_{s, \phi_{\ell+1}^\star}(n), & \ell = 1, \dots, L - 1, \\ D_{\phi_L^\star, s}(n) + D_{s, \phi_1^\star}(n), & \ell = L. \end{cases}$$

由于每层需要等待被激活的 $K$ 个专家全部到达下一层网关才能完成聚合，层时延由**最慢激活专家**决定（公式 23–24）：

$$\hat{\tau}_{\ell, i}^{(n)}(\mathbf{X}_\ell) = \sum_{s \in \mathcal{V}_\ell^{\text{ex}}} X_{\ell, i, s} \tau_{\ell, s}^{(n)}, \qquad \tau_\ell^{(n)}(\mathbf{X}_\ell) = \max_{i \in \hat{\mathcal{S}}_{\ell, n}} \hat{\tau}_{\ell, i}^{(n)}(\mathbf{X}_\ell).$$

全模型 E2E（End-to-End，端到端）期望单 token 生成时延目标 $\mathbb{E}_{(\mathcal{G}, \hat{\mathcal{S}})}\left[\sum_{\ell=1}^L \tau_\ell^{(n)}(\mathbf{X}_\ell)\right] = \sum_{\ell=1}^L \mathbb{E}_{(\mathcal{G}, \hat{\mathcal{S}})}\left[\tau_\ell^{(n)}(\mathbf{X}_\ell)\right]$ 按层完全可分离（公式 25–26），因此可对每一层独立求解。

---

## 4. 期望层时延代理与最优闭式解（论文第 V 节与附录 IX）

### 4.1 期望路径时延代理（Surrogate Objective）

直接求解 $\mathbb{E}_{\mathcal{G}, \hat{\mathcal{S}}}[\max_{i \in \hat{\mathcal{S}}} \hat{\tau}_{\ell, i}^{(n)}(\mathbf{X}_\ell)]$ 耦合了随机图最短路与随机激活子集，且随拓扑演化动态迁移专家亿级/十亿级权重在星间链路上代价过高，不可行。因此论文固定放置矩阵 $\mathbf{X}_\ell$，先对每个候选卫星 $s \in \mathcal{V}_\ell^{\text{ex}}$ 求跨时间槽分布 $\alpha_n = \Pr(\mathcal{G} = \mathcal{G}(n))$ 的**期望路径时延**（公式 27）：

$$\bar{\tau}_s \triangleq \mathbb{E}_{\mathcal{G}}\left[\tau_s^{(n)}\right] = \sum_{n=1}^{N_T} \alpha_n \tau_s^{(n)} \quad (\text{略去层下标 }\ell).$$

将 $V^e$ 颗候选卫星按期望路径时延非降序重排编号：

$$\bar{\tau}_1 \le \bar{\tau}_2 \le \dots \le \bar{\tau}_I \le \dots \le \bar{\tau}_{V^e}.$$

显然，将任何专家放到排名超过 $I$ 的高时延卫星上绝不可能优于放入前 $I$ 颗低时延卫星，因此放置矩阵退化为 $I \times I$ 置换矩阵 $\mathbf{X} \in \{0, 1\}^{I \times I}$，代理目标函数（称为**层计算时延 Layer Computation Latency**）写为（公式 31–34）：

$$\min_{\mathbf{X} \in \Pi_I}\ \bar{\tau}_{\text{c}}(\mathbf{X}) \triangleq \mathbb{E}_{\hat{\mathcal{S}}}\left[\max_{i \in \hat{\mathcal{S}}} \sum_{s=1}^I X_{i, s} \bar{\tau}_s\right].$$

### 4.2 引理 1、引理 2 与定理 1

定义最慢激活卫星的时延秩下标 $R_{\mathbf{X}} \triangleq \max_{i \in \hat{\mathcal{S}}} \sum_{s=1}^I s X_{i, s} \in \{K, \dots, I\}$，以及放置 $\mathbf{X}$ 下第 $s$ 个时延槽位被赋予的专家重要性权重 $\tilde{\omega}_s(\mathbf{X}) \triangleq \sum_{i=1}^I X_{i, s} \omega_i$：

- **引理 1（基于 CDF（Cumulative Distribution Function，累积分布函数）的层时延分解，公式 37）**：令 $\bar{\tau}_0 \triangleq 0$，$\Delta\bar{\tau}_s \triangleq \bar{\tau}_s - \bar{\tau}_{s-1} \ge 0$，通过交换求和次序（Abel 分部求和）可得：
  $$\bar{\tau}_{\text{c}}(\mathbf{X}) = \sum_{s=K}^I \Pr(R_{\mathbf{X}} = s)\bar{\tau}_s = \sum_{s=1}^I \big(1 - \Pr(R_{\mathbf{X}} < s)\big)\Delta\bar{\tau}_s.$$
  由于 $\Delta\bar{\tau}_s \ge 0$，对所有 $s$ 一致增大 $\Pr(R_{\mathbf{X}} < s)$ 即可严格（或非增地）减小 $\bar{\tau}_{\text{c}}(\mathbf{X})$。
- **引理 2（最慢激活卫星秩的 CDF，公式 40）**：对任意 $s \in \{K+1, \dots, I\}$，事件 $\{R_{\mathbf{X}} < s\}$ 等价于全部 $K$ 个被激活专家均落在前 $s-1$ 个时延槽位 $\{1, \dots, s-1\}$ 中，故在 PPSWOR 模型下：
  $$\Pr(R_{\mathbf{X}} < s) = \frac{e_K\big(\tilde{\omega}_1(\mathbf{X}), \dots, \tilde{\omega}_{s-1}(\mathbf{X})\big)}{e_K(\omega_1, \dots, \omega_I)}$$
  （且对 $s \le K$ 有 $\Pr(R_{\mathbf{X}} < s) = 0$）。分母对 $\mathbf{X}$ 不变，分子在非负象限上关于各分量单调递增。
- **定理 1（最优层内专家放置，公式 42）**：采用邻项交换法（Exchange Argument）——若存在某个槽位 $a \in \{1, \dots, I-1\}$ 使得 $\tilde{\omega}_a(\mathbf{X}) < \tilde{\omega}_{a+1}(\mathbf{X})$，交换槽位 $a$ 与 $a+1$ 上的专家得到 $\mathbf{X}'$，则对所有 $s \ne a+1$ 前缀多重集不变故 $\Pr(R_{\mathbf{X}'} < s) = \Pr(R_{\mathbf{X}} < s)$，而在 $s = a+1$ 处前缀中的 $\tilde{\omega}_a$ 被更大的 $\tilde{\omega}_{a+1}$ 替换，使 $\Pr(R_{\mathbf{X}'} < a+1) \ge \Pr(R_{\mathbf{X}} < a+1)$（当 $a \ge K$ 时严格大于），从而 $\bar{\tau}_{\text{c}}(\mathbf{X}') \le \bar{\tau}_{\text{c}}(\mathbf{X})$。结合 $P_i$ 关于 $\omega_i$ 的单调性，得到全局最优闭式策略：
  > 将专家按激活概率降序重排 $P_1 \ge P_2 \ge \dots \ge P_I$，将候选卫星按期望路径时延升序重排 $\bar{\tau}_1 \le \bar{\tau}_2 \le \dots \le \bar{\tau}_{V^e}$，令第 $i$ 高频激活专家放置在期望路径时延第 $i$ 小的卫星上（$X_{i, i}^\star = 1$，$i = 1, \dots, I$）。

### 4.3 工程补充：$\mathcal{O}(I K)$ 动态规划精确计算 $e_K$ 与精确无拒绝采样

在代码中若要数值评估任意放置 $\mathbf{X}$ 的理论代理时延 $\bar{\tau}_{\text{c}}(\mathbf{X})$（或校验定理 1），切勿暴力枚举 $\binom{I}{K}$ 个子集。可利用 DP（Dynamic Programming，动态规划）递推表 $E[m][k] \triangleq e_k(\tilde{\omega}_1, \dots, \tilde{\omega}_m)$ 在 $\mathcal{O}(I K)$ 时间内一次性算出所有前缀的 $K$ 阶初等对称多项式：

$$E[0][0] = 1,\quad E[0][k] = 0\ (k \ge 1); \qquad E[m][k] = E[m-1][k] + \tilde{\omega}_m \cdot E[m-1][k-1]\quad (1 \le m \le I,\ 1 \le k \le K).$$

于是对任意 $s \in \{1, \dots, I\}$，直接有 $\Pr(R_{\mathbf{X}} < s) = E[s-1][K] / E[I][K]$，代入公式 (37) 即可精确求得 $\bar{\tau}_{\text{c}}(\mathbf{X})$。此外，利用同一张 DP 表从 $m = I$ 逆向扫描至 $1$（若尚需选 $k$ 个元素，则以条件概率 $\frac{\tilde{\omega}_m E[m-1][k-1]}{E[m][k]}$ 选中第 $m$ 项），还可在 $\mathcal{O}(I K)$ 时间内对公式 (12) 的 PPSWOR 分布做**零拒绝精确随机采样**，用于大规模仿真验证。

---

## 5. 单星多专家扩展与论文实验基准（论文第 VI–VII 节）

### 5.1 单星多专家扩展（$N_E \ge 2$，公式 43–44）

当新一代宇航计算平台（如 Frontgrade SBC-2A72 配备 8 GB 内存/10 GFLOPS，或 SpaceCloud iX10 配备 24 GB 内存/$\le 26$ TOPS（Tera Operations Per Second，每秒万亿次运算），在 FP16 或 INT8（8-bit Integer，8 位整型）下可驻留 2–12 个专家）允许单颗候选星最多承载 $N_E \ge 2$ 个专家时，若单步在卫星 $s$ 上同时激活了 $q_s(\hat{\mathcal{S}}_\ell) \in [0, N_E]$ 个专家，该星的有效时延推广为：

$$\tilde{T}_{\ell, s}(\hat{\mathcal{S}}_\ell) \triangleq \bar{T}_{\ell, s} + \frac{q_s(\hat{\mathcal{S}}_\ell)}{\eta_s}\bar{T}_{\text{ex}} + T_{\text{ga}}, \qquad T_{\max}(\hat{\mathcal{S}}_\ell) = \max_{s:\, q_s(\hat{\mathcal{S}}_\ell) \ge 1} \tilde{T}_{\ell, s}(\hat{\mathcal{S}}_\ell),$$

其中 $\eta_s \ge 1$ 刻画星上并行执行能力：

- **传播受限区（Propagation-limited，$\eta_s$ 较大或路由时延远大于单专家计算时延）**：争用项可忽略，最优策略退化为把每颗卫星视作提供 $N_E$ 个时延均为 $\bar{T}_{\ell, s}$ 的槽位，仍按定理 1 将最高频专家依次填入最低路由时延卫星；
- **计算受限区（Compute-limited，$q_s \bar{T}_{\text{ex}} / \eta_s$ 占主导）**：将多个高频共现专家挤在同一颗低时延星上会导致 $q_s(\hat{\mathcal{S}}_\ell)$ 增大、引发算力排队瓶颈，此时需要在多颗低时延卫星之间分散高频专家以平衡「传播时延—计算争用」权衡。

### 5.2 论文实验参数与三组消融基线

论文第 VII 节采用的标准评测参数与三组对照基线如下（供本项目复现对齐）：

- **星座与链路参数**：$N_x = 33$ 轨道面，$N_y = 32$ 星/轨，相位因子 $F = 13$，共 $1056$ 星；高度 $H = 550\text{ km}$，倾角 $87^\circ$；$N_T = 200$ 时间槽；激光速率 $\ge 100\text{ Gbps}$；角速率门限 $\dot{\theta}_\delta = 0.12\text{ rad/s}$；空间天气链路存活率 $P^{\text{sw}} = 0.95$；单星有效算力 $10.4 \times 70\% = 7.28\text{ GFLOPS}$。
- **模型参数**：LLaMA-MoE-3.5B（总参数 6.7B，激活参数约 3.5B；$L = 32$ 层，每层 $I = 8$ 专家，Top-$K = 2$，共 $32$ 个网关 + $256$ 个专家 = $288$ 个活跃子网模块；序列长度 4096 下单次前向计算量 $36.3\text{ TFLOPs}$（Tera Floating-Point Operations，万亿次浮点运算））。
- **四组对比策略（消融阶梯）**：
  1. **`RandPlace`（全网随机放置）**：不做环向子网划分，将 $L$ 个网关与 $L \times I$ 个专家在全部 $|\mathcal{V}|$ 颗卫星上随机无放回分配（每星最多 1 个模块）；
  2. **`RandIntra`（环向子网 + 子网内全随机）**：按公式 (17) 做环向分层子网划分 $\mathcal{V}_1, \dots, \mathcal{V}_L$，但在每个子网 $\mathcal{V}_\ell$ 内随机选择网关星与 $I$ 颗专家星（隔离验证**层间环向子网划分**的收益）；
  3. **`RandIntra-CG`（环向子网 + 中心网关 + 专家随机）**：在 `RandIntra` 基础上按公式 (18) 将网关固定在子网中心 $\phi_\ell^\star$，但 $I$ 个专家仍在 $\mathcal{V}_\ell^{\text{ex}}$ 中随机分配（隔离验证**中心网关放置**的收益）；
  4. **`SpaceMoE`（完整算法）**：环向子网划分 + 中心网关 $\phi_\ell^\star$ + 定理 1 激活感知专家排序映射（隔离验证**激活概率—期望路径时延单调匹配**的收益，在论文 8 个评测集上相对 `RandIntra-CG` 再降时延 2 倍以上，相对 `RandPlace` 降低 3–5 倍）。
