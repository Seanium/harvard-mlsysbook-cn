![机群性能工程蓝图：从物理机群容量到有效模型进度的三层有效吞吐率核算与全栈剖析架构](/assets/images/vol2-09-performance-engineering/cover_performance_engineering_blueprint_labeled.webp)

<div class="callout" markdown="1">

**本篇精研导读：从“满载幻觉”到机群性能铁律**

在万卡规模的 AI 基础设施中，最危险的盲区不是宕机告警，而是**“95% 分配率 + 90% GPU 活跃度”掩盖下的低有效产出**。本章把前八章分散在存储、网络、并行切分、容错与编排各层的局部指标，收束进一套严格正交、绝不重算的乘法核算体系（**ML Productivity Goodput, MPG**），并给出可落地的系统级剖析与优化工程闭环。

本精研版围绕六条系统工程主线展开深度推导：
1. **三层边界与望远镜约分**：MPG 乘法恒等式、可加损耗份额展开与边界-归属分离铁律；
2. **契约化测量与分层降噪**：三阶定位梯子、512 GB 追踪爆炸的采样治理与灰故障尾分位捕获；
3. **调度与运行时的跨层耦合**：残缺成组（Partial Gang）上限与“硬件故障 + 强制抢占”联合 Young–Daly 最优周期推导；
4. **单机铁律到机群定律的稀释效应**：强/弱扩展下内核加速衰减证明、Roofline 实测算术强度与九大追踪签名；
5. **程序级三大杠杆的物理极限**：GSPMD 布局审计、$\alpha$-$\beta$ 模型下的梯度累积算术、NCCL 资源争用与 FlashAttention/CUDA Graph 定量收益；
6. **乘积比值法则与效率前沿**：边界机械耦合、编译摊销盈亏平衡方程以及成本-时间帕累托前沿。

</div>

## 一、机群容量流失全景与双工作负载对照

在单一节点内，算力瓶颈主要由 HBM 带宽、片上 SRAM 容量与张量核心吞吐决定；一旦扩展至多租户共享集群，硬件容量会在**分配前（Pre-allocation）**、**步间中断（Inter-step）**与**步内低效（Intra-step）**三个物理截面上连续折损。

以 Meta 在 16,384 张 H100 上预训练 Llama 3 405B 为工程标尺：即使在独占集群（无多租户排队与碎片）上实现了 $>90\%$ 的有效训练时间与约 $41\%$ 的稳态 MFU，其持有峰值算力转化为有效进度的比例也仅约 $0.90 \times 0.41 \approx 37\%$。本章构建了一对同源对照工作负载贯穿全栈分析：

| **维度** | **训练贯穿案例（Llama 2 70B Training）** | **推理孪生案例（Llama 2 70B Serving Replica）** |
|:---|:---|:---|
| **硬件拓扑** | 128 × H100（16 节点 × 8 卡），共享多租户集群 | 8 × H100（单节点不可分割成组），推理服务池 |
| **并行策略** | 节点内 8 路 TP（NVLink）+ 节点间 16 路 DP（NDR IB） | 节点内 8 路 TP（每层激活 AllReduce） |
| **理想物理基线** | 算术峰值（989 TFLOP/s/卡 BF16/FP16）$\rightarrow$ **MFU** | 纯权重 HBM 带宽下限（5.2 ms/Token）$\rightarrow$ **MBU** |
| **核心瓶颈机制** | 共享池残缺成组（0.65）、输入等待与抢占（0.90）、跨节点暴露通信（0.48） | 节点内碎片阻断整节点放置、5.7 min 冷启动、batch=1 访存与 12–24 ms 派发开销 |
| **系统边界划分** | 小时至数周尺度稳态/周期核算 | 稳态持续流下的损耗归本章；突发到达引发的排队延迟归第 10 章 SLO 分析 |

## 二、ML Goodput 乘法核算体系与边界正交性

### 2.1 三因子望远镜恒等式与灵敏度推导

Google 针对大规模 TPU 机群提出的 **ML 生产率有效吞吐（MPG）** 将机群容量-时间（$\text{Capacity-Time}$）拆解为三个首尾严密相接的无量纲因子：

$$\text{MPG} = \underbrace{\frac{T_{\text{all-allocated}}}{T_{\text{in-service}}}}_{\eta_{\text{scheduling}}} \times \underbrace{\frac{T_{\text{productive}}}{T_{\text{all-allocated}}}}_{\eta_{\text{runtime}}} \times \underbrace{\frac{T_{\text{ideal}}}{T_{\text{productive}}}}_{\eta_{\text{program}}} = \frac{T_{\text{ideal}}}{T_{\text{in-service}}}$$

![ML 有效吞吐率三边界链条：容量依次穿越完整分配、Checkpoint 保留步与理想硬件速率边界，任何损耗仅在其未能穿越的首条边界处计费一次](/assets/images/vol2-09-performance-engineering/performance_engineering_goodput_boundaries.svg)

这一望远镜式（Telescoping）约分蕴含两条至关重要的工程推论：

**推论 1（按时间顺序展开的可加损耗份额）**：总效率缺口 $1 - \text{MPG}$ 可唯一分解为三项非重叠份额：

$$1 - \eta_s \eta_r \eta_p = \underbrace{(1 - \eta_s)}_{\text{调度边界损耗}} + \underbrace{\eta_s (1 - \eta_r)}_{\text{运行时边界损耗}} + \underbrace{\eta_s \eta_r (1 - \eta_p)}_{\text{程序边界损耗}}$$

以 Llama 3 405B 独占集群（$\eta_s = 1, \eta_r \approx 0.90, \eta_p \approx 0.41$）代入：运行时损耗占 $10\%$，程序损耗占 $0.90 \times 0.59 \approx 53\%$，有效进度仅 $37\%$。可见在顶级工程团队运维的万卡独占集群上，**程序边界的损耗体量是可靠性边界的五倍以上**。

**推论 2（边际收益偏导法则）**：对 $\text{MPG} = \eta_s \eta_r \eta_p$ 取全微分：

$$d(\text{MPG}) = (\eta_r \eta_p)\, d\eta_s + (\eta_s \eta_p)\, d\eta_r + (\eta_s \eta_r)\, d\eta_p$$

或者写成相对变化率形式：

$$\frac{d(\text{MPG})}{\text{MPG}} = \frac{d\eta_s}{\eta_s} + \frac{d\eta_r}{\eta_r} + \frac{d\eta_p}{\eta_p}$$

这意味着：**任何一个因子提升 1 个绝对百分点，其对全局 MPG 的边际贡献等于另外两个因子的乘积；因子当前基数越低，同等绝对百分点带来的相对增益越大。** 这直接否定了“哪块历史损耗大就先修哪块”的直觉谬误。

### 2.2 核算边界 vs 修复归属：防重算铁律

工程实践中极易混淆“损耗记在哪个因子”与“工单派给哪个团队”。如果将僵尸作业（已持有完整分配但停滞）扣在调度有效吞吐率里，就破坏了 $T_{\text{all-allocated}}$ 的抵消条件导致双重扣减。正确架构必须将**首条失守边界**与**优化杠杆归属**双轨并列：

| **典型异常现象** | **首条失守边界 $\rightarrow$ 计入因子** | **物理根因与修复归属层** | **为何不可混记** |
|:---|:---|:---|:---|
| 残缺成组占卡等待 | 完整分配 $\rightarrow$ **调度** | 编排层（原子 `PodGroup` 准入） | 同步作业无法推进半步，不属于有效持有 |
| 静态配额块闲置未跑 | 保留步 $\rightarrow$ **运行时** | 编排层（配额回收与借用） | 已占完整分配；回收后若无借用方仅转为调度损耗 |
| 慢节点（Straggler） | 理想速率 $\rightarrow$ **程序** | 容错层（检测并替换慢节点） | 作业正常产步并落盘，只是步速被拖慢；替换需权衡重启运行时损耗 |
| 强制抢占（Preemption） | 保留步 $\rightarrow$ **运行时** | 编排层（抢占预算）+ 容错层（加密 Checkpoint） | 驱逐由调度触发，但擦除的是已持有期间的步进度 |
| 异步 Checkpoint 刷盘 | 理想速率 $\rightarrow$ **程序**（带宽争用） | 存储层与容错层（IO 限速/隔离） | 无同步停顿，但后台抢占 PCIe/网卡拉长保留步 |
| 步间数据加载停顿 | 保留步 $\rightarrow$ **运行时** | 数据存储层（预取/缓存流水线） | 阻止训练步启动，需从步时中单独剥离 |

### 2.3 MFU、HFU、MBU 与 Goodput 四大家族辨析

- **MFU vs HFU**：在编译与激活重计算（Activation Checkpointing）之前固定模型架构必需浮点量 $O_{\text{useful}}$。$\text{MFU} = \frac{O_{\text{useful}} / (N R_{\text{peak}})}{T_{\text{step}}}$ 严格等于算术受限负载的 $\eta_{\text{program}}$；而 $\text{HFU}$ 计入重计算 FLOPs，因此 $\text{HFU} - \text{MFU}$ 精准量化了“以算力换显存”的税率。
- **MBU（纯权重下限口径）**：小批量解码的算术强度远低于 H100 FP16 脊点（~295 FLOP/byte），batch=1 仅用 0.3% 算力峰值。本章刻意定义纯权重带宽下限（不把 KV Cache 塞进分母），令长上下文 KV Cache 读取延迟显性表现为 MBU 下降，避免长序列访存膨胀被分母掩盖。
- **四类 Goodput 的正交定位**：**运行级 Goodput**（单作业抗故障推进率）$\subset$ **MPG**（全机群三因子容量转化率）；**SLO Goodput**（在 MPG 之上叠加 TTFT/TPOT 尾延迟达标过滤）；**统计 Goodput**（Pollux 风格，以每样本收敛效率加权吞吐，防止超临界大批量虚增 MFU 却拖慢收敛）。

## 三、契约化测量、三阶定位梯子与采样治理

### 3.1 测量契约与软件红利隔离

没有锁定混杂变量的性能数字毫无工程价值。在相同 8 卡 DGX H100 硅片上，仅将推理栈从 TensorRT 9.0 升级到 10.8，MLPerf 离线吞吐就在 GPT-J 上暴涨 **2.7×**、在 Llama 2 70B 上涨 **1.4×**、在 SDXL 上涨 **1.2×**（而高度成熟的 ResNet-50/BERT 持平）。因此测量契约必须同时锁死五维要素：**工作负载与质量门禁**、**系统状态（硬件拓扑/功耗/全栈软件版本/池策略）**、**计时边界（冷启动 vs 稳态同步）**、**统计口径（同窗口/分母/P99 分位数）**以及**推理开环发压**。

三大因子的观测窗口尺度差异决定了它们绝不能用一次短跑测完：
- $\eta_{\text{program}}$：步内高频复现 $\rightarrow$ 数百个稳态预热步即可收敛；
- $\eta_{\text{runtime}}$：低频高损事件 $\rightarrow$ 必须远超集群 MTBF（128 卡示例 $\text{MTBF} \approx 302\text{ h} \approx 12.6$ 天，单日剖析大概率零故障），需跨越数天至数周；
- $\eta_{\text{scheduling}}$：昼夜/项目波峰波谷 $\rightarrow$ 必须覆盖完整需求周期。

### 3.2 三阶定位梯子与 512 GB 追踪爆炸治理

诊断任何机群产出不足，必须严格按成本递增、覆盖递减的三级遥测阶梯自顶向下排查：

![流失因子三阶定位梯子：先以零开销全覆盖的调度器记录敲定调度因子，再用轻量作业时间线敲定运行时因子并探测步慢，最后才对目标并行组抓取短窗口步追踪](/assets/images/vol2-09-performance-engineering/performance_engineering_localization_ladder.svg)

1. **调度器记录**（0 额外开销，全池覆盖）$\rightarrow$ 依赖显式 `PodGroup` **成组齐备时间戳**，敲定 $\eta_{\text{scheduling}}$；若用首步时刻反推，会把编译与进程启动错算成调度损耗。
2. **作业时间线**（每步数个标量，全作业常驻）$\rightarrow$ 敲定 $\eta_{\text{runtime}}$，独立记录每步 `input_wait` 与逐 Rank 步计时器，瞬间分辨数据停顿 vs 步内慢卡。
3. **训练步追踪**（极高开销，窄窗口）$\rightarrow$ 仅在前两级证实“保留步偏慢”后启动。

在千卡级集群上，单卡 5 秒 Nsight trace 约 500 MB，1,024 卡全抓就是 **512 GB**，且会引发显著的剖析海森堡效应（插桩改变流重叠形态）。生产系统的解法是**常驻轻量热力图 + 阈值触发对照抓取**（如 MegaScale 用常驻 CUDA Event 热力图识别出 0.5% 异常慢节点与 10% 慢前向宿主机，剔除后立涨 0.7% MFU），辅以**跨规模/阶段/时段的分层统计剖析**（Google-Wide Profiling 范式，严禁只采承担 Checkpoint/日志的 Rank 0）。同时配合五级回归防线（小规模金丝雀、机群基线、灰故障尾分位监控、启动恢复基线、分配碎片基线）与灰度发布（牢记 Cloudflare 2019 正则回溯导致 27 分钟全网流量暴跌 82% 的教训——功能正确不代表执行代价安全）。

## 四、调度与运行时有效吞吐率的定量耦合

### 4.1 共享池调度极限与 U 形规模曲线

在贯穿示例的共享池快照中（80% 已指派，其中 15% 为残缺成组占卡，另有 5% 位于完整分配内等待数据输入）：
- $\eta_{\text{scheduling}} = 0.80 - 0.15 = 0.65$，调度损耗高达 $35\%$；
- 启用原子成组准入消除全部 15% 残缺占卡后，$\eta_{\text{scheduling}}$ 的结构上限为 $0.80$（前提是回填与装箱能把释放的卡全部塞进完整作业）；
- 跨越 0.80 以上需要查队列深度：有队说明碎片/刚性配额困住了卡（调度问题），无队说明需求不足（容量规划/配额借用问题）。

在生产大盘中（如 Google TPU 机群 >95%），调度有效吞吐率随作业规模呈 **U 形分布**：超大作业受抢占豁免保护（重拉代价太高），单节点小作业被用作碎片填缝机极易恢复，抢占压力集中砸在中等规模成组上。对于 8 卡推理副本，由于最小调度粒度是整台 8 卡节点，节点内碎片（每台机零散占走 1–2 卡）会直接导致整节点可用数为零。

### 4.2 五项运行时损耗合成与抢占-容错耦合推导

将各子系统归属模型统一到作业完整持有时间分母下，一阶运行时总损耗为：

$$1 - \eta_{\text{runtime}} \approx \frac{T_{\text{startup}}}{T_{\text{wall}}} + f_{\text{stall}} + W(T_{\text{ckpt}}) + \frac{T_{\text{recovery}}}{\text{MTBF}_{\text{system}}} + \lambda_{\text{preempt}} \, T_{\text{preempt}}$$

对 128 卡 Llama 2 70B（运行 1 周，每天 1 次强制抢占，共享存储分得 100 GB/s 使单次写盘 $\delta = 9.8\text{ s}$，全组件 $\text{MTBF} \approx 302\text{ h}$）：

| **运行时损耗项** | **128 卡贯穿示例计算** | **占比** | **随规模 $N$ 演变规律** |
|:---|:---|---:|:---|
| **首次冷启动** | $5.2\text{ min} / (7 \times 1440\text{ min})$ | $0.05\%$ | 与 $N$ 基本无关，但对 1 小时短作业暴涨至 ~9% |
| **数据输入停顿** | $5\% / \eta_{\text{scheduling}} = 5\% / 0.65$ | **$7.70\%$** | 取决于存储带宽扩展，单机配比固定时近似平直 |
| **Checkpoint 浪费** | 写盘 $9.8\text{ s}/77\text{ min} \approx 0.2\%$ + 故障重算 $77\text{ min}/(2 \times 302\text{ h}) \approx 0.2\%$ | $0.40\%$ | 按 $\sqrt{2 \delta / \text{MTBF}(N)} \propto \sqrt{N}$ 随规模迅速增长 |
| **故障检测与恢复** | $6.2\text{ min} / 302\text{ h}$ | $0.03\%$ | 按 $T_{\text{recovery}} / \text{MTBF}(N) \propto N$ 随规模线性膨胀 |
| **强制抢占损耗** | $1\text{ 次/天} \times 20.2\text{ min} / 1440\text{ min}$ | **$1.40\%$** | 取决于优先级与抢占预算（若无上限达 12 次/天则飙升至 16.8%） |
| **合计** | $\eta_{\text{runtime}} \approx 0.90$ | **~9.6% (~10%)** | 在 **~13,000 GPUs** 处，Checkpoint+恢复反超输入停顿，16,384 卡下总损耗达 ~18% |

**关键跨层耦合推导（抢占修正 Young–Daly 周期）**：
经典 Young–Daly 最优周期 $T_{\text{ckpt}}^* = \sqrt{2 \delta \cdot M_{\text{eff}}}$ 中的有效平均中断间隔 $M_{\text{eff}}$ 必须合并**硬件故障率**与**强制抢占率**：

$$\lambda_{\text{total}} = \lambda_{\text{hw}} + \lambda_{\text{preempt}} = \frac{1}{302\text{ h}} + \frac{1}{24\text{ h}} \approx 0.00331 + 0.04167 = 0.04498\text{ h}^{-1} \implies M_{\text{eff}} \approx 22.23\text{ h}$$

代入写盘耗时 $\delta = 9.8\text{ s} = 0.002722\text{ h}$：

$$T_{\text{ckpt, coupled}}^* = \sqrt{2 \times 9.8\text{ s} \times (22.23 \times 3600\text{ s})} \approx \sqrt{1.569 \times 10^6}\text{ s} \approx 1252\text{ s} \approx \mathbf{20.9\text{ min}}$$

相比只考虑硬件故障算出的 77 分钟（随机抢占平均白扔 $77/2 = 38.5\text{ min}$），联合优化后最优周期缩短至约 **21 分钟**，将每次随机强制抢占的期望重算代价从 38.5 分钟直降至 **10.4 分钟**！

<div class="callout" markdown="1">

**工程警示：相同的 0.90 汇总分，截然相反的优化方向**

128 卡贯穿示例与 16,384 卡 Llama 3 405B 的运行时有效吞吐率竟然都是 **0.90**，但前者 91% 的运行时损耗来自共享池的数据输入停顿与抢占（容错项仅 0.4%），而后者在独占集群上几乎全部与高频硬件故障博弈。**绝不可只看汇总因子下单优化，必须按五项分解直击最大项。** 对推理副本亦然：5.7 分钟冷启动在日更副本上仅损 0.4%，在 1 小时突发扩容副本上却损 9%。

</div>

## 五、程序有效吞吐率：从单机铁律到四级步追踪

### 5.1 性能铁律向机群定律的映射与内核收益稀释

单设备性能铁律将局部执行时间拆解为访存、算术与延迟开销三项：

$$T_{\text{local}} = \frac{D_{\text{vol}}}{\text{BW}} + \frac{O}{R_{\text{peak}} \cdot \eta_{\text{hw}}} + L_{\text{lat, dispatch}}$$

扩展至 $N$ 卡分布式训练步时，机群定律（Fleet Law）给出端到端步时：

$$T_{\text{step}}(N) = \frac{T_{\text{compute}}}{N} + \underbrace{T_{\text{comm}}(N) + T_{\text{sync}}(N) - T_{\text{overlap}}}_{T_{\text{exposed}}(N)}$$

设某内核优化将局部项 $\frac{T_{\text{compute}}}{N}$ 加速了 $s > 1$ 倍（例如 $s=2$），并设局部计算在优化前占总步时的比例为 $f_{\text{local}}(N) = \frac{T_{\text{compute}}/N}{T_{\text{step}}(N)}$，则整步加速比服从 Amdahl 限制：

$$S_{\text{fleet}}(N) = \frac{1}{1 - f_{\text{local}}(N)\left(1 - \frac{1}{s}\right)}$$

无论是**强扩展**（$T_{\text{compute}}/N$ 随 $N$ 缩小而通信/同步不缩）还是**弱扩展**（单卡局部工作不变，但 $T_{\text{exposed}}(N)$ 随 $N$ 增大，例如贯穿示例由单节点 181 ms 涨至 128 卡 245 ms，多出 64 ms 暴露通信同步使 $f_{\text{local}}$ 跌至 $181/245 \approx 74\%$），$f_{\text{local}}(N)$ 均随 $N$ 单调下降。这就是为什么单卡实测提速 20% 的内核，放到万卡集群上往往只剩个位数的端到端提升。

![小批量解码的单卡性能铁律分布：数据搬运项主导了推理副本的步时](/assets/images/vol2-09-performance-engineering/performance_engineering_iron_law_bars.svg)

![机群规模下的 MFU 折损：从单节点 65% 基线扩展至 128 卡 48% MFU，74% 的相对节点扩展效率决定了机群程序有效吞吐率](/assets/images/vol2-09-performance-engineering/vol2_performance_engineering_margin_004.svg)

> **指标防重算核对**：$\text{MFU}_{\text{fleet}} = \text{MFU}_{\text{node}} \times \text{Scaling Efficiency}_{\text{node}} = 0.65 \times \frac{181}{245} \approx 0.48$。若报告中已给出机群 MFU，**严禁**再乘一次扩展效率。

### 5.2 四级剖析钻取、决策树与实测 Roofline

进入程序有效吞吐率诊断后，严禁盲查底层硬件计数器，必须按四级剖析阶梯（机群指标 $\rightarrow$ 分布式算子追踪 $\rightarrow$ 单卡内核时间线 $\rightarrow$ 硬件性能计数器）逐级剪枝：

![四级性能剖析层级：仅在上一级暴露异常的 Rank 与时间窗口上向下展开细节](/assets/images/vol2-09-performance-engineering/profiling-hierarchy.svg)

同时配合**性能铁律分诊决策树**，优先排查计算流是否真忙（警惕 `nvidia-smi` 被 NCCL 自旋内核撑到 100% 的假象），先把 I/O 停顿与 CPU 预处理踢回运行时有效吞吐率，把通信空洞指向暴露通信，最后才把真正繁忙的计算内核送入 Roofline 判别：

![性能铁律分诊决策树：区分运行时输入/CPU 停顿、暴露通信与 Roofline 访存/计算受限区，所有分支闭环回归重新剖析](/assets/images/vol2-09-performance-engineering/diagnostic-flow.svg)

**实测算术强度诊断实例**：
- **H100 FP16 脊点**：$I_{\text{ridge}} = \frac{989\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 295\text{ FLOP/byte}$。
- **LayerNorm 实测**：5 TFLOP/s、2.8 TB/s $\implies I_{\text{measured}} = 1.8\text{ FLOP/byte} \ll 295$，且已达峰值带宽的 $83.6\%$。结论：算力再翻倍也 0 加速，唯有算子融合削减 $D_{\text{vol}}$。
- **70B 推理副本 batch=1 解码**：每张 H100 持有 $70\text{B}/8 = 8.75\text{B}$ 参数，FP16 权重 $17.5\text{ GB}$，纯权重流式读取下限 $17.5\text{ GB} / 3.35\text{ TB/s} \approx \mathbf{5.2\text{ ms/Token}}$，算力仅占峰值 $0.3\%$，必须用 MBU 评估而非 MFU。

## 六、程序有效吞吐率的三大恢复杠杆与物理极限

### 6.1 杠杆一：编译器推导切分（GSPMD）与集合通信审计

通过逻辑设备网格（如 `model=8` 映射节点内 NVLink、`data=16` 映射跨节点织物）加少量种子分片标注，编译器执行**分片传播**自动合成与 Megatron 等价的通信计划（列切 Gate/Up 无通信 $\rightarrow$ 行切 Output 插 `model` 轴 AllReduce $\rightarrow$ 反向权重梯度插 `data` 轴梯度归约），实现“换并行策略只改标注不改模型代码”，且 SPMD 单二进制编译时间不随卡数增长。

![从分片标注到集合通信：编译器沿设备网格自动推导中间张量布局并插入对应的节点内与跨节点集合原语](/assets/images/vol2-09-performance-engineering/performance_engineering_device_mesh.svg)

**核心工程审计动作**：编译器内置代价模型并非总是全局最优。每次修改标注后，必须在步追踪中按**原语类型 × 网格轴**统计集合通信次数——若每层多出一个计划外的 `AllGather`，即可断定存在标注冲突或隐式 Reshape 触发了反复重分片。

### 6.2 杠杆二：通信计算重叠、梯度累积算术与 SM 竞争

用 $\alpha$-$\beta$ 集合通信模型对贯穿示例的两类通信做物理定量边界核算：

1. **跨节点 `data` 轴全量梯度归约（Ring AllReduce）**：
   - 单卡 16-bit 梯度分片：$M = \frac{70 \times 10^9}{8} \times 2\text{ B} = 17.5\text{ GB}$；
   - $P=16$ 节点 Ring AllReduce 单卡发送量：$\frac{2(P-1)}{P} M = \frac{30}{16} \times 17.5 = 32.8125\text{ GB}$；
   - 单口 NDR InfiniBand 满速（$50\text{ GB/s}$）下限：$T_{\text{AR}} = \frac{32.8125}{50} \approx \mathbf{656\text{ ms}}$（是 245 ms 微批步的 **2.7×**！）；
   - 即使分片优化器状态（ZeRO/FSDP），反向阶段需重叠的 ReduceScatter 仍需 $\frac{P-1}{P} M / 50 \approx \mathbf{328\text{ ms}} > 245\text{ ms}$。
   - **架构必然结论**：单微批内绝对无法隐藏跨节点梯度归约，必须采用**梯度累积**。为将完全暴露的归约压在优化器步的 $5\%$ 以内，需累积计算时长 $19 \times 0.656 \approx 12.5\text{ s}$，即 $12.5 / 0.245 \approx \mathbf{51\text{ 个微批}}$（1.8M Token/更新，摊薄后每微批增约 13 ms，完整步 MFU 从 0.48 降至 **0.456**）。
2. **节点内 `model` 轴张量并行 AllReduce**：
   - 单微批激活交换点约 36 MB，前反向共 320 次交换，走 NVLink 带宽下限约 **45 ms**（占 181 ms 单节点基线约 25%）。因强串行依赖，须靠双微批交错或**细粒度 GEMM-Collective 分块流水**隐藏。
3. **8 卡推理副本 batch=1 解码 AllReduce**：
   - 隐藏维 8,192 的单 Token FP16 激活仅 **16.4 KB**，8 卡 Ring 单卡传输 $2(7/8)\times 16.4 = 28.7\text{ KB}$（$2M$ 近似 32.8 KB）。此时固定发射与协议延迟是线缆传输时间的 **~70×**，纯粹延迟受限，提速链路无效，唯有减少交换或用 CUDA Graph 压缩发射开销。

**多流重叠的硬件真相（SM/L2/HBM 竞争）与正确性不变量**：
将 `matmul` 与 `dist.all_reduce` 放进独立 CUDA Stream 后，NCCL 通信内核仍会抢占 GPU 的 SM、L2 缓存与 HBM 带宽，把并发 GEMM 拉长（见下图）。重叠是否净赚，必须用实测验证 $\Delta T_{\text{hidden}} > \Delta T_{\text{contention}}$。手工多流必须配对使用 `wait_stream`（防读未写完数据）与 `record_stream`（防缓存分配器提前回收副流仍在读取的显存）。

![共享设备上的流重叠资源竞争：NCCL 内核占用 SM 与 HBM 带宽拖慢并发计算内核，实际完工时间落在理想重叠与串行执行之间](/assets/images/vol2-09-performance-engineering/performance_engineering_overlap_contention.svg)

### 6.3 杠杆三：四大内核级优化与非可加组合规律

| **内核杠杆** | **缩短的铁律项** | **典型量化收益（70B 案例）** | **物理边界 / 代价** | **步追踪验收标准** |
|:---|:---|:---|:---|:---|
| **算子融合** | $D_{\text{vol}}/\text{BW}$ 与派发 $L_{\text{lat}}$ | Linear+Act+Norm（2,048 tok）HBM 流量降 **~1.7×** | 寄存器/SRAM 压力拉低 SM 占用率 | 不仅内核数变少，且硬件计数器确认 HBM 字节下降 |
| **分块（FlashAttention）** | $D_{\text{vol}}/\text{BW}$ 与 HBM 容量 | 单头 8,192 序列理想上界 HBM 流量降 **~65×** | 在线 Softmax 重缩放与反向重算 FLOPs | 显存追踪中 $O(S^2)$ 分数矩阵分配彻底消失 |
| **图回放（CUDA Graphs）** | $L_{\text{lat}}$（主机派发） | 消除 Eager 70B 前向 **12–24 ms** 派发（对比 5.2 ms 解码下限） | 强静态形状/地址约束，动态批需按形状桶缓存多图 | 内核时间线上短内核间的细碎空闲间隙清零 |
| **图编译（`torch.compile`/XLA/TRT）** | $D_{\text{vol}}$、$L_{\text{lat}}$ 并抬高 $\eta_{\text{hw}}$ | 13B INT4 解码 8.33 ms $\rightarrow$ 5.3 ms（**1.58×**） | 冷编译计运行时损耗；稳态动态形状重编译计程序损耗 | 内核更少更粗且稳态步时实测缩短 |

![算子融合跨越 HBM 边界：消除中间张量的 HBM 往返读写，将其留在寄存器与片上 SRAM 中完成计算](/assets/images/vol2-09-performance-engineering/fusion-hbm-boundary.svg)

![FlashAttention 片上工作集与在线重缩放状态：逐块流式读取 K/V 并在片上维护行最大值、归一化分母与输出累加器](/assets/images/vol2-09-performance-engineering/flashattention-working-set.svg)

**为什么局部加速不可直接相加？** 因为三类交互会动态改写关键路径：
- **增强型**：FlashAttention/融合省出的显存用于扩大微批，拉长计算窗口进而隐藏更多集合通信；
- **冗余型**：图编译器已自动融合逐元素链，手写融合内核收益归零；
- **冲突型**：FP8 或融合加速反向计算反而缩短了梯度归约的遮挡窗口，把原本藏住的通信暴露出来。

因此必须坚持**单变量迭代法**：每次只改一个杠杆，在同一测量契约下重测端到端步时。

## 七、全机群合成、有效成本与跨边界权衡前沿

### 7.1 贯穿案例全池合成、边际杠杆排序与单位经济学

将贯穿示例三因子合成：$\text{MPG} = 0.65 \times 0.90 \times 0.48 \approx \mathbf{0.282}$（完整优化器步口径 $0.65 \times 0.90 \times 0.456 \approx 0.268$）。以内部参考机时单价 $R_{\text{GPU/hr}} = 2$ 美元/GPU-小时计算，每小时理想速率有效工作的真实成本为：

$$C_{\text{useful}} = \frac{R_{\text{GPU/hr}}}{\text{MPG}} = \frac{2}{0.282} \approx \mathbf{7.09\text{ 美元/GPU-小时}} \quad (3.5\times\text{ 原始单价})$$

对比“历史损耗份额”与“可达杠杆收益”的惊人反转：

| **边界因子** | **当前值** | **历史损耗份额** | **+1 pp 边际 MPG 价值** | **子系统理论上限** | **达上限后新 MPG** | **相对 MPG 提升** | **工程优先级** |
|:---|---:|---:|---:|---:|---:|---:|:---|
| **调度有效吞吐率** | 0.65 | **35%**（第 1） | $0.90 \times 0.48 = 0.43$ | 0.80（消残缺占卡） | 0.35 | +23% | 第 2 |
| **运行时有效吞吐率** | 0.90 | 6%（第 3） | $0.65 \times 0.48 = 0.31$ | 0.98（消输入停顿） | 0.31 | +9% | 第 3 |
| **程序有效吞吐率** | 0.48 | 31%（第 2） | **$0.65 \times 0.90 = 0.59$** | 0.65（回单节点基线） | **0.38** | **+35%**（降本 26%） | **第 1** |

### 7.2 乘积比值法则、边界机械耦合与编译摊销方程

任何跨边界权衡（如用更长编译换更快步速、用重启换剔除慢节点、用驱逐换高优作业立等可跑）的唯一裁决准则为：

$$\frac{\text{MPG}'}{\text{MPG}} = \frac{\eta'_s}{\eta_s} \times \frac{\eta'_r}{\eta_r} \times \frac{\eta'_p}{\eta_p} > 1$$

务必牢记**边界机械耦合**：由于 $T_{\text{productive}}$ 同时是 $\eta_p$ 的分母与 $\eta_r$ 的分子，编译器把设备步时缩短后，$\eta_p \uparrow$ 会**机械导致** $\eta_r \downarrow$（固定启动/恢复占比变大），甚至让 $\eta_s$ 微降（作业早释放使切换间隙占比微增）。只要作业是设备受限的，总乘积依然净升；若作业原本卡死在数据输入（Host-bound），加速设备计算省下的时间全变成干等输入，$\eta_p \uparrow$ 与 $\eta_r \downarrow$ 精准抵消，MPG 零变化。同时注意非对称安全边际：把低起点因子 $\eta_p$ 从 0.48 提至 0.65（+35%）可容忍至多 26% 的 $\eta_r$ 折损，而把高起点因子 $\eta_r$ 从 0.90 拉满至 1.00 仅能换取 11% 增益。

**编译构建盈亏平衡公式**：设单次编译耗时 $T_{\text{build}}$，每次执行（Token 或训练步）节省 $\Delta t$，由 $K$ 个共享同一持久缓存产物的副本/作业并行分摊，则总回本执行次数与单副本墙钟回本时间分别为：

$$N_{\text{break-even}} = \frac{T_{\text{build}}}{\Delta t}, \qquad T_{\text{wall, break-even}} = \frac{T_{\text{build}}}{K \cdot \text{Throughput}_{\text{compiled}} \cdot \Delta t}$$

代入 13B INT4 单卡 H100 算例（$T_{\text{build}} = 15\text{ min}$，$\Delta t = 8.33 - 5.30 \approx 3.0\text{ ms/tok}$）：$N_{\text{break-even}} = 300,000$ Token；单副本需生成 26 分钟回本；**128 副本共享缓存产物仅需 12 秒回本**；若 128 副本各自冷编译则白耗 **32 GPU-小时**（吞噬 1 小时突发扩容副本 25% 持有时间）。

### 7.3 效率前沿：成本、时间与质量的三维权衡

机群效率前沿将作业完工时间 $T_{\text{result}}$ 与单位有效成本 $C_{\text{useful}}$ 联立于可行域（模型质量门禁 $\cap$ 显存容量边界）之上：

$$T_{\text{result}} = W + \frac{T_{\text{ideal}}}{N \times \eta_{\text{runtime}} \times \eta_{\text{program}}}, \qquad C_{\text{useful}} = \frac{R_{\text{GPU/hr}}}{\eta_{\text{scheduling}} \times \eta_{\text{runtime}} \times \eta_{\text{program}}}$$

- **单价同构池**：$C_{\text{useful}}$ 与 MPG 互为倒数，前沿简化为“高 MPG 低成本（小 $N$）”vs“短完工时间（大 $N$，受 $N \cdot \eta_{\text{program}}(N)$ 递减约束）”。如弹性作业 128 卡直跑、128→256 步进（10 分钟重配置停顿，停顿 $<9\text{ h}$ 即胜过 128 卡）与排队 4 小时等 512 卡，三点互不支配。
- **多级定价池（如 35% 折扣 Spot 实例）**：当价格折扣幅度大于优雅抢占带来的 $\eta_{\text{runtime}}$ 折损时，Spot 实例在“有效成本—完工时间”平面上几乎全段帕累托支配全价资源，仅在极限发布截止期锚点让位于独占全价大成组。

## 八、工程自测与深度推导

{% details 自测推导 1：跨因子乘积比值与机械边界耦合计算 %}
**问题**：某 128 卡训练作业当前 $\eta_{\text{scheduling}} = 0.65, \eta_{\text{runtime}} = 0.90, \eta_{\text{program}} = 0.48$。团队引入一项图编译自动调优优化：将保留步稳态耗时缩短了 15%（即程序有效吞吐率相对提高），但每次冷启动与故障重启的编译开销使总运行时有效吞吐率相对下降了 10%。假设调度有效吞吐率不变，且该作业完全设备受限（非输入受限）：
1. 该改动是否提升了机群 MPG？请精确计算新旧比值与新 MPG。
2. 若该作业原本就处于数据输入受限（Host-bound，步间等待输入时间大于 15% 的设备步时），上述改动对 MPG 的净影响是什么？

**推导解答**：
1. 稳态保留步耗时变为原来的 $0.85$ 倍，因此程序有效吞吐率相对比值为：
   $$\frac{\eta'_p}{\eta_p} = \frac{1}{0.85} \approx 1.1765 \quad (+17.65\%)$$
   运行时有效吞吐率相对比值为 $\frac{\eta'_r}{\eta_r} = 0.90$（$-10\%$），调度比值为 $1.00$。由乘积比值法则：
   $$\frac{\text{MPG}'}{\text{MPG}} = 1.00 \times 0.90 \times 1.1765 = \mathbf{1.0588} > 1$$
   机群 MPG 净提升 **+5.88%**（从 $0.2808$ 升至约 $0.2973$），有效算力成本下降约 $5.55\%$。注意：即便忽略编译耗时本身，单纯设备步时缩短 15% 也会机械压低 $\eta_r$，此处已包含全部运行时影响。
2. 若作业受限于数据输入管线，设备端每步省下的 15% 计算时间全部转化为额外的 `input_wait`，总墙钟步时纹丝不动，生产性时间减少 15% 使 $\eta_r$ 同步缩水为原来的 $0.85$ 倍，与 $\eta_p$ 的 $1/0.85$ 严格抵消；叠加更长的冷编译时间后，最终 $\text{MPG}'/\text{MPG} < 1$，反而造成机群效率净倒退！
{% enddetails %}

{% details 自测推导 2：大规模集群下的梯度累积最小微批数与通信隐藏界限 %}
**问题**：假设将本章的 Llama 2 70B（16 节点 × 8 卡，节点内 8 路 TP、节点间 16 路 DP）升级为双口 NDR InfiniBand（每张 GPU 可用有效跨节点网络带宽从 50 GB/s 翻倍至 100 GB/s），同时开启 ZeRO-2/FSDP 优化器与梯度分片（反向阶段需通信 ReduceScatter，前向需通信 AllGather）。单卡 16-bit 梯度分片仍为 $17.5\text{ GB}$，单微批步时仍为 $245\text{ ms}$（其中反向计算窗口约占 $160\text{ ms}$）。
1. 在双口 100 GB/s 下，反向 ReduceScatter 能否在单个微批步的反向计算窗口内完全隐藏？
2. 若仍采用梯度累积并将暴露的 ReduceScatter 控制在总优化器步的 $5\%$ 以内，最少需累积多少个微批？

**推导解答**：
1. 跨 $P = 16$ 节点的 Ring ReduceScatter 单卡发送字节数为：
   $$V_{\text{RS}} = \frac{P - 1}{P} M = \frac{15}{16} \times 17.5\text{ GB} = 16.40625\text{ GB}$$
   在 $100\text{ GB/s}$ 满带宽下的纯传输时间下限为：
   $$T_{\text{RS}} = \frac{16.40625\text{ GB}}{100\text{ GB/s}} \approx \mathbf{164.1\text{ ms}}$$
   即使不考虑 NCCL 与反向 GEMM 争抢 SM/HBM 带宽的竞争拖慢，$164.1\text{ ms}$ 仍略高于 $160\text{ ms}$ 的反向计算窗口（且首层梯度需等待最后一段反向算完才可发出，最后一段通信必然暴露），因此**单微批内仍无法完全零暴露隐藏**，但已非常接近重叠临界点。
2. 若不依赖重叠而按保守全暴露控制占比 $\le 5\%$，需累积计算时长至少为 $19 \times 164.1\text{ ms} \approx 3.118\text{ s}$，对应微批数：
   $$K_{\min} = \left\lceil \frac{3.118\text{ s}}{0.245\text{ s}} \right\rceil = \mathbf{13\text{ 个微批}}$$
   相比单口 50 GB/s 无分片下的 51 个微批，网络带宽翻倍结合梯度分片使达到同样 5% 通信税所需的最小全局批量缩小了近 **4 倍**，大幅缓解了超大全局批量对统计有效吞吐率（收敛质量）的挤压。
{% enddetails %}

{% details 架构思考题 3：诊断一个“MFU 从 45% 掉到 36%、但平均单卡硬件利用率仍为 98%”的千卡生产作业 %}
**场景**：一个运行在 1,024 卡（128 节点）上的生产预训练作业，运维看板显示全集群分配率 100%、`nvidia-smi` 平均 GPU 利用率 98%，但保留步 MFU 突然从基线 45% 跌至 36%（步时拉长 25%）。请严格遵循本章方法论，设计最小扰动的排障顺序并指出可能根因。

**系统排障路径**：
1. **严禁直接全集群抓 Nsight Trace**（1,024 卡 × 500 MB = 512 GB 会压垮存储并破坏时序），也不要被 98% 的 `nvidia-smi` 迷惑（NCCL 自旋等待会把硬件活跃度撑满）。
2. **第一 rung（调度器记录）**：核查是否发生节点漂移或故障替换后的**拓扑失配**（例如新换入的节点落在了跨 Spine 的远端机架，导致原本局域网内的集合通信穿越高跳数/拥塞链路）。
3. **第二 rung（作业时间线）**：
   - 先查 `input_wait` 字段，确认这 25% 增幅不是存储抖动伪装的运行时损耗；
   - 再查**常驻逐 Rank 步计时器热力图与 P99/P50 步时分布**：
     - 若仅 1–2 个 Rank 持续或间歇性比其余 1,022 个 Rank 慢约 25%，即锁定为**灰故障慢节点（Straggler）**（温控降频、ECC 纠错或光模块重传），拉长 $T_{\text{sync}}(N)$；
     - 若全部 1,024 个 Rank 步时高度一致且无明显离群点，则排查近期是否伴随编译器/驱动升级或动态序列长度变化引发的**稳态重编译 / 布局冲突多出 AllGather**。
4. **第三 rung（定向对照步追踪）**：仅对异常 Rank 与同一并行组内一名健康同伴同步抓取数个稳态步追踪，比对两者的计算流与通信流时间线：若慢节点计算内核变长、健康同伴在 NCCL 屏障前干等，则由容错层执行节点替换（权衡 25% 程序有效吞吐率回升 vs 单次重启运行时损耗）；若两者同时暴露出计划外的 `AllGather`，则审计 GSPMD 分片标注与编译器版本。
{% enddetails %}
