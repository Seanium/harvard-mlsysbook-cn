![容错系统架构全景图：从硬件可靠性数学、分布式检查点与纪元围栏到在线服务冗余与优雅降级](/assets/images/vol2-07-fault-tolerance/cover_fault_tolerance_blueprint_labeled.webp)

## 全局架构视角：规模如何将硬件故障推入主干路径

在单卡或单机训练中，硬件故障属于低概率外部中断；但当同步分布式训练扩展到数千至数万张加速器时，**同步屏障（Synchronization Barrier）将整个集群串联成一个无单点冗余的脆弱链条**。只要任意一张 GPU 停机、挂起或输出损坏梯度，AllReduce / ReduceScatter / Pipeline 流水线就会令其余 $N-1$ 张健康加速器陷入空等或全局状态污染。

从 Volume II 核心的 **$\text{C}^3$ 协同约束框架（Compute / Communication / Coordination）** 与 **机群定律（Fleet Law）** 来看：

$$T_{\text{step,eff}}(N) = T_{\text{comp}}(N) + T_{\text{comm}}(N) + T_{\text{sync}}(N) - T_{\text{overlap}}(N)$$

容错机制的本质是**主动支付可控的协调开销 $C_3$**（检查点序列化、心跳探针、重放核验、冗余副本），以防止局部硬件失效抹除已完成的巨额计算 $C_1$。容错引发的所有等待——检测超时 $T_{\text{detect}}$、调度重启 $T_{\text{restart}}$、检查点重载 $T_{\text{load}}$、预热 $T_{\text{warmup}}$ 与同步刷盘暂停 $T_{\text{pause}}$——全部计入 $T_{\text{sync}}(N)$，并直接侵蚀端到端**有效吞吐（Goodput）**：

$$\text{Goodput}_{\text{total}} = \eta_{\text{sched}} \times \eta_{\text{runtime}} \times \eta_{\text{program}}$$

- **运行时有效吞吐（Runtime Goodput, $\eta_{\text{runtime}}$）**：扣除故障检测、作业重启、检查点保存与回滚重算后，真正留存于持久化检查点中的计算时间占比；
- **程序有效吞吐（Program Goodput, $\eta_{\text{program}}$）**：每步理想算力执行时间与实际步耗时的比值——**掉队者（Straggler）**每步都在悄悄吞噬 $\eta_{\text{program}}$，而**故障重启**则会一次性扣除 $\eta_{\text{runtime}}$。

<div class="callout" markdown="1">
**核心架构认知：训练容错与推理容错的预算反转**

| 维度 | 大规模同步训练（Training） | 在线低延迟推理（Serving） |
| :--- | :--- | :--- |
| **可靠性结构** | **串联系统**：全员到齐才推进，单卡失效阻断全群 | **并联系统**：副本可互换，单卡失效可隔离切流 |
| **恢复时间预算（RTO）** | 分钟级（可容忍 30 s–10 min 重建） | 毫秒级（请求截止时间通常 $< 50\text{–}500\text{ ms}$） |
| **核心防护杠杆** | 持久化检查点 + 异步刷盘 + 热重启/弹性缩容 | 跨故障域多活/主备冗余 + 快速熔断 + 优雅降级 |
| **高价值状态特征** | 2.45 TB 级模型权重、FP32 主权重、Adam 动量与数据游标 | 会话级 KV Cache（128K 长上下文单会话可达 43 GB）与实时特征 |
</div>

---

## 必然故障的数学推导：FIT、串联级联与 Goodput 拐点

![机群 MTBF 衰减阶梯：单卡 50,000 小时 MTTF 在 10,000 卡规模下坍缩至 5 小时](/assets/images/vol2-07-fault-tolerance/fault_tolerance_mtbf_ladder.svg)

### 泊松过程、FIT 换算与串联/并联组合

在硬件**有效寿命期（Useful Life）**内，随机故障服从失效率为常量 $\lambda$ 的泊松过程。工程中以 **FIT（Failures In Time，每 $10^9$ 设备小时的故障数）** 计量：

$$\lambda\ (\text{次/小时}) = \frac{\text{FIT}}{10^9} = \frac{1}{\text{MTTF}\ (\text{小时})}$$

单张 H100 规划 $\text{MTTF} = 50{,}000\text{ h}$ 对应 $\text{FIT} = 20{,}000$，$\lambda_{\text{GPU}} = 2.0 \times 10^{-5}\text{ h}^{-1}$。在独立故障前提下，两种基本拓扑给出完全相反的缩放律：

1. **串联系统（同步训练）**：全部 $N$ 个组件同时存活的概率为乘积，失效率直接线性相加：
   $$R_{\text{series}}(t) = \prod_{i=1}^{N} e^{-\lambda_i t} = \exp\left(-t \sum_{i=1}^{N} \lambda_i\right), \qquad \text{MTBF}_{\text{system}} = \frac{1}{\sum_{i=1}^{N} \lambda_i}$$
   对于 $N$ 张同构 GPU，纯 GPU 理论极限为 $\text{MTBF}_{\text{GPU-only}} = \text{MTTF}_{\text{GPU}} / N$。
2. **瞬时全在线概率 vs 稳态可用性**（极易混淆的两个物理量！）：
   - **瞬时全员在线概率**：若单卡可用性 $A_{\text{GPU}} = 99.99\%$（全年仅宕机 52.6 分钟），万卡在同一瞬间全部在线的概率骤降至 $A_{\text{GPU}}^{10000} = 0.9999^{10000} \approx e^{-1} \approx 36.79\%$。
   - **可修复系统稳态可用性**：将整场作业视为“故障后经 MTTR 恢复续跑”的单一两状态可修复系统：
     $$A_{\text{steady}} = \frac{\text{MTBF}}{\text{MTBF} + \text{MTTR}}$$
     在 $\text{MTBF} = 5\text{ h}$（300 min）时，将 MTTR 从 30 min 压低到 5 min，可将稳态可用性从 $300/330 = 90.91\%$ 跃升至 $300/305 = 98.36\%$。
3. **并联系统（推理服务冗余）**：$k$ 个独立等价副本中至少 1 个在线即提供服务：
   $$A_{\text{parallel}} = 1 - (1 - A_{\text{single}})^k$$

### 四子系统全系统级联 MTBF 精算与生产实证

真实训练节点绝不只包含 GPU。对 10,000 卡（1,250 台 8 卡节点）集群进行四子系统故障域分摊计算时，**节点级共享硬件的失效率必须除以节点卡数 8**，防止乘以 10,000 时被重复统计 8 次；而采用 $4+2$ 冗余供电的电源模块，因单点失效不致节点宕机，一阶串联失效率记为 $0$：

$$\lambda_{\text{total/GPU}} = \underbrace{\frac{1}{50{,}000}}_{\text{GPU: }2.0\times 10^{-5}} + \underbrace{\frac{1}{200{,}000}}_{\text{PCIe: }0.5\times 10^{-5}} + \underbrace{\frac{0}{8 \times 100{,}000}}_{\text{4+2 冗余电源: }0} + \underbrace{\frac{1}{8 \times 150{,}000}}_{\text{节点网络均摊: }0.083\times 10^{-5}} = 2.583 \times 10^{-5}\ \text{h}^{-1}$$

由此得到全系统聚合失效率 $\lambda_{\text{sys}} = 10{,}000 \times 2.583 \times 10^{-5} = 0.2583\text{ h}^{-1}$，对应 **$\text{MTBF}_{\text{sys}} = 3.87\text{ 小时}$（每日约 6.2 次故障，每周约 43 次）**。若换用每卡配 1 张独立网卡的轨优化 DGX H100（8 NIC/节点，无独立 PCIe 项），$\text{MTBF}_{\text{sys}}$ 进一步微降至 **3.75 小时**。

工业界实测数据验证了纯 GPU 曲线只是乐观下界：Meta RSC 研究外推 16,384 卡作业 MTTF 仅 **1.8 小时**；Llama 3 405B 在 16,384 张 H100 上 54 天遭遇 419 次非预期中断，实测 MTTF 为 **3.1 小时**（其中 GPU 与 HBM 合计占 64%，软件占 13.4%，网络占 8.4%，主机维护占 7.6%）。更底层来看，1,024 张 80 GB 显存 GPU 若按 250 FIT/Mb 计算原始 HBM 软错误率，全群平均每 **20 秒**就出现一次原始位翻转——这从物理上解释了为何 **ECC + 后台巡检清洗（Scrubbing）** 是大规模集群运行不可逾越的底层前提。

---

## 故障分类学、硬件持久性与静默数据损坏（SDC）工程

可靠性决策必须同时在三个正交坐标轴上定位故障：**持久性**（瞬态 / 间歇性 / 永久性）、**表现形式**（停机 / 灰故障退化 / 拜占庭数值损坏）与**故障范围**（单卡 / 节点 / 机架 / 供电域 / 地域 / 软件版本）。

![停机故障与拜占庭故障的观测机制对比：停机故障通过超时暴露，拜占庭/SDC 节点保持心跳正常却持续向 AllReduce 注入损坏梯度](/assets/images/vol2-07-fault-tolerance/failure-types.svg)

![物理故障域嵌套拓扑与相关性爆炸半径：单台 ToR 交换机故障即可清除整机架 32–64 张 GPU，而供电域 PDU 故障则横扫多排机架](/assets/images/vol2-07-fault-tolerance/failure-domains.svg)

![硬件故障持久性光谱：决定机群执行重试、排水隔离压测还是直接更换并回滚](/assets/images/vol2-07-fault-tolerance/failure-spectrum.svg)

| 故障类别 | 底层物理/软件诱因 | 存活心跳能否捕获 | 核心工程防御与响应 |
| :--- | :--- | :---: | :--- |
| **停机故障（Fail-Stop）** | 掉卡、节点宕机、ToR 断链 | 能（超时） | 纪元围栏 + 热重启/冷重启或 OCS 切片重构（TPU v4） |
| **灰故障（Gray Failure）** | 热降频、劣质光模块重传、OS 抖动 | **不能**（仍回复心跳） | 跨 Rank 步耗时中位数偏离检测 + 损益平衡换卡 |
| **静默数据损坏（SDC）** | SEU 多比特翻转、边缘芯片 $di/dt$ 压降、ALU 缺陷 | **不能**（甚至绕过 ECC） | 梯度范数/Loss 异常检测 + 确定性重放 + $N+1$ 响应式热备 |
| **相关性故障** | PDU 断电、制冷失效、新版驱动/CUDA Bug | 视范围而定 | 物理跨故障域部署 + 软件分阶段金丝雀灰度发布 |
| **软件逻辑/并发故障** | Prompt 静默截断、张量泄漏 OOM、PP 死锁 | 死锁靠超时；逻辑错误**不能** | 边界单测、版本化制品、确定性重放、恢复演练与故障注入 |

### 硬件浴盆曲线与准入控制

硬件失效率函数 $h(t)$ 沿生命周期呈现**早期失效期 $\to$ 有效寿命期 $\to$ 磨损老化期**的浴盆曲线。系统工程对策极为直接：新上架或返修节点绝不直接投入长达数周的万卡预训练，而是先经过矩阵乘、显存带宽与集合通信老化压测（Burn-in）并优先路由至短周期任务——把早期失效暴露在低代价压测窗口中，避免其在预训练第 3 周引发昂贵的全局回滚。

### 静默数据损坏（SDC）的物理放大与核验经济学

![SDC 传播与时间线对比：常规陷阱毫秒截断，而 SDC 在数小时至数天内持续污染后续检查点，造成巨额回滚代价](/assets/images/vol2-07-fault-tolerance/sdc-propagation.svg)

![Jeff Dean 于 MLSys 2024 演讲阐述大规模集群中的静默数据损坏现象](/assets/images/vol2-07-fault-tolerance/sdc-google-jeff-dean.jpeg)

![Google 生产训练遥测：SDC 触发的剧烈梯度范数尖峰异常](/assets/images/vol2-07-fault-tolerance/google_sdc_jeff_dean_anomaly.jpg)

![随集群规模与训练时长累积，至少发生一次 SDC 的概率迅速逼近确定性](/assets/images/vol2-07-fault-tolerance/vol2_fault_tolerance_margin_001.svg)

为什么单个比特翻转足以摧毁千亿模型训练？以 IEEE 754 浮点编码为例：FP16 含 1 位符号、5 位指数、10 位尾数；若最高指数位从 0 翻转为 1，数值瞬间乘以 $2^{16} = 65{,}536$，足以令 Attention Softmax 饱和并经反向传播与 AllReduce 污染全部节点的优化器一阶/二阶动量（Adam $v_t$ 平方项会将异常峰值长期锁死在状态中）。

按单卡 $\lambda_{\text{SDC}} = 10^{-6}\text{ h}^{-1}$ 计算，100,000 卡集群在每步 2 秒内累积暴露 $55.6$ GPU-小时，单步出事概率仅 $0.0056\%$，但经过 $T$ 小时后的累积概率为：

$$P_{\text{SDC}}(T) = 1 - e^{-N \lambda_{\text{SDC}} T}$$

每 10 小时（18,000 步）期望发生 1 次（累积概率 $1 - e^{-1} \approx 63.2\%$）。传统安全关键领域采用的 **DMR（双模冗余，100% 算力翻倍开销）** 与 **TMR（三模冗余，200% 开销）** 在万卡训练集群上完全不具经济可行性；抗拜占庭聚合算法如 **Krum** 的两两梯度距离计算复杂度为 $\mathcal{O}(n^2)$，同样吞噬扩展收益。因此，前沿训练机群采用**选择性核验 + $N+1$ 响应式热备协议**：

![Google 响应式热备协议（N+1 池）：监控告警与健康硬件重放锁定故障卡 G2 后，立即隔离并晋升热备 S 接管，同时后台补充新热备 S'](/assets/images/vol2-07-fault-tolerance/sdc-controller.svg)

- **硬件保护边界**：ECC 与链路 CRC 仅覆盖“存储与传输段”，绝不验证 ALU 算术正确性；
- **三步闭环**：持续低开销监控梯度范数/Loss $\to$ 异常触发冻结更新并在健康节点确定性重放锁定坏卡 $\to$ 隔离坏卡、晋升热备 S、回滚至污染前的最近检查点。

---

## 故障经济学、Young-Daly 推导与交互式实验室

### 边际容错投资准则

总训练成本模型为 $C_{\text{total}} = C_{\text{compute}} + \mathbb{E}[N_{\text{failures}}] \cdot C_{\text{per-failure}} + C_{\text{ft}}$。对任意防护投入变量 $x$（检查点频率、热备节点数等），追加投入划算的充要边际条件是：

$$\frac{\partial C_{\text{ft}}}{\partial x} < -\frac{\partial \left(\mathbb{E}[N_{\text{failures}}] \cdot C_{\text{per-failure}}\right)}{\partial x}$$

**万卡热备 ROI 实算**：在 10,000 卡集群（2 美元/GPU-小时，全系统 $\text{MTBF} = 3.87\text{ h} \Rightarrow 6.2\text{ 次/天}$）中，常驻 1 台 8 卡热备节点每日边际成本为 $8 \times 24 \times 2 = 384\text{ 美元/天}$。而全群空等 1 分钟浪费约 $333.3\text{ 美元}$，每天 6.2 次恢复每缩短 1 分钟即可挽回 $6.2 \times 333.3 \approx 2{,}067\text{ 美元/天}$。因此，只要热备节点能把每次恢复的平均排队/分配延迟缩短 **11.1 秒以上**，这台常驻空转节点就是正收益投资！

### Young-Daly 最优周期与线性恢复拐点的严格推导

![优化器状态占比示意：14 字节/参数可恢复检查点中，FP32 主权重（4 B）与 Adam 动量（8 B）占去 85.7%，是检查点写入耗时 T_write 的绝对主导](/assets/images/vol2-07-fault-tolerance/vol2_fault_tolerance_margin_002.svg)

![检查点与恢复时间线：总时间浪费由周期性写入 T_write、故障丢失重算（均值 T_ckpt/2）与单次恢复停机 T_recovery 三部分构成](/assets/images/vol2-07-fault-tolerance/checkpoint-recovery-timeline.svg)

将检查点写入耗时 $T_{\text{write}}$、单次重启恢复耗时 $T_{\text{recovery}}$（含 $T_{\text{detect}} + T_{\text{restart}} + T_{\text{load}} + T_{\text{warmup}}$）以及系统 $\text{MTBF}_{\text{sys}}$ 统一纳入一阶有效吞吐损耗模型，总时间浪费占比为三项之和：

$$W_{\text{total}}(T_{\text{ckpt}}) \approx \underbrace{\frac{T_{\text{write}} + T_{\text{pause}}}{T_{\text{ckpt}}}}_{\text{保存开销 } f_{\text{ckpt}}} + \underbrace{\frac{T_{\text{ckpt}}}{2 \cdot \text{MTBF}_{\text{sys}}}}_{\text{预期重算浪费}} + \underbrace{\frac{T_{\text{recovery}}}{\text{MTBF}_{\text{sys}}}}_{\text{固定恢复停机浪费}}$$

1. **一阶最优化求导**：因为第三项 $\frac{T_{\text{recovery}}}{\text{MTBF}_{\text{sys}}}$ 与 $T_{\text{ckpt}}$ 无关，令 $\frac{d W_{\text{total}}}{d T_{\text{ckpt}}} = 0$（设 $T_{\text{pause}}=0$）：
   $$-\frac{T_{\text{write}}}{T_{\text{ckpt}}^2} + \frac{1}{2 \cdot \text{MTBF}_{\text{sys}}} = 0 \implies T^\ast_{\text{ckpt}} = \sqrt{2 \cdot T_{\text{write}} \cdot \text{MTBF}_{\text{sys}}}$$
   代回 175B 参考模型（$2.45\text{ TB} / 100\text{ GB/s} = 24.5\text{ s}$）与 10,000 卡全系统 $\text{MTBF}_{\text{sys}} = 3.87\text{ h} = 13{,}932\text{ s}$：
   $$T^\ast_{\text{ckpt}} = \sqrt{2 \times 24.5 \times 13{,}932} \approx 826.2\text{ s} \approx 13.8\text{ 分钟}$$
   此时前两项相等，各贡献约 $2.96\%$，合计最优检查点与重算浪费为 $W^\ast_{\text{ckpt}} = \sqrt{\frac{2 T_{\text{write}}}{\text{MTBF}_{\text{sys}}}} \approx 5.9\%$。
2. **关键缩放分离律（$\sqrt{N}$ vs $N$）**：
   代入 $\text{MTBF}_{\text{sys}} = \text{MTTF}_{\text{eff}} / N$，观察总浪费随集群规模 $N$ 的两阶增长形态：
   $$W_{\text{total}}^\ast(N) \approx \underbrace{\sqrt{\frac{2 T_{\text{write}}}{\text{MTTF}_{\text{eff}}}} \cdot \sqrt{N}}_{\text{检查点+重算开销 }\propto \sqrt{N}} + \underbrace{\frac{T_{\text{recovery}}}{\text{MTTF}_{\text{eff}}} \cdot N}_{\text{重启恢复开销 }\propto N}$$
   - **重要结论**：检查点+重算浪费随 $\sqrt{N}$ 缓慢上升，但固定重启停机浪费随 $N$ **线性飙升**！当集群规模突破某一临界值时，继续堆卡带来的恢复与重算时间增长会彻底反超新增卡带来的算力增益，有效吞吐 $N \cdot (1 - W_{\text{total}}^\ast(N))$ 出现**反向拐点（Goodput Turnaround）**。这正是超大规模集群必须同时攻克**异步检查点（把 $T_{\text{write}}$ 压缩到局部内存拷贝毫秒/秒级）**与**热重启/热备（把 $T_{\text{recovery}}$ 从 6.4 分钟压至 30–90 秒）**的数学根源。

在下方交互式实验室中，拖动集群规模 $N$、单卡 MTTF、检查点写入耗时与恢复耗时，实时观察系统 MTBF 坍缩、Young-Daly 最优周期移动以及总有效吞吐（Goodput）边界：

<div data-widget="mlsys-fleet-mtbf"></div>

{% details 自测推导 1：集群翻倍时的 Young-Daly 缩放与 Goodput 峰值卡数推导 %}
**问题**：
1. 保持单次检查点写入时间 $T_{\text{write}}$ 与单卡有效失效率 $\lambda_{\text{eff}}$ 不变，若集群卡数从 $N$ 翻倍到 $2N$，最优检查点周期 $T^\ast_{\text{ckpt}}$、检查点+重算最优浪费率 $W^\ast_{\text{ckpt}}$ 以及恢复停机浪费率 $W_{\text{rec}}$ 分别按什么倍数变化？
2. 忽略检查点项，仅考虑单次固定重启恢复耗时 $T_{\text{recovery}} = 6.4\text{ min}$ 且单卡等效 $\text{MTTF}_{\text{eff}} = 38{,}700\text{ h}$（对应万卡 3.87 h），当有效算力表达式 $G(N) = N \cdot \left(1 - \frac{N \cdot T_{\text{recovery}}}{\text{MTTF}_{\text{eff}}}\right)$ 达到理论极大值时，对应的极限集群规模 $N_{\max}$ 是多少？

**解答与推导**：
1. 集群翻倍后 $\text{MTBF}_{\text{sys}}$ 减半：
   - $T^\ast_{\text{ckpt}} = \sqrt{2 T_{\text{write}} (\text{MTBF}/2)} = \frac{1}{\sqrt{2}} T^\ast_{\text{ckpt,old}} \approx 0.707\times$（缩短约 29%）；
   - $W^\ast_{\text{ckpt}} = \sqrt{\frac{2 T_{\text{write}}}{\text{MTBF}/2}} = \sqrt{2} W^\ast_{\text{ckpt,old}} \approx 1.414\times$（即使调优间隔，开销仍增 41%）；
   - $W_{\text{rec}} = \frac{T_{\text{recovery}}}{\text{MTBF}/2} = 2 W_{\text{rec,old}}$（直接翻倍）。
2. 令 $\frac{dG}{dN} = 1 - \frac{2 N \cdot T_{\text{recovery}}}{\text{MTTF}_{\text{eff}}} = 0$，得：
   $$N_{\max} = \frac{\text{MTTF}_{\text{eff}}}{2 \cdot T_{\text{recovery}}} = \frac{38{,}700 \times 60\text{ min}}{2 \times 6.4\text{ min}} \approx 181{,}406\text{ 张 GPU}$$
   此时仅重启停机本身就已吞噬整群 50% 的算力！若进一步叠加 Young-Daly 检查点与通信扩展损耗，实际有效算力拐点会远早于该上界到来。这定量说明为何十万卡级训练必须将 $T_{\text{recovery}}$ 压缩至亚分钟级。
{% enddetails %}

---

## 分布式检查点架构、2PC 清单与纪元围栏

![分布式分片检查点架构：消除集中式协调者单点入口瓶颈，由各节点并行写入本地 NVMe 并异步排空至远端对象存储](/assets/images/vol2-07-fault-tolerance/distributed-checkpoint-architecture.svg)

### 存储分层与异步刷盘的工程边界

在 128 节点（1,024 卡）训练 175B 模型（2.45 TB 检查点，单节点 19.1 GB、单卡 2.4 GB）时：
- **本地 NVMe 并行读写**：128 节点以单机 5 GB/s 并行读取仅需 **3.8 秒**，但节点损毁即数据蒸发；
- **远端共享存储（100 GB/s 聚合）**：全量写入/读取需 **24.5 秒**，可抵御节点损毁；
- **生产最优解（两级异步流水）**：同步阻塞阶段仅做 GPU HBM $\to$ 宿主机 CPU RAM / 本地 NVMe 拷贝（亚秒至数秒级），训练即刻继续；后台异步排空至远端并行文件系统/对象存储。恢复时，127 台存活节点读本地 NVMe（3.8 s），仅 1 台替换节点从远端拉取缺失的 19.1 GB 分片。

### 2PC 原子清单发布与防脑裂纪元围栏

分布式检查点面临两大经典一致性陷阱：**半成品代际污染**与**分区旧节点回写（Split-Brain Stale Write）**。系统通过两道严密协议彻底封堵：

1. **检查点两阶段提交（2PC Manifest 原子发布）**：
   - *Prepare 阶段*：各 Rank 在栅栏同步到达同一训练步后，将不可变分片写入独立代际前缀目录，并上报字节长度与 SHA-256 摘要；
   - *Commit 阶段*：协调者收齐全部 $N$ 个 Rank 的确认后，写入不可变 **Manifest 清单**（含训练步、拓扑、优化器格式、数据游标、RNG 态及全部分片长度与摘要），最后**原子更新提交指针**。
   - **不变式**：唯有原子发布成功的 Manifest 才定义合法代际；恢复端严禁仅靠扫描目录文件恢复，且必校验全部摘要。
2. **租约与资源边界纪元围栏（Epoch Fencing）**：

![纪元围栏状态机：协调者开启新纪元 8 并先推进存储边界强制阈值，替换节点持令牌 8 写入成功，苏醒的旧节点持过时令牌 7 写入被存储端直接拒收](/assets/images/vol2-07-fault-tolerance/epoch-fencing.svg)

   为何仅靠“租约过期”绝对不够？因为在异步网络或长时间 GC 暂停下，旧工作节点可能完全不知道自己的租约已经过期，苏醒后仍拿着旧凭证向对象存储发起了延迟写入。**正确顺序必须是**：协调者颁发递增纪元 $e+1$ $\to$ **先将存储端强制围栏号推高至 $e+1$** $\to$ 再允许新替换节点携令牌 $e+1$ 写入。存储引擎以原子比较规则 `reject if token < current_fence_epoch` 在资源边界一票否决所有过期写入。

---

## 故障检测延迟、热/冷重启、掉队者博弈与弹性恢复

![故障检测延迟光谱：从进程崩溃（5–30 s）、GPU 卡死（30–120 s）、网络分区（60–180 s）到静默数据损坏（数分钟至数小时）](/assets/images/vol2-07-fault-tolerance/fault_tolerance_detection_ladder.svg)

### 四项恢复预算拆解与检测调优

单次恢复总耗时为 $T_{\text{recovery}} = T_{\text{detect}} + T_{\text{restart}} + T_{\text{load}} + T_{\text{warmup}}$。在 1,024 卡 175B 参考作业的冷重启预算中：
- $T_{\text{detect}} = 60\text{ s}$（心跳公式 $T_{\text{timeout}} = H + k\sigma_d$，$k \in [3, 5]$，叠加确认重试）；
- $T_{\text{restart}} = 180\text{ s}$（调度排队、镜像拉起、Python 导入与 `ncclCommInitRank`）；
- $T_{\text{load}} = 24.5\text{ s}$（100 GB/s 远端读取 2.45 TB）；
- $T_{\text{warmup}} = 120\text{ s}$（JIT 核函数编译、DataLoader 预取队列填充、TCP/RDMA 建连）。

合计 **6.4 分钟**。可见在冷重启路径下，**真正的大头根本不是读磁盘（24.5 s），而是容器/NCCL 重建（3 min）与预热（2 min）！** 这正是**热重启（Warm Restart）**将恢复压至 30–90 秒的核心物理依据：保留其余 127 台健康节点的进程、CUDA 上下文、JIT 缓存与显存权重，仅替换 1 台故障节点并从同组数据并行对等副本直接经 RDMA 同步最新权重与优化器状态（跳过全群重启与预热）。同时，所有恢复重试必须严格满足：**幂等或去重 ID + 继承调用方绝对截止时间 + 指数退避带 Jitter + 单层统一重试预算**。

### 掉队者（Straggler）替换盈亏平衡推导

![单卡掉队者在同步 AllReduce 栅栏处锁定全群健康算力](/assets/images/vol2-07-fault-tolerance/vol2_fault_tolerance_margin_003.svg)

当单卡因热降频降至 50% 速度（步耗时从 1 s 涨至 2 s），1,024 卡集群有效吞吐瞬间腰斩（损失 1,024 美元/小时）。判定“继续忍耐”还是“果断换卡”的定量边界：设掉队预计持续 $K$ 步，检测时间 $T_{\text{detect}}$ 已沉没，则换卡收益大于代价的充要条件为：

$$K(T_{\text{slow}} - T_{\text{healthy}}) > T_{\text{restart}} + T_{\text{load}} + T_{\text{warmup}} + T_{\text{replay}}$$

若排水慢卡前先执行一次优雅检查点，则用 $T_{\text{write}}$ 替换 $T_{\text{replay}}$。这把决策清晰转化为：只有当持续性的 **Program Goodput 失血总量** 大于一次性的 **Runtime Goodput 手术失血** 时，才执行替换。

### 弹性恢复与 5D 并行重分片约束

![弹性恢复三阶段：4 节点全速环 $\to$ Node 3 宕机并暂停重载检查点 $\to$ 3 节点环按 +33% 分片以约 75% 吞吐无缝续训](/assets/images/vol2-07-fault-tolerance/elastic-flow.svg)

当备用池耗尽或使用低价竞价实例（Spot 0.70 美元/GPU-小时 vs 按需 2 美元/GPU-小时）遭遇抢占时，弹性恢复绕过等待补卡的僵局，但必须同时守住四条工程不变量：

1. **并行切分合法性**：纯 DP 可任意按节点缩容；若包含 TP（如 $TP=8$）与 PP（如 $PP=4$），弹性缩容只能以完整的数据并行副本组（DP replica 粒度，即 $TP \times PP = 32$ 卡的整数倍）为单位收缩，否则切分失效；
2. **有效全局批大小守恒**：卡数减少后，优先通过按比例增加**梯度累积步数（Gradient Accumulation）**维持全局有效批大小不变，避免改变优化器动力学；若必须缩小全局批大小，则需启用并验证线性或平方根学习率缩放；
3. **数据流无重无漏**：依据恢复步数与新世界大小重算每个 Rank 的精确数据分片与游标；
4. **状态来源**：全群无冗余 ZeRO/FSDP 丢卡即丢失内存唯一分片，必须先读持久化检查点再重分片；**Hybrid Sharding（跨 DP 组复制内存分片）**则允许直接从存活对等组经网络拉取缺失分片，跳过磁盘 I/O。

{% details 自测推导 2：掉队者换卡临界步数与混合精度检查点体积精算 %}
**问题**：
1. 某 1,024 卡训练作业正常单步耗时 $T_{\text{healthy}} = 1.0\text{ s}$，单卡热降频后整群步耗时升至 $T_{\text{slow}} = 1.25\text{ s}$（20% 吞吐下降）。若采用热重启替换耗时 $T_{\text{restart}} + T_{\text{load}} + T_{\text{warmup}} = 60\text{ s}$，且替换前优雅保存异步检查点仅暂停 $T_{\text{write}} = 4\text{ s}$。该热降频预计至少持续多少分钟才值得执行热重启换卡？
2. 若训练一个 70B 参数的稠密 Transformer 模型，采用 BF16 权重 + FP32 主权重 + AdamW（FP32 一阶/二阶动量），单次完整可恢复检查点体积是多少？若采用 ZeRO-3 均匀分片在 512 张 GPU 上，单卡检查点写入量是多少？

**解答与推导**：
1. 代入优雅保存版本的盈亏平衡公式：
   $$K(1.25 - 1.0) > 60 + 4 \implies 0.25 K > 64 \implies K > 256\text{ 步}$$
   按退化步速 1.25 s/步换算，对应时间仅需 $256 \times 1.25 = 320\text{ s} \approx 5.33\text{ 分钟}$！这意味着只要预测热降频会持续超过 5.3 分钟（例如机箱风扇故障导致的持续过热），立即触发热重启换卡就能净赚算力；若换作耗时 6.4 分钟的冷重启外加 5 分钟重算（总代价 684 s），则盈亏临界点会拉长至 $K > 2{,}736$ 步（近 57 分钟）。
2. 每参数可恢复状态字节数 $= 2\text{ B (BF16)} + 4\text{ B (FP32 master)} + 8\text{ B (Adam } m, v) = 14\text{ B/param}$。
   - 70B 全量检查点体积 $= 70 \times 10^9 \times 14\text{ B} = 980\text{ GB} \approx 0.98\text{ TB}$；
   - 512 卡 ZeRO-3 分片后，单卡仅需写入 $980\text{ GB} / 512 \approx 1.91\text{ GB}$，单台 8 卡节点写入约 $15.3\text{ GB}$，在 5 GB/s 本地 NVMe 上约 3.1 秒即可落盘完毕。
{% enddetails %}

---

## 推理服务容错：并联可用性、KV Cache 状态与优雅降级

![并联冗余对年停机时间的指数级压缩：从单副本 99%（3.65 天/年）经 2 副本（52.6 分钟/年）降至 3 副本（31.5 秒/年）](/assets/images/vol2-07-fault-tolerance/vol2_fault_tolerance_margin_004.svg)

![在线推理服务两种冗余架构：多活（Active-Active）需预留 $N-1$ 承接余量，主备（Active-Passive）以空置热备换取极简快速切流](/assets/images/vol2-07-fault-tolerance/serving-redundancy.svg)

### Active-Active 容量余量公式与探针盲区

部署 $k$ 个独立多活（Active-Active）副本时，为确保任意 1 个副本宕机后剩余 $k-1$ 个副本仍不击穿尾延迟 SLO，每个副本正常态的最大安全利用率不得超过：

$$U_{\max} = \frac{k - 1}{k} \cdot U_{\text{SLO-knee}}$$

例如 $k=3$ 个多活副本每台平时最多跑到安全拐点负载的 $66.7\%$；跨地域多活故障恢复后切回流量必须采取**渐进放量（Gradual Traffic Shift）**，防止冰冷空缓存被瞬间打崩引发二次雪崩。在探针检测方面，若设置 5 s 探测间隔、2 s 超时、3 次连续失败剔除，则故障副本会残留 **12–17 秒** 才离开负载均衡列表——因此对单次毫秒级请求而言，端到端容错必须依靠网关/客户端在剩余截止时间内**对幂等推理请求发起快速重试（或对冲请求 Hedged Request）**，同时叠加**固定输入推理正确性探针**以拦截进程存活但输出乱码的静默故障。

### 有状态推理的 KV Cache 状态危机

![无状态图像推理与有状态长上下文 LLM 推理的故障状态损失对比：128K 上下文 Llama-70B 单会话 KV Cache 高达 43 GB](/assets/images/vol2-07-fault-tolerance/fault_tolerance_kv_live_state_ladder.svg)

对于采用分组查询注意力（GQA）的大语言模型，单会话在上下文长度 $S$ 下的 KV Cache 显存占用为：

$$M_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot S \cdot b_{\text{dtype}}$$

以 Llama-3 70B（$n_{\text{layers}}=80, n_{\text{kv\_heads}}=8, d_{\text{head}}=128, b_{\text{dtype}}=2\text{ B (BF16)}$）在 $S = 128\text{K}$ 上下文下为例：$2 \times 80 \times 8 \times 128 \times 131{,}072 \times 2\text{ B} \approx 42.95\text{ GB}$！

KV Cache 属于**派生状态（Derived State）**：只要权威对话 Token 历史持久化保存在外部存储中，新接管副本就能通过重跑 Prefill 重建它；但在 128K 上下文下重跑 Prefill 耗时可达数秒至数十秒，直接击穿 TTFT（首 Token 延迟）SLA。因此工程上必须依据会话价值与延迟预算在四档方案中择一：**无备份重算**（低成本、高恢复延迟）、**周期性 KV 检查点**（折中，丢失快照后增量）、**异步/同步热备 KV 复制**（高内存/网络开销、毫秒级接管）以及 **共享前缀缓存（Prefix Caching）**（跨请求复用系统提示词 KV，压缩重建工作量）。此外，对于流式 SSE 吐字中的在途断线，协议层必须追踪客户端已确认的 Token 偏移量，防止重试产生重复或错位文本。

### 优雅降级控制环与透明质量监控

当突发流量或区域级故障击穿所有冗余副本时，系统沿预工程化阶梯实施可控降级：**模型回退**（如 ViT-Large 307M $\to$ EfficientNet-B4 19M $\to$ MobileNet-V3 5.4M $\to$ 静态缓存）$\to$ **特征回退**（按关键/重要/有用/可选四级，以经模型训练验证兼容的默认值或缓存特征替代）$\to$ **优先级负载削减与熔断器**（按商业契约保核心流量，防慢依赖拖垮全群连接池）。控制环必须引入**滞回机制（Hysteresis）**（例如触发降级阈值 $P99 > 200\text{ ms}$，恢复主力路径阈值 $P99 < 120\text{ ms}$ 且持续 2 分钟），避免在边界震荡；并且必须把**回退请求占比、默认特征占比与主备质量差**作为一级告警指标暴露出来，防止系统在“可用率 100%”的虚假绿灯下长期提供劣质结果。

---

## 可观测性三大支柱、GPU 异步计时陷阱与故障注入验证

![可观测性三大支柱协同排障：Metrics 告警触发缓解，Traces 定位耗时 Span，Logs 提供结构化错误上下文](/assets/images/vol2-07-fault-tolerance/observability-three-pillars.svg)

### 分布式排障与两个极易踩中的 ML 调试陷阱

1. **海森堡 Bug（Heisenbug）**：在分布式训练中插入同步日志或张量打印会强行同步 CUDA 流并改变集合通信时序，直接掩盖原本由竞态或微弱内存越界引发的故障。
2. **GPU 异步核函数计时陷阱（Host Submission vs Device Execution）**：
   在 Python 中用普通 `time.perf_counter()` 包裹 `predictions = model(features)` **只测到了 CPU 向 GPU 命令队列发射核函数的微秒级开销**！即使 GPU 已因过热严重降频，该 Span 依然显示“极快”，真正暴涨的耗时会被错误地甩锅给下游第一个调用 `.cpu()`、`.item()` 或 `torch.cuda.synchronize()` 的代码段。正确的跨副本掉队归因必须使用 `torch.cuda.Event(enable_timing=True)` 在设备流上打点，待流完成后调用 `start.elapsed_time(end)` 获取真实设备执行时间。

### 故障注入的抽象鸿沟与生产闭环

| 注入层级 | 代表手段 / 工具 | 覆盖速度 | 是否包含硬件自然屏蔽 | 适用工程目标 |
| :--- | :--- | :---: | :---: | :--- |
| **物理/微架构层** | 粒子束辐照、FPGA 仿真 | 极慢 | 是（准确反映真实失效率） | 评估芯片与电路级真实 FIT/AVF |
| **映射桥接层** | Fidelity | 中等 | 建模映射硬件屏蔽 | 弥合硬件故障模型与软件错误模型的抽象鸿沟 |
| **框架张量层** | PyTorchFI、TensorFI | 极快 | 否（高估物理损坏率） | 验证梯度裁剪、NaN 拦截与模型对损坏张量的鲁棒性 |
| **机群编排与协议层** | 混沌工程（Netflix）、强杀 Rank、隔离会合、篡改分片 | 快 | 直接作用于系统恢复决策边界 | **验证 RTO/RPO、Manifest 摘要校验、纪元围栏与降级预案** |

*表：故障注入四层级对比。对机群容错架构师而言，第四层（编排与协议层持续故障注入）与确定性重放、检查点恢复演练共同构成防止恢复代码腐化的核心保障。*

{% details 自测推导 3：分布式恢复与服务容错综合架构设计题 %}
**场景**：你负责架构一套双用途 16,384 卡 H100 AI 基础设施，其中 12,288 卡用于 405B 模型 3D 并行预训练，其余 4,096 卡用于 70B 模型 128K 长上下文在线对话推理服务。请回答以下三个关键设计决策：
1. 在训练集群上，若某天监控发现全群每步耗时无报错突然上升 18%，且所有节点心跳均正常、ECC 计数无显著跃升，你应如何利用可观测性三大支柱与 GPU 计时工具定位根因，并决定是否换卡？
2. 在恢复某次网络分区引发的训练中断时，如果仅依赖租约（Lease）超时而不设置存储层纪元围栏（Epoch Fencing），最坏情况下会发生什么数据灾难？
3. 在 70B 推理集群上，若某个可用区（AZ）突发供电故障导致该区 1/3 推理副本全部失联，请写出从入口网关、KV Cache 会话恢复到优雅降级的完整处置链路。

**架构参考解答**：
1. **灰故障掉队定位与决策**：
   - 该症状是典型的**灰故障掉队者**（心跳正常、零报错、拖慢全群 Program Goodput）。
   - 利用分布式训练**集合通信追踪（Communication Trace）**记录各 Rank 进入 AllReduce/PP Send-Recv 的到达时间戳，配合 CUDA Event 设备端计时排除宿主 CPU 异步提交假象，迅速定位持续落后于全局中位数的异常 Rank（并关联宿主机温度、频率、IB 重传计数与存储读取耗时区分硬件降频、劣质线缆还是数据偏斜）。
   - 计算剩余预期持续步数 $K$ 下的盈亏平衡 $K(T_{\text{slow}} - T_{\text{healthy}}) > T_{\text{restart}} + T_{\text{load}} + T_{\text{warmup}} + T_{\text{write}}$，超过阈值即先优雅异步存盘，再触发热重启从热备池替换该节点并排水隔离压测。
2. **缺失纪元围栏的脑裂灾难**：
   - 遭遇网络分区的旧 Rank 在与协调者失联期间，本地进程并未退出且可能正处于异步刷盘途中；当调度器在其租约过期后拉起新纪元替换节点并开始向对象存储写入新检查点分片时，旧节点若恰好网络恢复，其迟到的写入将静默覆盖同一前缀或污染元数据，造成跨代际分片混拼，在下次恢复时引发模型发散甚至彻底无法加载。必须在存储边界强制执行递增纪元号拦截，并坚持“最后原子发布不可变 Manifest”原则。
3. **AZ 断电后的推理容错闭环**：
   - **跨 AZ 多活与快速切流**：正常态三 AZ 多活须预留 $\ge 33\%$ 承接余量（实际常结合弹性扩容与降级应对）；探针在秒级剔除失联 AZ 副本的同时，入口网关对在途超时请求按剩余截止时间快速跨 AZ 重试。
   - **有状态 KV Cache 处置**：对高价值长上下文会话优先切至跨 AZ 预复制的热备 KV 副本或复用共享前缀缓存（Prefix Cache）；普通会话从持久化对话文本历史异步重建 Prefill，并校验客户端已收 Token 偏移量避免重复吐字。
   - **优雅降级防雪崩**：若剩余两 AZ 并发涌入导致 P99 延迟突破阈值，控制环按滞回策略渐进触发降级——先启用上下文截断或切换轻量回退模型（如 8B/蒸馏版），若队列继续膨胀则启动基于优先级的负载削减（保付费/交互流量，削减后台批处理），同时向运维大盘显式告警回退占比与质量折损；待故障 AZ 电力恢复后，执行预热与渐进式流量回切。
{% enddetails %}

---

## 本章工程速查清单与知识闭环

1. **规模算术铁律**：串联训练 $\text{MTBF}_{\text{sys}} = 1 / \sum \lambda_i \propto 1/N$；并联服务 $A_{\text{sys}} = 1 - (1 - A_{\text{single}})^k$；单卡极高可用性在万卡全在线需求下呈指数坍缩（$0.9999^{10000} \approx 36.8\%$）。
2. **检查点与恢复缩放分离**：Young-Daly 最优周期 $T^\ast_{\text{ckpt}} = \sqrt{2 T_{\text{write}} \text{MTBF}_{\text{sys}}}$ 令检查点+重算浪费随 $\sqrt{N}$ 缓慢增长，但固定重启停机浪费随 $N$ **线性增长**——超大规模集群的终极优化重心是**异步内存暂存（压 $T_{\text{write}}$）**与**热备+热重启（压 $T_{\text{recovery}}$）**。
3. **语义正确高于进程存活**：ECC 不保 ALU 算术，心跳不捕灰故障与 SDC；必须构建“统计异常监测 + 确定性重放 + $N+1$ 热备”核验闭环。
4. **一致性防线不可妥协**：分布式检查点必须坚持“分片摘要 + 2PC 原子发布不可变 Manifest”，节点替换必须坚持“资源边界纪元围栏 + 幂等带抖动有界重试”。
5. **未演练的容错等于无容错**：无论是训练侧的检查点恢复/纪元围栏，还是服务侧的模型回退/特征降级/熔断器，唯有在持续故障注入与混沌演练下通过验证，才构成真正可交付的生产可靠性。
