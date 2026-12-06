![分布式训练系统蓝图：涵盖 DP/FSDP、TP、PP、CP 与 MoE EP 的多维机群执行架构](/assets/images/vol2-06-distributed-training/cover_distributed_training_blueprint_labeled.webp)

<div class="callout" markdown="1">
**本节定位与阅读主线**：分布式训练的本质不是“堆卡线性加速”，而是**在物理硬件的显存墙、带宽悬崖与同步屏障约束下，求解多维联立不等式**。从 $\text{C}^3$（Compute / Communication / Coordination）第一性原理出发，本章将带你逐层推导：
1. **机群定律与通信计算比 $\rho$**：为何加卡会让作业变慢？阿姆达尔残余陷阱与千卡 Straggler 概率坍缩；
2. **数据并行与 ZeRO/FSDP 显存切分**：$16\Phi$ 静态显存账本、$1\times/1\times/1.5\times$ 通信量推导与临界批大小 $B^*$ 的统计天花板；
3. **模型并行五维武器库（PP / TP / SP / CP / EP + 稀疏嵌入）**：1F1B 显存界 $\mathcal{O}(N_{\text{PP}})$、零气泡 B/W 拆分、Megatron 列-行配对、Ring Attention 重叠临界块长不等式与 MoE AllToAll 负载偏斜；
4. **3D 混合并行与多模型 RLHF 联立求解**：175B 四种配置定量决胜、70B PPO vs DPO 显存与 KV Cache 账本，以及生产级排障与避坑手册。
</div>

## 1. 第一性原理：内存墙、机群定律与通信计算比

### 1.1 驱动分布式的三条硬约束与内存墙演进

推动训练跨越单卡边界的物理驱动力有三类，彼此独立但常同时触发：
- **显存容量硬上限（Memory Wall）**：混合精度 Adam 训练需维持 **16 字节/参数** 的静态状态（BF16/FP16 权重 2 B + 梯度 2 B + FP32 主权重 4 B + FP32 一阶矩 $m$ 4 B + FP32 二阶矩 $v$ 4 B）。尚未计入前向激活，仅 5B 模型就逼近 80 GB HBM 单卡上限；175B 模型总静态状态高达 **$175 \times 10^9 \times 16 = 2{,}800\text{ GB}$**（至少需 35 张 80 GB H100 才够装静态状态）。从 K80（12 GB）到 B300（288 GB），单卡显存增长约 **24×**，而前沿模型训练显存需求暴涨约 **4 个数量级**；2020 年 GPT-3 首次击穿单卡上限达 **35×**，此后分布式化成为“能否启动训练”的生存门槛。
- **日历工期上限（Wall-Clock Limit）**：即便模型装得下单卡（如 1B–3B 模型），单卡训练数百亿至数万亿 Token 动辄数月，必须靠并行算力压缩至可控工期。
- **数据集吞吐上限（Input Delivery Limit）**：TB–PB 级语料与高并发样本喂料要求分布式存储与并行数据加载流水线，但大数据集本身并不强制切分模型计算图。

![完整混合精度 Adam 训练显存账本：权重（2 B/参数）仅占 16 字节/参数静态状态的 12.5%，FP32 优化器状态占据 75%](/assets/images/vol2-06-distributed-training/distributed_training_memory_budget.svg)

### 1.2 机群定律（Fleet Law）与通信计算比 $\rho$ 的完整推导

单步分布式训练时间由**机群定律**精确分解为计算、通信、协调与重叠四项：

$$
T_{\text{step}}(N) = \frac{T_{\text{compute}}}{N} + T_{\text{comm}}(N) + T_{\text{sync}}(N) - T_{\text{overlap}}
$$

进一步引入单机单步基准工作量 $O_{\text{step}}$（FLOPs）、跨网搬运字节量 $D_{\text{comm}}$、单卡持续有效算力 $R_{\text{eff}} = R_{\text{peak}}\eta_{\text{hw}}$ 以及互联有效带宽 $\beta$，定义**工作负载通信强度** $\text{CI} = D_{\text{comm}} / (O_{\text{step}}/N)$，则**通信计算比** $\rho$ 为：

$$
\rho \triangleq \frac{T_{\text{comm}}(N)}{T_{\text{compute}}/N} \approx \frac{D_{\text{comm}} / \beta}{(O_{\text{step}}/N) / R_{\text{eff}}} = \text{CI} \cdot \frac{R_{\text{peak}}\eta_{\text{hw}}}{\beta}
$$

将机群定律代入**扩展效率** $\eta_{\text{scaling}} = \frac{T_{\text{compute}}}{N \cdot T_{\text{step}}(N)}$，得到机群扩展效率闭式界：

$$
\eta_{\text{scaling}} = \frac{1}{1 + \frac{N\bigl(T_{\text{comm}}(N) + T_{\text{sync}}(N) - T_{\text{overlap}}\bigr)}{T_{\text{compute}}}} = \frac{1}{1 + \rho_{\text{exposed}} + \sigma_{\text{sync}}}
$$

其中 $\rho_{\text{exposed}}$ 是未能被计算掩盖的暴露通信计算比，$\sigma_{\text{sync}}$ 是屏障与掉队者等待占比。由此立刻推导出三条反直觉的硬件工程定律：
1. **更快的算力芯片会恶化通信受限**：当 GPU 从 FP16 升级到 FP8 使 $R_{\text{eff}}$ 翻倍、而梯度仍以 FP16 在相同带宽 $\beta$ 上传输时，$\rho$ 直接翻倍！
2. **千卡集群的可靠性坍缩**：在独立指数失效假设下，单卡 MTTF 为 50,000 小时的 1,024 卡集群，其平均故障间隔时间 $\text{MTBF}_{\text{fleet}} = 50{,}000 / 1{,}024 \approx \mathbf{48.8\text{ 小时}}$。
3. **重叠省时间不省电**：在 10,000 卡 H100 上，满载单向 NVLink（4.5 PB/s × 7.5 pJ/bit）耗电约 **270 kW**，单向 NDR IB（500 TB/s × 35 pJ/bit）耗电约 **140 kW**。异步重叠只能从 $T_{\text{step}}$ 中减去 $T_{\text{overlap}}$，却一焦耳也省不下物理搬运能耗。

![单卡计算随卡数缩减而通信居高不下：GPU 数量增加压缩了 T_compute/N，最终使通信项主导单步时间](/assets/images/vol2-06-distributed-training/vol2_distributed_training_margin_001.svg)

![跨存储与网络层级的每比特通信能耗陡增：数据搬运距离越远，pJ/bit 能耗开销越高](/assets/images/vol2-06-distributed-training/vol2_distributed_training_margin_003.svg)

## 2. 3D 并行设计空间与硬件带宽层级匹配

从编译器循环变换视角看，训练循环的三大正交切分轴构成 $N = N_{\text{DP}} \times N_{\text{PP}} \times N_{\text{TP}}$ 的三维配置空间：
- **数据并行（$N_{\text{DP}}$）** $\leftrightarrow$ 并行 `for` 循环（切分 Batch 索引，各副本执行完整计算，步末 AllReduce 梯度）；
- **张量并行（$N_{\text{TP}}$）** $\leftrightarrow$ SIMD 向量化类比（切分单层矩阵乘法的行列维度，层内高频 AllReduce 激活）；
- **流水线并行（$N_{\text{PP}}$）** $\leftrightarrow$ 指令流水线（切分连续网络层阶段，阶段间 P2P 传递边界激活，靠微批化填充流水线）。

![3D 并行立方体与物理拓扑放置不变式：TP 锚定最内层高速 NVLink（900-3,200 GB/s 双向），PP 部署于相邻节点（IB/RoCE 50-400 GB/s），DP 扩展至最外层跨机柜/跨集群](/assets/images/vol2-06-distributed-training/3d-parallelism-cube.svg)

### 纸面带宽可行性检验（为什么 TP 绝不能盲目跨 IB？）

在写任何分布式代码之前，先对单层计算时间与跨卡集合通信时间做一阶比对。以 GPT-3 单层 8 路 TP 前向传播（1 条 2,048 Token 序列、H100 FP16 50% 峰值算力）为例：

| 指标项 | 数值 | 相对单层计算占比 | 工程可行性判定 |
| :--- | :---: | :---: | :--- |
| 单层本地前向计算时间 | **1.9 ms** | $100\%$（基准） | — |
| 经由 **NVLink（450 GB/s 单向）** 2 次 AllReduce | **0.4 ms** | $21\%$ | 可行（高速通信域，开销可控） |
| 经由 **单口 NDR InfiniBand（50 GB/s）** 2 次 AllReduce | **3.5 ms** | $184\%$ | **不可行**（通信反超计算近 1 倍） |

![NVLink 与 InfiniBand 之间的 9 倍单向带宽悬崖：450 GB/s vs 50 GB/s 直接划定了张量并行的默认高速域边界](/assets/images/vol2-06-distributed-training/vol2_distributed_training_margin_004.svg)

## 3. 数据并行、同步协议与 ZeRO/FSDP 深度剖析

### 3.1 同步数据并行的数学契约与五阶段流水线

同步数据并行要严格保持单机大批量 SGD 语义，必须同时满足三条硬契约：
1. **精确加权分母**：若各 Rank 本地有效样本/有效 Token 数 $|\mathcal{B}_k|$ 不等（如变长序列含 Padding），全局梯度必须是加权平均 $\mathbf{g}_{\text{global}} = \frac{1}{\sum_k |\mathcal{B}_k|} \sum_{k=1}^N \sum_{x_i \in \mathcal{B}_k} \nabla_\theta \mathcal{L}(\theta, x_i)$。对不等分母的局部均值直接取算术平均，会悄悄污染梯度无偏性！
2. **分布式采样器与边界重复处理**：如 ImageNet-1k（1,281,167 张）跨 32 卡时，Padding 采样器会补齐至每卡 40,037 张（产生 17 次全样本重复），必须显式追踪种子、索引流与样本权重。
3. **峰值显存与激活检查点权衡**：单卡峰值显存 $M_{\text{total}} = M_{\text{weights}} + M_{\text{gradients}} + M_{\text{optimizer}} + M_{\text{activations}} + M_{\text{workspace}}$。175B 模型在 $B_{\text{local}}=4, S=2{,}048$ 下不启用检查点仅激活就占 **1.1 TB**；开启**完全激活检查点**可压至 **19.3 GB**，代价是增加约 **1/3 FLOPs**（推高 HFU 但不增加 MFU）；**选择性重计算**仅重算 Softmax/Dropout 等大激活低算力算子，以百分之几的算力换回绝大多数显存节省。

![数据并行五阶段执行流水线：全局批划分、分片分发、独立前反向计算、Ring AllReduce 梯度同步与全副本一致更新](/assets/images/vol2-06-distributed-training/data-parallel-flow.svg)

### 3.2 梯度同步拓扑诊断与同步模型（BSP / SSP / ASP）

Ring AllReduce 每卡单步通信量为 $\frac{2(N-1)}{N} M_{\text{grad}} \approx 2 M_{\text{grad}}$，在密集梯度聚合上彻底消灭了参数服务器的 $\mathcal{O}(N)$ 中心节点网卡入站拥塞（Incast）。实测排障时，应将 Trace 耗时与**扁平环**及**层次化环（节点内 NVLink 预归约 + 跨节点 IB 归约）**的理论模型对照：
- **诊断实例**：128 节点（1,024 卡 A100 + HDR IB）归约 3 GB 梯度——扁平环理论 **239.8 ms**，理想层次化理论 **48.5 ms**，实测 **100 ms**。结论：运行时确实走了层次化调度，但存在约 2× 残余退化（来自链路达成率不足、启动延迟或某条拥塞端口；切忌轻信交换机 60% 的聚合均值，必须抓 Per-Port Trace！）。

![三种核心通信模式对比：带宽最优的 Ring AllReduce、中心网卡受限的参数服务器，以及面向 MoE 与稀疏嵌入的逻辑全互联 AllToAll](/assets/images/vol2-06-distributed-training/gradient-sync-topologies.svg)

在同步协议维度，BSP、SSP 与 ASP 沿“一致性 vs 屏障等待”光谱展开：

![BSP、SSP 与 ASP 在存在掉队者 W3 时的四卡执行时间线：BSP 每步全员空等；SSP（s=1）允许有界超前；ASP 移除全局屏障但引入无界陈旧度](/assets/images/vol2-06-distributed-training/sync-model-timeline.svg)

BSP 的最大杀手是**掉队者（Straggler）的指数级概率放大**：若单卡单步掉队概率仅 $p = 1\%$，在 $N = 1{,}000$ 卡集群中：

$$
P(\text{本步无任何掉队者}) = (1 - p)^N = 0.99^{1000} \approx \mathbf{0.0043\%}
$$

这意味着 **99.996% 的训练步都在等至少一颗慢卡！** 更致命的是，只要有一颗卡彻底失联，整个同步组就会在 AllReduce 屏障前永久死锁，必须依靠 Watchdog 超时与弹性容错解套。

![单点失联卡死全组：BSP 屏障语义下，任意一颗 GPU 缺失梯度都会令全体同伴无限阻塞](/assets/images/vol2-06-distributed-training/vol2_distributed_training_margin_002.svg)

### 3.3 互联带宽悬崖与梯度累积的财务账本

GPT-2 的三组对照实验将“带宽域选择”的经济代价暴露无遗：

| 方案 | 硬件与拓扑 | 全局批 | 暴露通信占比 | 加速比 / 并行效率 | 训练耗时 | 总算力成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **单节点 8 卡** | NVLink 450 GB/s | 128 | 0.6%（11.7 ms） | **8.0× / 99.4%** | 3.10 h | 100 美元 |
| **4 节点 32 卡** | 跨节点 10 GbE（1.25 GB/s） | 512 | **66.7%**（3,612 ms） | **10.6× / 33.3%** | 2.35 h | **301 美元** |
| **单节点 8 卡 + 4 步累积** | NVLink 450 GB/s | 512 | **0.16%**（11.7 ms/4步） | 等价全局批 | 3.13 h | **100 美元（省 66.7%）** |

<div class="callout" markdown="1">
**核心工程洞察**：上述省下的 200 美元，几乎全部来自**避开 10 GbE 慢速跨节点链路**；梯度累积的作用是维持 512 等价全局批，而非免费加速——在整个累积窗内，本地仍须常驻完整 FP16 梯度缓冲（7B 模型即占 14 GB），且低精度累加存在数值下溢风险。
</div>

### 3.4 ZeRO 与 FSDP：显存分片与通信倍率的精确账本

设模型参数量为 $\Phi$，混合精度 Adam 静态总状态为 $16\Phi$ 字节（权重 $2\Phi$ + 梯度 $2\Phi$ + 优化器 $12\Phi$），单卡通信量以 DDP 的 Ring AllReduce（$2\Phi$ 字节，大 $N$ 极限）为 $1.0\times$ 基准：

| 分片阶段 | 每卡持久化静态显存 | 7B 模型 64 卡单卡静态显存 | 单步通信原语序列 | 相对 DDP 通信量 |
| :--- | :---: | :---: | :--- | :---: |
| **DDP（基线）** | $2\Phi + 2\Phi + 12\Phi = 16\Phi$ | 112.0 GB（**OOM**） | $1\times$ Gradient AllReduce | $1.0\times$（$2\Phi$） |
| **ZeRO-1** | $4\Phi + \frac{12\Phi}{N}$ | 29.3 GB | Gradient ReduceScatter + Param AllGather | $1.0\times$（$2\Phi$） |
| **ZeRO-2** | $2\Phi + \frac{14\Phi}{N}$ | 15.5 GB | 逐桶流式 ReduceScatter + Param AllGather | $1.0\times$（$2\Phi$） |
| **ZeRO-3 / FSDP** | $\frac{16\Phi}{N}$ | **1.75 GB** | 前向 AllGather + 反向 AllGather + 梯度 ReduceScatter | **$1.5\times$（$3\Phi$）** |

![ZeRO 三阶段状态切分矩阵（4 卡）：ZeRO-1/2 将 AllReduce 拆解为 ReduceScatter + AllGather 保持 1.0x 流量，ZeRO-3/FSDP 因前反向按需重聚集参数付出 1.5x 流量换取线性显存缩减](/assets/images/vol2-06-distributed-training/zero-partitioning.svg)

注意区分**持久化静态底线**与**瞬时执行峰值**：在 FSDP“前向后重分片”策略下，单步需执行约 $3N_L$ 次集合通信；为隐藏延迟而提前异步预取下一层（Prefetch）时，当前层的完整聚集参数、下一层的预取缓冲以及已保存的前向激活会**同时驻留显存**，三者叠加才是真正的 OOM 判定线。

![FSDP 单 Rank 显存生命周期：持久化分片仅为底线，前反向临时 AllGather 参数、保存激活与虚线所示的可选预取缓冲共同抬高瞬时显存峰值](/assets/images/vol2-06-distributed-training/fsdp-parameter-lifetime.svg)

## 4. 扩展物理极限、收敛理论与 FP8 解耦

### 4.1 分布式阿姆达尔陷阱与强/弱缩放的本质差异

设单机单步耗时中不可扩展的串行残余比例为 $r$，则 $N$ 卡加速比为 $S(N) = \frac{N}{1 + (N-1)r}$。切忌将多卡 Profiler 测得的“同步占比”直接当作 $r$：

$$
\text{多卡实测同步占比} = \frac{r}{r + \frac{1-r}{N}}
$$

当 $r = 1\%$（单机几乎不可见）且 $N = 512$ 时，多卡实测同步占比高达 $\frac{0.01}{0.01 + 0.99/512} \approx \mathbf{83.8\%}$！在 MLPerf Training 实测中（如 NVIDIA Eos 跑 GPT-3 175B 从 512 卡扩至 10,752 卡），21× 卡数换来 14.9× 加速（相对扩展效率 **71%**，五大系列介于 **71%–84%**），损耗同时包含通信协调增量与大批量统计效率下降。

### 4.2 非凸分布式 SGD 收敛界与临界批大小 $B^*$

对于 $L_s$-光滑非凸目标，同步 $N$ 卡 SGD（恒定步长 $0 < \eta \le 1/L_s$）经过 $T$ 步后的平均梯度范数平方满足：

$$
\frac{1}{T}\sum_{t=0}^{T-1}\mathbb{E}\!\left[\|\nabla\mathcal{L}(\theta_t)\|^2\right]
\leq
\underbrace{\frac{2\bigl(\mathcal{L}(\theta_0)-\mathcal{L}_{\inf}\bigr)}{\eta T}}_{\text{优化项（受限于 } \eta \le 1/L_s \text{）}}
+
\underbrace{\frac{\eta L_s\sigma^2}{N B_{\text{local}}}}_{\text{方差项（随批大小缩减）}}
$$

该公式揭示了**临界批大小** $B^*$ 的数学起源：
- 当 $B \ll B^*$ 时，随机方差项占主导，扩大 $B$ 允许同步拉大最优平衡步长 $\eta \propto \sqrt{B}$（或经验线性缩放 $\eta_{\text{new}} = k\eta_{\text{base}}$ 配渐进 Warmup），使收敛步数近似按 $1/B$ 下降；
- 当 $\eta$ 顶到曲率光滑度上限 $1/L_s$ 后，优化项锁死步数下界，继续加样本只是徒耗算力。

梯度噪声尺度给出临界批大小的工程代理估算：

$$
B^* \approx \frac{\text{tr}(\Sigma)}{\|\nabla \mathcal{L}(\theta)\|^2}, \qquad \frac{\text{步数}}{S_{\min}} \approx 1 + \frac{B^*}{B}, \qquad \frac{\text{样本数}}{E_{\min}} \approx 1 + \frac{B}{B^*}
$$

由此可得有用数据并行节点数的统计上界约为 $N_{\text{useful}} \approx B^* / B_{\text{local}}$。在 8 卡 vs 64 卡情景核算中，即便 64 卡 SSP（$s=4$）把单步通信从 45% 压到 25%，因陈旧度导致收敛步数从 1,720 膨胀至 2,100，最终墙钟加速比（38.1×）与总费用（37 美元）双双劣于 64 卡 BSP（40.1×，35 美元）。

### 4.3 分布式 FP8 训练的四重 dtype 解耦

在分布式场景下，**计算精度 $\neq$ 通信精度**！必须严格区分四类 dtype：
1. **存储参数 dtype**；2. **GEMM 操作数 dtype**（权重/激活采用高精度 **E4M3**，梯度采用宽动态范围 **E5M2**，辅以逐张量动态缩放）；3. **累加器与主权重/优化器 dtype**（保持 FP32 保障收敛）；4. **网络线上传输 dtype**。若 GEMM 用 FP8 把单卡计算压短一半（例如 175B 在 1,024 卡 H100 上每卡计算降至 2.1 s），而 AllReduce 仍传 FP16 梯度（扁平环需 14 s，暴露 11.9 s），扩展效率将瞬间暴跌至 **$2.1 / 14.0 = 15\%$**！

{% details 自测推导 1：为什么 175B 模型在 64 卡上用 ZeRO-3 装得下显存，却仍然不能用纯 ZeRO-3 跑 1,024 卡？ %}
**分步核算**：
1. **显存可行性（64 卡 A100/H100-80 GB）**：
   - 静态总状态：$175\text{B} \times 16\text{ B} = 2{,}800\text{ GB}$。
   - 64 卡 ZeRO-3 分片后静态显存：$2{,}800 / 64 = \mathbf{43.75\text{ GB/卡}}$。
   - 叠加 $B_{\text{local}}=1, S=2{,}048$ 全激活检查点（约 **4.8 GB**），总计 **48.6 GB < 80 GB**，显存完全装得下。
2. **为什么在 1,024 卡上彻底崩溃（通信墙压顶）**：
   - ZeRO-3 每卡每步需执行前向 AllGather、反向 AllGather 与梯度 ReduceScatter，总计约 $3 \times 350\text{ GB} \approx \mathbf{1.05\text{--}1.1\text{ TB/卡/步}}$。
   - 在单口 NDR InfiniBand（50 GB/s）扁平环上，仅通信就耗时 $1{,}050 / 50 = \mathbf{21\text{ s}}$，高达单步有效计算时间（约 7.25 s）的 **3 倍**！
   - 即使改为层次化集合通信，单遍仍需约 **4.6 s**（占计算窗的 64%）；一旦开启梯度累积且显存无法留住聚集参数，每个微批都要重复付出 4.6 s 重聚集流量，吞吐彻底崩盘。
3. **结论**：ZeRO-3 解决了“存得下”，却没解决“每步反复跨慢速网络重聚集全部参数”与“单层计算无法并行”的问题——这正是必须引入 **TP（节点内切层）+ PP（跨节点切深）** 的根本原因。
{% enddetails %}

## 5. 模型并行五维机制与核心数学推导

### 5.1 按层切分与流水线并行（GPipe → 1F1B → Zero-Bubble）

朴素按层切分将 16 层切到 4 张卡，单批次串行往返导致每张卡在 8 个槽位中仅工作 2 槽（75% 算力空转）：

![朴素按层切分（无微批）：每卡虽然权重减为 1/4，但因严格串行依赖导致每卡在 8 个时间槽中空转 6 槽](/assets/images/vol2-06-distributed-training/layer-wise-partitioning.svg)

引入 $m$ 个微批流水化后，均衡非交错同步流水线的**气泡占比**闭式公式为：

$$
F_{\text{bubble}} = \frac{N_{\text{PP}} - 1}{m + N_{\text{PP}} - 1}
$$

- **GPipe 调度**：先执行全部 $m$ 个前向再逆序执行 $m$ 个反向（$N_{\text{PP}}=4, m=4$ 时气泡 $3/7 = 42.9\%$）。致命短板在于阶段 0 必须同时驻留全部 $m$ 份激活，峰值激活复杂度 **$\mathcal{O}(m)$**，使工程上无法通过增大 $m$ 压扁气泡。

![GPipe 同步流水线调度（4 阶段 4 微批）：填充与排空合计空转 6/14 槽位（42.9%），且必须保存全部 m 份微批激活](/assets/images/vol2-06-distributed-training/pipeline-parallelism.svg)

![气泡占比随微批数 m 的收敛曲线：为将气泡压至 10% 以下，必须满足 m > 9(N_PP - 1)](/assets/images/vol2-06-distributed-training/distributed_training_pipeline_bubble_tax.svg)

- **1F1B 调度（一前一后）**：预热结束后稳态交替执行 1 次最旧微批的反向与 1 次新微批的前向，反向一完成立即释放该微批激活。气泡公式虽同为 $\frac{N_{\text{PP}}-1}{m+N_{\text{PP}}-1}$，但单阶段峰值激活驻留骤降至 **$\mathcal{O}(N_{\text{PP}})$**（与 $m$ 完全脱钩！），从而允许工程上放心设置 $m > 9(N_{\text{PP}}-1)$ 将气泡压到 10% 以下。

![1F1B 调度（4 阶段 8 微批）：稳态期及时释放已完成反向的激活，将阶段 0 峰值激活从 GPipe 的 8 份压低至 4 份（等于阶段数 N_PP）](/assets/images/vol2-06-distributed-training/pipeline-1f1b-schedule.svg)

- **Zero-Bubble 零气泡调度**：将反向传播显式拆为两个独立 GEMM 核：
  1. **B 核（激活梯度 $\frac{\partial\mathcal{L}}{\partial\mathbf{X}} = \frac{\partial\mathcal{L}}{\partial\mathbf{Y}}\mathbf{W}^T$）**：位于跨阶段关键路径，算完立刻回传上游；
  2. **W 核（权重梯度 $\frac{\partial\mathcal{L}}{\partial\mathbf{W}} = \mathbf{X}^T\frac{\partial\mathcal{L}}{\partial\mathbf{Y}}$）**：无跨阶段依赖，延迟调度至气泡槽位执行。
  - **代价（开销转移）**：推迟 W 核导致前向激活 $\mathbf{X}$ 与上游梯度无法在 B 核后立刻释放，抬升峰值显存（常需结合选择性重计算平衡“气泡-显存-算力”三角）。

### 5.2 张量并行（Megatron-LM）与序列并行（Megatron-SP）

Megatron-LM 在每个 Transformer 块内两次应用**列并行（Column-Parallel）$\rightarrow$ 行并行（Row-Parallel）**配对（一次在 MHA 的 QKV+O 投影，一次在 MLP 的两层线性变换）：

![Megatron-LM 列并行接行并行不变式：首层按列切分输出本地切片直接喂入次层按行切分，零通信衔接中间逐元素算子，块末仅做一次 AllReduce](/assets/images/vol2-06-distributed-training/tensor-parallel-split.svg)

- **单块通信量**：前向 2 次 + 反向 2 次 = **4 次 AllReduce**。单次负载 $M_{\text{act}} = B S d \, s_{\text{elem}}$。在 175B（96 层、$d=12{,}288, S=2{,}048, B=4$、FP16、$N_{\text{TP}}=8$）下，单次 Ring 流量 $1.75 \times 201\text{ MB} \approx 352\text{ MB}$，单微批前向 67.6 GB、前反向合计 **135 GB**。对照 2.2 s 单微批计算耗时：NVLink 耗时 **0.3 s**，单口 IB 耗时 **2.7 s**（彻底崩盘）。
- **Megatron-SP（零额外字节的序列激活切分）**：利用 $\text{AllReduce}(x) \equiv \text{AllGather}(\text{ReduceScatter}(x))$，将行并行后的 AllReduce 拆开跨越 LayerNorm、Dropout 与残差加。各卡在这些非 TP 区域仅保留 $S/N_{\text{TP}}$ 长度切片，**目标激活显存直降 $N_{\text{TP}}$ 倍，而总通信字节数严格保持不变**。

### 5.3 上下文并行（CP）：Ring Attention vs DeepSpeed Ulysses

当上下文长度迈向 $128\text{K}\text{--}1\text{M}+$ 时，必须切分自注意力内部序列：

1. **Ring Attention（点对点环传递 KV + 在线 Softmax）**：每卡常驻查询块 $\mathbf{Q}_i$（长度 $n = S/c$），分 $c$ 轮循环收发 KV 块，利用在线 Softmax 增量归并结果。

![Ring Attention 四轮环状调度：每卡常驻查询块并逐轮与环上传来的 KV 块计算分块注意力，异步重叠通信与计算](/assets/images/vol2-06-distributed-training/ring-attention-rounds.svg)

- **通信完全隐藏的临界块长推导**：单轮块注意力（$\mathbf{Q}\mathbf{K}^T$ 与 $\mathbf{P}\mathbf{V}$）算力约 $4 n^2 d$ FLOPs，单轮传输 $(\mathbf{K}_j, \mathbf{V}_j)$ 字节量为 $2 n d \, s_{\text{elem}}$。令计算时间 $\ge$ 传输时间：

$$
\frac{4 n^2 d}{R_{\text{peak}}\eta_{\text{hw}}} \ge \frac{2 n d \, s_{\text{elem}}}{\text{BW}_{\text{link}}} \iff n_{\min} = \frac{s_{\text{elem}} \, R_{\text{peak}}\eta_{\text{hw}}}{2\,\text{BW}_{\text{link}}}
$$

代入 H100 FP16 半峰值（约 495 TFLOP/s，$s_{\text{elem}}=2\text{ B}$）：
- 经 **NVLink（450 GB/s）**：$n_{\min} \approx \frac{2 \times 495 \times 10^{12}}{2 \times 450 \times 10^9} = \mathbf{1{,}100\text{ Tokens}}$；
- 经 **单口 NDR IB（50 GB/s）**：$n_{\min} \approx \mathbf{9{,}900\text{ Tokens}}$！
- **因果掩码负载均衡**：顺序切分导致 Rank 0 几乎全轮被上三角掩码闲置、损失约 50% 集群算力；生产必须采用 **Zigzag / Striped 切分**（切 $2c$ 段，首尾配对分配给每卡）使每轮有效算力严格均衡。

2. **DeepSpeed Ulysses（AllToAll 序列-头维度转置）**：进入注意力前经 AllToAll 将 `[S/c, h, d_head]` 转置为 `[S, h/c, d_head]`，各卡直接调用标准单卡 FlashAttention，算完再逆转置回去。

![DeepSpeed Ulysses 所有权转置：通过前后两次 AllToAll 在“按 Token 切分”与“按注意力头切分”之间切换，直接复用原生单卡注意力内核](/assets/images/vol2-06-distributed-training/ulysses-ownership-transpose.svg)

| 维度 | Ring Attention | DeepSpeed Ulysses | 层次化混合 CP（节点内 Ulysses + 节点间 Ring） |
| :--- | :--- | :--- | :--- |
| **核心通信原语** | 环状 P2P 发送/接收 KV 块 | 两次 AllToAll 转置 | 节点内 AllToAll + 节点间环 P2P |
| **头数 / GQA 限制** | **无限制**（支持极少 KV 头 GQA） | 强约束 $c \le H_{\text{KV}}$（否则须复制 KV） | 仅要求节点内 $c_{\text{intra}} \le H_{\text{KV}}$ |
| **因果掩码处理** | 需 Zigzag/Striped 切分均衡负载 | 本地单卡 FlashAttention 原生均衡 | 兼得两家优势 |
| **带宽适应性** | 块长 $n \ge n_{\min}$ 即可跨慢速 IB 隐藏 | 偏好节点内高对分带宽 NVLink | 最优适配大规模多节点百万上下文 |

### 5.4 专家并行（MoE EP）与稀疏嵌入分片（DLRM）

- **MoE 专家并行**：打破密集模型参数量与单 Token FLOPs 的锁步关系（1T 总参仅激活 ~10B/Token）。每层前后向各执行两次全互联 **AllToAll**（Dispatch + Combine），直接压测集群**对分带宽**。生产中必须通过**容量因子 $C_{\text{cap}} \in [1.0, 1.5]$** 与**辅助负载均衡损失**遏制“热点专家接收 3–5× 流量”导致的 OOM 与木桶拖慢（Top-2 路由如 Mixtral 8x7B 须双倍计入容量预算）。

![MoE 专家并行 AllToAll 路由机制：门控路由 → AllToAll Dispatch → 本地专家 FFN 计算 → AllToAll Combine 加权输出](/assets/images/vol2-06-distributed-training/moe-all-to-all-routing.svg)

- **DLRM 稀疏嵌入分片（原型 B）**：针对 10 TB+ 巨型嵌入表与极稀疏随机访问，参数服务器（稀疏 Pull/Push）与加速器 HBM 嵌入切分（TorchRec AllToAll）成为主角。行分片（$s = \text{hash}(\text{id}) \bmod N_{\text{shards}}$）适于均匀冷尾，列分片（AllGather）天然抗热点，工业界普遍采用**热点复制/列分片 + 冷尾行分片**的混合布局。

![嵌入表三大分片策略：行分片（AllToAll 整向量汇聚）、列分片（AllGather 维度拼接抗热点）与混合分片](/assets/images/vol2-06-distributed-training/embedding-sharding.svg)

{% details 自测推导 2：为什么 175B（96 层）不能只用纯流水线并行，而必须引入 TP=8？ %}
**定量反证**：
- 175B 总静态状态 2,800 GB，平均每层 $2{,}800 / 96 \approx 29.2\text{ GB}$（单层确实放得进 80 GB 卡）。
- 若不用 TP（$N_{\text{TP}}=1$），尝试纯流水线切分 96 层：
  1. 能整除 96 且为 2 的幂的最大阶段数为 $N_{\text{PP}} = 32$（每阶段 3 层），此时每卡静态状态仍为 $2{,}800 / 32 = \mathbf{87.5\text{ GB}} > 80\text{ GB}$，依然 OOM！
  2. 能整除 96 且静态显存低于 80 GB 的最浅纯流水线为 $N_{\text{PP}} = 48$（每阶段 2 层，静态 58.3 GB）。但 48 无法整除 1,024 卡集群；即使强行排布，在参考作业每副本 $m=96$ 微批下，其气泡高达：
     $$F_{\text{bubble}} = \frac{48 - 1}{96 + 48 - 1} = \frac{47}{143} \approx \mathbf{32.9\%}$$
     同时阶段 0 在 1F1B 下需同时驻留多达 48 份微批激活，激活显存迅速击穿剩余 21.7 GB！
- **引入节点内 TP=8 后**：静态显存先除以 8，只需 $N_{\text{PP}}=8$ 阶段即可压至 **43.8 GB/卡**，完美整除 1,024 卡（DP=16），且 96 微批气泡骤降至 $7/103 \approx \mathbf{6.8\%}$！
{% enddetails %}

## 6. 混合 3D 并行与多模型 RLHF 的联合求解

### 6.1 175B 参考作业在 1,024 卡上的四种配置决胜表

固定完全相同的训练步（1,536 条 2,048 Token 序列、单序列微批、每卡平均计算 **7.25 s**、最多 85% DP 重叠）：

| 配置 | 拓扑因式分解 | 每卡静态显存 | 80 GB 显存可行？ | 暴露开销拆分（TP + PP气泡 + DP） | 建模单步耗时 | 扩展效率 | 核心工程判定 |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **A（纯 DP）** | DP-1024 | 2,800 GB | **否（35× 溢出）** | 层次 DP 暴露 0.46 s（且批不整除） | — | — | 显存彻底否决 |
| **B（TP+DP）** | TP-8, DP-128 | 350 GB | **否（需分片）** | TP 0.90 s + DP 暴露 0.26 s | 8.41 s | 86% | 缺 PP 或 ZeRO 仍 OOM |
| **C（3D 浅 PP）** | TP-8, PP-4, DP-32 | 87.5 GB（加 ZeRO-1 后 **24 GB**） | 裸跑否；**+ZeRO-1 可行** | TP 0.90 s + 气泡 5.9%（0.45 s）+ DP | 8.67 s | 84% | 依赖 ZeRO-1 后置 AllGather 重叠 |
| **D（参考作业）** | **TP-8, PP-8, DP-16** | **43.8 GB**（留 36 GB 余量） | **原生可行** | TP 0.90 s + 气泡 6.8%（0.53 s）+ DP | **8.71 s** | **83%** | 无需优化器分片、原地更新最稳健 |

放大至 **16,384 卡（TP=8, PP=16, DP=128）** 时，单卡静态状态降至 21.9 GB，但 16 阶段在 32 微批下气泡高达 31.9%。之所以不改用 4 阶段浅流水线，是因为把 DP 扩大 4 倍至 512 副本会同步把全局批推高 4 倍、撞穿临界批大小——**浅流水线花全局批预算，深流水线花气泡预算**。随着新一代 **Blackwell NVLink 5（1.8 TB/s 双向）+ NVLink Switch** 把高速域拓宽至跨节点，万亿参数模型得以升级至 $N_{\text{TP}}=16, N_{\text{PP}}=8$，在保持模型切分总量（128）不变时将流水线深度腰斩。

### 6.2 多模型 RLHF（PPO vs DPO）的显存与调度不对称

PPO 在单步内耦合四类角色：训练态的策略与价值模型（16 B/参数）、仅前向的参考与奖励模型（2 B/参数），且在**显存带宽受限的自回归 Rollout** 与**算力受限的 3D 训练更新**间交替。

![PPO 单步四模型协调与显存非对称条带：策略与价值模型承担完整 2:2:12 训练态，参考与奖励模型仅承担前向权重](/assets/images/vol2-06-distributed-training/rlhf-ppo-coordination.svg)

以 70B 策略（Llama-2 GQA 架构：80 层、8 KV 头、$d_{\text{head}}=128$）在 256 卡（TP=8, PP=4, DP=8，每副本 32 卡）上运行为例：
- **单卡共置静态显存**：策略 $1{,}120/32 = 35.0\text{ GB}$ + 参考 $140/32 = 4.4\text{ GB} = \mathbf{39.4\text{ GB/卡}}$（剩余 40.6 GB）。
- **Rollout 阶段 KV Cache 爆炸**：256 条序列各生成 1,024 Token，总 KV 达 $2 \times 80 \times 8 \times 128 \times 2 \times 256 \times 1{,}024 = \mathbf{85.9\text{ GB}}$（单卡直接撑爆 H100！分摊至 32 卡副本为 **2.7 GB/卡**）。采样结束后立即释放 KV Cache（时间复用 Temporal Multiplexing），腾出 40.6 GB 余量供反向激活使用。
- **PPO vs DPO 全局账本**：DPO 移除了 13B 奖励池（26 GB）、13B 价值训练池（208 GB）及占步时约 60% 的在线自回归生成，单副本总静态显存从 1,494 GB 降至 1,260 GB（省 **15.7%**；若价值模型为 70B 同尺寸，则从 2,406 GB 骤降至 1,260 GB，省 **47.6%**）。
- **长度方差治理**：对齐批次 10–50× 的长度跨度会导致朴素 Padding 浪费高达 **88%** 算力（如 1 条 2,048 + 15 条 128 补齐至 2,048），必须采用**动态批处理 + 序列打包（Sequence Packing）**，并严守有效 Token / 偏好对分母归一。

{% details 自测推导 3：分布式 MFU 容量规划防踩坑演练 %}
**题目**：某 175B 训练任务在单台 8 卡 H100 节点上测得局部算力利用率为 45% MFU；扩展至 1,024 卡集群（TP-8, PP-8, DP-16）后，建模扩展效率为 83%，集群实测全机群有效 MFU 为 37.3%。架构师需要估算完成 300B Token 预训练所需的集群墙钟时间，以下哪种算式正确？为什么？

- **算式 A**：按集群实测 $37.3\% \text{ MFU}$ 直接除以全集群 1,024 卡峰值算力计算；
- **算式 B**：先拿 $37.3\% \times 83\% = 31.0\%$，再除以全集群峰值算力计算。

**解析**：
- **算式 A 正确，算式 B 犯了“双重扣除扩展效率”的典型容量规划错误！**
- 集群实测的 $37.3\%$ 分布式 MFU 已经等于 $\text{单机 MFU } (45\%) \times \text{扩展效率 } (83\%) \approx 37.35\%$，已经完整扣除了 TP/DP 暴露通信与 PP 气泡损耗。再乘一次 $83\%$ 会导致算力需求虚增约 **20%**，直接浪费数百万美元的集群采购预算。
- 真正需要在 $37.3\%$ 之外额外扣除的，只有落在单步测量窗口之外的 **Checkpointing I/O、硬件宕机重启与进度回滚损耗**（即第 7 章的 Goodput 边界）。
{% enddetails %}

## 7. 并行选型决策树与框架映射速查

面对任意新模型与集群拓扑，按以下决策流程自顶向下收敛可行配置（每一步都必须联立校验峰值显存、全局批 $B \lesssim B^*$、通信服务时间与负载均衡）：

![并行策略决策流程图：先判单卡显存可行性，再按模型深度、单层体积与集群带宽层级分流至 DP、PP、TP、FSDP 或 3D 混合并行](/assets/images/vol2-06-distributed-training/parallelism-flowchart.svg)

| 策略维度 | 触发硬约束 | 首选物理域 | PyTorch / DeepSpeed / Megatron-LM / JAX 核心对应 |
| :--- | :--- | :--- | :--- |
| **DDP** | 完整状态 + 激活装得下单卡 | 节点内 NVLink 或高对分 IB | `DDP` / ZeRO-0 / DP Group / Batch Mesh Axis |
| **ZeRO / FSDP** | 静态状态超单卡、单层可装且步通信可掩盖 | 高带宽域（防步内重聚集阻塞） | `FSDP` / ZeRO 1–3 / Distributed Optimizer / State Sharding |
| **TP + SP** | 单层超显存、单层过慢或纯 PP 深度/气泡失控 | 节点内 NVLink / NVLink Switch | `DTensor` / AutoTP / 列行并行线性层 + SP / 编译器轴切分 |
| **PP（1F1B / ZB）** | 层栈深度超单卡且微批 $m \gg N_{\text{PP}}$ 可行 | 同机柜 / 相邻高速节点 | `torch.distributed.pipelining` / Pipeline Engine / 1F1B & Interleaved |
| **CP（Ring / Ulysses）** | 超长上下文（$32\text{K}\text{--}1\text{M}+$）激活爆显存 | 节点内 Ulysses + 节点间 Ring | Ring Attention / DeepSpeed Ulysses / Megatron CP |
| **EP（MoE）** | 稀疏专家总容量超单卡 | 高全局对分带宽组 | DeepSpeed-MoE / Megatron EP / Tutel AllToAll |
| **稀疏嵌入分片** | 10 TB+ 推荐系统嵌入表（原型 B） | 大容量内存 PS / HBM-DRAM 分层 | TorchRec / Parameter Server（行/列/混合分片） |

<div class="callout" markdown="1">
**终极排障清单（九大高频陷阱速查）**

1. **盲信线性加速**：忽略阿姆达尔不可扩展残余 $r$（单机 1% 在 512 卡占 84% 步时）。
2. **双重扣除扩展效率**：把已测得的集群分布式 MFU 再次乘以扩展效率。
3. **小集群超参直接外推**：忽视 $B_{\text{global}}$ 扩大后的学习率缩放与 $B^*$ 上限。
4. **不建模通信盲目加卡**：强缩放缩窄计算窗、弱缩放撞穿 $B^*$，加卡未必缩短收敛时间。
5. **只看静态权重选型**：漏算 12 B/参数优化器态、激活峰值与通信工作空间。
6. **无脑全局套用 FSDP**：单卡本就装得下时，FSDP 白白付出 1.5× 通信与 $3N_L$ 启动开销。
7. **拿小模型压测外推大模型**：大模型改变并行轴与气泡结构，基准不可直接平移。
8. **把厂商标杆当集群常数**：扩展效率是“负载 CI × 并行策略 × 网络拓扑 × 软件栈”的联合函数。
9. **把梯度累积当免费午餐**：它常驻梯度缓冲、拉长更新间隔并面临窄精度数值下溢风险。
</div>
