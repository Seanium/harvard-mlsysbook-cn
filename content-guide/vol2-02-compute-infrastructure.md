![计算基础设施架构蓝图：从加速器裸片、8 卡节点、高密机柜到万卡 Pod 的物理约束级联](/assets/images/vol2-02-compute-infrastructure/cover_compute_infrastructure_blueprint_labeled.webp)

> **本指南定位**：面向 AI Infra 架构师与系统工程师的深度精研版。全篇按物理尺度阶梯（**硅片 → 内存墙 → 持续算力 → 节点 → 机柜 → Pod/WSC → 选型与前沿技术**）逐层展开第一性原理数学推导、硬件边界方程与 175B / 70B 基准模型工程账本，并内置交互式 Iron Law & Roofline 实验台与三道架构自测推导题。

## 一、全局蓝图：物理尺度阶梯与四堵墙级联

大规模机器学习系统受制于 $C^3$（计算 Compute、通信 Communication、协调 Coordination）框架下的硬物理底层。一旦模型突破单卡显存边界，算力、显存、电力、散热与可靠性四类物理约束便在逐级放大的尺度上串联级联——下层器件规格直接成为上层设施的输入参数：

- **加速器 → 节点**：单卡 HBM 容量（80 GB）装不下 175B 模型的 FP16 权重（350 GB）与 2.8 TB 持久训练状态，迫使多卡聚合；但聚合引入了卡间带宽断崖。
- **节点 → 机柜**：8 卡 H100 节点含外围与制冷分摊达 ~8.4 kW，四节点 42U 机柜推至 **33.5 kW**（GB200 NVL72 更是冲上 **120 kW**），将工程主战场切换至供电与传热。
- **机柜 → Pod / WSC**：多机柜互联把网络对分带宽推为全局天花板，同时器件数量剧增令独立故障间隔按 $1/N$ 塌缩。

![基础设施四堵墙级联全景：从 8 卡节点内的内存带宽墙，到 33.5 kW 机柜供电散热墙、Pod 内 NVLink 与 InfiniBand 的 9 倍通信断崖，再到 25K 卡机群 2 小时 MTBF 的可靠性墙](/assets/images/vol2-02-compute-infrastructure/infra-walls.svg)

| **物理尺度** | **主导物理墙** | **核心量化指标与约束方程** | **本章 175B / 万卡基准数值** |
|:---|:---|:---|:---|
| **单卡（Chip）** | 内存墙（带宽 + 容量） | 脊点 $I_{\text{ridge}} = R_{\text{peak}} / \text{BW}$；权重地板 $T_{\text{mem}} = W / \text{BW}$ | H100 FP16 脊点 295 FLOP/byte；单路径读 350 GB 权重 $>100\text{ ms}$ |
| **节点（Node）** | 局部通信墙 + 私有显存墙 | 带宽断崖 $\text{BW}_{\text{NVLink}} / \text{BW}_{\text{IB}}$；$\text{State} = 16P + \text{Act}$ | 450 GB/s vs 50 GB/s（$9\times$）；单机 640 GB HBM vs 2.9–3.2 TB 训练态 |
| **机柜（Rack）** | 功耗墙 + 热通量墙 | 感性压降 $\Delta V = L \frac{di}{dt}$；热移除 $P = \dot{m} c_p \Delta T$ | H100 裸片 86 W/cm²；4 节点 DGX 机柜 33.5 kW；120 kW 液冷需 ~170 L/min |
| **集群（Pod/WSC）** | Pod 通信墙 + 可靠性墙 | 机群定律 $T_{\text{step}}$；独立故障 $\text{MTBF}_{\text{fleet}} = \text{MTTF}_{\text{gpu}} / N$ | 8,192 卡扩展效率 0.57；10,000 卡 GPU 故障间隔 ~5 小时（25K 卡 ~2 小时） |

<div class="callout" markdown="1">
**系统工程核心区分：MTTF vs MTBF**

- **MTTF（Mean Time to Failure，平均无故障时间）**：用于**不可修复/直接更换**的单体器件（如单颗 GPU，典型假设 $50,000\text{ h}$）。
- **MTBF（Mean Time Between Failures，平均故障间隔时间）**：用于**在部件替换中持续运转**的复合系统（如节点复合 MTBF $1,000\text{ h}$，或万卡集群 MTBF $\approx 5\text{ h}$）。
在强同步训练中，最小有效故障域是**节点**而非单卡：128 节点跑 336 小时（两周），按节点复合 MTBF $1,000\text{ h}$ 预计中断 **43 次**（3.1 次/天），而仅按单卡 MTTF 估算仅有 6.9 次——差出整整 6 倍。
</div>

## 二、加速器微架构光谱：通用性税、晶圆级与芯粒物理

加速器设计的核心权衡是**通用性税（Generality Tax）**——为不规则控制流付出硅片面积与能耗（分支预测、乱序重排、大缓存），对比将硅片直接献给规整张量数据流的算术密度收益。

![加速器光谱：算术单元面积占比从 CPU 的 5%–10% 沿 GPU（50%–60%）、TPU（70%–80%）一路跃升至定制 ASIC（>90%），以收窄适用算子范围为代价换取每瓦吞吐](/assets/images/vol2-02-compute-infrastructure/accelerator-spectrum.svg)

### 2.1 四大路线：GPU、TPU、晶圆级引擎（WSE）与芯粒（Chiplet）

1. **GPU（SIMT + Tensor Core）**：保留 CUDA 可编程性以应对高频算子迭代，同时借专用矩阵单元（H100 共 132 SM $\times$ 4 = 528 个 Tensor Core）将稠密 FP16/BF16 算力推至 989 TFLOP/s（是 CUDA 向量核 ~67 TFLOP/s FP32 的 $14.8\times$）。演进轨迹严格紧盯上一代暴露的瓶颈：Volta（初引入 Tensor Core）→ Ampere（TF32/BF16、MIG、NVLink 3 翻倍至 600 GB/s）→ Hopper（Transformer Engine FP8、NVLink 4 900 GB/s）→ Blackwell（双裸片芯粒突破 $858\text{ mm}^2$ 视场上限、10 TB/s D2D 互联、NVLink 5 1,800 GB/s）。
2. **TPU（脉动阵列 + Pod 优先）**：以权重驻留（Weight-Stationary）脉动阵列（MXU）实现一次取数、全行/全列复用，并自 TPU v2 起内置直连 **ICI（芯片间互联）**绕开宿主机 CPU 与 PCIe，再在 TPU v4 引入光电路交换机（OCS）与 SparseCore。TPU v5p 具备 459 TFLOP/s BF16、95 GB HBM2e（2,760 GB/s）与 600 GB/s 单向聚合 ICI。定制硅片押注的是**工作负载稳定性**：流片周期长达 15 个月以上（如初代 TPU v1），需在数年部署期内摊薄巨额 NRE。
3. **晶圆级引擎（WSE）**：不切割 300 mm 硅晶圆，以片上路由网格连接 90 万核心（Cerebras WSE-3 披露 44 GB 片上 SRAM、21 PB/s 聚合片上带宽），靠**缺陷感知路由**绕开制造瑕疵，直接抹除封装/主板/机箱通信边界（代价是 23 kW 级系统液冷与片上 SRAM 容量天花板）。
4. **芯粒架构（Chiplet）**：直面光刻机单次曝光视场极限（Reticle Limit $\approx 26 \times 33\text{ mm} = 858\text{ mm}^2$）与泊松良率衰减 $Y \propto e^{-A \cdot D_0}$。将大芯片拆为多颗先测后装的 Known-Good Die（如 Blackwell B200 双裸片合成 ~1,700 mm²），以先进封装良率与 D2D 互联延迟换取突破单视场的算力与 HBM 堆叠数。

![晶圆级引擎与传统多卡节点边界对比：DGX H100 节点内部经 NVSwitch 互联、跨节点经 InfiniBand 出箱；WSE 则将 300 mm 整片晶圆建成带局部 SRAM 的片上网格，以缺陷感知路由取代跨封装通信](/assets/images/vol2-02-compute-infrastructure/wse-architecture.svg)

### 2.2 跨代剪刀差：算力、带宽与功耗的三速分化

将 NVIDIA 四代数据中心 GPU 统一到**稠密 FP16（无稀疏倍增）**口径做严谨跨代量化，可见三大底层物理量以完全不同的速率演化：

| **代际** | **稠密 FP16 峰值** | **FP8 峰值** | **HBM 带宽** | **TDP (W)** | **FP16 能效 (TFLOP/s/W)** | **NVLink 双向带宽** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **V100 (2017)** | 125 TFLOP/s | — | 0.90 TB/s | 300 W | 0.42 ($1.0\times$) | 300 GB/s |
| **A100 (2020)** | 312 TFLOP/s | — | 2.04 TB/s | 400 W | 0.78 ($1.9\times$) | 600 GB/s |
| **H100 (2022)** | 989 TFLOP/s | 1,979 TFLOP/s | 3.35 TB/s | 700 W | 1.41 ($3.4\times$) | 900 GB/s |
| **B200 (2024)** | 2,250 TFLOP/s | 4,500 TFLOP/s | ~8.0 TB/s | 1,000 W | 2.25 ($5.4\times$) | 1,800 GB/s |
| **7 年总倍率 (V100→B200)** | **$18.0\times$** | — | **$8.9\times$** | **$3.3\times$** | **$5.4\times$** | **$6.0\times$** |

- **算力 vs 带宽剪刀差（$18\times$ vs $8.9\times$）**：单字节显存供给必须喂养接近过去两倍的浮点运算，导致脊点持续右移，低复用负载越来越难吃满芯片。
- **算力 vs 功耗剪刀差（$18\times$ vs $3.3\times$）**：即便旗舰每瓦峰值算力 7 年涨了 $5.4\times$（全行业 64 款芯片长期拟合均值约 $1.2\times$/年，即每 4 年翻倍），兑现 $18\times$ 绝对算力仍不得不把单卡 TDP 推高 $3.3\times$（到 B300 更是达 1,400 W，8 年年均复合增长 ~21%）。机房“一换一”原地升级必然同时撞穿带宽与散热上限。

## 三、内存墙、HBM 物理与 Roofline 交互实验室

### 3.1 HBM 为什么能快 17 倍且省电 5 倍？

传统服务器 DDR5 受限于主板厘米级 PCB 走线的分布电容与信号衰减，单通道位宽仅 64-bit，即便 8 通道聚合也仅约 200 GB/s，离片访问能耗高达 ~20 pJ/bit。**HBM（3D 堆叠 DRAM + 2.5D 硅中介层）**通过两项物理改造彻底改写了传输方程：
1. **TSV 垂直堆叠（短千倍）**：用微米级硅通孔垂直贯通 8–12 层 DRAM 裸片，并与 GPU 紧邻放置于硅中介层，大幅削减线缆电容，将每比特访存能耗压低至 **~4 pJ/bit**（$5\times$ 能效提升）。
2. **超宽并行接口（宽 16 倍）**：不靠硬拉单引脚频率，而是单堆直接暴露 **1,024-bit** 接口（未来的 HBM4 将翻倍至 **2,048-bit**、16 层堆叠、12–16 TB/s）。H100 集成 5 颗 HBM3 堆栈（单堆 ~670 GB/s，总计 3.35 TB/s）；B200 集成 8 颗 HBM3e 堆栈（总计 ~8 TB/s）。

![HBM 3D 堆叠架构与 DDR5 物理路径对比：TSV 与硅中介层将厘米级 64-bit 主板走线替换为毫米级 1,024-bit 封装内超宽通道](/assets/images/vol2-02-compute-infrastructure/hbm-architecture.svg)

**封装面积博弈与供应链代价**：HBM 造价达 10–15 美元/GB（DDR5 约 3 美元/GB），B200 180 GB HBM3e 单显存成本即 1,800–2,700 美元；12 层堆叠良率呈连乘衰减；且每堆占约 $100\text{ mm}^2$ 中介层面积，迫使芯片架构师在“更大计算裸片（服务脊点右侧）”与“更多 HBM 堆栈（服务脊点左侧）”之间做硬性面积取舍。

**数据搬运的能量账本**：按 HBM2 约 3.97 pJ/bit 核算，读一个 16-bit 操作数耗能 **~64 pJ**，而 45 nm 下执行一次 FP16 MAC 仅耗能 **~1.5 pJ**——原始访存能耗是算术计算的 **42 倍**（片上 SRAM 仅 0.15–0.3 pJ/bit，离片 DRAM 更达 ~320 pJ/操作数）。这正是**算子融合（Kernel Fusion）**与**片上分块（Tiling，如 FlashAttention）**既提速又降功耗的底层热力学驱动力。

![数据搬运能耗与算术计算能耗的数量级落差：在通过分块复用摊薄之前，从 HBM 或离片 DRAM 搬运操作数的能量远超乘加计算本身](/assets/images/vol2-02-compute-infrastructure/vol2_compute_infrastructure_margin_001.svg)

### 3.2 Roofline 方程、Token 延迟下界与 H100 vs H200 剥离实验

单机性能受制于 Roofline 方程与脊点定义：

$$\text{Achievable FLOP/s} = \min\left(R_{\text{peak}},\ \text{BW} \times I\right), \qquad I_{\text{ridge}} = \frac{R_{\text{peak}}}{\text{BW}}$$

- **H100 精度相关脊点**：FP16/BF16 下 $I_{\text{ridge}} = \frac{989\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx \mathbf{295.2\text{ FLOP/byte}}$；切换至 FP8 后 $R_{\text{peak}}$ 翻倍而 $\text{BW}$ 不变，脊点翻倍右移至 **590.7 FLOP/byte**！
- **Batch-1 解码的物理地板（以 Llama-3 70.6B FP16 = 141.2 GB 为例）**：
  - 每生成 1 个 Token 算力需求：$2 \times 70.6 \times 10^9 = 1.412 \times 10^{11}\text{ FLOPs}$，纯算力耗时 $T_{\text{compute}} = \frac{1.412 \times 10^{11}}{989 \times 10^{12}} \approx \mathbf{0.14\text{ ms}}$。
  - 纯权重流式访存耗时：$T_{\text{memory}} = \frac{141.2\text{ GB}}{3.35\text{ TB/s}} \approx \mathbf{42.1\text{ ms}}$（占两项之和的 **99.7%**！）。
  - 跨代纯带宽地板缩放：A100（2.04 TB/s）→ **69.2 ms**；H100（3.35 TB/s）→ **42.1 ms**；B200（8 TB/s）→ **17.6 ms**。若推向 1T 参数（2 TB FP16），即便 16 TB/s 的 HBM4 单路径地板仍高达 **125 ms**（上限 8 Token/s），必须依靠跨卡切分与量化破局。
- **H100 vs H200 干净对照**：两卡算力核心完全相同，H200 仅将 HBM 带宽拉升 $1.4\times$（4.8 vs 3.35 TB/s）、容量拉升 $1.8\times$（141 vs 80 GB）。在 CUDA Graph 零启动开销的 Batch-1 解码下，权重与 KV Cache 均走 HBM，H200 预测加速比精确等于带宽比 **$1.4\times$**。
- **批处理推右与 KV Cache 天花板**：纯权重近似下，Batch-1 解码算术强度 $I = \frac{2P}{2P} = 1\text{ FLOP/byte}$，利用率上限仅 $1/295.2 = \mathbf{0.34\%}$；合批至 $B=64$ 时强度升至 64 FLOP/byte，利用率上限爬升至 ~22%（仍未过脊点）。实际系统中，**KV Cache 随请求独立增长、无法靠合批摊薄**，将进一步拉低实际强度并触发显存容量上限。

![解码阶段在 H100 Roofline 上的位置：Batch-1 解码（约 1 FLOP/byte）深陷脊点（295 FLOP/byte）远左侧的带宽受限区](/assets/images/vol2-02-compute-infrastructure/compute_infrastructure_decode_roofline.svg)

下面请使用 **MLSys Iron Law & Roofline 交互实验台**，亲自调节硬件峰值算力、HBM 带宽、数值精度（FP16/FP8/INT4）与工作负载批大小/序列长度，观察脊点迁移、算术强度落点与 Token 延迟下界的实时变化：

<div data-widget="mlsys-iron-law"></div>

{% details 自测推导 1：为什么同一张 H100 上 FP8 量化既压低延迟，又让芯片“更难打满算力”？ %}
**推导过程**：

1. **延迟侧（为什么变快）**：在 Batch-1 内存受限解码下，权重从 FP16（2 字节/参数）量化为 FP8/INT8（1 字节/参数），权重总搬运字节数减半：$W_{\text{FP8}} = W_{\text{FP16}} / 2$。由于 HBM 物理带宽 $\text{BW} = 3.35\text{ TB/s}$ 不变，理想权重流式时间下界减半：
   $$T_{\text{mem, FP8}} = \frac{W_{\text{FP16}} / 2}{\text{BW}} = \frac{1}{2} T_{\text{mem, FP16}}$$
   同时，算术强度翻倍：$I_{\text{FP8}} = \frac{2P}{1 \cdot P} = 2\text{ FLOP/byte}$（从 1 升至 2）。

2. **利用率侧（为什么更难打满算力）**：H100 的稠密算力天花板从 FP16 的 989 TFLOP/s 翻倍至 FP8 的 1,979 TFLOP/s，导致脊点同步翻倍右移：
   $$I_{\text{ridge, FP8}} = \frac{1,979\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 590.7\text{ FLOP/byte} = 2 \times I_{\text{ridge, FP16}}$$
   此时 Batch-1 解码的理论算力利用率上限为：
   $$\eta_{\text{FP8}} = \frac{I_{\text{FP8}}}{I_{\text{ridge, FP8}}} = \frac{2}{590.7} = \mathbf{0.34\%} = \eta_{\text{FP16}}$$
   **系统结论**：权重从 16-bit 降到 8-bit 虽然让解码吞吐翻倍（延迟减半），但因为算力天花板也同步翻倍，**算力利用率占比（0.34%）丝毫未变**；如果想要打满 FP8 的 1,979 TFLOP/s 顶棚，单卡微批次或合批规模必须比 FP16 时再扩大一倍（满足单卡局部复用 $\ge 591$ 字节级算术强度），这解释了为什么低精度硬件反而对批大小、核函数融合与通信隐藏提出了更苛刻的要求。
{% enddetails %}

## 四、持续算力、精度策略与 MFU 损耗分解

纸面峰值算力按精度呈阶梯分布（H100 稠密峰值：FP32 ~67 → TF32 494.5 → BF16/FP16 989 → FP8 E4M3/E5M2 1,979 TFLOP/s → INT8 1,979 TOPS）。混合精度训练通过“FP32 主权重存更新 + BF16/FP16/FP8 跑前反向矩阵乘”实现存储与计算精度解耦。但在集群定容中，必须用实测持续利用率 $\eta_{\text{hw}}$（通常以统一口径的 **MFU** 度量）而非峰值规划工时：

$$\text{Actual GPU-Hours} = \frac{\text{Peak-Estimated GPU-Hours}}{\eta_{\text{hw}}}$$

例如 $\eta_{\text{hw}} = 40\%$ 时，按峰值算出的 1,000 GPU-小时作业实耗 **2,500 GPU-小时**。损失的 60% 主要来自四大根因：
1. **显存停顿**：特定矩阵形状下 Tensor Core 算完当前块而下一块未从 HBM 抵达。
2. **串行依赖与流水线气泡**：层内 Attention → FFN 串行依赖，以及跨卡流水线并行时的填充/排空气泡。
3. **通信暴露与核函数发射开销**：强依赖集合通信阻塞以及微秒级小核函数的宿主机调度开销。
4. **硅片抽奖（Silicon Lottery）**：标称同型号 GPU 在相同 TDP/温度下持续稳态频点存在差异；在同步进程组中，一颗慢 2.5% 的掉队卡会让全组每步慢最多 2.5%，需靠机群遥测识别并迁出强同步池。

## 五、计算节点：带宽断崖、NUMA 拓扑与 175B 显存预算方程

### 5.1 带宽层级与并行策略的物理映射

多卡节点的本质是**共享机箱、但显存私有**的 8 卡算力聚合体。围绕每颗 GPU 的互联带宽按物理边界逐级暴跌：

![基础设施带宽层级同心圆：封装内 HBM3（3.35 TB/s）→ 节点内 NVLink（450 GB/s 单向）→ 跨节点单口 InfiniBand NDR（50 GB/s 单向）→ 存储路径（~7 GB/s），每跨一级带宽锐减 7–9 倍](/assets/images/vol2-02-compute-infrastructure/bandwidth-hierarchy.svg)

以搬运 10 GB 缓冲区的纯带宽下界 $T = D_{\text{vol}} / \text{BW}$ 测算：本地 HBM 需 **3.0 ms**，NVLink 需 **22.2 ms**，跨节点 InfiniBand 骤增至 **200 ms**（与 NVLink 形成 **$9\times$ 断崖**）。结合载荷体积、频次与计算重叠空间，三大并行策略的自然物理落位严格锁死：

- **张量并行（TP）**：层内高频、强同步、几乎不可隐藏。对 175B（$H=12,288$，单微批 1 序列 2,048 Token，FP16）单次 AllReduce 载荷 $M = 2,048 \times 12,288 \times 2\text{ B} \approx 50.3\text{ MB}$。8 卡理想 Ring-AllReduce 单卡通信量为 $\frac{2(N-1)}{N} M = 1.75 \times 50.3 \approx 88\text{ MB}$：
  - 放 **NVLink（450 GB/s 单向）**：单次下界 $88\text{ MB} / 450\text{ GB/s} \approx \mathbf{0.196\text{ ms}}$；96 层前反向共 384 次合计 **75.2 ms**，对照 604 ms 微批计算耗时，有效计算占比达 **88.9%**（单优化器步 96 微批、分摊至 8 级流水线后每阶段 TP 通信约 **0.90 s**）。
  - 错放 **PCIe Gen5（64 GB/s）**：384 次合计暴涨至 **528 ms**，无重叠下通信直接吞噬 **46.7%** 步长！
- **流水线并行（PP）**：阶段边界单微批仅传 50 MB 激活（远小于 350 GB 梯度），频次居中，跨节点相邻机柜即可承载。
- **数据并行（DP）**：虽搬运完整梯度，但每步仅触发一次且可与反向传播高度重叠，适合跨越整个 Pod 织物。

![节点内三种 8 卡拓扑对比：环形（$G$ 条链路、最多 4 跳）、全互联（$G(G-1)/2 = 28$ 条链路、布线爆炸）与 NVSwitch 无阻塞交叉开关（每卡 18 条 NVLink 4.0 接入 4 颗 200 W NVSwitch，任意两卡 1 跳直达、单向 450 GB/s）](/assets/images/vol2-02-compute-infrastructure/node-topology-comparison.svg)

**双织物与 NUMA/PCIe 争用**：除 NVSwitch 外，每台 DGX H100 还内嵌归属两颗 CPU 根复合体的 PCIe Gen5 树（每路挂 4 GPU + 4 ConnectX-7 HCA，单 x16 链路 64 GB/s 单向）。GPUDirect RDMA 虽免除了主机内存拷贝，却仍与数据加载、Checkpoint 落盘争抢 PCIe；跨路访问另一颗 CPU 下的 DDR5 更会穿越 CPU 互连总线触发 NUMA 惩罚。因此必须将 DataLoader 进程、Pinned Buffer、HCA 与目标 GPU 严守同 NUMA 域绑定，并可借助 **BlueField DPU** 卸载占宿主机近 30% 周期的网络/存储/安全“数据中心税”。

![8 卡节点内的双织物与 NUMA 拓扑：NVSwitch 专职卡间通信，而主机内存、存储与 HCA 网卡流量全走归属于两颗 CPU 插槽的 PCIe 树，必须严格执行 NUMA 亲和性绑定](/assets/images/vol2-02-compute-infrastructure/node-pcie-numa.svg)

**异构节点路线资源配置对比**：
- **NVIDIA DGX H100**：800 W 投入 4 颗 NVSwitch，重押层内任意对任意 TP 带宽。
- **Google TPU Pod**：弃中央交换芯片，靠 600 GB/s 单向 ICI 构筑规整 3D 网格，换取低交换成本与编译器可控性。
- **AMD MI300X**：单卡 192 GB HBM（5.3 TB/s），8 卡节点聚合 **1,536 GB HBM**，重押显存容量延缓卸载。
- **Intel Gaudi 2/3**：片上集成 RDMA 以太网口（Gaudi 2 集成 $24 \times 100\text{ GbE} = 300\text{ GB/s}$ 单向 RoCE；Gaudi 3 配 128 GB HBM），重押统一以太网组网成本。

### 5.2 175B 训练显存预算方程与 3D 并行定容

标准混合精度 Adam 训练下，持久状态每参数严格消耗 **$16\text{ 字节}$**（2B FP16 权重 + 2B FP16 梯度 + 4B FP32 主权重 + 4B Adam $m$ + 4B Adam $v$），对 $P = 175\text{B}$ 模型：

$$M_{\text{persistent}} = 16 \times 175 \times 10^9\text{ B} = \mathbf{2.80\text{ TB}}, \qquad M_{\text{total}} = M_{\text{persistent}} + M_{\text{act}} \approx \mathbf{2.9\text{--}3.2\text{ TB}}$$

对照 8 卡 DGX H100（$640\text{ GB}$ 聚合 HBM + $2\text{ TB}$ DDR5）：
- **仅单节点 TP=8**：无 ZeRO 时单卡需 $375\text{ GB}$；即便把全部 FP32 主权重与优化器（$12P/8 = 262.5\text{ GB}$）卸载到主机 DDR5，每卡仍留存 **113 GB**（FP16 权重与梯度切片 + 激活 + 工作区），仍突破 80 GB 红线！且此时 $\text{TP} \times \text{DP} = 8 \Rightarrow \text{DP}=1$，单节点内根本没有多余副本供 ZeRO 切分。
- **跨节点 TP=8 $\times$ PP=8（64 卡单副本）**：持久状态均摊至 $2,800\text{ GB} / 64 = \mathbf{43.8\text{ GB/卡}}$，在单卡 80 GB（十进制 85.9 GB）中稳留 ~42 GB 给激活与通信缓冲。这也定量证明 **PP=8 是最浅可行 2 的幂次深度**（若 PP=4，持久状态达 87.5 GB/卡直接 OOM）。再叠加 **DP=16** 即构成 1,024 卡参考集群；若长上下文激活仍溢出，可继续跨 16 路 DP 开启 ZeRO 优化器分片（将单卡持久态压至 ~13 GB）并叠加激活检查点与分层卸载（GPU HBM3 3.35 TB/s → DDR5 64 GB/s PCIe → NVMe ~7 GB/s）。

## 六、机柜物理极限：供电瞬态动力学、液冷热力学与故障爆炸半径

### 6.1 五级供电损耗与 PDN 瞬态电压跌落方程

电能从电网中压端降压至不足 1 V 的 GPU 核心轨，跨越五级变换复利损耗约五分之一——**向裸片净交付 1 MW，未计制冷前上游即需输入约 1.3 MW**（核算 PUE 时须明晰 IT 边界，严防重复计入设施配电损耗）。

![五级供电链路损耗示意图：从电网中压到亚伏级 GPU 核心轨，每级变换转化为废热，复利损失约 20%，其中机柜 PDU 到板上 VRM 的大电流配电为关键挑战](/assets/images/vol2-02-compute-infrastructure/power-path.svg)

高密度 100 kW 机柜正由单箱 AC 电源转向**机柜级 48V DC 集中电源框 + 背板母排**以腾出液冷与高速布线空间。而强同步训练最凶险的电气威胁在于集合通信屏障放行时的微秒级同步电流阶跃：

$$\Delta V = L_{\text{parasitic}} \frac{di}{dt}$$

- **单卡微秒 vs 百纳秒悬殊对照**：H100 在 $0.8\text{ V}$ 核心轨从 $400\text{ W}$ 跃升至 $700\text{ W}$，$\Delta I = 300 / 0.8 = \mathbf{375\text{ A}}$。对 $L_{\text{parasitic}} = 50\text{ pH}$ 的主板 VRM 回路：
  - 若封装去耦电容吃下高频前沿，主板回路在 $\Delta t = 1\ \mu\text{s}$ 消化：$\Delta V = 50 \times 10^{-12} \times \frac{375}{10^{-6}} \approx \mathbf{19\text{ mV}}$（占 0.8 V 轨 **2.3%**，安全）。
  - 若陡沿未经吸收在 $\Delta t = 100\text{ ns}$ 砸穿主板回路：$\Delta V \approx \mathbf{190\text{ mV}}$（占 0.8 V 轨 **23.8%**，远超 5% 容差，瞬间触发时序崩溃或硬件复位）。
- **四级去耦防线**：片上电容（亚纳秒）→ 封装/中介层电容（纳秒）→ 主板大电容与 VRM 环路（微秒）→ 机房 UPS 与电网储能（毫秒至秒）。
- **集群级功率斜坡**：1,024 卡若在 $100\ \mu\text{s}$ 内同步跃升 300 W/卡，聚合步进 **307 kW**，等效爬坡斜率高达 **3.07 GW/s**，上游配电与电源平滑策略必须独立验证。

### 6.2 传热方程与风冷/液冷的物理分界

H100 在仅 $814\text{ mm}^2$ 裸片上耗散 700 W，热通量高达 **86 W/cm²**（电炉灶高火 10 W/cm² 的 $8.6\times$）。持续冷热循环还会诱发导热硅脂/相变材料（TIM）泵出老化，制造只降频不报错的**灰度故障**。一旦冷却跟不上产热，芯片即撞上热降频拐点：

![芯片热降频拐点：散热不足导致温度迅速耗尽热余量，触及保护阈值后硬件强制降频牺牲算力以保硅片安全](/assets/images/vol2-02-compute-infrastructure/compute_infrastructure_thermal_throttle_knee.svg)

流体热移除速率严格服从质量流量方程：

$$P_{\text{thermal}} = \dot{m} \times c_p \times \Delta T$$

- **风冷极限推演**：空气 $c_p = 1,005\text{ J/kg/K}$、密度 $\rho = 1.2\text{ kg/m}^3$、导热系数仅 $0.026\text{ W/m/K}$。欲以 $\Delta T = 15\text{ K}$ 带走 100 kW 机柜热量，需质量流量 $\dot{m} = \frac{100,000}{1,005 \times 15} \approx 6.6\text{ kg/s}$，折合风量 **$5.5\text{ m}^3/\text{s}$（约 11,713 CFM）**，高风阻下的风扇寄生能耗彻底不可接受。
- **水冷压倒性优势**：水 $c_p = 4,180\text{ J/kg/K}$（$4.16\times$ 空气）、导热系数 $0.6\text{ W/m/K}$（$23\times$ 空气）、密度超空气 $800\times$。单颗 700 W GPU（$\Delta T = 15\text{ K}$）仅需 **~0.01 L/s** 细流；120 kW GB200 NVL72 机柜（$\Delta T = 10\text{ K}$）所需总流量仅约 **170 L/min**。
- **工程路线对比**：**冷板式直触液冷**借 CDU 双环路隔离（维护去离子水/缓蚀剂防电偶腐蚀与生物膜，配合防滴快拆接头），支持较高供水温度与极低设施 PUE（如 1.06 级别），但 DIMM/VRM 仍需辅助风冷；**单/两相浸没式液冷**彻底取消机箱风扇，却受制于高昂介电流体成本（20–50 美元/升，单槽 1–5 万美元）与严苛的湿态运维及材料溶胀兼容性认证。

![风冷与冷板式直接芯片液冷热传导路径对比：冷板直接将高热通量芯片热量耦合至高体积热容冷却液，再由 CDU 移交设施排热环路](/assets/images/vol2-02-compute-infrastructure/cooling-comparison.svg)

![机柜散热路线分界：33.5 kW 四节点 DGX H100 机柜仍可采用工程化风冷，100 kW 级超高密度机柜必须部署液冷](/assets/images/vol2-02-compute-infrastructure/vol2_compute_infrastructure_margin_002.svg)

### 6.3 机柜布线、轨优化与冷却故障爆炸半径

- **物理装机约束**：4 台 8U DGX H100 占去 42U 中 32U，超 40 根高速线缆必须同时满足风道净空、光纤最小弯曲半径（外径 $10\text{--}15\times$）与铜缆防电磁串扰；**交付老化烤机（Commissioning & Burn-in）**绝不可压缩。网络侧采用**轨优化（Rail-Optimized）**将同号 GPU 接入同一专属叶交换机，令跨节点同号卡 AllReduce 一跳直达。
- **强同步故障爆炸半径**：一台 DGX H100 机柜资产约 140 万美元。在 10,000 卡强同步训练中，若服务 256 卡的单台 CDU 水泵故障维修 4 小时（按 2 美元/GPU-小时计）：局部直接算力损失仅 $256 \times 4 \times 2 = \mathbf{2,048\text{ 美元}}$，但非弹性停摆令其余 9,744 卡集体空转，损失暴涨近 40 倍至 **80,000 美元**，叠加上 30–60 分钟 Checkpoint 回滚，总损达 **90,000–100,000 美元**。这正是 CDU N+1 冗余与跨物理防火/配电域异地 Checkpoint（如 2021 年 OVHcloud 斯特拉斯堡大火教训）的定量经济依据，也解释了为何众多 AI 训练集群采用 **“Tier III 并发可维护机房 + 激进软件容错”** 来代替高成本 Tier IV 土建。

![单台 CDU 液冷故障在强同步万卡集群中的爆炸半径放大效应：256 卡局部停机拖垮全群 10,000 卡并引发 Checkpoint 回滚，算力损失瞬间逼近 10 万美元](/assets/images/vol2-02-compute-infrastructure/compute_infrastructure_cooling_failure_blast.svg)

{% details 自测推导 2：现有风冷机房部署 256 颗 H100 的供电与制冷瓶颈诊断 %}
**题目条件**：拟部署 256 颗 H100（32 台 8 卡节点，每节点含原有参考模型分摊制冷约 8.4 kW，节点纯 IT + 电源转换负荷约 7.7 kW）。现有风冷机房可用设施总电力 $P_{\text{fac, max}} = 250\text{ kW}$，机房实测 $\text{PUE} = 1.5$，制冷站最大可移除 IT 热量 $Q_{\text{cool, max}} = 200\text{ kW}$。

**逐步推导**：
1. **避免重复计入制冷开销（PUE 边界校核）**：
   - 若错误地用含制冷分摊的 8.4 kW 直接乘以 PUE 1.5：$32 \times 8.4 \times 1.5 = 403.2\text{ kW}$，该值重复计入了两次制冷开销，属于高估上界。
   - 正确口径应取节点纯 IT 负荷 $7.7\text{ kW}$：总 IT 热负荷为 $P_{\text{IT}} = 32 \times 7.7 = \mathbf{246.4\text{ kW}}$；乘以该机房 $\text{PUE} = 1.5$，所需设施总电力为 $P_{\text{fac}} = 246.4 \times 1.5 = \mathbf{369.6\text{ kW}}$。
2. **双红线瓶颈判定**：
   - **按供电上限反推可装 IT 负荷**：$P_{\text{IT, power-cap}} = 250 / 1.5 = \mathbf{166.7\text{ kW}}$（最多仅够装 $\lfloor 166.7 / 7.7 \rfloor = \mathbf{21\text{ 台节点（168 卡）}}$）。
   - **按制冷上限反推**：$Q_{\text{cool, max}} = \mathbf{200\text{ kW}}$（最多够装 $\lfloor 200 / 7.7 \rfloor = \mathbf{25\text{ 台节点（200 卡）}}$）。
   - **结论**：**供电容量（166.7 kW IT 上限）先于制冷容量（200 kW）成为第一道死锁瓶颈**；但即便单改供电，246.4 kW 的满配 IT 负荷也会撞穿 200 kW 的制冷天花板——两道防线均不达标！
3. **可行改造路径**：要么同时扩容配电（至 $\ge 370\text{ kW}$）与制冷（至 $\ge 250\text{ kW}$ IT 排热），要么通过升级为液冷/高效率风冷将 PUE 从 1.5 压低并同步扩充排热，或对 GPU 实施严格软件功耗封顶（Power Capping）并削减部署规模。
{% enddetails %}

## 七、Pod 与仓库级计算机：机群定律、端到端耗时与选型矩阵

### 7.1 机群定律与 8,192 卡 Pod 耗时推导

将 175B 模型（$P = 175\text{B}$，$D = 300\text{B}$ Token）部署到 1,024 节点（8,192 颗 H100、256 机柜、8.6 MW 机柜功耗、净节点重 $>133$ 吨）的超级 Pod 上，结合**机群定律（Fleet Law）**：

$$T_{\text{step}}(N) = \frac{T_{\text{compute}}}{N} + T_{\text{comm}}(N) + T_{\text{sync}}(N) - T_{\text{overlap}}(N)$$

1. **总浮点运算量**：$C = 6PD = 6 \times 175 \times 10^9 \times 300 \times 10^9 = \mathbf{3.15 \times 10^{23}\text{ FLOPs}}$。
2. **本地持续算力（45% 本地效率）**：$8,192 \times 989\text{ TFLOP/s} \times 0.45 \approx \mathbf{3.65\text{ EFLOP/s}}$。
3. **纯计算基线（$T_{\text{compute}}/N$）**：$\frac{3.15 \times 10^{23}}{3.65 \times 10^{18} \times 3600} \approx \mathbf{24.0\text{ 小时}}$（对比 1,024 卡参考集群为 ~8 天，单台 8 卡节点为 ~2.8 年）。
4. **场景级分布式与运维连乘损耗链**：
   $$T_{\text{wall}} = 24.0\text{ h} \div \underbrace{0.57}_{\text{8192卡扩展效率}} \times \underbrace{1.03}_{\text{Checkpoint 3\%}} \times \underbrace{1.10}_{\text{故障重启 10\%}} \times \underbrace{1.05}_{\text{维护窗口 5\%}} \approx \mathbf{50.1\text{ 小时（2.1 天）}}$$
   可见从 1,024 卡（扩展效率 0.83）扩至 8,192 卡（扩展效率 0.57），硬件暴增 **$8\times$**，实际提速却仅 **$\frac{8 \times 0.57}{0.83} \approx 5.5\times$**，高达 **43%** 的本地算力被通信与流水线气泡吞噬。

### 7.2 万卡 WSC 视角下的三类 Pod 与在线推理规模核算

在 10,000 卡 H100 WSC 尺度（9.89 EFLOP/s FP16、单卡 50 GB/s 注入 → 500 TB/s 聚合注入、250 TB/s 无阻塞对分带宽；若核心层 4:1 收敛则跨割集跌至 62.5 TB/s），全群 GPU 平均故障间隔塌缩至 **~5 小时**（25K 卡仅 **~2 小时**）。Pod 架构随之按主导负载分化为三大流派：
- **NVIDIA SuperPOD（InfiniBand 胖树）**：全对等任意互联，主攻多样化前沿研究与灵活切分。
- **Google TPU Pod（3D 环面 ICI + OCS）**：直连近邻网格与光重构，主攻规整超大 LLM 数据流。
- **推荐系统 Pod（原型 B，RoCE 轨优化 + 大主机 DRAM）**：将 $>10\text{ TB}$ 稀疏嵌入表放在廉价主机 DDR（3–5 美元/GB），稠密层放在高价 GPU HBM（10–15 美元/GB），精准化解容量墙。

**推理服务规模的“餐巾纸算账”**：
- 175B FP16 模型在单台 8 卡 H100 上跑 TP=8 推理副本，单步解码纯权重流式下界：$T_{\text{step}} = \frac{350\text{ GB}}{8 \times 3.35\text{ TB/s}} \approx \mathbf{13.1\text{ ms}}$。
- 合批 $B = 32$ 时，单副本理论峰值产出：$\frac{32}{0.0131\text{ s}} \approx \mathbf{2,450\text{ Token/s}}$。
- 承接 $1,000\text{ req/s} \times 250\text{ output tokens/req} = 250,000\text{ Token/s}$ 的线上服务，纯理论下界至少需 $\lceil 250,000 / 2,450 \rceil = \mathbf{103\text{ 副本} = 824\text{ 颗 H100}}$——未计 KV Cache、Prefill 与洪峰冗余就已逼平 1,024 卡训练集群！且低批解码（带宽受限）与大微批训练（算力受限）诉求相反，用老一代 A100（400 W TDP、高带宽/美元）承接独立推理池、用最新 H100/B200 承接强同步训练池的**异构分池策略**往往具备显著 TCO 优势。

## 八、移动物理墙的新兴技术与十条工程避坑铁律

基础设施折旧长达 15–20 年，审视新技术的唯一铁律是看清**“移开了哪道旧墙，又立刻竖起了哪道新墙”**：

| **新兴技术** | **移开的旧墙** | **新浮现的物理墙** | **机群规划定位** |
|:---|:---|:---|:---|
| **CXL 内存池化** | 单机 HBM/DRAM 容量刚性天花板 | **PCIe 带宽墙**：64 GB/s vs HBM3 3.35 TB/s（**$52\times$ 落差**） | 仅作优化器/嵌入表冷态容量池，绝不替代 HBM |
| **晶圆级引擎（WSE）** | 跨封装/跨主板片外通信墙 | **片上 SRAM 容量（44 GB）与外部权重流式注入墙（MemoryX 1.2 TB/s）** | 仅当单层计算足以隐藏权重流式传输时奏效 |
| **光电路交换（OCS）** | 电交换机 O-E-O 功耗墙与静态拓扑墙 | **MEMS 微镜毫秒级重构延迟墙** | 仅用于作业级静态拓扑编排与故障隔离，非逐包路由 |
| **2.5D/3D 先进封装（CoWoS/SoIC）** | 单裸片光刻视场上限（$858\text{ mm}^2$） | **封装良率连乘衰减与极高热通量/液冷密度墙** | 将面积问题转化为机柜液冷与供电设计压力 |

![HBM 与 CXL 带宽落差：HBM3 带宽高达 CXL（PCIe Gen5 x16）的 52 倍，决定了 CXL 只能作为冷态容量池而不能承担活跃计算访存](/assets/images/vol2-02-compute-infrastructure/compute_infrastructure_cxl_bandwidth_gap.svg)

{% details 自测推导 3：跨代 GPU 采购与网络升级 ROI 速算 %}
**场景 A（跨代 GPU-小时等价性）**：某算力受限训练任务（假设持续 MFU 相同且不触发通信/显存瓶颈）在 V100（125 TFLOP/s FP16）上需 10,000 GPU-小时。换用 H100（989 TFLOP/s FP16）理论仅需多少 GPU-小时？若云端 H100 租金是 V100 的 5 倍，哪款更省钱？

- **推导**：稠密 FP16 算力比为 $989 / 125 \approx \mathbf{7.91\times}$。等效 H100 工时为 $10,000 / 7.91 \approx \mathbf{1,264\text{ GPU-小时}}$。在租金为 $5\times$ 时，总费用降至 V100 的 $5 / 7.91 \approx \mathbf{63\%}$，不仅省钱 37%，还缩短近 8 倍工期！但若该负载是 Batch-1 解码（算术强度 1 FLOP/byte），则须改按显存带宽比（$3.35 / 0.90 = 3.72\times$）核算——此时租金 $5\times$ 的 H100 反而**更贵**！

**场景 B（非瓶颈网络升级的阿姆达尔陷阱）**：某无重叠训练步计算占 20 秒、跨节点通信占 2 秒。斥巨资将 200 Gb/s 网络翻倍升级至 400 Gb/s，端到端提速多少？

- **推导**：原步长 $T_0 = 20 + 2 = 22\text{ s}$；网络翻倍后通信缩至 $1\text{ s}$，新步长 $T_1 = 20 + 1 = 21\text{ s}$。端到端提速仅为 $\frac{22 - 21}{22} = \mathbf{4.55\%}$！在投入巨额网络升级前，必须先用 Profiler 与 Fleet Law 验证暴露通信占比是否真正构成主导瓶颈。
{% enddetails %}

<div class="callout" markdown="1">
**AI Infra 架构师十条避坑自检清单**

1. **拒绝对卡数线性外推**：8,192 卡比 1,024 卡贵 8 倍但可能仅快 5.5 倍，扩容前必测暴露通信与气泡占比。
2. **拒绝用峰值 FLOP/s 定工期**：训练按实测持续 MFU（典型 30%–50%）折算，解码按显存带宽下界核算。
3. **设施先行于购卡**：变电站、PDU 与液冷站改造周期以月/年计，绝不可卡到了机房装不下。
4. **先查算术强度再买新卡**：低批解码盯紧“每美元带宽（GB/s/美元）”，而非跨精度吹捧的 FP8 算力峰值。
5. **严禁混算跨代 GPU-小时**：以“单次达标训练总成本”或“单位有效吞吐成本”统一口径。
6. **网络升级先看关键路径占比**：通信仅占步长 9% 时，带宽翻倍整步提速不足 5%。
7. **制冷绝不按平均功耗定容**：强同步计算期全柜齐冲 TDP 满载，按持续热设计目标定制冷、独立校核瞬态压降。
8. **容量与带宽双项独立过关**：装得下但延迟超 SLO 同样不可用，结合量化质量做对齐实测。
9. **全并发压测数据加载流水线**：实时分词、洗牌与共享存储并发可在上线后瞬间饿死万卡。
10. **区分“组内同构”与“全群异构”**：强同步训练组内严守同构均衡，但集群级可分池用老卡跑带宽型推理、新卡跑算力型训练以最优化 TCO。
</div>
