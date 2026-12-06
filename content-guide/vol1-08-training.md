![模型训练系统架构蓝图](/assets/images/vol1-08-training/cover_training_blueprint_labeled.webp)

> **本篇定位（系统架构师精学版）**：本指南面向深度学习系统工程师与 AI 基础设施架构师，围绕单机到多卡训练的物理约束——**训练时间定律、四项显存方程、三取小流水线模型、算术强度屋顶线、数值精度稳定性与单机集合通信理论**——展开完整的定量推导、硬件微架构分析与工程决策矩阵。所有基准数值严格锚定参考平台 **NVIDIA H100**（80 GB 二进制 / 85.9 GB 十进制 HBM3，带宽 $3.35\text{ TB/s}$，FP16/BF16 稠密峰值 $989\text{ TFLOP/s}$，FP32 标量峰值 $67\text{ TFLOP/s}$，TDP $700\text{ W}$）。

## 1. 训练系统全景：成本不对称性与工作负载区间翻转

在系统架构视角下，模型推理与模型训练根本不是同一类硬件负载。推理仅沿计算图执行单向前向传递，激活张量随用随弃；而训练必须在一个严格串行的闭环（**前向 → 损失 → 反向 → 优化器更新**）中遍历数百亿至数万亿 Token，并同步承压于三项物理限制：**算力密度（$3\times$ 单步算力 × 海量步数）**、**显存驻留（静态 $8\times$ 权重倍率 + 深度相关激活）**以及**步间串行依赖（第 $t+1$ 步依赖第 $t$ 步权重写回）**。

最具启发性的系统现象是**工作负载在推理与训练间的区间翻转（Regime Crossing）**：

| 灯塔模型 | 推理原生区间与机理 | 训练目标区间与机理 | 翻转根因 |
| :--- | :--- | :--- | :--- |
| **GPT-2 XL**（1.5B, 48 层, $d=1600$） | **显存带宽受限**：自回归逐 Token 生成退化为 GEMV，每读取全部权重仅做 2 FLOP/参数 | **算力与显存容量受限**：长序列批处理（$B=32, S=1024$）将单权重复用 $32{,}768$ 次，转入 GEMM 算力区，同时激活与优化器状态击穿 80 GB HBM | 序列并行与批处理令算术强度跃升数个数量级，但反向求导强迫留存深层激活 |
| **ResNet-50**（25.6M, $224\times 224$） | **算力受限**：空间卷积核复用率极高，单图前向 8.2 GFLOP | **数据输入受限（Input-Bound）**：H100 算力较 A100 暴增 3 倍（消耗 10,100 图/秒），但 8 卡宿主机每卡仅 14 CPU 核（供给 5,250 图/秒） | 芯片算力增速远超宿主机 CPU 解码与数据增强吞吐增速 |
| **DLRM**（100B–10T 参数） | **显存容量/随机访存受限** | **显存容量受限**：海量稀疏嵌入表直接溢出单卡 HBM，算力远未饱和 | 参数集中在稀疏查表而非稠密矩阵乘 |

<div class="callout" markdown="1">
**架构铁律：先判显存可行性，再判性能瓶颈**

显存容量从未出现在训练时间公式中，却构成一票否决的物理硬边界：放不进 HBM 的配置根本无法产出性能剖析（Profiling）轨迹。因此任何训练系统调优都必须先通过**四项显存方程**验算装机可行性，再进入时间线与核函数级瓶颈定位。
</div>

## 2. 训练时间定律与 $6PD$ 算力/能耗建模

### 2.1 宏观乘积形态与 D·A·M 映射

将 ML 系统铁律特化到训练任务，得到组织整章优化杠杆的核心方程——**训练时间定律**：

$$
T_{\text{train}} = \frac{O}{R_{\text{peak}} \times \eta_{\text{hw}}}, \qquad E_{\text{total}} = \int_0^{T_{\text{train}}} P_{\text{cluster}}(t)\,dt \approx P_{\text{cluster}} \cdot T_{\text{train}}
$$

- **分子 $O$（Data × Algorithm）**：有效模型前向与反向总 FLOPs，**严格排除激活重计算（Rematerialization）**。对于稠密 Transformer，线性投影权重矩阵 $\mathbf{W} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 对单个 Token 执行：
  - 前向 $\mathbf{z} = \mathbf{a}\mathbf{W}$：$1\text{ MAC/参数} = 2\text{ FLOPs/参数}$；
  - 反向激活梯度 $\nabla_{\mathbf{a}}\mathcal{L} = (\nabla_{\mathbf{z}}\mathcal{L})\mathbf{W}^T$：$2\text{ FLOPs/参数}$；
  - 反向权重梯度 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{a}^T(\nabla_{\mathbf{z}}\mathcal{L})$：$2\text{ FLOPs/参数}$。
  三者合计即得稠密训练核心经验法则：$O \approx (2 + 2 + 2) P \cdot D = 6 P D$。
- **分母 $R_{\text{peak}} \times \eta_{\text{hw}}$（Machine）**：$R_{\text{peak}}$ 为选定数值精度下的理论峰值（如 H100 BF16 为 989 TFLOP/s）；$\eta_{\text{hw}}$ 吸收数据等待、显存带宽停滞、核函数启动、通信同步、流水线气泡、激活重计算与检查点故障回滚的全部折损。业界大规模实测表明，扣除重计算后的端到端 $\eta_{\text{hw}}$ 通常落在 **30%–50%**（如 Megatron-Turing NLG 30.2%，PaLM 46.2%）。

### 2.2 精确逐层核算 vs $6PD$ 近似偏差

对单层 GPT-2 XL（$B=32, S=1024, d=1600, N_{\text{heads}}=25, d_{\text{head}}=64$）展开精确矩阵乘统计：

| 算子模块 | 前向 FLOPs 解析式 | GPT-2 XL 单层前向 | 48 层单步（前向+反向 $3\times$） |
| :--- | :--- | :---: | :---: |
| **Q / K / V 线性投影** | $6 B S d^2$ | 503.3 GFLOP | 72.5 TFLOP |
| **注意力得分与加权（$\mathbf{Q}\mathbf{K}^T, \mathbf{A}\mathbf{V}$）** | $4 B S^2 d$ | 214.8 GFLOP | 30.9 TFLOP |
| **注意力输出投影** | $2 B S d^2$ | 167.8 GFLOP | 24.2 TFLOP |
| **两层 FFN（$d \to 4d \to d$）** | $16 B S d^2$ | 1,342.2 GFLOP | 193.3 TFLOP |
| **合计（不含词嵌入）** | $24 B S d^2 + 4 B S^2 d$ | **2,228 GFLOP** | **320.8 TFLOP** |

由此可清晰看到 $6PD$ 近似（对应本步 $6 \times 1.5\times 10^9 \times 32{,}768 \approx 295\text{ TFLOP}$）的误差来源：随着序列长度 $S$ 增长，占比为 $\frac{4 B S^2 d}{24 B S d^2} = \frac{S}{6d}$ 的二次方注意力项将逐渐抬头；当 $S \gg 6d$（超长上下文训练）时，必须改用包含 $4 B S^2 d$ 的精确公式，而不能继续套用 $6PD$。

### 2.3 时间、能耗与 TCO 换算链

在恒定功耗下，任何提升 $\eta_{\text{hw}}$ 的工程手段都同时按比例压缩 **工期、电费、碳排放与云端租用费**：
- **GPT-2 XL（$1.50 \times 10^{21}$ FLOPs，单卡 H100 @ 50% MFU）**：$T_{\text{train}} \approx 35\text{ 天}$（510 万步，0.60 秒/步）；加速器耗电 $0.7\text{ kW} \times 840\text{ h} \approx 590\text{ kWh}$；乘以数据中心 $\text{PUE}=1.12$ 得机房耗电 $661\text{ kWh}$（按 0.12 美元/kWh 合电费 79 美元，碳排放 0.28 吨）；按 4 美元/卡时计租用费 **3,370 美元**。
- **Llama 2 70B（2T Token，1,024 卡 H100 @ 50% MFU）**：耗时 **19.2 天**，租用费约 **189 万美元**。

## 3. 训练显存深度解剖：静态状态、动态激活与微调拓扑

### 3.1 四项显存预算与“16 字节/参数”铁律

完整运行时峰值显存由四项主成分加上框架临时工作区（Workspace）、通信缓冲区与分配器碎片构成：

$$
M_{\text{total}} = M_{\text{weights}} + M_{\text{gradients}} + M_{\text{optimizer}} + M_{\text{activations}} + M_{\text{overhead}}
$$

![Adam 静态显存分布：参数 P 与梯度 G 各占一份，一阶矩 m 与二阶矩 v 再增加两份](/assets/images/vol1-08-training/training_optimizer_memory.svg)

工程师极易混淆混合精度下的显存倍率。核心定量事实是：**标准混合精度 Adam 并没有减少任何一字节的静态显存**，单参数仍严格消耗 **16 字节**：

| 优化器 / 精度方案 | 权重 | 梯度 | 主权重 | 优化器状态 | 静态总计 | 持久化检查点 | 单次更新 HBM 流量（FP32 等效） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 SGD** | 4 B | 4 B | 0 | 0 | **8 B/P** | 4 B/P | 12 B/P（读 $\theta, g$；写 $\theta$） |
| **FP32 Momentum / RMSprop** | 4 B | 4 B | 0 | 4 B | **12 B/P** | 8 B/P | 20 B/P |
| **FP32 Adam / AdamW** | 4 B | 4 B | 0 | 8 B ($m,v$) | **16 B/P** | 12 B/P | 28 B/P（读 4 写 3） |
| **混合精度 FP16/BF16 AdamW** | 2 B | 2 B | 4 B | 8 B ($m,v$) | **16 B/P** | **14 B/P** | 高度带宽受限，需融合核 |

- **为何三处倍率不同？** 静态总计（16 B）相对 FP16 推理权重（2 B）为 **$8\times$**；FP32 权重+双矩（12 B）相对纯 FP32 权重（4 B）为 **$3\times$**；持久化检查点不含每步重算的 2 B 梯度，为 **14 B/参数**（相对 FP16 权重为 $7\times$，GPT-2 XL 约 21 GB，7 GB/s NVMe 写盘约 3 秒）。
- **为何优化器步极其缓慢？** FP32 Adam 每更新 1 个参数需读写 7 个张量（28 B），却只做十余次标量运算，算术强度 $< 1\text{ FLOP/byte}$，全程受制于 HBM 带宽。**融合优化器核函数（Fused AdamW）**与多张量打包更新（`foreach=True` / `fused=True`）将多次内核启动与中间读写压为单遍 HBM 扫描，是必开的生产优化。
- **优化器状态压缩**：Adafactor（二阶矩行列低秩分解）、8-bit Adam（分块量化 $m_t, v_t$）与 GaLore（梯度低秩投影空间维护优化器状态）均直击上述 8 B/参数的矩存储，但评测时必须将投影缓存与收敛步数计入端到端“达到目标质量的时间”。

### 3.2 激活显存拆解与微调反向路径陷阱

在 Transformer 单层中，反向传播所需保存的激活张量按增长阶数分为两类：
1. **线性项 $\mathcal{O}(B S d)$**：Q/K/V/输出投影激活（$4 \times 2 B S d$）、FFN 扩展中间激活（$4d \times 2 B S$）及归一化/GELU 输入。对 GPT-2 XL（$B=32, S=1024$），48 层全部线性项合计约 **85.6 GB**。
2. **二次方项 $\mathcal{O}(B N_{\text{heads}} S^2)$**：标准物化注意力每层保存 FP16 Softmax 概率（2 B）、Dropout 掩码（1 B）与 Dropout 后概率（2 B），共 $5 B N_{\text{heads}} S^2$ 字节——GPT-2 XL 单层即占 **4,194.3 MB**，48 层高达 **201.3 GB**（占总激活 286.9 GB 的 **70.2%**）！

**微调（Fine-Tuning）中的常见架构误区**：对比 Llama 3 8B（$B=4, S=2048$，启用无二次方项注意力）的三种训练范围：

| 训练范围 | 常驻基座权重 | 梯度 + 主权重 + 优化器状态 | 反向路径激活显存 | 单卡 H100（85.9 GB）总计 |
| :--- | :---: | :---: | :---: | :---: |
| **全量微调（Full FT）** | 16 GB（FP16） | 112 GB（全 8B 参数） | 36.5 GB | **164.5 GB（OOM）** |
| **仅训分类头（Head-Only）** | 16 GB（冻结，`no_grad`） | $<0.1\text{ GB}$ | 仅头部边界（极小） | **约 17 GB（轻松装入）** |
| **LoRA（Rank-16 on Q/V）** | 16 GB（冻结） | **0.11 GB**（680 万参数） | **36.5 GB（仍须穿过全主干）** | **52.6 GB（剩余 33 GB 裕量）** |

<div class="callout" markdown="1">
**关键微架构洞察：为什么冻结 99.92% 参数的 LoRA 仍消耗 36.5 GB 激活显存？**

激活显存由**反向传播拓扑路径**而非**可训练参数量**决定。尽管对冻结的线性层权重设置了 `requires_grad=False`（从而无需为计算 $\nabla_{\mathbf{W}}\mathcal{L}$ 保留其线性输入），但因为浅层也挂有 LoRA 适配器，误差梯度必须经由链式法则穿透所有中间的非线性激活、LayerNorm、Attention 与残差分支回传至第 1 层。只要截断主干的梯度图，浅层适配器梯度即归零。若进一步采用 4-bit 存储冻结基座权重（QLoRA），可将 16 GB 基座项再压至约 4 GB，为长上下文激活腾出空间。
</div>

{% details 自测推导 1：精确计算 7B 模型全量训练与 LoRA 的单卡容量边界 %}
**题目**：设一个 7B 参数模型采用标准 FP16/BF16 混合精度 AdamW 训练，在 $B=4, S=2048$ 且使用 FlashAttention 时激活显存为 30 GB。试问：
1. 若采用全量微调，单卡 H100（85.9 GB 十进制）差多少显存？若改用 8 卡节点上的 ZeRO-1、ZeRO-2、ZeRO-3，每卡静态显存分别是多少？
2. 若保留该激活预算，改用 LoRA（可训练参数占 0.1%）在单卡 H100 上微调，静态状态与总显存各是多少？

**解答推导**：
1. 全量微调静态状态 $= 7\times 10^9 \times 16\text{ B} = \mathbf{112\text{ GB}}$，加上 30 GB 激活合计 **142 GB**，超出单卡 85.9 GB 达 **56.1 GB**。
   在 8 卡节点上拆分静态状态（16 B = 2 B 权重 + 2 B 梯度 + 12 B 主权重与双矩）：
   - **ZeRO-1**（仅切分 12 B 优化器/主权重）：每卡 $(2 + 2 + 12/8)\times 7\text{ GB} = 5.5 \times 7 = \mathbf{38.5\text{ GB}}$；
   - **ZeRO-2**（切分梯度 + 优化器共 14 B）：每卡 $(2 + 14/8)\times 7\text{ GB} = 3.75 \times 7 = \mathbf{26.25\text{ GB}}$；
   - **ZeRO-3 / FSDP**（全切分 16 B）：每卡 $(16/8)\times 7\text{ GB} = \mathbf{14.0\text{ GB}}$（加 30 GB 激活仅 44 GB，裕量充裕）。
2. LoRA 可训练参数 $= 7\times 10^6$，其静态状态 $= 7\times 10^6 \times 16\text{ B} \approx 0.112\text{ GB}$；冻结 FP16 基座权重占 $14\text{ GB}$。故总显存 $\approx 14 + 0.11 + 30 = \mathbf{44.1\text{ GB}}$，在单卡 H100 上留有超过 41 GB 工作区裕量。
{% enddetails %}

## 4. 算术强度、屋顶线与交互式性能诊断

现代加速器内部存在悬殊的存储层级悬崖：HBM3 容量大（80 GB）但带宽相对有限（3.35 TB/s），片上 SRAM 极小（30–50 MB）但带宽高达 15–20 TB/s。决定任一内核受限于算力还是显存的核心标尺，是**算术强度 $I = O / D_{\text{vol}}$** 与硬件**平衡拐点（Ridge Point）**的比值：

$$
I_{\text{ridge}} = \frac{R_{\text{peak}}}{\text{BW}_{\text{HBM}}} \xrightarrow{\text{H100 BF16}} \frac{989\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx \mathbf{295.2\text{ FLOP/byte}}
$$

- **逐元素激活（如独立 GELU）**：每元素 1–4 FLOPs / 8 字节（FP32 读+写），$I \approx 0.125\text{--}0.5\text{ FLOP/byte}$ $\ll 295.2$，完全带宽受限 $\implies$ 必须**算子融合**。
- **FP32 Adam 更新**：约 12 FLOPs / 28 字节，$I \approx 0.43\text{ FLOP/byte}$ $\implies$ 必须**融合优化器核**。
- **标准物化注意力得分（$\mathbf{Q}\mathbf{K}^T \to \text{HBM} \to \text{Softmax}$）**：
  $$
  I_{\text{attn\_score}} = \frac{2 S^2 d_{\text{head}}}{4 S^2} = \frac{d_{\text{head}}}{2} \xrightarrow{d_{\text{head}}=64} \mathbf{32\text{ FLOP/byte}} \ll 295.2
  $$
  这解释了为何即便在 H100 上，标准注意力也仅能发挥约 $32 / 295.2 \approx 10.8\%$ 的 Tensor Core 理论上限。

使用下方交互实验室，调整单步计算量 $O$、数据搬运量 $D$ 与加速器参数（默认即 H100 规格），直观验证算子从 Memory-Bound 跨过 295.2 FLOP/byte 拐点进入 Compute-Bound 的临界行为：

<div data-widget="mlsys-iron-law"></div>

## 5. 端到端流水线架构、瓶颈诊断与剖析方法论

### 5.1 三取小流水线模型与跨层级带宽悬崖

![存储层级带宽阶梯：从本地 NVMe 存储到系统 DRAM 再到加速器 HBM 的带宽跃升](/assets/images/vol1-08-training/vol1_training_margin_002.svg)

数据从持久化存储抵达计算核心需穿越 **NVMe（7 GB/s，随机打乱下实效常跌至 $0.7\text{--}3.5\text{ GB/s}$）→ 系统 DRAM（50 GB/s）→ PCIe Gen5 x16（64 GB/s）→ HBM3（3,350 GB/s）**。端到端吞吐服从严格的三段木桶公式（统一为批次/秒）：

$$
R_{\text{training}} = \min\!\left(\min\!\left(\frac{R_{\text{storage}} \cdot F_{\text{access}}}{D_{\text{raw}}^{(\text{batch})}},\; \frac{N_{\text{workers}}}{T_{\text{transform}}}\right),\; \frac{\text{BW}_{\text{host}}}{D_{\text{vol}}^{(\text{batch})}},\; \frac{R_{\text{sustained}}}{O_{\text{batch}}}\right)
$$

在重叠稳态下，输入侧服务间隔由各阶段之**最大值** $\max(T_{\text{fetch}}, T_{\text{process}}, T_{\text{transfer}})$ 决定；多级缓冲消耗的宿主机内存为 $M_{\text{required}} = (N_{\text{prefetch}} + N_{\text{processing}} + N_{\text{transfer}}) \times M_{\text{batch}}$。对于重型图像负载（如 $B=256$ 张 $1024\times 1024$ 图像单批 3.2 GB），`num_workers=4, prefetch_factor=2` 的 8 批次预取窗口会直接吃掉 **25.8 GB** 宿主机内存（若启用 `pin_memory=True`，这 25.8 GB 将变为不可换出的锁页物理内存）。

**双案例诊断对照**：
- **GPT-2 XL（在线单核 BPE 分词）**：NVMe 随机读 0.19 ms，PCIe 传输 0.004 ms，但单核分词高达 **655.4 ms**，反超 GPU 单步 596 ms，串行忙碌率跌至 48%。扩至 8 进程（平均间隔 81.9 ms）+ 锁页 DMA 重叠即可彻底解除。
- **ResNet-50（8 卡 H100 节点）**：H100 消耗 10,100 图/秒，每卡仅分得 14 核（5,250 图/秒），即便完美重叠，忙碌率也锁死在 $5250 / 10100 \approx \mathbf{52\%}$（若串行则跌至 34%）。纯软件预取只能消除串行等待，无法提升供给上限，必须改用 GPU 硬件解码（DALI）或缓存预处理数据。

### 5.2 三类“利用率”指标辨析与自顶向下剖析

![GPU 剖析器时间线中的空闲间隙（Idle Intervals）：色块间空白表示 GPU 流无计算任务，宿主机行用于追踪批次延迟、调度或同步依赖](/assets/images/vol1-08-training/tf_profiler.png)

系统排障中必须严防指标混淆：

| 指标 | 定义式 | 测量层级 | 典型误判陷阱 |
| :--- | :--- | :--- | :--- |
| **设备忙碌率**（`nvidia-smi`） | $\min(1, R_{\text{pipeline}}/R_{\text{accel}})$ | 驱动/OS 采样 | 仅看“有没有核在跑”，显存阻塞或重计算也会显示 100% 忙碌 |
| **模型算力利用率（MFU）** | $O_{\text{model}} / (R_{\text{peak}} \cdot T_{\text{step}})$ | 单步实测 | 不计重计算与填充，受峰值口径与 FLOP 统计口径影响 |
| **端到端硬件效率（$\eta_{\text{hw}}$）** | $O_{\text{total}} / (R_{\text{peak}} \cdot T_{\text{train}})$ | 全周期宏观 | 额外计入验证停顿、检查点写盘与 PaLM 类故障回滚损失 |

**工程分诊工作流**：
1. **OOM 门控**：先验证四项显存方程与运行时峰值，无法运行则直接降显存。
2. **时间线扫查（PyTorch/TF Profiler）**：定位 GPU 流中的空白间隙，追踪宿主机依赖——排查 Python GIL 线程锁死（如 `threading` 致 4.6% 忙碌率）、DataLoader 进程不足或隐式 CPU-GPU 同步（如每步 `.item()`）。
3. **核函数计数器剖析（Nsight Systems / Compute）**：若流上核函数紧密排布但 MFU 低下，对比 HBM 带宽利用率与 Tensor Core 占用率，区分 Memory-Bound（融合、FlashAttention、降位宽）、Wave Quantization（132 SM 尾效应对齐）与 Compute-Bound（低精度 Tensor Core）。

## 6. 单卡核心优化技术的数学机制与耦合权衡

### 6.1 混合精度（FP16 / BF16 / FP8）的数值物理

硬件代际红利高度向低精度张量单元倾斜（V100→B200：FP32 仅 $4.8\times$，16-bit 达 $18\times$，FP4 达 $72\times$）。混合精度在系统层面需同时解两道数值稳定方程：

1. **下溢防线（FP16 动态损失缩放）**：FP16 仅有 5 位指数，最小正规格化数为 $2^{-14} \approx 6.1 \times 10^{-5}$，深层梯度极易下溢刷零。乘以缩放因子 $s_{\text{loss}}$ 后利用 $\nabla_\theta(s_{\text{loss}}\mathcal{L}) = s_{\text{loss}}\nabla_\theta\mathcal{L}$ 抬升梯度，并在反传后反缩放；BF16 保留完整 8 位指数（下界 $\approx 10^{-38}$），天然免疫下溢而免去 `GradScaler`。
2. **算术淹没防线（FP32 主权重）**：FP16 仅 10 位尾数，当权重更新步长 $|\Delta w| = |\eta g| < |w| / 2^{11}$（约 $1/2048$）时，浮点加法会直接将增量舍入归零。因此权重更新与宽归约（Softmax / LayerNorm）必须保留在 FP32 中执行。

### 6.2 FlashAttention：在线 Softmax 与 SRAM 分块 I/O 复杂度

![FlashAttention 以片上 SRAM 分块（Tile）替代在 HBM 中物化完整 S×S 注意力矩阵](/assets/images/vol1-08-training/vol1_training_margin_003.svg)

标准注意力之所以写入 $\mathcal{O}(S^2)$ 字节，是因为常规 Softmax 需两次遍历整行（先求全局 $\max$，再求指数和）。**在线 Softmax** 利用指数函数乘法可分解性，按列块 $j=1,\dots,T_c$ 增量递推：

$$
m_i^{(j)} = \max\!\left(m_i^{(j-1)},\, \text{rowmax}(\mathbf{S}_{ij})\right)
$$

$$
z_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} z_i^{(j-1)} + \text{rowsum}\!\left(e^{\mathbf{S}_{ij} - m_i^{(j)}}\right)
$$

$$
\mathbf{O}_i^{\text{acc},(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \mathbf{O}_i^{\text{acc},(j-1)} + e^{\mathbf{S}_{ij} - m_i^{(j)}} \mathbf{V}_j
$$

设片上 SRAM 容量为 $M$（元素数），查询块 $\mathbf{Q}_i$ 大小约 $B_r \times d$，键值块 $\mathbf{K}_j, \mathbf{V}_j$ 大小约 $B_c \times d$，其中 $B_r, B_c = \Theta(M/d)$。外层循环共 $S/B_r = \Theta(Sd/M)$ 轮，每轮将 $\mathbf{K}, \mathbf{V}$（各 $Sd$ 元素）流式读入片上一次，故总 HBM I/O 复杂度为：

$$
\text{HBM I/O}_{\text{FlashAttention}} = \Theta\!\left(\frac{S^2 d^2}{M}\right) \quad \text{vs.} \quad \text{HBM I/O}_{\text{Standard}} = \Theta\!\left(S d + S^2\right)
$$

当片上 SRAM 足够大（如 H100 上 $M \gg d^2$）时，HBM 访问量远低于标准注意力的二次项，且显存存储从 138.4 MB/头直降至 4.2 MB/头（$S=4096, d_{\text{head}}=64$，缩小 **32.7 倍**），在不改变浮点算术总量的情况下成功跨越屋顶线拐点。

### 6.3 激活检查点 $\sqrt{N_L}$ 解析推导与分段调优

设 $N_L$ 层网络每层激活体积同为 $M_a$，均匀放置 $n$ 个检查点（将网络切为 $n$ 段，每段长 $N_L/n$ 层）。反向传播时的峰值显存等于“持久保留的 $n$ 个段边界”加“当前正在重建的 1 个完整活动段”：

$$
M_{\text{peak}}(n) = n \cdot M_a + \frac{N_L}{n} \cdot M_a
$$

对 $n$ 求导并令其为零：

$$
\frac{d M_{\text{peak}}}{dn} = M_a - \frac{N_L}{n^2} M_a = 0 \implies n^* = \sqrt{N_L}, \qquad M_{\text{peak}}(n^*) = 2\sqrt{N_L}\, M_a
$$

**工程修正（非均质边界）**：在 Transformer 中，段边界张量 $M_{\text{boundary}} = 2 B S d$（仅隐藏态）远小于单层内部完整激活 $M_{\text{layer}}$（含 Q/K/V/FFN/LN 中间态，约 $10\times$ 以上）。此时峰值公式修正为 $M_{\text{peak}}(n) = n M_{\text{boundary}} + \frac{N_L}{n} M_{\text{layer}}$，最优段数变为：

$$
n^* = \sqrt{N_L \cdot \frac{M_{\text{layer}}}{M_{\text{boundary}}}} > \sqrt{N_L}
$$

这正是 GPT-2 XL 演练中 48 层采用 **8 段 × 6 层**（边界仅 0.84 GB + 活动段 10.7 GB = 11.5 GB，较 85.6 GB 压缩 7.4 倍）的数学依据：边界极其便宜，增加段数几乎不花显存却能大幅砍掉活动段峰值，而重算代价仍恒定在约 1 次额外前向（总步算力 $+33\%$）。

### 6.4 综合优化演练复盘（GPT-2 XL on 单卡 H100）

| 演进阶段 | 静态状态 | 激活显存 | 总显存 | 状态判定 | 触发的下一瓶颈 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1. FP32 基线** | 24 GB | 574 GB | **598 GB** | OOM（$7\times$ 溢出） | 显存容量（M 轴） |
| **2. + FP16/BF16 混合精度** | 24 GB | 287 GB | **311 GB** | OOM（$3.9\times$ 溢出） | 二次方注意力激活（M 轴） |
| **3. + FlashAttention** | 24 GB | 85.6 GB | **109.6 GB** | OOM（超 24 GB） | 线性层/FFN 激活（M 轴） |
| **4. + 梯度累积（2×16 微批）** | 24 GB | 42.8 GB | **66.8 GB** | **装入单卡 H100** | 单核分词 655 ms > GPU 596 ms（D 轴） |
| **5. + 8 进程预取 + 锁页 DMA** | 24 GB | 42.8 GB | **66.8 GB** | **稳态满载（35 天）** | 重剖 MFU（算子融合 / 扩多卡） |

> **决策对比**：第 4 步若用 8 段检查点替代梯度累积，总显存可进一步压低至 **35.5 GB** 并维持 32 序列全驻留，但额外 33% 的重算会将单卡工期从 **35 天拉长至约 47 天**。因此工程准则明确：**凡是梯度累积在不显著损伤核函数利用率的前提下即可装入的，优先用累积；仅当单微批次本身仍溢出或必须保大微批次（如 BatchNorm / 强算力饱和需求）时，再动用激活检查点。**

{% details 自测推导 2：对比“梯度累积”与“激活检查点”的工期与电费盈亏点 %}
**题目**：某模型在单卡 H100（700 W TDP，PUE 1.12，电价 0.12 美元/kWh）上，原生 $B=32$ 显存溢出。方案 A 采用 $k=2, B_{\text{micro}}=16$ 梯度累积，因微批次变小导致 MFU 从 50% 轻微降至 47%；方案 B 采用全段激活检查点保持 $B=32$ 驻留，算子硬件执行速率保持 50% 峰值，但重计算使单步总 FLOPs 从 $3\times$ 前向增至 $4\times$ 前向。若总有效计算量 $O = 1.50 \times 10^{21}\text{ FLOPs}$，哪种方案工期更短、省多少电？

**解答推导**：
1. **方案 A（梯度累积）**：有效算力 $R_A = 989 \times 0.47 = 464.8\text{ TFLOP/s}$，训练时长：
   $$T_A = \frac{1.50 \times 10^{21}}{464.8 \times 10^{12}} \approx 3.227 \times 10^6\text{ s} \approx \mathbf{37.35\text{ 天}}$$
2. **方案 B（激活检查点）**：硬件执行速率虽为 $989 \times 0.50 = 494.5\text{ TFLOP/s}$，但其中 $1/4$ 用于重计算，有效模型算力仅 $R_B = 494.5 \times \frac{3}{4} = 370.9\text{ TFLOP/s}$（等效 MFU 为 37.5%），训练时长：
   $$T_B = \frac{1.50 \times 10^{21}}{370.9 \times 10^{12}} \approx 4.044 \times 10^6\text{ s} \approx \mathbf{46.81\text{ 天}}$$
3. **结论**：方案 A 快 **9.46 天（约 227 小时）**，少消耗机房电能 $0.7 \times 1.12 \times 227 \approx \mathbf{178\text{ kWh}}$。只有当小微批次导致 MFU 跌破 $50\% \times 3/4 = 37.5\%$ 时，激活检查点才会反超梯度累积。
{% enddetails %}

## 7. 扩展训练系统：单机通信模型、ZeRO 切分与物理边界

![单卡 H100 容量边界对比：两个 16 序列微批次可装入单卡，未启用检查点的 32 序列批次与 70B 模型则超出单卡显存](/assets/images/vol1-08-training/vol1_training_margin_004.svg)

当单卡优化已尽、工期（如 35 天缩至 4.4 天）或显存（如 70B 模型 140 GB FP16 权重）触碰刚性下界时，系统进入多卡扩展。扩展的核心矛盾是 **Amdahl 通信税**与**统计临界批大小上限**。

### 7.1 Ring AllReduce 带宽解析模型与强/弱扩展差异

在 $N_{\text{GPU}}$ 卡数据并行中，**Ring AllReduce** 将数据量 $D_{\text{vol}}$ 切为 $N_{\text{GPU}}$ 块，经 $(N_{\text{GPU}}-1)$ 轮 **Reduce-Scatter** 与 $(N_{\text{GPU}}-1)$ 轮 **All-Gather** 完成全局求和同步。计入每跳延迟 $\alpha$ 与单向带宽 $\text{BW}$，$\alpha$-$\beta$ 通信时间为：

$$
T_{\text{comm}} = 2(N_{\text{GPU}} - 1)\alpha + \frac{2(N_{\text{GPU}} - 1)}{N_{\text{GPU}}} \cdot \frac{D_{\text{vol}}}{\text{BW}}
$$

在单机 8 卡 H100（NVLink 单向有效带宽 $450\text{ GB/s}$，大梯度下延迟项 $\alpha$ 可忽略）上训练 GPT-2 XL（FP16 梯度 $D_{\text{vol}}=3\text{ GB}$）：单卡净发送量 $\frac{2\times 7}{8}\times 3 = \mathbf{5.25\text{ GB}}$，$T_{\text{comm}} \approx \mathbf{11.7\text{ ms}}$。这直接揭示了**弱扩展（Weak Scaling）**与**强扩展（Strong Scaling）**的截然不同命运：
- **弱扩展（每卡维持 $B=32$，全局扩至 $B=256$）**：单卡计算 596 ms，未重叠通信占比仅 $11.7 / 596 \approx \mathbf{2.0\%}$，梯度分桶反向重叠即可近乎完全隐藏；但受限于算法**临界批大小**（越过临界点后样本效率坍塌）。
- **强扩展（固定全局 $B=32$，每卡仅分 4 序列）**：单卡计算骤降至 75 ms，而梯度体积 $D_{\text{vol}}$ 纹丝不动，未重叠通信占比飙升至 $11.7 / (75 + 11.7) \approx \mathbf{13.5\%}$（且小微批次进一步拉低 Tensor Core 利用率）。

### 7.2 单节点四大并行范式工程对比矩阵

| 并行策略 | 切分维度 | 单卡静态显存（混合精度 Adam，$P$ 参数） | 每步通信模式与总流量（每卡） | 主要效率损耗与拓扑约束 |
| :--- | :--- | :---: | :--- | :--- |
| **DDP（标准数据并行）** | 数据批次 $B$ | $16P$（完全冗余） | 1 次 AllReduce（$2\Psi$，梯度分桶重叠） | 显存无扩展性；受全局临界批大小限制 |
| **ZeRO-1 / ZeRO-2** | 批次 + 优化器（+梯度） | $4P + \frac{12P}{N}$ / $2P + \frac{14P}{N}$ | Reduce-Scatter + All-Gather（**仍为 $2\Psi$**） | **零额外通信量**即大幅降静态显存，单机首选 |
| **ZeRO-3 / FSDP** | 批次 + 全状态（含权重） | $\dfrac{16P}{N}$ | 前向 AG + 反向 AG + RS（**$3\Psi$，$1.5\times$ 流量**） | 可预取层权重隐藏部分 AG，但细粒度层切分易受小包延迟影响 |
| **流水线并行（PP）** | 网络层深度 $N_L$ | $\approx \dfrac{16P}{p}$ | 阶段边界点对点传激活与梯度（通信量极小） | 存在**流水线气泡** $\dfrac{p-1}{p-1+m}$（$m$ 为微批数），须大 $m$ 摊薄 |
| **张量并行（TP）** | 单层矩阵维度 $d$ | $\approx \dfrac{16P}{t}$ | **每层前向/反向各 2 次 AllReduce**（高频率） | 延迟与带宽极敏感，**严格锁定单机 NVLink 内部** |

> 注：表中 $\Psi = 2P$ 表示单份 FP16 模型参数/梯度的字节数。

### 7.3 跨节点边界与能源/故障铁律

一旦任务越过单台 8 卡节点进入多机集群，三大物理规律将全面改写架构设计：
1. **带宽悬崖（Scale-Up vs Scale-Out）**：节点间以太网/InfiniBand 带宽比节点内 NVLink 低 1 至 2 个数量级，迫使架构师采用**层级拓扑映射**——将通信最密集的 TP 留在节点内，将通信较稀疏的 DP/ZeRO 与点对点 PP 放到节点间。
2. **故障常态化与检查点 Goodput 权衡**：如 6,144 颗 TPU v4 上的 PaLM 损失尖峰与千卡硬件故障所示，回滚丢失的计算直接折损 $\eta_{\text{hw}}$。检查点频率必须在写盘停顿（$D_{\text{ckpt}}/\text{BW}_{\text{storage}}$）与故障回滚重算之间求最优平衡。
3. **扩展损耗即能耗浪费**：理想线性扩展保持总耗电量恒定；任何并行效率折损都意味着大量 GPU 在高功耗下空等同步。如 1,024 卡 H100 训练 7B 模型 1T Token（17,100 kWh）的测算所示，将 $\eta_{\text{hw}}$ 翻倍可直接省电 **8,550 kWh** 并减排 **3.7 吨**碳排放。

{% details 自测推导 3：跨节点扩展的通信墙与 Amdahl 加速比天花板 %}
**题目**：某 15 亿参数模型（FP16 梯度 $D_{\text{vol}} = 3\text{ GB}$）在每卡固定局部计算耗时 $T_{\text{comp}} = 100\text{ ms}$ 的条件下进行标准数据并行（假设不做通信重叠，忽略延迟 $\alpha$）：
1. 在单台 8 卡 H100 节点内（NVLink 有效单向带宽 $450\text{ GB/s}$），计算 Ring AllReduce 耗时与单步扩展效率；
2. 若跨节点扩展至 64 卡，节点间网络每卡有效单向带宽骤降至 $25\text{ GB/s}$（200 Gbps），此时 Ring AllReduce 耗时与扩展效率变为多少？
3. 若单步内存在固定 10% 无法并行且无法重叠的同步开销，按 Amdahl 定律，投入 8 卡、64 卡与无限多卡的理论加速比分别是多少？

**解答推导**：
1. **8 卡节点内**：
   $$T_{\text{comm},8} = \frac{2\times 7}{8} \times \frac{3\text{ GB}}{450\text{ GB/s}} = \frac{5.25}{450} \approx \mathbf{11.7\text{ ms}}$$
   扩展效率 $= \frac{100}{100 + 11.7} \approx \mathbf{89.5\%}$。
2. **64 卡跨节点（25 GB/s）**：
   $$T_{\text{comm},64} = \frac{2\times 63}{64} \times \frac{3\text{ GB}}{25\text{ GB/s}} = \frac{5.906}{25} \approx \mathbf{236.3\text{ ms}}$$
   此时通信时间已超过计算时间的 2.3 倍，扩展效率暴跌至 $\frac{100}{100 + 236.3} \approx \mathbf{29.7\%}$！工程上必须通过增大局部微批次或梯度累积拉高 $T_{\text{comp}}$、并启用反向分桶重叠，才能跨机扩展。
3. **Amdahl 天花板（$f_{\text{serial}} = 0.10$）**：$S(N) = \frac{1}{0.10 + 0.90/N}$：
   - $N=8$：$S(8) = 1 / (0.10 + 0.1125) \approx \mathbf{4.71\times}$；
   - $N=64$：$S(64) = 1 / (0.10 + 0.01406) \approx \mathbf{8.77\times}$；
   - $N \to \infty$：$S(\infty) = 1 / 0.10 = \mathbf{10.0\times}$。可见超过 64 卡后边际收益已高度枯竭。
{% enddetails %}

## 8. 工程落地总检清单：避坑指南与核心公式速查

<div class="callout" markdown="1">
**系统架构师上线前五项必查（反模式清零）**

1. **绝不凭权重算显存**：永远从 $16P$ 静态状态 + 线性/二次方激活 + 运行时工作区核算；遇到 OOM 先排查注意力是否走了 FlashAttention 路径（布局连续 + 16-bit）。
2. **绝不拿 `nvidia-smi` 当 MFU**：先查输入流水线是否因 GIL 线程锁死、CPU 核卡比不足或磁盘随机读造成空洞，再用 Nsight 验证核函数算术强度与 SM 波次量化。
3. **绝不盲目开启激活检查点**：优先以梯度累积装入目标批次，核算累积导致的 MFU 损失是否小于检查点必然带来的 25% 有效算力折损（$3/4$）。
4. **绝不忽略梯度累积与微调的语义细节**：检查损失是否除以累积步数 $k$；检查 BatchNorm / 调度器步数基准；验证 LoRA 与混合精度下的收敛质量（Time to Target Quality）。
5. **绝不早于物理下界跨出单卡/单节点**：单机优先吃尽混合精度 + FlashAttention + ZeRO-1/2 + 梯度分桶重叠；跨节点必须严格匹配 TP（节点内）/ DP·PP（节点间）拓扑，并部署可完整恢复权重、优化器、调度器、Scaler、RNG 与数据游标的持久化检查点。
</div>

| 物理量 / 机制 | 工程速查公式 | 关键物理含义 |
| :--- | :--- | :--- |
| **训练时间与能耗** | $T_{\text{train}} = \dfrac{6PD}{R_{\text{peak}}\eta_{\text{hw}}},\quad E = P_{\text{cluster}} T_{\text{train}}$ | $\eta_{\text{hw}}$ 翻倍同步腰斩工期、电费、租用费与碳排放 |
| **四项显存方程** | $M_{\text{total}} = M_w + M_g + M_{\text{opt}} + M_{\text{act}}$ | 混合精度 Adam 静态恒为 $16P$，检查点落盘 $14P$ |
| **H100 屋顶线拐点** | $I_{\text{ridge}} = R_{\text{peak}}/\text{BW} = 295.2\text{ FLOP/B}$ | 物化注意力 $d_{\text{head}}/2 = 32\text{ FLOP/B}$ 严重带宽受限 |
| **三取小流水线** | $R_{\text{train}} = \min\!\left(R_{\text{prep}}, \frac{\text{BW}_{\text{host}}}{D_{\text{batch}}}, \frac{R_{\text{sust}}}{O_{\text{batch}}}\right)$ | ResNet-50 在 H100 因核卡比跌落为数据受限 |
| **最优检查点段数** | $n^* = \sqrt{N_L \cdot (M_{\text{layer}}/M_{\text{boundary}})}$ | 换取 $\mathcal{O}(\sqrt{N_L})$ 激活显存，代价 $+33\%$ 算术量 |
| **Ring AllReduce** | $T_{\text{comm}} \approx 2(N-1)\alpha + \dfrac{2(N-1)}{N}\dfrac{D_{\text{vol}}}{\text{BW}}$ | ZeRO-1/2 保持 $2\Psi$ 流量，ZeRO-3 增至 $3\Psi$ |
