![神经网络架构与硅片硬件映射蓝图](/assets/images/vol1-06-nn-architectures/cover_nn_architectures_blueprint_labeled.webp)

本章是连接“单算子计算原语（第 5 章）”与“框架编译、硬件加速、训练与推理服务（第 7–13 章）”的总枢纽。对于系统工程师而言，**神经网络架构绝非纯粹的数学表达，而是写死在计算图里的硬件契约（Silicon Contract）**：你选定一种层拓扑，就同步锁死了该工作负载的**运算量 $O$**、**数据搬运量 $D_{\text{vol}}$**、**内存常驻工作集**、**并行依赖图**以及**每焦耳算术能效**。

下面我们将按硬件第一性原理，逐节推导五大核心架构家族（MLP、CNN、RNN、Transformer、DLRM）及通用深层构件（残差与归一化）的精确数学账本、Roofline 落点与微架构瓶颈，并把全章收束为一套可量化的系统选型决策体系。

---

## 一、架构第一性原理：归纳偏置与系统铁律的耦合

当图像帧（ResNet-50）、文本生成请求（GPT-2）与推荐点击事件（DLRM）落到同一张数据中心 GPU 上时，决定其执行时间的是机器学习系统铁律（Iron Law）：

$$
T_{\text{step}} \ge \max\left(\frac{O}{R_{\text{peak}} \cdot \eta_{\text{hw}}},\; \frac{D_{\text{vol}}}{\text{BW}}\right) + L_{\text{lat}}
$$

架构设计中的**归纳偏置（Inductive Bias）**在数学上是裁剪假设空间，而在物理硅片上则是对 $(O,\, D_{\text{vol}},\, \text{依赖深度})$ 三元组的直接重塑：

![更强的架构先验用受限计算图替代训练样本与算力消耗](/assets/images/vol1-06-nn-architectures/nn_architectures_inductive_bias.svg)

| 架构家族 | 结构先验（归纳偏置） | 权重复用来源 | 计算图并行轴 | 铁律主导瓶颈 | 代表灯塔模型 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MLP** | 无空间/时序先验（全连接） | 仅靠批大小 $B$ 复用 | 批维度 $B$ | 小批下 $D_{\text{vol}}/\text{BW}$（流式 GEMV） | DLRM 稠密塔 |
| **CNN** | 空间局部性 + 平移等变性 | 跨 $H_{\text{out}}W_{\text{out}}$ 空间复用 | 批 $B$ + 空间 $(H,W)$ + 通道 $C_{\text{out}}$ | $O/(R_{\text{peak}}\eta_{\text{hw}})$（批处理下） | ResNet-50 / MobileNetV2 / KWS |
| **RNN** | 因果时序 + 定长状态压缩 | 跨 $S$ 个时间步复用 | 批 $B$ + 步内矩阵（时间轴串行） | $\mathcal{O}(S)$ 串行链 + 内核启动 $L_{\text{lat}}$ | 端侧流式序列 |
| **Transformer** | 内容寻址全局动态路由 | Prefill 跨 $S$ 词元；Decode 仅靠 $B$ | Prefill 跨 $B, S$；Decode 仅跨 $B$ | Prefill 受 $O$（含 $S^2$）；Decode 受 $D_{\text{vol}}/\text{BW}$ | GPT-2 XL |
| **DLRM** | 离散高基数查表 + 稠密交互 | 几乎零算术复用（仅热行缓存） | 批 $B$ + 表分片（跨卡 All-to-All） | **容量前置约束** $\to$ 随机 Gather 带宽 | DLRM |

<div class="callout" markdown="1">

**核心工程心法：用“三项成本签名”速诊任何新架构**

拿到任意论文的新网络结构时，不要先看 Benchmark 榜单，直接手算三项成本签名：
1. **参数常驻字节**（能否装入片上 SRAM / 单卡 HBM / 多卡集群？决定是否先撞容量墙）；
2. **乘加运算数 MACs**（$O = 2 \times \text{MACs}$，随分辨率 $H\times W$ 还是随序列长度 $S^2$ 增长？）；
3. **有效算术强度 $I = O / D_{\text{vol}}$ 与串行关键路径深度**（是否超过硬件拐点 $I_{\text{ridge}} = R_{\text{peak}}/\text{BW}$？是否存在无法并行的环路依赖？）。

</div>

---

## 二、MLP：GEMM 基准与批处理算术强度推导

### 1. 表达能力 vs. 可学习性的系统实质

通用逼近定理（UAT）仅保证存在性，却不给出宽度上界与样本复杂度保证。在 $28 \times 28$ MNIST 上，若提取 32 个特征检测器：
- **稠密 MLP**：每个检测器独立连接全部 784 像素 $\implies 784 \times 32 = 25{,}088$ 权重；
- **3×3 卷积**：每个检测器仅 9 个权重全图共享 $\implies 9 \times 32 = 288$ 权重（**单检测器缩减 87×**）。

在系统层面，全连接层 $\mathbf{H} = f(\mathbf{X}\mathbf{W} + \mathbf{b})$（$\mathbf{X}\in\mathbb{R}^{B\times d_{\text{in}}},\, \mathbf{W}\in\mathbb{R}^{d_{\text{in}}\times d_{\text{out}}}$）是所有架构的算力基准原语。

### 2. 精确算术强度推导与临界批大小 $B^*$

设单元素字节宽为 $b_{\text{elem}}$（FP32 为 4 B，FP16/BF16 为 2 B）。一次批处理前向的精确浮点运算量与 HBM 最小数据搬运量（不计偏置与片上缓存命中）为：

$$
O_{\text{MLP}}(B) = 2 B\, d_{\text{in}}\, d_{\text{out}}
$$

$$
D_{\text{MLP}}(B) = b_{\text{elem}}\big(d_{\text{in}} d_{\text{out}} + B d_{\text{in}} + B d_{\text{out}}\big)
$$

因此稠密层的精确算术强度为：

$$
I_{\text{MLP}}(B) = \frac{2 B\, d_{\text{in}}\, d_{\text{out}}}{b_{\text{elem}}\big(d_{\text{in}} d_{\text{out}} + B(d_{\text{in}} + d_{\text{out}})\big)} = \frac{2}{b_{\text{elem}}\left(\frac{1}{B} + \frac{1}{d_{\text{out}}} + \frac{1}{d_{\text{in}}}\right)}
$$

从该式可立即读出两个关键工程极限：
- **单样本极限（$B = 1$，且 $d_{\text{in}}, d_{\text{out}} \gg 1$）**：分母由 $1/B = 1$ 主导，退化为流式 GEMV，$I_{\text{MLP}}(1) \approx \frac{2}{b_{\text{elem}}}$——即 **FP32 仅 0.5 FLOP/B、FP16 仅 1.0 FLOP/B**。按照 45 nm 工艺参考能耗（DRAM 读取 ~160 pJ/B vs FP32 MAC ~4.6 pJ），每读取一个 FP32 权重搬运耗能 640 pJ 而计算仅 4.6 pJ，**搬运能耗是算术能耗的 139×**；
- **大批量上限（$B \to \infty$）**：算术强度渐近收敛至 $\frac{2}{b_{\text{elem}}(1/d_{\text{in}} + 1/d_{\text{out}})}$（例如 $d_{\text{in}} = d_{\text{out}} = 4096$、FP16 下上限达 2,048 FLOP/B）；
- **跨越 Roofline 拐点的临界批大小 $B^*$**：欲使 $I_{\text{MLP}}(B) \ge I_{\text{ridge}}$，在大宽度近似下需满足：

$$
B^* \approx \frac{b_{\text{elem}}}{2} \cdot I_{\text{ridge}}
$$

例如在 H100 SXM（FP16 稠密 $R_{\text{peak}} \approx 989\text{ TFLOP/s}$，$\text{BW} = 3.35\text{ TB/s}$，$I_{\text{ridge}} \approx 295\text{ FLOP/B}$）上，FP16 GEMM 至少需要 $B^* \gtrsim 295$ 才能彻底摆脱显存带宽束缚、进入算力受限区间。

![Batch-1 稠密层位于极低算术强度区间，远低于具备空间权重复用的卷积层](/assets/images/vol1-06-nn-architectures/nn_architectures_arithmetic_intensity.svg)

---

## 三、CNN 与深度可分离卷积：空间复用与“FLOPs 陷阱”

### 1. 标准 2D 卷积的权重-激活反转

对输入 $(B, H_{\text{in}}, W_{\text{in}}, C_{\text{in}})$ 与四维核 $\mathbf{W} \in \mathbb{R}^{K\times K\times C_{\text{in}}\times C_{\text{out}}}$：
- **参数量与分辨率彻底解耦**：$P_{\text{conv}} = K^2 C_{\text{in}} C_{\text{out}}$；
- **单样本运算量**：$O_{\text{conv}} = 2 H_{\text{out}} W_{\text{out}} K^2 C_{\text{in}} C_{\text{out}}$；
- **平移等变性**：$f(\mathcal{T}_{\mathbf{v}}(\mathbf{x})) = \mathcal{T}_{\mathbf{v}}(f(\mathbf{x}))$，保证中间层保留空间坐标；末端全局平均池化则提供平移不变性 $f(\mathcal{T}_{\mathbf{v}}(\mathbf{x})) = f(\mathbf{x})$。

![权重共享将卷积参数量与输入图像分辨率彻底解耦](/assets/images/vol1-06-nn-architectures/vol1_nn_architectures_margin_001.svg)

以 $224 \times 224$ ImageNet 上 $3 \times 3$、$C_{\text{in}}=C_{\text{out}}=64$ 的卷积层为例：
- **权重存储（FP32）**：$3 \times 3 \times 64 \times 64 \times 4\text{ B} = \mathbf{147.5\text{ KB}}$（轻松驻留片上 L1/L2 SRAM）；
- **单样本输出特征图（FP32）**：$224 \times 224 \times 64 \times 4\text{ B} = \mathbf{12.8\text{ MB}}$（比权重重 **87×**！）；
- **单样本计算量**：$2 \times 50{,}176 \times 36{,}864 \approx \mathbf{3.70\text{ GFLOP}}$（1.85B MACs）。

因此，卷积将内存瓶颈从“静态权重”彻底反转为“**训练期必须保活至反向传播的特征图激活**”，同时每个加载进片上的滤波器权重被复用高达 **50,176 次**，将 ResNet-50 稳稳送入计算受限高算术强度区间（仅权重代理强度 **80.2 FLOP/B**，深层单层可达 100–200+ FLOP/B）。

### 2. im2col vs. Implicit GEMM 的硬件降维权衡

为了将 7 层循环嵌套映射到 Tensor Core / 脉动阵列，框架将滑动窗口降维为尺寸 $[(B H_{\text{out}} W_{\text{out}}) \times (K^2 C_{\text{in}})]$ 与 $[(K^2 C_{\text{in}}) \times C_{\text{out}}]$ 的稠密 GEMM：

| 卷积实现方式 | 额外显存开销 | HBM 访存特征 | 矩阵引擎利用率 | 典型适用平台 |
| :--- | :--- | :--- | :--- | :--- |
| **显式 im2col + GEMM** | 最高达 $K^2\times$ 输入复制（$3\times 3$ 为 9×） | 写回再读出展开缓冲，放大流量 | 极高（直接调用 cuBLAS） | 早期大显存 GPU 框架 |
| **隐式 GEMM（Implicit GEMM）** | **零**（寄存器即时算地址） | 二维片上 SRAM Tiling 复用输入块 | 极高（cuDNN / CUTLASS 主力） | 现代数据中心 GPU / NPU |
| **直接卷积（Direct Conv）** | **零** | 依赖手工向量化 SIMD 调度 | 中高（随核尺寸定制） | 内存严苛受限的端侧 CPU / MCU |

### 3. 深度可分离卷积为何在高端 GPU 上遭遇“FLOPs 陷阱”

深度可分离卷积（DS-CNN）将标准卷积拆成“逐通道 $K\times K$ 深度卷积 + $1\times 1$ 逐点 GEMM”，参数与运算量压缩比：

$$
\frac{O_{\text{DS-CNN}}}{O_{\text{std}}} = \frac{H W (K^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}})}{H W K^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{K^2} \approx \frac{1}{9}\quad (K=3,\; C_{\text{out}}\gg 1)
$$

但在硬件微架构上，这一因式分解产生了剧烈的**算术强度坍缩**：
1. **深度卷积（Depthwise）的极低算术强度**：每个输入通道独立卷积，无跨通道累加。以 $K=3$、FP16 为例，读取 1 个输入特征图并写出 1 个输出特征图（约 $2 \times 2\text{ B} = 4\text{ B}$/像素/通道，忽略微小权重）仅做 $2 \times 9 = 18$ FLOPs，理论上限仅约 **4.5 FLOP/B**（远低于数据中心 GPU 的 200–300 FLOP/B 拐点）；
2. **无法填满 Tensor Core**：孤立的单通道运算构不成规整的宽矩阵乘，被迫退回低吞吐的 CUDA Core / 标量通道；
3. **中间激活物化流量与算子派发延迟**：未融合时深度阶段的输出需写回全局显存再由逐点层读入，增加了 $D_{\text{vol}}$ 与 $L_{\text{lat}}$。

因此，**MobileNetV2（600 MFLOP）虽比 ResNet-50（8.2 GFLOP）少 13.7× 浮点运算，但在数据中心 GPU 小批量推理中远无法提速 13.7×**；相反，在峰值算力小得多、拐点低得多的移动 CPU / 嵌入式 SoC（如 ARM Cortex-A53）以及毫瓦级 MCU（KWS 200K 参数 INT8 量化至 200 KB）上，削减总 $O$ 才能直接兑现为毫秒级延迟和毫焦耳级节能。

---

## 四、跳跃连接与归一化：深层可训练性的硬件税

### 1. 残差连接的数学护航与两笔隐性硬件账

对于 $N_L$ 层纯前馈网络，链式法则雅可比连乘在平均单层增益仅略小于 1（如 $0.9^{50} \approx 0.005$）或 Sigmoid 导数上界（$0.25^{N_L}$）下迅速消失。残差连接 $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$ 将总反向梯度变为：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}^{(0)}} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}^{(N_L)}} \cdot \prod_{\ell=1}^{N_L} \left(\mathcal{F}'_{\ell}(\mathbf{x}^{(\ell-1)}) + \mathbf{I}\right)
$$

只要 $\|\mathcal{F}'_\ell\|$ 受控，每个因子的谱半径都锚定在 1 附近，梯度得以无衰减穿透百层。但其**硬件代价**十分具体：
- **峰值激活显存膨胀**：输入张量 $\mathbf{x}$ 在整个残差分支 $\mathcal{F}(\mathbf{x})$ 计算完毕前**不能释放**，延长了张量活跃期（Liveness Window），直接抬高 HBM 峰值占用（训练期若不启用 Activation Checkpointing，显存压力倍增）；
- **0.083 FLOP/B 的带宽停顿**：未融合的逐元素残差加法 $\mathbf{y} = \mathbf{a} + \mathbf{x}$ 在 FP32 下需读 8 字节、写 4 字节（共 12 字节）仅执行 1 次 FLOP，算术强度仅 $1/12 \approx \mathbf{0.083\text{ FLOP/B}}$（FP16 仅 $0.167\text{ FLOP/B}$），必须与前序 GEMM/Conv 或后续归一化进行**算子融合（Kernel Fusion）**。

### 2. BatchNorm vs. LayerNorm vs. RMSNorm 的系统演进

| 工程维度 | BatchNorm | LayerNorm | RMSNorm |
| :--- | :--- | :--- | :--- |
| **归约维度** | $(B, H, W)$ 跨样本 | 特征维 $d$（单 token 内） | 特征维 $d$（单 token 内） |
| **多卡数据并行同步** | 需跨卡 **AllReduce**（SyncBN），增加通信延迟 | **零跨卡通信**，全留片上 | **零跨卡通信**，全留片上 |
| **片上统计遍数** | 均值 + 方差（训练/推理行为分裂） | 均值 + 方差（Welford 单遍或两遍） | 仅单次平方和归约，**提速 7%–64%** |
| **生产运维隐患** | 滑动统计缓冲易引发 **Training-Serving Skew** | 训练推理数学恒等，无运行缓冲 | 训练推理数学恒等，极易算子融合 |

所有归一化层均属于低算术强度的**访存受限归约算子**。工程上消除其瓶颈的唯一通解是**将 `Residual Add + RMSNorm/LayerNorm` 融合成单个片上 SRAM 内核**，消除中间张量往返 HBM 的额外读写。

---

## 五、RNN 与门控循环：定长状态 vs. 串行关键路径

循环状态转移 $\mathbf{h}_t = \phi(\mathbf{W}_{\text{hh}}\mathbf{h}_{t-1} + \mathbf{W}_{\text{hx}}\mathbf{x}_t + \mathbf{b}_{\text{h}})$ 在系统层面展现出最极端的二元权衡：

![RNN 将推理期状态显存锁定为常数，但串行延迟随序列长度线性攀升](/assets/images/vol1-06-nn-architectures/vol1_nn_architectures_margin_002.svg)

1. **无可匹敌的推理状态常数界**：流式推理仅维护当前隐状态 $\mathbf{h}_t \in \mathbb{R}^d$，状态显存严格为 $\mathcal{O}(d)$（如 512 维 FP32 仅 **2 KB**），与序列长度 $S$ 无关（这正是 Mamba 等现代状态空间模型回归循环形态的根本动因）；
2. **训练与推理的内存分裂**：BPTT 反向传播需计算 $\prod_{t=1}^{S} \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}$，必须保留全序列隐状态，使训练激活显存骤增至 $\mathcal{O}(BSd)$；
3. **不可消除的 $\mathcal{O}(S)$ 串行关键路径**：第 $t$ 步的 $\mathbf{W}_{\text{hh}}\mathbf{h}_{t-1}$ 必须严格等待第 $t-1$ 步产出 $\mathbf{h}_{t-1}$。即使把 LSTM 的 4 个门（输入、遗忘、输出、候选）融合为 1 次宽度为 $4d$ 的大 GEMM（权重与 MAC 增至 4×、状态增至 2×），也只能拉高单步算术强度、减少内核启动开销 $L_{\text{lat}}$，**依然无法将 $S$ 个顺序时间步并行化**。

---

## 六、注意力与 Transformer：二次方拐点、KV Cache 与 PD 分裂

### 1. 缩放点积注意力的方差稳定性与两类二次方代价

在 $\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}(\mathbf{Q}\mathbf{K}^T / \sqrt{d_{\text{head}}})\mathbf{V}$ 中，假设 $q_{im}, k_{jm} \sim (0, 1)$ 独立同分布，则内积方差为：

$$
\text{Var}\left(\sum_{m=1}^{d_{\text{head}}} q_{im} k_{jm}\right) = \sum_{m=1}^{d_{\text{head}}} \text{Var}(q_{im})\text{Var}(k_{jm}) = d_{\text{head}}
$$

除以 $\sqrt{d_{\text{head}}}$ 将得分方差拉回 $1$，不仅防止 Softmax 饱和梯度消失，更避免 FP16 混合精度训练中的指数上溢（Overflow）。

务必将注意力的两笔二次方代价彻底剥离：
- **二次方显存（可消除）**：朴素物化 $S \times S$ 得分矩阵需 $B \cdot N_{\text{heads}} \cdot S^2 \cdot b_{\text{elem}}$ 字节。当 $S = 100{,}000, N_{\text{heads}} = 12$、FP16 下单层即需 **240 GB**，32 层反向保留达 **7,680 GB**！**FlashAttention** 利用在线 Softmax 在片上 SRAM 分块归约，将 HBM 激活显存从 $\mathcal{O}(S^2)$ 降至 $\mathcal{O}(S)$；
- **二次方算术（稠密注意力不可消除）**：即便零物化，仍须完成 $\mathbf{Q}\mathbf{K}^T$ 与 $\mathbf{A}\mathbf{V}$ 共 $4BS^2d$ FLOPs（即 $2BS^2d$ MACs）。

![上下文长度翻倍会使稠密得分计算量与朴素得分显存同时膨胀至四倍](/assets/images/vol1-06-nn-architectures/nn_architectures_attention_memory_wall.svg)

### 2. 单块 FLOPs 账本与二次方主导临界长度 $S^*$

对于标准 Transformer 块（隐藏维 $d$，FFN 中间维 $d_{\text{ff}} = 4d$，批大小 $B = 1$）：
- **线性投影（Q/K/V/O）**：$4Sd^2$ MACs（$= 8Sd^2$ FLOPs）；
- **逐位置 FFN（两层 $d \to 4d \to d$）**：$8Sd^2$ MACs（$= 16Sd^2$ FLOPs）；
- **多头注意力双乘积（$\mathbf{Q}\mathbf{K}^T + \mathbf{A}\mathbf{V}$）**：$2S^2d$ MACs（$= 4S^2d$ FLOPs）。

线性项合计 $12Sd^2$ MACs，二次项为 $2S^2d$ MACs。两项持平的精确临界序列长度为：

$$
2S^2d = 12Sd^2 \implies S^* = 6d
$$

- 对 **GPT-2 XL（$d = 1{,}600$）**：$S^* = 9{,}600$ tokens；
- 对 **Llama-3 8B（$d = 4{,}096$）**：$S^* \approx 24{,}576$ tokens。

这意味着：**在短序列（$S \ll 6d$）训练与预填充中，算力大头实际是普通的稠密投影与 FFN GEMM；只有进入长上下文区间（$S > 6d$），二次方注意力算术才真正反客为主**。

### 3. Prefill vs. Decode：同一组权重下的 Roofline 两极分化

推理服务将 Transformer 撕裂为两个物理属性截然相反的阶段：

| 对比维度 | Prefill（预填充，决定 TTFT） | Decode（自回归解码，决定 TPOT） |
| :--- | :--- | :--- |
| **输入形态** | 整段提示词并行进入（$S_{\text{prompt}}$ 词元） | 每次仅输入 1 个新生成词元 |
| **核心算子形状** | 大尺寸 **GEMM**（权重跨 $B \cdot S_{\text{prompt}}$ 词元复用） | 小批退化为 **GEMV**（权重仅跨 $B$ 条并发复用） |
| **仅权重算术强度** | $\propto B \cdot S_{\text{prompt}}$（极易超过 $I_{\text{ridge}}$） | FP16 下 $I \approx B\text{ FLOP/B}$（$B=1$ 时仅 **1.0 FLOP/B**） |
| **KV Cache 访问** | 一次性并行计算并**顺序写入** KV Cache | 每步**读取全量历史 KV Cache** 并追加 1 条目 |
| **铁律主导项** | 算力受限：$T_{\text{TTFT}} \approx \frac{O_{\text{prefill}}}{R_{\text{peak}}\eta_{\text{hw}}}$ | 带宽受限：$T_{\text{TPOT}} \approx \frac{\text{Bytes}_{\text{weights}} + B \cdot \text{Bytes}_{\text{KV}}(S)}{\text{BW}_{\text{HBM}}}$ |

单条请求的 KV Cache 精确体积公式为：

$$
\text{Bytes}_{\text{KV}}(S) = 2 \cdot N_L \cdot N_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot S \cdot b_{\text{elem}}
$$

以 **GPT-2 XL**（$N_L = 48,\, N_{\text{kv\_heads}} = 25,\, d_{\text{head}} = 64$，即 $N_{\text{kv\_heads}} d_{\text{head}} = d = 1{,}600$，FP16 下 $b_{\text{elem}} = 2\text{ B}$）为例：
- 每词元 KV Cache $= 2 \times 48 \times 1{,}600 \times 2\text{ B} = \mathbf{307.2\text{ KB/token}}$；
- 在上下文 $S \approx 10{,}000$ tokens 时，单请求 KV Cache 达到 ~3.07 GB，**正式反超 3 GB 的 FP16 模型权重**！
- 更致命的是：**增大并发批大小 $B$ 只能摊薄权重读取，却会线性放大 KV Cache 的总容量与总读取带宽**！因此现代 LLM 架构采用 **GQA（Grouped-Query Attention，令 $N_{\text{kv\_heads}} \ll N_{\text{heads}}$）** 从架构层成倍削减 KV Cache，并由服务引擎采用 **PagedAttention** 消除显存碎片。

{% details 自测推导 1：70B 大模型在 H100 上 Decode 的 TPOT 物理下界与批处理拐点 %}

**问题**：考虑一个 70B 参数（FP16 权重 140 GB，启用 GQA 后每词元 KV Cache 压缩至 320 KB/token）的 LLM，跨 2 张 H100 SXM（单卡 HBM3 带宽 3.35 TB/s，2 卡总有效聚合带宽按 6.0 TB/s 计；2 卡 FP16 有效算力按 1,200 TFLOP/s 计）做张量并行推理。假设平均上下文长度 $S = 4{,}096$ tokens，请推导：
1. Batch Size $B = 1$ 时的单 token 生成延迟下界（TPOT）及理论最高输出速度（tokens/s）；
2. 当并发扩展至 $B = 64$ 时，KV Cache 总容量与每步带宽占比分别是多少？

**解答推导**：
1. **$B = 1$ 解码带宽下界**：
   - 单步需搬运模型权重 $140\text{ GB}$；
   - 单请求 KV Cache 体积 $= 320\text{ KB/token} \times 4{,}096 \approx 1.31\text{ GB}$；
   - 单步总搬运量 $D_{\text{vol}} = 140 + 1.31 = 141.31\text{ GB}$；
   - 算术量 $O \approx 2 \times 70\times 10^9 = 140\text{ GFLOP}$（时间 $140\text{ GF} / 1{,}200\text{ TF/s} \approx 0.12\text{ ms}$，可忽略）；
   - 理论最快 TPOT $= \frac{141.31\text{ GB}}{6{,}000\text{ GB/s}} \approx \mathbf{23.6\text{ ms/token}}$，即单流上限约 **42.4 tokens/s**。
2. **$B = 64$ 并发时**：
   - 64 条请求的 KV Cache 总容量 $= 64 \times 1.31\text{ GB} \approx \mathbf{83.9\text{ GB}}$（已接近权重的一半，加上 140 GB 权重达 223.9 GB，直接超出 2 张 80 GB 卡的总显存 160 GB——必须扩容至 4 卡或采用 FP8/KV 量化！）；
   - 若显存足够，每步读取 KV Cache 的流量（83.9 GB）占总读取流量（$140 + 83.9 = 223.9\text{ GB}$）的 **37.5%**，清晰印证了“批处理摊薄权重，却绝不摊薄 KV Cache”的系统规律。

{% enddetails %}

---

## 七、DLRM 稀疏推荐架构：容量前置约束与 All-to-All 通信墙

推荐模型打破了前面所有密集计算模型的单卡假设。DLRM 将处理切分为**底层/顶层稠密 MLP** 与**巨型稀疏嵌入表查表**两条路径：

![单张 1 亿商品嵌入表即占去 80 GB A100 的 64%，加入第二张表立刻击穿单卡容量墙](/assets/images/vol1-06-nn-architectures/nn_architectures_capacity_wall.svg)

### 1. 容量墙为何先于铁律生效

对 1 亿商品 $\times$ 128 维 $\times$ FP32，单表即占 $10^8 \times 128 \times 4\text{ B} = \mathbf{51.2\text{ GB}}$（占 80 GB A100 的 64%）；叠加上同等规模的用户表立刻达到 128% 溢出。因此，**内存容量是位于系统铁律之前的前置可行性约束**——它决定表驻留在哪一级物理存储，进而直接改写数据项 $D_{\text{vol}}/\text{BW}$ 中的分母 $\text{BW}$：
- **装入本地 HBM**：$\text{BW} \sim 2\text{–}3.35\text{ TB/s}$；
- **卸载至主机 DRAM（经 PCIe Gen4/Gen5）**：$\text{BW}$ 骤降至 **32–64 GB/s**（悬崖式下跌 **50×–100×**！）；
- **跨多卡切分（Model Parallel Table Sharding）**：每张卡仅存一部分表，单条请求需要聚合分散在所有卡上的特征行，把本地内存访问直接转化为跨卡 **All-to-All 集合通信**！

![跨加速卡切分的嵌入表将稀疏查表转化为 All-to-All 互联通信流量](/assets/images/vol1-06-nn-architectures/vol1_nn_architectures_margin_003.svg)

### 2. 随机 Gather 的微架构失配

与 MLP/Transformer 的连续顺序读不同，嵌入查表的地址索引由输入 ID 运行时动态决定：
- **零算术复用**：每读取 4 字节 FP32 仅做 1 次池化加法（算术强度 $\le 0.25\text{ FLOP/B}$）；
- **击穿硬件预取器**：行间地址完全无空间规律，单次查表暴露全额 DRAM 访问延迟；
- **热度偏斜是唯一救命稻草**：Zipf 分布下极少数热门 ID 命中 L2/HBM 缓存，工程上普遍采用“**分层缓存（热行放 HBM，冷行放 Host DRAM / SSD）** + **表量化/哈希压缩** + **跨卡均衡分片**”联合破解容量与带宽双重制约。

---

## 八、全景对比、交互实验与系统选型方法论

### 1. 交互实验室：Iron Law 与 Roofline 瓶颈判别

使用下方交互计算器，你可以直接代入本章不同架构的 $(O, D)$ 参数，实时观察它们在目标加速器（默认 H100 FP16 989 TFLOP/s、3.35 TB/s）上的瓶颈归属与算力利用率上限：
- **尝试输入 ResNet-50（Batch = 64）**：$O \approx 525\text{ GFLOP}$，$D \approx 2\text{ GB}$ $\to$ 观察高算术强度接近计算受限；
- **尝试输入 GPT-2 XL Decode（Batch = 1，FP16）**：$O = 10\text{ GFLOP}$（调至最低刻度对比），$D = 3\text{ GB}$ $\to$ 观察极低算术强度下算力利用率跌破 2%！

<div data-widget="mlsys-iron-law"></div>

### 2. 五大灯塔模型全栈量化账本

| 灯塔模型 | FP32 权重 | INT8 权重 | Adam 训练状态（16 B/param，不含激活） | 仅权重代理强度 | 主导系统瓶颈 | 访存访问模式 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **ResNet-50** | 102.2 MB | 25.6 MB | 408.9 MB（单卡可训） | 80.2 FLOP/B | 算力吞吐（$O/R_{\text{peak}}$） | 跨步 $\to$ SRAM 分块复用 |
| **GPT-2 XL** | 6 GB | 1.5 GB | 24 GB（单卡可训） | 0.50 FLOP/B | 显存带宽（$D_{\text{vol}}/\text{BW}$） | 流式顺序读权重 + KV Cache |
| **DLRM** | 100 GB | 25 GB | 400 GB（**单卡不可训**） | 不适用 | 内存容量 $\to$ 不规则 Gather | 离散随机访存 + All-to-All |
| **MobileNetV2** | 14 MB | 3.5 MB | 56.1 MB（单卡可训） | 42.8 FLOP/B（整网） | 端侧延迟 / 调度开销与访存 | 深度层低复用 + 逐点 GEMM |
| **KWS (DS-CNN)** | 800 KB | 200 KB | 3.2 MB（单卡可训） | 25 FLOP/B | 常开毫瓦级功耗包络 | 片上 SRAM 常驻小核 |

![片外 DRAM 搬运的能耗比算术计算高出两个数量级，复用率直接决定能效](/assets/images/vol1-06-nn-architectures/vol1_nn_architectures_margin_004.svg)

### 3. 四大集合数据搬运原语与可迁移优化地图

无论架构如何演进，底层算子几乎全部收敛到 **GEMM 高速路**（Matrix Engine 主导）与 **访存受限余项**（Gather、Depthwise、Residual Add、Norm、Softmax）两大阵营；数据在片内计算单元与跨卡节点间则通过 **Broadcast（广播静态权重）**、**Scatter（切分张量）**、**Gather（收集嵌入/注意力值）** 与 **Reduction（$\mathcal{O}(\log n)$ 树形归约 Softmax/Norm/梯度）** 四大原语流动。这也清晰划定了系统优化的复用边界：
- **全架构通用优化**：GEMM 分块（Tiling）、混合精度（FP16/BF16/INT8/FP8）、残差显存生命周期管理与激活重计算、归一化/激活算子融合；
- **架构专属优化**：CNN 隐式 GEMM 空间分块、Transformer FlashAttention 与 PagedAttention/GQA、DLRM 热行分级缓存与 All-to-All 通信优化、RNN 持久化融合内核。

### 4. D·A·M 三阶段架构选型闭环与野外监测复盘

![架构选型本质上是在算法轴上完成数据结构到机器硬约束的精准桥接](/assets/images/vol1-06-nn-architectures/nn_architectures_algorithm_axis.svg)

在真实工程中，绝不从论文排行榜倒推部署，而是严格按 **D → A×M → 实测闭环** 推进：
1. **D（数据对称性分流）**：空间网格 $\to$ CNN；定长流式状态时序 $\to$ RNN/SSM；长程动态关系 $\to$ Transformer；无拓扑表格 $\to$ MLP；高基数离散 ID $\to$ DLRM；
2. **A×M（五道硬闸门过滤）**：静态参数容量 $\to$ 动态峰值激活/KV Cache $\to$ Roofline 算术强度与算力吞吐 $\to$ P99 尾延迟 SLA $\to$ 热功耗包络；任一不达标即回退做缩宽/量化/换家族；
3. **实测验证与风险预案**：回到本章的**离线野外相机陷阱案例**（50 物种 $\ge 90\%$、$<500\text{ ms}$、平均 $\sim 2\text{ W}$、512 MB RAM），为何最终锁定 **INT8 MobileNetV2（$0.75\times$）**？
   - **淘汰 ResNet-50**：虽 INT8 权重 25.6 MB 装得进 RAM，但在 2 GOPS 持续 INT8 算力的 Cortex-A53 上耗时 $8.2\text{ G} / 2\text{ G} \approx \mathbf{4.1\text{ s}}$，超延迟上限 **8×**；
   - **选定 MobileNetV2（$0.75\times$）**：2.6M 参数 $\to$ **2.6 MB** INT8 权重 + 最大单张激活（$112\times 112\times 72$ INT8 = **0.9 MB**）+ 50 MB OS/运行时 = **53.5 MB** 初筛；算术估算 $418\text{ M} / 2\text{ G} = \mathbf{209\text{ ms}} < 500\text{ ms}$；200 mW 活跃功耗下单次仅 **41.8 mJ**，日均 100 次触发模型算力仅耗 **4.2 J/天**；
   - **警惕隐性陷阱**：53.5 MB 仅是单张量初筛，真机必须实测包含**残差活跃期并行张量 + 内核工作区**的峰值 RAM，以及密闭外壳内的热降频与整机休眠漏电。

{% details 自测推导 2：为什么 MobileNetV2 在云端 GPU 上跑不快，却在 Cortex-A53 边缘端完胜 ResNet-50？ %}

**分析要点**：
1. **硬件拐点 $I_{\text{ridge}}$ 的量级差异**：
   - 数据中心 GPU（如 H100/A100）的 FP16 拐点高达 **150–300 FLOP/B**。ResNet-50 的 $3\times 3$ 稠密卷积具有高跨通道复用，可逼近或超过拐点，吃满 Tensor Core；而 MobileNetV2 的深度卷积层算术强度仅 ~4–5 FLOP/B，且无法填充宽矩阵指令，导致在高端 GPU 上算力利用率暴跌至不足 5%，叠加密集小算子的内核启动开销 $L_{\text{lat}}$，13.7× 的 FLOPs 缩减在墙钟时间上几乎被吞噬殆尽。
   - 边缘端 ARM Cortex-A53（1.2 GHz NEON SIMD）的持续 INT8 算力仅 ~2 GOPS，而 LPDDR4 内存带宽通常可达数 GB/s，其硬件拐点 $I_{\text{ridge}}$ 极低（接近 **1–2 OPS/B**）。
2. **瓶颈归属逆转**：在拐点极低的边缘 CPU 上，即使是低算术强度的深度可分离卷积也容易落入或接近计算受限区，此时总运算量 $O$（418 MFLOP vs 8.2 GFLOP，近 **20× 差距**）直接线性决定执行延迟（209 ms vs 4.1 s）与活跃期能耗！

{% enddetails %}

{% details 自测推导 3：辨析“架构选型六大谬误”中的核心系统反例 %}

**思考题**：面对团队提出的以下三种方案评审意见，请用本章的精确公式逐一反驳：
1. *“我们把现有 512 长度的业务文档分类器直接换成 8,192 长度的稠密 Transformer，显存大概多花 16 倍就行。”*
2. *“只要把 Batch Size 从 1 调到 32，DLRM 推荐服务的稀疏查表吞吐和 GPT-2 解码一样，都能大幅提升算术强度。”*
3. *“这个 7B 模型 FP16 权重才 14 GB，我们拿一张 24 GB 显存的卡，稳稳支持 16 路并发、每路 4K 上下文。”*

**系统反驳**：
1. **反驳 1（二次方缩放误判）**：从 $S=512$ 增至 $S=8{,}192$，序列长度扩大 $16\times$。若使用未分块的朴素注意力实现，物化的 $S\times S$ 得分矩阵按 $16^2 = \mathbf{256\times}$ 膨胀而非 16×！即便启用 FlashAttention 将注意力显存压回线性（16×），其**稠密注意力算术量**仍暴增 $256\times$，且当 $S > 6d$ 时将成为绝对算力主导。
2. **反驳 2（批处理对 GEMV 与 Random Gather 的本质差异）**：对 GPT-2 解码，批内 32 条请求**共享同一套模型权重矩阵**，批处理把权重搬运摊薄 32×，算术强度近乎线性提升；但对 DLRM 稀疏查表，32 条请求的离散 ID 各自指向巨表中完全不同的随机行，批处理仅在极少数热门 ID 撞车时略有复用，对长尾随机查表无法提升算术强度，且几乎零算术计算。
3. **反驳 3（忽视 KV Cache 的经典 OOM 陷阱）**：参考本章 32 层、32 头、$d_{\text{head}}=128$（MHA）的 7B FP16 模型，2,048 长度下每路 KV Cache 约 1.07 GB，则在 4,096 长度下每路约 **2.15 GB**；16 路并发仅 KV Cache 就需 $16 \times 2.15 \approx \mathbf{34.4\text{ GB}}$！加上 14 GB 权重合计 **48.4 GB**（不含激活与框架开销），在 24 GB 显存卡上必然瞬间 OOM。必须启用 GQA、KV 量化、PagedAttention 或缩减并发/上下文方可部署。

{% enddetails %}
