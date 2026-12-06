![ML 框架架构蓝图：连接数学模型定义与底层硬件执行的核心软件栈](/assets/images/vol1-07-frameworks/cover_frameworks_blueprint_labeled.webp)

> **精读定位**：本章不讨论会随版本过时的 API 语法糖，而是用**机器学习系统铁律（Iron Law）**与 **Roofline 性能模型**穿透 PyTorch、TensorFlow、JAX 与 TinyML 运行时的外壳，建立“从几行 Python 代码直达硅片周期、显存字节与内核启动次数”的端到端系统核算能力。

## 1. 框架的物理本质：三大系统问题与铁律映射

当模型架构确定之后，前向逻辑计算量 $O$ 已基本锁定，但同一份数学公式在不同框架或不同执行路径下，实测端到端耗时与显存峰值却能相差 $5\text{--}10\times$。原因在于机器学习框架掌控了铁律中除基础前向 $O$ 之外的几乎所有项：

$$
T_{\text{step}} \approx \underbrace{L_{\text{lat}}}_{\text{执行层主导}} + \underbrace{\frac{D_{\text{vol}}}{\text{BW}}}_{\text{微分保存 + 融合 + 布局主导}} + \underbrace{\frac{O_{\text{fwd}} + O_{\text{bwd}} + O_{\text{recomp}}}{R_{\text{peak}} \cdot \eta_{\text{hw}}}}_{\text{微分 + 硬件抽象主导}}
$$

以 **GPT-2 XL 批大小 1 解码步**（H100，HBM3 带宽 $3.35\,\text{TB/s}$）为例，三组数字直接暴露了软件栈如何把芯片拖垮：

| 计费项 | 计算公式 | 耗时 | 物理含义 |
| :--- | :--- | :---: | :--- |
| **理论权重读取下界** | $3\,\text{GB} / 3.35\,\text{TB/s}$ | **0.90 ms** | 纯硬件带宽物理极限 |
| **纯驱动内核启动开销** | $48\text{ 块} \times 12\text{ 内核/块} \times 5\,\mu\text{s} = 576 \times 5\,\mu\text{s}$ | **2.88 ms** | 未捕获/未重放时仅驱动发射即达权重读取的 $3.2\times$ |
| **Eager Python 调度 + 启动总开销** | $576 \times (10 + 5)\,\mu\text{s}$ | **8.64 ms** | 主机端发射瓶颈达硬件读取时间的近 $10\times$ |

从工程抽象演进史（1979 BLAS $\to$ 1992 LAPACK $\to$ 2005 NumPy $\to$ 2007 Theano $\to$ 2015 TF 静态图 $\to$ 2016 PyTorch 动态图 $\to$ 2018 JAX 函数式变换 $\to$ XLA / TorchInductor 图编译器）来看，每一代技术都在上一层之上自动化一项人力不可扩展的瓶颈，同时把框架凝练为**三大正交而又强耦合的系统子系统**：

| 框架子系统 | 解决的底层问题 | 主导影响的铁律项 | 典型失效模式 |
| :--- | :--- | :--- | :--- |
| **执行引擎（Execution）** | 何时构图、如何调度、能否跨算子融合与重放 | 固定调度延迟 $L_{\text{lat}}$、中间访存 $D_{\text{vol}}$ | 细碎算子调度税、图断裂（Graph Break）、频繁重编译 |
| **自动微分（Differentiation）** | 逆拓扑 VJP 梯度计算、前向激活留存与重算 | 访存量 $D_{\text{vol}}$、额外运算量 $O$、显存容量 | 激活显存 OOM、原地覆写破坏版本号、碎片化分配失败 |
| **硬件抽象（Abstraction）** | 异构设备张量表示、DMA/流重叠、内核路由 | 硬件利用率 $\eta_{\text{hw}}$、互联传输 $D_{\text{vol}}/\text{BW}$ | 隐式 PCIe 拷贝、非连续布局回退慢内核、误留全局同步 |

<div class="callout" markdown="1">

**工程直觉：为什么“遗忘单位的接口”在 ML 框架中高频复现？**

1999 年火星气候轨道器因磅力-秒与牛顿-秒的 $4.45\times$ 隐式单位错配坠毁。在 ML 系统中，同类静默故障每天发生在**跨算子与跨阶段边界**：NCHW 与 NHWC 内存排布错配、量化 Scale 因子不一致、FP16 梯度未缩放导致下溢归零、以及 `torch.jit.trace` 把数据依赖分支冻结在单侧路径。高可靠框架必须在每次算子边界强制校验 `shape / dtype / device / version_counter`，用显式契约替代隐式约定。

</div>

## 2. 执行引擎与编译栈：调度税、算子融合与编译连续谱

### 2.1 内存墙下的算子融合数学推导

对于含 $N$ 个元素、单元素字节宽 $s_{\text{elem}}$ 的张量，执行一条由 $n_{\text{ops}}$ 个逐元素算子（如 `LayerNorm -> Dropout -> ReLU`，单个算子平均每元素执行 $c$ 次浮点运算）构成的流水线：

- **未融合（Unfused Eager）**：每个内核读入全量张量、写出全量张量，共产生 $n_{\text{ops}}$ 次内核启动与 $2 n_{\text{ops}} N s_{\text{elem}}$ 字节的 HBM 往返流量，单步算术强度停留在极低的：
  $$I_{\text{unfused}} = \frac{n_{\text{ops}} \cdot c N}{2 n_{\text{ops}} N s_{\text{elem}}} = \frac{c}{2 s_{\text{elem}}}$$
- **算子融合（Fused Kernel）**：单次从 HBM 读入、所有中间结果驻留片上寄存器/SRAM、仅最终结果写回 HBM，流量骤降至 $2 N s_{\text{elem}}$，算术强度同步放大 $n_{\text{ops}}$ 倍：
  $$I_{\text{fused}} = \frac{n_{\text{ops}} \cdot c N}{2 N s_{\text{elem}}} = n_{\text{ops}} \cdot I_{\text{unfused}}$$

这正是 **FlashAttention** 与 **TorchInductor / XLA** 融合的核心物理机理：减少 HBM 往返使算子在 Roofline 曲线上向右移动，同时把内核启动数从 $n_{\text{ops}}$ 压到 $1$。但需注意**训练期融合边界**：任何被反向传播 VJP 规则显式读取的中间值（如 ReLU 的符号位掩码或 Softmax 归一化项），即便前向被融合进同一内核，仍必须写出到 HBM 或在反向阶段重算。

### 2.2 调度开销定律与三态瓶颈诊断

在无主机-设备重叠的加性模型中，设单步发射 $N_{\text{ops}}$ 个算子、单算子主机总开销为 $t_{\text{dispatch}} = t_{\text{python}} + t_{\text{launch}} \approx 10 + 5 = 15\,\mu\text{s}$，设备纯计算加访存耗时为 $T_{\text{hw}} \approx T_{\text{compute}} + T_{\text{memory}}$，则**调度开销比**为：

$$
R_{\text{overhead}} = \frac{T_{\text{sw}}}{T_{\text{hw}}} = \frac{N_{\text{ops}} \cdot t_{\text{dispatch}}}{T_{\text{compute}} + T_{\text{memory}}}, \qquad \text{调度时间占比} = \frac{R_{\text{overhead}}}{1 + R_{\text{overhead}}}
$$

![固定调度开销在小算子中占主导，而在大算子中逐渐被硬件计算时间掩盖](/assets/images/vol1-07-frameworks/frameworks_dispatch_tax_divergence.svg)

该定律清晰划分了优化杠杆的作用域：

| 瓶颈态 | 判别条件 | 典型案例 | 有效工程杠杆 | 无效操作 |
| :--- | :--- | :--- | :--- | :--- |
| **开销受限（Overhead-Bound）** | $R_{\text{overhead}} > 1$（调度占 $>50\%$） | 小 MLP（6 ops，$T_{\text{sw}}=90\,\mu\text{s}$ vs $T_{\text{hw}}=2.6\,\mu\text{s}$，$R=34.6$）；GPT-2 XL BS=1 Eager 解码 | 算子融合降 $N_{\text{ops}}$、CUDA Graphs 降 $t_{\text{dispatch}}$、增大 Batch 拉高分母 | 升级更高算力 GPU（主机依旧喂不饱） |
| **带宽受限（Memory-Bound）** | $R_{\text{overhead}} \ll 1$ 且 $I < I_{\text{ridge}}$ | GPT-2 解码权重流式读；逐元素激活/归一化 | 算子融合降 $D_{\text{vol}}$、FP16/INT8/FP8 降 $s_{\text{elem}}$、增大 Batch 复用权重 | 单纯追求更高 FLOPs 峰值 |
| **计算受限（Compute-Bound）** | $R_{\text{overhead}} \ll 1$ 且 $I \ge I_{\text{ridge}}$ | 大 Batch GEMM / ResNet-50 卷积 / LLM Prefill | Tensor Core（BF16/FP8）、NHWC 布局对齐、Tile 调优 | 消除 Python 调度（占比 $<0.2\%$） |

### 2.3 图捕获、算子分解与编译连续谱

为什么前端框架动辄几千个算子，而新芯片后端只需支持一两百个原语就能跑通主流模型？答案在于编译栈的**算子分解（Decomposition）**漏斗：

- **前端 Eager 算子面**：PyTorch 2.9 原生函数表 **2,658** 个（含重载）；TensorFlow 2.20 注册表 **1,563** 个。
- **编译器核心 IR 集合**：PyTorch Core ATen IR **192** 个；XLA HLO **123** 个；ONNX **203** 个；JAX `lax` 原语约 **180** 个。
- **词汇压缩比**：**$13\text{--}14\times$**。这也是为什么在评估新 AI 芯片或边缘运行时时，**算子覆盖度与图断裂率**必须排在标称 TFLOPs 之前检查。

在执行策略连续谱上：

$$
\text{Eager} \xrightarrow{\text{capture}} \text{Graph JIT} \xrightarrow{\text{export}} \text{AOT Runtime} \xrightarrow{\text{specialize}} \text{Hardware}
$$

是否值得向右迈出一步，取决于**编译收益比**与**盈亏平衡执行数**：

$$
\text{Compilation Benefit} = \frac{N_{\text{prod}} \cdot (T_{\text{eager}} - T_{\text{compiled}})}{(1 + N_{\text{dev}}) \cdot T_{\text{compile}}} > 1 \quad \xRightarrow{N_{\text{dev}}=0} \quad N_{\text{breakeven}} = \frac{T_{\text{compile}}}{T_{\text{eager}} - T_{\text{compiled}}}
$$

- **快速探索期**（频繁改代码触发 10 次 30 s 编译，仅跑 10,000 张 ResNet-50 图像）：Eager 总耗时 **6.9 s**，Compiled 含编译耗时 **304.7 s**（反而慢 **$44.2\times$**）。
- **稳态长训/在线服务**（$N_{\text{dev}} \approx 0$）：ResNet-50 从 1,450 img/s 提速到 2,150 img/s，仅需 $N_{\text{breakeven}} = \frac{30}{1/1450 - 1/2150} \approx \mathbf{134{,}000}$ 张图像即可回本。
- **极端边缘（MCU / TinyML）**：在 Nordic nRF52840（256 KB RAM / 1 MB Flash）上，问题从“延迟优化”退化为“**内存可行性约束**”——TFLM 必须离线锁定算子子集与静态 **Tensor Arena** 复用表，实现推理期零堆分配。

{% details 自测推导 1：计算算子融合收益与编译盈亏平衡点 %}

**问题**：
1. 假设某 Transformer 块尾部有一段 4 个连续逐元素算子（`ResidualAdd -> LayerNorm -> Dropout -> GELU`），张量形状为 `[32, 1024, 4096]`，采用 BF16（$s_{\text{elem}} = 2\,\text{B}$），运行在 H100（HBM3 带宽 $3.35\,\text{TB/s}$）上，单算子主机开销 $15\,\mu\text{s}$。请估算未融合与完全融合后的理想 HBM 流量、访存时间以及主机调度时间。
2. 若某推理模型 Eager 延迟为 $2.0\,\text{ms/req}$，启用 JIT 后降至 $1.4\,\text{ms/req}$，单次编译耗时 $45\,\text{s}$。若系统上线前经历 3 次代码修改（每次触发重编译），上线后至少需要处理多少次请求才能让编译总收益大于 1？

**参考推导**：
1. 单张量元素数 $N = 32 \times 1024 \times 4096 = 1.342 \times 10^8$，单张量体积 $N s_{\text{elem}} = 268.4\,\text{MB}$。
   - **未融合（$n_{\text{ops}} = 4$）**：
     - 理想 HBM 流量：$D_{\text{unfused}} = 2 \times 4 \times 268.4\,\text{MB} = \mathbf{2.147\,\text{GB}}$；
     - 理想 HBM 耗时：$T_{\text{mem}} = 2.147\,\text{GB} / 3.35\,\text{TB/s} \approx \mathbf{641\,\mu\text{s}}$；
     - 主机调度开销：$4 \times 15\,\mu\text{s} = 60\,\mu\text{s}$（此时 $R_{\text{overhead}} < 0.1$，属于典型的**带宽受限**区）。
   - **完全融合（1 个内核）**：
     - 理想 HBM 流量：$D_{\text{fused}} = 2 \times 268.4\,\text{MB} = \mathbf{536.9\,\text{MB}}$（流量削减 **$4\times$**）；
     - 理想 HBM 耗时：$T_{\text{mem}} \approx \mathbf{160\,\mu\text{s}}$；主机调度开销降至 $15\,\mu\text{s}$。
2. 代入编译收益比公式（$N_{\text{dev}} = 3$，总编译次数为 $1 + N_{\text{dev}} = 4$ 次，总编译成本 $4 \times 45 = 180\,\text{s}$；单次请求节省 $\Delta T = 2.0 - 1.4 = 0.6\,\text{ms} = 6 \times 10^{-4}\,\text{s}$）：
   $$N_{\text{prod}} > \frac{(1 + N_{\text{dev}}) \cdot T_{\text{compile}}}{T_{\text{eager}} - T_{\text{compiled}}} = \frac{180}{6 \times 10^{-4}} = \mathbf{300{,}000\text{ 次请求}}$$

{% enddetails %}

## 3. 自动微分系统机理：VJP 复杂度、激活显存墙与缓存分配器

### 3.1 前向模式（JVP）vs. 反向模式（VJP）的维度不对称性

设可微函数 $f: \mathbb{R}^P \to \mathbb{R}^M$，雅可比矩阵 $\mathbf{J} \in \mathbb{R}^{M \times P}$：

- **前向模式 AD**：沿对偶数 $v + \dot{v}\epsilon$ 前向传播切向量，单次遍历计算一次 **JVP**（$\mathbf{J}\dot{\mathbf{x}}$）。恢复完整梯度需 $\mathcal{O}(P)$ 次遍历，零激活存储。
- **反向模式 AD**：从输出端播下种子 $\bar{\mathcal{L}}=1$，沿 DAG 逆拓扑序传播伴随值 $\bar{v}_i = \partial \mathcal{L} / \partial v_i$，单次遍历计算一次 **VJP**（$\bar{\mathbf{y}}^T \mathbf{J}$）。恢复完整梯度需 $\mathcal{O}(M)$ 次遍历。

深度学习训练的标量损失满足 $P \sim 10^7\text{--}10^{11}$ 而 $M = 1$，因此反向模式以**单次反向扫描**（Baur–Strassen 定理保证反向算术量为前向的常数倍，典型稠密层约 $2\times$ 前向，整体前+反约 $3\times$）完胜前向模式，同时无需物化 $N \times M$ 全雅可比矩阵（例如 $10^5 \times 10^5$ FP32 雅可比矩阵单层就需 **40 GB**）。

### 3.2 四分量训练显存模型与激活检查点权衡

反向模式的真正系统代价不在计算量，而在**前向工作点状态驻留**：线性层权重梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{X}^T \frac{\partial \mathcal{L}}{\partial \mathbf{Z}}$ 必须保存输入激活 $\mathbf{X}$，非线性层需保存前向符号/掩码。完整训练显存由四大部分加分配器开销构成：

$$
M_{\text{total}} = M_{\text{weights}} + M_{\text{gradients}} + M_{\text{optimizer}} + M_{\text{activations}} + M_{\text{allocator}}
$$

其中激活显存随批大小 $B$、层数 $N_L$ 与序列/空间尺寸线性爆炸：

$$
M_{\text{activations}} \approx B \times N_L \times S \times d \times n_{\text{saved}} \times s_{\text{elem}}
$$

![训练总显存占用远超 FP32 权重本身](/assets/images/vol1-07-frameworks/vol1_frameworks_margin_001.svg)

以 **ResNet-50（25.6M 参数，FP32 + Adam，输入 $224 \times 224$）** 为例，显存放大倍数极具冲击力：
- 静态参数相关状态：$M_{\text{weights}} \approx 102.2\,\text{MB}$，$M_{\text{gradients}} \approx 102.2\,\text{MB}$，$M_{\text{optimizer}} \approx 204.5\,\text{MB}$（合计仅 ~0.41 GB）；
- 动态激活状态（BS=64）：$M_{\text{activations}} \approx \mathbf{8\text{--}12\,\text{GB}}$，总训练显存达纯权重的 **$82.3\text{--}121.4\times$**；若盲目将 Batch 扩到 512，激活冲至 **64–96 GB**，直接撑爆 80 GB H100。

| 显存治理手段 | 作用对象 | 显存收益 | 付出的系统代价 |
| :--- | :--- | :--- | :--- |
| **混合精度（`autocast` + `GradScaler`）** | 激活与算子输入 | 激活字节减半（$2\times$）且解锁 Tensor Core 提速 | FP16 需动态 Loss Scaling 防下溢；保留 FP32 主权重 |
| **梯度累积（Micro-batching）** | 批相关激活峰值 | 拆为 $k$ 份微批，激活峰值最高降 $k\times$ | 串行步数增加；不缩减权重/梯度/优化器占用 |
| **激活检查点（Checkpointing）** | 跨层驻留激活 | 仅存分段边界，显存可从 $\mathcal{O}(N_L)$ 降至 $\mathcal{O}(\sqrt{N_L})$ | 反向重跑前向段，约增加 1 次前向计算（总算力 $+33\%$） |
| **`torch.no_grad()` / `.detach()`** | 冻结子树 / 推理区 | 免除整个区域磁带记录与激活保存 | 仅适用无需梯度回传路径；`.detach()` 共享底层存储 |

### 3.3 缓存分配器与碎片化 OOM 机制

直接调用 `cudaMalloc` / `cudaFree` 不仅驱动延迟高，且 `cudaFree` 可能强制全局设备同步排空 GPU 流水线。框架因此内置**缓存分配器（Caching Allocator）**维护预留块池。但在变长序列或生命周期交错场景下，极易发生**外部碎片 OOM**：

- **Reserved（池内已向 CUDA 申请）** $\ge$ **Live（当前活跃张量）** + **Cached/Free（池内空闲可复用块）**；
- 当总空闲量充足（如 6 单位），但被存活小张量切割为不连续的 4 单位 + 2 单位时，一次 6 单位连续分配请求在无扩池/紧缩策略下仍会报错 OOM。
- **诊断铁律**：排查 OOM 时切忌只看 `nvidia-smi`（只反映 Reserved），必须读框架分配器统计（如 PyTorch 的 `allocated_bytes` vs `reserved_bytes` 与 `num_alloc_retries`）区分“真实峰值超限”与“碎片化”。

## 4. 硬件抽象层：张量步幅、52.3× 带宽悬崖与异步流水线

### 4.1 张量步幅与零拷贝视图边界

物理显存永远是一维字节数组。张量元数据头通过 `(data_ptr, shape, stride, dtype, device)` 将高维逻辑坐标映射到线性地址：

$$
\text{byte\_offset}(i_0, \dots, i_{r-1}) = s_{\text{elem}} \sum_{k=0}^{r-1} i_k \cdot \text{stride}[k]
$$

- **行主序（Row-Major）** $2\times 3$ 矩阵步幅为 `[3, 1]`；调用 `.transpose()` 零拷贝生成形状 `(3, 2)`、步幅 `[1, 3]` 的**非连续视图**；
- **性能陷阱**：当下游算子（如 `view()` 展平或仅支持连续布局的 GEMM/Conv 内核）要求连续内存时，必须调用 `.contiguous()` 触发新缓冲区分配与全量字节重排拷贝。同理，视觉模型在 GPU Tensor Core 上往往偏好 **NHWC（通道居后）**以对齐 128 字节连续缓存行事务，布局转换本身也会产生额外显存读写。

### 4.2 带宽悬崖、锁页内存与 CUDA Stream 重叠

![在 H100 上，片上封装的 HBM3 带宽（3.35 TB/s）比主机 PCIe Gen5 x16 链路（64 GB/s）高出 52.3 倍](/assets/images/vol1-07-frameworks/frameworks_bandwidth_hierarchy.svg)

跨存储层级的数据搬运受延迟-带宽公式 $T = L_{\text{lat}} + D_{\text{vol}} / \text{BW}$ 制约。在 H100 节点上，跨级带宽悬崖达到数量级差异：

| 物理链路 | 峰值带宽 | 搬运 4 MB 激活理想耗时 | 相对 HBM3 减速倍数 |
| :--- | :---: | :---: | :---: |
| **HBM3（GPU 片内）** | 3,350 GB/s | $1.2\,\mu\text{s}$ | $1\times$（基准） |
| **NVLink 4.0（GPU 间）** | 450 GB/s 单向（900 GB/s 双向） | $8.9\,\mu\text{s}$ | $7.4\times$ |
| **PCIe Gen5 x16（CPU $\to$ GPU）** | 64 GB/s 单向 | $62.5\,\mu\text{s}$ | **$52.3\times$** |

面对 52.3 倍的主机链路悬崖，框架通过两条硬工程机制掩盖传输时间：

1. **锁页内存（Pinned Memory）+ DMA 引擎**：普通可分页内存可能被 OS 换出，DMA 引擎无法处理缺页中断，因此迫使驱动先同步拷贝到临时锁页缓冲再启动 DMA，无法异步；使用 `pin_memory=True` 锁定物理页后，DMA 引擎直接搬运，配合 `to("cuda", non_blocking=True)` 真正释放主机与流并发能力。
2. **双流异步重叠与细粒度 CUDA Event 同步**：利用 GPU 独立的 SM（计算引擎）与 Copy Engine（拷贝引擎），在 `transfer_stream` 预取下一批数据的同时，在 `compute_stream` 计算当前批，并用 `event.record()` / `event.wait()` 仅在生产者-消费者依赖处精准同步（严禁在热点循环内误留阻塞全卡的 `torch.cuda.synchronize()`）。

![流重叠（Stream Overlap）使稳态周期趋近于计算与传输的较大者，而非两者之和](/assets/images/vol1-07-frameworks/vol1_frameworks_margin_002.svg)

稳态单步耗时随之从串行之和收敛为两者较大值：

$$
T_{\text{steady-state}} \approx \max\!\left(T_{\text{compute}},\; T_{\text{transfer}}\right) \quad \text{vs.} \quad T_{\text{serial}} = T_{\text{compute}} + T_{\text{transfer}}
$$

![Worker 进程填充主机内存预取队列，经由锁页内存（Pinned Memory）通过 DMA 异步送入 GPU](/assets/images/vol1-07-frameworks/vol1_frameworks_margin_003.svg)

向上延伸到主机侧数据喂料，`DataLoader` 通过 `num_workers`（多进程并行解码预处理）、`prefetch_factor`（队列深度吸收 I/O 抖动）与 `pin_memory=True`（直通 DMA 通道）三件套，确保主机供给吞吐始终高于 GPU 消费吞吐（例如 1,000 img/s 的 $224^2 \times 3$ `uint8` 视觉训练需持续 $\ge 150.5\,\text{MB/s}$ 原始喂料带宽；64 张 FP32 图像 38.5 MB 的 PCIe Gen5 带宽下界约 0.6 ms）。

## 5. 模块抽象与单个训练步全链路端到端核算

### 5.1 模块抽象的三大系统职责

在底层张量、流与内核之上，`nn.Module` / Keras Layer / Flax Module 以树形组合提供三项系统治理能力：
1. **自动参数发现与状态分流**：通过拦截属性赋值递归收集可训练 `Parameter` 给优化器，同时以 `Buffer` 隔离非训练持久状态（如 BatchNorm 滑动统计量）——两者随 `.to()` 与 `state_dict()` 一同迁移和序列化，但优化器只更新前者。
2. **根部模式传播**：`.eval()` 递归切换整棵子树的 `training` 标志（控制 Dropout 与 BatchNorm），必须与 `torch.no_grad()`（关闭 autograd 磁带）组合使用于推理。
3. **检查点与非侵入观测**：`state_dict()` 展平树路径实现权重与优化器状态同步断点续训；前/反向模块 Hooks 在不改模型源码的情况下注入激活统计与梯度范数监控。

### 5.2 两层 MNIST MLP 训练步的纸面 Roofline + 调度全账

以两层 MLP（$784 \to 128 \to 10$，BS=32，FP32，H100）的单步训练（`x @ W1 + b1 -> ReLU -> h @ W2 + b2 -> CrossEntropy -> backward -> Adam`）为例，完整演练“打开 Profiler 之前如何纸面算出瓶颈”：

1. **算术量与访存流量核算**（输入 `x` 无需梯度，故省略 `dX` 矩阵乘，总稠密算力为前向的 $2.013\times$）：
   - `x @ W1` 与 `dW1`：各 $2 \times 32 \times 784 \times 128 = 6.42\,\text{MFLOP}$，两读一写流量 $4 \times (32\times 784 + 784\times 128 + 32\times 128) = 0.52\,\text{MB}$，算术强度 $I = \mathbf{12.4\,\text{FLOP/B}}$（仍低于 H100 FP32 拐点 $67/3.35 = \mathbf{20\,\text{FLOP/B}}$）；
   - `h @ W2`、`dW2`、`dh`：各 $81.9\,\text{KFLOP}$，$22.8\,\text{KB}$，$I = \mathbf{3.6\,\text{FLOP/B}}$；
   - `ReLU` 前向：$4.1\,\text{KFLOP}$，$32.8\,\text{KB}$，$I = \mathbf{0.125\,\text{FLOP/B}}$（低于 H100 FP32 拐点 **$160\times$**）；
   - **建模前+反汇总**：$O \approx 13.1\,\text{MFLOP}$，$D_{\text{vol}} \approx 1.2\,\text{MB}$。
2. **三项耗时下界对比**：
   - 理想算力下界：$T_{\text{compute}} = 13.1\,\text{MFLOP} / 67\,\text{TFLOP/s} \approx \mathbf{0.2\,\mu\text{s}}$；
   - 理想访存下界：$T_{\text{memory}} = 1.2\,\text{MB} / 3.35\,\text{TB/s} \approx \mathbf{0.4\,\mu\text{s}}$；
   - 建模主机调度开销：4 次前向 Python 调度 + 1 次 `backward()` C++ 引擎入口（内发 5 个反向内核），共 5 次 Python 调度 + 9 次驱动启动 $= 5 \times 10 + 9 \times 5 = \mathbf{95\,\mu\text{s}}$；
   - **隐藏的优化器访存大头**：FP32 Adam 更新每参数读 4 份（权重、梯度、一阶矩、二阶矩）写 3 份（权重及两矩）共 **28 B/param**，101,770 个参数即搬运 **2.85 MB**——超过整个前反向建模流量之和！
3. **诊断结论**：$R_{\text{overhead}} = 95 / (0.2 + 0.4) \approx \mathbf{158 \gg 1}$，极端**开销受限**。必须依次使用 **增大 Batch Size**（拉高 $T_{\text{hw}}$ 与算术强度）+ **`torch.compile` 融合**（合并逐元素与多张量 Adam 更新）+ **CUDA Graphs**（将全步压为单次提交）。

{% details 自测推导 2：诊断 Batch Size 缩放对两层 MLP 瓶颈态的迁移 %}

**问题**：
保持上述两层 MLP（$784 \to 128 \to 10$，FP32，H100 FP32 算力 $67\,\text{TFLOP/s}$、带宽 $3.35\,\text{TB/s}$）与单步主机调度开销 $95\,\mu\text{s}$ 不变，仅把批大小 $B$ 从 32 扩大到 4,096（放大 $128\times$）。请重新计算第一层矩阵乘 `x @ W1` 的算术强度 $I$，并判断该算子是否跨过了 H100 的 FP32 Roofline 拐点（20 FLOP/B）？此时整步是否仍受限于主机调度？

**参考推导**：
1. 当 $B = 4096$ 时，`x @ W1` 矩阵维度为 $(4096, 784) \times (784, 128)$：
   - 浮点运算量：$O = 2 \times 4096 \times 784 \times 128 = 8.22 \times 10^8\,\text{FLOP} \approx \mathbf{822\,\text{MFLOP}}$；
   - 理想访存字节（FP32，4 字节）：
     $$D_{\text{vol}} = 4 \times (4096 \times 784 + 784 \times 128 + 4096 \times 128) = 4 \times (3{,}211{,}264 + 100{,}352 + 524{,}288) = \mathbf{15.34\,\text{MB}}$$
   - 算术强度：
     $$I = \frac{822 \times 10^6}{15.34 \times 10^6} \approx \mathbf{53.6\,\text{FLOP/B}} > I_{\text{ridge}} (20\,\text{FLOP/B})$$
   - **结论 1**：`x @ W1` 已从访存受限成功跃迁至**计算受限态**！
2. 整步硬件耗时估算（前向+反向 `dW1` 仅这两项大矩阵乘就占 $2 \times 822 = 1.644\,\text{GFLOP}$）：
   - 理想算力时间：$T_{\text{compute}} \approx 1.644\,\text{GFLOP} / 67\,\text{TFLOP/s} \approx \mathbf{24.5\,\mu\text{s}}$；
   - 前反向非线性层 + Adam 访存时间约 $10\text{--}15\,\mu\text{s}$，合计理想 $T_{\text{hw}} \approx 35\text{--}40\,\mu\text{s}$。
   - **结论 2**：尽管 $R_{\text{overhead}}$ 已从 $158$ 骤降至约 $2.4$，但在 128 宽度的极小网络上，即使 Batch 拉到 4,096，**未编译 Eager 模式的 $95\,\mu\text{s}$ 调度开销依然占优**，必须叠加图编译融合或 CUDA Graphs 才能彻底解放 H100。

{% enddetails %}

## 6. 主流框架架构光谱与硬约束选型决策

![即时执行（Eager）默认偏向快速迭代，而 JAX 的追踪函数（Traced Functions）偏向编译器全局优化](/assets/images/vol1-07-frameworks/vol1_frameworks_margin_004.svg)

三大主流框架的长期护城河不在于某次跑分快慢，而在于**“状态住在哪里、图何时诞生、编译器被允许看到什么”**：

| 架构维度 | PyTorch | TensorFlow | JAX |
| :--- | :--- | :--- | :--- |
| **默认执行与捕获路径** | Eager 优先 $\to$ `torch.compile`（字节码捕获 + Inductor） | Eager 前端 $\to$ `@tf.function` 图捕获 + XLA | 纯函数追踪 $\to$ `jax.jit` 直接进入 XLA |
| **自动微分机制** | 动态反向磁带（`grad_fn` 链表） | 捕获图反向微分 | 高阶可组合纯函数变换（`grad`/`vmap`/`shard_map`） |
| **部署与导出重心** | `torch.export` / ONNX / ExecuTorch / TensorRT | SavedModel 中心 $\to$ TF Serving / TFLite / TFLM / TF.js | XLA 原生（TPU/GPU 集群训练研究首选） |
| **第一顺位性能排查项** | Eager 调度税、Graph Break 断裂点 | 算子导出覆盖度与静态图捕获完整性 | 函数副作用泄漏、动态形状触发重追踪编译 |

### 约束优先的框架选型漏斗

面对具体生产项目（例如：纯 CPU 嵌入式 Linux 设备部署固定形状视觉模型，硬指标 p99 $\le 20\,\text{ms}$、峰值内存 $\le 256\,\text{MB}$），切忌陷入“唯榜单论”或“唯流行度论”，应严格执行**两阶段决策漏斗**：

1. **第一阶段：硬约束一票否决（可行性过滤）**
   - **硬件与运行时门槛**：淘汰依赖 GPU 运行时的路径；确认目标 OS 支撑（裸机 MCU 须用无 OS、无堆分配的 TFLM；嵌入式 Linux 可选 ONNX Runtime / TFLite）。
   - **算子覆盖与数值容差**：验证模型全部算子（含控制流静态化与 PTQ/QAT 量化节点）在目标导出链中 100% 受支持且误差在容差内。
   - **实测峰值资源预算**：按**模型 + 运行时 + 工作缓冲**的真实峰值内存与预期并发争用下的 p99 延迟过滤。
2. **第二阶段：软成本排序（工程总拥有成本裁决）**
   - 在全部满足硬约束的幸存路径中（如 PyTorch + ONNX Runtime 的 18 ms / 140 MB 与 TF + TFLite 的 15 ms / 90 MB），**优先选择团队已稳定维护的现有技术栈**——未用上的 3 ms 延迟余量与 50 MB 内存余量，本身不足以抵消引入第二套开发、调试与 CI 导出栈带来的长期维护成本。

<div class="callout" markdown="1">

**架构防锁定清单（Exit-Path Hygiene）**

1. **隔离自定义算子**：将框架专有 C++/CUDA/Triton 算子与核心模型逻辑解耦，并为之预留标准算子回退路径或 ONNX 自定义域规范。
2. **导出验证左移（Shift-Left Export CI）**：从原型第一周起就在 CI 中自动化跑通目标导出格式（ONNX / SavedModel / TFLite / ExecuTorch）与跨后端数值容差校验，而非模型训完后才发现关键算子无法导出。
3. **探索与生产策略分离**：开发调参期坚定使用 Eager 模式缩短人类迭代闭环，进入长训或上线前再打开 `torch.compile` / AOT 引擎并做完整 Graph Break 与 Roofline 剖析。

</div>

{% details 自测推导 3：面向生产环境的框架与运行时架构评审题 %}

**场景**：
某团队要在两类完全不同的产品线上部署神经网络：
- **业务 A**：消费级智能门铃，采用 ARM Cortex-M4F MCU（256 KB SRAM，1 MB Flash，无 Linux OS），运行关键词唤醒 DS-CNN 模型。
- **业务 B**：云端 H100 集群上的 70B 大语言模型在线解码服务（单请求小批量自回归生成），同时团队需频繁在研究分支上迭代新的注意力变体。

请分别给出两条业务线的（1）主导物理限制，（2）开发框架与部署运行时的解耦选型策略，以及（3）核心执行优化手段。

**参考架构分析**：
- **业务 A（智能门铃 MCU）**：
  1. **主导物理限制**：首先是 **256 KB SRAM 内存容量可行性硬边界**，其次是毫瓦级功耗包络。
  2. **框架与运行时选型**：开发期可用 PyTorch/TensorFlow 配合 QAT（INT8 量化感知训练）收敛精度，部署期必须导出至无 OS 依赖、零动态堆分配的微运行时（如 **TensorFlow Lite Micro** 或同等静态竞技场 C/C++ 运行时）。
  3. **核心执行优化**：离线锁定模型用到的算子子集以压缩 Flash 二进制体积，通过静态生命周期分析在固定 **Tensor Arena** 内极致复用激活缓冲区。
- **业务 B（云端 70B LLM 解码服务 + 敏捷研发）**：
  1. **主导物理限制**：解码阶段属于极端**带宽受限**（权重与 KV Cache 流式读取）叠加小批下的**主机调度开销受限**；研发期则受限于人类架构迭代周期。
  2. **执行策略分离**：研发实验分支保持 **Eager 模式**（PyTorch 默认）以零重编译成本快速调试新注意力机制；一旦模型架构定型进入线上部署，切换至编译/推理引擎路径（`torch.compile` + **CUDA Graphs** 或专用 AOT 引擎如 TensorRT-LLM）。
  3. **核心执行优化**：以 **FlashAttention 类融合内核**消灭注意力矩阵 HBM 往返，以 **CUDA Graphs** 消除每步数百次内核启动的主机税，再结合 **FP8/INT4 权重量化**与 **Continuous Batching** 同步压低 $D_{\text{vol}}$ 并提升权重算术强度。

{% enddetails %}
