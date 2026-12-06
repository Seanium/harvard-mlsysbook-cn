![AI 硬件加速微架构全景蓝图：从片外 HBM、共享 L2 到 PE 内部 Tensor Core / Vector / SFU 数据通路](/assets/images/vol1-11-hw-acceleration/cover_hw_acceleration_blueprint_labeled.webp)

> **本指南定位**：本章把全书的 **D·A·M 框架** 推进至最硬核的**机器轴（Machine Axis）**。全篇围绕一条核心物理主线展开——**在现代硅片上，算术极其廉价，数据搬运才是时间与能耗的真正统治者**。我们将以 **ResNet-50（INT8，算力受限灯塔）** 与 **GPT-2 XL（$B=1$ 自回归解码，带宽受限灯塔）** 为双对照轴，从晶体管能耗阶梯、计算微架构、存储带宽锥减，一路推演到 Roofline 拐点穿越、分块容量不等式、编译运行时调度与异构 SoC 功耗立方律。

## 1. 加速器解剖与双层物理上限：Iron Law × Amdahl

![硬件加速在 D·A·M 三维坐标系中聚焦机器轴（Machine Axis）](/assets/images/vol1-11-hw-acceleration/hw_acceleration_dam_locator.svg)

在数据筛选缩小样本量、模型压缩缩小算术量 $O$ 与数据量 $D_{\text{vol}}$ 之后，这些收益有多少能真正兑现到墙钟时间，完全由硬件的 $\text{Seconds/FLOP}$ 决定。一个现代 AI 加速器并不是“主频更高的 CPU”，而是由四大物理部件构成的**操作数喂料机器**：

1. **主机接口（PCIe / NVLink）**：连接 Host CPU 与设备，负责指令下发、异步 DMA 搬运与不支持算子的回退。
2. **片外高带宽内存（HBM / GDDR / LPDDR）**：提供数十 GB 至 TB 级容量，但受限于封装引脚与信号功耗，带宽远低于片上。
3. **片上共享存储（共享 L2 / Unified Buffer）**：在芯片内部拦截片外流量，跨处理单元共享复用张量块。
4. **模块化处理单元（PE，如 GPU SM / TPU Core）**：将私有 L1/Scratchpad、**矩阵单元（Tensor Core / 脉动阵列）**、**向量单元（Vector/SIMT）**与**特殊功能单元（SFU）**紧邻排布。

### 第一性原理推导：为何端到端提速受“双层天花板”夹击？

将 ML 系统铁律（Iron Law）与阿姆达尔定律（Amdahl's Law）联立，可以看到硬件升级面临两道相互独立的上限：

$$
T_{\text{step}} = \underbrace{(1 - f_{\text{parallel}}) T_{\text{base}}}_{\text{外层上限：主机/I/O/发射开销}} + \underbrace{\max\!\left(\frac{O}{R_{\text{peak}}\cdot \eta_{\text{hw}}},\; \frac{D_{\text{vol}}}{\text{BW}}\right)}_{\text{内层上限：路径增益 } G_{\text{accel}} \text{ 受限于算力或带宽}}
$$

$$
\text{Speedup} = \frac{1}{(1 - f_{\text{parallel}}) + \frac{f_{\text{parallel}}}{G_{\text{accel}}}} \le \frac{1}{1 - f_{\text{parallel}}}
$$

以 **NVIDIA H100** 对比无矩阵扩展的参考服务器 CPU（假设 INT8 算力比 $247\times$，本地内存带宽比 $3.35\text{ TB/s} / 200\text{ GB/s} = 16.8\times$）：

| 工作负载（@ H100） | 受加速比例 $f_{\text{parallel}}$ | 主导路径瓶颈 | 有效路径增益 $G_{\text{accel}}$ | 端到端理论加速比 | 真正卡死上限的因素 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **ResNet-50（大 Batch INT8）** | $0.95$ | 算力（矩阵乘） | $247\times$ | $\frac{1}{0.05 + 0.95/247} \approx \mathbf{18.6\times}$ | 5% 未加速数据加载与调度 |
| **GPT-2 XL 解码（误按算力算）** | $0.80$ | *(错误假设)* | $247\times$ | $\approx 4.9\times$ | 严重高估路径增益 |
| **GPT-2 XL 解码（真实带宽约束）** | $0.80$ | **HBM 带宽** | **$16.8\times$** | $\frac{1}{0.20 + 0.80/16.8} \approx \mathbf{4.0\times}$ | 带宽比压缩 $G_{\text{accel}}$ + 20% 采样/主机开销 |

<div class="callout" markdown="1">

**工程铁律 #1**：未加速比例 $(1 - f_{\text{parallel}})$ 并非硬件固有常数，而是由你施加的具体优化干预所定义。仅升级 Tensor Core 只加速计算项，此时搬运与发射开销全部落入 $(1-f)$；只有同步压缩主机开销（CUDA Graph/异步流水）并抬高瓶颈通路（带宽或算力），加速比才能真正向右上角突破。

</div>

---

## 2. 硬件专用化与能耗阶梯：为何数据搬运统治微架构？

登纳德缩放失效与**暗硅（Dark Silicon）**约束封死了通用多核的频率与功耗红利，而前沿模型训练算力需求每 **3.4–6 个月** 翻倍（晶体管密度约 24 个月翻倍）。Google 在 2013 年测算“每天 3 分钟语音搜索即需翻倍全球 CPU 机群”后推出 **TPU v1**（以 $256\times 256$ 8-bit 脉动阵列 + 24 MB 软件管理 Unified Buffer 取代通用控制与缓存，在 6 项生产推理负载上实现 **15–30× 吞吐** 与 **30–80× 能效比**），奠定了 AI 领域专用架构（DSA）的物理范式。

### 45 nm 工艺能耗阶梯（Horowitz 模型定量账本）

| 存储 / 计算事件 | 单事件能耗（45 nm） | 相对 INT8 加法 | 相对 FP32 乘法 | 微架构含义 |
| :--- | :---: | :---: | :---: | :--- |
| **INT8 加法** | $0.03\text{ pJ}$ | $1\times$ | $0.008\times$ | 低精度算术本身几乎“零能耗” |
| **邻近寄存器 L1 访问** | $\sim 0.5\text{ pJ}$ | $17\times$ | $0.14\times$ | 寄存器堆是唯一能全速喂饱乘加阵列的层级 |
| **FP32 乘法** | $3.7\text{ pJ}$ | $123\times$ | $1\times$ | 浮点算术仍位于阶梯底层 |
| **8 KB 片上 SRAM 读取** | $5.0\text{ pJ}$ | $167\times$ | $1.35\times$ | 局部暂存器代价与单次乘法同量级 |
| **片外 DRAM（32-bit 读取）** | **$640\text{ pJ}$** | **21,333×** | **173×** | **128× 于 8 KB SRAM！一切架构设计的头号敌人** |

按字节换算，读取 1 字节 DRAM 与执行 1 次 FP16 运算存在约 **145×** 能耗差距。因此，加速器微架构的核心并非堆砌更多 MAC 逻辑门，而是克服**集成瓶颈（Integration Bottleneck）**：通过 3D 堆叠 HBM、软件管理片上 Scratchpad 与二维空间数据流，让每一个跨越封装边界的字节在片上被复用数十至数百次。

---

## 3. 计算原语与微架构执行单元：SIMD / SIMT / Tensor Core / 脉动阵列

神经网络算子归约到三大计算原语，对应芯片内部三类独立物理通路：

1. **矩阵原语（Matrix）**：GEMM、卷积（经 im2col / implicit-GEMM 降维）、注意力投影与 $QK^T$ 打分——多对多归约，具备二维块复用，是 **ResNet-50** 的绝对主力。
2. **向量原语（Vector）**：偏置广播、ReLU、残差加、LayerNorm 归约、Embedding Gather/Scatter——逐元素或一维归约；RISC-V 向量扩展（RVV）通过 `vsetvli` 实现向量长度无关（VLA）编码。
3. **特殊功能原语（SFU）**：$\exp$、$\log$、$\text{rsqrt}$、$\tanh$/GELU——采用 LUT 查表 + 多项式插值或牛顿迭代硬件实现。**对比**：ResNet-50 推理时 BatchNorm 折叠进卷积权重且仅用 ReLU，几乎不碰 SFU；**GPT-2 XL** 每步每头都要做全序列 Softmax 与前馈 GELU，SFU 负载随序列长度 $S$ 持续攀升。

### 五代计算微架构深度对比矩阵

| 执行模型 | 核心调度单元 | 如何隐藏访存延迟 | 寄存器 / 端口压力 | 典型硬件与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **标量 / 超标量 CPU** | 单指令流 + 乱序 ROB | 多级大缓存 + 硬件预取 | 极低并行度，控制能耗占比极高 | 不规则控制流、NMS、小批量低延迟分支逻辑 |
| **宽 SIMD（AVX-512 / SVE）** | 128–512 bit 显式向量寄存器 | 仍受制于 CPU 缓存与 ROB | 缓存缺失时整条流水线冻结；分支需掩码串行 | CPU 侧向量化前/后处理、轻度推理 |
| **GPU SIMT（CUDA Core）** | 32 线程锁步 **Warp** | 静态划分大寄存器堆，**零开销 Warp 切换** | 每条标量 `fma` 都读寄存器堆，易打满发射与读端口；怕 **Warp 分化** | 逐元素核函数、归约、自定义非规则并行计算 |
| **GPU Tensor Core** | Warp 级块指令 `mma.sync` | 继承 SIMT 并发 + 异步全局到共享内存拷贝 | **单指令读片段一次、内部复用多次**；要求维度 8/16 对齐 | NVIDIA Volta → Hopper/Blackwell 稠密与 2:4 稀疏 GEMM |
| **二维脉动阵列（Systolic）** | $N\times N$ 紧耦合 MAC 网格 | 片上 Unified Buffer 预取 + 边缘流式供料 | **彻底消除中间部分和往返寄存器堆**；最怕维度不齐与零复用 | Google TPU v1–v5（v4 为 $128\times 128$ BF16，16,384 MAC/cycle） |

### 微架构定量拆解：Tensor Core PTX 与 脉动阵列复用

**1. Tensor Core 指令级拆解（`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`）**
- 单条 Warp（32 线程）同步指令完成 $[16\times 16] \times [16\times 8] + [16\times 8]$ 的混合精度乘加（FP16 输入，FP32 累加）。
- 每线程 32-bit 寄存器打包 2 个 FP16：
  - `{a0..a3}`（4 寄存器/线程）$\Rightarrow 32 \times 8 = 256$ 元素（$16\times 16$ 矩阵 $\mathbf{A}$）；
  - `{b0, b1}`（2 寄存器/线程）$\Rightarrow 32 \times 4 = 128$ 元素（$16\times 8$ 矩阵 $\mathbf{B}$）；
  - `{c0..c3}` / `{d0..d3}`（4 寄存器/线程）$\Rightarrow 32 \times 4 = 128$ 个 FP32 累加器。
- **收益**：1 条指令退休 $16\times 8\times 16 = \mathbf{2{,}048\text{ MACs}}$，等价于替代每线程 **64 条**标量 `fma`，一举解放指令发射带宽与寄存器堆读端口。

**2. 脉动阵列能耗复用账本（$128\times 128$ 网格 vs 朴素 DRAM 流）**
- 朴素无复用基线：每次 MAC 需 3 读（$A, B, C$）+ 1 写（$C$）= 4 次 DRAM 访问 $\Rightarrow 4 \times 640 + 1 = \mathbf{2{,}561\text{ pJ/op}}$。
- $128\times 128$ 脉动阵列：边缘加载 $A, B$ 一次并脉冲穿越 128 个 PE $\Rightarrow \frac{2}{128} \approx 0.016$ 次 DRAM 访问/MAC $\Rightarrow 0.016 \times 640 + 1 \approx \mathbf{11\text{ pJ/op}}$，单靠空间局部性即斩获 **232.8×** 能效优势。

**3. 低精度与 2:4 结构化稀疏数据通路**
- **跨精度峰值膨胀**：H100 FP32 CUDA Core 仅 **67 TFLOP/s** → FP16 Tensor Core **989 TFLOP/s**（~15×）→ FP8/INT8 **1,979 TFLOP/s / TOPS**（再翻倍）→ Blackwell B200 FP4 达 **9 PFLOP/s（稠密）/ 18 PFLOP/s（稀疏）**。窄格式一方面缩小乘法器面积、一方面减少流量，但累加器仍需宽位宽（FP32/INT32）防止溢出。
- **2:4 结构化稀疏机制**：每 4 个连续权重强制保留恰好 2 个非零值 + 4-bit 索引元数据（每非零值 2-bit）。硬件 MUX 依据索引从稠密激活 4 元组中直接挑出匹配的 2 个激活送入乘法器，跳过零乘，实现标称 **2× 算力**。对比非结构化稀疏（CSR 间接索引导致非合并访存与负载偏斜），规整的 2:4 是目前硅片可高效硬件化的黄金折中。

---

## 4. 存储层级、带宽锥减与不规则访存诊断

### 张量的一生：H100 上的物理时空能耗标尺

追踪 ResNet-50 Stage-2 卷积输出激活图（$56\times 56\times 64$：单图 INT8 = **201 KB**，FP16 = **401 KB**；$B=32$ INT8 = **6.4 MB**）在 H100 各层级的物理表现：

| 存储层级（NVIDIA H100） | 容量参考 | 典型访问延迟 | 能耗量级（45 nm 参考） | 对 ResNet-50 激活图的关键影响 |
| :--- | :---: | :---: | :---: | :--- |
| **寄存器堆（Registers）** | 每 SM 256 KB（跨线程静态切分） | 数周期 | $\sim 0.1\text{ pJ}$ | Tensor Core 直接取数；单线程占太多会压低 Occupancy |
| **Shared Memory（Scratchpad）** | 每 SM **228 KB** | **~17 ns** | $\sim 0.5\text{–}5\text{ pJ}$ | **相变点**：INT8 单图（201 KB）整张装得下，FP16（401 KB）装不下！ |
| **片上共享 L2 Cache** | 全芯片共享 **50 MB** | **~150 ns** | 低于片外一个量级 | 足以装下整个 $B=32$ INT8 激活图（6.4 MB），衔接相邻核函数 |
| **片外 HBM3** | 80 GB（3.35 TB/s） | **~273 ns**（100+ 周期） | **~160 pJ/B**（单图 32.1 μJ） | 行激活与协议开销主导（非毫米级光速传播 ~130 ps）；需高并发隐藏延迟 |

### 节点级带宽锥减（Bandwidth Taper）

![随着数据离计算核心越来越远，带宽从 HBM 经 NVLink、PCIe 到跨机网络呈断崖式衰减](/assets/images/vol1-11-hw-acceleration/vol1_hw_acceleration_margin_002.svg)

$$
\underbrace{\text{HBM3 (3,350 GB/s)}}_{\text{1× 基准}} \;\gg\; \underbrace{\text{NVLink (900 GB/s 双向)}}_{\sim 0.27\times} \;\gg\; \underbrace{\text{PCIe Gen5 (64 GB/s)}}_{\sim 0.019\times\text{（52× 悬崖！）}} \;>\; \underbrace{\text{Network (50 GB/s)}}_{\sim 0.015\times}
$$

- **主机传输隐藏法则**：使用 Pinned Host Memory + 异步 DMA 双缓冲，仅当 $T_{\text{compute}} \ge T_{\text{transfer}}$ 时跨 PCIe 拷贝才被完全掩盖；Unified Memory 的按需缺页中断极易引发 PCIe 页面抖动，生产高吞吐场景应避免依赖。

### 不规则访存的三种独立失效模式（切勿混为一谈！）

DLRM 嵌入表查表、非结构化 CSR 稀疏与 MoE 动态路由会击穿缓存与预取，但它们背后存在三种完全不同的硬件瓶颈，**仅看 Cache Hit Rate 无法区分**：

| 失效模式 | 物理症状与 Profiler 特征 | 根因机制 | 有效工程解法（与无效操作） |
| :--- | :--- | :--- | :--- |
| **1. 空间利用率低（扇区浪费）** | 有效载荷字节 / 实际传输字节 极低；HBM 带宽虚高 | 离散请求跨越多条缓存行/扇区（如读 4 个 4 B 离散字却拉回 4 个 16 B 扇区，有效率 25%） | **有效**：数据打包、内存合并布局重排、分块<br>**无效**：单纯增大算力 |
| **2. 依赖地址链串行化** | 漫长 Memory Stall，但实测 HBM 带宽**远未打满** | 指针/索引必须先返回才能算出下一跳地址，在途并发请求数（MLP）枯竭 | **有效**：改用结构化稀疏去除间接寻址、软件预取、指令重排<br>**无效**：**加高 HBM 带宽救不了串行延迟！** |
| **3. 动态负载不均衡** | 部分 SM/PE 队列过长，其余单元早早空闲 | MoE 路由热点或稀疏行非零元数方差过大，木桶效应 | **有效**：容量因子限制、动态负载均衡调度与重切分<br>**无效**：**扩容缓存救不了偏斜路由！** |

---

## 5. 性能边界与 Roofline 深度剖析（含交互实验室）

![Roofline 模型拐点：低算术强度落于带宽斜坡，高算术强度撞上算力屋顶](/assets/images/vol1-11-hw-acceleration/hw_acceleration_roofline_elbow.svg)

Roofline 模型将算子算术强度 $I = O/D_{\text{vol}}$ 与目标路径的**硬件拐点** $I_{\text{ridge}} = R_{\text{peak}}/\text{BW}$ 直接对撞：

$$
R_{\text{attain}} = \min\!\left(R_{\text{peak}},\; \text{BW}\times I\right), \qquad \text{BW}_{\text{req}} = \frac{R_{\text{ops}}}{I}
$$

你可以拖动下方交互实验室的滑块，实时验证不同运算量 $O$、搬运量 $D$ 与加速器规格（例如切换 A100 `312 TF / 2.04 TB/s`、H100 FP16 `989 TF / 3.35 TB/s`、H100 INT8/FP8 `1979 TF / 3.35 TB/s`）下的瓶颈相变与理论利用率上限：

<div data-widget="mlsys-iron-law"></div>

### 跨代拐点抬升与“INT8 反向穿越拐点”现象

2017–2024 年间，NVIDIA 旗舰卡稠密 FP16 算力暴增 **18×**，带宽仅增 **8.9×**，导致 FP16 拐点从 **V100（139）→ A100（153）→ H100（295.2）** 翻倍抬升（B200 约 **281**）。全行业 53 款加速器相对 TPU v2 更是呈现 **55× 算力 vs 11× 带宽** 的剪刀差。这导致两大反直觉的工程现象：

1. **跨代升级利用率塌缩**：一个 $I = 200\text{ FLOP/byte}$ 的核函数在 A100 上（$200 > 153$）满载跑在 312 TFLOP/s 屋顶；原样搬到 H100 后（$200 < 295.2$）跌落至带宽斜坡（上限 670 TFLOP/s，仅 67.7% 峰值），峰值算力虽翻了 3.2×，实际理想提速仅 **2.1×**。
2. **INT8 量化反把算力受限层拉成带宽受限层（Ridge Crossing）**：
   - 在 H100 上启用 INT8，算力屋顶翻倍至 1,979 TOPS，带宽仍为 3.35 TB/s，因此**拐点从 295.2 暴涨至 590.7 FLOP/byte**。
   - 考察 ResNet-50 Stage-3 $3\times 3$ 卷积（$B=32, C=128, 28\times 28$，7.4 GFLOP）：
     - **全 FP16**：流量 = 6.4 MB（入）+ 0.3 MB（权重）+ 6.4 MB（出）= 13.1 MB $\Rightarrow I = \mathbf{563.1} > 295.2$（**算力受限**）。
     - **全 INT8（权重+激活皆 8-bit）**：流量减半至 6.55 MB $\Rightarrow I = \mathbf{1{,}126} > 590.7$（**稳居算力受限，兑现 2× 提速**）。
     - **混合陷阱（INT8 权重 + FP16 激活）**：由于激活占总流量 97.7%，权重减半几乎不减总字节（12.95 MB）$\Rightarrow I$ 仅升至 **569 < 590.7**，**反而跌穿 INT8 拐点变成带宽受限！**

### 全章典型算子在 H100（3.35 TB/s）上的 Roofline 定量坐标

| 算子与配置 | 运算量 $O$ | 流量 $D_{\text{vol}}$ | 算术强度 $I$ | H100 对应拐点 | 可达上限 $R_{\text{attain}}$ | 峰值利用率上限 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-2 XL QKV 投影（Prefill $B=8, S=1024$）** | 125.8 GF | 120.2 MB | **1,046.7** | 295.2 (FP16) | **989 TFLOP/s** | **100%（算力受限）** |
| **ResNet-50 Stage-3 $3\times 3$（$B=32$, 全 INT8）** | 7.4 GOP | 6.55 MB | **1,126** | 590.7 (INT8) | **1,979 TOPS** | **100%（算力受限）** |
| **ResNet-50 Stage-3 $3\times 3$（$B=32$, FP16）** | 7.4 GF | 13.1 MB | **563.1** | 295.2 (FP16) | **989 TFLOP/s** | **100%（算力受限）** |
| **ResNet-50 Stage-2 $1\times 1$ 升维（$B=32$, FP16）** | — | — | **51** | 295.2 (FP16) | 170.9 TFLOP/s | 17.3%（带宽受限） |
| **ResNet-50 分类头 FC（$B=32$, FP16）** | 131.1 MF | 4.3 MB | **30.5** | 295.2 (FP16) | 102.3 TFLOP/s | 10.3%（带宽受限） |
| **GPT-2 XL LayerNorm（$B=8, S=1024$, FP16）** | 104.9 MF | 52.4 MB | **2.0** | 295.2 (FP16) | 6.7 TFLOP/s | 0.7%（极度带宽受限） |
| **GPT-2 XL 解码（$B=1$, 1.5B FP16）** | 3 GF/tok | 3 GB/tok | **1.0** | 295.2 (FP16) | 3.4 TFLOP/s | **0.3%**（单 Token 下界 **0.90 ms**） |
| **GPT-2 XL Softmax（$B=8, S=1024$, FP16）** | 629.1 MF | 838.9 MB | **0.75** | 295.2 (FP16) | 2.5 TFLOP/s | 0.25%（FlashAttention 靶心） |

对全连接层 $(B\times d_{\text{in}})\times (d_{\text{in}}\times d_{\text{out}})$（FP16），当权重流量主导时 $I \approx B$：以 $d=2048$ 为例，$B=1 \to I\approx 1$，$B=32 \to I\approx 31$，直至 $B=512$ 方达 $I=341.3$ 跨过 H100 拐点——这就是动态批处理（Dynamic Batching）提升推理吞吐的数学根源。

{% details 自测推导 1：70B 大模型解码带宽下界与 INT4 量化收益 %}
**题目**：一颗 70B 参数的稠密模型（FP16 权重占 140 GB）部署在聚合 HBM 带宽为 **1 TB/s**（例如多卡切分后的有效单卡等效或受限带宽节点）的平台上执行 $B=1$ 自回归解码，延迟 SLA 要求单 Token 时间（TPOT）$\le 50\text{ ms}$。
1. 在 FP16 权重流式读取下，理想单 Token 延迟下界是多少？能否满足 50 ms SLA？
2. 若将权重量化为 **INT4（0.5 字节/参数）**，权重搬运下界降为多少？真实端到端 TPOT 还会包含哪些被简化模型忽略的项？

**分步推导**：
1. **FP16 权重流式下界**：
   $$T_{\text{token, FP16}} = \frac{D_{\text{vol}}}{\text{BW}} = \frac{140\text{ GB}}{1{,}000\text{ GB/s}} = \mathbf{140\text{ ms/token}}$$
   $140\text{ ms} \gg 50\text{ ms}$，在 FP16 下即使算力无限大、零通信开销也**绝对无法满足 SLA**。
2. **INT4 权重流式下界**：
   量化为 INT4 后权重体积缩减 $4\times$ 至 $D_{\text{vol}} = 35\text{ GB}$：
   $$T_{\text{token, INT4}} = \frac{35\text{ GB}}{1{,}000\text{ GB/s}} = \mathbf{35\text{ ms/token}} < 50\text{ ms}$$
   此时权重读取本身低于 50 ms 预算，留下 15 ms 余量。
3. **真实端到端还必须扣除的开销**：
   - 长上下文下的 **KV Cache 读取流量**（随序列长度 $S$ 线性增长，长文本时甚至反超权重流量）；
   - 多卡张量并行（TP）每层两次 **AllReduce 集合通信延迟**；
   - INT4 反量化计算开销、非融合逐元素核函数与核函数启动延迟；
   - 实测 HBM 有效持续带宽通常仅达标称峰值的 75%–85%。
{% enddetails %}

---

## 6. 硬件映射四件套：驻留、分块、布局与融合

![单级存储的组合映射空间爆炸：放置 $4^5=1,024$、循环顺序 $7!=5,040$、并行化 $6!/3!=120$](/assets/images/vol1-11-hw-acceleration/vol1_hw_acceleration_margin_003.svg)

面对 7 层卷积循环单级存储就高达 $7!=5,040$ 种排序、跨多级存储达 $(n_{\text{loops}}!)^{N_{\text{mem}}}$ 与 $4^{15}$ 种放置的组合爆炸，编译器通过四大规范化杠杆将搜索收敛为可解工程问题：

### 杠杆一：驻留数据流（Stationary Dataflows）

最内层循环保持下标不变的张量钉在片上寄存器/SRAM，其余二者流式经过：
- **权重驻留（WS）**：固定权重，流式输入与部分和。适合小卷积核高空间复用（如 $16$ 个 $3\times 3$ 滤波器扫 $8\times 8$ 输入：WS 仅 144 次权重读 vs 寄存器溢出的 OS 需 5,184 次，**36× 流量差**）。
- **输出驻留（OS）**：固定高精度部分和累加器，写回仅一次。适合宽扇入全连接与注意力投影。
- **输入驻留（IS）**：固定输入激活，流式多组权重（如同一 Token 激活同时喂给 Q/K/V 投影）。
- **行驻留（RS，Eyeriss）**：将卷积核行与输入特征图行协同锚定，兼顾多维复用。

### 杠杆二：分块（Tiling）、容量不等式与边缘悬崖

![维度超出硬件分块宽度 1 个元素（128 → 129）即触发边缘惩罚，沿该轴利用率断崖跌至 ~50%](/assets/images/vol1-11-hw-acceleration/vol1_hw_acceleration_margin_001.svg)

1. **分块容量硬不等式**（FP16 操作数 2 B + FP32 累加器 4 B，统一局部存储单缓冲）：
   $$2 M_{\text{tile}} K_{\text{tile}} + 2 K_{\text{tile}} N_{\text{tile}} + 4 M_{\text{tile}} N_{\text{tile}} \le C_{\text{local}}$$
   - 若开启**双缓冲（Double Buffering）**掩盖预取延迟，操作数项系数翻倍为 $4 M_t K_t + 4 K_t N_t + 4 M_t N_t \le C_{\text{local}}$。
   - 在真实 GPU 上需**分仓检验**：Shared Memory 容量检验操作数块（兼防 Bank Conflicts），寄存器堆容量检验累加器与片段（兼保 SM Occupancy）。
2. **边缘惩罚（Fringe Penalty）公式**：在宽度为 $W$ 的固定物理阵列（如 TPU $128\times 128$）上，当维度 $D$ 不整除 $W$ 时，有效利用率跌至：
   $$\eta_{\text{1D}} = \frac{D}{\lceil D/W \rceil \cdot W}, \qquad \eta_{\text{2D}} = \frac{M \cdot N}{\lceil M/W \rceil \lceil N/W \rceil W^2}$$
   $128 \to 129$ 导致单维利用率腰斩至 $129/256 \approx 50.4\%$，二维 $129\times 129$ 暴跌至 **25.4%**——这是深度学习隐藏维/通道数/词表大小严格对齐 64/128/256 倍数的底层物理原因！
3. **脉动阵列时间偏斜（Time Skew）**：权重驻留网格中第 $r$ 行输入必须比第 0 行晚 $r$ 个周期进入，保证横向传播的激活 $A_{i,r}$ 与纵向累加的部分和在物理坐标 $(r, c)$ 处对应完全相同的归约下标 $r$。

### 杠杆三：内存高效布局（NHWC vs. NCHW）

- **NHWC（Channels-Last）**：同像素所有通道内存紧邻，完美匹配 Tensor Core 卷积（沿输入通道归约）整块加载与 CPU SIMD 向量化，避免运行时隐式转置白耗带宽。
- **NCHW（Channels-First）**：单通道空间像素连续，适配传统按 $(H, W)$ 并行以触发 GPU **内存合并（Coalescing）**的旧 FP32 核函数。

### 杠杆四：核函数融合（Kernel Fusion）与寄存器盈亏平衡

- **收益**：对 $k$ 个连续逐元素算子链，融合把中间张量留在寄存器/SRAM，理想外部读写流量缩减约 $k\times$（如 3 算子链省 $3\times$），且减少核函数启动次数。
- **两大硬约束**：
  1. **归约截断**：训练态 BatchNorm 等跨 Batch 归约会打断单遍流；GEMM/Conv 通常只融合后续逐元素 **Epilogue**（Bias + ReLU/GELU + Requantization）。
  2. **寄存器溢出临界点**：过度融合使单线程寄存器需求超限，触发向本地显存（DRAM 支撑）的 **Register Spilling** 或把 Occupancy 压垮至无法隐藏延迟，反而引发负优化。

{% details 自测推导 2：双缓冲分块容量核算与边缘惩罚对比 %}
**题目**：某加速器单个计算核拥有 **128 KB（131,072 字节）** 软件管理片上 SRAM，用于同时存放 FP16（2 B）的 $\mathbf{A}$ 块、$\mathbf{B}$ 块以及 FP32（4 B）的 $\mathbf{C}$ 累加块。
1. 检验方形分块 $M_t = N_t = K_t = 128$ 在**单缓冲**与**双缓冲（$\mathbf{A}, \mathbf{B}$ 双缓冲，$\mathbf{C}$ 单缓冲）**下是否分别合法？
2. 若需启用双缓冲，同时保持 $M_t = N_t = 128$ 以匹配底层 $128\times 128$ 脉动阵列，最大允许的 $K_t$ 是多少？

**分步推导**：
1. **单缓冲检验**（$M_t = N_t = K_t = 128$）：
   - $\mathbf{A}$ 块：$2 \times 128 \times 128 = 32{,}768\text{ B} = 32\text{ KB}$
   - $\mathbf{B}$ 块：$2 \times 128 \times 128 = 32{,}768\text{ B} = 32\text{ KB}$
   - $\mathbf{C}$ 块：$4 \times 128 \times 128 = 65{,}536\text{ B} = 64\text{ KB}$
   - 合计：$32 + 32 + 64 = \mathbf{128\text{ KB}} \le 128\text{ KB}$，**单缓冲恰好装满**（但未给其他状态留余量）。
2. **双缓冲检验**（$M_t = N_t = 128$）：
   - $\mathbf{C}$ 块已占满 $64\text{ KB}$，剩余给双缓冲 $\mathbf{A}, \mathbf{B}$ 的空间仅剩 $128 - 64 = 64\text{ KB} = 65{,}536\text{ B}$。
   - 双缓冲操作数需求：$2 \times (2 M_t K_t + 2 K_t N_t) = 4 (128 + 128) K_t = 1{,}024 K_t\text{ B}$。
   - 令 $1{,}024 K_t \le 65{,}536 \implies K_t \le \mathbf{64}$。
   - 因此启用双缓冲时必须将归约分块 $K_t$ 从 128 减半至 **64**，以空间换时间（计算与预取重叠），在总容量约束内平衡延迟隐藏与局部复用。
{% enddetails %}

---

## 7. ML 编译器五阶段流水线与运行时三维诊断

### 为何 ResNet-50 $B=1$ 编译提速 10.6×，而 INT8 几乎纹丝不动？

- **实测/建模数据（H100 @ $B=1$）**：Eager 框架（174 个核函数逐次 Python 发射）耗时 **3.53 ms** $\xrightarrow{\text{图编译融合为 56 核函数 + 整图下发}}$ 编译 FP16 引擎仅 **0.33 ms（10.6× 提速）**。
- **物理根因**：单图 ResNet-50 运算量仅 8.2 GFLOP，在 H100 上 FP16 算术下界为 **8 μs**、INT8 为 **4 μs**。即便编译后，$0.33\text{ ms} = 330\text{ μs}$ 仍远大于算术时间——$B=1$ 延迟被牢牢按在**固定发射与调度开销地板**上，将算术从 8 μs 砍到 4 μs 对 330 μs 几乎不可见。

### ML 编译五阶段与运行时核心机制

| 阶段 / 层级 | 核心动作 | 关键系统机制与踩坑点 |
| :--- | :--- | :--- |
| **1. 图优化** | 算子融合、BN 常量折叠、布局传播、内存感知拓扑重排 | 在丢失张量语义前完成；消除中间 HBM 往返与冗余转置 |
| **2. 核函数选择** | 规则启发 / 代价模型 / 自动调优（AutoTVM, Ansor, TensorRT） | 对 INT8 ResNet-50，必须选中带 **Requantization Epilogue** 的核函数保持层间 8-bit |
| **3. 内存规划** | 全局布局统一、**活跃期分析（Liveness）** 缓冲复用、片上分块参数 | 生命周期不重叠的激活共享物理显存偏移，压低峰值显存 |
| **4. 计算调度** | SM/阵列切分、无依赖分支并发、多 Stream 异步 DMA 重叠 | 避免核函数空泡，确保计算完全掩盖拷贝 |
| **5. 代码生成** | 发射专用矩阵扩展指令（PTX `mma.sync` / Intel AMX） | 严防退化为普通标量/向量指令损失一个数量级性能 |
| **6. AI 运行时** | Arena 显存池、**Optimization Profiles**、Tactics（GEMV vs GEMM, **Split-$K$**） | 避免 `cudaMalloc` 同步；Split-$K$ 需额外 Workspace 显存存部分和；严守 TDP（A100 SXM 400 W vs PCIe 300 W） |

### 低利用率核函数的 Profiler 三维判别树

看到低 TFLOP/s 切忌盲目优化，打开 Nsight Systems / Compute 时间线按三类特征秒级定位：

1. **连续核函数 + HBM 带宽逼近天花板** $\implies$ **真·带宽受限** $\implies$ 做核函数融合、低精度量化、增大 Batch。
2. **核函数持续运行 + 严重 Load Stall + HBM 带宽远低于上限** $\implies$ **依赖延迟受限（MLP 不足）** $\implies$ 消除间接寻址、加强预取、提高并发度（**加带宽无效！**）。
3. **短核函数间充斥大量 GPU 空闲缝隙** $\implies$ **主机发射瓶颈（Launch Bound）** $\implies$ 启用 CUDA Graph 整图捕获与算子融合（**换更快 GPU 无效！**）。

---

## 8. 尺度两端：多卡通信边界、异构 SoC 功耗立方律与选型决策

### 向上扩展：超越单卡的通信账单

从 Chiplet/Wafer-Scale 到节点内 NVLink（数据/模型并行）再到跨节点 InfiniBand，每跨出一层通信边界，带宽再跌一个台阶。节点内切分矩阵乘的核心判据是**算力/显存收益 > 暴露通信时间**。例如 8 卡节点执行 Ring AllReduce 同步 1 GB 梯度（每卡收发 $1.75\times$ 载荷，在单向 300 GB/s NVLink 上需 **5.83 ms**），若单步计算仅 50 ms 且未重叠，通信直接吃掉 11.7%，8 卡加速比跌至 **7.2×（效率 89.6%）**。

### 向下极致：异构 SoC 的热包络与立方律

无风扇手机/边缘设备持续热设计功耗仅 **3–5 W**，芯片将 CPU、GPU、DSP、NPU 集成在同一硅片并共享 **LPDDR 统一内存**：
- **CMOS 功耗立方律与 DVFS**：
  $$P_{\text{total}} = \alpha C V^2 f + I_{\text{leak}} V, \qquad V \propto f \implies P_{\text{dynamic}} \propto f^3$$
  主频翻倍导致动态功耗暴增 **8×**！这解释了为何 NPU/TPU 采用“低主频 + 海量并行阵列”，以及热节流时**绝不能把张量任务从高能效 NPU 切回低能效 CPU**（否则发热量更大）。
- **端侧三大隐性杀手**：
  1. **不支持算子引发 CPU/NPU 乒乓回退**，每次跨越都要付 **Cache Flush（写回 DRAM）+ Cache Invalidate（作废缓存）** 的昂贵同步账单；
  2. **共享 LPDDR 优先级抢占**：相机 ISP 与屏幕显示抢占最高总线优先级，直接拉长端侧 LLM 解码延迟；车载安全感知必须做硬件带宽隔离；
  3. **多引擎切分净收益测试**：目标检测 `MobileNetV2 (NPU) → NMS (CPU) → 渲染 (GPU)` 仅在算力收益大于布局转换（NHWC ↔ NCHW）与同步开销时才成立。

### 五大灯塔模型选型决策矩阵与单请求碳账本

| 灯塔模型 | 原生瓶颈区间 | 单卡 H100 真实瓶颈 | 硬件采购第一优先级 | 典型误判陷阱 |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet-50** | 算力受限 | 大 Batch 算力（小 Batch 发射地板） | 受支持 INT8 矩阵算力 + 编译器融合 | 以为 INT8 能压低 $B=1$ 延迟 |
| **MobileNetV2** | 算力受限（手机端） | 启动开销与深度卷积带宽 | 端侧低功耗 NPU（TOPS/W 与算子覆盖） | 搬上数据中心大卡反而效率低下 |
| **GPT-2 XL（解码）** | 带宽受限 | **HBM 显存带宽** | **显存带宽 / 美元** + 低比特量化 | 为 $B=1$ 解码买高算力卡（A100 vs T4 每美元天花板持平！） |
| **DLRM** | 容量受限 | **显存容量（100 GB > 80 GB）** | 显存容量与高随机访存带宽/互联 | 盲目看稠密 GEMM FLOP/s |
| **KWS（语音唤醒）** | 功耗受限 | H100 严重过剩 | 毫瓦级 DSP / 微控制器（如 Cortex-M + Ethos-U） | 忽视常驻待机漏电与电池寿命 |

<div class="callout" markdown="1">

**工程铁律 #2（选型与碳效终极法则）**：永远用 **“总成本（或日均总能耗）÷ 瓶颈资源上的实测有效交付吞吐”** 做采购决策，绝不用“标称单价 ÷ 纸面峰值 FLOP/s”。例如日均 10 亿次推理服务中，单台 NPU 服务器功耗（200 W）虽是 CPU 服务器（100 W）的 2 倍，但凭借 10× 有效吞吐（1,000 vs 100 req/s，80% 冗余上限下仅需 15 台 vs 145 台），单请求能耗从 **1.2528 J/req** 暴降至 **0.2592 J/req**，年减排运维 CO₂ 约 **43.2 吨**。

</div>

{% details 自测推导 3：综合架构会诊——为何换卡升级反而未达预期？ %}
**题目**：某团队将一套在线 Transformer 推理服务从 NVIDIA T4（FP16 峰值 65 TFLOP/s，显存带宽 320 GB/s）迁移至 NVIDIA A100（FP16 峰值 312 TFLOP/s，显存带宽 2,040 GB/s），A100 的云实例单价是 T4 的 **6 倍**。业务场景为严格低延迟约束下的 $B=1$ 稠密线性层解码（$d_{\text{in}} = d_{\text{out}} = 2048$，FP16）。
1. 分别计算两张卡的 FP16 硬件拐点 $I_{\text{ridge}}$；
2. 计算该层在 $B=1$ 与 $B=256$ 时的近似算术强度 $I$；
3. 计算 $B=1$ 时两张卡的理论可达算力与**每美元性价比比值**，并给出架构改进建议。

**分步推导**：
1. **硬件拐点**：
   - T4：$I_{\text{ridge, T4}} = \frac{65\text{ TFLOP/s}}{0.32\text{ TB/s}} = \mathbf{203.1\text{ FLOP/byte}}$
   - A100：$I_{\text{ridge, A100}} = \frac{312\text{ TFLOP/s}}{2.04\text{ TB/s}} = \mathbf{152.9\text{ FLOP/byte}}$
2. **工作负载算术强度**（由 $I = \frac{2 B d^2}{2 B d + 2 d^2 + 2 B d} = \frac{B d}{d + 2B}$）：
   - $B = 1$：$I = \frac{1 \times 2048}{2048 + 2} \approx \mathbf{1.0\text{ FLOP/byte}}$（两张卡上均极端带宽受限！）
   - $B = 256$：$I = \frac{256 \times 2048}{2048 + 512} = \mathbf{204.8\text{ FLOP/byte}}$（同时跨过 T4 与 A100 拐点，进入算力受限！）
3. **$B=1$ 可达算力与每美元性价比**：
   - T4：$R_{\text{attain, T4}} = 320\text{ GB/s} \times 1.0 = \mathbf{0.32\text{ TFLOP/s}}$
   - A100：$R_{\text{attain, A100}} = 2{,}040\text{ GB/s} \times 1.0 = \mathbf{2.04\text{ TFLOP/s}}$
   - 性能比：$\frac{2.04}{0.32} = \mathbf{6.375\times}$（恰好等于带宽比！A100 领先 4.8× 的峰值算力**零贡献**）。
   - 每美元吞吐比：$\frac{6.375}{6} \approx \mathbf{1.06\times}$——多花 6 倍租金，每美元交付算力几乎与 T4 持平！
4. **架构破局建议**：
   - 若必须维持 $B=1$ 超低延迟：优先采用 **INT8/INT4 权重量化** 直接将 $D_{\text{vol}}$ 砍半或砍至 $1/4$，或引入**投机解码（Speculative Decoding）**把单步验证变成多 Token 并行小批量矩阵乘；
   - 若 SLA 允许毫秒级排队：启用 **Continuous / Dynamic Batching** 将有效 $B$ 推高至数十乃至上百，方可释放 A100 的高算力与性价比红利。
{% enddetails %}
