![模型压缩架构蓝图全景](/assets/images/vol1-10-model-compression/cover_model_compression_blueprint_labeled.webp)

<div class="callout" markdown="1">
**架构师导读：用铁律与硅契约统摄全章**

本章的本质不是罗列“剪枝、蒸馏、量化”的算法技巧，而是回答一个硬核系统问题：**给定目标硬件固定的物理边界（容量 $M_{\text{cap}}$、带宽 $\text{BW}$、峰值算力 $R_{\text{peak}}$、热包络 $P_{\text{TDP}}$），如何重塑计算图的结构、数值表示与底层内核，使推理落入部署预算？**

把整章映射到机器学习系统铁律（Iron Law）：

$$
T_{\text{infer}} = \max\!\left(\frac{O}{R_{\text{peak}} \cdot \eta_{\text{hw}}},\; \frac{D_{\text{vol}}}{\text{BW}}\right) + L_{\text{lat}}
$$

- **第一层（结构优化）**：改写算法拓扑，直接削减运算量 $O$ 与权重数据量 $D_{\text{vol}}$（剪枝、低秩分解、蒸馏、高效架构、NAS、自适应计算）；
- **第二层（数值精度）**：保持 $O$ 不变，通过缩小位宽同步压减 $D_{\text{vol}}$、抬升低精度峰值算力 $R_{\text{peak}}$ 并大幅削减搬运/计算能耗；
- **第三层（硬件实现）**：消除理论与实测的鸿沟，通过算子融合与硬件对齐稀疏压降 $D_{\text{vol}}$、消除固定启动开销 $L_{\text{lat}}$ 并挽救硬件利用率 $\eta_{\text{hw}}$。
</div>

---

## 一、部署预算、硅契约与五大灯塔工作负载

训练与推理面对的是两份完全不同的物理账单。训练需要同时驻留权重、梯度、优化器一/二阶矩状态以及反传所需的全部中间激活；而前向推理剥离了优化器与梯度状态（仅自回归解码须跨步留存 KV Cache），并允许将数值精度下探至混合精度训练下限（FP16/BF16）以下的 INT8、FP8、INT4 乃至 1–2 bit。

![前沿模型权重远超手机与微控制器内存容量，模型压缩弥合部署鸿沟](/assets/images/vol1-10-model-compression/vol1_model_compression_margin_001.svg)

跨端部署的权重内存跨度达 **6 个数量级**（175B FP16 的 350 GB 到 MCU 的 512 KB SRAM）。以 7B 模型在 8 GB / 51.2 GB/s 旗舰手机上的极限测算为例：
- **容量墙**：FP16 权重达 $7\times 10^9 \times 2\text{ B} = 14\text{ GB} > 8\text{ GB}$，直接 OOM；
- **带宽与热墙**：即便强行装入，批大小 $B=1$ 解码每 Token 须全量流式读权重，耗时 $14\text{ GB} / 51.2\text{ GB/s} \approx 273\text{ ms}$，单 Token DRAM 读取耗能约 2 J，对应仅内存子系统功率就达 $\sim 8\text{ W}$，远超手机 3–5 W 持续热包络。

全章精准挑选了五个**灯塔工作负载**，分别锁定铁律中的一项主导瓶颈：

| 灯塔模型 | 目标平台 | 首要受限项 | 关键物理数据 | 对应主攻压缩层级 |
| :--- | :--- | :--- | :--- | :--- |
| **MobileNetV2（相机虚化）** | 手机（8 GB, 51.2 GB/s） | 算力 + 处理器迁移（33 ms/帧） | FP32 权重读仅 0.27 ms（<1%），但 CPU 跑 600 MFLOP 仅 8 FPS（125 ms） | 结构层（通道剪枝/蒸馏）+ 精度层（INT8 解锁 NPU → 35 FPS）+ 融合 |
| **GPT-2 XL（1.5B 解码）** | 手机（51.2 GB/s） | 权重访存带宽（$D_{\text{vol}}/\text{BW}$） | FP16 权重 3 GB + KV 0.31 GB = 3.31 GB → 65 ms/Token | 精度层（W4A16 压至 1.06 GB → 21 ms）+ 融合反量化 |
| **DLRM（推荐系统）** | 数据中心 GPU | 显存容量（$M_{\text{cap}}$） | 参考配置 100 GB 权重，生产嵌入表可达 TB 级 | 精度层（嵌入表 INT8/INT4 压缩 4–8× 降卡数） |
| **DS-CNN（关键词唤醒）** | MCU（~512 KB SRAM） | 片上 SRAM 容量 + 电池能耗 | FP32 权重 800 KB 溢出；INT8 权重 200 KB 适配 | 精度层（INT8 基线；256 KB 级 MCU 需 INT4/二值） |
| **ResNet-50** | H100（数据中心） | 算力吞吐 + 质量校准门限 | FP32 102.2 MB / 8.2 GFLOP；INT8 体积 4×、大批量 5.9×，但校准误差升至 3.4% | 担任 MobileNetV2 教师 + 端到端六维实测剖析 |

---

## 二、结构优化的硬件数学：为什么“少算了”不一定“变快了”

结构优化改变网络的计算函数，在帕累托前沿上推进效率。但每一类结构变换都有严苛的微架构前提——**任何破坏连续访存或硬件分块（Tile）对齐的裁剪，都会让 $\eta_{\text{hw}}$ 暴跌，抵消 $O$ 的缩减**。

### 1. 剪枝的三维设计空间与 Tile 对齐律

形式化目标为 $\min_{\hat{\mathbf{W}}} \mathcal{L}(\hat{\mathbf{W}})\;\text{s.t.}\;\|\hat{\mathbf{W}}\|_0 \le k_{\text{nz}}$。工程落地必须严格区分三类形态：

| 剪枝形态 | 物理表示变化 | $\eta_{\text{hw}}$ 与微架构关键约束 | 实测加速门槛 |
| :--- | :--- | :--- | :--- |
| **非结构化剪枝** | $\hat{\mathbf{W}} = \mathbf{M}\odot \mathbf{W}$，维度不变，零值散落 | 稠密存储零收益；CSR/COO 产生离散 Gather 与分支发散 | 需专用 SpMM 且稀疏度常需 $>80\%$–$90\%$ |
| **通道/滤波器/头结构化剪枝** | 物理切片权重，产出更小稠密张量 | 保留通道数必须对齐 SIMD/Tensor Core 分块（如 8 或 16 倍数）：256→250 留尾块不提速，256→248 满块才提速 | 立即可走标准 cuBLAS/cuDNN 稠密内核 |
| **2:4 N:M 细粒度结构化稀疏** | 每 4 个权重保留恰好 2 个非零 + 2-bit 索引 | 逻辑形状不变，硬件 Sparse Tensor Core 用固定 2-bit 索引多路选择对应激活，消除变长循环 | 仅在支持 2:4 的硬件（Ampere+）上可达 ~2× 峰值 |

**重要性评分与调度准则**：
- 范数评分（$\ell_1/\ell_2$）零前向开销但盲于输入分布；激活评分捕捉数据分布但可能误剪长尾关键通道；一阶泰勒梯度评分 $\Delta\mathcal{L} \approx |w_i \cdot \frac{\partial\mathcal{L}}{\partial w_i}|$ 引入局部曲率但需反传开销。
- **调度选择**：优先尝试“一次性剪枝 + 微调”（成本最低）；仅当高稀疏度一次性切除导致不可逆掉点（如示意中 0.995 → 0.914 → 0.943 vs 迭代 3 轮的 0.991）时升级为迭代调度，且必须在**同等总恢复训练预算**下对比。
- **导出边界铁律**：训练期挂载二值掩码零提速、零省内存；必须完成物理切片（结构化）或稀疏编码打包（非结构化/2:4），才能在运行时产生收益。

### 2. 低秩分解（LRMF / 张量分解）的存储与延迟盈亏边界

将 $\mathbf{W}\in \mathbb{R}^{m\times n}$ 通过截断 SVD 分解为 $\mathbf{U}\in \mathbb{R}^{m\times k}$ 与 $\mathbf{V}^T \in \mathbb{R}^{k\times n}$，推理计算 $\mathbf{h} = \mathbf{U}(\mathbf{V}^T \mathbf{x})$：
- **存储压缩边界**：需满足 $mk + kn < mn \iff k < \frac{mn}{m+n}$。对于 $4096\times 4096$ FP32 矩阵（67.1 MB），$k=128$ 降至 4.2 MB（压缩比 $16\times$）。
- **微架构隐患**：将 1 次大 GEMM 拆成 2 次瘦 GEMM 会（1）增加 1 次内核启动开销 $L_{\text{lat}}$；（2）产生必须暂存 SRAM 或写回 HBM 的中间向量 $\mathbf{z} = \mathbf{V}^T \mathbf{x}$；（3）当 $k$ 过小或未对齐脉动阵列 $16\times 16$ 分块时大幅拉低 $\eta_{\text{hw}}$。高维 CP/Tucker/Tensor-Train 分解同样受制于缺乏融合张量收缩内核时的转置与细碎内核开销。

### 3. 知识蒸馏的梯度缩放推导

温度 $T$ 软化后的 Softmax 为 $p_i^{(T)} = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}$，总损失为：

$$
\mathcal{L}_{\text{distill}} = (1 - \gamma_{\text{KD}}) \mathcal{L}_{\text{CE}}(\mathbf{p}_S, \mathbf{y}) + \gamma_{\text{KD}} T^2 \mathcal{D}_{\text{KL}}(\mathbf{p}_T^{(T)} \| \mathbf{p}_S^{(T)})
$$

**为何必须乘以 $T^2$？** 对学生 Logit $z_{S,i}$ 求 KL 散度的导数可得：

$$
\frac{\partial \mathcal{D}_{\text{KL}}(\mathbf{p}_T^{(T)} \| \mathbf{p}_S^{(T)})}{\partial z_{S,i}} = \frac{1}{T}\left(p_{S,i}^{(T)} - p_{T,i}^{(T)}\right)
$$

当温度 $T$ 较大时，做一阶泰勒展开 $\exp(z_i/T) \approx 1 + z_i/T$（设零均值 Logits $\sum_j z_j = 0$，类数为 $C$），则 $p_i^{(T)} \approx \frac{1 + z_i/T}{C}$，代入上式得：

$$
\frac{\partial \mathcal{D}_{\text{KL}}}{\partial z_{S,i}} \approx \frac{1}{C T^2}(z_{S,i} - z_{T,i})
$$

梯度幅值天然按 $1/T^2$ 衰减！因此损失前乘以 $T^2$ 恰好抵消衰减，在高温极限下等价于直接最小化师生 Logits 的均方误差（MSE），确保软目标梯度与硬标签交叉熵梯度处于同一量级。从系统视角，蒸馏产出**原生稠密学生模型**，用离线训练算力换取在线无稀疏开销的高 $\eta_{\text{hw}}$。

### 4. 高效架构、硬件感知 NAS 与自适应计算的批处理悖论

- **缩放与算子分解**：卷积运算量近似 $O \propto N_L \cdot w_{\text{mult}}^2 \cdot r^2$；深度可分离卷积把算术量压至标准卷积的 $\frac{1}{d_{\text{out}}} + \frac{1}{K^2}$（$3\times 3$ 约 1/9），但仅在后端拥有高效 Depthwise 内核时生效。DenseNet 复用特征降低参数却令激活呈 $\mathcal{O}(N_L g)$ 增长，SqueezeNet 借 $1\times 1$ 降维直接压缩 $\mathcal{O}(d_{\text{in}} d_{\text{out}} K^2)$ 权重。
- **硬件感知 NAS**：FLOPs 与真机延迟可偏离 3–5×，MnasNet 将实测延迟写入 $\text{Reward}(a) = \text{Acc}(a)\cdot (L_{\text{target}}/L_{\text{infer}}(a))^{\beta}$，而 ENAS 权重共享（~1,000× 省搜索成本）与 DARTS（1–4 GPU-天）解决了双层优化的组合爆炸。
- **自适应计算的 $B=1$ vs $B>1$ 悖论**：早退（Early Exit）与条件跳过在端侧单样本（$B=1$）上立即停机省下后续算术与 DRAM 读取；但在云端 GPU/TPU 批处理（$B>1$）中，早退样本留下“空洞”引发**批碎片化**，整批尾延迟被最深样本锁死。MoE（如 Switch Transformer 1.6T 参数、$k=1$）用**常驻显存容量**换取**单 Token 算力削减**，其系统瓶颈迅速转向跨专家负载均衡与 All-to-All 通信/分组重排。

---

## 三、数值精度与量化数学：从能量物理学到 Roofline 漂移

### 1. 物理能效定律与格式设计权衡

片上电路翻转功耗 $E \propto C V^2$ 与总线电容悬殊共同导出**能耗-搬运原理**：45 nm 工艺下，单次 32-bit 片外 DRAM 读取（**640 pJ**）是单次 INT8 MAC（**0.30 pJ**）的 **2,100 倍**，是 FP32 MAC（**4.60 pJ**）的 **139 倍**。因此量化降能耗的主战场首先是把总线字节流量压至 1/4（FP32 → INT8/FP8），其次才是算术单元 15× 的 MAC 节能（INT8 乘 + INT32 累加）。

![D·A·M 定位图：硬件内存容量（而非算力）成为当前瓶颈约束](/assets/images/vol1-10-model-compression/model_compression_dam_locator.svg)

位宽分配决定了不同格式的“动态范围 vs 尾数精度”光谱：
- **FP32（1+8+23）→ BF16（1+8+7）**：完整继承动态范围，极少溢出，但尾数仅 7 bit；
- **FP16（1+5+10）**：精度高于 BF16，但最大有限值 65,504，易在激活离群值处饱和；
- **FP8（E4M3 / E5M2）**：保留指数吸收离群值且无需零点，在 H100 上峰值算力与 INT8 持平（稠密 FP16 的 2×）；
- **Microscaling（MXFP8/6/4）**：每 32 个值共享 1 个 8-bit 2 的幂次缩放因子，将微窄位宽专注分配给有效精度；
- **INT8 / INT4 / 1–2 bit**：最高存储密度与最低电路面积，但依赖精细范围校准与原生整数/位逻辑数据通路。

### 2. 仿射量化、零点偏置折叠与整数矩阵乘再量化推导

将实数区间 $[\alpha, \beta]$ 映射到 $b$-bit 整数区间 $[q_{\min}, q_{\max}]$（无符号为 $[0, 2^b-1]$）：

$$
s = \frac{\beta - \alpha}{2^b - 1}, \qquad z = \text{round}\!\left(\frac{-\alpha}{s}\right), \qquad x_q = \text{clamp}\!\left(\text{round}\!\left(\frac{x}{s} + z\right),\, 0,\, 2^b - 1\right), \qquad \hat{x} = s(x_q - z)
$$

考虑全整数矩阵乘 $\mathbf{Y} = \mathbf{W}\mathbf{X}$（设权重采用对称量化 $z_W = 0$，输入激活采用非对称量化 $z_X \neq 0$，输出激活采用 $(s_Y, z_Y)$）：

$$
s_Y (Y_{q,ij} - z_Y) \approx \sum_{k=1}^{K} \left(s_W W_{q,ik}\right) \cdot s_X (X_{q,kj} - z_X) = s_W s_X \left(\underbrace{\sum_{k=1}^{K} W_{q,ik} X_{q,kj}}_{\text{INT32 累加器求和}} - \underbrace{z_X \sum_{k=1}^{K} W_{q,ik}}_{\text{离线折叠进 INT32 偏置}}\right)
$$

移项即得硬件执行的**全整数再量化核心方程**：

$$
Y_{q,ij} = \text{clamp}\!\left(\text{round}\!\left(\underbrace{\frac{s_W s_X}{s_Y}}_{s_{\text{eff}}} \cdot \left(\sum_{k=1}^{K} W_{q,ik} X_{q,kj} + b_{\text{folded},i}\right)\right) + z_Y,\; q_{\min},\; q_{\max}\right)
$$

这一推导解释了工业界量化部署的三条硬核惯例：
1. **权重对称（$z_W = 0$）+ 激活非对称（$z_X \neq 0$）**：消除了最昂贵的运行时 $z_W \sum_k X_{q,kj}$ 交叉项（因激活每次推理都变），而 $z_X \sum_k W_{q,ik}$ 仅依赖静态权重与静态零点，编译期直接折叠进 32-bit 偏置，运行时**零额外算术开销**！
2. **逐通道权重缩放（Per-Channel）几乎零开销**：$s_{W,i}$ 仅依赖输出通道索引 $i$，可完全提至求和号 $\sum_k$ 之外，在 INT32 累加完成后与 $s_X/s_Y$ 合并成每通道一个缩放常数施加一次；而亚通道（Per-Group，沿求和维 $k$ 分组）则无法提到求和外，迫使内核在每组（如 64/128 元素）结束后执行部分和重缩放。
3. **有效缩放 $s_{\text{eff}} = \frac{s_W s_X}{s_Y}$ 定点化**：无浮点单元的 MCU 会把 $s_{\text{eff}} \in (0, 1)$ 表示为 $M_0 \cdot 2^{-n}$ 的定点乘法加右移指令，彻底实现纯整数推理。

### 3. 范围校准、QAT-STE 与 AWQ 的系统直觉

- **离群值裁剪博弈**：ResNet-50 `layer1.0.conv2` 激活峰值在 0.12（计数 $>10^6$），单个离群值在 2.09。Max 校准（2.09）把 1/3 的 INT8 刻度浪费在空尾上；Percentile 99.99%（1.12）与 KL 熵（1.39）通过可控尾部裁剪显著加密主体分辨率。
- **QAT 与裁剪感知 STE**：前向执行伪量化模拟舍入与截断，反向将区间 $[\alpha, \beta]$ 内梯度置为 1、区间外置为 0，使浮点主权重在训练中主动“排斥离群值、靠拢量化格点”。且导出前必须冻结并折叠 BN，消除训练/推理数值漂移。
- **AWQ（激活感知权重量化）**：混合精度（1% FP16 + 99% INT4）会破坏内存连续性与 SIMD 对齐。AWQ 对大激活对应的 1% 显著权重通道做等价缩放（权重乘 $\alpha_c > 1$、激活除 $\alpha_c$），在不破坏纯均匀 INT4 布局的前提下将显著通道的相对舍入误差压低 $\alpha_c$ 倍。

### 4. Roofline 视角下的量化加速交互实验

量化能否提速、能提多少速，取决于工作负载位于 Roofline 拐点（$I_{\text{ridge}} = R_{\text{peak}} / \text{BW}$）的哪一侧：

![量化加速的 Roofline 视角：收益取决于带宽受限还是算力受限](/assets/images/vol1-10-model-compression/model_compression_quantization_roofline.svg)

- **算力受限区（$I > I_{\text{ridge}}$）**：如 H100 大批量 MLP，FP16（989 TF/s）→ INT8（1,979 TOPS）靠**峰值算力翻倍**实现 ~2×（在 AVX-512 上靠单指令 64 路 vs 16 路实现 ~4× 上界）；此时带宽减半并不额外叠加加速。
- **带宽受限区（$I < I_{\text{ridge}}$）**：如手机端 GPT-2 XL $B=1$ 解码，算术强度仅 $\frac{3\text{ GFLOP}}{3.31\text{ GB}} \approx 0.91\text{ FLOP/B}$，远低于硬件拐点！FP16 → INT4 权重将单 Token 搬运量从 $3.0 + 0.31 = 3.31\text{ GB}$ 压至 $0.75 + 0.31 = 1.06\text{ GB}$，在 51.2 GB/s 总线上延迟从 **65 ms（15 tok/s）** 降至 **21 ms（48 tok/s）**，提速 **3.1×**（未达 4× 是受限于未量化的 0.31 GB FP16 KV Cache）。

你可以拖动下方交互计算器，分别模拟 **H100 大批量算力受限** 与 **小批量带宽受限解码**，直观观察缩减 $D$（量化）或缩减 $O$（剪枝）如何移动算术强度与执行时间下界：

<div data-widget="mlsys-iron-law"></div>

{% details 自测推导 1：手机端 GPT-2 XL 长上下文下的 W4A16 加速比衰减 %}
**问题**：若上述手机端 GPT-2 XL（1.5B 参数，48 层，25 头，每头 64 维）的上下文长度从 1,024 扩展至 **8,192**（仍保持 FP16 KV Cache、批大小 $B=1$），此时仅将权重从 FP16 量化为 INT4 的理想解码加速比会从 3.1× 跌落到多少？若想突破该上限应采取什么手段？

**推导**：
1. 单个 Token 的 FP16 KV Cache 字节数：
   $$
   48\text{ 层} \times 25\text{ 头} \times 64\text{ 维} \times 2\text{（K 和 V）} \times 2\text{ B} = 307{,}200\text{ B/Token} \approx 300\text{ KB/Token}
   $$
   当上下文 $L = 8{,}192$ 时，总 KV Cache 体积为 $8{,}192 \times 307{,}200\text{ B} \approx 2.52\text{ GB}$（对比 $L=1{,}024$ 时的 0.31 GB）。
2. 每 Token 总访存字节对比：
   - FP16 权重：$3.00 + 2.52 = 5.52\text{ GB}$；
   - INT4 权重：$0.75 + 2.52 = 3.27\text{ GB}$。
3. 理想带宽受限加速比：$5.52 / 3.27 \approx \mathbf{1.69\times}$（从 3.1× 腰斩！）。

**架构结论**：长上下文或大批量解码时，KV Cache 取代权重成为主访存项；此时必须叠加 **KV Cache 量化（如 INT8/FP8 KV）** 或采用 **GQA/MQA** 压缩 KV 头数，才能继续释放解码带宽红利。
{% enddetails %}

---

## 四、硬件实现：为什么纸面 8× 在真机上可能只剩 1.5×

50% 结构化剪枝（2×）叠加 FP32 → INT8（4×）让权重体积如期缩小 8×，但在缺乏硬件实现层配合时，墙钟速度往往仅快 1.5×（兑现率 18.8%）。核心卡点集中在**算子融合**与**稀疏盈亏平衡点**。

### 1. 压缩专用算子融合与 HBM 流量账本

对 $n_{\text{ops}}$ 个连续算子流经大小为 $M_{\text{tensor}}$ 的特征图，融合将理想中间张量读写从 $2 n_{\text{ops}} M_{\text{tensor}}$ 压降至 $2 M_{\text{tensor}}$。

![算子融合将理想化的中间张量访存从 6 次降至 2 次](/assets/images/vol1-10-model-compression/vol1_model_compression_margin_002.svg)

以 ResNet-50 典型层（256 通道，$28\times 28$，FP32，特征图 802.8 KB，权重 2.4 MB，BN 参数 2 KB）为例做精确字节核算：
- **未融合**：Conv（读 0.80 + 权 2.40 + 写 0.80 = 4.00 MB）+ BN（读 0.80 + 参 0.002 + 写 0.80 = 1.60 MB）+ ReLU（读 0.80 + 写 0.80 = 1.60 MB）= **7.20 MB**；
- **离线 BN 折叠 + ReLU 融合**：仅保留 1 次读特征图 + 1 次读折叠权重 + 1 次写输出 = **4.00 MB**，访存流量直降 **44.8%**（H100 3,350 GB/s 上访存下界从 2.0 μs 降至 1.2 μs，访存项提速 **1.81×**）。

**压缩特有的两种关键融合**：
1. **离线 BN 折叠**：$\mathbf{W}_{\text{fused}} = \frac{\boldsymbol{\gamma}}{\boldsymbol{\sigma}_{\mathcal{B}}}\mathbf{W},\; \mathbf{b}_{\text{fused}} = \frac{\boldsymbol{\gamma}}{\boldsymbol{\sigma}_{\mathcal{B}}}(\mathbf{b} - \boldsymbol{\mu}_{\mathcal{B}}) + \boldsymbol{\beta}$。必须在通道剪枝之后、量化校准之前完成。
2. **W4A16 融合反量化内核**：将 $x = s(x_q - z)$ 塞入 GEMM 分块加载后的寄存器阶段。若未融合而单独启动反量化内核，会把还原后的 FP16 权重完整写回 HBM 再重读，流量瞬间退化甚至恶化（即**运行时反量化陷阱**，同样出现在 INT8 GEMM 与仅支持 FP16 的 LayerNorm/GeLU/Softmax 交界处）。

### 2. 稀疏存储与执行的精确盈亏平衡方程

设单权重占 $b_w$ 字节，单索引占 $b_{\text{idx}}$ 字节，矩阵稀疏度为 $\rho$（非零率 $1-\rho$）。索引稀疏格式相对稠密存储的字节比为：

$$
\text{Ratio}_{\text{COO}} = (1 - \rho)\frac{b_w + 2 b_{\text{idx}}}{b_w}, \qquad \text{Ratio}_{\text{CSR}} \approx (1 - \rho)\frac{b_w + b_{\text{idx}}}{b_w}
$$

令 $\text{Ratio} < 1$，即可解出精确的**存储盈亏平衡稀疏度** $\rho^*_{\text{mem}}$：

| 稀疏格式 | 权重与索引位宽 | 每非零项字节 | 相对稠密倍率 | 存储盈亏平衡点 $\rho^*_{\text{mem}}$ | 执行侧特征 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **COO** | FP32 (4B) + INT32 行列索引 (8B) | 12 B | 3× | **$> 66.7\%$** | 额外行索引浪费严重，几乎仅用于构图 |
| **CSR** | FP32 (4B) + INT32 列索引 (4B) | 8 B | 2× | **$> 50.0\%$** | 低于 50% 反而膨胀；执行常需 $>80\%$–$90\%$ 才打平稠密 GEMM |
| **CSR（16-bit）** | FP16 (2B) + INT16 列索引 (2B) | 4 B | 2× | **$> 50.0\%$** | 离散 Gather 破坏缓存行与 SIMD 满载 |
| **2:4 N:M 稀疏** | FP16 (2B) + 2-bit 索引 (0.25B) | 2.25 B | 1.125× | **固定 50% 即省 43.75%** | 固定布局免指针，Sparse Tensor Core 可达 ~2× 算力 |

![非结构化稀疏只有在跨越硬件与内核特定的盈亏平衡点后才产生收益](/assets/images/vol1-10-model-compression/vol1_model_compression_margin_003.svg)

{% details 自测推导 2：可穿戴设备 2 MB Flash 能否装下 85.7% 稀疏度的 FP32 MobileNetV2？ %}
**问题**：MobileNetV2 原始 FP32 权重为 14 MB（3.5M 参数）。某工程师通过非结构化剪枝剪去 85.7% 权重，保留 50 万个非零 FP32 权重（原始数值恰占 $0.5\text{M}\times 4\text{ B} = 2.0\text{ MB}$），准备烧录进仅 2 MB Flash 的可穿戴 MCU。采用 CSR（16-bit 列索引）或 1-bit 位图（Bitmap）能否装下？给出可行工程改法。

**推导**：
1. **CSR（FP32 值 + 16-bit 列索引）**：每个非零值需 $4 + 2 = 6\text{ B}$，总计至少 $0.5\text{M}\times 6\text{ B} = \mathbf{3.0\text{ MB}}$（尚不含行指针），超出 2 MB 预算 50%。
2. **1-bit 位图编码**：3.5M 参数的位图本身需 $3.5\text{M} / 8 \approx \mathbf{0.44\text{ MB}}$，加上 2.0 MB 非零值总计 **2.44 MB**，依然溢出 Flash！因为幸存数值本身已经 100% 占满 2 MB，给任何元数据留下的空间都是 0。
3. **可行改法**：
   - 方案 A（首选）：改用 **INT8 量化**（无需稀疏即缩至 3.5 MB），再配合 50% **结构化通道剪枝**（无索引元数据），总权重仅 **1.75 MB** 且保持稠密高效执行；
   - 方案 B：若坚持非结构化，须对幸存非零权重做 INT8/INT16 量化（如 INT8 + 1-bit 位图仅 $0.5 + 0.44 = 0.94\text{ MB}$），但仍需核验 MCU 上的稀疏解码耗时。
{% enddetails %}

---

## 五、组合流水线编排与工具链落地

### 1. 压缩流水线的严格偏序律

多阶段压缩绝不可随意换序，必须遵循**“分布稳定后再冻结参数”**的依赖拓扑：

$$
\text{① 结构剪枝（通道对齐硬件 Tile）} \;\longrightarrow\; \text{② 知识蒸馏 / 微调恢复} \;\longrightarrow\; \text{③ 离线 BN 折叠} \;\longrightarrow\; \text{④ 量化校准 / QAT} \;\longrightarrow\; \text{⑤ 编译期算子融合与布局打包}
$$

- **为何绝不先量化再剪枝？** 通道移除会剧烈改变下游激活值域，导致既定缩放因子 $(s, z)$ 立刻失真（如 BERT-Base 建模案例中正序掉点仅 0.6%，反序掉点暴增至 2.1%）；
- **为何绝不在 INT8 权重上直接蒸馏？** 蒸馏微调依赖细微梯度更新，单步更新量远小于整数步长 $s$，直接舍入全部归零；
- **为何 BN 折叠卡在蒸馏后、校准前？** 折叠会用 $\gamma/\sigma_{\mathcal{B}}$ 重缩放每个卷积通道权重，若在校准后折叠，量化范围同样作废。

### 2. 端到端案例复盘

- **相机流水线 MobileNetV2**：① 通道剪枝（width=0.75 对齐 8 通道网格，保留 70% MAC，CPU 耗时 125 ms → 87 ms，仍不达标）→ ② ResNet-50 教师蒸馏恢复精度 → ③ BN 折叠 → ④ INT8 量化解锁手机 NPU 整数加速器，单帧耗时骤降至 **~20 ms**（稳过 33 ms / 30 FPS 红线）。
- **BERT-Base 移动端 16× 压缩**：440 MB FP32（76.2%）→ 75% 结构化剪枝 110 MB（75.1%）→ 原模型蒸馏恢复（75.9%）→ INT8 PTQ 27.5 MB（75.6%，仅掉 0.6 pp）。
- **工具链分层职责**：PyTorch/TensorFlow API 负责掌握 Autograd 状态的伪量化节点、观察器与训练期掩码，必须连同校准集、缩放因子、零点、累加精度和稀疏模式做**全血缘版本化归档**；TensorRT/XLA/OpenVINO/TVM 则负责图捕获、融合反量化、2:4 布局打包与目标架构机器码生成，并须用执行计划检查器逐层核验是否存在静默浮点回退（避免运行时反量化陷阱）。

---

## 六、性能度量、Amdahl 天花板与六维上线门禁

### 1. 算子级剖析与端到端 Amdahl 限制

- **算子异质性**：在 ViT-Base 中，MLP（$8d^2$ MAC）占 ~2/3 FLOPs、QKV/O（$4d^2$）占 ~1/3，但几乎无 FLOPs 的 LayerNorm 却因低算术强度全张量读写占据显著耗时；MobileNetV2 同理，$1\times 1$ 逐点卷积占算力，Depthwise 层占访存时间。因此必须按层施治：结构剪枝打 MLP/$1\times 1$，算子融合打 LayerNorm/Depthwise，INT8 压静态权重。
- **端到端 Amdahl 锁死**：设模型推理占总请求延迟比例为 $f_{\text{model}}$，即便模型加速比 $S_{\text{model}} \to \infty$，端到端加速上限严格受限于：

$$
S_{\text{e2e}} = \frac{1}{(1 - f_{\text{model}}) + f_{\text{model}} / S_{\text{model}}} \le \frac{1}{1 - f_{\text{model}}}
$$

当图像解码/预处理/网络序列化占 80%（$f_{\text{model}} = 0.2$）时，模型压缩再极致，整体加速也绝不超过 **1.25×**。

![非模型开销主导端到端延迟时，Amdahl 定律将压缩的整体加速上限锁定在 1.25×](/assets/images/vol1-10-model-compression/vol1_model_compression_margin_004.svg)

### 2. 六维部署画像与置信度校准拒收案例

生产上线绝不能以“Top-1 准确率 + 理论压缩比”二元审批，必须在目标硬件同栈复测六维指标（ResNet-50 H100 FP32 → INT8）：
- 体积缩 **4×**（102.2 → 25.6 MB），大批量吞吐达 **5.9×**（15,200 → 89,470 img/s），估算单次能耗降 **5.9×**（46.0 → 7.8 mJ）；
- 但单批延迟仅快 **1.3×**（0.38 → 0.30 ms），因为固定启动开销 $L_{\text{lat}}$ 与最小内核执行时间摊不薄；
- **致命隐性退化**：Top-1 准确率仅掉 0.3 pp（76.1% → 75.8%，满足 $\ge 75.5\%$ 门限），但**置信度校准误差（ECE）**从 **2.1% 飙升至 3.4%**，击穿 $\le 3.0\%$ 安全红线！

![ResNet-50 INT8 量化前后对比：准确率保持但置信度校准误差超出阈值](/assets/images/vol1-10-model-compression/model_compression_int8_beforeafter.svg)

**诊断闭环**：遭遇校准漂移或精度异常时，切忌盲调超参，应立刻启动三类内部诊断：（1）量化误差直方图定位离群饱和层；（2）首层滤波器与激活联合校验（切勿仅凭“均匀灰色外观”误剪活跃特征检测器）；（3）层级稀疏度热力图交叉对照盈亏平衡点与逐层消融敏感度。

{% details 自测推导 3：为何单批 ResNet-50 在 H100 上 INT8 仅快 1.3×，而大批量可快近 6×？ %}
**问题**：对照铁律 $T_{\text{infer}} = \max\!\left(\frac{O}{R_{\text{peak}}\eta_{\text{hw}}},\; \frac{D_{\text{vol}}}{\text{BW}}\right) + L_{\text{lat}}$，定量拆解 ResNet-50 在 H100 上 $B=1$ 延迟从 0.38 ms 降至 0.30 ms（1.3×）背后的时间构成。

**推导与系统解读**：
1. **权重读取理想时间**：FP32 权重 102.2 MB 在 H100（3,350 GB/s）上的纯理论流式读取时间仅 $\frac{0.1022\text{ GB}}{3{,}350\text{ GB/s}} \approx 0.0305\text{ ms}$（30.5 μs）；INT8 权重 25.6 MB 仅需约 **7.6 μs**。
2. **固定开销 $L_{\text{lat}}$ 主导 $B=1$**：ResNet-50 包含数十个串行卷积/残差层。在 $B=1$ 时，绝大部分耗时（约 0.25–0.30 ms）属于**内核启动开销、CUDA Graph/同步延迟以及单图极低并行度下的流水线排空时间**，而非权重读取或 Tensor Core 满载计算。因此将权重缩小 4× 最多只省下几十微秒，整体仅快 1.3×。
3. **大批量摊薄 $L_{\text{lat}}$**：当批大小增至数百/数千时，每层计算时间增长百倍以上，固定启动开销 $L_{\text{lat}}$ 占比趋近于零，同时算术强度跃过 Roofline 拐点进入算力受限区，此时 H100 INT8 Tensor Core 的高吞吐与算子融合优势完全释放，吞吐跃升至 5.9×（实际对比还须排除不同软件栈差异，在同栈同批下复核）。
{% enddetails %}

---

## 七、全章高频谬误与架构速查清单

| 常见工程误区 | 物理/系统真相 | 落地反制措施 |
| :--- | :--- | :--- |
| 剪枝与量化收益可独立相乘 | 分布耦合 + 形状对齐破坏 + 固定开销稀释，纸面 8× 实测常仅 1.5× | 严守“剪枝→蒸馏→BN 折叠→量化→融合”顺序，每步真机剖析 |
| 有零值就立刻转 CSR/COO 稀疏格式 | FP32+INT32 下 CSR 需 $>50\%$、COO 需 $>66.7\%$ 才省内存；执行常需 $>80\%$–$90\%$ | 优先结构化通道剪枝（对齐 8/16）或硬件原生 2:4 稀疏 |
| PTQ 调参就能解决一切量化掉点 | 冻结权重无法吸收低位宽/离群层舍入噪声 | 先分层敏感度混合精度，仍不达标果断升级局部/全量 QAT |
| 只要 Top-1 掉点 $<0.5\%$ 就可上线 | 量化常诱发置信度校准漂移（如 2.1% → 3.4%）与长尾子群体退化 | 强制六维上线门禁（含 ECE、子群体、p99、持续功耗） |
| 只要把模型 FLOPs 砍半端到端就能快一倍 | 访存受限层不吃 FLOPs 削减；非模型开销触发 Amdahl 上限 | 先做端到端全链路剖析与算子级 Roofline 归因 |
| 为求稳妥全链路默认保留 FP32 | 持续多付 2× 存储/带宽/能耗税 | 始终寻找“满足质量门限 + 硬件原生支持”的最低有效精度 |
