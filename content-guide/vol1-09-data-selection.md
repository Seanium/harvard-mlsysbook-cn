![数据选择系统架构蓝图：面向端到端硬件效率与信息算力比的数据-算法协同设计](/assets/images/vol1-09-data-selection/cover_data_selection_blueprint_labeled.webp)

## 本章系统导读：为什么数据选择是算力之上的第一杠杆

在前序章节中，《数据工程》解决的是**数据正确性与喂料吞吐**，《模型训练》解决的是**将单步训练压榨至单机硬件 Roofline 极限**。然而，当单步执行的 MFU 已经接近物理上限后，继续优化矩阵乘内核只能带来个位数百分比的增量；此时决定整个训练任务端到端成本、功耗与最终精度的最大变量，转移到了铁律最上游的**数据因子（$\text{Samples/Task}$）**。

从 D·A·M（数据·算法·机器）乘法铁律出发：

$$T_{\text{task}} = \underbrace{\left(\frac{\text{Samples}}{\text{Task}}\right)}_{\text{Data: 数据选择}} \times \underbrace{\left(\frac{\text{FLOPs}}{\text{Sample}}\right)}_{\text{Algorithm: 模型压缩/架构}} \times \underbrace{\left(\frac{\text{Seconds}}{\text{FLOP}}\right)}_{\text{Machine: 硬件加速/系统}}$$

展开至底层物理执行时间模型：

$$T_{\text{step}} = \max\!\left(\frac{D_{\text{vol,disk}}}{\text{BW}_{\text{disk}} \cdot F_{\text{access}}},\; T_{\text{CPU,prep}},\; \frac{D_{\text{vol,PCIe}}}{\text{BW}_{\text{PCIe}}},\; \frac{O_{\text{step}}}{R_{\text{peak}} \cdot \eta_{\text{hw}}} + L_{\text{lat}}\right)$$

这组公式奠定了整章的工程主线：**数据选择不是单纯削减样本数，而是在满足目标精度与长尾切片覆盖率约束下，重新分配存储读、主机解码、打分推理、人工标注与加速器 FLOPs，以最小化关键路径上的总成本（时间、美元、焦耳）**。

---

## 模块一：数据墙与算力-数据不对称推导

![算力增长超越高质量数据供给，不断扩大的缺口构成数据墙](/assets/images/vol1-09-data-selection/data_selection_scaling_saturation.svg)

### 1.1 数据墙的定量刻画：从 GPT-2 XL 到前沿集群

对于稠密 Transformer，单步前向+反向+权重更新的标准算术量约为 $O \approx 6PD$（$P$ 为参数量，$D$ 为处理的总 Token 数）。若以 Chinchilla 拟合的算力最优经验配比 $D/P \approx 20$ 为诊断基准，我们可以直接对 **GPT-2 XL（1.5B 参数）** 与 **WebText（40 GB $\approx$ 10B 唯一 Token）** 执行硬件账本核算：

- **唯一语料缺口**：Chinchilla 基准要求 $D_{\text{unique}} = 20 \times 1.5\text{B} = 30\text{B}$ 唯一 Token，而 WebText 仅有 $10\text{B}$（每参数仅 $6.7$ 个唯一 Token），存在 **3× 结构性短缺**。
- **实际算力与重复倍率**：原始训练花费 $O \approx 1.5 \times 10^{21}\text{ FLOPs}$，对应总处理量 $D_{\text{proc}} = O / (6P) \approx 167\text{B}$ Token，等价于全语料重复 **16.7 遍**。
- **单机现代硬件耗时**：在 8×H100 节点上（单卡 FP16/BF16 稠密 Tensor Core 峰值约 989 TFLOP/s，8 卡合计 ~7.91 PFLOP/s，50% MFU 下有效吞吐 ~3.96 PFLOP/s）：
  $$T = \frac{1.5 \times 10^{21}}{3.96 \times 10^{15}} \approx 3.79 \times 10^{5}\text{ s} \approx \mathbf{4.4\text{ 天}}$$
  按单卡 700 W（8 卡 5.6 kW）计，加速器能耗 $E \approx 5.6\text{ kW} \times 105.6\text{ h} \approx \mathbf{590\text{ kWh}}$。

<div class="callout" markdown="1">
**架构师直觉：单机即撞墙**

无需万卡集群，仅仅一台 8×H100 服务器在不到一周内就会把 40 GB 语料反复刷过 17 遍。当算力供给远超唯一高质量语料供给时，系统瓶颈发生根本倒置：**优化重心从“把每个 FLOP 跑得更快（Machine）”切换为“让每个 FLOP 承载更高信息密度（Data）”**。同时，“苦涩的教训”在此给出架构指引：手工编写规则挑选样本难以随算力扩展，而以模型损失、梯度范数或嵌入几何为信号的数据选择，能够将过剩算力转化为数据质量的持续提升。
</div>

---

## 模块二：数据价值的定量度量与边界不等式

### 2.1 信息算力比（ICR）与边际衰减推导

与《数据工程》侧重字节搬运成本的存储侧增益不同，数据选择在分母锁定训练算术增量 $\Delta O$：

$$\text{ICR} = \frac{\Delta \mathcal{I}}{\Delta O}$$

假设某同源数据池的有效信息量服从对数饱和模型 $\mathcal{I}(D) = \alpha \ln(1 + D/D_0) \approx \alpha \ln D$，且每样本算力恒为 $O_{\text{sample}}$（$O(D) = O_{\text{sample}} \cdot D$），则边际 ICR 为：

$$\text{ICR}_{\text{marginal}}(D) = \frac{d\mathcal{I}/dD}{dO/dD} = \frac{\alpha / D}{O_{\text{sample}}} = \frac{\alpha}{O_{\text{sample}} \cdot D} \propto \frac{1}{O_{\text{sample}} \cdot D}$$

同理，若直接代入 Kaplan 幂律损失 $\mathcal{L}(D) = \mathcal{L}_\infty + A D^{-\beta}$（典型 $\beta \approx 0.095$），则单位 FLOP 换取的损失下降量衰减得更快：

$$\left|\frac{d\mathcal{L}}{dO}\right| = \frac{\beta A}{O_{\text{sample}}} D^{-(1+\beta)}$$

**关键工程推论**：
1. **无天然拐点，必须靠机会成本划线**：无论是 $1/D$ 还是 $D^{-(1+\beta)}$ 都是严格单调递减的光滑曲线，数学上不存在自动“折点”。确定 **ICR 前沿（停止扩容点）**的唯一严格判据是：当从当前数据源追加数据的边际 ICR 跌破“将同一 $\Delta O$ 投向最佳替代选项（扩模型、换数据源、早停）”的实测收益时，立即停止从该数据源扩量。
2. **区分“单 Epoch ICR”与“等质量 DCR”**：在 ResNet-50 / ImageNet 算例中，50% EL2N 核心集单 Epoch 涨 4.5 pp（全量涨 5.0 pp），尽管 ICR 与 PPD 双双提升 $\frac{4.5 / 0.5}{5.0 / 1.0} = \mathbf{1.8\times}$，但因两者尚未到达同一最终目标精度 $\text{Accuracy}_{\text{target}}$，此时**无法定义数据压缩比 $\text{DCR} = D_{\text{total}} / D_{\text{subset}}$**。工程评审中严禁拿“早期单 Epoch 的 ICR 提升”偷换“最终等质量收敛的 DCR”。

### 2.2 算力最优前沿与 $D_{\text{opt}} \propto \sqrt{O}$ 诊断

在总训练算力约束 $O \approx 6PD$ 下，若在 Chinchilla 拟合区间内最优参数量与最优 Token 数保持固定比例 $D = \kappa P$（参考值 $\kappa \approx 20$）：

$$O = 6 \cdot \frac{D}{\kappa} \cdot D = \frac{6}{\kappa} D^2 \implies D_{\text{opt}} = \sqrt{\frac{\kappa O}{6}} \propto \sqrt{O}, \quad P_{\text{opt}} = \sqrt{\frac{O}{6\kappa}} \propto \sqrt{O}$$

由此得出算力翻倍时的资源分配律：当 $O \to 2O$ 时，最优数据量与参数量各自仅需扩大 $\sqrt{2} \approx 1.414\times$（即 $+41.4\%$）。据此可将训练任务精准归类为两种截然相反的干预模式：

| 诊断状态 | 特征判据（受控扫描验证） | 正确的数据选择策略 | 致命误操作 |
| :--- | :--- | :--- | :--- |
| **数据饥渴（Data-Starved）** | $D_{\text{unique}} / P \ll \kappa$（如 GPT-2 WebText 仅 6.7） | 去重剔除垃圾后，将释放的算力**重投**给新数据源、合成样本或高质量课程 | 盲目裁剪唯一有效 Token 池以缩短训练 |
| **算力饥渴（Compute-Starved）** | $D_{\text{unique}} / P \gg \kappa$，高质数据远超算力负荷 | 静态剪枝（核心集/质量过滤）削减 $O$，在固定算力下冲击更高精度或更短工期 | 继续砸钱采集更多未利用的新数据 |

### 2.3 选择不等式的完整物理展开

端到端墙钟时间必须满足**选择不等式**：

$$T_{\text{selection}} + T_{\text{train}}(D_{\text{subset}}) < T_{\text{train}}(D_{\text{total}})$$

设保留比例为 $\rho = D_{\text{subset}} / D_{\text{total}} \in (0, 1)$，全量训练总 Epoch 数为 $E$，单 Epoch 全量训练时间为 $T_{\text{ep}}$。设单次全池打分时间为 $c_{\text{score}} \cdot T_{\text{ep}}$（例如用目标模型做 1 次前向打分，因前向约占前向+反向总算力的 $1/3$，故 $c_{\text{score}} \approx 1/3$；用轻量代理 ResNet-18 约 $c_{\text{score}} \approx 0.14$），若整个训练期间共执行 $M$ 次全池打分，并记代理准备耗时（分摊至本次运行）为 $T_{\text{prep\_proxy}} / N_{\text{runs}}$，则不等式展开为：

$$\frac{T_{\text{prep\_proxy}}}{N_{\text{runs}}} + M \cdot c_{\text{score}} \cdot T_{\text{ep}} + \rho \cdot E \cdot T_{\text{ep}} < E \cdot T_{\text{ep}}$$

整理得**静态 vs. 动态打分的生死线**：

$$\frac{T_{\text{prep\_proxy}}}{N_{\text{runs}} \cdot T_{\text{ep}}} + M \cdot c_{\text{score}} < (1 - \rho) E$$

代入 ResNet-50 / ImageNet（$E = 100, \rho = 0.1, T_{\text{ep}} \approx 2.11\text{ min}, c_{\text{score}} = 1/3$）：
- **静态单次打分（$M = 1$）**：左侧 $= 0.33$ Epoch（42 秒），右侧 $= 90$ Epoch（189.9 分钟），净省 **89.7%**。
- **每 Epoch 重打分（$M = 100$）**：左侧 $= 33.3$ Epoch（70 分钟），叠加 10 Epoch 子集训练（21 分钟），总耗时暴涨至 91 分钟，净节省从 90% 骤降至 **57%**；若打分器再重 3 倍（$c_{\text{score}} = 1$），则左侧 $100 > 90$，**彻底击穿选择不等式**！

---

## 模块三：静态剪枝的算法数学与覆盖率约束

### 3.1 MinHash + LSH 碰撞概率与内存账本

精确哈希（MD5/SHA-256）以 $\mathcal{O}(D)$ 线性复杂度消除字节级副本。面对近重复文本，将文档转为 $w$-shingle 集合后，用 $s = L \cdot r$ 个独立置换生成 MinHash 签名（划分为 $L$ 个 Band，每 Band 含 $r$ 行）。若两篇文档的真实 Jaccard 相似度为 $J = |\mathcal{A}\cap\mathcal{B}| / |\mathcal{A}\cup\mathcal{B}|$，则它们在 LSH 中被划入同一候选桶（至少有 1 个 Band 全中）的概率呈陡峭的 **S 型曲线**：

$$P_{\text{candidate}}(J) = 1 - \left(1 - J^r\right)^L$$

其跳变阈值近似位于 $J^* \approx (1/L)^{1/r}$。工程师通过调节 $(L, r)$ 精确控制假阳性（额外验证开销）与假阴性（漏网重复）的折中。在硬件足迹上，WebText 800 万篇文档、$s = 128$ 个 32-bit 哈希仅需：

$$8 \times 10^6 \times 128 \times 4\text{ Bytes} \approx \mathbf{4.1\text{ GB 主机 RAM}}$$

配合 7 GB/s 本地 NVMe 读取 40 GB 语料仅耗时 **~6 秒**，却能从 8×H100 的 4.4 天训练中省出 **3–14 小时（18–80 kWh）**——这正是“主机廉价资源卸载加速器昂贵工作”的教科书范例。

### 3.2 从影响函数到 EL2N：为何单次前向能近似梯度范数

核心集算法的核心矛盾是**理论精度与计算复杂度的鸿沟**：
- **影响函数（Influence Functions）**：解析计算移除单样本对验证损失的一阶微扰需海森逆矩阵 $\mathbf{H}^{-1}$，存储 $\mathcal{O}(P^2)$、求逆 $\mathcal{O}(P^3)$，对 $P = 10^8$ 的现代模型完全不可算。
- **GraNd 近似**：降阶为一阶期望梯度范数 $\chi_{\text{GraNd}}(x, y) = \mathbb{E}\left[\|\nabla_\theta \mathcal{L}(x, y)\|_2\right]$，避开了二阶矩阵，但仍须对每个样本独立执行反向传播（无法直接复用标准 Batch 归约梯度，开销大）。
- **EL2N 降维打击**：在多分类 Softmax + 交叉熵损失 $\mathcal{L} = -\sum_k y_k \log \hat{y}_k$ 下，损失对最后一层 Logits $\mathbf{z}$ 的梯度恰好等于概率残差向量：
  $$\frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \hat{\mathbf{y}} - \mathbf{y}$$
  由链式法则，参数梯度为 $\nabla_\theta \mathcal{L} = \left(\frac{\partial \mathbf{z}}{\partial \theta}\right)^\top (\hat{\mathbf{y}} - \mathbf{y})$。在训练早期（特征雅可比矩阵的谱范数跨样本方差较小），参数梯度范数上界与输出残差 $L_2$ 范数强正相关：
  $$\|\nabla_\theta \mathcal{L}\|_2 \le \left\|\frac{\partial \mathbf{z}}{\partial \theta}\right\|_{\text{op}} \cdot \underbrace{\|\hat{\mathbf{y}} - \mathbf{y}\|_2}_{\text{EL2N 分数}}$$
  因此 **EL2N 彻底消除了反向传播**，仅需轻量代理模型跑一次前向即可完成全池打分。但工程师必须牢记其副产物：**标错标签的样本会产生接近 $\sqrt{2}$ 的极大 EL2N 分数**，若不先执行质量过滤（如 Cleanlab 复核），EL2N 会把最脏的噪声样本精准富集进核心集！

### 3.3 覆盖率下限（Coverage Floor）的约束优化形式

无约束 Top-$K$ 剪枝在重尾数据上会造成灾难性切片缺失。对一组互不相交的关键切片 $\{S_1, \dots, S_m\}$，设定各自经切片学习曲线验证的最低保留下限 $\{f_1, \dots, f_m\}$，静态核心集选择须升级为带下限约束的整数规划（在互不相交时存在精确贪心最优解）：

$$\max_{I \subseteq \mathcal{D}_{\text{eligible}},\; |I|=K} \sum_{i \in I} s(x_i) \quad \text{s.t.} \quad |I \cap S_j| \ge f_j,\;\forall j \in \{1,\dots,m\}$$

可行性充要条件：$\sum_{j=1}^m f_j \le K \le |\mathcal{D}_{\text{eligible}}|$ 且 $|S_j \cap \mathcal{D}_{\text{eligible}}| \ge f_j$。若切片存在重叠（如“夜间 + 罕见行人 + 雨天”多重属性交叠），直接累加 $f_j$ 会错误地把可行问题判为不可行，必须转为线性规划松弛或联合覆盖贪心算法求解。

---

## 模块四：动态选择、合成生成与无标注范式的系统权衡

### 4.1 课程学习与主动学习的运行时账本

- **课程学习线性预热算力账**：在前 $N_{\text{warmup}}$ 个 Epoch 按比例 $n / N_{\text{warmup}}$ 逐步放开样本，累计处理样本量为：
  $$D_{\text{warmup}} = \sum_{n=1}^{N_{\text{warmup}}} D \cdot \frac{n}{N_{\text{warmup}}} = \frac{N_{\text{warmup}} + 1}{2} \cdot D \approx \frac{1}{2} N_{\text{warmup}} D$$
  系统落地时切忌逐 Epoch 在磁盘重排，必须**离线构建难度分层分片（difficulty-tiered shards）+ 在线局部混洗缓冲区**，确保顺序 I/O 带宽不退化。
- **主动学习总支出边界**：在单价 $c_{\text{label}}$ 与候选池推理单价 $c_{\text{infer}}$ 下，设随机基线需 $N_{\text{rand}}$ 条标注，主动学习需 $N_{\text{AL}}$ 条标注并历经 $R$ 轮打分（每轮扫池规模 $|U|$），其盈亏平衡条件为：
  $$R \cdot |U| \cdot c_{\text{infer}} + C_{\text{retrain\_extra}} + C_{\text{delay}} < (N_{\text{rand}} - N_{\text{AL}}) \cdot c_{\text{label}}$$
  工程实务中最大的隐形杀手是**标注队列延迟（Annotation Latency）**：若专家回标周期长达 14 天，同步等待会饿死集群，异步续训则会造成权重漂移令查询分数失效，必须引入批次多样性正则与阶段性检查点对齐。

### 4.2 合成生成与离线蒸馏的硬件瓶颈迁移

| 合成机制 | 计算/延迟特征 | 存储与 I/O 足迹 | 核心系统失效模式 |
| :--- | :--- | :--- | :--- |
| **在线数据增强（CutMix/RandAugment）** | 主机 CPU 实时变换或 GPU 显存混合 | 零额外冷存储 | 主机 CPU 解码与变换饱和，引发 PCIe 下游 GPU 空转 |
| **GAN / 扩散模型 / 物理仿真** | GAN 单次前向快；扩散需 20–50 步去噪极慢；仿真吃 CPU 物理+渲染 | 离线落盘大体积合成集 | **域差距（Domain Gap）**；跨代递归训练触发**模型坍塌（Model Collapse）** |
| **离线知识蒸馏（FP32 Logits）** | 一次性教师全集前向；释放训练期教师 HBM 占用 | 单样本标签从 $\lceil \log_2 K \rceil$ bits 暴涨至 $4K$ Bytes（ImageNet $K=1000$：**2.6 MB $\to$ 5.1 GB，膨胀 2,000×**） | 每 Epoch 额外 5.1 GB 读带宽压垮存储或 PCIe（可用 Top-$k$ 稀疏 Logits 或 FP16/INT8 量化缓解） |

![模型坍塌示意图：每一代递归合成训练都会导致精度持续退化](/assets/images/vol1-09-data-selection/vol1_data_selection_margin_004.svg)

### 4.3 半监督与自监督学习的算力-标注置换及风险半径

- **半监督学习（如 FixMatch）**：用额外 5× 左右的训练算力（对每条无标样本都要跑弱视图前向过滤，通过 0.95 阈值后再跑强视图反向）置换高达 **200×** 的标签缩减（CIFAR-10 仅 250 标签达 94.9%，标注+算力总费降低 8.1×）。核心脆弱点是 OOD 污染与多数类确认偏误。
- **自监督学习与基础模型摊销**：将一次性预训练重投入 $C_{\text{pretrain}}$ 摊销到 $M$ 个下游微调任务，与从零训练 $M$ 次的纯算力盈亏平衡任务数为：
  $$M_{\text{break-even}} = \frac{C_{\text{pretrain}}}{C_{\text{scratch}} - C_{\text{finetune}}}$$
  代入文中案例（$C_{\text{pretrain}} = 10{,}000\text{ GPU-h}$，$C_{\text{scratch}} = 1{,}000$，$C_{\text{finetune}} = 50$）：
  $$M_{\text{break-even}} = \frac{10{,}000}{1{,}000 - 50} = \mathbf{10.53\text{ 个任务}}$$
  但共享基础底座同时带来了**同质化爆炸半径**：上游语料的一处偏见或隐私记忆会辐射至全部下游应用，因此基础模型预训练的去重与质检投入具有全栈最高的杠杆率。

![单一预训练语料缺陷可能波及多个下游任务](/assets/images/vol1-09-data-selection/vol1_data_selection_margin_002.svg)

---

## 模块五：选择工程——打通存储、主机解码与多卡协调

这是最容易让算法工程师“纸面赢麻、上线倒挂”的一环。下面把单张 H100 上 ResNet-50 / ImageNet 的完整物理通路拆开验算：

### 5.1 四阶段流水线瓶颈归因与物化权衡

| 流水线阶段 | 全量 1 Epoch 负载 | 硬件能力 | 阶段耗时 | 离线物化 50% 核心集 | 流式读取再丢弃（50%） |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **1. 本地 NVMe 顺序读** | 148 GB JPEG 归档 | 7 GB/s | 21 s | **10.5 s（减半）** | 21 s（不变！） |
| **2. 主机 CPU 解码+增强** | 128 万张 JPEG | 5,250 img/s（受限主机） | **244 s（实际瓶颈）** | **122 s（减半）** | 仅在解码前过滤才减半 |
| **3. PCIe 主机→设备拷贝** | 193 GB uint8 张量 | 64 GB/s | 3 s | **1.5 s** | **1.5 s** |
| **4. H100 算术执行** | $3.2 \times 10^{16}$ FLOPs | 25% 峰值（10,100 img/s） | 126 s（88 kJ） | **63 s（44 kJ）** | **63 s（44 kJ）** |

<div class="callout" markdown="1">
**工程铁律：看清你的关键路径！**

1. **避免随机读自杀**：若不采用 WebDataset/FFCV 分片顺序流+内存混洗缓冲，而按核心集索引直接随机读散落图像，4 KB 随机读在 HDD 上带来 **375×**、SATA SSD 带来 **13.8×**、NVMe 带来 **1.75×** 带宽跌落，瞬间把系统打回 I/O 受限。
2. **过滤器放错位置白忙活**：当主机 CPU 解码（244 s）慢于 H100 计算（126 s）时，若流式过滤放在解码**之后**，H100 依然要苦等主机解完 128 万张图，端到端一秒也省不下来！必须将索引过滤前置到**解码之前**，或对静态核心集一次性**离线物化重打包**为 74 GB 新分片。
</div>

### 5.2 数据回声（Data Echoing）的稳态利用率公式

当主机准备时间 $T_{\text{prep}}$ 大于加速器单步计算时间 $T_{\text{GPU}}$（即 $r_{\text{pipe}} = T_{\text{prep}} / T_{\text{GPU}} > 1$）时，启用回声因子 $e$（每批复用 $e$ 次）后的稳态加速器利用率为：

$$\eta_{\text{GPU}}(e) = \frac{e \cdot T_{\text{GPU}}}{\max\!\left(T_{\text{prep}},\; e \cdot T_{\text{GPU}}\right)} = \min\!\left(1,\; \frac{e}{r_{\text{pipe}}}\right)$$

- 对于受限主机下的 ResNet-50：$r_{\text{pipe}} = \frac{10{,}100}{5{,}250} \approx 1.92$，无回声（$e=1$）时利用率仅 $1 / 1.92 = \mathbf{52.0\%}$（空等 48%）。
- 取 $e = 2 \ge 1.92$ 时，$\eta_{\text{GPU}}(2) = \mathbf{100\%}$，吞吐拉满至 10,100 img/s，在不增加一颗 CPU 核心的前提下填平全部气泡。
- 取 $e = 3, 4$ 不会带来任何额外吞吐，只会徒增梯度方差与样本相关性。

![数据回声在 e 达到 r_pipe 前持续提升加速器利用率；超过该阈值后不再带来吞吐收益](/assets/images/vol1-09-data-selection/vol1_data_selection_margin_003.svg)

### 5.3 多加速器一致性与架构选型

在单机 2–8 卡分片并行下，**分层选择（Hierarchical Selection）**是兼顾吞吐与统计保真度的主流模式：各卡并行算局部 EL2N 分数 $\to$ 协调进程做全局归一化、覆盖率约束校验与跨分片 MinHash 归并 $\to$ 广播最终索引。对于多卡异步主动学习，必须将打分任务与模型检查点版本号强绑定，并在以下三档间按容忍陈旧度选型：**同步打分（零陈旧、利用率最低）**、**周期刷新 $k_{\text{refresh}}$（生产最常用折中）**、**多检查点鲁棒选择（平滑单步抖动）**。务必监控主机内存与 PCIe 通道——梯度走 NVLink，而分数与嵌入往往挤占主机总线。

---

## 模块六：全生命周期经济建模与跨层决策矩阵

### 6.1 摊销 ROI 与最小回本轮数闭式解

给定一次性研发+预处理投资 $I_0$ 与单轮复用节省 $S_{\text{run}}$，跨 $N_{\text{runs}}$ 轮训练的摊销 ROI 为：

$$\text{ROI}(N_{\text{runs}}) = \frac{N_{\text{runs}} \cdot S_{\text{run}} - I_0}{I_0} \times 100\%$$

盈亏平衡所需最小复用轮数为：

$$N_{\text{break-even}} = \left\lceil \frac{I_0}{S_{\text{run}}} \right\rceil$$

代入 MinHash 去重基础设施案例（$I_0 = 50{,}000 + 5{,}000 = 55{,}000\text{ 美元}$，$S_{\text{run}} = 10{,}000\text{ 美元/轮}$）：$N_{\text{break-even}} = \lceil 5.5 \rceil = \mathbf{6\text{ 轮}}$。第 1 轮看似血亏 $-81.8\%$，第 10 轮翻正至 $+81.8\%$，第 50 轮飙升至 $+809.1\%$。

### 6.2 端到端跨层交互检查清单

数据选择处于全栈最上游，其产物直接决定下游《模型压缩》与《硬件加速》的发挥空间：
1. **表征压缩交互**：高质量去重语料有助于模型学习更紧凑的特征，避免下游剪枝浪费在清理冗余记忆上；但激进裁剪若削弱了长尾表征，下游 INT8/INT4 量化时敏感切片会率先崩塌。
2. **DLRM 容量陷阱**：推荐系统做交互记录去重能减少训练步数，但**无法直接缩小 TB 级嵌入表**——嵌入表按唯一 ID 分配行，唯有剔除冷门 ID 或改造哈希桶映射才能真正释放显存容量。
3. **小模型容量约束（MobileNetV2）**：端侧推理延迟不受训练数据量影响，但过度强力的增强（如针对大型 ViT 设计的强 RandAugment）会让轻量网络欠拟合，必须针对目标容量标定增强强度。

---

## 自测推导与架构思考题

{% details 自测推导 1：动态重打分的频率上限与选择不等式击穿临界点 %}
**题目**：某团队在单张 H100 上训练 ResNet-50（$E = 90$ 个 Epoch，全量单 Epoch 耗时 $T_{\text{ep}} = 126\text{ s}$），采用 20% 核心集（$\rho = 0.2$）。假设使用当前目标模型执行全集前向打分，单次遍历耗时 $c_{\text{score}} \cdot T_{\text{ep}}$，其中 $c_{\text{score}} = 1/3$（即 42 秒）。现计划每隔 $k$ 个 Epoch 动态重打分一次（总重打分次数 $M = \lceil E / k \rceil$，忽略打分后的重打包开销）。
1. 推导满足选择不等式时允许的最大重打分次数 $M_{\max}$；
2. 若希望端到端总墙钟时间至少缩短 **50%**，最小的重打分间隔 $k_{\min}$ 应为多少个 Epoch？

**推导过程**：
1. 选择不等式要求：
   $$M \cdot c_{\text{score}} \cdot T_{\text{ep}} + \rho E \cdot T_{\text{ep}} < E \cdot T_{\text{ep}} \implies M < \frac{(1 - \rho) E}{c_{\text{score}}}$$
   代入 $\rho = 0.2, E = 90, c_{\text{score}} = 1/3$：
   $$M_{\max} < \frac{0.8 \times 90}{1/3} = 216\text{ 次}$$
   可见只要每 Epoch 最多重打分 2 次以下，不等式勉强成立（但若每 Epoch 扫 3 次池子则直接净亏损）。

2. 要求总耗时缩短至少 50%，即总时间 $\le 0.5 E \cdot T_{\text{ep}}$：
   $$M \cdot \frac{1}{3} + 0.2 \times 90 \le 0.5 \times 90 \implies \frac{M}{3} + 18 \le 45 \implies M \le 81\text{ 次}$$
   由于 $M = \lceil 90 / k \rceil \le 81$，当 $k = 1$ 时 $M = 90 > 81$（总耗时 $30 + 18 = 48$ Epoch 折算量，仅省 $46.7\%$）；当 $k = 2$ 时 $M = 45 \le 81$（总耗时 $15 + 18 = 33$ Epoch 折算量，净省 **$63.3\%$**）。
   **结论**：至少每隔 $k_{\min} = \mathbf{2}$ 个 Epoch 刷新一次打分，或改用更轻量的代理模型，才能达成 $\ge 50\%$ 的端到端加速目标。
{% enddetails %}

{% details 自测推导 2：输入受限场景下“离线物化 vs. 流式过滤 vs. 数据回声”联合剖析 %}
**题目**：回到本章 H100 上训练 ResNet-50 / ImageNet（128 万张图，148 GB）的基准配置：主机 CPU 解码与增强总吞吐为 $5{,}250\text{ img/s}$，H100 算力受限吞吐为 $10{,}100\text{ img/s}$，NVMe 顺序读带宽 $7\text{ GB/s}$，PCIe 带宽 $64\text{ GB/s}$。现团队通过静态 EL2N 选出 50% 核心集（64 万张图），请计算以下三种工程实现下**单 Epoch 的实际墙钟耗时**：
- 方案 1：流式读取全量 148 GB 分片，在**解码与增强之后**丢弃未选中的 50% 样本，不启用数据回声；
- 方案 2：流式读取全量 148 GB 分片，在**解码之前**按索引跳过未选中记录（仍保持顺序磁盘读），不启用数据回声；
- 方案 3：方案 2 基础上，在解码与增强之后启用数据回声因子 $e = 2$。

**推导过程**：
各物理阶段在四级流水线并行重叠下的耗时取最大值 $T_{\text{ep}} = \max(T_{\text{disk}}, T_{\text{decode}}, T_{\text{PCIe}}, T_{\text{GPU}})$：
- **方案 1（解码后过滤，无回声）**：
  - $T_{\text{disk}} = 148 / 7 \approx 21.1\text{ s}$
  - $T_{\text{decode}} = 1.28\text{M} / 5{,}250 \approx \mathbf{243.8\text{ s}}$（主机仍解码全部 128 万张！）
  - $T_{\text{PCIe}} = 96.5 / 64 \approx 1.5\text{ s}$
  - $T_{\text{GPU}} = 0.64\text{M} / 10{,}100 \approx 63.4\text{ s}$
  - 实际耗时 = **243.8 秒**——50% 核心集在端到端上节省了 **0 秒**，GPU 利用率跌至 $63.4 / 243.8 = 26\%$！

- **方案 2（解码前过滤，无回声）**：
  - $T_{\text{disk}} = 21.1\text{ s}$（全量顺序读流量不变）
  - $T_{\text{decode}} = 0.64\text{M} / 5{,}250 \approx \mathbf{121.9\text{ s}}$（解码量减半！）
  - $T_{\text{PCIe}} = 1.5\text{ s}$，$T_{\text{GPU}} = 63.4\text{ s}$
  - 实际耗时 = **121.9 秒**——相比原 243.8 s 真实加速 **2×**，但主机解码仍是瓶颈，GPU 仍有近半时间空转（$r_{\text{pipe}} = 121.9 / 63.4 \approx 1.92$）。

- **方案 3（解码前过滤 + 回声 $e = 2$）**：
  - 在 64 万张核心集上以 $e=2$ 复用，若维持总步数对应 64 万样本步（即仅需解码 32 万唯一图，每图复用 2 次），解码耗时降至 $61.0\text{ s}$，此时 $T_{\text{GPU}} = \mathbf{63.4\text{ s}}$ 成为瓶颈，GPU 利用率拉满至 **100%**；若仍需覆盖全部 64 万唯一图，则耗时 121.9 s 内执行了 128 万样本步（相当于 2 个核心集 Epoch），同样将 GPU 利用率从 52% 拉满至 **100%**（前提是验证回声复用不损收敛精度）。
{% enddetails %}

{% details 架构思考题 3：医疗重尾视觉任务的多策略组合架构设计 %}
**题目**：某医疗 AI 团队手握 50 万张无标注病理切片，其中 5 类罕见致命病变合计占比不足 0.5%。专家标注成本高达 25 美元/张，标注队列平均回标延迟 10 天，总标注预算 25 万美元（最多买 10,000 张标注）。团队拥有一台 8×H100 服务器，拟在未来一年内基于该数据迭代训练 40 轮模型。请结合本章框架设计端到端数据选择与系统落地架构。

**参考架构解析**：
1. **第一步（瓶颈定位与反模式排雷）**：主导瓶颈是**极高标注单价 + 极端重尾覆盖风险 + 长标注队列延迟**，算力高度充裕（8×H100 远超 10,000 张图像的监督训练需求）。**严禁**照搬 ImageNet 的 50% 无约束 EL2N 剪枝，也**严禁**做单样本高频同步主动学习（10 天延迟会彻底摧毁闭环）。
2. **第二步（充分利用 50 万无标注资产与过剩算力）**：
   - 先在 50 万无标注切片上执行**跨分片感知哈希/嵌入去重**（成本在 40 轮迭代中充分摊销，并严防后续划分泄漏）。
   - 利用充裕的 8×H100 执行**自监督领域预训练（如 MAE 或 MoCo）**，将 50 万张真实病理切片转化为可复用特征底座，大幅压缩后续微调所需的标注量。
3. **第三步（抗延迟批量主动学习 + 覆盖率下限）**：
   - 借助预训练嵌入执行 **$k$-Center / 聚类多样性采样** 构造初始种子集（如 2,000 张），优先确保覆盖所有特征簇与潜在罕见形态。
   - 采用**大批量多样性感知主动学习**（如分 4 轮、每轮批量派发 2,000 张），每轮结合委员会不确定性与嵌入多样性过滤，将 10 天专家标注周转隐藏在离线轮次边界之间，而非阻塞在线训练。
   - 在已标集与半监督伪标注（仅针对高置信常见良性类，对 5 类罕见病变绝不盲目套用高阈值伪标以防漏杀）中，为 5 类罕见病变设定**硬覆盖率下限**，并在独立真实留出集上按**罕见类召回率与切片级 AUC** 而非总体准确率做验收。
{% enddetails %}
