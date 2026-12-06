![边缘智能系统精研总览：从单机物理墙、内存带宽瓶到百万终端联邦协同的硬核工程地图](/assets/images/vol2-11-edge-intelligence/cover_edge_intelligence_blueprint_labeled.webp)

<div class="callout" markdown="1">

**核心工程地图（读前先看全局）**

本章的核心命题绝不是“把云端模型搬到手机上跑”，而是**当算力、内存、散热与网络控制权彻底脱离数据中心后，如何重算整套机器学习系统经济学与分布式协议**。全文所有技术细节都可以收束为五条硬核系统主线：
1. **范式重读（C³ 与机群定律翻转）**：在原型 C（联邦 MobileNet）中，数据中心“把 1 份任务切给 $N$ 张卡算”的并行逻辑彻底翻转，变为“$N$ 台设备各自独立训练局部副本，最慢且被等待的设备锁死轮次下界”。
2. **内存与带宽双墙定量核算**：从纯推理切向端侧微调，峰值内存膨胀 $4\text{--}12\times$、单步 DRAM 访存流量暴涨至纯权重读取的 $20\times$（800 MB vs. 40 MB），在 51–77 GB/s 移动 LPDDR 窄总线上，**带宽而非峰值 TOPS 才是绑定约束**。
3. **三元准入不等式即人群采样器**：单机能耗、热包络与前台延迟准入条件不仅决定某台手机能不能训练，更直接决定了全局联邦模型的覆盖比（Coverage Ratio）——**准入策略即采样策略**。
4. **三大支柱的资源正交拆分**：模型自适应缩减 $M_{\text{train}}$ 与 $M_{\text{activations}}$，数据效率榨取稀疏监督并控住遗忘，联邦协同在窄上行、陈旧度与密态约束下收敛达标时间 $T_{\text{target}}(E)$。
5. **发布契约升级**：一旦权重在发布后于终端持续演化，MLOps 的交付物从“不可变二进制权重”升级为“版本化自适应策略 + 影子门控 + 原子回滚基线”。

</div>

## 1. 边缘学习范式与机群定律重读

理解边缘智能的第一步，是用**单机铁律（Iron Law）**与**机群定律（Fleet Law）**精准刻画它与数据中心分布式训练的物理差异。

在数据中心同步数据并行训练中，单个全局 Batch 的计算工作量 $O$ 均匀切分给 $N$ 张同构加速器，机群定律中的计算项按 $O / (N \cdot R_{\text{peak}} \cdot \eta_{\text{hw}})$ 缩减，而通信发生在低延迟高带宽的 NVLink / InfiniBand 织物上。但到了边缘侧（原型 C：联邦 MobileNet），架构边界发生了根本性反转：

- **计算项不再除以 $N$**：每台入选客户端 $k \in \{1, \dots, K\}$ 都在各自私有数据 $\mathcal{D}_k$ 上独立跑完 $E$ 轮本地训练。同步联邦轮次的计算时长由“被协调器等待的最慢客户端”决定：
  $$
  T_{\text{comp,round}} = \max_{k \in \mathcal{K}_{\text{accepted}}} \left( \frac{O_k(E)}{R_{\text{peak},k} \cdot \eta_{\text{hw},k}} \right)
  $$
- **通信项受限于广域网非对称上行**：不再是数百 GB/s 的集群互联，而是 1–10 Mb/s、随时掉线的移动上行链路，通信项为 $D_{\text{vol}} / \text{BW}_{\text{uplink},k}$ 叠加协议握手与重传。
- **同步项与掉线直接挂钩**：服务器必须等待至少 $K_{\text{target}}$ 台设备回传（且满足安全聚合的最低幸存门槛），否则整轮作废。

![纯本地、集中式云端与联邦学习的边界切分：三种架构的本质区别在于跨越设备边界（虚线）的状态载荷，而非单向演进关系。](/assets/images/vol2-11-edge-intelligence/centralized-vs-decentralized.svg)

### 端侧学习的四项立项铁律（何时不该做端侧训练）

系统架构师在拍板引入端侧梯度更新之前，必须先用“最小复杂度原则”排除三类更廉价的工程替代方案：

| 候选架构 | 跨越设备边界的数据 | 是否运行端侧反向传播 | 典型适用边界 | 常见误判陷阱 |
| :--- | :--- | :--- | :--- | :--- |
| **静态模型 + 本地特征/查表** | 无（仅定期拉取基础模型） | 否 | 偏好过滤、常用词查表、低延迟离线推理 | 误将“前台推理低延迟（如 $<33\text{ ms}$）”等同于“必须在端侧训练” |
| **受控云端微调** | 经授权脱敏/加密样本 | 否 | 允许数据回传、更新时效宽裕、合规框架齐备 | 忽视广域网回传成本与后端存储合规压力 |
| **纯本地端侧自适应** | 无 | 是 | 强个人特异分布、离线断网场景、严禁数据出端 | 孤立学习无法跨群体泛化，且需端侧独立防遗忘与验证 |
| **联邦学习（FL）** | 下载 $\theta$，上传 $\Delta\theta$ 与元数据 | 是 | 原始数据不可出端但需汇聚群体共性知识 | 误以为“数据不出端 = 自动满足隐私合规”（忽略梯度反演与参与元数据泄露） |

以 Gboard 为典型工程参照，必须清晰区分**推理时本地上下文个性化**（下一词预测、Smart Compose 实时重打分，零反向传播开销）与**后台异步联邦参数更新**（周期性改进共享语言模型）这两条完全解耦的系统路径：

![Gboard 端侧交互预测机制：请求时本地重打分满足实时个性化与毫秒级延迟，与后台异步运行的联邦参数更新严格解耦。](/assets/images/vol2-11-edge-intelligence/ondevice_gboard_example.png)

## 2. 设计约束：内存放大、带宽墙与准入不等式

将一台能跑推理的设备改造成能跑微调的设备，物理约束不是温和递增，而是呈现量级跳变。

### 2.1 内存膨胀（4–12×）与单步 DRAM 流量（20×）精确推导

以本章基准 **10M 参数 FP32 模型**为例，逐张量拆解推理与全参数 Adam 训练的静态容量与动态流量：

1. **峰值常驻容量拆解（对应 4–12$\times$ 区间）**：
   - 模型权重 $\mathbf{W}$：$10^7 \times 4\text{ B} = 40\text{ MB}$（基准 $1\times$）
   - 权重梯度 $\nabla \mathbf{W}$：$40\text{ MB}$（$+1\times$）
   - Adam 一阶/二阶动量 $(m, v)$：$2 \times 40\text{ MB} = 80\text{ MB}$（$+2\times$）
   - **静态训练态下界**：权重 + 梯度 + Adam 状态 = $160\text{ MB} = \mathbf{4\times}$ 权重体积（即激活可忽略时的硬下界）。
   - **动态保存激活**：若反向传播需缓存相当于权重 $5\times$ 至 $8\times$ 的中间特征图（本例取 $5\times = 200\text{ MB}$），总工作集攀升至 $160 + 200 = \mathbf{360\text{ MB}}$（$\mathbf{9\times}$ 放大，高分辨率/大 Batch 下可达 $\mathbf{12\times}$）。

2. **单步 DRAM 流量拆解（为什么带宽比 TOPS 致命）**：
   假设各张量在无片上缓存复用下每用一次即穿越一次主存总线：
   - **前向传播**：读权重（40 MB）+ 写保存激活（200 MB）= $240\text{ MB}$
   - **反向传播**：重读保存激活（200 MB）+ 重读权重（40 MB）+ 写梯度（40 MB）= $280\text{ MB}$
   - **Adam 参数更新**：读权重、梯度与双动量（$40 + 40 + 80 = 160\text{ MB}$）+ 写回新权重与双动量（$40 + 80 = 120\text{ MB}$）= $280\text{ MB}$
   - **单步总访存量**：$240 + 280 + 280 = \mathbf{800\text{ MB}}$，高达单次推理权重读取量（40 MB）的 **$\mathbf{20\times}$**！
   - **Roofline 带宽下界**：按 Apple A17 Pro（LPDDR5）峰值带宽 $51\text{ GB/s}$ 计算，仅搬运这 800 MB 数据就至少耗时：
     $$
     T_{\text{mem,step}} = \frac{0.8\text{ GB}}{51\text{ GB/s}} \approx 15.7\text{ ms}
     $$
     与数据中心 H100 HBM3 的 $3,350\text{ GB/s}$ 相比，移动旗舰总线（51–77 GB/s）窄了 **44–65$\times$**。更关键的是，上述 800 MB 流量中，三次权重读取仅占 $120 / 800 = \mathbf{15\%}$！因此，**仅对冻结基础权重做 4-bit 量化无法消除占 85% 的激活、梯度与优化器读写风暴**。

![数据中心 HBM 与旗舰手机 LPDDR 带宽阶梯：44–65 倍的物理带宽鸿沟使小批量端侧更新与解码一样彻底受限于访存项 $D_{\text{vol}} / \text{BW}$。](/assets/images/vol2-11-edge-intelligence/edge_intelligence_bandwidth_ladder.svg)

### 2.2 峰值工作内存方程与硬件光谱

手机标称 8 GB RAM 极具欺骗性：扣除操作系统与前台常驻后，后台任务配额往往仅 **200–300 MB**（单次 50–100 MB 的输入法梯度更新瞬间吃掉四分之一配额）。因此，一切自适应设计必须死守**工作内存分解方程**：

$$
M_{\text{peak}} = \underbrace{M_{\text{weights,resident}}}_{\text{常驻骨干权重}} + \underbrace{M_{\text{train}}}_{\text{可训练参数+梯度+优化器}} + \max_t \left[ \underbrace{M_{\text{activations}}(t)}_{\text{存活中间激活}} + \underbrace{M_{\text{workspace}}(t)}_{\text{算子临时区与Flash暂存}} \right]
$$

准入条件为 $M_{\text{peak}} + M_{\text{reserve}} \le M_{\text{device}}$。

![后台内存配额占用示意：单次端侧梯度更新便消耗掉操作系统授予后台任务的四分之一内存配额。](/assets/images/vol2-11-edge-intelligence/vol2_edge_intelligence_margin_001.svg)

![端侧自适应内存预算模型：将工作内存精确拆分为常驻权重、可训练态、动态激活与工作区峰值四项，其总和必须严格落在扣除系统与前台预留后的可用天花板之内。](/assets/images/vol2-11-edge-intelligence/tinytl-memory-budget.svg)

跨边缘硬件光谱，内存容量从旗舰手机（16 GB）到微控制器（Arduino Nano 33 BLE Sense 256 KB SRAM / STM32F4 192 KB SRAM）跨度达 **65,536$\times$**（超过四个数量级）。在 256 KB SRAM 上，哪怕一个处理 $64 \times 64$ 分辨率的 10 层卷积网络，每通道 FP32 特征图即占 $64 \times 64 \times 4 = 16\text{ KB}$，寥寥几通道就足以在零梯度、零优化器状态下击穿整片 SRAM。

![边缘设备内存容量阶梯：跨越超过四个数量级的硬件落差决定了不同层级设备根本无法共享同一套训练配置。](/assets/images/vol2-11-edge-intelligence/edge_intelligence_device_memory_ladder.svg)

### 2.3 算子回退风险与“硅片红利”的陷阱

标称 35 TOPS 的移动 NPU（如 Apple A17 Pro）面向的是固定权重前向推理。工程上必须严格执行**五步更新路径剖析（Update-Path Audit）**：逐算子核对前向、反向与优化器到底落在 NPU、GPU 还是 CPU 上，并计入每次跨处理器拷贝的延迟与双份内存驻留。

根据 Amdahl 定律思想，假设前向推理在 NPU 上享有 $20\times$ 延迟与 $60\times$ 能效的“硅片红利”（相对 CPU 上 38.5 ms 的 MobileNetV2 基线），但反向传播（约为前向 $2\times$ 工作量）因缺乏 NPU 算子支持被迫回退到 CPU，那么单步总时长为：
$$
T_{\text{step}} \approx \frac{38.5}{20} + 2 \times 38.5 + T_{\text{copy}} \approx 1.93 + 77.0 + T_{\text{copy}} \ge 78.9\text{ ms}
$$
**NPU 带来的 20× 加速红利在端侧训练中被 CPU 反向回退稀释得所剩无几**。同样，在 MCU 级芯片（如 Syntiant Core 2 / STM32N6，单次 KWS 推理 30–160 $\text{µJ}$）上，10 mW 活跃训练每秒耗能相当于上百次推理，必须以全周期能耗预算而非单次推理能耗来评估可行性。

### 2.4 三元后台准入不等式（物理安全边界）

端侧后台训练不是“闲着就跑”，而是一道必须实时在线重算、且随时可撤销的三元硬约束：

$$
\underbrace{E_{\text{update}} \le E_{\text{slack}}}_{\text{电量余量约束}} \quad \land \quad
\underbrace{P_{\text{device}} + P_{\text{update}} \le P_{\text{thermal}}}_{\text{热包络约束（典型手机持续 2–3 W）}} \quad \land \quad
\underbrace{L_{\text{lat,fg}} + \Delta L_{\text{lat,fg}}^{\text{wc}} \le T_{\text{deadline}}}_{\text{最坏干扰下前台 SLO 约束}}
$$

- **关键工程判据 1**：插电充电只能放宽第一项 $E_{\text{slack}}$，绝不豁免热节流（$P_{\text{thermal}}$）与前台触控/语音/相机延迟（$T_{\text{deadline}}$）。
- **关键工程判据 2**：按 4.5 W 后台微调跑 30 分钟消耗 $2.25\text{ Wh}$ 计，单次更新即可吃掉 15 Wh 手机电池的 **15%**，这也是生产系统强制叠加“充电 + Wi-Fi + 闲置 + 每日能耗封顶”的物理根源。
- **关键工程判据 3**：该不等式在单机侧保护了用户体验，但在机群侧直接变成了**高门槛过滤器**——老旧低端机与不规律充电用户极难过关，从而引发后文的参与偏斜。

## 3. 支柱一：模型自适应——精准狙击 $M_{\text{peak}}$ 的不同项

所有端侧自适应都建立在**云端预训练迁移**的前提下。从反向传播链式法则出发，就能一眼看穿不同参数高效微调（PEFT）方法在内存预算方程上的真实落点：

对于任意线性/卷积层 $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$：
$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \mathbf{x}^T, \qquad
\frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}, \qquad
\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \mathbf{W}^T \frac{\partial \mathcal{L}}{\partial \mathbf{y}}
$$

这三条导数公式直接推导出四条铁律：
1. **冻结 $\mathbf{W}$ 仅训 $\mathbf{b}$（Bias-Only）**：省去了 $\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$，从而**无需再为该线性层保存输入 $\mathbf{x}$**，同时将权重梯度与优化器状态从 $M_{\text{train}}$ 移除（可训练参数缩减 100–1000$\times$）。但若要更新浅层偏置，$\frac{\partial \mathcal{L}}{\partial \mathbf{x}}$ 仍须穿过深层骨干，路径上的 ReLU 掩码与归一化层统计量仍占激活内存。
2. **TinyTL 轻量残差模块**：既省去骨干卷积输入缓存，又通过空间下采样 + 窄通道投影把旁路可训练卷积的输入激活压到极小，从而在迁移基准上同时削减 $M_{\text{train}}$ 与 $M_{\text{activations}}$，实现高达 **6.5$\times$** 的总内存压降（旁路仅增约 3.8% 内存）。
3. **仅训练分类头（Head-Only）**：反向传播在骨干出口处即告截断，骨干全程零激活缓存，支持集嵌入前向提取一次即可跨步复用——这是唯一彻底清空骨干 $M_{\text{activations}}$ 的方案，代价是无法学习骨干缺失的新特征。
4. **残差适配器 vs. LoRA**：
   - 残差适配器 $\mathbf{h}' = \mathbf{h} + \mathbf{W}_2 \sigma(\mathbf{W}_1 \mathbf{h})$ 单模块参数为 $2dr + r + d$（$d=768, r=16 \Rightarrow 25,360$ 参数 $\approx 50.7\text{ KB}$ FP16），多场景热切换时单场景边际存储相对全模型副本可省 **200$\times$**（10 场景 42 MB vs. 400 MB，总省 9.5$\times$），但推理期存在非线性旁路算子开销。
   - LoRA $\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$ 将参数从 $mn$ 压至 $r(m+n)$（$768 \times 768, r=4$ 仅 6,144 参数，降幅 99%），单用户固定场景下可于服务前折叠进 $\mathbf{W}_0 + \mathbf{B}\mathbf{A}$ 实现**零推理额外算力**（量化底座需重新量化校准）。
5. **任务自适应稀疏更新（TinyTrain）**：通过“云端元训练 → 按单位 KB 精度收益做贡献度排序并按设备预算截断 → 端侧仅更新入选层/通道”三阶段精准投放有限更新预算；但务必核验共享反向路径上的激活依赖与离线剖析开销。

![TinyTL 内存削减本质：冻结卷积骨干后，并非靠缩短反向传播路径省内存，而是靠取消骨干高分辨率输入缓存并以极小下采样特征驱动轻量残差旁路。](/assets/images/vol2-11-edge-intelligence/tinytl-architecture.svg)

![LoRA 低秩旁路结构：训练期仅 $\mathbf{A}, \mathbf{B}$ 产生梯度与优化器状态；服务期若格式兼容可折叠回 $\mathbf{W}_0$ 消除额外推理算子。](/assets/images/vol2-11-edge-intelligence/adapter-lora-arch.svg)

![多场景适配器切换的存储优势：每个新增上下文仅需追加 KB 级适配器而非 MB/GB 级完整骨干副本。](/assets/images/vol2-11-edge-intelligence/vol2_edge_intelligence_margin_002.svg)

![选择性端侧微调三阶段流水线（TinyTrain 范式）：云端元训练 → 贡献度剖析按设备预算划截断线 → 端侧稀疏微调。](/assets/images/vol2-11-edge-intelligence/ondevice-pretraining.svg)

### 硬件层级 × 业务形态选型决策表

| 设备层级 | 实际可用 ML 内存（非总 RAM） | 推荐自适应机制 | 核心选型逻辑 |
| :--- | :--- | :--- | :--- |
| **Tier 1（旗舰手机）** | 总 RAM $\ge 8$ GB，专用 NPU | 多场景切换选**残差适配器**；单用户低延迟选**合并式 LoRA**（如 $r=32$） | 兼顾高表达力与推理延迟/切换灵活性 |
| **Tier 2（中端手机）** | 总 RAM 1–8 GB | **合并式 LoRA**（如 $r=16$）或选择性稀疏层更新 | 推理前折叠省去旁路算力，压缩通信载荷 |
| **Tier 3（入门机 / IoT / MCU）** | 总 RAM $<1$ GB（或 4 GB 入门机仅余 $<1$ GB 后台配额） | **纯偏置更新**、**仅训分类头** 或 **TinyTL** | 死守 $M_{\text{peak}}$ 天花板，绝不触碰完整激活栈 |

{% details 自测推导 1：为什么给 7B FP16 手机模型挂上 50 MB LoRA 依然会直接 OOM？ %}

**工程拆解**：
1. 7B 模型在 FP16 下的冻结基础权重 $M_{\text{weights,resident}}$ 高达 $7 \times 10^9 \times 2\text{ B} = \mathbf{14\text{ GB}}$，已经远超 8 GB 智能手机的物理总内存。
2. 50 MB 只是 LoRA 因子 $(\mathbf{A}, \mathbf{B})$ 的**通信载荷/参数存储**，对应 $M_{\text{train}}$ 里的参数本身。开启 Adam 训练后，LoRA 对应的参数+梯度+双动量仍占约 $4 \times 50 = 200\text{ MB}$（若维持 FP32 主权重与优化器状态则更高）。
3. 更致命的是，LoRA 插在 Transformer 各层中，反向传播必须贯穿整座 7B 骨干，因此 $M_{\text{activations}}(t)$ 仍需保存各层前向激活（除非辅以激进激活检查点）。
4. **可行解**：必须先将 7B 冻结底座量化至 INT4（权重降至约 3.5 GB，配合 QLoRA 思想）或换用更小分层底座（如 1B–3B），同时启用激活检查点、微批大小 $B=1$ 及缩短序列长度，再对照后台内存配额 $M_{\text{device}} - M_{\text{reserve}}$ 做真机实测。

{% enddetails %}

## 4. 支柱二：数据效率与防灾难性遗忘

边缘数据面临**标签极度稀缺、强时间相关、高度 non-IID 与隐式反馈失真**四重困境。工程上按瓶颈组合三项手段：

1. **少样本与流式自适应**：利用 5–10 条支持样本微调分类头或原型中心（如自定义唤醒词），流式更新 $\theta_{t+1} = \theta_t - \eta_t \nabla \mathcal{L}(x_t;\theta_t)$ 仅在准入窗口内触发。核心风控在于**严防隐式代理指标欺骗**（例如用户顺手点选错误自动纠错）与**必须独立测量负类误触发率**。
2. **经验回放对抗灾难性遗忘**：顺序梯度更新会迅速覆写旧任务权重。端侧受限于内存，通常用固定容量**环形缓冲区**或**蓄水池采样**保存压缩特征，在每步更新中抽取批大小 $B$ 混合回放。必须同步管理两项隐性系统负债：**编码器版本升级导致旧特征失效**，以及**高频回放写入加速端侧 Flash 磨损**。
3. **压缩表征与存储扩展**：用冻结编码器提取 64–512 维嵌入 $\mathbf{z}_i = f(x_i)$，或用字典学习 $\mathbf{X} \approx \boldsymbol{\Phi}_{\text{dict}} \mathbf{C}$ 存稀疏系数，或将 20 ms 音频窗（640 B）压缩为 12–13 维 MFCC（约 50 B，单窗压缩约 **13$\times$**）。**安全红线：低维嵌入绝非匿名化数据**，仍可遭反演与属性推断，必须执行与原始数据同等的加密与留存管制。

![灾难性遗忘曲线示意：仅在最新流式样本上微调会令模型在既有任务上的准确率迅速崩塌，且总体均值往往掩盖稀有类别的严重退化。](/assets/images/vol2-11-edge-intelligence/vol2_edge_intelligence_margin_003.svg)

## 5. 支柱三：联邦学习算法与大规模机群系统

联邦学习将单机学习接入群体协同，但一切协议设计都必须首先区分 **Cross-Device（百万级不可靠消费终端，用户/设备为隐私单元，默认高掉线）** 与 **Cross-Silo（少量已知机构，稳定成员，机构/记录为隐私单元）**。

### 5.1 FedAvg、客户端漂移与达标时间 $T_{\text{target}}(E)$

标准 FedAvg 执行按样本加权聚合：
$$
\theta^{t+1} = \sum_{k=1}^{N_{\text{clients}}} \frac{n_k}{n_{\text{round}}} \theta_k^{t+1}
$$
**架构师须显式抉择加权口径**：$n_k / n_{\text{round}}$ 是样本加权（重度用户主导模型），$1 / N_{\text{clients}}$（配单客户端裁剪）是用户加权，两者优化的是不同的业务目标。

![FedAvg 四步生产闭环：超额挑选下发 $\theta^t$ → 本地 $E$ 轮 SGD → 截止线前上传（剔除慢节点）→ 按样本加权聚合。](/assets/images/vol2-11-edge-intelligence/federated-averaging-cycle.svg)

增大本地训练轮次 $E$ 的物理效应是双刃剑，只能通过实测**总达标挂钟时间**评判：
$$
T_{\text{target}}(E) = \sum_{r=1}^{R(E)} t_r(E)
$$
- **收益侧**：减少通信同步轮数 $R(E)$。在 1–10 Mb/s 上行链路上，传输 50 MB 适配器单轮需 40 s 至 6.7 min；网络越慢，最优 $E^*$ 越向右移（理论模型中可由快网 $E^*=10$ 移至慢网 $E^*=40$）。
- **惩罚侧**：拉长单轮最慢客户端计算耗时 $t_r(E)$，同时在 non-IID 分布下急剧放大**客户端漂移（Client Drift）**，反而推高所需达标轮数 $R(E)$。
- **纠偏算法权衡**：**FedProx** 通过近端项 $\frac{\mu}{2}\|\theta - \theta_{\text{global}}^t\|^2$ 抑制漂移并兼容异构步数（零额外通信）；**SCAFFOLD** 用控制变量校正梯度方向，收敛更强但通信量近似翻倍且依赖同一客户端重复回归，因此偏向 Cross-Silo 而非 Cross-Device。

![本地计算量 $E$ 的双路径时间线：大 $E$ 虽使轮数减半，但单轮拉长叠加客户端漂移额外增加轮次，最终反而不如中等 $E$ 率先达成质量目标。](/assets/images/vol2-11-edge-intelligence/federated-round-timeline.svg)

### 5.2 客户端调度、覆盖比漏斗与超额挑选

保护单机的准入不等式在机群层面制造了系统性的**参与偏斜**，用分群**覆盖比**量化：
$$
\text{Coverage Ratio}_g = \frac{P(\text{completed update} \in g)}{P(\text{deployed fleet} \in g)}
$$

![从全量部署机群到最终聚合的覆盖比漏斗：单机准入过滤与轮次截止线双重收割低端分群，在已准入池内均匀采样只会原样传递偏斜。](/assets/images/vol2-11-edge-intelligence/participation-coverage-funnel.svg)

由于遵循**可行性优先于公平性**原则，调度器永远看不到被准入过滤剔除的设备。为截断高达中位数 $10\times$ 的慢节点长尾，生产系统普遍采用 **超额挑选（Over-Selection，$K_{\text{candidates}} \approx 1.3 \times K_{\text{target}}$）**，收齐目标份数即刻关门。但务必警惕其双重副作用：（1）最先被丢弃的慢节点恰恰是低端弱网分群，进一步压低其覆盖比；（2）在安全聚合协议中，被协调器提前舍弃的已完成密钥协商客户端等同于掉线，会触发额外的秘密共享恢复通信！

![超额挑选与慢节点截断条带：凑齐 $K_{\text{target}}$ 份有效更新即关闭轮次以控制同步项耗时，但同时丢弃了尾部慢设备。](/assets/images/vol2-11-edge-intelligence/edge_intelligence_straggler_cutoff_strip.svg)

### 5.3 完整通信总账与压缩盈亏平衡推导

单轮真实通信总量必须同时计入四项：
$$
M_r = M_{\text{download},r} + M_{\text{upload},r} + M_{\text{protocol},r} + M_{\text{retry},r}
$$

**核心算例警示（单轮 80× 压缩 ≠ 省流量）**：若本地每周产生 200 MB 原始图像，单轮压缩更新为 2.5 MB，则单轮上行压缩比为 $80\times$。设每周调度 $R_{\text{wk}}$ 轮，仅看上行更新项的盈亏平衡点即 $R_{\text{wk}} = 80$：
- 每天 1 轮（$R_{\text{wk}} = 7$）：周上行 $17.5\text{ MB} \ll 200\text{ MB}$（显著省流）；
- 每小时 1 轮（$R_{\text{wk}} = 168$）：周上行 $420\text{ MB} > 200\text{ MB}$（**反而比直接传原图更费带宽**，尚未计入下载、协议与重传）。

![单轮压缩更新 vs. 周原始图像上传：80 倍单轮优势在高频轮次调度下会被迅速反超。](/assets/images/vol2-11-edge-intelligence/vol2_edge_intelligence_margin_004.svg)

![三大梯度压缩机制对比：FP32 全量传输、零持久残差状态的 INT8 量化（4× 数值缩减）以及需维护等大残差并编码坐标的 Top-k 稀疏化。](/assets/images/vol2-11-edge-intelligence/gradient-compression.svg)

### 5.4 联邦个性化与反向穿透深度

个性化目标 $\min_{\theta_1,\dots,\theta_N} \sum_k \big(\mathcal{L}_k(\theta_k) + \lambda_{\text{reg}}\mathcal{R}(\theta_k, \theta_{\text{global}})\big)$ 涵盖本地微调、个性化层（FedPer）、聚类 FL 与元学习（MAML）。下图中虚线反向路径直观揭示了三类个性化结构在激活内存上的根本差别：

![联邦个性化三种微调路径对比：仅训练分类头将反向传播截断在编码器出口从而清空骨干激活缓存，而分布于骨干各层的适配器仍需全深度反向穿透。](/assets/images/vol2-11-edge-intelligence/personalization-arch.svg)

### 5.5 安全聚合（SecAgg）、差分隐私与四大系统冲突

安全聚合通过 Diffie-Hellman 成对零和掩码（$\mathbf{y}_A = \Delta\theta_A + \mathbf{s}, \mathbf{y}_B = \Delta\theta_B - \mathbf{s} \Rightarrow \mathbf{y}_A + \mathbf{y}_B = \Delta\theta_A + \Delta\theta_B$）隐藏个体提交，而差分隐私通过范数裁剪 + 校准噪声 + 跨轮隐私会计日志 $(\epsilon, \delta)$ 保护发布输出。

![安全聚合成对掩码协议：单份密文在服务器视角呈现纯随机噪声，求和后成对掩码精确抵消恢复无损聚合和。](/assets/images/vol2-11-edge-intelligence/secure-agg.svg)

**架构师必须牢记安全聚合引发的四大底层协议冲突**：

| 冲突对象 | 冲突机理（为何直接拼接会崩溃） | 工程化解路径 |
| :--- | :--- | :--- |
| **客户端掉线与超额挑选** | 掉线客户端的成对掩码未抵消导致总和污染；被超额挑选丢弃的慢节点在协议视角等同掉线 | 引入 Shamir 秘密共享门限恢复（额外通信轮次）与硬性参与下限（Participation Floor） |
| **更新量化与 Top-$k$ 稀疏化** | 服务器在模整数域逐元素求密文和，无法读取单客户端独立缩放系数或稀疏索引表 | 强制全员统一固定定点缩放系数；稀疏化改用全员共享坐标模板或 Sketch |
| **拜占庭鲁棒聚合（Krum 等）** | Krum/截尾均值需审查单客户端更新剔除离群投毒，而 SecAgg 刻意隐藏个体更新 | 掩码前执行端侧范数裁剪、硬件远程证明，或采用支持密态稳健统计的专用密码学协议 |
| **缓冲异步聚合（FedBuff）** | 异步缓冲区随到随聚，成员不固定，且按到达时陈旧度加权会缩放掩码破坏抵消 | 放弃常规同步成对 SecAgg，采用专为异步缓冲设计的安全聚合协议 |

{% details 自测推导 2：为什么同秩 LoRA 联邦聚合绝不能对 $\mathbf{A}_k$ 和 $\mathbf{B}_k$ 分别求平均？ %}

**严格数学证明**：
设 $N$ 台同层级设备在相同冻结骨干 $\mathbf{W}_0$ 上各自训练出秩为 $r$ 的 LoRA 因子 $(\mathbf{A}_k, \mathbf{B}_k)$，第 $k$ 台设备的真实有效权重增量为 $\Delta\mathbf{W}_k = \mathbf{B}_k \mathbf{A}_k$。

正确的联邦平均权重更新应为：
$$
\Delta\mathbf{W}_{\text{exact}} = \frac{1}{N} \sum_{k=1}^{N} \mathbf{B}_k \mathbf{A}_k
$$

如果协调器图省事，分别对 $\mathbf{B}_k$ 和 $\mathbf{A}_k$ 求平均得到 $\bar{\mathbf{B}} = \frac{1}{N}\sum_{i=1}^N \mathbf{B}_i$ 与 $\bar{\mathbf{A}} = \frac{1}{N}\sum_{j=1}^N \mathbf{A}_j$，再令客户端相乘重构权重增量，实际得到的是：
$$
\bar{\mathbf{B}}\bar{\mathbf{A}} = \frac{1}{N^2} \sum_{i=1}^{N} \mathbf{B}_i \mathbf{A}_i + \underbrace{\frac{1}{N^2} \sum_{i \neq j} \mathbf{B}_i \mathbf{A}_j}_{\text{未经任何设备训练的噪声交叉项}}
$$
1. 有效项不仅被缩水了 $1/N$，还混入了 $N(N-1)$ 个跨客户端无意义交叉项 $\mathbf{B}_i \mathbf{A}_j$（不同设备的低秩子空间基并不对齐）。
2. **正确做法**：服务器先逐客户端还原 $\Delta\mathbf{W}_k = \mathbf{B}_k \mathbf{A}_k$ 再求和平均得到 $\Delta\mathbf{W}_{\text{exact}}$。由于多个秩-$r$ 矩阵之和的秩最高可达 $\min(Nr, m, n)$，随后需将其直接折叠进全局基座 $\mathbf{W}_0 \leftarrow \mathbf{W}_0 + \Delta\mathbf{W}_{\text{exact}}$（下一轮重新初始化低秩适配器），或经 SVD 截断回秩 $r$ 后再下发。至于不同秩（如 $r=32$ vs. $r=16$）或纯偏置层级之间，更必须分桶聚合或映射至公共参数空间。

{% enddetails %}

## 6. 持续自适应、三支柱分层整合与异构编排

百万级手机机群的算力异构绝非理论夸张：即便剔除微控制器，ETH Zurich AI Benchmark 实测中 2020–2026 年主流手机处理器-运行时得分跨越 **400$\times$**（2024–2025 旗舰间因软件加速栈差异仍相差 **14$\times$**）。因此，生产系统必须用**统一分层策略**把模型自适应、数据效率与联邦协同锁定在各自硬件包络内。

以 **5000 万设备语音助手**为例：
- **Tier 1（20%，旗舰机）**：合并式 LoRA（$r=32$）+ 100 MB 回放缓冲 + 5–10 次有效交互冷启动；
- **Tier 2（60%，中端机）**：合并式 LoRA（$r=16$）+ 居中回放缓冲；
- **Tier 3（20%，入门机，后台学习配额 $<1$ GB）**：纯偏置更新 + 10 MB 回放缓冲。
- **长期防遗忘**：面对日产 260 万帧视频（30 fps）或 860 万条加速度读数（100 Hz）的无标签传感流，结合自监督对比学习、**EWC**（对角费雪信息惩罚，以参数等大统计量换取零样本存储）、经验回放与可恢复基线，对每个更新窗口执行“新任务增益 + 旧任务留存”双验收。

![分层自适应系统决策树：沿“自适应需求强度 → 设备实测预算 → 跨设备共享价值”三问将各终端路由至匹配支柱，并按威胁模型叠加联邦与隐私控制。](/assets/images/vol2-11-edge-intelligence/tiered-adaptation.svg)

## 7. 生产级 Edge MLOps、可观测性盲区与抗投毒控制链

当权重在终端持续自我改写后，传统的云端 MLOps 范式在四个维度同时失效，必须重构为闭环边缘治理架构：

![边缘 MLOps 五阶段生命周期：云端预训练、分层硬件压缩与 OTA 灰度发布，衔接端侧受控自适应与隐私受限汇总遥测。](/assets/images/vol2-11-edge-intelligence/edge-mlops-pipeline.svg)

### 7.1 四大生产控制原语

1. **依赖图谱版本化与原子回滚**：在线版本偏斜可达 **50 个历史版本并存**。适配器、回放缓冲（强绑定编码器版本）与更新策略必须与基础模型建立强版本依赖，回滚须原子化恢复整套兼容制品并清洗受污染的回放缓冲。
2. **硬件在环（HITL）验证**：云端离线精度闸门绝不能暴露端侧 OOM、NPU 回退或热节流，晋级前必须在各层级真机/仿真器上跑通完整更新路径。
3. **无标签影子验证（Gate 而非 Judge）**：冻结基线模型与本地自适应候选并行推理，仅当分歧超过 $\tau$ 时由闸门拦截暂缓上线，真正的回滚裁决必须等待延迟标签、安全不变量或经验证的因果代理信号。
4. **遥测覆盖率审计（破除“绿灯幻觉”）**：联邦分析遥测完全继承了训练侧的参与偏斜——最易崩溃的老旧/过热机型最难上报健康指标！灰度发布必须监控**分群上报覆盖率**，某分群失声即自动冻结晋级。

![端侧影子验证架构：镜像输入流同步喂给冻结基线与候选模型，无标签时对比器仅作异常拦截闸门，回滚需由已验证结果或安全不变量触发。](/assets/images/vol2-11-edge-intelligence/shadow-validation.svg)

### 7.2 端到端故障链与抗投毒联合防线

真实生产事故（从 2016 年 Tesla Autopilot 寄望无强制契约的人类兜底，到十亿级输入法遭遇协同侮辱词投毒、健康设备把异常心率自适应为“正常基线”）揭示了一条铁律：**单一组件永远无法独力兜底**。

| 风险阶段 | 典型攻击/失效形态 | 对应防线与系统局限 |
| :--- | :--- | :--- |
| **单机采集与状态** | 回放缓冲被注入恶意样本；隐式纠错闭环放大错别字；GDPR 擦除请求 | 本地状态加密 + 完整性校验 + 剥离纠错事件与可信标签 + 用户一键重置恢复基线 |
| **更新生成与上传** | 恶意客户端提交超大恶意梯度推歪全局模型 | 掩码前范数裁剪有界更新 + 设备认证 + 防重放轮次 Nonce + 硬件远程证明 |
| **服务端聚合** | 协同群体提交多份“单份合规但同向叠加”的投毒更新；SecAgg 屏蔽单客户审查 | 承认常规 SecAgg 下无法逐客过滤，将检测压力前移至端侧边界、后移至聚合后验证 |
| **发布前门控与回滚** | 攻击藏匿于冷门前缀，全局平均损失毫无波动 | 定向语境探针 + 分群指标校验 + 端侧影子分歧闸门 + 原子化兼容组合回滚 |

{% details 自测推导 3：某联邦输入法灰度发布期间全球错误率下降 3%，但低端机分群崩溃且客服投诉激增，系统究竟哪里出了漏洞？ %}

**全链路根因定位**：
1. **准入与截断引发双层参与偏斜**：低端机因内存/散热紧张频繁被三元准入不等式过滤，少数入围者又在超额挑选与轮次截止时间中被丢弃，导致其覆盖比趋近于 0，共享模型几乎完全拟合旗舰机用户分布。
2. **遥测覆盖盲区制造“虚假绿灯”**：联邦分析健康遥测遵循相同的上报准入与网络窗口，低端机不仅没参与训练，连崩溃与错误率统计也未能成功回传，因此监控仪表盘只汇总了高配在线群体的“3% 提升”。
3. **非独立同分布与样本加权叠加**：若聚合采用按样本加权 $n_k / n_{\text{round}}$，高频活跃的旗舰用户权重进一步碾压弱势群体。
4. **修复方案**：
   - 在遥测看板强制加入**分群上报覆盖率闸门**，低端分群覆盖不足直接阻止灰度放量；
   - 晋级前在低端实体机执行 **HITL 完整更新路径压测**（检查 OOM 与热节流）；
   - 将低端机降级为 **Tier 3 轻量更新（如纯偏置或更小分层底座）** 并放宽其独立调度配额或采用缓冲异步聚合；
   - 建立分群独立留出验证集，以“最差表现分群不退化”作为发布硬准绳。

{% enddetails %}
