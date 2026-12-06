![系统范式架构蓝图：横跨云端、边缘、移动端与 TinyML 九个数量级物理约束的工程全景](/assets/images/vol1-02-system-paradigms/cover_system_paradigms_blueprint_labeled.webp)

> **本节精学主线**：从物理第一性原理（光速、热力学、片外访存物理）出发，推导并定量拆解 **Cloud ML / Edge ML / Mobile ML / TinyML** 四大部署范式的**硅片契约（Silicon Contract）**、**Roofline 拐点与批大小跃迁**、**数据局部性不变量**、**机群 TCO 盈亏平衡**、**MCU 两级存储与占空比功耗模型**以及**混合架构切分数学**。

<div markdown="1" class="callout">

**系统工程师核心认知**：部署范式不是硬件产品目录，而是由**首要触顶物理约束**界定的工程运行区间（Operating Regimes）。跨 Cloud → TinyML 光谱，功耗跨度约 $10^9\times$（$\text{MW} \to \text{mW}$），内存跨度约 $2.68 \times 10^8\times$（$128\text{ TB} \to 512\text{ KB}$），硬件单价跨度 $10^6\times$（百万美元集群 $\to 10\text{ 美元}$ MCU）。在 D·A·M 三维协同设计中，**机器（Machine）轴设定硬物理包络**，直接裁剪可行的算法（Algorithm）与数据（Data）设计空间。

</div>

---

## 1. 物理连续谱与硅片契约：为什么四大范式必然分化

![D·A·M 协同设计中的机器定位：硬件包络决定部署可行域](/assets/images/vol1-02-system-paradigms/system_paradigms_dam_locator.svg)

任意一台承载 ML 的硬件平台，向软件栈交付的都是一份**硅片契约（Silicon Contract）**，由三个显式时间参数和两个隐式可行性前置条件组成：

1. **峰值算力 $R_{\text{peak}}$**（FLOP/s 或 OPS）与有效硬件利用率 $\eta_{\text{hw}} \in (0, 1]$：决定算术执行项 $T_{\text{compute}} = \frac{O}{R_{\text{peak}} \cdot \eta_{\text{hw}}}$。
2. **有效内存带宽 $\text{BW}$**（Byte/s）：决定数据搬运项 $T_{\text{memory}} = \frac{D_{\text{vol}}}{\text{BW}}$。
3. **固定执行开销 $L_{\text{lat}}$**（s）：包含核函数派发、运行时调度、以及远端部署必须支付的网络往返传播与协议延迟。
4. **前置条件 A —— 内存容量 $M_{\text{device}}$**：若 $M_{\text{weights}} + M_{\text{activations}} + M_{\text{runtime}} > M_{\text{device}}$，任务在进入时间评估前即不可行。
5. **前置条件 B —— 能量与热预算 $(E_{\text{batt}},\, P_{\text{TDP}})$**：在移动与嵌入式端决定系统能否在目标占空比下持续运行而不耗尽电池或触发热节流。

![功耗部署光谱跨度：从数据中心兆瓦级到微控制器毫瓦级跨越九个数量级](/assets/images/vol1-02-system-paradigms/system_paradigms_deployment_span.svg)

下表将四大范式的物理包络、代表平台与硅片契约首要瓶颈统一对齐：

| 部署范式 | 典型硬件锚点 | 单设备算力阈值 | 单设备内存带宽 | 内存容量量级 | 功耗包络 | 硅片契约首要限速项 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Cloud ML** | TPU v4 Pod（4,096 芯片，1.1 EFLOP/s BF16） | $>200\text{ TFLOP/s}$（16-bit） | $>1000\text{ GB/s}$（HBM） | TB 级（128 TB HBM2） | ~3 MW/Pod（PUE 1.1–1.3） | 算力 $R_{\text{peak}}$（训练）；显存带宽 $\text{BW}$（LLM 解码）；远端 $L_{\text{lat}}$ |
| **Edge ML** | NVIDIA DGX Spark / Jetson Orin NX | 1–100 TOPS（INT8）至 ~1 PFLOP/s（稀疏 FP4） | 8–273 GB/s（LPDDR5x） | GB 级（1–128 GB） | 5–200 W（典型 100 W 级） | 本地内存带宽 $\text{BW}$ 与固定现场容量上限 |
| **Mobile ML** | 旗舰手机 SoC（CPU+GPU+NPU） | 15–45 TOPS（INT8） | 51.2–77 GB/s（LPDDR5） | 8–16 GB RAM | 3–5 W 被动散热 | 前置条件 B：电池能量与被动散热 $P_{\text{TDP}}$ |
| **TinyML** | ESP32-S3（双核 240 MHz） | $<1\text{ TOPS}$ | 片上总线（无片外 HBM/DRAM） | 512 KB SRAM + 4.2 MB Flash | 活跃 0.05–1.2 W；均值 $<1\text{ mW}$ | 前置条件 A：SRAM 容量；随后转入单次推理能耗（$\mu\text{J}$） |

> **跨精度对比警戒**：比较单设备算力时必须统一数值精度。按 16-bit 稠密算力对齐，单颗 TPU v4 的吞吐是 DGX Spark 的 $2.2\times$，内存带宽是其 $4.4\times$——绝不能把 4-bit 稀疏峰值与 16-bit 稠密峰值直接混排。

---

## 2. 三堵物理墙的数学推导

### 2.1 光速壁垒（Light Barrier）：最大可达部署半径

光在二氧化硅光纤中的相速度受折射率 $n \approx 1.5$ 制约，仅约为真空光速的 $2/3$，即 $c_{\text{fiber}} \approx 2.0 \times 10^5\text{ km/s}$。单向物理距离为 $d$ 的端到端最小往返传播时间（RTT 下界）为：

$$
L_{\text{lat,min}} = \frac{2d}{c_{\text{fiber}}} \approx \frac{d}{100\text{ km}} \times 1\text{ ms}
$$

由此可直接反推出给定截止期限 $T_{\text{deadline}}$、本地与远端执行总耗时 $T_{\text{exec}}$ 以及协议/路由开销 $L_{\text{proto}}$ 时的**最大物理部署半径**：

$$
d_{\max} = \frac{c_{\text{fiber}}}{2}\left(T_{\text{deadline}} - T_{\text{exec}} - L_{\text{proto}}\right)
$$

- **跨大陆场景**（加州 $\to$ 弗吉尼亚，$d \approx 3{,}600\text{ km}$）：仅光纤传播下界就需 $36\text{ ms}$。
- **区域云机械臂安全监控**（$d = 1{,}500\text{ km}$，$T_{\text{deadline}} = 10\text{ ms}$）：$L_{\text{lat,min}} = 15\text{ ms} > 10\text{ ms}$，即使 $T_{\text{exec}} = 0$、$L_{\text{proto}} = 0$，物理上亦绝对不可行。

### 2.2 功耗墙与热墙（Power Wall & Thermal Wall）：立方惩罚与瞬态温升

CMOS 芯片总功耗由动态开关功耗与静态漏电功耗构成：

$$
P_{\text{total}} = P_{\text{dyn}} + P_{\text{leak}} = \alpha C V^2 f + I_{\text{leak}} V
$$

其中 $\alpha$ 为翻转活动因子，$C$ 为负载电容，$V$ 为供电电压，$f$ 为时钟频率。2000 年代中期 **Dennard 缩放失效**后，晶体管阈值电压难以继续下探，提高频率 $f$ 通常迫使供电电压同步上调（近似 $V \propto f$），带来立方级动态功耗爆炸：

$$
P_{\text{dyn}} \propto C \cdot V^2 \cdot f \xrightarrow{V \propto f} P_{\text{dyn}} \propto f^3
$$

这解释了 1971–2021 五十年微处理器演进的相变：后 Dennard 时代芯片晶体管数暴涨 $190\times$，主频却锁死在 ~4.7 GHz，单线程性能仅增 $5\times$（前十年为 $21\times$），架构全面倒向多核并行与 GPU/TPU 领域专用化。

在无风扇的移动端，芯片散热遵循一阶热路方程（热容 $C_{\text{th}}$、对环境热阻 $R_{\text{th}}$、环境温度 $T_{\text{amb}}$）：

$$
C_{\text{th}} \frac{d T_j}{dt} = P_{\text{in}} - \frac{T_j - T_{\text{amb}}}{R_{\text{th}}}, \quad P_{\text{TDP}} = \frac{T_{\text{trip}} - T_{\text{amb}}}{R_{\text{th}}}
$$

只要输入功率 $P_{\text{in}} > P_{\text{TDP}}$（手机典型约 $3\text{–}5\text{ W}$），结温 $T_j$ 就会持续攀升直至撞上热跳变点 $T_{\text{trip}} \approx 80\,^\circ\text{C}$ 触发降频：例如 $12\text{ W}$ 未优化模型以 ~1 °C/s 升温，60 秒内即被迫从 $100\text{ FPS}$ 跌至 $30\text{ FPS}$。**电池容量只决定总能量 $E = \int P(t)\,dt$，而热阻 $R_{\text{th}}$ 决定了不可逾越的持续功率上限 $P_{\text{TDP}}$。** 同时需注意：INT8 量化虽可压缩权重 $4\times$，但静态漏电 $P_{\text{leak}}$ 与外围开关损耗不会同比例衰减。

### 2.3 内存墙（Memory Wall）：剪刀差的复利发散

![内存墙算力与带宽年增长率发散示意：十年累积拉大超一个数量级鸿沟](/assets/images/vol1-02-system-paradigms/system_paradigms_memory_wall_divergence.svg)

若算力年化增速为 $g_{\text{comp}} \approx 1.6$（每 18 个月翻倍），内存带宽年化增速为 $g_{\text{bw}} \approx 1.2$（年增 20%），则每年的算力/带宽剪刀差扩张因子为：

$$
\gamma = \frac{g_{\text{comp}}}{g_{\text{bw}}} = \frac{1.6}{1.2} \approx 1.33
$$

经过 $t = 10$ 年复利累积，系统硬件拐点抬升幅度达到 $\gamma^{10} \approx (1.33)^{10} \approx 17.3\times$（原书取约 $16\times$ 量级估计）。同时，从片外 DRAM 搬运操作数的能耗比片上 ALU 算术运算高出多个数量级——**在时间与能量双维度上，数据搬运都是现代 ML 系统的首要敌人**。

---

## 3. 系统铁律、瓶颈原则与 Roofline 量化诊断

### 3.1 串行加法形式 vs 流水线重叠下界

对单个串行请求，端到端执行时间由**系统铁律（Iron Law）**相加给出：

$$
T_{\text{serial}} = \frac{D_{\text{vol}}}{\text{BW}} + \frac{O}{R_{\text{peak}} \cdot \eta_{\text{hw}}} + L_{\text{lat}}
$$

而在连续流处理的**流水线重叠执行**中（预取第 $k+1$ 批的同时计算第 $k$ 批，并计入网络/存储 I/O 阶段 $T_{\text{IO}}$），稳态每任务完成间隔受限于**瓶颈原则（Bottleneck Principle）**：

$$
T_{\text{pipelined}} \ge \max\left(\frac{D_{\text{vol}}}{\text{BW}},\; \frac{O}{R_{\text{peak}} \cdot \eta_{\text{hw}}},\; T_{\text{IO}}\right) + L_{\text{lat}}
$$

- **工程分水岭**：优化非瓶颈阶段对**稳态吞吐率**（$1 / T_{\text{pipelined}}$）贡献为 **0**；对**单次串行延迟**（$T_{\text{serial}}$）的改善也受 **Amdahl 定律**封顶。例如手机相机流水线（ISP $100\text{ ms}$ + ML $60\text{ ms}$ + HDR $40\text{ ms}$）：将 ML 加速 $10\times$ 至 $6\text{ ms}$，连拍稳态帧率死锁在 $10\text{ FPS}$（由 $100\text{ ms}$ ISP 决定），单张串行延迟仅从 $200\text{ ms}$ 降至 $146\text{ ms}$（$1.37\times$）。

### 3.2 Roofline 拐点、批大小跃迁与交互实验

![批处理提升算术强度：工作负载沿 Roofline 斜坡从内存带宽受限区跨过拐点进入算力天花板](/assets/images/vol1-02-system-paradigms/vol1_system_paradigms_margin_001.svg)

令工作负载算术强度为 $I = O / D_{\text{vol}}$，硬件系统平衡（拐点）为 $I_{\text{ridge}} = R_{\text{peak}} / \text{BW}$。设单样本计算量为 $O_1$、静态权重读取量为 $W$、单样本激活值访存量为 $A_1$，则在批大小 $B$ 下的有效算术强度为：

$$
I(B) = \frac{B \cdot O_1}{W + B \cdot A_1}
$$

当 $B = 1$ 且 $W \gg A_1$ 时，$I(1) \approx O_1 / W$，极易跌破 $I_{\text{ridge}}$ 落入带宽受限区；当增大 $B$ 使得每加载一次权重供 $B$ 个样本复用时，跨入计算受限区的临界批大小 $B^*$ 为：

$$
I(B^*) = I_{\text{ridge}} \implies B^* = \frac{W \cdot I_{\text{ridge}}}{O_1 - A_1 \cdot I_{\text{ridge}}} \quad (\text{要求 } O_1 / A_1 > I_{\text{ridge}})
$$

**ResNet-50 `batch = 1` 跨平台实算对照**（$O_1 = 8.20\text{ GFLOP}$，$25.6\text{M}$ 参数）：

| 平台与精度 | 峰值算力 $R_{\text{peak}}$ | 内存带宽 $\text{BW}$ | 硬件拐点 $I_{\text{ridge}}$ | 建模流量 $D_{\text{vol}}$ | 算术强度 $I$ | $T_{\text{compute}}$ | $T_{\text{memory}}$ | 瓶颈归因 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cloud A100（FP16）** | 312 TFLOP/s | 2.04 TB/s | 153 FLOP/B | 97.0 MB | 85 FLOP/B | 0.026 ms | 0.048 ms | 带宽受限（$1.8\times$） |
| **Mobile NPU（INT8）** | 35 TOPS | 51.2 GB/s | 684 OPS/B | 48.5 MB | 169 OPS/B | 0.23 ms | 0.95 ms | 带宽受限（$4.0\times$） |

你可以在下方交互计算器中直接输入 A100（`O=8.2` 放大至批处理尺度如 `B=128 → O=1050 GF`、`D=6.2 GB`）或 H100 参数，实时观察算术强度 $I$ 跨越硬件拐点时的利用率相变：

<div data-widget="mlsys-iron-law"></div>

### 3.3 四大工作负载原型与五类灯塔模型映射

| 灯塔模型 | 资源规模锚点 | 主导原型 | 对应硅片契约限制项 | 首选部署层级 |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet-50** | 8.2 GFLOP/图，25.6M 参数（102.2 MB FP32） | 计算受限（批量）；带宽受限（`B=1`） | $O / (R_{\text{peak}}\eta_{\text{hw}})$ / $D_{\text{vol}}/\text{BW}$ | 云端训练、边缘推理 |
| **GPT-2 / Llama** | 1.5B / 7B–70B 参数，逐 Token 流式读权重 | 带宽受限（Decode 阶段） | $D_{\text{vol}} / \text{BW}$ | 云端 HBM 集群 |
| **DLRM** | 嵌入表 $>100\text{ GB}$（可扩展至 $100\text{ TB}$） | 容量受限 | 前置条件 A：$M_{\text{device}}$ + 集群通信 | 云端高内存分布式集群 |
| **MobileNetV2** | 深度可分离卷积降算力 $13.7\times$ | 计算受限（高效区间） | $P_{\text{TDP}}$ 与部分层带宽 | 移动端 NPU、边缘端 |
| **Keyword Spotting** | ~200K 参数（200 KB INT8），~20 MFLOP | 功耗受限（先过容量筛） | 前置条件 A（SRAM）+ B（~10 $\mu\text{J}$） | TinyML MCU |

**两级可行性筛查实例（智能门铃 ESP32-S3 视觉唤醒词）**：
- **Level 1（容量初筛）**：0.5 MB 16-bit 权重 / 4.2 MB Flash = **11.9%（PASS）**——但注意仍须单独验证峰值激活值能否装入 512 KB SRAM！
- **Level 2（铁律时延核验）**：$25\text{ MFLOP} / 0.25\text{ GFLOP/s} + 1\text{ ms} = 101\text{ ms}$。相对标准 $200\text{ ms}$ 预算（50.5%，PASS）；若需求收紧至 $50\text{ ms}$ 敏捷响应，则飙升至 **202%（FAIL）**。

---

## 4. 云端与边缘的量化边界：数据局部性、能耗与 TCO 经济学

![云端 TPU 超级计算机基础设施：液冷高密度机柜汇集兆瓦级供电以支撑百亿亿次算力](/assets/images/vol1-02-system-paradigms/cloud_ml_tpu.jpeg)

### 4.1 数据局部性不变量与卸载拐点推导

![边缘上行带宽墙示意：多路高帧率原始传感器数据宽度远超广域网上行链路](/assets/images/vol1-02-system-paradigms/vol1_system_paradigms_margin_002.svg)

远端卸载路径的不可压缩下界由**数据局部性不变量（Data Locality Invariant）**给出：

$$
T_{\text{remote}} \ge \frac{D_{\text{vol}}}{\text{BW}_{\text{network}}} + L_{\text{lat,network}} + \frac{O}{R_{\text{peak,remote}} \cdot \eta_{\text{hw,remote}}}
$$

令下界等于截止期限 $T_{\text{deadline}}$，可得**最大允许卸载单帧数据量（局部性拐点）**：

$$
D_{\text{vol}}^* = \text{BW}_{\text{network}} \cdot \left(T_{\text{deadline}} - L_{\text{lat,network}} - \frac{O}{R_{\text{peak,remote}} \cdot \eta_{\text{hw,remote}}}\right)
$$

- **无人机避障案例**（4K 60 FPS，$T_{\text{deadline}} = 16.7\text{ ms}$，$D_{\text{vol}} = 24.9\text{ MB}$，$\text{BW}_{\text{network}} = 100\text{ Mb/s}$）：仅传输就耗 $1.99\text{ s}$，叠加远端响应 $110\text{ ms}$ 达 **$2.10\text{ s}$**，超过预算 **$125\times$**；5G/6G 纵使提高 $\text{BW}_{\text{network}}$ 也无法削去 $L_{\text{lat,network}}$。
- **工厂 100 路 1080p 质检案例**：总原始码率 $18.7\text{ GB/s}$，是 10 Gbps（$1.25\text{ GB/s}$）专线的 **$14.9\times$**；若只上传边缘检出的缺陷元数据（1 KB × 20 events/s），带宽压缩达 **$933{,}120\times$**。

### 4.2 传输能耗拐点与八个数量级推理能耗谱

对无线电池终端，本地计算与云端卸载的能量判定条件为：

$$
E_{\text{local}} \lessgtr E_{\text{transmit}} = D_{\text{vol}} \cdot E_{\text{tx}}
$$

对于 $1\text{ MB}$ 输入与 $E_{\text{tx}} = 100\text{ mJ/MB}$ 的 Wi-Fi/LTE 链路，$E_{\text{transmit}} = 100\text{ mJ}$：对比纯 NPU 推理（$0.1\text{ mJ}$）贵 **$1{,}000\times$**，即便计入手机整机推理窗口能耗（$2.6\text{ mJ}$）依然贵 **$39\times$**。跨全光谱看，单次推理能耗跨越 **$10^8\times$**：TinyML KWS（~$10\text{ }\mu\text{J}$） $\to$ 手机 MobileNetV2（$2.6\text{ mJ}$） $\to$ 云端 A100 ResNet-50 单卡（$15.5\text{ mJ}$） $\to$ 云端大模型单次查询（~$1\text{ kJ}$）。以一块 $3.7\text{ V} \times 3000\text{ mAh} \approx 11.1\text{ Wh} \approx 40\text{ kJ}$ 手机电池作能量标尺，等价于约 $40\text{ 亿次}$ KWS 推理或仅约 $40\text{ 次}$ 云端 LLM 查询。

### 4.3 TCO 与机群规模化经济学的反转陷阱

将“单点本地 vs 固定云池”与“千站边缘机群 vs 托管云”放在同一公式下审视，能够看清成本结构随站点数量 $N_{\text{sites}}$ 的相变：

$$
\text{TCO}_{\text{edge}}(N_{\text{sites}}) = N_{\text{sites}} \cdot \left(\frac{C_{\text{hw}}}{L_{\text{yr}}} + C_{\text{pwr+cool}} + C_{\text{net}}\right) + C_{\text{ops}}(N_{\text{sites}})
$$

1. **单站点 1M 次/日视觉服务（3 年期）**：固定云池（4 实例，利用率仅 **$2.9\%$**）年费约 **35,288 美元**，单台边缘服务器年费约 **21,610 美元**（低 38.8%），但边缘成本中 **69.4%（15,000 美元）是 DevOps 人力**而非硬件。
2. **500 门店智慧零售（每店 5.22 TOPS 含 2× 余量，50% 硬件降额 $\eta_{\text{hw}}=0.5$）**：每店 3 块 Coral Dev Board（降额 6 TOPS）三年硬件+电费仅 **23.4 万–27.2 万美元**，Jetson Orin NX 单机方案硬件 **30 万美元**（集成更简），NUC 需每店 11 台（**220 万美元**），而每店配 1 台云端 GPU 三年高达 **985.5 万美元**。
3. **分布式机群陷阱**：当 $C_{\text{ops}}(N_{\text{sites}})$（网络工程 3,000 + 现场维保 500 + 可靠性工程 2,000 = 5,500 美元/月）加上硬件折旧（500 美元/月）达到 **6,000 美元/月**时，会瞬间反超 2,000 美元/月的云端算力费用，外加数月上市延期的机会成本。

<div markdown="1" class="callout">

**工程要诀（Cloud vs Edge 选型底线）**：
- **先看物理可行性**：只要数据局部性不变量下界超标（$T_{\text{remote}} > T_{\text{deadline}}$）或原始传感器码率击穿上行链路，云端直接一票否决，无需比较 TCO。
- **再看机群运维曲线**：单站点边缘成本中近 70% 是人力而非硬件；站点扩张至百千级时，必须按同口径计入现场运维、OTA 失败回滚与物理安全成本，切忌拿“单机硬件折旧”去比“全托管云账单”。

</div>

---

## 5. 移动端与 TinyML：热包络、两级片上内存与占空比模型

### 5.1 移动端热节流与电池税双约束

![移动端被动散热热节流曲线：持续稳态性能因结温受限而远低于瞬时爆发峰值](/assets/images/vol1-02-system-paradigms/vol1_system_paradigms_margin_003.svg)

对标称电池容量 $E_{\text{batt}}$（如 $15\text{ Wh}$）的手机，若后台 ML 任务持续功耗为 $P_{\text{ML}}$、占空比为 $d \in [0, 1]$，则该功能单独产生的日能耗为 $E_{\text{ML,day}} = 24 \cdot d \cdot P_{\text{ML}}$。当 $P_{\text{ML}} = 2\text{ W}$、$d = 1$ 时，$E_{\text{ML,day}} = 48\text{ Wh} = 320\% \times E_{\text{batt}}$；哪怕压至 $1\text{ W}$，也会将 24 小时手机续航腰斩至 $9.2\text{–}11.5\text{ 小时}$。因此移动端必须同时满足：

$$
P_{\text{active}} \le P_{\text{TDP}}\;(3\text{–}5\text{ W}) \quad \text{且} \quad d \cdot P_{\text{active}} \ll \frac{E_{\text{batt}}}{24\text{ h}}
$$

### 5.2 TinyML：两级片上存储约束与微瓦占空比公式

![TinyML 开发板硬件集成实景：微控制器将处理核、片上 Flash/SRAM 与传感器集于方寸之间](/assets/images/vol1-02-system-paradigms/tiny_ml.png)

MCU 砍掉了高功耗片外 DRAM（仅自刷新即耗 mW 级，总线激活耗百 mW 级）与虚拟内存分页，代之以严格的**物理两级片上存储分区**：
- **只读 Flash（数 MB）**：容纳静态权重与固件代码：$M_{\text{code}} + M_{\text{weights}} \le M_{\text{Flash}}$。
- **片上 6T SRAM（数十至数百 KB，如 ESP32-S3 的 512 KB）**：静态预分配的**张量竞技场（Tensor Arena）**必须容下任意执行时刻的峰值活跃激活张量与临时演算缓冲：

$$
M_{\text{SRAM,req}} = M_{\text{runtime}} + \max_{l \in \text{layers}} \left(M_{\text{in},l} + M_{\text{out},l} + M_{\text{scratch},l}\right) \le M_{\text{SRAM}}
$$

**峰值激活内存**而非静态权重大小，才是 TinyML 部署中最常触发 OOM 的杀手。一旦通过容量前置检查，系统寿命由**占空比平均功耗公式**主导：

$$
P_{\text{avg}} = d \cdot P_{\text{active}} + (1 - d) \cdot P_{\text{sleep}} + P_{\text{sensor+radio}}, \quad T_{\text{life}} = \frac{E_{\text{batt}}}{P_{\text{avg}}}
$$

- 一颗 CR2032 纽扣电池（$675\text{ mWh}$）在 $P_{\text{avg}} = 10\text{–}50\text{ }\mu\text{W}$ 下可持续运行 **$1.5\text{–}7.7\text{ 年}$**；若环境能量采集功率 $P_{\text{harvest}} > P_{\text{avg}}$（例如室外微型光伏 ~10 mW、管道温差 ~100 $\mu\text{W}$），且储能电容足以扛过两次采集间的能量低谷，则达成“部署即忘”。

---

## 6. 分层决策框架与混合架构协同数学

### 6.1 复杂度税与四级串联筛网

引入 ML 前先过**零号关卡（Complexity Tax Check）**：若 50 行规则基线（1 h/月维护）与“50 行模型 + 2,000 行基建（40 h/月维护）”相比，提升的 5% 准确率所避免的业务损失小于 $40\times$ 运维增量，则坚持确定性软件。

确认需引入 ML 后，按否决代价从低到高串联执行四道筛网（前序淘汰不可逆）：

1. **隐私与合规关（Privacy）**：剔除法务/数据主权禁行路径（0 测量成本）。
2. **物理延迟关（Latency）**：用光速下界与数据局部性不变量剔除必超时路径。
3. **资源与质量关（Resource & Quality）**：核验容量、持续算力/热包络、能耗，以及压缩变体是否守住任务质量底线。
4. **同口径 TCO 关（Matched Lifecycle Cost）**：在物理与质量均合格的幸存方案中取同口径全生命周期成本最低者（如工厂质检中 A 方案 80 ms / 2,400 美元/年 胜过超配的 B 方案 40 ms / 3,600 美元/年）。

### 6.2 混合架构三种模式与级联期望延迟

当四级筛网后候选集为空，必须采用**混合架构**沿物理边界切分流水线：

1. **训推分离（Train-Serve Split）**：利用训练与推理的内存不对称性——混合精度（FP16/BF16 + FP32 主权重 + Adam 一二阶矩 + 梯度）训练每参数需约 **$16\text{ 字节}$**，在不计批次激活前已是 FP16 推理权重（$2\text{ 字节/参数}$）的 **$8\times$**。云端集中训练将高额固定成本摊销到百万级本地零带宽推理中。
2. **层级化处理与置信度级联（Hierarchical / Confidence Cascade）**：设端侧模型本地推理耗时 $T_{\text{local}}$，样本以概率 $p_{\text{exit}}$ 超过校准置信度阈值直接早退，剩余 $(1 - p_{\text{exit}})$ 上报云端（耗时 $T_{\text{remote}}$），则级联期望延迟与上行带宽缩放为：

$$
\mathbb{E}[T_{\text{cascade}}] = T_{\text{local}} + (1 - p_{\text{exit}}) \cdot T_{\text{remote}}, \quad \text{Bandwidth Ratio} = 1 - p_{\text{exit}}
$$

在**语音助手之墙**（10 亿台设备）中，端侧 0.1–1 mW TinyML 唤醒词检测把持续 $32\text{ TB/s}$（年费 5 亿美元）的音频流压缩 **$860\times$**，只保留每日 200 亿次真实语音查询（110 万 GPU-小时/天，均值 4.6 座、峰值 4.5× 达 **20.8 座**万卡数据中心）在云端享用大模型。

3. **渐进式部署（Progressive Deployment）**：针对多档终端提供同源模型族，并维护跨层级五条显式通道：**Deploy（模型下发）、Data（原始流）、Results（事件上报）、Assist（临近卸载）、Sync（特征与预处理状态同步）**，严防层级边界滋生**训练-服务偏移（Training-Serving Skew）**。

<div markdown="1" class="callout">

**工程要诀（端侧与混合架构协同原则）**：
- **端侧双前置门槛**：Mobile 先卡 $P_{\text{TDP}}$（3–5 W 被动散热）与电池占空比，TinyML 先卡片上 6T SRAM 张量竞技场峰值激活体积再卡 $\mu\text{J}$ 级单次推理能耗。
- **跨层通用底层杠杆**：低精度量化（INT8/FP8/INT4）、算子融合（片上驻留中间张量）与异构图切分在 MW 级云集群与 mW 级 MCU 上击中的是同一堵内存墙；而数据分布漂移带来的静默性能退化也是所有层级共有的头号运维风险。

</div>

![流水线非瓶颈优化失效图：缩短非限速阶段无法改变重叠流水线的稳态周期](/assets/images/vol1-02-system-paradigms/vol1_system_paradigms_margin_004.svg)

---

## 7. 自测推导与架构思考题

{% details 自测推导 1：批处理如何让 A100 上的 ResNet-50 跨过 Roofline 拐点？ %}

**题目**：已知 NVIDIA A100（FP16）峰值算力 $R_{\text{peak}} = 312\text{ TFLOP/s}$，HBM 带宽 $\text{BW} = 2.04\text{ TB/s}$（拐点 $I_{\text{ridge}} \approx 153\text{ FLOP/B}$）。ResNet-50 单图计算量 $O_1 = 8.20\text{ GFLOP}$，FP16 静态权重 $W = 51.1\text{ MB}$；从原书 `batch = 1` 总搬运量 $97.0\text{ MB}$ 反推，单图激活值访存流量约为 $A_1 = 97.0 - 51.1 = 45.9\text{ MB}$。请问在此理想流量模型下，单纯增大批大小 $B$ 能否让 ResNet-50 跨过拐点成为计算受限？给出精确临界批大小 $B^*$。

**解析与推导**：
1. 先检验极限算术强度（当 $B \to \infty$ 时，权重搬运 $W$ 被完全摊薄，每张图的算术强度趋近 $O_1 / A_1$）：
   $$
   I_{\infty} = \frac{O_1}{A_1} = \frac{8.20 \times 10^9\text{ FLOP}}{45.9 \times 10^6\text{ B}} \approx 178.6\text{ FLOP/B}
   $$
   因为 $178.6 > 153\text{ FLOP/B}$，所以增大批大小**可以**跨过拐点！
2. 代入临界批大小公式 $I(B^*) = \frac{B^* \cdot O_1}{W + B^* \cdot A_1} = I_{\text{ridge}}$：
   $$
   B^* = \frac{W \cdot I_{\text{ridge}}}{O_1 - A_1 \cdot I_{\text{ridge}}} = \frac{51.1 \times 10^6 \times 153}{8.20 \times 10^9 - 45.9 \times 10^6 \times 153} = \frac{7.818 \times 10^9}{1.177 \times 10^9} \approx 6.64 \implies B^* = 7
   $$
3. **系统工程启示**：在理想缓存复用假设下，仅需 $B \ge 7$ 即可令算术强度越过 $153\text{ FLOP/B}$；若通过**算子融合（Kernel Fusion）**进一步削减片外激活值读写 $A_1$，不仅 $I_{\infty}$ 会大幅抬升，临界批大小 $B^*$ 也会进一步缩小。

{% enddetails %}

{% details 自测推导 2：如何用数据局部性不变量与无线能耗双阈值裁定边缘卸载？ %}

**题目**：某工业巡检无人机需在 $T_{\text{deadline}} = 33.3\text{ ms}$（30 FPS）内处理单帧 $D_{\text{vol}} = 4\text{ MB}$ 图像。远端边缘云通过专网连接，实测有效上行带宽 $\text{BW}_{\text{network}} = 800\text{ Mb/s}$（$100\text{ MB/s}$），网络往返与协议固定延迟 $L_{\text{lat,network}} = 12\text{ ms}$，远端 GPU 推理仅需 $2\text{ ms}$。无人机无线电传输能耗 $E_{\text{tx}} = 80\text{ mJ/MB}$，机载 NPU 本地推理耗时 $22\text{ ms}$、整机推理能耗 $55\text{ mJ}$。请分别从**延迟**与**能耗**两个维度判断应本地推理还是远端卸载。

**解析与推导**：
1. **数据局部性不变量（延迟筛查）**：
   - 上行传输时间：$T_{\text{tx}} = \frac{4\text{ MB}}{100\text{ MB/s}} = 40\text{ ms}$。
   - 远端路径下界：$T_{\text{remote}} \ge 40 + 12 + 2 = 54\text{ ms} > 33.3\text{ ms}$。
   - **裁定**：远端路径在延迟关直接**出局**（且最大允许卸载帧体积 $D_{\text{vol}}^* = 100\text{ MB/s} \times (33.3 - 12 - 2)\text{ ms} = 1.93\text{ MB} < 4\text{ MB}$）。
2. **传输能耗核验（即使先做 $4\times$ 压缩把帧缩至 $1\text{ MB}$ 令延迟达标）**：
   - 未压缩传输能耗：$4\text{ MB} \times 80\text{ mJ/MB} = 320\text{ mJ}$（比本地 $55\text{ mJ}$ 高 $5.8\times$）。
   - 压缩至 $1\text{ MB}$ 后传输能耗：$80\text{ mJ}$，仍高于机载本地推理的 $55\text{ mJ}$（且尚未计入端侧编码压缩能耗）。
3. **结论**：机载 NPU 本地路径（$22\text{ ms} \le 33.3\text{ ms}$、$55\text{ mJ}$）在时间与能量双维度均严格占优；工程落地前还须叠加验证传感器采集与前/后处理耗时，确保完整路径 $T_{\text{local}} \le 33.3\text{ ms}$ 且不触发机载热节流。

{% enddetails %}

{% details 架构思考题 3：500 门店边缘部署为何“单卡硬件最便宜”不一定等于“全生命周期最优”？ %}

**题目**：在智慧零售 500 门店案例中，每店 3 块 Google Coral Dev Board 的三年硬件+电费预算（约 23.4 万–27.2 万美元）低于每店 1 台 NVIDIA Jetson Orin NX（硬件 30 万美元）。若你是系统架构师，在拍板最终方案前还必须补齐哪四项系统级审计？

**架构师审计清单**：
1. **算子兼容性与切分开销**：3 块 Coral 需将 20 路 15 FPS 视频流分片调度到 3 块独立单板机上；若 YOLOv8-nano 的某些后处理/激活算子不被 Edge TPU 原生支持而回退 CPU，实际有效效率 $\eta_{\text{hw}}$ 可能远低于假设的 50%，导致实测吞吐不达标。
2. **机群运维人力与故障率（MTBF）**：硬件节点数量翻了 $3\times$（从 500 台增至 1,500 块板卡+对应电源/网口/线束），现场排障、OTA 升级、版本同步与备件库存的 DevOps 人力成本会随节点数显著上升，极易吞噬不到 5 万美元的三年硬件差价。
3. **未来模型演进余量（Headroom）**：Jetson Orin NX 降额后仍有 50 TOPS（当前需求 5.22 TOPS 的近 $10\times$），且具备完整 GPU CUDA 生态，支持未来无缝升级至更大检测模型或端侧 VLM；而 3 块 Coral 降额仅 6 TOPS，几乎零演进空间。
4. **整机全口径能耗与物理安全**：需按含宿主机、供电电源转换损耗在内的完整墙插功率计费，并对比两者的硬件安全启动（Secure Boot）与门店物理防篡改能力。

{% enddetails %}
