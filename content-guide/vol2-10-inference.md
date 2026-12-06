![大规模模型推理全栈架构导图：覆盖单请求管线、副本内 KV/批次调度、分片通信、多租户隔离与全球路由](/assets/images/vol2-10-inference/cover_inference_blueprint_labeled.webp)

<div class="callout" markdown="1">

**导读：本章在 AI 基础设施全栈中的核心坐标**

如果说分布式训练解决的是“如何在有限时间内把参数矩阵优化到最低损失”，那么大规模推理解决的则是**“如何在永不枯竭的并发洪流中，把每一次前向传播压缩进毫秒级尾延迟契约，并让全生命周期算力账单不击穿商业模型”**。本导读沿“物理法则 $\to$ 单副本内核与显存 $\to$ 阶段拆分与量化分片 $\to$ 集群路由、隔离、扩缩容与全球部署”的系统工程脉络，完整拆解全章的数学推导、硬件约束与线上排障心法。

</div>

## 一、推理经济学、目标倒置与服务税

### 1.1 生命周期成本杠杆与 SLO 有效吞吐

训练费用是一次性沉没资本，推理费用则是随流量持续计费的运营开支（OPEX）：

$$C_{\text{total}} = C_{\text{train}} + C_{\text{serving}} \times T_{\text{deployment}} \times \lambda_{\text{arr}}$$

- **70B LLM 算例**：训练 200 万美元，100 万 DAU $\times$ 50 次/天 $\times$ 365 天 = 182.5 亿次/年；按 0.001 美元/次计，首年推理费高达 **1,825 万美元（9.1× 训练费）**。单请求降本 10% 即省回近整轮训练费。
- **超大规模推荐算例**：DLRM 训练 8,000 美元，10,000 QPS 跑两年累计 $6.31 \times 10^{11}$ 次查询，按 10 美元/百万次计推理费 **630.7 万美元（788.4× 训练费）**。

![推理成本主导效应：高并发服务上线第一年推理账单即以数量级反超一次性训练投入。](/assets/images/vol2-10-inference/inference_serving_cost_dominance.svg)

这也确立了推理系统与训练系统的**根本目标倒置**：训练以长周期吞吐（samples/hour）和收敛为主，偶发慢步可被摊平；交互式推理以**满足质量和延迟双契约的 SLO 有效吞吐（SLO Goodput）**为唯一真容量，超时的响应哪怕把 GPU 算力跑到 100% 也是纯浪费。

| **工程维度** | **分布式训练** | **大规模在线推理** |
|:---|:---|:---|
| **核心度量** | 聚合吞吐与收敛步数（MFU / ML Goodput） | 固定请求分布下的 SLO Goodput 与浪费 Token 率 |
| **延迟容忍** | 迭代波动容忍分钟/小时级 | 刚性毫秒级（TTFT / TPOT / TBT p99） |
| **故障处置** | 回滚检查点并重算 | 毫秒级摘流重定向 + 优雅降级或状态迁移 |
| **单卡三极限** | — | **显存墙**（需分片）、**吞吐墙**（需水平复制）、**延迟墙**（需分片或压缩） |

### 1.2 端到端流水线与服务税账本

一条交互式 LLM 请求在 CPU 与 GPU 间往返两次，端到端暴露延迟严格遵循非重叠记账方程（**服务税模型**）：

$$L_{\text{lat,total}} = L_{\text{lat,infer}} + \underbrace{L_{\text{lat,network}} + L_{\text{lat,serialization}} + L_{\text{lat,coordination}} + L_{\text{lat,queue}}}_{\text{服务税（Serving Tax）}}$$

![端到端推理流水线与延迟预算拆解：CPU 负责路由、分词与反分词流式输出，GPU 执行算力受限的 Prefill（决定 TTFT）与带宽受限的 Decode 循环（决定 TPOT）。](/assets/images/vol2-10-inference/serving-pipeline.svg)

<div class="callout" markdown="1">

**核心工程洞察：区分 TPOT 与 TBT**

- **TTFT（首字延迟）** = 路由 + 分词 + 预填充排队 + Prefill 执行 + 首 Token 回传。
- **TPOT（平均单 Token 耗时）** = 所有生成步间隔（TBT / ITL）的算术平均。
- **工程陷阱**：一条 500 Token 回复中哪怕出现 1 次长达 800 ms 的预填充阻塞卡顿，均摊到 500 个 Token 上仅拉高 TPOT 1.6 ms，却足以让终端用户明显感受到“卡死”。因此交互 SLA 必须**同时监控 TPOT 均值与 TBT 尾部（p99）**。

</div>

### 1.3 四层服务体系与跨负载版图

并非所有推理都是 LLM：消费互联网平台算力大头常由 $<10\text{ ms}$ p99 的**推荐排序（稀疏嵌入查表受限）**占据，此外还有**固定形状视觉 CNN（算力/批效率）**与**实时语音/机器人（硬帧周期流式）**。定位瓶颈必须先明确责任层级：

| **服务层级** | **核心瓶颈归属** | **直接度量边界** | **核心工程手段** |
|:---|:---|:---|:---|
| **请求层（Request）** | 凑批等待、序列化、重复查询 | 单请求端到端延迟 | 动态批处理、边缘/响应缓存、测试时算力预算 |
| **副本层（Replica）** | HBM 带宽、KV 碎片、Kernel 启动 | MBU、单副本吞吐与步长 | 连续批处理、PagedAttention、投机解码、量化、算子融合 |
| **服务层（Service）** | 负载偏斜、灰故障、冷启动赤字 | 集群 SLO Goodput、p99 排队 | P2C 工作量路由、一致性哈希、熔断背压、预测式扩缩容 |
| **平台层（Platform）** | 噪声邻居、跨区光速 RTT | 全局 TCO 与跨租户 SLA | 多维配额、优先级抢占、舱壁隔离、全球多区路由 |

## 二、批处理物理规律、连续批处理与测试时计算

### 2.1 批处理效率曲线与拐点推导

在纯执行边界上，批大小 $B$ 的单步耗时与有效服务速率建模为：

$$T_{\text{svc}}(B) = T_{\text{fixed}} + B \cdot t_{\text{req}}, \qquad \mu_{\text{eff}}(B) = \frac{B}{T_{\text{fixed}} + B \cdot t_{\text{req}}}$$

对该效率函数求导可得边际吞吐增益 $\frac{d\mu_{\text{eff}}}{dB} = \frac{T_{\text{fixed}}}{(T_{\text{fixed}} + B \cdot t_{\text{req}})^2} > 0$，但二阶导为负（严格凹函数、边际递减）。定义**效率拐点**为固定开销等于可变开销之处：

$$B_{\text{knee}} = \frac{T_{\text{fixed}}}{t_{\text{req}}}$$

![批处理效率曲线与拐点：在 B_knee 之前吞吐近似线性增长，越过拐点后趋近渐近上限 1/t_req，继续加大批大小仅换取微薄吞吐却线性抬升单步延迟。](/assets/images/vol2-10-inference/inference_batching_knee.svg)

**为什么视觉模型拐点极小而 LLM 解码拐点高达 ~80？**
- 视觉 CNN（$T_{\text{fixed}} = 2\text{ ms},\ t_{\text{req}} = 1\text{ ms}$）：权重小、单样本算力重 $\Rightarrow B_{\text{knee}} = 2$。
- 70B LLM 解码（单卡等效 $T_{\text{fixed}} = 140\text{ GB} / 3.35\text{ TB/s} \approx 40\text{ ms}$，单序列私有 KV 读取边际耗时 $t_{\text{req}} \approx 0.5\text{ ms}$）：$\Rightarrow B_{\text{knee}} = 40 / 0.5 = 80$。即使采用 8 路张量并行（TP=8），分子分母同除以 8，**拐点批大小 80 保持不变**！

这也解释了跨代 GPU 的**解码带宽剪刀差**（从 V100 到 Blackwell，算力涨 18× 而 HBM 带宽仅涨 8.9×）以及 **InferenceX（DeepSeek-R1 FP8）实测前沿**：将单用户最低速率门槛从 13 tokens/s 提高到 100 tokens/s，B200 单卡聚合产出暴跌 30×（6,300 $\to$ 210 tokens/s/GPU）；而在 50 tokens/s/用户门槛下，GB200 NVL72 单卡输出（3,653 tokens/s/GPU）达到 H100（82 tokens/s/GPU）的 **44.5×**（远超 2.5× 稠密算力比），靠的正是超大带宽容量与 72 卡 NVLink 互联域把 MoE 专家和 KV 状态全部锁在高速域内。

从单副本扩展到集群容量时，借助**利特尔法则** $Q_{\text{req}} = \lambda_{\text{arr}} \cdot T_{\text{lat}}$ 与利用率余量 $\rho_{\text{target}}$（通常 $\le 0.7\text{--}0.8$）：
- 到达率 $1,000\text{ req/s}$、平均延迟 $0.1\text{ s} \Rightarrow$ 稳态平均在途 100 条请求；
- 单副本批 8 耗时 80 ms（100 req/s），按 80% 利用率封顶需 $\lceil 1000 / 80 \rceil = 13$ 个副本（104 执行槽位，其中均值 80 槽执行、20 请求在队），且必须通过**开环恒定到达率压测**验证 p99。

### 2.2 静态/动态批处理 vs. 连续批处理 vs. 特征并行

![三种基础请求批处理机制对比：无批处理 GPU 严重空转（~38%）；静态批处理队头等待漫长且短请求尾部填充浪费（~68%）；动态批处理用固定超时窗 Δt 限定凑批等待上限（~86%）。](/assets/images/vol2-10-inference/batching-strategies.svg)

对于变长输出的 LLM，任何固定成员批次（即便由动态窗组建）的槽位浪费率严格等于：

$$W = 1 - \frac{\bar{S}}{S_{\max}}, \qquad \text{理论容量提升上限} \approx \frac{S_{\max}}{\bar{S}} = 1 + k \cdot \text{CV}$$

当输出长度变异系数 $\text{CV} = \sigma/\mu$ 很大（如变长文档 RAG 的 $\text{CV} = 2.0$）时，传统批处理浪费超过 70%；**连续批处理（Orca / vLLM）**在迭代边界即时回收 EOS 槽位并注入新请求，彻底消除空闲气泡（下图）。

![静态请求级批处理 vs. 迭代级连续批处理：在 8 轮迭代 32 槽位中，静态批处理仅 20/32 有效（62.5%），连续批处理在 R1/R3/R4 结束后立即接纳 R5/R6/R7，槽位利用率拉满至 100%。](/assets/images/vol2-10-inference/continuous-batching.svg)

而在**推荐系统**中，瓶颈是跨千台分片的万亿稀疏嵌入查表，因此改用**特征并行批处理**——在 1 ms 窗内按特征域与目标分片聚合并去重查表（50M lookups/s/分片 $\Rightarrow$ 每批 50K 查表），再经 Gather 屏障拼装送入 GPU 稠密 MLP：

![推荐系统特征并行批处理流水线：解析器按用户/物品/上下文拆分并并行扇出至占据 >80% 内存的嵌入分片，汇聚后送入 GPU Tensor Core 执行稠密精排。](/assets/images/vol2-10-inference/feature-parallel-pipeline.svg)

### 2.3 测试时计算的延迟与容量双重账本

![测试时计算深度扩展阶梯：128 个串行思考 Token 直接将单请求延迟放大 128 倍（100 ms → 12.8 s）。](/assets/images/vol2-10-inference/inference_logic_wall_ladder.svg)

- **串行思考（CoT）**：以思考 Token / 答案 Token 的倍率线性拉长端到端延迟，并同等拉长该请求的 KV 缓存驻留时间（直接扩大利特尔法则中的 $T_{\text{lat}}$，推高在途并发 $Q_{\text{req}}$）。
- **并行采样搜索（Best-of-N / MCTS）**：虽不线性放大串行延迟，却瞬间将单请求的并发槽位与 KV 显存占用乘以 $N$。因此推理平台必须对每个请求显式下发**时间 + 容量双重算力预算**。

## 三、显存墙、PagedAttention、投机解码与 Multi-LoRA

### 3.1 KV 缓存墙与精度红利推导

每条序列单 Token 的 KV 缓存字节数由四个物理维度决定：

$$m_{\text{token}} = 2 \times N_L \times H_{\text{KV}} \times d_{\text{head}} \times s_{\text{elem}}$$

总显存约束方程为 $M_{\text{weights}} + B \cdot S \cdot m_{\text{token}} + M_{\text{sys}} \le M_{\text{HBM}}$，从而最大并发批大小为：

$$B_{\max}(S) = \left\lfloor \frac{M_{\text{HBM}} - M_{\text{weights}} - M_{\text{sys}}}{S \cdot m_{\text{token}}} \right\rfloor$$

![8×H100 节点 KV 缓存容量阶梯：即使用上 8 倍压缩的 GQA，仅 12 条 128K 上下文请求即可耗尽全部 526 GB 可用 KV 显存。](/assets/images/vol2-10-inference/inference_kv_cache_ladder.svg)

**核心定量结论（精度红利推导）**：
1. 70B GQA（$N_L=80, H_{\text{KV}}=8, d_{\text{head}}=128$, FP16）：$m_{\text{token}} = 327.68\text{ KB}$，单条 128K 请求耗 **42.9 GB**；整台 8×H100（687.2 GB 二进制总量）扣除 141.2 GB 权重与 20 GB 系统开销后仅余 526 GB，**最多并发 12 条**。
2. **为什么 KV 压缩比权重量化更能撬动并发？** 观察 $B_{\max}$ 公式：在 8×H100（保守 80 GB/卡）跑 70B 时，权重仅占每卡 17.5 GB（21.9%）。把权重从 FP16 压到 INT4 仅让分子从 62.5 GB 增至 75.62 GB（+21%）；而把 KV 缓存从 FP16 压到 INT8 直接令分母减半（+100%）！两者叠加得到 $1.21 \times 2.0 \approx 2.4\times$ 的**精度红利**（MHA 46 $\to$ 112 并发，GQA 372 $\to$ 901 并发）。
3. **K 与 V 的非对称量化**：Key 存在跨 Token 固定通道离群值，须**按通道（per-channel）**量化；Value 分布均匀，可**按 Token（per-token）**在线即时量化。

### 3.2 PagedAttention 与前缀缓存（CoW）

传统连续预分配因“内部碎片（按 $S_{\max}$ 预留致 97.6% 闲置）”与“外部碎片（零散空洞拒收新请求）”浪费 60%–80% HBM。**PagedAttention** 引入操作系统虚拟内存页表（Block Table），将逻辑 Token 序列映射到分散的固定尺寸物理 HBM 块（如 16 Token/块）：
- 外部碎片严格归 **0**；
- 内部碎片严格封顶于最后 1 个未满块（$<4\%$）；
- **核心提醒**：PagedAttention 是**显存容量优化**，不是单步算力加速（它反而增加了轻微的块表聚散访存开销），其 2×–4× 吞吐收益来自“把省出的显存转化为更大并发批次”。

![KV 缓存碎片化与 PagedAttention 页表映射机制：彻底消灭外部碎片，将内部碎片锁死在每序列末尾单块内。](/assets/images/vol2-10-inference/kv-cache-fragmentation.svg)

分页块表天然支持**前缀缓存（Prefix Caching）**与**写时复制（CoW）**：共享同一系统提示词或检索文档的并发请求将逻辑页前段直接指向同一组物理块（B0–B5），仅在半满共享块追加私有后缀时触发 CoW 复制。在千人并发、2,000 Token 系统提示词 + 500 Token 回复的客服场景下，KV 显存直降 **79.9%**（6.6 TB $\to$ 1.3 TB）。**安全底线**：缓存键必须严格绑定“租户边界 + 模型版本 + 适配器 ID + 精确 Token 序列”。

![基于块共享的前缀缓存：多条请求的页表共享物理块 B0–B5，跳过重复预填充并大幅压缩显存占用。](/assets/images/vol2-10-inference/prefix-caching.svg)

### 3.3 投机解码的数学无损性与高并发失效边界

在小批次解码下，GPU 算力极度冗余而 HBM 权重带宽打满。**投机解码**让轻量草稿模型 $q_\phi$ 提议 $K$ 个 Token，由目标模型 $p_\theta$ **单次并行前向验证全部 $K$ 位**（仅流式读取一次目标权重），并以修正拒绝采样（接受概率 $\min(1, p_\theta/q_\phi)$，拒绝时从正残差 $(p_\theta - q_\phi)_+$ 重采样）保证输出分布与 $p_\theta$ **数学严格等价**。

![投机解码并行验证流程：草稿模型串行提议 T1–T4，目标模型单次并行验证，接受 T1–T3 并修正 T4 为 T4'。](/assets/images/vol2-10-inference/speculative-decoding.svg)

在各位置独立接受率 $\alpha_{\text{acc}}$ 假设下，单轮期望产出 Token 数与相对标准解码的加速比为：

$$\mathbb{E}[N_{\text{emit}}] = \frac{1 - \alpha_{\text{acc}}^{K+1}}{1 - \alpha_{\text{acc}}}, \qquad \text{Speedup} = \frac{\mathbb{E}[N_{\text{emit}}]}{K \cdot c_{\text{draft}} + c_{\text{verify}}(B, K)}$$

![投机解码加速比对草稿接受率的敏感性曲线：接受率下降会迅速吞噬投机收益。](/assets/images/vol2-10-inference/vol2_inference_margin_001.svg)

- **高并发反转点（Crossover Batch）**：Batch=1 时 $c_{\text{verify}}(1, K) \approx 1$（验证 $K$ 个 Token 与解码 1 个 Token 同样受限于权重读取），$K=5,\ c_{\text{draft}}=0.05,\ \alpha=0.9$ 可达 **3.7× 加速**；但当批大小 $B$ 增大到 $B \cdot (K+1)$ 跨过算力拐点时，$c_{\text{verify}}(B, K)$ 急剧拉长，投机解码转为负优化。
- **双刃剑风险**：草稿模型（如 7B）占用约 14 GB 权重与每请求草稿 KV，挤压目标模型并发度；且成块吐字会令块间最大间隔（TBT）等于整轮耗时（后文案例一实证）。

### 3.4 抢占牺牲者策略、三级显存与 Multi-LoRA

- **KV 高压抢占**：严格 FCFS 在 KV 池满时仍会发生显存队头阻塞。抢占牺牲者决策必须在**保留 HBM / 换出 CPU DRAM（耗 PCIe 带宽）/ 丢弃重算（耗预填充算力）/ 直接拒收**之间权衡——释放最多字节的最长序列，往往也是恢复代价最惨重的一个。三级分层缓存（`HBM → DRAM → NVMe`）扩大的是“可挂起保留的会话数”（如 50 $\to$ 500），**不扩大 GPU 同时活跃的执行批大小**。
- **Multi-LoRA（Punica / S-LoRA）**：线性层前向 $\mathbf{y} = \mathbf{x}\mathbf{W}_0^T + \frac{\gamma_k}{r_k}\mathbf{x}\mathbf{A}_k^T\mathbf{B}_k^T$。通过 **BGMV 融合内核**单次启动聚集多租户低秩矩阵乘（消除逐请求 Kernel 启动开销），并通过**统一分页显存池**共管 KV 与异构秩适配器消除碎片；在 TP 组内将 $\mathbf{A}_k, \mathbf{B}_k$ 对齐基座列/行并行切分，仅在极小的 $r_k$ 维中间向量上执行 AllGather 或 ReduceScatter，避免跨卡复制适配器权重。

{% details 自测推导 1：KV 缓存容量与投机解码临界点核算 %}

**题目**：
1. 某 70B GQA 模型（$N_L=80, H_{\text{KV}}=8, d_{\text{head}}=128$）采用 W4A16 权重（含元数据约 38 GB）与 FP8 KV 缓存（$s_{\text{elem}}=1\text{ B}$）部署在单张 80 GB H100 上，预留 10 GB 系统与激活缓冲。当平均上下文长度为 8,192 Token 时，单卡最多可同时准入多少条活跃序列？
2. 若在 Batch=1 下启用投机解码（$K=4$，单步草稿耗时为目标步的 $1/10$，单次验证耗时为目标步的 $1.05$ 倍），接受率 $\alpha_{\text{acc}}$ 至少要达到多少才能实现正加速（$\text{Speedup} > 1$）？

**解答与工程解析**：
1. **单卡 KV 准入上限**：
   - 可用 KV 显存 $= 80 - 38 - 10 = 32\text{ GB}$；
   - FP8 单 Token 占用 $m_{\text{token}} = 2 \times 80 \times 8 \times 128 \times 1 = 163,840\text{ B} \approx 0.1638\text{ MB}$；
   - 单条 8,192 Token 序列占用 $8,192 \times 163,840\text{ B} \approx 1.342\text{ GB}$；
   - 最大并发数 $B_{\max} = \lfloor 32 / 1.342 \rfloor = \mathbf{23}$ **条序列**。
2. **投机解码盈亏平衡点**：
   - 单轮相对成本 $= 4 \times 0.1 + 1.05 = 1.45$ 个目标解码步；
   - 要求 $\mathbb{E}[N_{\text{emit}}] = 1 + \alpha + \alpha^2 + \alpha^3 + \alpha^4 > 1.45$；
   - 代入试算：$\alpha = 0.35 \Rightarrow 1 + 0.35 + 0.1225 + 0.0429 + 0.0150 = 1.530 > 1.45$；$\alpha = 0.31 \Rightarrow 1.448 \approx 1.45$。
   - 因此在该极低草稿代价下，接受率仅需超过 **~31.1%** 即可在 Batch=1 产生正加速；但若批大小升高导致 $c_{\text{verify}}$ 升至 $2.5$（单轮成本 $2.9$），则接受率门槛将暴涨至 **~76%** 以上！

{% enddetails %}

## 四、Prefill-Decode 不对称性、分块交错与 PD 分离

### 4.1 两阶段 Roofline 物理分化与交互实验

将单机铁律（Iron Law）代入线性投影层（权重规模 $P$ 参数，FP16 占 $2P$ 字节）：
- **Prefill**：一次处理 $S_{\text{prompt}}$ 个 Token，计算量 $O = 2 S_{\text{prompt}} P$，权重流量 $D \approx 2P$，算术强度 $I_{\text{prefill}} \approx S_{\text{prompt}}$（例如 1,024 Token 即达 ~1,024 FLOP/B，远超 H100 FP16 拐点 $989 / 3.35 \approx 295\text{ FLOP/B}$，彻底**算力受限**）。
- **Decode**：一次处理 $B_{\text{dec}}$ 个 Token，计入每序列私有 KV 读取后，真实算术强度为：

$$I_{\text{decode}}(B_{\text{dec}}, S) = \frac{2 B_{\text{dec}} P}{2 P + B_{\text{dec}} \cdot S \cdot m_{\text{token}}}$$

即便 $B_{\text{dec}}$ 增大，分母中线性增长的 $B_{\text{dec}} \cdot S \cdot m_{\text{token}}$ 也会把算术强度渐近锁死在 $\frac{2P}{S \cdot m_{\text{token}}}$ 上限，使长上下文解码始终难以跨越算力拐点而停留在**显存带宽受限区**。

![Prefill 与 Decode 在 Roofline 曲线上的物理分裂：长提示词预填充触及算力天花板，小批次解码落于显存带宽斜坡。](/assets/images/vol2-10-inference/inference_decode_roofline.svg)

你可以使用下方交互计算器，分别模拟 **H100（$R_{\text{peak}}=989\text{ TF/s}, B=3.35\text{ TB/s}$）** 上的 **70B Prefill**（大 $O$、中 $D$）与 **Batch=1 Decode**（$O \approx 140\text{ GF}, D \approx 140\text{ GB}$），直观观察算术强度与硬件利用率上限的断崖落差：

<div data-widget="mlsys-iron-law"></div>

### 4.2 分块预填充（Chunked Prefill）与解码搭便车

为了消除长提示词整块预填充导致的数百毫秒 TBT 卡顿，**分块预填充（Sarathi-Serve）**以统一单步 Token 预算 $B_{\text{dec}} + \sum_i C_i \le N_{\text{budget}}$ 将长提示词切块与活跃解码步同批混合执行：

![分块预填充以单条长提示词的 TTFT 换取所有活跃解码流的 TBT 平稳：每条活跃流相邻出字间隔被严格封顶在单轮混合步之内。](/assets/images/vol2-10-inference/chunked-prefill.svg)

其核心物理红利称为**解码搭便车（Decode Piggybacking）**——单轮混合步同时为预填充块和解码 Token 复用同一次 HBM 权重加载，单步投影耗时下界为：

$$T_{\text{step}} \gtrsim \max\left(\frac{M_{\text{weights}}}{\text{BW}_{\text{mem}}},\ \frac{2 \cdot (B_{\text{dec}} + \sum_i C_i) \cdot P_{\text{model}}}{R_{\text{peak}}}\right)$$

只要 $\sum_i C_i$ 恰巧填满权重读取期间原本闲置的 Tensor Core 算力窗口（即右侧算力项不超过左侧权重带宽项），预填充就几乎不额外增加单步延迟！

### 4.3 Prefill-Decode 分离架构与 RDMA 移交方程

当业务同时面临严苛 TTFT 与 TBT，且两阶段所需硬件形态、量化精度与并行度严重冲突时，**PD 分离（DistServe）**将二者物理拆分为独立扩缩容的 Prefill 池与 Decode 池，通过高速 RDMA/NVLink 传递 KV 缓存：

![PD 分离架构：计算密集型 Prefill 池专注 TTFT，显存带宽/容量密集型 Decode 池专注 TPOT 并可独立采用低比特权重量化，两池间通过 400 Gb/s RDMA 在毫秒级移交 KV 状态。](/assets/images/vol2-10-inference/disaggregated-serving.svg)

PD 分离是否盈利完全取决于**跨池移交方程**：

$$T_{\text{handoff}} = \alpha + \frac{M_{\text{KV}}}{\beta}$$

- **工程悖论**：$M_{\text{KV}} \propto S_{\text{prompt}}$，因此最需要 PD 分离来防干扰的 128K 超长提示词（43 GB KV），在单向 450 GB/s NVLink 上移交也需约 100 ms，跨节点 400 Gb/s（50 GB/s）RDMA 甚至近 1 秒，且全部砸在 TTFT 上！
- **选型准则**：仅当两池彻底消除干扰 + 异构硬件配比带来的 **SLO Goodput 净增量**压倒 $T_{\text{handoff}}$ 与双池协调损耗（或通过分层逐层流水线异步传输掩盖部分移交时间）时，PD 分离才优于同池分块预填充。

## 五、面向服务的量化与多维模型分片

### 5.1 权重量化：瓶颈定向与分块隔离

![权重量化容量阶梯：INT4 将 70B FP16 权重从 140 GB 压至 35 GB，跨过单卡 80 GB 门槛。](/assets/images/vol2-10-inference/inference_quantization_capacity_ladder.svg)

量化必须按当前受限瓶颈精准选型：
- **解显存墙 / 解码带宽墙 $\to$ W4A16（GPTQ / AWQ）**：HBM 存 4-bit 打包权重，片上寄存器即时反量化为 FP16 运算；理论权重流量降 4×，每百万 Token 成本随计费 GPU 减半而直降（8×A100 \$2.40 $\to$ 4×A100 \$1.20 $\to$ 2×A100 \$0.60）。
- **解预填充算力墙 $\to$ W8A8 / FP8（SmoothQuant）**：通过逐通道平滑因子将激活离群动态范围部分迁移至权重，双双进入 INT8/FP8 Tensor Core，将预填充算力天花板抬升 2×。
- **解权重离群值 $\to$ 分块缩放（Block-wise Quantization）**：每 64 个 INT4 权重配 1 个 FP16 缩放因子，仅增 0.25 bit/权重（有效 4.25 bit），却把离群值伤害死锁在单个微块内（下图）。

![分块量化 vs. 全张量量化：全张量被单个离群值 58.7 摧毁其余小权重精度；4 元素分块缩放将离群损害隔离在第 2 块，完整保留第 1 块 INT8 分辨率。](/assets/images/vol2-10-inference/block-quantization.svg)

### 5.2 模型分片的机群法则与通信物理极限

分片遵循机群法则（Fleet Law）单步形式：

$$T_{\text{step}}(N) = \frac{T_{\text{compute}}}{N} + T_{\text{comm}}(N) + T_{\text{sync}}(N) - T_{\text{overlap}}$$

1. **张量并行（TP）**：列-行配对切分压缩至每层 **2 次 AllReduce**，单层耗时 $T_{\text{inference}} = \frac{T_{\text{compute}}}{N_{\text{TP}}} + 2 T_{\text{allreduce}}(M)$。因为解码步计算极短且每生成 1 个 Token 必经 160 次（80 层）小包 AllReduce，**互联基础延迟（而非带宽）决定 TP 边界**——NVLink（500 ns, 450 GB/s）是 TP 的生存域，跨节点 InfiniBand（7 μs）或 100G 以太网（50 μs）会让 TP 解码彻底崩溃。

![张量并行数据流：注意力按头切分并在输出投影后执行 AllReduce，FFN 列-行配对切分再执行一次 AllReduce，每层两次同步强绑定机内高速互联。](/assets/images/vol2-10-inference/tensor-parallel-flow.svg)

2. **流水线并行（PP）**：按层切分仅需点对点 P2P 传输，不降单请求延迟，靠多请求并发填满流水线后在稳态逼近 $N_{\text{PP}}\times$ 吞吐，适合弱互联或吞吐优先场景（下图）。生产大模型常采用 **混合分片（如机内 TP=4/8 $\times$ 跨机 PP=2）**。

![流水线并行与填充气泡：单请求串行经过全部阶段无延迟缩减；多并发度过初始填充气泡后在 t4 进入稳态满载，吞吐最高逼近 4×。](/assets/images/vol2-10-inference/pipeline-bubbles.svg)

3. **MoE 专家并行（EP）**：解耦“常驻总参数（显存账本）”与“单 Token 活跃参数（带宽/算力账本）”。如 DeepSeek-V3（671B 总参 / 37B 活跃，FP8 需至少 2 节点 16×H100 才装得下全部权重）。但 EP 每层引入两次 **AllToAll**，流量完全受动态门控支配，热门专家极易引发 **Incast 拥塞与长尾木桶效应**。

![MoE 模型的常驻参数与活跃参数分离：全部专家常驻显存，每 Token 仅激活极小比例。](/assets/images/vol2-10-inference/vol2_inference_margin_002.svg)

4. **推荐嵌入表分片**：面对 10 万亿 ID、100 TB 常驻预算（全量 INT8 需 1,280 TB，平摊仅 10 B/实体），采用**冷热三层分片**（Top 1% 热实体多副本复制防热点、10% 温实体 8 路列切分、89% 冷实体一致性哈希行切分）+ 1 ms 分片聚批，将 5,000 次串行 RPC（50 ms）压为 1 轮并行波次（2 ms）。

{% details 自测推导 2：TP 跨节点失效定量剖析 %}

**题目**：某 80 层 70B 模型在单步解码中，单卡等效计算耗时 $T_{\text{compute}} = 32\text{ ms}$（即每层 0.40 ms），每层 2 次 AllReduce（共 160 次）。对比以下两种 8 路 TP 部署的理论每步解码耗时（假设无通信重叠）：
- 方案 A：机内 8×H100 NVLink，单次小包 AllReduce 端到端有效延迟 $25\ \mu\text{s}$；
- 方案 B：跨两台 4×H100 节点走 100G 以太网，单次跨机 AllReduce 端到端有效延迟 $220\ \mu\text{s}$。

**解答与工程解析**：
- 8 路理想切分后，80 层总计算耗时 $= 32 / 8 = \mathbf{4.0\text{ ms}}$。
- **方案 A（机内 NVLink）**：通信耗时 $= 160 \times 0.025 = 4.0\text{ ms}$，单步总耗时 $= 4.0 + 4.0 = \mathbf{8.0\text{ ms}}$（TPOT 8 ms，通信占比 50%）。
- **方案 B（跨机以太网）**：通信耗时 $= 160 \times 0.22 = 35.2\text{ ms}$，单步总耗时 $= 4.0 + 35.2 = \mathbf{39.2\text{ ms}}$——**跨机 8 路 TP 甚至比不切分的单卡等效 32 ms 还要慢！**
- **架构结论**：解码阶段绝不可把 TP 跨越慢速机间网络；跨节点扩展必须改用 **PP（单步仅 1–2 次 P2P）** 或 **DP（零跨节点同步的独立分片组）**。

{% enddetails %}

## 六、集群路由、容错隔离、扩缩容与全球部署

### 6.1 扇出尾延迟放大与二选一幂次法则（P2C）

- **扇出尾放大定律**：单请求并行依赖 $N_{\text{series}}$ 个独立叶子分片（单叶子违约率 $p$）时，整体违约率飙升为：
  $$P_{\text{miss}} = 1 - (1 - p)^{N_{\text{series}}}$$
  $N_{\text{series}} = 100, p = 0.01 \Rightarrow P_{\text{miss}} = \mathbf{63.4\%}$！守住整体 p99 要求每片叶子严控在 **p99.99**。
- **Power of Two Choices（P2C）**：静态球入箱模型下，单次随机分配的最坏队列为 $\Theta(\log R / \log \log R)$，而随机探测 2 个候选副本择轻而入即将其指数级压平至 $\Theta(\log \log R)$（两次同时撞上过载概率从 $m/R$ 骤降至 $(m/R)^2$）。在 LLM 生产落地中，必须满足三要素：**按容量加权采样（适配异构 GPU 集群）+ 比较“在途 Token/KV 水位”而非连接数 + 目标副本原子化准入预留**。

![随机分配与二选一幂次法则尾部分布对比：多一次轻量探测即可大幅削平最坏队列长尾。](/assets/images/vol2-10-inference/vol2_inference_margin_003.svg)

### 6.2 分片组二维扩展、有状态路由与弹性熔断

外部负载均衡器将每个 8×H100 NVLink 分片组视为**单一逻辑副本**（下图）：纵向 TP 解决显存与单请求延迟，横向 DP 复制分片组线性扩展聚合 QPS。

![分片组水平扩展与 TP/DP 二维对偶性：负载均衡器在分片组间做 P2C / KV 亲和路由，组内 NVLink AllReduce 对外完全屏蔽。](/assets/images/vol2-10-inference/shard-group-scaling.svg)

- **一致性哈希与缓存安全边界**：$\text{server}(r) = \arg\min_{s} \text{distance}(\text{hash}(k), \text{hash}(s))$，扩缩容仅重映射 $1/(N+1)$ 或 $1/N$ 键以保全跨轮会话 KV 亲和；但 2023 年 OpenAI Redis 异步连接池串包事故警示我们：**缓存属于正确性/安全边界，绝不仅是优化层**。
- **KV 迁移 vs. 重算阈值**：仅当 $\text{cache\_bytes}/\text{BW}_{\text{net}} < T_{\text{prefill}}$ 且原节点可达时直传（如 Llama-3 70B GQA 4K 上下文每卡 168 MB，100G 并发直传 ~13 ms 远快于 ~180 ms 预填充重算）；原节点宕机则从持久化历史重建。
- **熔断、背压与僵尸请求**：采用三级健康探针（存活 $\to$ 就绪与容量 $\to$ 固定提示词推理正确性）加三态熔断器（下图）防灰故障级联；配合全链路**绝对截止时间传播与取消联动**，严防已取消请求滞留连续批次形成“僵尸工作”，实时追踪**浪费 Token 率**。

![熔断器三态机：闭合态正常导流，超阈值断开快速失败防雪崩，冷却后半开态有限探活恢复。](/assets/images/vol2-10-inference/circuit-breaker.svg)

### 6.3 多租户隔离与舱壁模式

![噪声邻居冲击曲线：单租户突发流量迅速拖垮共享池内全员延迟余量。](/assets/images/vol2-10-inference/vol2_inference_margin_004.svg)

- **多维原子配额**：同时限制并发数、KV 显存预留、QPS、输入/输出 TPM 与单批 Token 上限；单资源软配额采用 **Max-Min Fairness**。
- **优先级 + 舱壁隔离（Bulkhead）**：进程内配额挡不住畸形请求触发 OOM 炸毁同进程所有租户。部署级舱壁为黄金/企业级租户划拨独占物理 GPU 池（下图），以可控的复用率损耗换取强故障隔离边界。

![舱壁隔离模式：部署级舱壁为高优租户隔离独立的物理计算与显存副本池，阻断跨级故障传播。](/assets/images/vol2-10-inference/bulkhead-patterns.svg)

### 6.4 自动扩缩容、冷启动与竞价实例编排

扩容延迟由四段累加：$T_{\text{response}} = T_{\text{detect}} + T_{\text{decide}} + T_{\text{provision}} + T_{\text{warmup}}$。70B FP16 副本从拉起节点、0.5 GB/s 拉取 140 GB 权重到完成预热需 **6.7 分钟**——纯被动扩缩容在突发洪峰下必崩。工程组合拳为：
1. **基于阶段积压信号的非对称迟滞扩缩容**（看排队、Token 速率与 KV 水位而非 GPU 平均利用率；快扩慢缩 + $N+1$ 冗余 + 优雅排空）；
2. **潮汐预测式预热**（提前 30 分钟爬坡，示例聊天机器人将峰值副本从被动过冲的 45 个降至 30 个，降幅 33%）+ **热/温/冷三级预热池**兜底突发；
3. **竞价感知分流路由**（下图）：70% 核心交互走按需/预留池，30% 尽力而为走 ~70% 折扣 Spot 池；收到 2 分钟驱逐预警立刻摘流、90 秒排空、持久化 KV 后关机，降 TCO 约 20–25%。

![竞价感知流量分发架构：网关按 SLO 严苛度分流至按需核心池与竞价降本池，并在 2 分钟驱逐通知时平滑摘流排空。](/assets/images/vol2-10-inference/spot-aware-routing.svg)

### 6.5 全球三层部署栈、多区路由与边缘缓存

单区域部署对远端用户施加 75–200 ms 光速 RTT 不可逾越底线。全球基础设施演化为三层部署栈（下图）：

![全球三层推理部署栈：Tier 1 边缘 PoP（<10 ms 响应缓存）→ Tier 2 区域网关（<50 ms 鉴权/限流/前缀路由）→ Tier 3 区域 GPU 集群（<2 s 模型执行与弹性伸缩）。](/assets/images/vol2-10-inference/serving-hierarchy.svg)

- **全球负载均衡 + 区域独立副本**（下图）：按实测 RTT、区域队列水位与 GDPR 地理围栏合规路由，依托全局模型仓库 SHA-256 版本锁定做分区域金丝雀发布；严禁跨洋拆分单模型流水线（单段 1–5 ms 计算配 75–150 ms 跨洋延迟将暴慢 10–100×）。

![全球多区域负载均衡与灾备架构：Anycast 全局流量控制器综合 RTT、GPU 队列水位与合规边界路由至 US-East/EU-West/AP-East 独立副本池。](/assets/images/vol2-10-inference/global-inference-multiregion.svg)

- **边缘缓存协同**（下图）：对代码补全（60–80% 命中）、FAQ（40–60% 命中）在边缘 PoP 校验权限与新鲜度后 0 FLOPs、<10 ms 直接返回；对开放式对话可辅以向量相似度（$\ge 0.96$）语义缓存。低优离线任务按合规与全链路完单成本跨区套利路由。

![边缘缓存命中与穿透架构：命中直接 <10 ms 零算力返回；穿透则回源中心 GPU 集群并异步回填边缘存储。](/assets/images/vol2-10-inference/edge-cache-routing.svg)

## 七、五大生产级综合案例与十大谬误精要

### 7.1 五大架构案例的瓶颈归因矩阵

| **生产案例** | **首要绑定瓶颈** | **决定性工程组合拳** | **最易踩的隐蔽陷阱** |
|:---|:---|:---|:---|
| **1. 单副本冲 50 ms TPOT** | 非重叠关键路径逐步转移（GEMM $\to$ Attention/Launch $\to$ AllReduce） | INT4 权重（85 $\to$ 69.7 ms）+ 融合解码注意力与 CUDA Graph（$\to$ 49.6 ms）+ 投机解码（平均 TPOT 15.2 ms） | 160 次小包 AllReduce 暴露 64 μs 协议开销；投机解码平均 TPOT 达标但**块间 TBT（53.6 ms）击穿 50 ms 死线** |
| **2. 嵌入密集型推荐** | TB 级稀疏查表（$<10\text{ ms}$ p99） | CPU+SSD 存嵌入 + GPU 跑稠密精排 + 特征并行聚批 + 冷热三层嵌入分片 | 盲目堆 GPU 算力却不治嵌入查表与热点分片偏斜 |
| **3. 多模型生成 API** | 极端提示词与输出长度方差 | 连续批处理 + 分块预填充 + 8×H100 NVLink 分片组一致性哈希 + 四级限流 | 误以为连续批处理能单独解决 128K 长提示词队头阻塞 |
| **4. 死线搜索排序** | 百万候选全量精排算力爆炸（$<200\text{ ms}$） | L0–L3 四级漏斗级联（下图，总算力直降 5,600×）+ 截止时间驱动投机并行 + EDF 排队 | L0/L1 上游过度剪枝造成不可逆的召回损失 |
| **5. 多模态短视频推荐** | 视频编码高耗时 vs. 50 ms p99 与内容新鲜度 | 双塔架构彻底解耦（在线 5 ms 用户塔 + 离线小时级视频塔预计算缓存 + 新视频高优入库队列） | 升级单模态编码器却未校验融合契约与全量重刷缓存 |

![四级搜索排序级联漏斗：L0 召回（100 万 → 1 万，10 ms）→ L1 粗排（1 万 → 1 千，20 ms）→ L2 精排（1 千 → 100，50 ms）→ L3 交叉注意力重排（100 → 10，100 ms），以 5,600× 计算量压缩守住 200 ms 死线。](/assets/images/vol2-10-inference/ranking-cascade.svg)

### 7.2 十大谬误与陷阱速查清单

1. **推理 $\neq$ 只有 LLM**：推荐排序常占消费平台算力大头，技术栈必须按负载物理特征定制。
2. **训练集群 $\neq$ 生产推理就绪**：毫秒级尾延迟、动态请求批与热备重定向决定了完全不同的控制面。
3. **连续批处理 $\neq$ 解决全部 LLM 瓶颈**：它不解决长提示词二次方预填充、KV 显存墙与跨卡通信。
4. **绝不按平均吞吐定编**：80% 利用率遇 25% 突发即饱和，面对分钟级冷启动必须围绕峰值与冗余规划。
5. **负载均衡绝非小事**：状态盲轮询在百倍输出方差下必致长尾爆炸。
6. **严防隐形服务税**：网络、序列化、协调与排队常吃光非计算预算，内核微基准不能代表线上延迟。
7. **大显存 $\neq$ 必然高吞吐**：容量与带宽是独立上限，触及算力、带宽或 TPOT 死线后加显存零收益。
8. **隔离绝不可事后补救**：多维配额、优先级与舱壁必须从 Day 1 内建。
9. **最低精度 $\neq$ 最优精度**：低 PPL 变动可能掩盖复杂推理与长尾语种崩塌，须在质量-延迟前沿联合评测。
10. **MoE 专家数 $\neq$ 免费扩展旋钮**：非活跃专家照常占满 HBM，且每层 AllToAll 受热点偏斜拖累。

{% details 自测推导 3：扇出尾延迟与 PD 分离盈亏评估 %}

**题目**：
1. 某推荐精排服务每次请求需并行查询 50 个嵌入分片，且整体请求要求 p99 $\le 10\text{ ms}$。在各分片延迟相互独立的乐观假设下，单个分片超过 10 ms 的允许概率上限 $p$ 约为多少？为什么真实集群中必须留出比该公式更严苛的余量？
2. 某 70B GQA 模型（$m_{\text{token}} = 0.328\text{ MB}$）在 PD 分离架构下服务平均提示词长度 16,384 Token 的业务。若 Prefill 池与 Decode 池通过 400 Gb/s（有效吞吐按 40 GB/s 计）RDMA 相连，且固定建立延迟 $\alpha = 2\text{ ms}$，估算单条请求的 KV 跨池移交耗时 $T_{\text{handoff}}$。若将提示词长度增至 128K，架构师应如何缓解移交瓶颈？

**解答与工程解析**：
1. **单分片尾延迟预算**：
   - 要求 $1 - (1 - p)^{50} \le 0.01 \implies (1 - p)^{50} \ge 0.99 \implies p \le 1 - 0.99^{1/50} \approx \mathbf{0.000201}$（即单分片必须守住约 **p99.98**）。
   - **真实系统更严苛的原因**：独立假设忽略了**相关故障与共享瓶颈**（如同一机架交换机微突发拥塞、共享热点商品 ID 或全群 GC 抖动），这些因素会使多个分片同时变慢，因此必须实测聚合尾延迟并辅以热点复制与超时降级。
2. **PD 分离移交核算与 128K 破局**：
   - 16K 上下文 KV 体积 $M_{\text{KV}} = 16,384 \times 0.328\text{ MB} \approx 5.37\text{ GB}$；
   - $T_{\text{handoff}} = 2\text{ ms} + \frac{5.37\text{ GB}}{40\text{ GB/s}} \approx 2 + 134 = \mathbf{136\text{ ms}}$（若 8 路 TP 具备 8 条独立并行 RDMA 通道，每卡仅传 671 MB，耗时可压至 **~19 ms**）。
   - 若上下文升至 128K（42.9 GB），单链路移交将暴涨至 >1 秒直接击穿 TTFT。缓解手段包括：（a）**TP 维度多 NIC 并发点对点直传**；（b）**逐层计算与传输流水线重叠**（算完第 $l$ 层立即异步 RDMA 发送第 $l$ 层 KV，与第 $l+1$ 层预填充并行）；（c）**KV 缓存 FP8/INT4 量化**直接将网络载荷减半至四分之一；（d）若跨池带宽仍不济，回退至**同池分块预填充**彻底省去跨网移交。

{% enddetails %}
