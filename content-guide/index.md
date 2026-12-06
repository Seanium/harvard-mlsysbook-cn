欢迎进入 **Harvard CS249r / MLSysBook（《机器学习系统原理与规模化》）交互精学版**。本站完整覆盖哈佛大学开源经典教材 **Volume I（16 章）+ Volume II（17 章）共 33 章**，逐页剖析从单颗芯片微架构、编译器、量化压缩、推理引擎，到万卡 GPU 集群网络、集合通信、5D 分布式并行与集群容错 Goodput 的全栈系统工程原理。

<div data-widget="mlsys-roadmap"></div>

## 贯穿全书的两大第一性原理

在进入 33 章的逐页学习前，先锚定贯穿 Volume I 与 Volume II 的两条核心物理定律：

### 1. Volume I 核心：ML Systems Iron Law 与 Roofline 边界

任何算子或模型阶段（训练前向/反向、推理 Prefill / Decode）的执行效率都受硬件物理边界约束：

$$
T_{\text{step}} \ge \max\left(T_{\text{compute}},\, T_{\text{memory}}\right) = \max\left(\frac{O}{R_{\text{peak}}},\; \frac{D}{B}\right)
$$

有效算力利用率上限由**工作负载算术强度** $I = O/D$ 与**硬件算力带宽比（拐点）** $I_{\text{ridge}} = R_{\text{peak}} / B$ 决定：

$$
\text{Utilization}_{\max} = \min\left(1,\; \frac{I}{I_{\text{ridge}}}\right)
$$

<div data-widget="mlsys-iron-law"></div>

### 2. Volume II 核心：基础设施四堵墙与 C³ 约束

当模型和集群从单节点扩展到 1,024 甚至 25,000+ GPU 时，物理尺度每上升一级，就会撞上一堵新的工程墙：

| 物理尺度 | 典型规模 | 主导瓶颈（Wall） | 典型量化指标（以 H100 集群为例） | 对应精读章节 |
| :--- | :--- | :--- | :--- | :--- |
| **芯片 / 节点** | 1 – 8 GPU | **内存墙（Memory Wall）** | 3.35 TB/s HBM3 供养 ~1,979 TFLOP/s FP8（拐点 ~590 FLOP/B） | V1·C5, V1·C11, V2·C2 |
| **机柜（Rack）** | 32 GPU（4 节点） | **功耗与散热墙（Power Wall）** | 单机柜 33.5 kW（传统风冷 12 kW 的近 3 倍），倒逼液冷演进 | V2·C2, V2·C15 |
| **集群 Pod** | 1,024 GPU（32 机柜） | **通信墙（Communication Wall）** | 节点内 NVLink 450 GB/s vs 跨节点单口 IB 50 GB/s（9× 带宽悬崖） | V2·C3, V2·C5, V2·C6 |
| **万卡机群（Fleet）** | 10K – 25K+ GPU | **可靠性墙（Reliability Wall）** | 单卡 MTTF 50,000h 在 25,000 卡规模下坍缩至集群 MTBF ≈ 2 小时 | V2·C4, V2·C7, V2·C8 |

<div class="callout" markdown="1">
**学习路线建议**：
- **若你偏重单卡/单机与模型优化**：按顺序精读 **Volume I（V1·C1 → V1·C16）**，重点吃透计算原语（C5）、框架编译（C7）、模型压缩（C10）、硬件脉动阵列（C11）与在线服务（C13）。
- **若你直接切入大模型 AI Infra / 分布式训练与推理**：可直接从 **Volume II（V2·C1 → V2·C12）** 切入，重点精读计算四堵墙（C2）、网络织物（C3）、集合通信 $\alpha$-$\beta$ 模型（C5）、5D 并行（C6）、容错 Goodput（C7）与大规模 LLM 推理（C10）。
</div>
