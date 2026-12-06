欢迎来到 **Harvard CS249r / MLSysBook（《机器学习系统原理与规模化》）** 的中文双版本学习站。本项目基于哈佛大学 Vijay Janapa Reddi 教授团队开源的 [MLSysBook](https://mlsysbook.ai/)（[harvard-edge/cs249r_book](https://github.com/harvard-edge/cs249r_book)），完整涵盖已发布的 **Volume I（《机器学习系统导论》，共 16 章）** 与 **Volume II（《规模化机器学习系统》，共 17 章）**，合计 **33 章逐页双版本** 实现，并保留原书全部 417 张高清架构与原理图。

## 为什么需要学习机器学习系统（MLSys）？

算法与模型架构定义了智能的理论上限，而**系统工程决定了智能在物理世界中的可及性与经济可行性**。从单台服务器上的算子融合、量化压缩、批处理推理，到万卡 GPU 机群中的高速网络织物、5D 分布式并行、容错 Goodput 与液冷能效约束，现代 AI 工程的核心挑战早已从“单点模型调优”演进为跨芯片、网络、存储、编译器、运行时与运维治理的全栈协同优化。

## 全书双卷结构与核心框架

本套教材通过两条递进主线串联完整的 AI Infrastructure 知识体系：

| 卷次 | 英文原题 | 章节数 | 核心主线与物理尺度 |
| :--- | :--- | :---: | :--- |
| **Volume I** | *Introduction to Machine Learning Systems* | 16 章（V1·C1 – V1·C16） | **单节点与端到端工程**：ML 系统铁律（Iron Law）、数据流水线、神经网络计算原语、框架与图编译、训练机制、模型压缩与量化、硬件加速微架构、基准测试、模型服务、MLOps 与负责任工程 |
| **Volume II** | *Scaling Machine Learning Systems* | 17 章（V2·C1 – V2·C17） | **机群与规模化基础设施（C³ 框架）**：计算基础设施四堵墙（内存/功耗/通信/可靠性）、网络织物（NVLink/IB/RoCE）、并行存储、集合通信 $\alpha$-$\beta$ 模型、5D 分布式训练、万卡容错与 Goodput、机群编排、性能工程、大规模 LLM 推理、边缘智能、规模化运维、安全/鲁棒/可持续与治理 |

> **说明**：上游仓库中 Volume III（*Agentic Machine Learning Systems*）与 Volume IV（*Physical AI Systems*）目前仍处于快速演进的早期草稿阶段；本站完整覆盖已定稿/公开预览的 Volume I 与 Volume II 全部 33 章。

## 核心统一原则

### 1. 机器学习系统铁律（The Iron Law of ML Systems）

任何计算任务在硬件上的执行时间，受限于计算时间与数据搬运时间的物理下界：

$$
T_{\text{exec}} \ge \max\left(\frac{O}{R_{\text{peak}}},\; \frac{D}{B_{\text{mem}}}\right)
$$

其中 $O$ 为总浮点运算量（FLOPs），$R_{\text{peak}}$ 为加速器峰值算力（FLOP/s），$D$ 为必须穿越存储层级的数据字节数（Bytes），$B_{\text{mem}}$ 为有效存储带宽（Byte/s）。两者的比值 $I = O / D$ 即为**算术强度（Arithmetic Intensity）**，决定了工作负载落入 **Memory-Bound** 还是 **Compute-Bound** 区间。

### 2. 规模化机群的 C³ 协同约束

当训练或推理规模跨出单机边界进入千卡/万卡集群时，系统瓶颈升级为 **C³ 三重耦合约束**：
- **Compute（计算）**：单芯片峰值算力、低精度 Tensor Core 利用率（MFU）与算子效率；
- **Communication（通信）**：NVLink（Scale-Up）与 InfiniBand/RoCE（Scale-Out）之间近一个数量级的带宽悬崖，以及集合通信（AllReduce / ReduceScatter / AllGather / All-to-All）的延迟与带宽开销；
- **Coordination（协调）**：同步屏障（Barrier）下的 Straggler 尾延迟、万卡级硬件故障引发的 MTBF 急剧衰减、弹性重配置与 Checkpoint 一致性开销。

## 阅读版本说明

- **交互精学版（`/guide/`）**：面向系统工程师与深度学习架构师，逐章展开原书省略的数学推导、硬件微架构分析、对比汇总表、自测思考题以及可交互性能/容错计算实验室。
- **完整译文版（`/`）**：严格对应原书 33 章完整章节结构、核心概念、工程案例、谬误与陷阱（Fallacies & Pitfalls）与原版插图，适合作为系统化精读与随时查阅的中文教材。
