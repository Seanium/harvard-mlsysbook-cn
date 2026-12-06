# Harvard CS249r / MLSysBook（中文双版本）

基于哈佛大学 Prof. Vijay Janapa Reddi 团队开源教材 [MLSysBook](https://mlsysbook.ai/)（[harvard-edge/cs249r_book](https://github.com/harvard-edge/cs249r_book)）构建的中文双版本学习站，逐页完整涵盖已发布的 **Volume I（16 章）** 与 **Volume II（17 章）** 共 33 章内容（双版本共 68 页），完整保留 417 张原版架构图与工程原理图。

## 在线阅读

- 交互精学版：https://seanium.github.io/harvard-mlsysbook-cn/guide/
- 完整译文版：https://seanium.github.io/harvard-mlsysbook-cn/

## 全书章节结构（33 章 + 总览 / 双版本共 68 页）

### Volume I：Introduction to Machine Learning Systems（16 章）
1. 引言与 ML 系统铁律（Iron Law）
2. 系统范式与技术栈演化
3. ML 生命周期与端到端闭环
4. 数据工程与高吞吐输入流水线
5. 神经网络计算原语与 Roofline
6. 网络架构系统级代价（CNN/RNN/Transformer）
7. ML 框架、自动微分与图编译栈
8. 单机与大规模模型训练机制
9. 数据筛选、去重与课程学习
10. 模型压缩（量化、稀疏剪枝与蒸馏）
11. AI 硬件加速微架构（GPU/TPU/脉动阵列）
12. 基准测试与 MLPerf 性能归因
13. 模型服务与在线延迟 SLA
14. MLOps 自动化运维与漂移监控
15. 负责任系统工程
16. Volume I 总结与向集群规模演进

### Volume II：Scaling Machine Learning Systems（17 章）
1. 规模化导论与 C³（计算/通信/协调）框架
2. 计算基础设施四堵墙（内存/功耗/通信/可靠性）
3. AI 网络织物（NVLink / InfiniBand / RoCE / Fat-Tree）
4. 大规模集群存储与 Checkpoint I/O
5. 集合通信原语与 $\alpha$-$\beta$ 性能模型
6. 分布式训练 5D 并行（DP/FSDP、TP、PP、CP、EP）
7. 万卡容错、MTBF 衰减与 Goodput 最优化
8. 机群编排与拓扑感知 Gang Scheduling
9. 机群性能工程与 MFU 分解
10. 大规模 LLM 推理（PagedAttention / PD 分离 / 投机解码）
11. 边缘智能与云边协同推理
12. 规模化 ML 运维与 FinOps 单位经济学
13. 安全与隐私保护系统（DP-SGD / TEE）
14. 鲁棒 AI 与抗分布偏移
15. 可持续 AI、液冷 PUE 与全生命周期碳足迹
16. 规模化负责任 AI 治理与护栏
17. Volume II 总结与系统演进展望

## 本地构建

```bash
npm install
npm run build
```

静态站点输出至 `docs/`，可直接通过 GitHub Pages 部署。
