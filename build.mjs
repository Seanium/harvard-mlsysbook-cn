import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                          slug: '',                               part: 'Overview', short: '全书导览与 C³ 框架',       title: 'Harvard CS249r / MLSysBook：机器学习系统原理与规模化（中文双版本）', subtitle: '完整涵盖 Volume I（16 章）与 Volume II（17 章）共 33 章双版本逐页精研，含 417 张原版架构图与交互实验室', group: '全书导览' },

  // Volume I: Introduction to Machine Learning Systems (16 Chapters)
  { file: 'vol1-01-introduction.md',           slug: 'vol1-01-introduction',           part: 'V1·C1',  short: '引言与 ML 系统铁律',       title: 'Vol I · 第 1 章：引言与机器学习系统铁律（Iron Law）',              subtitle: '从代码定义逻辑到数据定义行为、Bitter Lesson、静默失效与 ML 效率三维框架', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-02-system-paradigms.md',       slug: 'vol1-02-system-paradigms',       part: 'V1·C2',  short: '系统范式与演化',           title: 'Vol I · 第 2 章：机器学习系统范式与技术栈演化',                     subtitle: '软硬件协同栈、工作负载光谱（判别/生成/多模态）与系统设计权衡边界', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-03-ml-lifecycle.md',           slug: 'vol1-03-ml-lifecycle',           part: 'V1·C3',  short: 'ML 生命周期与闭环',        title: 'Vol I · 第 3 章：机器学习生命周期与端到端工程工作流',               subtitle: '问题定义、数据采集、训练验证、部署上线与反馈闭环中的隐藏耦合', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-04-data-engineering.md',       slug: 'vol1-04-data-engineering',       part: 'V1·C4',  short: '数据工程与流水线',         title: 'Vol I · 第 4 章：数据工程、存储格式与高吞吐输入流水线',             subtitle: 'ETL 吞吐瓶颈、tf.data/DataLoader 预取并行、特征存储与数据漂移防控', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-05-nn-computation.md',         slug: 'vol1-05-nn-computation',         part: 'V1·C5',  short: '神经网络计算本质',         title: 'Vol I · 第 5 章：神经网络计算原语、算术强度与 Roofline',            subtitle: '张量代数、GEMM/Conv 降维、计算图与反向传播的内存/算力特征', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-06-nn-architectures.md',       slug: 'vol1-06-nn-architectures',       part: 'V1·C6',  short: '网络架构系统剖析',         title: 'Vol I · 第 6 章：神经网络架构的系统级代价（CNN/RNN/Transformer）',  subtitle: '注意力二次复杂度、KV Cache 增长、残差与归一化层的访存特征剖析', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-07-frameworks.md',             slug: 'vol1-07-frameworks',             part: 'V1·C7',  short: 'ML 框架与编译栈',          title: 'Vol I · 第 7 章：ML 框架、自动微分与图编译优化',                    subtitle: 'Eager vs Graph 执行、Autograd 计算图、算子融合与 XLA/TorchInductor 编译栈', group: 'Volume I · 系统基础（1–8）' },
  { file: 'vol1-08-training.md',               slug: 'vol1-08-training',               part: 'V1·C8',  short: '模型训练系统 mechanics',    title: 'Vol I · 第 8 章：单机与大规模模型训练机制',                         subtitle: 'SGD/AdamW 状态内存、混合精度（FP16/BF16/FP8）、梯度检查点与数值稳定', group: 'Volume I · 系统基础（1–8）' },

  { file: 'vol1-09-data-selection.md',         slug: 'vol1-09-data-selection',         part: 'V1·C9',  short: '数据筛选与策展',           title: 'Vol I · 第 9 章：数据选择、去重、质量过滤与课程学习',               subtitle: '以数据为中心的 AI、主动学习、Scaling 视角下的数据效率与核心集筛选', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-10-model-compression.md',      slug: 'vol1-10-model-compression',      part: 'V1·C10', short: '模型压缩与量化',           title: 'Vol I · 第 10 章：模型压缩——量化、剪枝、蒸馏与低秩分解',            subtitle: 'PTQ/QAT 数值误差分析、非结构化/结构化稀疏、2:4 硬件稀疏与知识蒸馏', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-11-hw-acceleration.md',        slug: 'vol1-11-hw-acceleration',        part: 'V1·C11', short: '硬件加速微架构',           title: 'Vol I · 第 11 章：AI 硬件加速——CPU、GPU、TPU 与脉动阵列',          subtitle: 'SIMD/SIMT、Tensor Core、脉动阵列数据流（WS/OS/RS）与片上存储层级', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-12-benchmarking.md',           slug: 'vol1-12-benchmarking',           part: 'V1·C12', short: '基准测试与性能度量',       title: 'Vol I · 第 12 章：基准测试方法论、MLPerf 与性能归因',               subtitle: '吞吐 vs 尾延迟（P99）、Roofline 剖析、统计显著性与常见评测陷阱', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-13-model-serving.md',          slug: 'vol1-13-model-serving',          part: 'V1·C13', short: '模型推理服务系统',         title: 'Vol I · 第 13 章：模型服务、动态批处理与在线延迟 SLA',              subtitle: '延迟-吞吐帕累托边界、动态 Batching、模型编排与多租户资源隔离', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-14-ml-ops.md',                 slug: 'vol1-14-ml-ops',                 part: 'V1·C14', short: 'MLOps 自动化运维',         title: 'Vol I · 第 14 章：MLOps——CI/CD/CT、监控与模型治理',                subtitle: '特征/模型版本化、灰度发布、概念漂移检测与可复现自动化流水线', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-15-responsible-engr.md',       slug: 'vol1-15-responsible-engr',       part: 'V1·C15', short: '负责任系统工程',           title: 'Vol I · 第 15 章：负责任的机器学习系统工程',                        subtitle: '隐私保护、公平性度量、可解释性、安全威胁建模与合规审计工程化', group: 'Volume I · 优化与部署（9–16）' },
  { file: 'vol1-16-conclusion.md',             slug: 'vol1-16-conclusion',             part: 'V1·C16', short: 'Vol I 总结与衔接',         title: 'Vol I · 第 16 章：单节点 ML 系统总结与迈向万卡集群',                subtitle: '单机系统原则全景复盘及向 Volume II 规模化基础设施的范式跃迁', group: 'Volume I · 优化与部署（9–16）' },

  // Volume II: Scaling Machine Learning Systems (17 Chapters)
  { file: 'vol2-01-introduction.md',           slug: 'vol2-01-introduction',           part: 'V2·C1',  short: '规模化导论与 C³ 模型',     title: 'Vol II · 第 1 章：规模化 ML 系统导论与 C³ 协同约束',                subtitle: 'Compute / Communication / Coordination 三重约束与从单机到机群的相变', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-02-compute-infrastructure.md',   slug: 'vol2-02-compute-infrastructure',   part: 'V2·C2',  short: '计算基础设施与四堵墙',     title: 'Vol II · 第 2 章：计算基础设施——内存、功耗、通信与可靠性四堵墙',    subtitle: '芯片、节点、机柜（33.5 kW）与万卡 Pod 的物理边界、WSE 与选型数学', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-03-network-fabrics.md',        slug: 'vol2-03-network-fabrics',        part: 'V2·C3',  short: '高速互联与网络拓扑',       title: 'Vol II · 第 3 章：AI 网络织物——NVLink、InfiniBand、RoCE 与 Fat-Tree', subtitle: '纵向 Scale-Up vs 横向 Scale-Out、Clos/Dragonfly/Torus 拓扑与拥塞控制', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-04-data-storage.md',           slug: 'vol2-04-data-storage',           part: 'V2·C4',  short: '大规模存储与 Checkpoint',  title: 'Vol II · 第 4 章：集群数据存储、并行文件系统与 Checkpoint I/O',     subtitle: 'Lustre/对象存储分层、训练数据吞吐喂料与万卡突发 Checkpoint 写放大应对', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-05-collective-communication.md', slug: 'vol2-05-collective-communication', part: 'V2·C5',  short: '集合通信算法与数学',       title: 'Vol II · 第 5 章：集合通信原语与 α-β 性能模型',                    subtitle: 'AllReduce / ReduceScatter / AllGather / All-to-All、Ring vs Tree 与 NCCL', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-06-distributed-training.md',   slug: 'vol2-06-distributed-training',   part: 'V2·C6',  short: '分布式训练 5D 并行',       title: 'Vol II · 第 6 章：分布式训练系统——DP/FSDP、TP、PP、CP 与 EP',       subtitle: 'ZeRO 显存切分、1F1B 流水线气泡推导、序列/上下文并行与 MoE 专家并行', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-07-fault-tolerance.md',        slug: 'vol2-07-fault-tolerance',        part: 'V2·C7',  short: '万卡容错与 Goodput',       title: 'Vol II · 第 7 章：容错、可靠性工程与万卡集群 Goodput 最优化',       subtitle: '集群 MTBF 衰减、Young–Daly 最优 Checkpoint 周期、弹性重配置与静默数据损坏', group: 'Volume II · 基础设施底座（1–8）' },
  { file: 'vol2-08-fleet-orchestration.md',    slug: 'vol2-08-fleet-orchestration',    part: 'V2·C8',  short: '机群编排与作业调度',       title: 'Vol II · 第 8 章：机群编排、拓扑感知调度与多租户集群管理',          subtitle: 'Gang Scheduling、Slurm/Kubernetes 对比、碎片化损耗与抢占/配额机制', group: 'Volume II · 基础设施底座（1–8）' },

  { file: 'vol2-09-performance-engineering.md',  slug: 'vol2-09-performance-engineering',  part: 'V2·C9',  short: '机群性能工程与 MFU',       title: 'Vol II · 第 9 章：机群性能工程、MFU 分解与通信计算重叠',            subtitle: '系统级 Profiler 归因、Straggler 定位、通信隐藏与端到端集群效率压榨', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-10-inference.md',              slug: 'vol2-10-inference',              part: 'V2·C10', short: '大规模 LLM 推理架构',      title: 'Vol II · 第 10 章：大规模模型推理——PagedAttention、PD 分离与投机解码', subtitle: 'Prefill/Decode 物理特征差异、TTFT/TPOT SLA、Continuous Batching 与路由', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-11-edge-intelligence.md',      slug: 'vol2-11-edge-intelligence',      part: 'V2·C11', short: '边缘智能与端云协同',       title: 'Vol II · 第 11 章：边缘智能、端侧约束与云边协同推理',               subtitle: '功耗/热包络、NPU 异构部署、级联推理（Cascade）与联邦/端侧自适应', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-12-ops-scale.md',              slug: 'vol2-12-ops-scale',              part: 'V2·C12', short: '规模化 ML 运维与成本',     title: 'Vol II · 第 12 章：规模化 ML 运维、可观测性与 FinOps 经济学',       subtitle: '万卡级遥测与告警、灰度回滚、容量规划、TCO 建模与 Token 单位经济学', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-13-security-privacy.md',       slug: 'vol2-13-security-privacy',       part: 'V2·C13', short: '安全与隐私保护系统',       title: 'Vol II · 第 13 章：大规模 AI 系统的安全与隐私架构',                 subtitle: '模型窃取与数据投毒防御、差分隐私（DP-SGD）、机密计算（TEE）与供应链安全', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-14-robust-ai.md',              slug: 'vol2-14-robust-ai',              part: 'V2·C14', short: '鲁棒 AI 与抗分布偏移',     title: 'Vol II · 第 14 章：鲁棒 AI 系统——对抗防御、OOD 检测与不确定性量化', subtitle: '对抗样本、分布偏移监测、校准与高可靠场景下的降级兜底机制', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-15-sustainable-ai.md',         slug: 'vol2-15-sustainable-ai',         part: 'V2·C15', short: '可持续 AI 与碳足迹',       title: 'Vol II · 第 15 章：可持续 AI——能耗、液冷 PUE、水耗与全生命周期碳账', subtitle: '运营碳 vs 隐含碳（Embodied Carbon）、碳感知调度与硬件生命周期优化', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-16-responsible-ai.md',         slug: 'vol2-16-responsible-ai',         part: 'V2·C16', short: '规模化负责任 AI 治理',     title: 'Vol II · 第 16 章：规模化负责任 AI——对齐、安全护栏与系统级治理',    subtitle: '红队测试、内容安全护栏、审计追踪、模型卡与前沿系统风险管控框架', group: 'Volume II · 规模推理与治理（9–17）' },
  { file: 'vol2-17-conclusion.md',             slug: 'vol2-17-conclusion',             part: 'V2·C17', short: 'Vol II 总结与系统展望',    title: 'Vol II · 第 17 章：规模化 ML 系统总结与未来演进',                   subtitle: 'C³ 框架全书闭环、AI Infra 系统工程师能力图谱与下一代架构展望', group: 'Volume II · 规模推理与治理（9–17）' }
];

const UPSTREAM_URL = 'https://mlsysbook.ai/';
const UPSTREAM_REPO = 'https://github.com/harvard-edge/cs249r_book';
const REPO_URL = 'https://github.com/Seanium/harvard-mlsysbook-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[([^\]]*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '完整译文版'} · Harvard MLSysBook</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">Harvard MLSysBook<span>${isGuide ? '交互精学版' : '完整译文版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">完整译文版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">原著官网 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '完整译文版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原著：<a href="${UPSTREAM_REPO}" target="_blank" rel="noopener">Harvard CS249r · Prof. Vijay Janapa Reddi ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至完整译文版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一章 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一章 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
