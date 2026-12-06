// Bespoke Interactive Labs for Harvard CS249r / MLSysBook (CN Guide)
(function () {
  const REGISTRY = {
    'mlsys-roadmap'(el) {
      const VOLS = [
        { k: 'all', t: '全部 33 章' },
        { k: 'v1a', t: 'Vol I 基础（C1–C8）' },
        { k: 'v1b', t: 'Vol I 优化部署（C9–C16）' },
        { k: 'v2a', t: 'Vol II 集群底座（C1–C8）' },
        { k: 'v2b', t: 'Vol II 推理治理（C9–C17）' }
      ];
      const ITEMS = [
        { g: 'v1a', u: 'vol1-01-introduction/', n: 'V1·C1 引言与铁律', d: 'Iron Law、Bitter Lesson 与三维效率' },
        { g: 'v1a', u: 'vol1-02-system-paradigms/', n: 'V1·C2 系统范式', d: '工作负载光谱与软硬协同栈' },
        { g: 'v1a', u: 'vol1-03-ml-lifecycle/', n: 'V1·C3 ML 生命周期', d: '端到端闭环与隐式耦合' },
        { g: 'v1a', u: 'vol1-04-data-engineering/', n: 'V1·C4 数据工程', d: '高吞吐输入流水线与特征存储' },
        { g: 'v1a', u: 'vol1-05-nn-computation/', n: 'V1·C5 神经网络计算', d: 'GEMM、算术强度与 Roofline' },
        { g: 'v1a', u: 'vol1-06-nn-architectures/', n: 'V1·C6 网络架构剖析', d: 'CNN/Transformer 访存与 KV Cache' },
        { g: 'v1a', u: 'vol1-07-frameworks/', n: 'V1·C7 框架与编译栈', d: 'Autograd、算子融合与图编译' },
        { g: 'v1a', u: 'vol1-08-training/', n: 'V1·C8 模型训练机制', d: '优化器显存、混合精度与重计算' },
        { g: 'v1b', u: 'vol1-09-data-selection/', n: 'V1·C9 数据筛选', d: '去重过滤与核心集 Scaling' },
        { g: 'v1b', u: 'vol1-10-model-compression/', n: 'V1·C10 模型压缩', d: '量化、稀疏剪枝与知识蒸馏' },
        { g: 'v1b', u: 'vol1-11-hw-acceleration/', n: 'V1·C11 硬件加速', d: 'GPU Tensor Core 与 TPU 脉动阵列' },
        { g: 'v1b', u: 'vol1-12-benchmarking/', n: 'V1·C12 基准测试', d: 'MLPerf、P99 延迟与性能归因' },
        { g: 'v1b', u: 'vol1-13-model-serving/', n: 'V1·C13 模型服务', d: '动态批处理与在线延迟 SLA' },
        { g: 'v1b', u: 'vol1-14-ml-ops/', n: 'V1·C14 MLOps', d: 'CI/CD/CT、漂移检测与治理' },
        { g: 'v1b', u: 'vol1-15-responsible-engr/', n: 'V1·C15 负责任工程', d: '公平性、隐私与安全合规设计' },
        { g: 'v1b', u: 'vol1-16-conclusion/', n: 'V1·C16 Vol I 总结', d: '单机系统原则闭环与演进' },
        { g: 'v2a', u: 'vol2-01-introduction/', n: 'V2·C1 规模化导论', d: 'C³（计算/通信/协调）三重约束' },
        { g: 'v2a', u: 'vol2-02-compute-infrastructure/', n: 'V2·C2 计算基础设施', d: '内存/功耗/通信/可靠性四堵墙' },
        { g: 'v2a', u: 'vol2-03-network-fabrics/', n: 'V2·C3 网络织物', d: 'NVLink、InfiniBand 与 Fat-Tree' },
        { g: 'v2a', u: 'vol2-04-data-storage/', n: 'V2·C4 集群存储', d: '并行 FS 与万卡 Checkpoint I/O' },
        { g: 'v2a', u: 'vol2-05-collective-communication/', n: 'V2·C5 集合通信', d: 'α-β 模型、Ring/Tree AllReduce' },
        { g: 'v2a', u: 'vol2-06-distributed-training/', n: 'V2·C6 分布式训练', d: 'FSDP、TP、PP、CP 与 MoE EP' },
        { g: 'v2a', u: 'vol2-07-fault-tolerance/', n: 'V2·C7 容错与 Goodput', d: '万卡 MTBF 与 Young-Daly 周期' },
        { g: 'v2a', u: 'vol2-08-fleet-orchestration/', n: 'V2·C8 机群编排', d: 'Gang Scheduling 与拓扑感知调度' },
        { g: 'v2b', u: 'vol2-09-performance-engineering/', n: 'V2·C9 性能工程', d: 'MFU 分解、Straggler 与重叠优化' },
        { g: 'v2b', u: 'vol2-10-inference/', n: 'V2·C10 大规模推理', d: 'PagedAttention、PD 分离与投机解码' },
        { g: 'v2b', u: 'vol2-11-edge-intelligence/', n: 'V2·C11 边缘智能', d: '端侧热功耗包络与云边级联' },
        { g: 'v2b', u: 'vol2-12-ops-scale/', n: 'V2·C12 规模化运维', d: '可观测性、容量规划与 Token 经济' },
        { g: 'v2b', u: 'vol2-13-security-privacy/', n: 'V2·C13 安全与隐私', d: 'DP-SGD、机密计算与供应链安全' },
        { g: 'v2b', u: 'vol2-14-robust-ai/', n: 'V2·C14 鲁棒 AI', d: '对抗防御、OOD 检测与不确定性' },
        { g: 'v2b', u: 'vol2-15-sustainable-ai/', n: 'V2·C15 可持续 AI', d: '液冷 PUE、运营碳与隐含碳账本' },
        { g: 'v2b', u: 'vol2-16-responsible-ai/', n: 'V2·C16 负责任 AI', d: '对齐护栏、红队评测与审计治理' },
        { g: 'v2b', u: 'vol2-17-conclusion/', n: 'V2·C17 Vol II 总结', d: '全栈 AI Infra 工程师能力闭环' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? ITEMS : ITEMS.filter(x => x.g === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互阅读地图 · Harvard CS249r / MLSysBook Vol I + Vol II（33 章全景）</div>
            <div class="w-btn-group">${VOLS.map(v => `<button type="button" class="w-btn ${v.k===cur?'active':''}" data-k="${v.k}">${v.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:0.5rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.62rem 0.72rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.82rem;color:var(--primary);margin-bottom:0.15rem;">${m.n} →</div><div style="font-size:0.74rem;color:var(--text-muted);line-height:1.45;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'mlsys-iron-law'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · ML Systems Iron Law 与 Roofline 瓶颈判别</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>单步浮点运算量 O (GFLOP)</span><span class="w-val" data-vo>1000</span></span><input type="range" min="10" max="5000" step="10" value="1000" data-o /></label>
          <label class="w-field"><span class="w-field-row"><span>数据搬运量 D (GB)</span><span class="w-val" data-vd>10</span></span><input type="range" min="1" max="200" step="1" value="10" data-d /></label>
          <label class="w-field"><span class="w-field-row"><span>峰值算力 R_peak (TFLOP/s)</span><span class="w-val" data-vr>989</span></span><input type="range" min="100" max="2500" step="10" value="989" data-r /></label>
          <label class="w-field"><span class="w-field-row"><span>显存带宽 B (TB/s)</span><span class="w-val" data-vb>3.35</span></span><input type="range" min="0.5" max="8.0" step="0.05" value="3.35" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const oEl = el.querySelector('[data-o]'), dEl = el.querySelector('[data-d]'), rEl = el.querySelector('[data-r]'), bEl = el.querySelector('[data-b]');
      const vo = el.querySelector('[data-vo]'), vd = el.querySelector('[data-vd]'), vr = el.querySelector('[data-vr]'), vb = el.querySelector('[data-vb]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const O = +oEl.value, D = +dEl.value, R = +rEl.value, B = +bEl.value;
        vo.textContent = `${O} GF`; vd.textContent = `${D} GB`; vr.textContent = `${R} TF/s`; vb.textContent = `${B.toFixed(2)} TB/s`;
        const ai = O / D; // FLOP/Byte
        const ridge = R / B;
        const tComp = O / R; // ms (GF / (TF/s) = ms)
        const tMem = D / B; // ms (GB / (TB/s) = ms)
        const tTotal = Math.max(tComp, tMem);
        const effUtil = Math.min(1, ai / ridge) * 100;
        badge.textContent = ai >= ridge ? 'Compute-Bound（算力受限）' : 'Memory-Bound（带宽受限）';
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">算术强度 I = O/D</div><div class="w-kpi-val" style="color:var(--primary)">${ai.toFixed(1)} FLOP/B</div></div>
          <div class="w-kpi"><div class="w-kpi-label">硬件拐点 R_peak/B</div><div class="w-kpi-val">${ridge.toFixed(1)} FLOP/B</div></div>
          <div class="w-kpi"><div class="w-kpi-label">执行时间下界 max(t_c, t_m)</div><div class="w-kpi-val">${tTotal.toFixed(2)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">理论算力利用率上限</div><div class="w-kpi-val">${effUtil.toFixed(1)}%</div></div>
        `;
      }
      [oEl, dEl, rEl, bEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'mlsys-fleet-mtbf'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟器 · 万卡集群 MTBF 衰减与 Young–Daly 最优 Checkpoint 周期</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>集群 GPU 规模 N</span><span class="w-val" data-vn>16384</span></span><input type="range" min="256" max="65536" step="256" value="16384" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>单卡 MTTF (小时)</span><span class="w-val" data-vm>50000</span></span><input type="range" min="10000" max="100000" step="5000" value="50000" data-m /></label>
          <label class="w-field"><span class="w-field-row"><span>单次 Checkpoint 开销 δ (分钟)</span><span class="w-val" data-vd>3</span></span><input type="range" min="0.5" max="15" step="0.5" value="3" data-d /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), mEl = el.querySelector('[data-m]'), dEl = el.querySelector('[data-d]');
      const vn = el.querySelector('[data-vn]'), vm = el.querySelector('[data-vm]'), vd = el.querySelector('[data-vd]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, mttf = +mEl.value, deltaMin = +dEl.value;
        vn.textContent = N.toLocaleString(); vm.textContent = `${mttf.toLocaleString()} h`; vd.textContent = `${deltaMin.toFixed(1)} min`;
        const fleetMtbfH = mttf / N;
        const fleetMtbfMin = fleetMtbfH * 60;
        const optIntervalMin = Math.sqrt(2 * deltaMin * fleetMtbfMin);
        const goodput = Math.max(0, 1 - Math.sqrt((2 * deltaMin) / fleetMtbfMin)) * 100;
        badge.textContent = `集群 MTBF ${fleetMtbfH.toFixed(2)} 小时 · 理论 Goodput ${goodput.toFixed(1)}%`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">集群平均无故障时间</div><div class="w-kpi-val">${fleetMtbfH.toFixed(2)} 小时</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Young-Daly 最优周期</div><div class="w-kpi-val" style="color:var(--primary)">${optIntervalMin.toFixed(1)} 分钟</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每日预期故障次数</div><div class="w-kpi-val">${(24 / fleetMtbfH).toFixed(1)} 次/天</div></div>
          <div class="w-kpi"><div class="w-kpi-label">稳态有效 Goodput</div><div class="w-kpi-val">${goodput.toFixed(1)}%</div></div>
        `;
      }
      [nEl, mEl, dEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
