/* AutoResearch Loop Studio — Interactive Real-Time Visualization Frontend */

const PHASES = [
  { id: 'RESEARCH', cn: '独立调研', num: '01' },
  { id: 'DIAGNOSE', cn: '发现问题', num: '02' },
  { id: 'HYPOTHESIZE', cn: '改进方案', num: '03' },
  { id: 'EXPERIMENT', cn: '独立实验', num: '04' },
  { id: 'EVALUATE', cn: '客观测评', num: '05' },
  { id: 'ANALYZE', cn: '分析沉淀', num: '06' },
  { id: 'NEXT_LOOP', cn: '继续调研', num: '07' },
];

const appState = {
  templates: [],
  runs: [],
  activeRunId: null,
  runData: null, // { state, faults, memoryMd, resultsTsv, paths }
  runGit: null,
  runAgents: null, // { multiAgent, messages }
  projectGit: null,
  logs: [],
  selectedIter: null,
  iterCache: new Map(),
  sse: null,
  activeTab: 'agents',
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str = '') {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtNum(v, digits = 5) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(digits);
}

function statusPillClass(status) {
  if (status === 'KEEP' || status === 'COMPLETED') return 'pill-keep';
  if (status === 'DISCARD' || status === 'PAUSED' || status === 'STOPPED') return 'pill-discard';
  if (status === 'CRASH' || status === 'FAILED') return 'pill-crash';
  return 'pill-info';
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  const text = await res.text();
  let data = {};
  if (text.trim()) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(`接口返回非 JSON 响应 (${res.status}): ${text.slice(0, 120)}`);
    }
  }
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// ============================================================================
// Initialization & Templates
// ============================================================================

async function init() {
  bindEvents();
  await loadProjectGit();
  await loadTemplates();
  await loadRuns();
  if (appState.runs.length > 0) {
    await selectRun(appState.runs[0].runId);
  }
}

async function loadTemplates() {
  const { templates } = await api('/api/templates');
  appState.templates = templates;
  const box = $('templateQuickList');
  box.innerHTML = templates
    .map(
      (t) => `
    <div class="tpl-card" data-tpl="${t.id}">
      <div class="tpl-title">${escapeHtml(t.name)}</div>
      <div class="tpl-meta">
        <span>指标: ${escapeHtml(t.metricName)} (${t.direction === 'minimize' ? '↓越小越好' : '↑越大越好'})</span>
        <span>${t.defaultMaxIterations} 轮</span>
      </div>
    </div>`,
    )
    .join('');

  box.querySelectorAll('.tpl-card').forEach((el) => {
    el.addEventListener('click', () => quickLaunch(el.dataset.tpl));
  });
}

async function quickLaunch(templateId) {
  const tpl = appState.templates.find((t) => t.id === templateId);
  const res = await api('/api/runs', {
    method: 'POST',
    body: JSON.stringify({
      templateId,
      title: tpl?.name || templateId,
      maxIterations: tpl?.defaultMaxIterations || 6,
      enableOnlineResearch: true,
      autoStart: true,
    }),
  });
  await loadRuns();
  await selectRun(res.runId);
}
window.__quickLaunch = quickLaunch;

async function loadRuns() {
  const { runs } = await api('/api/runs');
  appState.runs = runs;
  renderRunsList();
}

function renderRunsList() {
  const list = $('runsList');
  if (!appState.runs.length) {
    list.innerHTML = '<div class="empty-hint">暂无运行记录，点击上方模板立即开始闭环研究。</div>';
    return;
  }
  list.innerHTML = appState.runs
    .map((r) => {
      const active = r.runId === appState.activeRunId ? 'active' : '';
      const bestText = r.bestMetric !== null && r.bestMetric !== undefined ? fmtNum(r.bestMetric, 4) : '—';
      return `
      <div class="run-item ${active}" data-run-id="${r.runId}">
        <div class="run-item-top">
          <div class="run-item-title" title="${escapeHtml(r.title)}">${escapeHtml(r.title)}</div>
          <span class="pill ${statusPillClass(r.status)}">${r.status}</span>
        </div>
        <div class="run-item-sub">
          <span>${escapeHtml(r.metricName)}: ${bestText}</span>
          <span>iter ${r.currentIteration}/${r.maxIterations}${r.faultCount ? ` · ⚠${r.faultCount}` : ''}</span>
        </div>
      </div>`;
    })
    .join('');

  list.querySelectorAll('.run-item').forEach((el) => {
    el.addEventListener('click', () => selectRun(el.dataset.runId));
  });
}

// ============================================================================
// Selecting & Streaming a Run
// ============================================================================

async function selectRun(runId) {
  appState.activeRunId = runId;
  appState.iterCache.clear();
  appState.selectedIter = null;
  appState.runAgents = null;
  appState.runGit = null;
  $('gitShowRef').textContent = '点击左侧任意 Commit 或归档 Ref';
  $('gitShowStat').textContent = '';
  $('gitShowPatch').textContent = '选择左侧的提交记录查看完整的 git diff 变更内容。';
  $('welcomePane').classList.add('hidden');
  $('dashboardPane').classList.remove('hidden');

  if (appState.sse) {
    appState.sse.close();
    appState.sse = null;
  }

  await refreshActiveRunData();
  await refreshRunAgents();
  await refreshRunGit();
  await refreshLogs();
  connectSse(runId);
  renderRunsList();
}

async function refreshActiveRunData() {
  if (!appState.activeRunId) return;
  const data = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}`);
  appState.runData = data;
  renderDashboard();
}

async function refreshLogs() {
  if (!appState.activeRunId) return;
  const params = new URLSearchParams();
  if ($('logLevelFilter').value) params.set('level', $('logLevelFilter').value);
  if ($('logPhaseFilter').value !== 'ALL') params.set('phase', $('logPhaseFilter').value);
  if ($('logAgentFilter').value !== 'ALL') params.set('agentId', $('logAgentFilter').value);
  if ($('logIterFilter').value !== 'ALL') params.set('iteration', $('logIterFilter').value);
  if ($('logSearchInput').value.trim()) params.set('search', $('logSearchInput').value.trim());
  if ($('logOnlyFaults').checked) params.set('onlyFaults', 'true');
  params.set('limit', '600');

  const res = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/logs?${params.toString()}`);
  appState.logs = res.entries;
  $('tabLogBadge').textContent = res.total;
  renderLogs();
}

function connectSse(runId) {
  const badge = $('sseStatus');
  badge.className = 'pill pill-info';
  badge.textContent = '● 实时连接中...';

  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  appState.sse = es;

  es.onopen = () => {
    badge.className = 'pill pill-keep';
    badge.textContent = '● SSE 实时同步';
  };

  es.addEventListener('state', async (ev) => {
    const state = JSON.parse(ev.data);
    const prevIter = appState.runData?.state?.currentIteration;
    const prevStatus = appState.runData?.state?.status;
    const prevDoneLen = appState.runData?.state?.iterations?.length || 0;
    const nextDoneLen = state.iterations?.length || 0;

    if (appState.runData) {
      appState.runData.state = { ...appState.runData.state, ...state, live: true };
      renderDashboard();
    }

    // Only hit full REST endpoints when an iteration finishes, starts, or run status transitions (prevents 150+ redundant requests)
    if (prevIter !== state.currentIteration || prevStatus !== state.status || prevDoneLen !== nextDoneLen) {
      await refreshActiveRunData();
      await refreshRunAgents();
      await refreshRunGit();
      await loadRuns();
    }
  });

  es.addEventListener('agents', (ev) => {
    const snap = JSON.parse(ev.data);
    if (!appState.runAgents) appState.runAgents = { multiAgent: snap, messages: [] };
    else appState.runAgents.multiAgent = snap;
    renderMultiAgent();
  });

  es.addEventListener('agent_message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (!appState.runAgents) appState.runAgents = { multiAgent: null, messages: [] };
    if (!appState.runAgents.messages.some((m) => m.id === msg.id)) {
      appState.runAgents.messages.push(msg);
      if (appState.runAgents.messages.length > 400) appState.runAgents.messages.shift();
    }
    renderAgentBus();
  });

  es.addEventListener('log', (ev) => {
    const entry = JSON.parse(ev.data);
    if (!appState.logs.some((x) => x.id === entry.id)) {
      appState.logs.push(entry);
      if (appState.logs.length > 800) appState.logs.shift();
    }
    $('tabLogBadge').textContent = Math.max(Number($('tabLogBadge').textContent || 0), entry.seq);
    if (entry.fault && appState.runData) {
      refreshActiveRunData();
    }
    if (matchesCurrentLogFilter(entry)) {
      renderLogs(true);
    }
  });

  es.onerror = () => {
    badge.className = 'pill pill-discard';
    badge.textContent = '● 重连中...';
  };
}

function matchesCurrentLogFilter(e) {
  const phase = $('logPhaseFilter').value;
  if (phase !== 'ALL' && e.phase !== phase) return false;
  const agentId = $('logAgentFilter').value;
  if (agentId !== 'ALL' && e.agentId !== agentId) return false;
  const iter = $('logIterFilter').value;
  if (iter !== 'ALL' && String(e.iteration) !== iter) return false;
  if ($('logOnlyFaults').checked && !e.fault && !['WARN', 'ERROR', 'CRITICAL'].includes(e.level)) return false;
  const q = $('logSearchInput').value.trim().toLowerCase();
  if (q && !JSON.stringify(e).toLowerCase().includes(q)) return false;
  return true;
}

// ============================================================================
// Dashboard Rendering
// ============================================================================

function renderDashboard() {
  const { state, faults, memoryMd, resultsTsv, paths } = appState.runData;

  // Controls state
  const isLive = Boolean(state.live);
  const isRunning = state.status === 'RUNNING';
  const canStart = isLive && ['IDLE', 'PAUSED'].includes(state.status);
  $('btnResume').disabled = !canStart;
  $('btnStep').disabled = !canStart;
  $('btnPause').disabled = !(isLive && isRunning);
  $('btnStop').disabled = !(isLive && ['RUNNING', 'PAUSED'].includes(state.status));

  // Header
  $('runTitle').textContent = state.title;
  const badge = $('runStatusBadge');
  badge.className = `pill ${statusPillClass(state.status)}`;
  badge.textContent = state.status;
  $('runIdBadge').textContent = state.runId;
  $('runGitBadge').textContent = state.gitEnabled
    ? `🔀 ${state.gitBranch || 'git'} @ ${state.gitHeadSha || state.bestSnapshotHash || '-'}`
    : `snapshot @ ${state.bestSnapshotHash || '-'}`;
  $('runProviderBadge').textContent = `${state.provider} / ${state.model}`;
  $('runPathsBar').innerHTML = `日志: ${escapeHtml(paths?.traceLog || '')}`;

  document.querySelectorAll('.metric-name-label').forEach((el) => (el.textContent = state.metricName));

  // KPIs
  $('kpiIter').textContent = `${state.currentIteration} / ${state.maxIterations}`;
  $('kpiStopReason').textContent = state.stopReason || `当前阶段: ${state.currentPhase}`;
  $('kpiBaseline').textContent = fmtNum(state.baselineMetric, 5);
  $('kpiDirection').textContent = state.direction === 'minimize' ? '↓ 越小越好 (minimize)' : '↑ 越大越好 (maximize)';
  $('kpiBest').textContent = fmtNum(state.bestMetric, 5);

  if (state.baselineMetric !== null && state.bestMetric !== null && state.baselineMetric !== 0) {
    const rawDelta = state.bestMetric - state.baselineMetric;
    const improvedPct =
      state.direction === 'minimize'
        ? ((state.baselineMetric - state.bestMetric) / Math.abs(state.baselineMetric)) * 100
        : ((state.bestMetric - state.baselineMetric) / Math.abs(state.baselineMetric)) * 100;
    $('kpiImprovement').textContent = `较基线优化 ${improvedPct >= 0 ? '+' : ''}${improvedPct.toFixed(2)}% (Δ=${rawDelta >= 0 ? '+' : ''}${rawDelta.toFixed(5)} · Iter #${state.bestIteration})`;
  } else {
    $('kpiImprovement').textContent = '等待评测数据';
  }

  const iters = state.iterations || [];
  const keepCnt = iters.filter((x) => x.status === 'KEEP').length;
  const discCnt = iters.filter((x) => x.status === 'DISCARD').length;
  const crashCnt = iters.filter((x) => x.status === 'CRASH').length;
  const repairCnt = iters.filter((x) => x.autoRepaired).length;
  $('kpiRatchet').textContent = `${keepCnt} / ${discCnt} / ${crashCnt}`;
  $('btnDeleteRun').disabled = isLive && isRunning;
  if (repairCnt > 0) {
    $('kpiRatchet').title = `其中 ${repairCnt} 轮经过风控前置拦截与自动自愈修复`;
  }
  $('kpiFaults').textContent = faults.length;
  $('tabFaultBadge').textContent = faults.length;

  renderLoopPipeline(state);
  renderMetricChart(state);
  renderFaults(faults);
  renderIterSelector(state);
  renderLogIterOptions(state);
  renderMemoryAndTsv(memoryMd, resultsTsv);
}

function renderLoopPipeline(state) {
  $('activePhaseBadge').textContent = state.currentPhase || 'INIT';
  const activeIdx = PHASES.findIndex((p) => p.id === state.currentPhase);
  const timings = state.phaseTimings || {};

  $('loopPipeline').innerHTML = PHASES.map((p, idx) => {
    let cls = 'phase-node';
    if (state.status === 'COMPLETED' || (activeIdx !== -1 && idx < activeIdx)) cls += ' done';
    if (p.id === state.currentPhase && state.status === 'RUNNING') cls += ' active';
    const ms = timings[p.id] !== undefined ? `${timings[p.id]}ms` : '—';
    return `
      <div class="${cls}">
        <div class="phase-num">${p.num}</div>
        <div class="phase-cn">${p.cn}</div>
        <div class="phase-en">${p.id}</div>
        <div class="phase-ms">${ms}</div>
      </div>`;
  }).join('');
}

function renderMetricChart(state) {
  const container = $('metricChartContainer');
  const iters = state.iterations || [];
  const points = [];

  if (state.baselineMetric !== null && state.baselineMetric !== undefined) {
    points.push({
      iter: 0,
      metric: state.baselineMetric,
      bestAfter: state.baselineMetric,
      status: 'BASELINE',
      title: 'Initial Baseline',
    });
  }
  for (const it of iters) {
    points.push({
      iter: it.iteration,
      metric: it.primaryMetric,
      bestAfter: it.bestAfter,
      status: it.status,
      title: it.hypothesisTitle,
    });
  }

  if (points.length === 0) {
    container.innerHTML = '<div class="empty-hint">等待基线评测完成以绘制指标轨迹...</div>';
    return;
  }

  const W = 680;
  const H = 205;
  const pad = { top: 20, right: 24, bottom: 30, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const validVals = points.flatMap((p) => [p.metric, p.bestAfter]).filter((v) => typeof v === 'number' && Number.isFinite(v));
  let minY = Math.min(...validVals);
  let maxY = Math.max(...validVals);
  if (minY === maxY) {
    minY -= 1;
    maxY += 1;
  } else {
    const margin = (maxY - minY) * 0.14;
    minY -= margin;
    maxY += margin;
  }

  const maxIter = Math.max(1, state.maxIterations || points.length - 1, points[points.length - 1].iter);
  const xScale = (iter) => pad.left + (iter / maxIter) * plotW;
  const yScale = (val) => pad.top + (1 - (val - minY) / (maxY - minY)) * plotH;

  // Grid lines
  let gridSvg = '';
  for (let i = 0; i <= 4; i++) {
    const val = minY + ((maxY - minY) * i) / 4;
    const y = yScale(val);
    gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,3" />`;
    gridSvg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">${val.toFixed(3)}</text>`;
  }

  // Baseline dashed line
  const baseY = yScale(state.baselineMetric);
  const baseLine = `<line x1="${pad.left}" y1="${baseY}" x2="${W - pad.right}" y2="${baseY}" stroke="var(--text-muted)" stroke-dasharray="5,4" stroke-width="1.2" opacity="0.7" />`;

  // Champion Ratchet step path
  const ratchetPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.iter).toFixed(1)} ${yScale(p.bestAfter).toFixed(1)}`)
    .join(' ');

  // Dots / Crash markers
  const markers = points
    .map((p) => {
      const cx = xScale(p.iter);
      const isCrash = p.status === 'CRASH' || p.metric === null;
      const cy = isCrash ? yScale(p.bestAfter) : yScale(p.metric);
      const color =
        p.status === 'KEEP'
          ? 'var(--keep)'
          : p.status === 'DISCARD'
            ? 'var(--discard)'
            : p.status === 'CRASH'
              ? 'var(--crash)'
              : 'var(--accent)';
      const tip = `Iter #${p.iter} [${p.status}] ${p.title} (${state.metricName}=${isCrash ? 'CRASH' : fmtNum(p.metric, 5)})`;

      if (isCrash) {
        return `<g class="chart-pt" data-iter="${p.iter}" style="cursor:pointer">
          <title>${escapeHtml(tip)}</title>
          <circle cx="${cx}" cy="${cy}" r="9" fill="var(--crash-soft)" stroke="var(--crash)" stroke-width="1.5" />
          <text x="${cx}" y="${cy + 3.5}" text-anchor="middle" fill="var(--crash)" font-size="11" font-weight="800">✕</text>
        </g>`;
      }
      return `<g class="chart-pt" data-iter="${p.iter}" style="cursor:pointer">
        <title>${escapeHtml(tip)}</title>
        <circle cx="${cx}" cy="${cy}" r="${p.status === 'KEEP' ? 6 : 5}" fill="${color}" stroke="var(--bg-card)" stroke-width="2" />
      </g>`;
    })
    .join('');

  // X-axis labels
  let xLabels = '';
  for (let i = 0; i <= maxIter; i++) {
    const x = xScale(i);
    xLabels += `<text x="${x}" y="${H - 8}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">#${i}</text>`;
  }

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      ${gridSvg}
      ${baseLine}
      <path d="${ratchetPath}" fill="none" stroke="var(--keep)" stroke-width="2.4" />
      ${markers}
      ${xLabels}
    </svg>`;

  container.querySelectorAll('.chart-pt').forEach((pt) => {
    pt.addEventListener('click', () => {
      const iterNum = Number(pt.dataset.iter);
      switchTab('inspector');
      loadIterationDetail(iterNum);
    });
  });
}

// ============================================================================
// Tab 1: Fault Root-Cause Locator
// ============================================================================

function renderFaults(faults) {
  const wrap = $('faultsList');
  if (!faults || faults.length === 0) {
    wrap.innerHTML = '<div class="empty-hint">✅ 当前运行尚未记录故障或性能退化告警。</div>';
    return;
  }

  wrap.innerHTML = faults
    .map((f) => {
      const isWarn = f.severity === 'WARN' || f.level === 'WARN';
      const locText = f.location?.file
        ? `${f.location.file}${f.location.line ? `:${f.location.line}` : ''}`
        : f.location?.command || 'N/A';

      return `
      <div class="fault-card ${isWarn ? 'warn' : ''}">
        <div class="fault-head">
          <div class="fault-title">
            <span class="pill ${isWarn ? 'pill-discard' : 'pill-crash'}">${escapeHtml(f.category)}</span>
            <span class="mono-tag">${escapeHtml(f.faultCode)}</span>
            <span>Iter #${f.iteration} · ${escapeHtml(f.phase)}</span>
            ${f.responsibleAgent ? `<span class="mono-tag">归因智能体: ${escapeHtml(f.responsibleAgent)}</span>` : ''}
            ${f.criticVerdict ? `<span class="pill ${f.criticVerdict === 'CAUTION' ? 'pill-discard' : 'pill-info'}">风控官预审: ${escapeHtml(f.criticVerdict)}</span>` : ''}
          </div>
          <div style="display:flex;gap:6px;">
            <button class="btn btn-sm" onclick="window.__jumpToLog('${escapeHtml(f.eventId)}')">📜 定位日志 (${escapeHtml(f.eventId)})</button>
            <button class="btn btn-sm" onclick="window.__jumpToIter(${f.iteration})">🔬 查看 Diff 与现场</button>
          </div>
        </div>
        <div style="font-weight:600;margin-bottom:4px;">${escapeHtml(f.summary)}</div>
        <div class="fault-grid">
          <div class="fault-block">
            <b>根因分析 (Root Cause)</b>
            <div>${escapeHtml(f.rootCause || '—')}</div>
          </div>
          <div class="fault-block">
            <b>修复建议 (Suggested Fix)</b>
            <div>${escapeHtml(f.suggestedFix || '—')}</div>
          </div>
          <div class="fault-block">
            <b>精确定位 (Location)</b>
            <div class="mono">${escapeHtml(locText)}</div>
          </div>
          <div class="fault-block">
            <b>现场证据 (Evidence)</b>
            <pre class="code-box" style="max-height:110px;">${escapeHtml(f.evidence || '—')}</pre>
          </div>
        </div>
        ${f.diffHunk ? `<pre class="code-box">${formatDiffHtml(f.diffHunk)}</pre>` : ''}
      </div>`;
    })
    .join('');
}

window.__jumpToLog = async (eventId) => {
  switchTab('logs');
  $('logLevelFilter').value = '';
  $('logPhaseFilter').value = 'ALL';
  $('logIterFilter').value = 'ALL';
  $('logOnlyFaults').checked = false;
  $('logSearchInput').value = eventId;
  await refreshLogs();
  const row = document.querySelector(`.log-row[data-evt="${eventId}"]`);
  if (row) {
    row.classList.add('flash');
    row.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
};

window.__jumpToIter = (iterNum) => {
  switchTab('inspector');
  loadIterationDetail(iterNum);
};

// ============================================================================
// Tab 2: Iteration Deep Inspector
// ============================================================================

function renderIterSelector(state) {
  const pills = $('iterSelectorPills');
  const iters = state.iterations || [];
  const items = [{ iteration: 0, status: 'BASELINE' }, ...iters];

  if (appState.selectedIter === null && items.length > 0) {
    appState.selectedIter = items[items.length - 1].iteration;
    loadIterationDetail(appState.selectedIter);
  }

  pills.innerHTML = items
    .map((it) => {
      const act = it.iteration === appState.selectedIter ? 'active' : '';
      const shaHint = it.gitCommitSha ? ` · ${it.gitCommitSha.slice(0, 7)}` : '';
      const healHint = it.autoRepaired ? ' 🛠️自愈' : '';
      return `<button class="iter-pill ${act}" data-iter="${it.iteration}">#${it.iteration} ${it.status}${healHint}${shaHint}</button>`;
    })
    .join('');

  pills.querySelectorAll('.iter-pill').forEach((btn) => {
    btn.addEventListener('click', () => loadIterationDetail(Number(btn.dataset.iter)));
  });
}

async function loadIterationDetail(iterNum) {
  appState.selectedIter = iterNum;
  document.querySelectorAll('.iter-pill').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.iter) === iterNum);
  });

  const box = $('inspectorContent');
  box.innerHTML = '<div class="empty-hint">加载迭代详情中...</div>';
  try {
    const { artifacts } = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/iterations/${iterNum}`);
    renderInspectorArtifacts(iterNum, artifacts);
  } catch (err) {
    box.innerHTML = `<div class="empty-hint">暂无 Iter #${iterNum} 产生物 (${escapeHtml(err.message)})</div>`;
  }
}

function formatDiffHtml(diffText = '') {
  return diffText
    .split('\n')
    .map((line) => {
      const esc = escapeHtml(line);
      if (line.startsWith('@@')) return `<span class="diff-line-hunk">${esc}</span>`;
      if (line.startsWith('+') && !line.startsWith('+++')) return `<span class="diff-line-add">${esc}</span>`;
      if (line.startsWith('-') && !line.startsWith('---')) return `<span class="diff-line-del">${esc}</span>`;
      return esc;
    })
    .join('\n');
}

function renderInspectorArtifacts(iterNum, a) {
  const box = $('inspectorContent');
  if (iterNum === 0) {
    box.innerHTML = `
      <div class="inspector-grid">
        <div class="insp-box">
          <h4>基线评测指标 (Baseline Evaluation)</h4>
          <pre class="code-box">${escapeHtml(JSON.stringify(a.evaluation || {}, null, 2))}</pre>
        </div>
        <div class="insp-box">
          <h4>基线控制台输出 (stdout)</h4>
          <pre class="code-box">${escapeHtml(a['experiment_stdout.log'] || '(empty)')}</pre>
        </div>
      </div>`;
    return;
  }

  const refs = (a.research?.references || [])
    .map(
      (r) => `
      <div class="ref-item">
        <span class="mono-tag">${escapeHtml(r.source)}</span>
        <a href="${escapeHtml(r.url)}" target="_blank" rel="noreferrer">${escapeHtml(r.title)}</a>
        <div class="muted" style="margin-top:2px;">${escapeHtml(r.summary || '')}</div>
      </div>`,
    )
    .join('');

  const bottlenecks = (a.diagnosis?.bottlenecks || [])
    .map(
      (b) => `
      <div class="ref-item">
        <span class="pill ${b.severity === 'high' ? 'pill-crash' : 'pill-discard'}">${escapeHtml(b.severity)}</span>
        <strong>${escapeHtml(b.area)}</strong>
        <div>${escapeHtml(b.description)}</div>
        <div class="muted mono" style="font-size:11px;">证据: ${escapeHtml(b.evidence || '')}</div>
      </div>`,
    )
    .join('');

  box.innerHTML = `
    <div class="inspector-grid">
      <div class="insp-box">
        <h4>1. 独立调研 (RESEARCH) — 状态: ${escapeHtml(a.research?.onlineStatus || '—')}</h4>
        <div><strong>调研焦点：</strong>${escapeHtml(a.research?.focus || '—')}</div>
        <div class="muted mono" style="font-size:11px;margin:4px 0 8px;">Query: ${escapeHtml(a.research?.query || '—')}</div>
        ${refs || '<div class="muted">无外部文献</div>'}
      </div>

      <div class="insp-box">
        <h4>2. 问题诊断 (DIAGNOSE)</h4>
        <div style="margin-bottom:8px;">${escapeHtml(a.diagnosis?.summary || '—')}</div>
        ${bottlenecks || '<div class="muted">无瓶颈条目</div>'}
      </div>

      <div class="insp-box">
        <h4>3. 改进假设方案 & 🛡️ 风控审查 (HYPOTHESIZE)</h4>
        <div><strong>${escapeHtml(a.proposal?.title || '—')}</strong> <span class="mono-tag">risk: ${escapeHtml(a.proposal?.riskLevel || '—')}</span></div>
        <p style="margin:6px 0;">${escapeHtml(a.proposal?.rationale || '')}</p>
        <div class="muted">预期收益：${escapeHtml(a.proposal?.expectedImpact || '—')}</div>
        ${
          a.critique
            ? `<div style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--border);font-size:12px;">
                 <span class="pill ${a.critique.verdict === 'APPROVE' ? 'pill-keep' : 'pill-discard'}">风控官: ${escapeHtml(a.critique.verdict)} (${a.critique.riskScore}/10)</span>
                 ${a.critique.autoRepaired ? `<span class="pill pill-info">🛠️ 闭环自愈已修复</span>` : ''}
                 <div style="margin-top:4px;">${escapeHtml(a.critique.summary || '')}</div>
                 ${a.critique.repairNote ? `<div style="margin-top:3px;color:var(--keep);"><strong>自愈修复内容：</strong>${escapeHtml(a.critique.repairNote)}</div>` : ''}
                 <div class="muted" style="margin-top:3px;">主协调官仲裁：${escapeHtml(a.critique.leadDecision || '')}</div>
               </div>`
            : ''
        }
      </div>

      <div class="insp-box">
        <h4>5 & 6. 测评与深度分析 (EVALUATE & ANALYZE)</h4>
        <div style="margin-bottom:6px;">
          <span class="pill ${statusPillClass(a.evaluation?.status)}">${escapeHtml(a.evaluation?.status || '—')}</span>
          <span class="mono-tag">metric: ${fmtNum(a.evaluation?.primaryMetric, 5)}</span>
          <span class="mono-tag">elapsed: ${a.evaluation?.durationMs || 0}ms</span>
        </div>
        <p style="margin:6px 0;">${escapeHtml(a.analysis?.summary || '')}</p>
        <div class="muted"><strong>下一轮方向：</strong>${escapeHtml(a.analysis?.nextResearchFocus || '—')}</div>
      </div>

      <div class="insp-box full">
        <h4>4. 沙箱代码补丁 (patch.diff — ${escapeHtml(a.proposal?.targetFile || '')})</h4>
        <pre class="code-box" style="max-height:340px;">${formatDiffHtml(a['patch.diff'] || '(no diff)')}</pre>
      </div>

      <div class="insp-box">
        <h4>实验标准输出 (experiment_stdout.log)</h4>
        <pre class="code-box">${escapeHtml(a['experiment_stdout.log'] || '(empty)')}</pre>
      </div>

      <div class="insp-box">
        <h4>实验错误输出 (experiment_stderr.log)</h4>
        <pre class="code-box">${escapeHtml(a['experiment_stderr.log'] || '(no stderr)')}</pre>
      </div>
    </div>`;
}

// ============================================================================
// Tab 3: Structured Log Stream
// ============================================================================

function renderLogIterOptions(state) {
  const sel = $('logIterFilter');
  const cur = sel.value;
  let opts = '<option value="ALL">全部轮次</option><option value="0">Iter #0 (基线)</option>';
  for (let i = 1; i <= (state.currentIteration || 0); i++) {
    opts += `<option value="${i}">Iter #${i}</option>`;
  }
  sel.innerHTML = opts;
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
}

function renderLogs(scrollBottom = false) {
  const wrap = $('logTableWrap');
  if (!appState.logs.length) {
    wrap.innerHTML = '<div class="empty-hint">暂无匹配条件的日志记录。</div>';
    return;
  }

  wrap.innerHTML = appState.logs
    .map((e) => {
      const hasPayload = Boolean(e.data || e.fault || e.location);
      const timeShort = (e.ts || '').slice(11, 23);
      return `
      <div class="log-row lvl-${e.level}" data-evt="${e.id}">
        <span class="muted">${timeShort}</span>
        <span class="log-lvl ${e.level}">${e.level}</span>
        <span class="muted">iter=${e.iteration}</span>
        <span class="muted">${e.phase}</span>
        <div>
          <div class="log-msg-main">${e.agentId ? `<span class="mono-tag" style="margin-right:4px;">${escapeHtml(e.agentId)}</span>` : ''}[${escapeHtml(e.event)}] ${escapeHtml(e.message)}${e.durationMs !== null ? ` <span class="muted">(${e.durationMs}ms)</span>` : ''}</div>
          ${e.fault ? `<div class="log-meta-sub" style="color:var(--crash);">! FAULT ${escapeHtml(e.fault.faultCode)} (${escapeHtml(e.fault.category)}): ${escapeHtml(e.fault.rootCause)}</div>` : ''}
          ${e.location?.file ? `<div class="log-meta-sub">@ ${escapeHtml(e.location.file)}${e.location.line ? `:${e.location.line}` : ''}</div>` : ''}
          ${
            hasPayload
              ? `<button class="log-json-toggle" onclick="this.nextElementSibling.classList.toggle('hidden')">展开/收起结构化详情 (${e.id})</button>
                 <pre class="code-box hidden" style="max-height:180px;">${escapeHtml(JSON.stringify({ id: e.id, location: e.location, fault: e.fault, data: e.data }, null, 2))}</pre>`
              : ''
          }
        </div>
      </div>`;
    })
    .join('');

  if (scrollBottom) {
    wrap.scrollTop = wrap.scrollHeight;
  }
}

// ============================================================================
// Tab 0: Multi-Agent Topology & Message Bus
// ============================================================================

async function refreshRunAgents() {
  if (!appState.activeRunId) return;
  try {
    const data = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/agents`);
    appState.runAgents = data;
    renderMultiAgent();
    renderAgentBus();
  } catch (err) {
    console.warn('refreshRunAgents failed:', err);
  }
}

function renderMultiAgent() {
  const ma = appState.runAgents?.multiAgent || appState.runData?.state?.multiAgent;
  if (!ma || !Array.isArray(ma.agents)) return;

  const agents = ma.agents;
  $('tabAgentBadge').textContent = agents.length;
  const lead = agents.find((a) => a.tier === 'master') || agents[0];
  const subs = agents.filter((a) => a.tier !== 'master');

  const cardHtml = (a, isMaster = false) => {
    const stCls =
      a.status === 'WORKING'
        ? 'pill-info'
        : a.status === 'WAITING'
          ? 'pill-discard'
          : a.status === 'ERROR'
            ? 'pill-crash'
            : 'pill-keep';
    const cardExtra = [
      isMaster ? 'master' : '',
      a.status === 'WORKING' ? 'working' : '',
      a.errors > 0 ? 'has-err' : a.warnings > 0 ? 'has-warn' : '',
    ]
      .filter(Boolean)
      .join(' ');

    return `
      <div class="agent-card ${cardExtra}" data-agent-id="${escapeHtml(a.id)}" title="点击过滤该智能体的通信消息">
        <div class="agent-card-head">
          <div class="agent-title"><span>${a.icon || '🤖'}</span><span>${escapeHtml(a.name)}</span></div>
          <span class="pill ${stCls}">${escapeHtml(a.status || 'IDLE')}</span>
        </div>
        <div class="agent-desc">${escapeHtml(a.responsibility || '')}</div>
        <div class="agent-stats">
          <span>调用: ${a.calls || 0}</span>
          <span>耗时: ${a.totalDurationMs || 0}ms</span>
          ${a.warnings ? `<span style="color:var(--discard);">预警: ${a.warnings}</span>` : ''}
          ${a.errors ? `<span style="color:var(--crash);">异常: ${a.errors}</span>` : ''}
          <span>模型: ${escapeHtml(a.model || 'local')}</span>
        </div>
        ${a.currentTask ? `<div class="agent-task-live">▶ ${escapeHtml(a.currentTask)}</div>` : ''}
      </div>`;
  };

  $('leadAgentSlot').innerHTML = lead ? cardHtml(lead, true) : '';
  $('subAgentsGrid').innerHTML = subs.map((s) => cardHtml(s, false)).join('');

  document.querySelectorAll('.agent-card').forEach((el) => {
    el.addEventListener('click', () => {
      const id = el.dataset.agentId;
      $('busAgentFilter').value = $('busAgentFilter').value === id ? 'ALL' : id;
      renderAgentBus();
    });
  });
}

function renderAgentBus() {
  const msgs = appState.runAgents?.messages || [];
  const filter = $('busAgentFilter').value;
  const filtered = filter === 'ALL' ? msgs : msgs.filter((m) => m.from === filter || m.to === filter);
  $('busCountLabel').textContent = `${filtered.length} / ${msgs.length}`;

  const box = $('agentBusList');
  if (!filtered.length) {
    box.innerHTML = '<div class="empty-hint">暂无智能体协同消息，启动闭环研究后将实时展示主从派发与汇报记录。</div>';
    return;
  }

  box.innerHTML = [...filtered]
    .reverse()
    .map((m) => {
      const typeLabel =
        m.type === 'dispatch'
          ? '派发任务'
          : m.type === 'critique'
            ? '风控评审'
            : m.type === 'decision'
              ? '主控决策'
              : m.type === 'alert'
                ? '异常告警'
                : '汇报结果';
      const timeShort = (m.ts || '').slice(11, 23);
      return `
      <div class="bus-row ${escapeHtml(m.status)} ${escapeHtml(m.type)}">
        <div class="bus-head">
          <span class="bus-route">${escapeHtml(m.fromName)} ──[${typeLabel}]──▶ ${escapeHtml(m.toName)}</span>
          <span style="display:flex;gap:5px;align-items:center;">
            <span class="mono-tag">Iter #${m.iteration} · ${escapeHtml(m.phase)}</span>
            ${m.durationMs !== null ? `<span class="mono-tag">${m.durationMs}ms</span>` : ''}
            <span class="muted mono">${timeShort}</span>
          </span>
        </div>
        <div>${escapeHtml(m.summary)}</div>
      </div>`;
    })
    .join('');
}

// ============================================================================
// Tab 2.5: Git Version Control & History
// ============================================================================

async function loadProjectGit() {
  try {
    const data = await api('/api/project/git');
    appState.projectGit = data;
    const badge = $('projectGitBadge');
    const st = data.status;
    if (!st.available) {
      badge.className = 'pill pill-discard';
      badge.textContent = '🔀 Git: 未安装';
    } else if (!st.initialized) {
      badge.className = 'pill pill-discard';
      badge.textContent = '🔀 Git: 未初始化';
    } else {
      badge.className = st.clean ? 'pill pill-keep' : 'pill pill-info';
      badge.textContent = `🔀 ${st.branch} @ ${st.shortSha || 'init'}${st.clean ? ' (clean)' : ` (${st.changes.length} 变更)`}`;
    }
    renderProjectGit();
  } catch (err) {
    console.warn('loadProjectGit failed:', err);
  }
}

async function refreshRunGit() {
  if (!appState.activeRunId) return;
  try {
    const data = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/git`);
    appState.runGit = data;
    const total = (data.commits?.length || 0) + (data.failedRefs?.length || 0);
    $('tabGitBadge').textContent = total;
    renderRunGit();
  } catch (err) {
    console.warn('refreshRunGit failed:', err);
  }
}

function renderRunGit() {
  const data = appState.runGit;
  if (!data) return;
  const st = data.status;
  $('runGitMeta').innerHTML = st.initialized
    ? `<span class="pill pill-keep">已启用 Git Ratchet</span>
       <span class="mono-tag">分支: ${escapeHtml(st.branch)}</span>
       <span class="mono-tag">HEAD: ${escapeHtml(st.shortSha || '-')}</span>
       <span class="mono-tag">${escapeHtml(st.version || 'git')}</span>`
    : `<span class="pill pill-discard">未启用 Git（使用快照模式）</span>`;

  const commitsBox = $('runGitCommits');
  if (!data.commits?.length) {
    commitsBox.innerHTML = '<div class="empty-hint">暂无主线提交记录</div>';
  } else {
    commitsBox.innerHTML = data.commits
      .map(
        (c) => `
      <div class="git-commit-row" data-scope="run" data-ref="${escapeHtml(c.sha)}">
        <div class="git-commit-top">
          <span>
            <span class="git-sha">${escapeHtml(c.shortSha)}</span>
            <span class="pill ${statusPillClass(c.kind === 'BASELINE' ? 'IDLE' : c.kind)}">${escapeHtml(c.kind)}</span>
            ${c.refs.map((r) => `<span class="mono-tag">${escapeHtml(r)}</span>`).join(' ')}
          </span>
          <span class="muted mono">${escapeHtml((c.date || '').slice(11, 19))}</span>
        </div>
        <div class="git-subject">${escapeHtml(c.subject)}</div>
      </div>`,
      )
      .join('');
  }

  const failedBox = $('runGitFailedRefs');
  if (!data.failedRefs?.length) {
    failedBox.innerHTML = '<div class="empty-hint">暂无已归档失败/回滚实验</div>';
  } else {
    failedBox.innerHTML = data.failedRefs
      .map(
        (f) => `
      <div class="git-commit-row" data-scope="run" data-ref="${escapeHtml(f.ref)}">
        <div class="git-commit-top">
          <span>
            <span class="git-sha">${escapeHtml(f.shortSha)}</span>
            <span class="pill ${statusPillClass(f.kind)}">${escapeHtml(f.kind)}</span>
            <span class="mono-tag">${escapeHtml(f.ref.replace('refs/autoresearch/failed/', ''))}</span>
          </span>
          <span class="muted mono">${escapeHtml((f.date || '').slice(11, 19))}</span>
        </div>
        <div class="git-subject">${escapeHtml(f.subject)}</div>
      </div>`,
      )
      .join('');
  }

  document.querySelectorAll('#runGitCommits .git-commit-row, #runGitFailedRefs .git-commit-row').forEach((el) => {
    el.addEventListener('click', () => inspectGitCommit('run', el.dataset.ref, el));
  });
}

function renderProjectGit() {
  const data = appState.projectGit;
  if (!data) return;
  const st = data.status;
  $('projectGitMeta').innerHTML = st.initialized
    ? `<span class="pill ${st.clean ? 'pill-keep' : 'pill-info'}">${st.clean ? '工作区干净' : `${st.changes.length} 项未提交变更`}</span>
       <span class="mono-tag">分支: ${escapeHtml(st.branch)}</span>
       <span class="mono-tag">HEAD: ${escapeHtml(st.shortSha || '-')}</span>`
    : `<span class="pill pill-discard">项目尚未 git init</span>`;

  $('projectGitChanges').innerHTML = st.changes?.length
    ? st.changes.map((c) => `<div>[${escapeHtml(c.code)}] ${escapeHtml(c.file)}</div>`).join('')
    : '<div>✓ 当前所有项目文件均已纳入 Git 版本管理</div>';

  const box = $('projectGitCommits');
  if (!data.commits?.length) {
    box.innerHTML = '<div class="empty-hint">暂无项目提交记录</div>';
  } else {
    box.innerHTML = data.commits
      .map(
        (c) => `
      <div class="git-commit-row" data-scope="project" data-ref="${escapeHtml(c.sha)}">
        <div class="git-commit-top">
          <span><span class="git-sha">${escapeHtml(c.shortSha)}</span></span>
          <span class="muted mono">${escapeHtml((c.date || '').slice(0, 19).replace('T', ' '))}</span>
        </div>
        <div class="git-subject">${escapeHtml(c.subject)}</div>
      </div>`,
      )
      .join('');

    box.querySelectorAll('.git-commit-row').forEach((el) => {
      el.addEventListener('click', () => inspectGitCommit('project', el.dataset.ref, el));
    });
  }
}

async function inspectGitCommit(scope, ref, clickedEl) {
  document.querySelectorAll('.git-commit-row.active').forEach((e) => e.classList.remove('active'));
  if (clickedEl) clickedEl.classList.add('active');
  $('gitShowRef').textContent = ref;
  $('gitShowStat').textContent = '加载 git show...';
  $('gitShowPatch').textContent = '';

  try {
    const url =
      scope === 'project'
        ? `/api/project/git/show?ref=${encodeURIComponent(ref)}`
        : `/api/runs/${encodeURIComponent(appState.activeRunId)}/git/show?ref=${encodeURIComponent(ref)}`;
    const detail = await api(url);
    $('gitShowTitle').textContent = scope === 'project' ? '项目主仓库 git show' : '实验沙箱 git show';
    $('gitShowStat').textContent = detail.stat || '(no stat)';
    $('gitShowPatch').innerHTML = formatDiffHtml(detail.patch || '(empty patch)');
  } catch (err) {
    $('gitShowStat').textContent = `读取失败: ${err.message}`;
  }
}

// ============================================================================
// Tab 4: MEMORY.md & results.tsv
// ============================================================================

function renderMemoryAndTsv(memoryMd, resultsTsv) {
  $('memoryMdView').textContent = memoryMd || '(暂无记忆)';
  const rows = (resultsTsv || '').trim().split('\n').filter(Boolean);
  if (rows.length === 0) {
    $('resultsTsvView').innerHTML = '<div class="empty-hint">暂无实验台账</div>';
    return;
  }
  const headers = rows[0].split('\t');
  const bodyRows = rows.slice(1).map((r) => r.split('\t'));
  $('resultsTsvView').innerHTML = `
    <table class="tsv-table">
      <thead><tr>${headers.map((h) => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>
        ${bodyRows
          .map(
            (cols) => `<tr>${cols
              .map((c, idx) =>
                idx === 4
                  ? `<td><span class="pill ${statusPillClass(c)}">${escapeHtml(c)}</span></td>`
                  : `<td>${escapeHtml(c)}</td>`,
              )
              .join('')}</tr>`,
          )
          .join('')}
      </tbody>
    </table>`;
}

// ============================================================================
// UI Events & Modal
// ============================================================================

function switchTab(tabId) {
  appState.activeTab = tabId;
  document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabId));
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${tabId}`));
}

function bindEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  $('kpiFaultCard').addEventListener('click', () => switchTab('faults'));
  $('projectGitBadge').addEventListener('click', async () => {
    await loadProjectGit();
    await refreshRunGit();
    if (appState.activeRunId) switchTab('git');
  });
  $('btnRefreshGit').addEventListener('click', async () => {
    await loadProjectGit();
    await refreshRunGit();
  });
  $('btnProjectCommit').addEventListener('click', async () => {
    const msg = $('projectCommitMsg').value.trim();
    try {
      const res = await api('/api/project/git/commit', {
        method: 'POST',
        body: JSON.stringify({ message: msg || undefined }),
      });
      $('projectCommitMsg').value = '';
      await loadProjectGit();
      if (!res.committed) alert('工作区干净，没有需要提交的变更。');
    } catch (err) {
      alert(`提交失败: ${err.message}`);
    }
  });
  $('btnRefreshRuns').addEventListener('click', loadRuns);

  const savedTheme = localStorage.getItem('ar_theme') || 'light';
  document.documentElement.dataset.theme = savedTheme;

  $('btnTheme').addEventListener('click', () => {
    const html = document.documentElement;
    const next = html.dataset.theme === 'dark' ? 'light' : 'dark';
    html.dataset.theme = next;
    localStorage.setItem('ar_theme', next);
  });

  // Control buttons
  const bindCtrl = (id, action) => {
    $(id).addEventListener('click', async () => {
      if (!appState.activeRunId) return;
      try {
        await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/${action}`, { method: 'POST' });
        await refreshActiveRunData();
      } catch (err) {
        alert(err.message);
      }
    });
  };
  bindCtrl('btnResume', 'start');
  bindCtrl('btnStep', 'step');
  bindCtrl('btnPause', 'pause');
  bindCtrl('btnStop', 'stop');

  // Log & Bus filters
  $('busAgentFilter').addEventListener('change', renderAgentBus);
  ['logLevelFilter', 'logPhaseFilter', 'logAgentFilter', 'logIterFilter', 'logOnlyFaults'].forEach((id) => {
    $(id).addEventListener('change', refreshLogs);
  });
  let searchTimer = null;
  $('logSearchInput').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(refreshLogs, 180);
  });
  $('btnClearLogFilters').addEventListener('click', () => {
    $('logLevelFilter').value = '';
    $('logPhaseFilter').value = 'ALL';
    $('logAgentFilter').value = 'ALL';
    $('logIterFilter').value = 'ALL';
    $('logSearchInput').value = '';
    $('logOnlyFaults').checked = false;
    refreshLogs();
  });

  // New Run Modal
  const openModal = () => $('newRunModal').classList.remove('hidden');
  const closeModal = () => $('newRunModal').classList.add('hidden');
  $('btnNewRun').addEventListener('click', openModal);
  $('btnCloseModal').addEventListener('click', closeModal);
  $('btnCancelModal').addEventListener('click', closeModal);
  $('modalBackdrop').addEventListener('click', closeModal);

  $('formTemplate').addEventListener('change', () => {
    const v = $('formTemplate').value;
    $('customFields').classList.toggle('hidden', v !== 'custom');
    const tpl = appState.templates.find((t) => t.id === v);
    if (tpl) {
      $('formMaxIter').value = tpl.defaultMaxIterations;
    }
  });

  $('formProvider').addEventListener('change', () => {
    $('llmApiFields').classList.toggle('hidden', $('formProvider').value === 'builtin-local');
  });

  $('newRunForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const tplVal = $('formTemplate').value;
    const provider = $('formProvider').value;
    const payload = {
      templateId: tplVal === 'custom' ? null : tplVal,
      title: $('formTitle').value.trim() || undefined,
      maxIterations: Number($('formMaxIter').value || 6),
      targetMetric: $('formTargetMetric').value.trim() || undefined,
      enableOnlineResearch: $('formOnlineResearch').checked,
      autoRepair: $('formAutoRepair').checked,
      stepOnly: $('formStepMode').checked,
      autoStart: true,
      llm: {
        provider,
        baseUrl: $('formBaseUrl').value.trim(),
        model: $('formModel').value.trim(),
        apiKey: $('formApiKey').value.trim(),
      },
      subAgentLlm:
        provider !== 'builtin-local' && $('formSubModel').value.trim()
          ? {
              provider,
              baseUrl: $('formBaseUrl').value.trim(),
              model: $('formSubModel').value.trim(),
              apiKey: $('formApiKey').value.trim(),
            }
          : null,
    };
    if (tplVal === 'custom') {
      payload.sourceWorkspaceDir = $('formWorkspaceDir').value.trim();
      payload.editableFiles = $('formEditableFiles').value
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      payload.evalCommand = $('formEvalCommand').value.trim();
      payload.metricName = $('formMetricName').value.trim();
      payload.direction = $('formDirection').value;
    }

    try {
      const res = await api('/api/runs', { method: 'POST', body: JSON.stringify(payload) });
      closeModal();
      await loadRuns();
      await selectRun(res.runId);
    } catch (err) {
      alert(`启动失败: ${err.message}`);
    }
  });
}

// ============================================================================
// 2027 Submission Compliance Center (deadlines / bib verifier / AI disclosure)
// ============================================================================

async function openSubmission() {
  $('submissionModal').classList.remove('hidden');
  $('discRun').innerHTML = appState.runs
    .map((r) => `<option value="${escapeHtml(r.runId)}">${escapeHtml(r.runId)} · ${escapeHtml(r.title.slice(0, 40))} (${escapeHtml(r.status)})</option>`)
    .join('') || '<option value="">暂无 run</option>';
  const active = appState.activeRunId;
  if (active) $('discRun').value = active;
  try {
    const cd = await api('/api/submission/deadlines');
    $('deadlineBoard').innerHTML = cd.venues
      .map(
        (v) => `
      <div class="deadline-venue">
        <h4>${escapeHtml(v.name)} <span class="mono-tag">${escapeHtml(v.track)}</span></h4>
        ${v.milestones
          .map((m) => {
            const left = m.remainingMs < 0 ? `已过 ${-m.days} 天` : `${m.days} 天 ${m.hours} 小时`;
            return `<div class="dl-row"><span>${escapeHtml(m.label)}<br /><span class="muted" style="font-size:11px;">${escapeHtml(m.date)} AoE · ${escapeHtml(m.verified)}</span></span><span class="dl-count dl-${m.urgency}">${left}</span></div>`;
          })
          .join('')}
        <div class="muted" style="font-size:11px;margin-top:4px;">${escapeHtml(v.aiPolicy)}</div>
      </div>`,
      )
      .join('');
  } catch (err) {
    $('deadlineBoard').textContent = `读取失败: ${err.message}`;
  }
}

function renderBibReport(report) {
  const c = report.counts;
  $('bibReport').innerHTML =
    `<div class="muted">${report.offline ? '离线检查' : '联网核验 (arXiv / Crossref)'} · 共 ${c.total} 条：✔ ${c.verified} 通过 · ✗ ${c.mismatch + c.not_found + c.suspicious} 可疑/不存在 · ? ${c.unverified} 未能核验</div>` +
    report.results
      .map(
        (r) => `
      <div class="bib-item ${escapeHtml(r.status)}">
        <b>${escapeHtml(r.status.toUpperCase())}</b> <span class="mono-tag">${escapeHtml(r.key)}</span> ${escapeHtml(r.title.slice(0, 90))}
        ${r.issues.map((i) => `<div class="bib-issue">${escapeHtml(i)}</div>`).join('')}
      </div>`,
      )
      .join('');
}

async function runBibVerify(text) {
  if (!text.trim()) return alert('BibTeX 为空');
  $('bibReport').textContent = '核验中…（逐条请求 arXiv / Crossref，可能需要数十秒）';
  try {
    const report = await api('/api/submission/bib/verify', {
      method: 'POST',
      body: JSON.stringify({ bibtex: text, offline: $('bibOffline').checked }),
    });
    renderBibReport(report);
  } catch (err) {
    $('bibReport').textContent = `核验失败: ${err.message}`;
  }
}

function bindSubmissionEvents() {
  $('btnSubmission').addEventListener('click', openSubmission);
  const close = () => $('submissionModal').classList.add('hidden');
  $('btnCloseSub').addEventListener('click', close);
  $('subBackdrop').addEventListener('click', close);
  $('btnBibVerify').addEventListener('click', () => runBibVerify($('bibInput').value));
  $('btnBibCurated').addEventListener('click', async () => {
    const { bibtex } = await api('/api/submission/curated-bib');
    $('bibInput').value = bibtex;
    runBibVerify(bibtex);
  });
  $('btnDisclosure').addEventListener('click', async () => {
    const runId = $('discRun').value;
    if (!runId) return alert('请先选择一个 run');
    try {
      const out = await api(`/api/submission/disclosure?runId=${encodeURIComponent(runId)}&venue=${$('discVenue').value}`);
      $('discWhere').textContent = out.where;
      $('discOut').textContent = out.latex;
    } catch (err) {
      $('discOut').textContent = `生成失败: ${err.message}`;
    }
  });
  $('btnDiscCopy').addEventListener('click', () => navigator.clipboard?.writeText($('discOut').textContent));

  // Report export & Delete run handlers
  const closeReport = () => $('reportModal').classList.add('hidden');
  $('btnCloseReport').addEventListener('click', closeReport);
  $('reportBackdrop').addEventListener('click', closeReport);

  $('btnExportReport').addEventListener('click', async () => {
    if (!appState.activeRunId) return;
    $('reportModal').classList.remove('hidden');
    $('reportMarkdownBox').textContent = '正在汇总实验台账、多智能体协同记录与 Git Diff...';
    try {
      const res = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/report`);
      $('reportPathHint').textContent = `已落盘: ${res.reportPath}`;
      $('reportMarkdownBox').textContent = res.markdown;
    } catch (err) {
      $('reportMarkdownBox').textContent = `生成报告失败: ${err.message}`;
    }
  });

  $('btnCopyReport').addEventListener('click', () => {
    navigator.clipboard?.writeText($('reportMarkdownBox').textContent);
  });

  $('btnDownloadReport').addEventListener('click', () => {
    const blob = new Blob([$('reportMarkdownBox').textContent || ''], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${appState.activeRunId || 'autoresearch'}_REPORT.md`;
    a.click();
    URL.revokeObjectURL(url);
  });

  $('btnDeleteRun').addEventListener('click', async () => {
    if (!appState.activeRunId) return;
    if (!confirm(`确定删除运行记录 ${appState.activeRunId} 及其实验沙箱目录吗？`)) return;
    try {
      await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}`, { method: 'DELETE' });
      appState.activeRunId = null;
      appState.runData = null;
      await loadRuns();
      if (appState.runs.length > 0) {
        await selectRun(appState.runs[0].runId);
      } else {
        $('dashboardPane').classList.add('hidden');
        $('welcomePane').classList.remove('hidden');
      }
    } catch (err) {
      alert(`删除失败: ${err.message}`);
    }
  });
}
bindSubmissionEvents();

init().catch((err) => console.error('Dashboard init failed:', err));

