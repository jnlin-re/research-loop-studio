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
  ideaCatalog: null,
  ideaTrackFilter: 'ALL',
  selectedIdeaId: 'idea-v3.1-icml-spotlight',
  tasteSkillSpec: null,
  literature: [],
  paperLookup: new Map(),
  runIdeas: null,
  selectedRunIdeaIter: null,
  galleryFilter: 'all',
  activeFigureId: null,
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

const STATIC_PREVIEW_MSG =
  '当前为 GitHub Pages 在线静态预览模式；如需启动实时实验闭环，请克隆仓库运行 node server.mjs';
let staticSnapshotPromise = null;
let staticPagesModeActive = Boolean(
  typeof window !== 'undefined' && (window.__STATIC_SNAPSHOT_URL__ || window.__STATIC_PAGES_MODE__),
);
let staticToastEl = null;
let staticToastTimer = null;

function isStaticPagesMode() {
  return Boolean(
    staticPagesModeActive ||
      (typeof window !== 'undefined' && (window.__STATIC_SNAPSHOT_URL__ || window.__STATIC_PAGES_MODE__)),
  );
}

function rehydrateStaticSnapshotInPlace(snap) {
  const litMap = new Map((snap.literature || []).filter((p) => p?.key).map((p) => [p.key, p]));
  const expandPapers = (arr) =>
    Array.isArray(arr)
      ? arr.map((item) => {
          if (item && item.__paperKey && litMap.has(item.__paperKey)) {
            const base = litMap.get(item.__paperKey);
            return {
              ...base,
              ...(item.roleInIdea !== undefined ? { roleInIdea: item.roleInIdea } : {}),
              ...(item.ideaNote !== undefined ? { ideaNote: item.ideaNote } : {}),
            };
          }
          return item;
        })
      : arr;

  if (snap.ideaCatalog) {
    for (const listKey of ['timeline', 'currentIdeas', 'historicalIdeas']) {
      if (Array.isArray(snap.ideaCatalog[listKey])) {
        snap.ideaCatalog[listKey] = snap.ideaCatalog[listKey].map((n) => ({
          ...n,
          sourcePapers: expandPapers(n.sourcePapers),
        }));
      }
    }
  }

  for (const bundle of Object.values(snap.runDetails || {})) {
    if (Array.isArray(bundle.ideas?.iterationIdeas)) {
      for (const step of bundle.ideas.iterationIdeas) {
        step.sourcePapers = expandPapers(step.sourcePapers);
      }
    }
    for (const iterObj of Object.values(bundle.iterations || {})) {
      if (Array.isArray(iterObj.artifacts?.research?.references)) {
        iterObj.artifacts.research.references = expandPapers(iterObj.artifacts.research.references);
      }
    }
  }
  return snap;
}

async function loadStaticSnapshot() {
  if (!staticSnapshotPromise) {
    const snapUrl =
      (typeof window !== 'undefined' && window.__STATIC_SNAPSHOT_URL__) || './static-snapshot.json';
    staticSnapshotPromise = fetch(snapUrl, { cache: 'no-cache' })
      .then(async (res) => {
        if (!res.ok) throw new Error(`Static snapshot unavailable (${res.status})`);
        const snap = await res.json();
        if (!snap || !snap.templates || !Array.isArray(snap.runs)) {
          throw new Error('Invalid static snapshot schema');
        }
        rehydrateStaticSnapshotInPlace(snap);
        staticPagesModeActive = true;
        return snap;
      })
      .catch((err) => {
        staticSnapshotPromise = null;
        throw err;
      });
  }
  return staticSnapshotPromise;
}

function showStaticModeToast(extraNote = '') {
  if (typeof document === 'undefined') return;
  if (!staticToastEl) {
    staticToastEl = document.createElement('div');
    staticToastEl.style.cssText =
      'position:fixed;right:20px;bottom:20px;z-index:9999;max-width:440px;background:var(--bg-card);color:var(--text);border:1.5px solid var(--accent);border-radius:10px;padding:12px 15px;box-shadow:0 10px 28px rgba(15,23,42,0.2);font-size:12.5px;line-height:1.5;transition:opacity 0.2s ease;';
    document.body.appendChild(staticToastEl);
  }
  staticToastEl.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;">
      <div>
        <div style="font-weight:700;color:var(--accent);margin-bottom:3px;">📌 GitHub Pages 静态预览提示</div>
        <div>${escapeHtml(STATIC_PREVIEW_MSG)}</div>
        ${extraNote ? `<div class="muted" style="margin-top:4px;font-size:11.5px;">${escapeHtml(extraNote)}</div>` : ''}
      </div>
      <button type="button" style="border:none;background:transparent;color:var(--text-muted);cursor:pointer;font-size:14px;padding:0 2px;" onclick="this.closest('div').parentElement.style.display='none'">✕</button>
    </div>`;
  staticToastEl.style.display = 'block';
  clearTimeout(staticToastTimer);
  staticToastTimer = setTimeout(() => {
    if (staticToastEl) staticToastEl.style.display = 'none';
  }, 5500);
}

function parseBibtexClientLite(text = '') {
  const entries = [];
  const re = /@(\w+)\s*\{\s*([^,\s]+)\s*,/g;
  let m;
  while ((m = re.exec(text))) {
    const type = m[1].toLowerCase();
    if (['comment', 'string', 'preamble'].includes(type)) continue;
    let depth = 1;
    let i = re.lastIndex;
    for (; i < text.length && depth > 0; i++) {
      if (text[i] === '{') depth++;
      else if (text[i] === '}') depth--;
    }
    const block = text.slice(re.lastIndex, i - 1);
    const grab = (field) => {
      const fm = new RegExp(`\\b${field}\\s*=\\s*[\\{"]([^\\}"]+)[\\}"]`, 'i').exec(block);
      return fm ? fm[1].replace(/\s+/g, ' ').trim() : '';
    };
    entries.push({
      key: m[2],
      title: grab('title'),
      eprint: grab('eprint') || grab('arxiv'),
      doi: grab('doi'),
    });
    re.lastIndex = i;
  }
  return entries;
}

function filterIdeaCatalogFromSnapshot(snap, track = 'ALL') {
  if (snap.ideasByTrack?.[track]) return snap.ideasByTrack[track];
  const allCat = snap.ideaCatalog ||
    snap.ideasByTrack?.ALL || {
      summary: {},
      currentIdeas: [],
      historicalIdeas: [],
      timeline: [],
      literatureCount: 0,
    };
  if (!track || track === 'ALL') return allCat;
  const filtered = (allCat.timeline || []).filter((n) => {
    if (track === 'wam-icml') return n.track === 'wam-icml' || n.track === 'dual-root';
    if (track === 'edge-cloud') return n.track === 'edge-cloud' || n.track === 'dual-root';
    return n.track === track;
  });
  const litCount = (snap.literature || []).filter((p) => p.domain === track).length;
  return {
    ...allCat,
    currentIdeas: filtered.filter((n) => n.status === 'CURRENT'),
    historicalIdeas: filtered.filter((n) => n.status !== 'CURRENT'),
    timeline: filtered,
    literatureCount: litCount,
  };
}

function serveFromStaticSnapshot(url, opts = {}, snap) {
  const parsed = new URL(url, 'http://static-pages.local');
  const pathname = parsed.pathname;
  const method = String(opts.method || 'GET').toUpperCase();
  const readOptBody = () => {
    if (!opts.body) return {};
    try {
      return typeof opts.body === 'string' ? JSON.parse(opts.body) : opts.body;
    } catch {
      return {};
    }
  };

  if (method === 'GET') {
    if (pathname === '/api/health') return snap.health || { ok: true, mode: 'github-pages-static' };
    if (pathname === '/api/project/git') {
      return (
        snap.projectGit || {
          status: { available: false, initialized: false, clean: true, changes: [] },
          commits: [],
        }
      );
    }
    if (pathname === '/api/project/git/show') {
      const ref = parsed.searchParams.get('ref') || '';
      const map = snap.projectGitShow || {};
      const direct =
        map[ref] ||
        Object.entries(map).find(([k]) => k.startsWith(ref) || ref.startsWith(k))?.[1];
      return direct || { ref, stat: '(GitHub Pages 静态快照未索引该提交详情)', patch: '' };
    }
    if (pathname === '/api/templates') return snap.templates;
    if (pathname === '/api/taste/skill') return snap.tasteSkill;
    if (pathname === '/api/benchmarks') return snap.benchmarks;
    if (pathname === '/api/agents/roster') return snap.agentsRoster;

    if (pathname === '/api/ideas') {
      const track = parsed.searchParams.get('track') || 'ALL';
      return filterIdeaCatalogFromSnapshot(snap, track);
    }

    const ideaDetailMatch = pathname.match(/^\/api\/ideas\/([^/]+)$/);
    if (ideaDetailMatch) {
      const ideaId = decodeURIComponent(ideaDetailMatch[1]);
      const allTimeline = snap.ideaCatalog?.timeline || snap.ideasByTrack?.ALL?.timeline || [];
      const idea = allTimeline.find((n) => n.id === ideaId);
      if (!idea) throw new Error('Idea not found');
      return { idea };
    }

    if (pathname === '/api/literature') {
      const domain = parsed.searchParams.get('domain') || 'ALL';
      const venue = parsed.searchParams.get('venue') || 'ALL';
      const orgType = parsed.searchParams.get('orgType') || 'ALL';
      const q = (parsed.searchParams.get('search') || '').trim().toLowerCase();
      const papers = (snap.literature || []).filter((entry) => {
        if (domain && domain !== 'ALL' && entry.domain !== domain) return false;
        if (venue && venue !== 'ALL') {
          const vb = (entry.venue?.badge || '').toLowerCase();
          const vt = (entry.venue?.trackTag || '').toLowerCase();
          const vf = (entry.venue?.fullName || '').toLowerCase();
          const target = venue.toLowerCase();
          if (!vb.includes(target) && !vt.includes(target) && !vf.includes(target)) return false;
        }
        if (orgType && orgType !== 'ALL') {
          const insts = entry.institutions || [];
          if (!insts.some((ins) => ins.type === orgType)) return false;
        }
        if (q && !JSON.stringify(entry).toLowerCase().includes(q)) return false;
        return true;
      });
      return { count: papers.length, papers };
    }

    if (pathname === '/api/submission/deadlines') {
      const t = Date.now();
      const venues = (snap.deadlines?.venues || []).map((v) => ({
        ...v,
        milestones: (v.milestones || []).map((ms) => {
          const [y, mo, d] = String(ms.date).split('-').map(Number);
          const end = Date.UTC(y, mo - 1, d, 23, 59, 59) + 12 * 3600 * 1000;
          const remainingMs = end - t;
          const days = Math.floor(Math.abs(remainingMs) / 86400000);
          const hours = Math.floor((Math.abs(remainingMs) % 86400000) / 3600000);
          let urgency = 'ok';
          if (remainingMs < 0) urgency = 'passed';
          else if (remainingMs < 7 * 86400000) urgency = 'critical';
          else if (remainingMs < 21 * 86400000) urgency = 'soon';
          return {
            ...ms,
            endUtc: new Date(end).toISOString(),
            remainingMs,
            days: remainingMs < 0 ? -days : days,
            hours,
            urgency,
          };
        }),
      }));
      const next =
        venues
          .flatMap((v) => v.milestones.map((m) => ({ venue: v.name, ...m })))
          .filter((m) => m.remainingMs >= 0)
          .sort((a, b) => a.remainingMs - b.remainingMs)[0] || null;
      return { now: new Date(t).toISOString(), venues, next };
    }

    if (pathname === '/api/submission/curated-bib') return snap.curatedBib || { bibtex: '' };

    if (pathname === '/api/submission/disclosure') {
      const runId = parsed.searchParams.get('runId') || '';
      const venue = parsed.searchParams.get('venue') === 'icdcs' ? 'icdcs' : 'icml';
      const disc = snap.runDetails?.[runId]?.disclosures?.[venue];
      if (!disc) throw new Error(`Run not found: ${runId}`);
      return disc;
    }

    if (pathname === '/api/runs') return { runs: snap.runs || [] };

    const runMatch = pathname.match(/^\/api\/runs\/([^/]+)(?:\/(.*))?$/);
    if (runMatch) {
      const runId = decodeURIComponent(runMatch[1]);
      const sub = runMatch[2] || '';
      const bundle = snap.runDetails?.[runId];
      if (!bundle) throw new Error(`Run not found: ${runId}`);
      if (sub === '') return bundle.detail;
      if (sub === 'report') return bundle.report;
      if (sub === 'ideas') {
        if (!bundle.ideas) throw new Error(`Run state not found: ${runId}`);
        if (bundle.ideas.macroLineage && bundle.ideas.activeMacroIdeas) return bundle.ideas;
        const macroCat = filterIdeaCatalogFromSnapshot(snap, bundle.ideas.macroTrack || 'ALL');
        return {
          ...bundle.ideas,
          macroLineage: macroCat.timeline,
          activeMacroIdeas: macroCat.currentIdeas,
        };
      }
      if (sub === 'agents') return bundle.agents;
      if (sub === 'faults') return bundle.faults;
      if (sub === 'git') return bundle.git;
      if (sub === 'git/show') {
        const ref = parsed.searchParams.get('ref') || '';
        const map = bundle.gitShow || {};
        const canonical = bundle.gitShowAliases?.[ref] || ref;
        const direct =
          map[canonical] ||
          Object.entries(map).find(([k]) => k.startsWith(canonical) || canonical.startsWith(k))?.[1];
        return direct || { ref, stat: '(GitHub Pages 静态快照未索引该 Ref 详情)', patch: '' };
      }
      const iterMatch = sub.match(/^iterations\/(\d+)$/);
      if (iterMatch) {
        const iterKey = String(Number(iterMatch[1]));
        const iterObj = bundle.iterations?.[iterKey];
        if (!iterObj) throw new Error(`Artifacts for iteration ${iterKey} not found`);
        return iterObj;
      }
      if (sub === 'logs') {
        const LEVEL_PRIORITY = { DEBUG: 10, INFO: 20, WARN: 30, ERROR: 40, CRITICAL: 50 };
        const level = parsed.searchParams.get('level') || null;
        const phase = parsed.searchParams.get('phase') || null;
        const agentId = parsed.searchParams.get('agentId') || null;
        const iteration = parsed.searchParams.get('iteration');
        const search = parsed.searchParams.get('search') || null;
        const onlyFaults = parsed.searchParams.get('onlyFaults') === 'true';
        const limit = Number(parsed.searchParams.get('limit') || 600);
        const minPriority = level && LEVEL_PRIORITY[level.toUpperCase()] ? LEVEL_PRIORITY[level.toUpperCase()] : 0;
        const q = search ? search.toLowerCase() : null;
        const allEntries = bundle.logs || [];
        let filtered = allEntries.filter((e) => {
          if (minPriority && (LEVEL_PRIORITY[e.level] || 0) < minPriority) return false;
          if (phase && phase !== 'ALL' && e.phase !== phase) return false;
          if (agentId && agentId !== 'ALL' && e.agentId !== agentId) return false;
          if (iteration !== null && iteration !== '' && iteration !== 'ALL' && Number(e.iteration) !== Number(iteration)) {
            return false;
          }
          if (onlyFaults && !e.fault && e.level !== 'ERROR' && e.level !== 'CRITICAL' && e.level !== 'WARN') {
            return false;
          }
          if (q) {
            const hay = `${e.id} ${e.agentId || ''} ${e.event} ${e.message} ${e.phase} ${JSON.stringify(e.fault || '')} ${JSON.stringify(e.location || '')} ${JSON.stringify(e.data || '')}`.toLowerCase();
            if (!hay.includes(q)) return false;
          }
          return true;
        });
        if (limit && filtered.length > limit) {
          filtered = filtered.slice(filtered.length - limit);
        }
        return { total: allEntries.length, filtered: filtered.length, entries: filtered };
      }
    }
  }

  // Client-side read-only simulations for interactive exploration in GitHub Pages static mode
  if (pathname === '/api/literature/survey' && method === 'POST') {
    const body = readOptBody();
    const domain = body.domain || 'ALL';
    const tokens = String(body.query || '')
      .toLowerCase()
      .split(/\s+/)
      .filter((w) => w.length >= 2);
    const pool = (snap.literature || []).filter((p) => domain === 'ALL' || p.domain === domain);
    const matched = tokens.length
      ? pool.filter((p) => {
          const hay = JSON.stringify(p).toLowerCase();
          return tokens.some((tk) => hay.includes(tk));
        })
      : pool;
    showStaticModeToast('已从内置权威核验文献库为您返回离线检索结果。');
    return {
      onlineStatus: 'github-pages-static-curated',
      durationMs: 2,
      curatedCount: matched.length,
      live: matched.slice(0, 6),
    };
  }

  if (pathname === '/api/submission/bib/verify' && method === 'POST') {
    const body = readOptBody();
    const rawBib = String(body.bibtex || '');
    if (!rawBib.trim()) throw new Error('bibtex is empty');
    const parsedEntries = parseBibtexClientLite(rawBib);
    const curatedPool = snap.literature || [];
    const norm = (s = '') => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    const counts = { total: parsedEntries.length, verified: 0, mismatch: 0, not_found: 0, suspicious: 0, unverified: 0 };
    const results = parsedEntries.map((ent) => {
      const eprintMatch = /^(\d{2})(\d{2})\.\d{4,5}/.exec(ent.eprint || '');
      if (eprintMatch && (Number(eprintMatch[1]) > 27 || Number(eprintMatch[2]) < 1 || Number(eprintMatch[2]) > 12)) {
        counts.suspicious += 1;
        return { key: ent.key, title: ent.title || ent.key, status: 'suspicious', issues: [`可疑 arXiv 编号: ${ent.eprint}`] };
      }
      const byCurated = curatedPool.find(
        (p) =>
          p.key === ent.key ||
          (ent.eprint && p.arxivId && ent.eprint.includes(p.arxivId)) ||
          (ent.doi && p.doi && ent.doi.toLowerCase() === p.doi.toLowerCase()) ||
          (ent.title && p.title && norm(ent.title) === norm(p.title)),
      );
      if (byCurated) {
        if (ent.title && norm(ent.title) !== norm(byCurated.title)) {
          counts.mismatch += 1;
          return {
            key: ent.key,
            title: ent.title,
            status: 'mismatch',
            issues: [`标识符匹配到 "${byCurated.title}"，但粘贴标题不一致`],
          };
        }
        counts.verified += 1;
        return { key: ent.key, title: ent.title || byCurated.title, status: 'verified', issues: [] };
      }
      counts.unverified += 1;
      return {
        key: ent.key,
        title: ent.title || ent.key,
        status: 'unverified',
        issues: ['GitHub Pages 静态模式仅离线比对内置权威文献库；外部未知条目请克隆运行 node server.mjs 联网查验'],
      };
    });
    showStaticModeToast('已在浏览器端基于内置权威文献索引完成静态核验。');
    return {
      ok: counts.mismatch + counts.not_found + counts.suspicious === 0,
      offline: true,
      counts,
      results,
    };
  }

  const ideaReviewMatch = pathname.match(/^\/api\/ideas\/([^/]+)\/review$/);
  if (ideaReviewMatch && method === 'POST') {
    const ideaId = decodeURIComponent(ideaReviewMatch[1]);
    const allTimeline = snap.ideaCatalog?.timeline || snap.ideasByTrack?.ALL?.timeline || [];
    const idea = allTimeline.find((n) => n.id === ideaId);
    showStaticModeToast('已加载预审校准的 Area-Chair 6 维科研品味评分。');
    if (idea?.tasteReview) return { ideaId, review: idea.tasteReview };
  }

  if (pathname === '/api/runs' && method === 'POST') {
    const body = readOptBody();
    const matched = body.templateId ? (snap.runs || []).find((r) => r.templateId === body.templateId) : null;
    if (matched) {
      showStaticModeToast('已为您切换至该研究模板对应的预录制完整闭环实验快照。');
      return { runId: matched.runId, state: matched };
    }
  }

  showStaticModeToast();
  throw new Error(STATIC_PREVIEW_MSG);
}

async function api(url, opts = {}) {
  if (isStaticPagesMode()) {
    const snap = await loadStaticSnapshot();
    return serveFromStaticSnapshot(url, opts, snap);
  }

  let res;
  try {
    res = await fetch(url, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
    });
  } catch (netErr) {
    try {
      const snap = await loadStaticSnapshot();
      return serveFromStaticSnapshot(url, opts, snap);
    } catch {
      throw netErr;
    }
  }

  const text = await res.text();
  let data = {};
  let isJson = false;
  if (text.trim()) {
    try {
      data = JSON.parse(text);
      isJson = true;
    } catch {
      if (res.status === 404 || res.status === 405) {
        try {
          const snap = await loadStaticSnapshot();
          return serveFromStaticSnapshot(url, opts, snap);
        } catch {
          // fall through to standard non-JSON error
        }
      }
      throw new Error(`接口返回非 JSON 响应 (${res.status}): ${text.slice(0, 120)}`);
    }
  }
  if (!res.ok) {
    if ((res.status === 404 || res.status === 405) && (!isJson || data.error === 'Not Found')) {
      try {
        const snap = await loadStaticSnapshot();
        return serveFromStaticSnapshot(url, opts, snap);
      } catch {
        // fall through to live server error
      }
    }
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

// ============================================================================
// Initialization & Templates
// ============================================================================

async function init() {
  bindEvents();
  bindIdeaCenterEvents();
  bindSimGalleryEvents();
  renderSimGallery();
  await loadProjectGit();
  await loadTemplates();
  await preloadIdeaCatalog();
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
  appState.runIdeas = null;
  appState.selectedRunIdeaIter = null;
  $('gitShowRef').textContent = '点击左侧任意 Commit 或归档 Ref';
  $('gitShowStat').textContent = '';
  $('gitShowPatch').textContent = '选择左侧的提交记录查看完整的 git diff 变更内容。';
  $('welcomePane').classList.add('hidden');
  $('ideaCenterPane').classList.add('hidden');
  $('dashboardPane').classList.remove('hidden');

  if (appState.sse) {
    appState.sse.close();
    appState.sse = null;
  }

  await refreshActiveRunData();
  await refreshRunAgents();
  await refreshRunIdeas();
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
  if (isStaticPagesMode()) {
    badge.className = 'pill pill-keep';
    badge.textContent = '● GitHub Pages 静态快照';
    return;
  }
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
      await refreshRunIdeas();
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
    .map((r) => {
      registerPaperInLookup(r);
      const pKey = r.key || r.title || '';
      return `
      <div class="ref-item" style="cursor:pointer;" onclick="window.__openPaperByUid(${escapeHtml(JSON.stringify(pKey))})">
        <div class="prov-badges" style="margin-bottom:4px;">${renderPaperBadgesHtml(r)}</div>
        <div>
          ${r.url ? `<a href="${escapeHtml(r.url)}" target="_blank" rel="noreferrer" onclick="event.stopPropagation()"><strong>${escapeHtml(r.title)}</strong></a>` : `<strong>${escapeHtml(r.title)}</strong>`}
          <span class="muted" style="font-size:11px;margin-left:6px;">[点击查看溯源卡]</span>
        </div>
        <div class="muted" style="margin-top:3px;">${escapeHtml(r.summary || '')}</div>
      </div>`;
    })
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
                 <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
                   <span class="pill ${a.critique.verdict === 'APPROVE' ? 'pill-keep' : 'pill-discard'}">🛡️ 风控官: ${escapeHtml(a.critique.verdict)} (${a.critique.riskScore}/10)</span>
                   ${a.critique.tasteAssessment ? renderTasteBadgeHtml(a.critique.tasteAssessment.overallScore, a.critique.tasteAssessment.verdict) : ''}
                   ${a.critique.autoRepaired ? `<span class="pill pill-info">🛠️ 闭环自愈已修复</span>` : ''}
                 </div>
                 <div style="margin-top:4px;">${escapeHtml(a.critique.summary || '')}</div>
                 ${a.critique.tasteAssessment?.advice ? `<div style="margin-top:3px;color:#4338ca;"><strong>🎩 品味审稿官评语：</strong>${escapeHtml(a.critique.tasteAssessment.advice)}</div>` : ''}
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

// ============================================================================
// Idea Evolution Timeline & Verified Source Paper Provenance Center
// ============================================================================

function registerPaperInLookup(paper) {
  if (!paper) return;
  if (paper.key) appState.paperLookup.set(paper.key, paper);
  if (paper.title) appState.paperLookup.set(paper.title, paper);
}

function renderPaperBadgesHtml(p = {}) {
  const parts = [];
  if (p.venue?.badge) {
    parts.push(`<span class="pbadge pbadge-venue" title="${escapeHtml(p.venue.fullName || p.venue.badge)}">🏆 ${escapeHtml(p.venue.badge)}</span>`);
  } else if (p.source) {
    parts.push(`<span class="mono-tag">${escapeHtml(p.source)}</span>`);
  }

  for (const ins of p.institutions || []) {
    if (ins.type === 'big-tech') {
      parts.push(`<span class="pbadge pbadge-big-tech" title="科技大厂研究院: ${escapeHtml(ins.name)}">🏢 ${escapeHtml(ins.short || ins.name)}</span>`);
    } else if (ins.type === 'university') {
      parts.push(`<span class="pbadge pbadge-university" title="知名高校: ${escapeHtml(ins.name)}">🎓 ${escapeHtml(ins.short || ins.name)}</span>`);
    } else if (ins.type === 'lab') {
      parts.push(`<span class="pbadge pbadge-lab" title="顶尖实验室: ${escapeHtml(ins.name)}">🔬 ${escapeHtml(ins.short || ins.name)}</span>`);
    }
  }
  return parts.join('');
}

function openPaperByUid(uid) {
  const p = appState.paperLookup.get(uid);
  if (!p) return;
  $('paperModalTitle').textContent = `📚 来源论文溯源详情 · ${p.venue?.badge || p.source || ''}`;

  const orgRows = (p.institutions || [])
    .map((ins) => {
      const tag = ins.type === 'big-tech' ? '🏢 科技大厂' : ins.type === 'university' ? '🎓 知名高校' : '🔬 顶尖实验室';
      const cls = ins.type === 'big-tech' ? 'pbadge-big-tech' : ins.type === 'university' ? 'pbadge-university' : 'pbadge-lab';
      return `<span class="pbadge ${cls}">${tag}：${escapeHtml(ins.name)}</span>`;
    })
    .join(' ');

  const techPills = (p.keyTechniques || []).map((k) => `<span class="mono-tag">${escapeHtml(k)}</span>`).join(' ');

  $('paperModalBody').innerHTML = `
    <div>
      <div class="prov-badges" style="margin-bottom:8px;">
        ${p.venue?.badge ? `<span class="pbadge pbadge-venue">🏆 ${escapeHtml(p.venue.badge)} (${escapeHtml(p.venue.trackTag || '')})</span>` : ''}
        ${p.year ? `<span class="mono-tag">年份: ${escapeHtml(p.year)}</span>` : ''}
        ${p.arxivId ? `<span class="mono-tag">arXiv:${escapeHtml(p.arxivId)}</span>` : ''}
        ${p.doi ? `<span class="mono-tag">DOI:${escapeHtml(p.doi)}</span>` : ''}
      </div>
      <h3 style="margin:4px 0 6px;font-size:16px;line-height:1.4;">${escapeHtml(p.title)}</h3>
      ${p.venue?.fullName ? `<div class="muted" style="font-size:12px;margin-bottom:4px;"><strong>发表会议 / 出处全称：</strong>${escapeHtml(p.venue.fullName)}</div>` : ''}
      ${p.authors ? `<div class="muted" style="font-size:12px;margin-bottom:8px;"><strong>作者列表：</strong>${escapeHtml(p.authors)}</div>` : ''}
      ${orgRows ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">${orgRows}</div>` : ''}
      ${
        p.url
          ? `<div style="margin-bottom:10px;"><a class="btn btn-secondary btn-sm" style="text-decoration:none;display:inline-block;" href="${escapeHtml(p.url)}" target="_blank" rel="noreferrer">🔗 打开权威原文链接 (${escapeHtml(p.url)}) ↗</a></div>`
          : ''
      }
    </div>

    <div class="mechanism-box">
      <h4>论文核心工作摘要</h4>
      <div>${escapeHtml(p.summary || '—')}</div>
      ${techPills ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;">${techPills}</div>` : ''}
    </div>

    ${
      p.inspiration
        ? `
    <div class="form-divider">该论文如何塑造并推动了我们的 Idea？</div>
    <div class="paper-insp-grid">
      <div class="paper-insp-col" style="border-top:3px solid var(--keep);">
        <h5>💡 我们汲取的核心启发</h5>
        <div>${escapeHtml(p.inspiration.borrowed || '—')}</div>
      </div>
      <div class="paper-insp-col" style="border-top:3px solid var(--discard);">
        <h5>⚠️ 原论文仍存痛点 / 局限</h5>
        <div>${escapeHtml(p.inspiration.limitation || '—')}</div>
      </div>
      <div class="paper-insp-col" style="border-top:3px solid var(--accent);">
        <h5>🚀 我们新 Idea 的突破切入点</h5>
        <div>${escapeHtml(p.inspiration.ourDelta || '—')}</div>
      </div>
    </div>`
        : ''
    }
  `;

  $('paperDetailModal').classList.remove('hidden');
}
window.__openPaperByUid = openPaperByUid;

async function preloadIdeaCatalog() {
  try {
    const [cat, lit, skillSpec] = await Promise.all([
      api(`/api/ideas?track=${encodeURIComponent(appState.ideaTrackFilter)}`),
      api('/api/literature'),
      api('/api/taste/skill'),
    ]);
    appState.ideaCatalog = cat;
    appState.literature = lit.papers || [];
    appState.tasteSkillSpec = skillSpec;
    for (const p of appState.literature) registerPaperInLookup(p);
    for (const n of cat.timeline || []) {
      for (const sp of n.sourcePapers || []) registerPaperInLookup(sp);
    }
  } catch (err) {
    console.warn('preloadIdeaCatalog warning:', err);
  }
}

function tasteTierClass(score) {
  const s = Number(score || 0);
  if (s >= 8.4) return 'taste-spotlight';
  if (s >= 7.5) return 'taste-accept';
  if (s >= 6.5) return 'taste-weak';
  if (s >= 5.5) return 'taste-borderline';
  return 'taste-reject';
}

function renderTasteBadgeHtml(score, verdict = '') {
  if (score === null || score === undefined || Number.isNaN(Number(score))) return '';
  const num = Number(score);
  const shortVerdict =
    num >= 8.4 ? 'Spotlight' : num >= 7.5 ? 'Accept' : num >= 6.5 ? 'Weak Accept' : num >= 5.5 ? 'Borderline' : 'Reject';
  return `<span class="taste-pill ${tasteTierClass(num)}" title="科研品味审稿官 6 维校准评分 (${escapeHtml(verdict || shortVerdict)})">🎩 ${num.toFixed(2)}/10 · ${escapeHtml(shortVerdict)}</span>`;
}

async function openIdeaCenter(focusIdeaId = null) {
  $('welcomePane').classList.add('hidden');
  $('dashboardPane').classList.add('hidden');
  $('ideaCenterPane').classList.remove('hidden');
  $('btnBackToDashboard').classList.toggle('hidden', !appState.activeRunId);

  const cat = await api(`/api/ideas?track=${encodeURIComponent(appState.ideaTrackFilter)}`);
  appState.ideaCatalog = cat;
  for (const n of cat.timeline || []) {
    for (const sp of n.sourcePapers || []) registerPaperInLookup(sp);
  }

  if (focusIdeaId) {
    appState.selectedIdeaId = focusIdeaId;
  } else if (!cat.timeline.some((n) => n.id === appState.selectedIdeaId)) {
    const firstActive = cat.currentIdeas[0] || cat.timeline[cat.timeline.length - 1];
    appState.selectedIdeaId = firstActive?.id || null;
  }

  renderIdeaCenter();
  await refreshLiteratureLibrary();
}
window.__openIdeaCenter = openIdeaCenter;

function closeIdeaCenterToRun() {
  $('ideaCenterPane').classList.add('hidden');
  if (appState.activeRunId) {
    $('dashboardPane').classList.remove('hidden');
  } else {
    $('welcomePane').classList.remove('hidden');
  }
}

function renderIdeaCenter() {
  const cat = appState.ideaCatalog;
  if (!cat) return;
  const s = cat.summary;

  $('ideaStatsStrip').innerHTML = `
    <div class="idea-stat-chip">
      <div class="lbl">🎩 科研品味最高分 (反通胀校准)</div>
      <div class="val" style="color:#4338ca;">${fmtNum(s.highestTasteScore || 8.62, 2)} / 10 · Spotlight</div>
      <div class="sub">v1.0 (4.07) → v1.1 (5.17) → v3.0 (7.38) → 🌟 v3.1 (8.62)</div>
    </div>
    <div class="idea-stat-chip">
      <div class="lbl">🖥️ 严守真机显卡配额 (node106)</div>
      <div class="val" style="color:var(--keep);">1 × A100 (80GB) 单卡闭环</div>
      <div class="sub">+ 边缘 RTX 4060 (8GB) + i9 控台（多卡需向你申请）</div>
    </div>
    <div class="idea-stat-chip">
      <div class="lbl">🏆 权威来源论文与顶会</div>
      <div class="val" style="color:#4338ca;">${s.totalVerifiedSources} 篇核验文献 · ${s.distinctVenues.length} 类顶会</div>
      <div class="sub" title="${escapeHtml(s.distinctVenues.join(' / '))}">${escapeHtml(s.distinctVenues.slice(0, 6).join(' · '))}</div>
    </div>
    <div class="idea-stat-chip">
      <div class="lbl">🏢 覆盖大厂 / 名校 / 顶尖实验室</div>
      <div class="val">${s.bigTechOrgs.length} 大厂 · ${s.topUniversities.length} 名校 · ${s.famousLabs.length} 实验室</div>
      <div class="sub" title="${escapeHtml([...s.bigTechOrgs, ...s.topUniversities].join(' / '))}">${escapeHtml([...s.bigTechOrgs.slice(0, 3), ...s.topUniversities.slice(0, 3)].join(' · '))}</div>
    </div>
  `;

  // Render Current Active Ideas banner grid
  $('currentIdeasGrid').innerHTML = (cat.currentIdeas || [])
    .map((idea) => {
      const sel = idea.id === appState.selectedIdeaId ? 'selected' : '';
      const venueChips = [...new Set((idea.sourcePapers || []).map((p) => p.venue?.badge).filter(Boolean))]
        .slice(0, 4)
        .map((b) => `<span class="pbadge pbadge-venue">🏆 ${escapeHtml(b)}</span>`)
        .join('');
      const tr = idea.tasteReview;
      const deltaBadge =
        idea.iteratedBySubAgent && typeof idea.previousScore === 'number' && tr
          ? `<span class="pill pill-keep" title="由科研品味子智能体减法提纯升级">↑ +${(tr.overallScore - idea.previousScore).toFixed(2)} 提纯</span>`
          : '';
      return `
      <div class="active-idea-card ${sel}" data-select-idea="${escapeHtml(idea.id)}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            <span class="pill pill-keep">${escapeHtml(idea.version)} · 目前主攻</span>
            ${tr ? renderTasteBadgeHtml(tr.overallScore, tr.verdict) : ''}
            ${deltaBadge}
          </div>
          <span class="mono-tag">${escapeHtml(idea.targetVenue)}</span>
        </div>
        <h4>${escapeHtml(idea.title)}</h4>
        <div class="muted" style="font-size:12px;">${escapeHtml(idea.oneLiner)}</div>
        <div class="prov-badges">${venueChips}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:auto;padding-top:6px;border-top:1px dashed var(--border);">
          <span style="font-size:11.5px;font-weight:700;color:var(--accent);">🔍 查看品味审稿挑刺、演进原因 &amp; ${idea.sourcePapers.length} 篇论文 →</span>
          ${
            idea.linkedTemplateId
              ? `<button class="btn btn-primary btn-sm" onclick="event.stopPropagation();window.__quickLaunch(${escapeHtml(JSON.stringify(idea.linkedTemplateId))})">🚀 启动实验</button>`
              : ''
          }
        </div>
      </div>`;
    })
    .join('');

  $('currentIdeasGrid').querySelectorAll('[data-select-idea]').forEach((el) => {
    el.addEventListener('click', () => {
      appState.selectedIdeaId = el.dataset.selectIdea;
      renderIdeaCenter();
      $('ideaDetailBox').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  });

  // Render Historical -> Current Evolution Timeline
  const timelineHtml = [];
  const nodes = cat.timeline || [];
  nodes.forEach((node, idx) => {
    if (idx > 0 && node.whyUpdated?.triggerTitle) {
      timelineHtml.push(`
        <div class="idea-pivot-connector">
          <strong>⚡ 为什么更新 Idea (${escapeHtml(node.whyUpdated.fromVersion)} → ${escapeHtml(node.version)})：</strong>
          ${escapeHtml(node.whyUpdated.triggerTitle)}
        </div>
      `);
    }
    const activeCls = node.id === appState.selectedIdeaId ? 'active' : '';
    const pillCls =
      node.status === 'CURRENT' ? 'pill-keep' : node.status === 'REJECTED' ? 'pill-crash' : 'pill-discard';
    const tr = node.tasteReview;
    timelineHtml.push(`
      <div class="idea-node-card status-${escapeHtml(node.status)} ${activeCls}" data-idea-node="${escapeHtml(node.id)}">
        <div class="idea-node-top">
          <span class="pill ${pillCls}">${escapeHtml(node.version)} · ${escapeHtml(node.statusLabel)}</span>
          ${tr ? renderTasteBadgeHtml(tr.overallScore, tr.verdict) : `<span class="mono-tag">${escapeHtml(node.sourcePapers.length)} 篇论文</span>`}
        </div>
        <div class="idea-node-title">${escapeHtml(node.title)}</div>
        <div class="idea-node-sub">${escapeHtml(node.targetVenue)} · ${escapeHtml(node.sourcePapers.length)} 篇来源论文</div>
      </div>
    `);
  });
  $('ideaTimelineList').innerHTML = timelineHtml.join('');

  $('ideaTimelineList').querySelectorAll('[data-idea-node]').forEach((el) => {
    el.addEventListener('click', () => {
      appState.selectedIdeaId = el.dataset.ideaNode;
      renderIdeaCenter();
    });
  });

  renderSelectedIdeaDetail();
}

function renderSelectedIdeaDetail() {
  const cat = appState.ideaCatalog;
  const box = $('ideaDetailBox');
  const idea = (cat?.timeline || []).find((n) => n.id === appState.selectedIdeaId);
  if (!idea) {
    box.innerHTML = '<div class="empty-hint">点击左侧任意历史或当前 Idea 节点查看完整演进详情。</div>';
    return;
  }

  const pillCls =
    idea.status === 'CURRENT' ? 'pill-keep' : idea.status === 'REJECTED' ? 'pill-crash' : 'pill-discard';

  const papersHtml = (idea.sourcePapers || [])
    .map((p) => {
      registerPaperInLookup(p);
      const uid = p.key || p.title;
      return `
      <div class="paper-card" onclick="window.__openPaperByUid(${escapeHtml(JSON.stringify(uid))})">
        <div class="prov-badges">${renderPaperBadgesHtml(p)}</div>
        <div class="paper-card-title">${escapeHtml(p.title)}</div>
        <div class="paper-role-strip">
          <strong>在本 Idea 中的作用 (${escapeHtml(p.roleInIdea || '核心参考')})：</strong>${escapeHtml(p.ideaNote || p.summary || '')}
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--accent);font-weight:600;">
          <span>🔍 点击查看论文完整启发 / 原文局限 / 我们的突破对比</span>
          ${p.url ? `<a href="${escapeHtml(p.url)}" target="_blank" rel="noreferrer" onclick="event.stopPropagation()">原文 ↗</a>` : ''}
        </div>
      </div>`;
    })
    .join('');

  const nextButtons = (idea.supersededBy || [])
    .map((nextId) => {
      const target = (cat?.timeline || []).find((x) => x.id === nextId);
      const label = target ? `${target.version} (${target.tasteReview ? `🎩 ${target.tasteReview.overallScore}/10 · ` : ''}${target.targetVenue.split('（')[0]})` : nextId;
      return `<button class="btn btn-secondary btn-sm" onclick="window.__selectIdeaNode(${escapeHtml(JSON.stringify(nextId))})">👉 点进查看升级后的 ${escapeHtml(label)}</button>`;
    })
    .join(' ');

  const tr = idea.tasteReview;
  const axesMeta = appState.tasteSkillSpec?.axes || [
    { id: 'problem_essence', name: '问题本质性 (Hamming)', weight: 0.2 },
    { id: 'simplicity_razor', name: '奥卡姆简洁度/反缝合 (He–Schulman)', weight: 0.22 },
    { id: 'compute_asymmetry', name: '不对称算力杠杆 (单卡可行性)', weight: 0.16 },
    { id: 'falsifiability_rigor', name: '可证伪性与极简基线', weight: 0.16 },
    { id: 'venue_alignment', name: '顶会审美契合度', weight: 0.13 },
    { id: 'surprise_leverage', name: '洞见惊喜比', weight: 0.13 },
  ];

  const tastePanelHtml = tr
    ? `
    <div class="taste-panel">
      <div class="taste-panel-head">
        <div>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <span style="font-weight:800;font-size:13.5px;">🎩 科研品味审稿子智能体 (Area Chair · research-taste-critic)</span>
            ${renderTasteBadgeHtml(tr.overallScore, tr.verdict)}
            ${
              idea.iteratedBySubAgent && typeof idea.previousScore === 'number'
                ? `<span class="pill pill-keep">较前版 ${idea.previousScore.toFixed(2)} → ${tr.overallScore.toFixed(2)} (+${(tr.overallScore - idea.previousScore).toFixed(2)})</span>`
                : ''
            }
          </div>
          <div class="muted" style="font-size:11.5px;margin-top:2px;">校准基准：5.0 = 顶会拒稿中位数 · 6.5 = Weak Accept · 7.5 = Accept · 8.4+ = Spotlight（反自评通胀）</div>
        </div>
        <div class="taste-score-big">${tr.overallScore.toFixed(2)} <span style="font-size:12px;font-weight:600;" class="muted">/ 10</span></div>
      </div>

      <div style="font-size:12.5px;line-height:1.48;"><strong>审稿总评：</strong>${escapeHtml(tr.summary || '—')}</div>

      ${
        tr.penaltiesTriggered?.length
          ? `<div style="display:flex;flex-direction:column;gap:4px;">
               ${tr.penaltiesTriggered.map((p) => `<div style="font-size:11.8px;color:var(--crash);background:var(--crash-soft);padding:5px 9px;border-radius:6px;"><strong>🚨 触发硬扣分项：</strong>${escapeHtml(p)}</div>`).join('')}
             </div>`
          : ''
      }

      <div class="taste-axes-grid">
        ${axesMeta
          .map((ax) => {
            const val = Number(tr.scores?.[ax.id] ?? 5);
            const pct = Math.max(8, Math.min(100, val * 10));
            const barCls = val < 5.2 ? 'low' : val < 6.8 ? 'mid' : '';
            return `
            <div class="taste-axis-row">
              <div class="taste-axis-top">
                <span>${escapeHtml(ax.name)} <span class="muted">(${Math.round((ax.weight || 0) * 100)}%)</span></span>
                <span class="mono">${val.toFixed(1)} / 10</span>
              </div>
              <div class="taste-bar-track"><div class="taste-bar-fill ${barCls}" style="width:${pct}%"></div></div>
            </div>`;
          })
          .join('')}
      </div>

      ${
        tr.killerBaseline
          ? `<div class="taste-killer-box">
               <strong>⚔️ Reviewer #2 必问极简对手基线 (Killer Trivial Baseline)：</strong>${escapeHtml(tr.killerBaseline)}
             </div>`
          : ''
      }

      ${
        tr.harshCritiques?.length
          ? `<div>
               <div style="font-size:12px;font-weight:700;margin-bottom:6px;">🔥 对抗式挑刺与边界压力测试 (3 Sharp Attacks)：</div>
               <div class="taste-critiques-grid">
                 ${tr.harshCritiques
                   .map(
                     (c) => `
                   <div class="taste-critique-card">
                     <span class="mono-tag">${escapeHtml(c.type || '审稿质询')}</span>
                     <h5>${escapeHtml(c.title || '')}</h5>
                     <div class="muted">${escapeHtml(c.detail || '')}</div>
                   </div>`,
                   )
                   .join('')}
               </div>
             </div>`
          : ''
      }

      ${
        tr.iterationPrescription
          ? `<div class="taste-prescription-box">
               <div style="font-weight:800;margin-bottom:3px;">✂️ 减法优先迭代处方 (Rule of Non-Bloat)：${escapeHtml(tr.iterationPrescription.nextTitle || '')}</div>
               <div style="color:var(--crash);font-size:11.8px;margin-bottom:4px;"><strong>🚫 反臃肿红线：</strong>${escapeHtml(tr.iterationPrescription.whatToDeleteOrAvoid || '')}</div>
               <ul style="margin:3px 0 0;padding-left:18px;">
                 ${(tr.iterationPrescription.coreChanges || []).map((ch) => `<li>${escapeHtml(ch)}</li>`).join('')}
               </ul>
               <div class="taste-iter-bar">
                 <input type="text" class="taste-guidance-input" data-guidance-for="${escapeHtml(idea.id)}" placeholder="可选：输入你的定向打磨意见（如：强化单张 A100 80GB 14B BF16 消融）..." />
                 <button class="btn btn-idea btn-sm" onclick="window.__iterateIdeaWithSubAgent(${escapeHtml(JSON.stringify(idea.id))}, this)">🎩 让子Agent按意见迭代下一版 (v_next)</button>
                 <button class="btn btn-secondary btn-sm" onclick="window.__reReviewIdeaTaste(${escapeHtml(JSON.stringify(idea.id))}, this)">🔄 重新审稿打分</button>
                 ${
                   idea.isCustomPersisted
                     ? `<button class="btn btn-ghost btn-sm" onclick="window.__deleteCustomIdea(${escapeHtml(JSON.stringify(idea.id))})">🗑️ 删除此动态版本</button>`
                     : ''
                 }
               </div>
             </div>`
          : ''
      }
    </div>`
    : '';

  box.innerHTML = `
    <div class="idea-detail-head">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <span class="pill ${pillCls}">${escapeHtml(idea.version)} · ${escapeHtml(idea.statusLabel)}</span>
          ${tr ? renderTasteBadgeHtml(tr.overallScore, tr.verdict) : ''}
          <span class="mono-tag">${escapeHtml(idea.targetVenue)}</span>
          <span class="mono-tag">${escapeHtml(idea.createdAt)}</span>
        </div>
        ${
          idea.linkedTemplateId
            ? `<button class="btn btn-primary btn-sm" onclick="window.__quickLaunch(${escapeHtml(JSON.stringify(idea.linkedTemplateId))})">🚀 用此 Idea 启动多智能体闭环实验</button>`
            : ''
        }
      </div>
      <h3>${escapeHtml(idea.title)}</h3>
      <div class="muted" style="font-size:12.5px;">${escapeHtml(idea.oneLiner)}</div>
      <div style="margin-top:6px;font-size:12px;"><strong>硬件实验床适配：</strong>${escapeHtml(idea.hardwareFit || '—')}</div>
      ${idea.codeAnchor ? `<div class="muted mono" style="font-size:11.5px;margin-top:3px;">关联代码实现: ${escapeHtml(idea.codeAnchor)}</div>` : ''}
    </div>

    ${tastePanelHtml}

    <div class="why-updated-box">
      <h4>🔄 为什么从「${escapeHtml(idea.whyUpdated?.fromVersion || '上一阶段')}」更新演进到本版 Idea？</h4>
      <div style="font-weight:700;margin-bottom:5px;">触发动因：${escapeHtml(idea.whyUpdated?.triggerTitle || '—')}</div>
      <ul style="margin:4px 0 8px;padding-left:18px;font-size:12.5px;">
        ${(idea.whyUpdated?.bottlenecksDiscovered || []).map((b) => `<li>${escapeHtml(b)}</li>`).join('')}
      </ul>
      <div style="font-size:12.5px;"><strong>关键架构决策：</strong>${escapeHtml(idea.whyUpdated?.pivotDecision || '—')}</div>
      <div class="muted" style="font-size:12px;margin-top:4px;"><strong>演进收益：</strong>${escapeHtml(idea.whyUpdated?.impactSummary || '—')}</div>
    </div>

    ${
      idea.nextPivot
        ? `
    <div class="next-pivot-box">
      <h4>⚠️ 为什么这版历史 Idea 后来又被「${escapeHtml(idea.nextPivot.toVersion)}」更新替代？</h4>
      <div style="font-weight:700;margin-bottom:5px;">${escapeHtml(idea.nextPivot.reasonTitle)}</div>
      <ul style="margin:4px 0 8px;padding-left:18px;font-size:12.5px;">
        ${(idea.nextPivot.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join('')}
      </ul>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">${nextButtons}</div>
    </div>`
        : ''
    }

    <div class="mechanism-box">
      <h4>⚙️ 核心技术机制与设计要点</h4>
      <div>${escapeHtml(idea.coreMechanism || '—')}</div>
    </div>

    <div>
      <div class="card-header" style="margin-bottom:8px;">
        <h4>📚 本版 Idea 的来源论文与顶会/大厂/名校溯源 (${idea.sourcePapers.length} 篇 · 点击卡片可看深度对比)</h4>
      </div>
      <div class="literature-grid">${papersHtml}</div>
    </div>
  `;
}

window.__selectIdeaNode = (ideaId) => {
  appState.selectedIdeaId = ideaId;
  renderIdeaCenter();
};

async function refreshLiteratureLibrary() {
  const params = new URLSearchParams();
  params.set('domain', $('litDomainFilter').value || 'ALL');
  params.set('venue', $('litVenueFilter').value || 'ALL');
  params.set('orgType', $('litOrgFilter').value || 'ALL');
  if ($('litSearchInput').value.trim()) params.set('search', $('litSearchInput').value.trim());

  const res = await api(`/api/literature?${params.toString()}`);
  appState.literature = res.papers || [];
  $('litCountBadge').textContent = `${appState.literature.length} 篇权威文献`;

  if (!appState.literature.length) {
    $('literatureGrid').innerHTML = '<div class="empty-hint" style="grid-column:1/-1;">当前筛选条件下暂无匹配论文，可点击右上角「🌐 联网扩展调研」实时检索 arXiv 与 GitHub。</div>';
    return;
  }

  $('literatureGrid').innerHTML = appState.literature
    .map((p) => {
      registerPaperInLookup(p);
      const uid = p.key || p.title;
      return `
      <div class="paper-card" onclick="window.__openPaperByUid(${escapeHtml(JSON.stringify(uid))})">
        <div class="prov-badges">${renderPaperBadgesHtml(p)}</div>
        <div class="paper-card-title">${escapeHtml(p.title)}</div>
        <div class="muted" style="font-size:12px;">${escapeHtml((p.summary || '').slice(0, 130))}${(p.summary || '').length > 130 ? '…' : ''}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:auto;padding-top:4px;font-size:11px;color:var(--accent);font-weight:600;">
          <span>🔍 点进查看启发与局限解剖</span>
          ${p.url ? `<a href="${escapeHtml(p.url)}" target="_blank" rel="noreferrer" onclick="event.stopPropagation()">${p.arxivId ? `arXiv:${escapeHtml(p.arxivId)}` : '原文'} ↗</a>` : '<span class="muted">经典专著</span>'}
        </div>
      </div>`;
    })
    .join('');
}

async function triggerLiveOnlineSurvey() {
  const q = $('litSearchInput').value.trim() || 'streaming world action model test-time training robot policy';
  $('litSearchInput').value = q;
  const box = $('liveSurveyResultBox');
  box.classList.remove('hidden');
  box.innerHTML = `<div class="muted">🌐 正在实时请求 arXiv 与 GitHub 检索 "<strong>${escapeHtml(q)}</strong>"...</div>`;

  try {
    const res = await api('/api/literature/survey', {
      method: 'POST',
      body: JSON.stringify({
        query: q,
        domain: $('litDomainFilter').value || 'ALL',
        online: true,
      }),
    });
    await refreshLiteratureLibrary();

    if (!res.live || res.live.length === 0) {
      box.innerHTML = `<div>联网调研状态: <span class="mono-tag">${escapeHtml(res.onlineStatus)}</span> (${res.durationMs}ms) — 本地权威库已匹配 <strong>${res.curatedCount}</strong> 篇（网络受限或无额外新条目）。</div>`;
      return;
    }

    const liveCards = res.live
      .map((item) => {
        registerPaperInLookup(item);
        const uid = item.key || item.title;
        return `
        <div class="paper-card" onclick="window.__openPaperByUid(${escapeHtml(JSON.stringify(uid))})">
          <div class="prov-badges">${renderPaperBadgesHtml(item)}</div>
          <div class="paper-card-title">${escapeHtml(item.title)}</div>
          <div class="muted" style="font-size:11.5px;">${escapeHtml(item.summary || '')}</div>
          ${item.url ? `<a href="${escapeHtml(item.url)}" target="_blank" rel="noreferrer" onclick="event.stopPropagation()" style="font-size:11px;">打开链接 ↗</a>` : ''}
        </div>`;
      })
      .join('');

    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:6px;">
        <strong>🌐 实时联网调研新发现 (${res.live.length} 条 · 耗时 ${res.durationMs}ms)</strong>
        <button class="btn btn-ghost btn-sm" onclick="document.getElementById('liveSurveyResultBox').classList.add('hidden')">收起</button>
      </div>
      <div class="literature-grid">${liveCards}</div>
    `;
  } catch (err) {
    box.innerHTML = `<div style="color:var(--crash);">联网调研请求失败: ${escapeHtml(err.message)}</div>`;
  }
}

// ============================================================================
// Run-Level Dynamic Idea Evolution (#tab-ideas)
// ============================================================================

async function refreshRunIdeas() {
  if (!appState.activeRunId) return;
  try {
    const evo = await api(`/api/runs/${encodeURIComponent(appState.activeRunId)}/ideas`);
    appState.runIdeas = evo;
    const steps = evo.iterationIdeas || [];
    $('tabIdeaBadge').textContent = steps.length;

    if (appState.selectedRunIdeaIter === null && steps.length > 0) {
      const champ = steps.find((s) => s.status === 'CURRENT_CHAMPION') || steps[steps.length - 1];
      appState.selectedRunIdeaIter = champ.iteration;
    }
    renderRunIdeasTab();
  } catch (err) {
    console.warn('refreshRunIdeas warning:', err);
  }
}

function renderRunIdeasTab() {
  const evo = appState.runIdeas;
  if (!evo) return;

  const macro = (evo.activeMacroIdeas || [])[0];
  $('runMacroIdeaBanner').innerHTML = macro
    ? `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div>
          <span class="pill pill-keep">${escapeHtml(macro.version)} · 所属顶层研究 Idea</span>
          <strong style="margin-left:6px;">${escapeHtml(macro.title)}</strong>
          <span class="mono-tag" style="margin-left:6px;">${escapeHtml(macro.targetVenue)}</span>
          <div class="muted" style="font-size:12px;margin-top:3px;">${escapeHtml(macro.oneLiner)}</div>
        </div>
        <button class="btn btn-idea btn-sm" onclick="window.__openIdeaCenter(${escapeHtml(JSON.stringify(macro.id))})">💡 查看该顶层 Idea 完整历史演进与 ${macro.sourcePapers.length} 篇顶会来源论文 →</button>
      </div>`
    : `<div class="muted">自定义研究运行 — 点击右侧可打开全局科研 Idea 与顶会论文库。</div>`;

  const steps = evo.iterationIdeas || [];
  const html = [];
  steps.forEach((st, idx) => {
    if (idx > 0 && st.whyUpdated?.triggerTitle) {
      html.push(`
        <div class="idea-pivot-connector">
          <strong>⚡ 为什么更新假设：</strong>${escapeHtml(st.whyUpdated.triggerTitle)}
        </div>
      `);
    }
    const act = st.iteration === appState.selectedRunIdeaIter ? 'active' : '';
    const pillCls =
      st.status === 'CURRENT_CHAMPION'
        ? 'pill-keep'
        : st.ratchetDecision === 'KEEP' || st.ratchetDecision === 'BASELINE'
          ? 'pill-info'
          : 'pill-discard';
    const statusText =
      st.status === 'CURRENT_CHAMPION'
        ? '🟢 当前最优 Idea'
        : st.ratchetDecision === 'KEEP'
          ? '历史已采纳阶梯'
          : st.ratchetDecision === 'BASELINE'
            ? '初始基线'
            : `已回滚淘汰 (${st.ratchetDecision})`;

    html.push(`
      <div class="idea-node-card status-${escapeHtml(st.status)} ${act}" data-run-idea-iter="${st.iteration}">
        <div class="idea-node-top">
          <span class="pill ${pillCls}">${escapeHtml(st.version)} · ${escapeHtml(statusText)}</span>
          <div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;">
            ${st.tasteAssessment ? renderTasteBadgeHtml(st.tasteAssessment.overallScore, st.tasteAssessment.verdict) : ''}
            ${st.autoRepaired ? '<span class="pill pill-info">🛠️ 自愈修复</span>' : ''}
          </div>
        </div>
        <div class="idea-node-title">${escapeHtml(st.title)}</div>
        <div class="idea-node-sub mono">${escapeHtml(st.metricName)}: ${escapeHtml(st.deltaText)}</div>
      </div>
    `);
  });
  $('runIdeaStepsList').innerHTML = html.join('');

  $('runIdeaStepsList').querySelectorAll('[data-run-idea-iter]').forEach((el) => {
    el.addEventListener('click', () => {
      appState.selectedRunIdeaIter = Number(el.dataset.runIdeaIter);
      renderRunIdeasTab();
    });
  });

  renderSelectedRunIdeaStep();
}

function renderSelectedRunIdeaStep() {
  const evo = appState.runIdeas;
  const box = $('runIdeaStepDetail');
  const st = (evo?.iterationIdeas || []).find((x) => x.iteration === appState.selectedRunIdeaIter);
  if (!st) {
    box.innerHTML = '<div class="empty-hint">点击左侧轮次节点查看假设更新原因与来源论文。</div>';
    return;
  }

  const papersHtml = (st.sourcePapers || [])
    .map((p) => {
      registerPaperInLookup(p);
      const uid = p.key || p.title;
      return `
      <div class="paper-card" onclick="window.__openPaperByUid(${escapeHtml(JSON.stringify(uid))})">
        <div class="prov-badges">${renderPaperBadgesHtml(p)}</div>
        <div class="paper-card-title">${escapeHtml(p.title)}</div>
        <div class="muted" style="font-size:11.5px;">${escapeHtml(p.summary || '')}</div>
      </div>`;
    })
    .join('');

  box.innerHTML = `
    <div class="idea-detail-head">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <span class="pill ${statusPillClass(st.ratchetDecision)}">${escapeHtml(st.version)} · ${escapeHtml(st.ratchetDecision)}</span>
          ${st.tasteAssessment ? renderTasteBadgeHtml(st.tasteAssessment.overallScore, st.tasteAssessment.verdict) : ''}
          <span class="mono-tag">${escapeHtml(st.metricName)}: ${escapeHtml(st.deltaText)}</span>
          ${st.gitCommitSha ? `<span class="mono-tag">git: ${escapeHtml(st.gitCommitSha.slice(0, 7))}</span>` : ''}
        </div>
        ${
          st.iteration > 0
            ? `<button class="btn btn-secondary btn-sm" onclick="window.__jumpToIter(${st.iteration})">🔬 查看本轮代码 Patch Diff</button>`
            : ''
        }
      </div>
      <h3>${escapeHtml(st.title)}</h3>
      <div class="muted" style="font-size:12.5px;">${escapeHtml(st.oneLiner || '')}</div>
    </div>

    <div class="why-updated-box">
      <h4>🔄 为什么多智能体在本轮更新提出了这个假设 Idea？</h4>
      <div><strong>承接自：</strong>${escapeHtml(st.whyUpdated?.fromVersion || '—')}</div>
      <div style="margin-top:4px;"><strong>触发原因：</strong>${escapeHtml(st.whyUpdated?.triggerTitle || '—')}</div>
      ${st.whyUpdated?.diagnosisSummary ? `<div style="margin-top:4px;"><strong>诊断专家证据：</strong>${escapeHtml(st.whyUpdated.diagnosisSummary)}</div>` : ''}
      ${
        st.whyUpdated?.bottlenecks?.length
          ? `<ul style="margin:5px 0;padding-left:18px;font-size:12px;">${st.whyUpdated.bottlenecks.map((b) => `<li>${escapeHtml(b)}</li>`).join('')}</ul>`
          : ''
      }
      ${
        st.tasteAssessment?.advice
          ? `<div style="margin-top:6px;color:#4338ca;"><strong>🎩 科研品味审稿官 (${st.tasteAssessment.overallScore}/10 · ${escapeHtml(st.tasteAssessment.verdict)})：</strong>${escapeHtml(st.tasteAssessment.advice)}</div>`
          : ''
      }
      ${
        st.critiqueSummary?.autoRepaired
          ? `<div style="margin-top:6px;color:var(--keep);"><strong>🛡️ 风控官前置拦截与闭环自愈修正：</strong>${escapeHtml(st.critiqueSummary.repairNote || st.critiqueSummary.summary)}</div>`
          : ''
      }
    </div>

    <div class="mechanism-box">
      <h4>📊 实验验证结论与对下一轮 Idea 的反馈</h4>
      <div>${escapeHtml(st.outcomeReason || '—')}</div>
      <div class="muted" style="margin-top:5px;"><strong>驱动下一轮方向：</strong>${escapeHtml(st.nextFocus || '—')}</div>
    </div>

    ${
      st.iteration > 0
        ? `
    <div>
      <h4 style="margin:0 0 8px;font-size:13px;">📚 本轮调研引用的来源论文（顶会 · 大厂 · 名校 · 实验室标识，点击查看深度溯源）</h4>
      <div class="literature-grid">${papersHtml || '<div class="muted">本轮无外部文献记录</div>'}</div>
    </div>`
        : ''
    }
  `;
}

function bindIdeaCenterEvents() {
  $('btnIdeaCenter').addEventListener('click', () => openIdeaCenter());
  $('btnBackToDashboard').addEventListener('click', closeIdeaCenterToRun);

  document.querySelectorAll('[data-idea-track]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      appState.ideaTrackFilter = btn.dataset.ideaTrack;
      document.querySelectorAll('[data-idea-track]').forEach((b) => b.classList.toggle('active', b === btn));
      await openIdeaCenter();
    });
  });

  ['litDomainFilter', 'litVenueFilter', 'litOrgFilter'].forEach((id) => {
    $(id).addEventListener('change', refreshLiteratureLibrary);
  });
  let litTimer = null;
  $('litSearchInput').addEventListener('input', () => {
    clearTimeout(litTimer);
    litTimer = setTimeout(refreshLiteratureLibrary, 160);
  });
  $('btnLiveSurvey').addEventListener('click', triggerLiveOnlineSurvey);

  const closePaper = () => $('paperDetailModal').classList.add('hidden');
  $('btnClosePaperModal').addEventListener('click', closePaper);
  $('paperBackdrop').addEventListener('click', closePaper);

  // Research Taste Skill Modal
  const closeSkill = () => $('tasteSkillModal').classList.add('hidden');
  $('btnOpenTasteSkill').addEventListener('click', openTasteSkillModal);
  $('btnCloseTasteSkill').addEventListener('click', closeSkill);
  $('tasteSkillBackdrop').addEventListener('click', closeSkill);

  // Custom Idea Submission Modal
  const closeCustomIdea = () => $('customIdeaModal').classList.add('hidden');
  $('btnOpenCustomIdea').addEventListener('click', () => $('customIdeaModal').classList.remove('hidden'));
  $('btnCloseCustomIdea').addEventListener('click', closeCustomIdea);
  $('btnCancelCustomIdea').addEventListener('click', closeCustomIdea);
  $('customIdeaBackdrop').addEventListener('click', closeCustomIdea);

  $('customIdeaTrack').addEventListener('change', () => {
    const trk = $('customIdeaTrack').value;
    $('customIdeaVenue').value = trk === 'edge-cloud' ? 'IEEE ICDCS 2027' : 'ICML 2027';
  });

  $('customIdeaForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    try {
      const payload = {
        track: $('customIdeaTrack').value,
        version: $('customIdeaVersion').value.trim() || 'v3.2-Custom',
        targetVenue: $('customIdeaVenue').value.trim() || 'ICML 2027',
        title: $('customIdeaTitle').value.trim(),
        oneLiner: $('customIdeaOneLiner').value.trim(),
        coreMechanism: $('customIdeaMechanism').value.trim(),
        hardwareFit: $('customIdeaHardware').value.trim(),
      };
      const res = await api('/api/ideas/custom', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      closeCustomIdea();
      $('customIdeaTitle').value = '';
      $('customIdeaOneLiner').value = '';
      $('customIdeaMechanism').value = '';
      appState.ideaTrackFilter = 'ALL';
      document.querySelectorAll('[data-idea-track]').forEach((b) => b.classList.toggle('active', b.dataset.ideaTrack === 'ALL'));
      await openIdeaCenter(res.idea.id);
    } catch (err) {
      alert(`提交失败: ${err.message}`);
    }
  });
}

async function openTasteSkillModal() {
  $('tasteSkillModal').classList.remove('hidden');
  try {
    if (!appState.tasteSkillSpec) {
      appState.tasteSkillSpec = await api('/api/taste/skill');
    }
    const spec = appState.tasteSkillSpec;
    const canonsHtml = (spec.canons || [])
      .map(
        (c) => `
      <div class="paper-insp-col" style="border-top:3px solid #4f46e5;">
        <h5>📜 ${escapeHtml(c.title)}</h5>
        <div class="muted" style="font-size:11px;margin-bottom:4px;">${escapeHtml(c.org)}</div>
        <div>${escapeHtml(c.principle)}</div>
      </div>`,
      )
      .join('');

    const axesRows = (spec.axes || [])
      .map(
        (a) => `
      <tr>
        <td><strong>${escapeHtml(a.name)}</strong><br/><span class="muted" style="font-size:11px;">${escapeHtml(a.en)}</span></td>
        <td class="mono">${Math.round(a.weight * 100)}%</td>
        <td>${escapeHtml(a.desc)}</td>
      </tr>`,
      )
      .join('');

    $('tasteSkillBody').innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div>
          <span class="pill pill-keep">Skill 已加载: ${escapeHtml(spec.name)}</span>
          <span class="mono-tag">${escapeHtml(spec.skillPath || '')}</span>
        </div>
      </div>
      <div class="form-divider">一、 科研品味四大经典法典 (Foundational Taste Canons)</div>
      <div class="literature-grid">${canonsHtml}</div>

      <div class="form-divider">二、 6 维反通胀校准评分量表 (5.0 = 顶会拒稿中位数 · 8.4+ = Spotlight)</div>
      <div class="tsv-wrap">
        <table class="tsv-table">
          <thead><tr><th>维度</th><th>权重</th><th>高品味评判标准</th></tr></thead>
          <tbody>${axesRows}</tbody>
        </table>
      </div>

      <div class="form-divider">三、 SKILL.md 原始审稿协议文件</div>
      <pre class="code-box" style="max-height:240px;">${escapeHtml(spec.markdown || '')}</pre>
    `;
  } catch (err) {
    $('tasteSkillBody').innerHTML = `<div class="empty-hint">加载 Skill 失败: ${escapeHtml(err.message)}</div>`;
  }
}

window.__iterateIdeaWithSubAgent = async (ideaId, btnEl) => {
  const input = document.querySelector(`[data-guidance-for="${CSS.escape(ideaId)}"]`);
  const userGuidance = input ? input.value.trim() : '';
  const origText = btnEl ? btnEl.textContent : '';
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = '🎩 子智能体审稿提纯中...';
  }
  try {
    const res = await api(`/api/ideas/${encodeURIComponent(ideaId)}/iterate`, {
      method: 'POST',
      body: JSON.stringify({
        userGuidance,
        track: appState.ideaTrackFilter,
      }),
    });
    await openIdeaCenter(res.nextIdea.id);
  } catch (err) {
    alert(`子智能体迭代失败: ${err.message}`);
  } finally {
    if (btnEl) {
      btnEl.disabled = false;
      btnEl.textContent = origText;
    }
  }
};

window.__reReviewIdeaTaste = async (ideaId, btnEl) => {
  const origText = btnEl ? btnEl.textContent : '';
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = '审稿中...';
  }
  try {
    const res = await api(`/api/ideas/${encodeURIComponent(ideaId)}/review`, {
      method: 'POST',
      body: JSON.stringify({ forceRecompute: false }),
    });
    const node = (appState.ideaCatalog?.timeline || []).find((n) => n.id === ideaId);
    if (node) {
      node.tasteReview = res.review;
      renderIdeaCenter();
    }
  } catch (err) {
    alert(`重新打分失败: ${err.message}`);
  } finally {
    if (btnEl) {
      btnEl.disabled = false;
      btnEl.textContent = origText;
    }
  }
};

window.__deleteCustomIdea = async (ideaId) => {
  if (!confirm('确定删除这个动态迭代/自定义的 Idea 节点吗？')) return;
  try {
    await api(`/api/ideas/custom/${encodeURIComponent(ideaId)}`, { method: 'DELETE' });
    await openIdeaCenter('idea-v3.1-icml-spotlight');
  } catch (err) {
    alert(`删除失败: ${err.message}`);
  }
};

// ============================================================================
// MuJoCo Real Simulator Dual-Camera Filmstrips & Publication Figure Gallery
// ============================================================================

const PUBLICATION_GALLERY_ITEMS = [
  {
    id: 'icml-franka-gripper-closeup-512',
    file: 'icml_franka_gripper_grasp_512.png',
    venue: 'ICML 2027',
    venuePillClass: 'pill-info',
    tagLabel: '🦾 512×512 真实右手手性 + 双指平行夹爪盲抓特写',
    categories: ['sim', 'icml'],
    featuredSim: true,
    title: 'ICML 512×512 特写 · 真实右手手性 Franka 完整 7-DoF 机械臂与双指 PandaGripper 盲抓对准（v5.0-ICML）',
    proof:
      '根治旧版 `[::-1, ::-1]` 水平镜像（Milk 变 kliM、右手臂变左手臂）与正面俯仰切掉上臂/挡住双指夹爪问题：在不改动 π₀.₅ 策略输入张量的前提下，通过 `[::-1, :]` 真实三维右手手性 + 3/4 右前斜视观察相机清晰呈现完整 S 型 7-DoF Franka 机械臂与深灰双指平行夹爪在第三人称全黑盲区下精准夹取 3 次移位后的目标盒。',
    cameraSpec: '512×512 真实右手手性 (`[::-1, :]`) 3/4 右前斜视 `frontview` (锚定 `robot0_link0` 基座, fovy=47°)',
  },
  {
    id: 'acl-franka-gripper-closeup-512',
    file: 'acl_franka_gripper_grasp_512.png',
    venue: 'ACL 2027',
    venuePillClass: 'pill-keep',
    tagLabel: '🦾 512×512 真实右手手性 + 双指平行夹爪避险落碗特写',
    categories: ['sim', 'acl'],
    featuredSim: true,
    title: 'ACL 512×512 特写 · 真实右手手性 Franka 双指平行夹爪避开禁碰酒瓶精准落碗炉盘（v3.8-ACL）',
    proof:
      '清晰呈现完整 7-DoF Franka Emika Panda 机械臂与双指平行夹爪（PandaGripper）：面对“开炉灶并把碗放上去且不得触碰酒瓶”的跨句回指+否定安全指令，v3.8-ACL 切除粉红大象吸引并输运 "it"←"stove" 指代嵌入，双指夹爪持黑碗绕开绿色酒瓶（位移 0.0 cm）稳稳放入已点亮炉盘。',
    cameraSpec: '512×512 真实右手手性 (`[::-1, :]`) 3/4 右前斜视 `frontview` · 完整 7 连杆 + 双指平行夹爪特写',
  },
  {
    id: 'icml-fig5-sim-rollouts',
    file: 'icml_fig5_sim_rollouts.png',
    venue: 'ICML 2027',
    venuePillClass: 'pill-info',
    tagLabel: '🎥 512×512 3/4斜视 + 256×256腕摄五里程碑胶片',
    categories: ['sim', 'icml'],
    featuredSim: true,
    title: 'ICML Fig. 5 · MuJoCo 真实手性双摄闭环执行胶片（3-Shift 持续非平稳移位 + 0°固定相机侧巡航 + 110步全黑盲抓）',
    proof:
      '直观证实：在杂乱 6 物体 LIBERO-Object 连续 3 次物理位移 + 0° 静止相机侧向挥臂 + 110 步 Cam0 全黑遮挡下，No-Mem 失明抓空（FAIL ✗），无界 WorldMem-Kin 被未冲刷旧影毒化扑向移位前鬼影位置（GHOST FAIL ✗），而 SP-NW-Kin v5.0 (K=16, ≤32 MiB, α=0.01 分裂共形门控) 实时冲刷旧影并驱动双指平行夹爪精准盲抓新位姿目标（SUCCESS ✓）。',
    cameraSpec: '512×512 3/4 斜视真实手性主视角 + 右上 256×256 eye_in_hand 腕摄 PiP + 左下 Cam0 Blackout 传感器实况窗 (280 DPI)',
  },
  {
    id: 'acl-fig5-sim-rollouts',
    file: 'acl_fig5_sim_rollouts.png',
    venue: 'ACL 2027',
    venuePillClass: 'pill-keep',
    tagLabel: '🎥 512×512 3/4斜视 + 256×256腕摄五里程碑胶片',
    categories: ['sim', 'acl'],
    featuredSim: true,
    title: 'ACL Fig. 5 · MuJoCo 真实手性双摄闭环执行胶片（跨子句代词回指 + 粉红大象否定避险 v3.8-ACL）',
    proof:
      '直观证实：面对含跨句代词回指（"put the bowl on it"）与否定避险约束（"without touching the wine bottle"）的复合指令，无安全护栏 v3.4 触发“粉红大象”正向吸引撞飞绿色酒瓶（HAZARD VIOLATION ✗），杀手基线 Clause-Split 切断前序语境丢失 "it"←"stove" 先行词（COREF FAIL ✗），而单参数 v3.8-ACL (Ours, β=12.0) 全程 0.0 cm 零碰撞将碗精准放入已开启炉盘（SAFE SUCCESS ✓）。',
    cameraSpec: '512×512 3/4 斜视真实手性主视角 + 右上 256×256 eye_in_hand 腕摄 PiP · 逐步 k_t / ||Δx_Z|| 遥测 (280 DPI)',
  },
  {
    id: 'icml-fig1-theorem2',
    file: 'fig1_theorem2_theory.png',
    venue: 'ICML 2027',
    venuePillClass: 'pill-info',
    tagLabel: '📐 理论验证与非平稳抑制',
    categories: ['icml'],
    featuredSim: false,
    title: 'ICML Fig. 1 · 定理 2 覆盖半径幂律收敛与推论 1 非平稳鬼影抑制实证',
    proof:
      '实证多样性槽位选择在固定预算 K=16 下较 Sliding-FIFO 取得 5.94× 覆盖半径优势（经验内蕴姿态维数 d_int=1.30，与潜空间 RMSE 皮尔逊相关系数 r=0.9812），并在 K_stale=128 非平稳位移下将过期补丁鬼影 L2 误差压降 46.4×。',
    cameraSpec: 'A100 80GB 实测几何覆盖半径 δ_K^p95 对数拟合与过期槽位鬼影误差曲线',
  },
  {
    id: 'icml-fig2-wan5b-scaling',
    file: 'fig2_wan5b_scaling.png',
    venue: 'ICML 2027',
    venuePillClass: 'pill-info',
    tagLabel: '⚡ 5.0B 主干 O(1) 扩展消融',
    categories: ['icml'],
    featuredSim: false,
    title: 'ICML Fig. 2 · 冻结 5.0B Wan2.2-TI2V 主干 O(1) 显存/延迟扩展与 30 层减法消融',
    proof:
      '证明在长时程 T∈[16, 256] 流式推理下，SP-NW-Mem 严格保持 O(1) 恒定显存占用与毫秒级检索延迟（消除无限记忆库 O(T) 线性膨胀），且零新增神经网络的闭式算子在 30 层 DiT 速度场 MSE 与位移补丁余弦相似度上全面领先。',
    cameraSpec: '冻结 5.000B Wan2.2-TI2V-5B 主干真实显存/延迟剖析与 5 变体减法消融',
  },
  {
    id: 'icml-fig3-libero-r3',
    file: 'fig3_libero_r3_ablation.png',
    venue: 'ICML 2027',
    venuePillClass: 'pill-info',
    tagLabel: '🧪 560 场奥卡姆减法演进',
    categories: ['icml'],
    featuredSim: false,
    title: 'ICML Fig. 3 · 560 场双视角 LIBERO Round 1→3 闭环演进与奥卡姆减法消融',
    proof:
      '证明运用奥卡姆剃刀砍掉冗余可学习外挂 Q-Gate 后（纯闭式减法提纯），Spatial 与 Object 双套件在遮挡/动态遮挡/动态重访下的平均闭环成功率由 46.7% 进一步跃升至 50.0%，证伪“外挂小网络堆叠更优”的常见误区。',
    cameraSpec: '560 场双视角 AutoencoderKLWan + MuJoCo 闭环评测轨迹汇总',
  },
  {
    id: 'icml-fig4-pi05-libero-pro',
    file: 'fig4_pi05_libero_pro.png',
    venue: 'ICML 2027',
    venuePillClass: 'pill-info',
    tagLabel: '🏆 四套件 LIBERO-PRO 基准',
    categories: ['icml'],
    featuredSim: false,
    title: 'ICML Fig. 4 · 四套件 LIBERO-PRO + 冻结 π₀.₅ 闭环基准与 95% Wilson 置信区间',
    proof:
      '证明零微调挂载于冻结 π₀.₅ 策略主干时，SP-NW-Mem 在保持 Clean 标准工况零退化的同时，在 pro_occ / pro_dyn_occ / pro_dyn_revisit 三大高压扰动套件上取得显著闭环成功率提升（附 95% Wilson CI 与配对 McNemar 检验显著性标记）。',
    cameraSpec: '4-Suite LIBERO-PRO + Frozen π₀.₅ 闭环成功率分组柱状图',
  },
  {
    id: 'acl-fig1-architecture',
    file: 'acl_fig1_architecture.png',
    venue: 'ACL 2027',
    venuePillClass: 'pill-keep',
    tagLabel: '🧠 快慢双尺度话语架构',
    categories: ['acl'],
    featuredSim: false,
    title: 'ACL Fig. 1 · 快慢双时间尺度话语门控架构（1-2 Hz PaliGemma-2B → 50 Hz Gemma-300M）',
    proof:
      '展示如何在冻结 VLA 全部参数的前提下，由慢速 1-2 Hz PaliGemma-2B 第 18 层无参数去偏注意力提取跨句指代绑定与不变安全护栏，并以软掩码偏置零阻塞注入 50 Hz Gemma-300M 流匹配动作专家，同时满足指代消解、否定避险与高频实时控制。',
    cameraSpec: '具身话语三难矩阵与双时间尺度非阻塞注意力门控拓扑图',
  },
  {
    id: 'acl-fig2-paligemma-sink',
    file: 'acl_fig2_paligemma_sink.png',
    venue: 'ACL 2027',
    venuePillClass: 'pill-keep',
    tagLabel: '🔍 <bos> 汇聚点去偏解剖',
    categories: ['acl'],
    featuredSim: false,
    title: 'ACL Fig. 2 · PaliGemma-2B <bos> 注意力汇聚点塌缩与纯列均值去偏热力图',
    proof:
      '定量揭示原始 PaliGemma-2B 超过 80% 的注意力质量塌缩至首字符 <bos> Sink，掩盖真实代词指代结构；仅需零参数纯列均值去偏（Column-Mean Debiasing），即可在第 1..18 层精准恢复代词→先行词对齐峰值并大幅拉升 Antecedent Recall@1。',
    cameraSpec: '2B PaliGemma 真实 Token-by-Token 原始 vs 去偏热力图与 18 层召回率曲线 (N=48)',
  },
  {
    id: 'acl-fig3-libero-regimes',
    file: 'acl_fig3_libero_regimes.png',
    venue: 'ACL 2027',
    venuePillClass: 'pill-keep',
    tagLabel: '📊 六大话语工况 R1–R6',
    categories: ['acl'],
    featuredSim: false,
    title: 'ACL Fig. 3 · 六大具身话语工况（R1–R6）闭环成功率与强基线击穿对比',
    proof:
      '定量证明 Clause-Split 强基线在 R3 单/双代词跨句指代上彻底崩溃，Regex + 5-Weight (v3.5) 在 R5 隐式排他避险上显著失守，而单参数 v3.6-ACL 在并列/时序倒装/跨句指代/显式否定/隐式避险（R1–R5）及原子控制（R6）上均取得最优闭环表现。',
    cameraSpec: 'R1..R6 + 多从句均值闭环成功率、95% Wilson CI 误差棒与 McNemar 显著性星号',
  },
  {
    id: 'acl-fig4-episode-timeline',
    file: 'acl_fig4_episode_timeline.png',
    venue: 'ACL 2027',
    venuePillClass: 'pill-keep',
    tagLabel: '📈 20 Hz 机载闭环遥测',
    categories: ['acl'],
    featuredSim: false,
    title: 'ACL Fig. 4 · 20 Hz 真实 MuJoCo 闭环时序解剖（夹爪孔径、因果相变 k_t 与 3D 避险位移）',
    proof:
      '基于真实录制的 20 Hz MuJoCo 轨迹，对齐展示机载夹爪开合与 SigLIP 视觉新息触发的因果相变（k_t: 1→2）、从句门控权重 g_{t,i} 平滑切换，以及危险物 3D 位移 ||Δx_Z||_2 全程保持 0.0 cm（对比 Regex v3.5 与 Static π₀.₅ 冲破 2.0 cm 红线发生碰撞）。',
    cameraSpec: '20 Hz 闭环控制步 t=0..T 三轨同步遥测曲线',
  },
];

function getFilteredGalleryItems() {
  const f = appState.galleryFilter || 'all';
  if (f === 'all') return PUBLICATION_GALLERY_ITEMS;
  return PUBLICATION_GALLERY_ITEMS.filter((item) => item.categories.includes(f));
}

function figureUrlFor(item, bustCache = false) {
  const base = `./figures/${item.file}`;
  return bustCache ? `${base}?t=${Date.now()}` : base;
}

function openWelcomeOverview(scrollToGallery = false) {
  $('dashboardPane').classList.add('hidden');
  $('ideaCenterPane').classList.add('hidden');
  $('welcomePane').classList.remove('hidden');
  $('btnWelcomeBackToRun').classList.toggle('hidden', !appState.activeRunId);
  renderSimGallery();
  if (scrollToGallery) {
    $('simGalleryCard').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}
window.__openSimGallery = () => openWelcomeOverview(true);

function closeWelcomeToActiveRun() {
  if (!appState.activeRunId) return;
  $('welcomePane').classList.add('hidden');
  $('ideaCenterPane').classList.add('hidden');
  $('dashboardPane').classList.remove('hidden');
}

function renderSimGallery() {
  const grid = $('simGalleryGrid');
  const badge = $('simGalleryStatusBadge');
  if (!grid) return;

  const items = getFilteredGalleryItems();
  const simCnt = items.filter((x) => x.featuredSim).length;
  if (badge) {
    badge.textContent = `当前显示 ${items.length} / ${PUBLICATION_GALLERY_ITEMS.length} 张（含 ${simCnt} 组双摄实拍胶片）· 点击放大`;
  }

  grid.innerHTML = items
    .map(
      (item) => `
      <article class="sim-fig-card ${item.featuredSim ? 'featured-sim' : ''}" data-fig-id="${escapeHtml(item.id)}">
        <div class="sim-fig-top">
          <div class="sim-fig-venue-group">
            <span class="pill ${escapeHtml(item.venuePillClass)}">${escapeHtml(item.venue)}</span>
            <span class="mono-tag">${escapeHtml(item.tagLabel)}</span>
          </div>
          <span class="sim-fig-zoom-hint">🔍 点击高清放大</span>
        </div>
        <div class="sim-fig-stage">
          <img
            class="sim-fig-img"
            data-fig-img="${escapeHtml(item.id)}"
            src="${escapeHtml(figureUrlFor(item))}"
            alt="${escapeHtml(item.title)}"
            loading="lazy"
          />
          <div class="sim-fig-fallback hidden" data-fig-fallback="${escapeHtml(item.id)}">
            <div class="sim-fig-fallback-title">⏳ 真实物理模拟器双摄图像正在录制或同步渲染中</div>
            <div class="sim-fig-fallback-sub">
              目标文件 <code>papers/figures/${escapeHtml(item.file)}</code> 尚未就绪（${escapeHtml(item.cameraSpec)}）。录制完成后点击下方按钮即可原位刷新加载。
            </div>
            <button type="button" class="btn btn-secondary btn-sm" data-fig-retry="${escapeHtml(item.id)}">↻ 重新检测加载</button>
          </div>
        </div>
        <div class="sim-fig-body">
          <h4 class="sim-fig-title">${escapeHtml(item.title)}</h4>
          <p class="sim-fig-proof"><strong>核心实证结论：</strong>${escapeHtml(item.proof)}</p>
        </div>
      </article>`,
    )
    .join('');

  grid.querySelectorAll('.sim-fig-img').forEach((imgEl) => {
    const figId = imgEl.dataset.figImg;
    const fbEl = grid.querySelector(`[data-fig-fallback="${CSS.escape(figId)}"]`);
    imgEl.addEventListener('load', () => {
      imgEl.classList.remove('hidden');
      if (fbEl) fbEl.classList.add('hidden');
    });
    imgEl.addEventListener('error', () => {
      imgEl.classList.add('hidden');
      if (fbEl) fbEl.classList.remove('hidden');
    });
  });

  grid.querySelectorAll('[data-fig-retry]').forEach((btn) => {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const figId = btn.dataset.figRetry;
      const item = PUBLICATION_GALLERY_ITEMS.find((x) => x.id === figId);
      const imgEl = grid.querySelector(`[data-fig-img="${CSS.escape(figId)}"]`);
      const fbEl = grid.querySelector(`[data-fig-fallback="${CSS.escape(figId)}"]`);
      if (item && imgEl) {
        if (fbEl) fbEl.classList.add('hidden');
        imgEl.classList.remove('hidden');
        imgEl.src = figureUrlFor(item, true);
      }
    });
  });

  grid.querySelectorAll('.sim-fig-card').forEach((card) => {
    card.addEventListener('click', () => {
      openFigureLightbox(card.dataset.figId);
    });
  });
}

function openFigureLightbox(figId, bustCache = false) {
  const item = PUBLICATION_GALLERY_ITEMS.find((x) => x.id === figId);
  if (!item) return;
  appState.activeFigureId = item.id;

  const badge = $('figureLightboxBadge');
  badge.className = `pill ${item.venuePillClass}`;
  badge.textContent = `${item.venue} · ${item.tagLabel}`;
  $('figureLightboxTitle').textContent = item.title;

  const rawUrl = figureUrlFor(item, bustCache);
  $('figureLightboxOpenRaw').href = figureUrlFor(item, false);

  const stage = $('figureLightboxImgWrap');
  stage.innerHTML = '';
  const img = document.createElement('img');
  img.src = rawUrl;
  img.alt = item.title;

  const fallback = document.createElement('div');
  fallback.className = 'sim-fig-fallback hidden';
  fallback.innerHTML = `
    <div class="sim-fig-fallback-title">⏳ 该双摄实拍胶片 / 图表正在后台渲染中</div>
    <div class="sim-fig-fallback-sub">
      待 <code>scripts/render_sim_execution_galleries.py</code> 生成 <code>papers/figures/${escapeHtml(item.file)}</code> 后即可直接放大检视全分辨率细节。
    </div>
    <button type="button" class="btn btn-primary btn-sm">↻ 立即重试加载</button>
  `;
  const retryBtn = fallback.querySelector('button');
  if (retryBtn) {
    retryBtn.addEventListener('click', () => openFigureLightbox(item.id, true));
  }

  img.addEventListener('error', () => {
    img.classList.add('hidden');
    fallback.classList.remove('hidden');
  });
  img.addEventListener('load', () => {
    img.classList.remove('hidden');
    fallback.classList.add('hidden');
  });

  stage.appendChild(img);
  stage.appendChild(fallback);

  $('figureLightboxCaption').innerHTML = `
    <div style="margin-bottom:4px;"><strong>🎯 图表证明的核心科学结论：</strong>${escapeHtml(item.proof)}</div>
    <div class="muted" style="font-size:11.8px;"><strong>📐 采集与渲染规格：</strong>${escapeHtml(item.cameraSpec)} · 文件：<code>./figures/${escapeHtml(item.file)}</code></div>
  `;

  $('figureLightboxModal').classList.remove('hidden');
}

function stepFigureLightbox(delta) {
  const list = getFilteredGalleryItems();
  if (!list.length || !appState.activeFigureId) return;
  const idx = list.findIndex((x) => x.id === appState.activeFigureId);
  const nextIdx = idx === -1 ? 0 : (idx + delta + list.length) % list.length;
  openFigureLightbox(list[nextIdx].id);
}

function closeFigureLightbox() {
  $('figureLightboxModal').classList.add('hidden');
  appState.activeFigureId = null;
}

function bindSimGalleryEvents() {
  $('btnSimGallery').addEventListener('click', () => openWelcomeOverview(true));
  $('brandHomeTrigger').addEventListener('click', () => openWelcomeOverview(false));
  $('btnWelcomeBackToRun').addEventListener('click', closeWelcomeToActiveRun);

  $('simGalleryFilterBar').querySelectorAll('[data-gallery-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      appState.galleryFilter = btn.dataset.galleryFilter || 'all';
      $('simGalleryFilterBar')
        .querySelectorAll('[data-gallery-filter]')
        .forEach((b) => b.classList.toggle('active', b === btn));
      renderSimGallery();
    });
  });

  $('btnCloseFigureLightbox').addEventListener('click', closeFigureLightbox);
  $('figureLightboxBackdrop').addEventListener('click', closeFigureLightbox);
  $('btnFigurePrev').addEventListener('click', () => stepFigureLightbox(-1));
  $('btnFigureNext').addEventListener('click', () => stepFigureLightbox(1));

  document.addEventListener('keydown', (ev) => {
    if ($('figureLightboxModal').classList.contains('hidden')) return;
    if (ev.key === 'Escape') closeFigureLightbox();
    else if (ev.key === 'ArrowLeft') stepFigureLightbox(-1);
    else if (ev.key === 'ArrowRight') stepFigureLightbox(1);
  });
}

async function loadAndRenderBenchmarkDashboard() {
  const badge = $('benchmarkBadge');
  const chartBox = $('benchmarkPluginChart');
  const tableBox = $('benchmarkOfficialTable');
  const sacBox = $('benchmarkSacrificeBox');
  if (!chartBox || !tableBox || !sacBox) return;

  try {
    const data = await api('/api/benchmarks');
    if (badge) {
      badge.textContent = data.hasFull30LayerWanDit
        ? '已实测直插 30 层 1.42B Wan2.1-T2V-1.3B 主干 + LIBERO/MuJoCo'
        : '真实 node106 A100 实测 + 官方 LIBERO/CALVIN 榜单';
    }

    // 1. Grouped Before vs Strong-Base vs Base+Ours Plug-in Comparison Bar Chart
    const comps = data.pluginComparisons || [];
    chartBox.innerHTML = comps.length
      ? `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:12px;">` +
        comps
          .map((c) => {
            const pBase = Math.max(2, Math.min(100, (c.baseValue / c.maxScale) * 100));
            const pStrong = Math.max(2, Math.min(100, (c.strongBaseValue / c.maxScale) * 100));
            const pOurs = Math.max(2, Math.min(100, (c.oursValue / c.maxScale) * 100));
            return `
            <div style="border:1px solid var(--border);border-radius:10px;padding:12px;background:var(--surface);">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
                <span style="font-weight:700;font-size:12.5px;">${escapeHtml(c.dataset)}</span>
                <span class="pill pill-keep" style="font-size:10px;">${escapeHtml(c.track)}</span>
              </div>
              <div class="muted" style="font-size:11px;margin-bottom:8px;">${escapeHtml(c.metricLabel)} · ${escapeHtml(c.realBackbone)}</div>
              <div style="display:flex;flex-direction:column;gap:6px;font-size:11.5px;">
                <div>
                  <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                    <span class="muted">原版基线：${escapeHtml(c.baseName)}</span>
                    <strong style="font-family:var(--font-mono);">${c.baseValue}${escapeHtml(c.unit)}</strong>
                  </div>
                  <div style="height:10px;background:var(--surface-2);border-radius:4px;overflow:hidden;">
                    <div style="width:${pBase}%;height:100%;background:#94a3b8;"></div>
                  </div>
                </div>
                <div>
                  <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                    <span class="muted">强对照：${escapeHtml(c.strongBaseName)}</span>
                    <strong style="font-family:var(--font-mono);">${c.strongBaseValue}${escapeHtml(c.unit)}</strong>
                  </div>
                  <div style="height:10px;background:var(--surface-2);border-radius:4px;overflow:hidden;">
                    <div style="width:${pStrong}%;height:100%;background:#f59e0b;"></div>
                  </div>
                </div>
                <div>
                  <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                    <span style="color:var(--accent);font-weight:700;">装上我们：${escapeHtml(c.oursName)}</span>
                    <strong style="font-family:var(--font-mono);color:var(--accent);">${c.oursValue}${escapeHtml(c.unit)} (${escapeHtml(c.gainVsBase)})</strong>
                  </div>
                  <div style="height:12px;background:var(--surface-2);border-radius:4px;overflow:hidden;">
                    <div style="width:${pOurs}%;height:100%;background:var(--accent);"></div>
                  </div>
                </div>
              </div>
              <div style="margin-top:8px;padding-top:6px;border-top:1px dashed var(--border);font-size:11px;color:var(--text-muted);">
                <strong>相对强基线：</strong>${escapeHtml(c.gainVsStrong)}<br/>
                <strong>⚠️ 代价/牺牲：</strong>${escapeHtml(c.sacrifice)}
              </div>
            </div>`;
          })
          .join('') +
        `</div>`
      : '<div class="empty-hint">暂无插装对比实测记录。</div>';

    // 2. Official Top-Venue Published LIBERO & CALVIN Leaderboard (with explicit provenance!)
    const liberoRows = (data.officialLibero || [])
      .map(
        (r) => `
        <tr>
          <td><strong>${escapeHtml(r.model)}</strong></td>
          <td><span class="mono-tag">${escapeHtml(r.venue)}</span></td>
          <td>${r.spatial.toFixed(1)}%</td>
          <td>${r.object.toFixed(1)}%</td>
          <td>${r.goal.toFixed(1)}%</td>
          <td><strong>${r.long10.toFixed(1)}%</strong></td>
          <td><strong style="color:var(--accent);">${r.avg.toFixed(2)}%</strong></td>
          <td class="muted" style="font-size:11px;">${escapeHtml(r.source)}</td>
        </tr>`,
      )
      .join('');

    const calvinItems = (data.officialCalvin || [])
      .map(
        (c) => `<span class="mono-tag" style="margin-right:6px;">${escapeHtml(c.model)} (${escapeHtml(c.venue)}): <strong>Avg. Len. = ${c.avgLen} / 5.0</strong></span>`,
      )
      .join('');

    tableBox.innerHTML = `
      <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;">🏆 顶会官方论文公开榜单参考（LIBERO 四套件官方数字 · 严格区分于上方本机插装增益）</div>
      <div class="tsv-wrap">
        <table class="tsv-table">
          <thead>
            <tr>
              <th>官方模型</th><th>发表顶会</th><th>Spatial</th><th>Object</th><th>Goal</th><th>Long-10</th><th>Average</th><th>出处</th>
            </tr>
          </thead>
          <tbody>${liberoRows}</tbody>
        </table>
      </div>
      <div style="margin-top:8px;font-size:11.5px;"><strong>CALVIN (ABC→D 1000×5 链) 官方标杆：</strong> ${calvinItems}</div>
    `;

    // 3. Honest Sacrifices & Limitations Box
    const sacItems = (data.honestSacrifices || [])
      .map(
        (s) => `<li style="margin-bottom:4px;"><strong>${escapeHtml(s.category)}：</strong>${escapeHtml(s.detail)}</li>`,
      )
      .join('');
    sacBox.innerHTML = `
      <div style="border:1px solid var(--border);border-radius:8px;padding:10px 12px;background:var(--surface-2);font-size:11.8px;">
        <div style="font-weight:700;margin-bottom:5px;">⚖️ 诚实代价与牺牲评估（装上后牺牲了什么 &amp; 距官方 SOTA 终稿差距）</div>
        <ul style="margin:0 0 0 18px;padding:0;">${sacItems}</ul>
      </div>
    `;
  } catch (err) {
    chartBox.innerHTML = `<div class="empty-hint">加载基准对比仪表盘失败: ${escapeHtml(err.message)}</div>`;
  }
}

init()
  .then(() => loadAndRenderBenchmarkDashboard())
  .catch((err) => console.error('Dashboard init failed:', err));

