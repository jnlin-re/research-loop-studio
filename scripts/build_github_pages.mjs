import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { BUILTIN_TEMPLATES, getTemplateById, PROJECT_ROOT } from '../src/templates.mjs';
import { loadTasteSkillSpec } from '../src/engine/tasteSkill.mjs';
import { getBenchmarkDashboardData } from '../src/engine/benchmarkRegistry.mjs';
import { buildRunIdeaEvolution, getIdeaCatalog } from '../src/engine/ideaCatalog.mjs';
import { curatedToBibtex, enrichReferenceMetadata, listAllLiterature } from '../src/engine/curatedLiterature.mjs';
import { countdown } from '../src/submission/deadlines.mjs';
import { AGENT_ROSTER, MultiAgentCoordinator } from '../src/engine/multiAgent.mjs';
import { GitRepoManager } from '../src/engine/gitManager.mjs';
import { ResearchMemoryStore } from '../src/engine/memory.mjs';
import { StructuredLogger } from '../src/logger/structuredLogger.mjs';
import { generateRunReport } from '../src/submission/reportGenerator.mjs';
import { buildDisclosure } from '../src/submission/disclosure.mjs';
import { AutoResearchOrchestrator } from '../src/engine/orchestrator.mjs';

const PUBLIC_DIR = path.join(PROJECT_ROOT, 'public');
const RUNS_DIR = path.join(PROJECT_ROOT, 'runs');
const FIGURES_SRC_DIR = path.join(PROJECT_ROOT, 'papers', 'figures');
const DOCS_DIR = path.join(PROJECT_ROOT, 'docs');
const DOCS_FIGURES_DIR = path.join(DOCS_DIR, 'figures');

const SHOWCASE_TRACKS = [
  { templateId: 'icml2027-streaming-wam-inference', slug: 'icml2027' },
  { templateId: 'icdcs2027-edge-cloud-wam', slug: 'icdcs2027' },
  { templateId: 'ml-nano-regression', slug: 'ml' },
  { templateId: 'hybrid-search-ranker', slug: 'hybrid' },
];

// Build regexes to strip any absolute PROJECT_ROOT or Windows/POSIX user home directory paths
const escapedRootSegments = PROJECT_ROOT.split(/[\\/]+/)
  .filter(Boolean)
  .map((seg) => seg.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
const PROJECT_ROOT_RE = new RegExp(
  `(?:file:\\/\\/\\/)?${escapedRootSegments.join('[\\\\/]+')}(?:[\\\\/]+([^\\s"'\`<>|*?\\r\\n),;\\]]*))?`,
  'gi',
);
const WIN_USER_PATH_RE = /(?:file:\/\/\/)?[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s"'`<>|*?\r\n]+[\\/]+([^\s"'`<>|*?\r\n),;\]]*)/gi;
const WIN_USER_ROOT_RE = /[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s"'`<>|*?\r\n]+/gi;
const SECRET_KEY_RE = /\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b/g;

function sanitizeString(input) {
  if (typeof input !== 'string' || !input) return input;
  let out = input.replace(PROJECT_ROOT_RE, (_match, relTail) => {
    if (!relTail) return '.';
    return relTail.replace(/\\/g, '/');
  });
  out = out.replace(WIN_USER_PATH_RE, (_match, tail) => {
    const cleanTail = String(tail || '').replace(/\\/g, '/');
    const scratchIdx = cleanTail.indexOf('runs/');
    if (scratchIdx >= 0) return cleanTail.slice(scratchIdx);
    const wsIdx = cleanTail.indexOf('workspaces/');
    if (wsIdx >= 0) return cleanTail.slice(wsIdx);
    return `<local-host>/${path.posix.basename(cleanTail)}`;
  });
  out = out.replace(WIN_USER_ROOT_RE, '<local-host>');
  out = out.replace(SECRET_KEY_RE, '[REDACTED]');
  return out;
}

function sanitizePayload(value) {
  if (typeof value === 'string') return sanitizeString(value);
  if (Array.isArray(value)) return value.map((item) => sanitizePayload(item));
  if (value && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = sanitizePayload(v);
    }
    return out;
  }
  return value;
}

function truncatePatch(patchText = '', maxChars = 14000, note = '[GitHub Pages 静态快照已截断超长项目级 Diff，完整提交请查看 GitHub Commits]') {
  const s = String(patchText || '');
  if (s.length <= maxChars) return s;
  return `${s.slice(0, maxChars)}\n\n... ${note}\n`;
}

async function synthesizeCanonicalShowcaseRun() {
  const tpl = getTemplateById('icml2027-streaming-wam-inference') || BUILTIN_TEMPLATES[0];
  const timestamp = new Date().toISOString().replace(/[-:T.Z]/g, '').slice(0, 14);
  const shortId = crypto.randomBytes(2).toString('hex');
  const slug = tpl.id.split('-')[0];
  const runId = `run_${timestamp}_${slug}_${shortId}`;
  const runDir = path.join(RUNS_DIR, runId);
  fs.mkdirSync(RUNS_DIR, { recursive: true });

  console.log(`[build:pages] runs/ has no completed runs; synthesizing canonical showcase run ${runId}...`);
  const orch = new AutoResearchOrchestrator({
    runId,
    runDir,
    config: {
      title: tpl.name,
      templateId: tpl.id,
      domain: tpl.domain,
      sourceWorkspaceDir: tpl.sourceWorkspaceDir,
      editableFiles: tpl.editableFiles,
      evalCommand: tpl.evalCommand,
      metricName: tpl.metricName,
      metricJsonKey: tpl.metricJsonKey,
      direction: tpl.direction,
      maxIterations: tpl.defaultMaxIterations,
      timeoutMs: tpl.defaultTimeoutMs,
      enableOnlineResearch: false,
      autoRepair: true,
      stepDelayMs: 5,
      llm: { provider: 'builtin-local', model: 'local-autonomous-v1' },
    },
  });
  await orch.start({ stepOnly: false });
  return [{ runId, runDir, state: orch.getPublicState() }];
}

async function selectRepresentativeRuns() {
  const candidates = [];
  if (fs.existsSync(RUNS_DIR)) {
    for (const entry of fs.readdirSync(RUNS_DIR, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.name.startsWith('_')) continue;
      const runDir = path.join(RUNS_DIR, entry.name);
      const store = new ResearchMemoryStore(runDir);
      const state = store.readState();
      if (!state || state.status !== 'COMPLETED') continue;
      candidates.push({ runId: entry.name, runDir, state });
    }
  }

  candidates.sort((a, b) => String(b.state.createdAt || b.runId).localeCompare(String(a.state.createdAt || a.runId)));

  const picked = [];
  const usedIds = new Set();

  for (const track of SHOWCASE_TRACKS) {
    const tpl = getTemplateById(track.templateId);
    const minIters = tpl?.defaultMaxIterations || 4;
    const matchClean = candidates.find(
      (c) =>
        !usedIds.has(c.runId) &&
        (c.state.templateId === track.templateId || c.runId.includes(`_${track.slug}_`)) &&
        Array.isArray(c.state.iterations) &&
        c.state.iterations.length >= minIters &&
        !c.state.iterations.some((it) => it.status === 'CRASH') &&
        c.state.gitEnabled,
    );
    const matchAny =
      matchClean ||
      candidates.find(
        (c) =>
          !usedIds.has(c.runId) &&
          (c.state.templateId === track.templateId || c.runId.includes(`_${track.slug}_`)),
      );
    if (matchAny) {
      picked.push(matchAny);
      usedIds.add(matchAny.runId);
    }
  }

  if (picked.length === 0 && candidates.length > 0) {
    picked.push(...candidates.slice(0, 4));
  }

  if (picked.length === 0) {
    return synthesizeCanonicalShowcaseRun();
  }

  return picked;
}

function dehydratePaperList(papers, litKeySet) {
  if (!Array.isArray(papers)) return papers;
  return papers.map((p) => {
    if (p && p.key && litKeySet.has(p.key)) {
      const slim = { __paperKey: p.key };
      if (p.roleInIdea !== undefined) slim.roleInIdea = p.roleInIdea;
      if (p.ideaNote !== undefined) slim.ideaNote = p.ideaNote;
      return slim;
    }
    return p;
  });
}

function exportSingleRun({ runId, runDir, state }, litKeySet) {
  const store = new ResearchMemoryStore(runDir);
  const logger = new StructuredLogger(runId, runDir);
  const logs = logger.entries;

  const faultsForDetail = logs
    .filter((e) => e.fault)
    .map((e) => ({
      eventId: e.id,
      seq: e.seq,
      ts: e.ts,
      iteration: e.iteration,
      phase: e.phase,
      level: e.level,
      location: e.location,
      ...e.fault,
    }));

  const publicState = {
    ...state,
    faultCount: faultsForDetail.length,
    logCount: logs.length,
    live: false,
  };

  const detail = {
    state: publicState,
    faults: faultsForDetail,
    memoryMd: store.readMemoryMarkdown(),
    resultsTsv: store.readResultsTsv(),
    paths: {
      runDir: `runs/${runId}`,
      eventsJsonl: `runs/${runId}/events.jsonl`,
      traceLog: `runs/${runId}/trace.log`,
      memoryMd: `runs/${runId}/MEMORY.md`,
      resultsTsv: `runs/${runId}/results.tsv`,
    },
  };

  const messages = MultiAgentCoordinator.readAgentBus(runDir);
  const agents = {
    multiAgent: state.multiAgent || {
      mode: 'multi-agent',
      leadAgentId: 'lead-coordinator',
      agents: AGENT_ROSTER,
      messageCount: messages.length,
    },
    messages,
  };

  const rawIdeas = buildRunIdeaEvolution(runDir, state);
  const ideas = rawIdeas
    ? {
        ...rawIdeas,
        macroTrack: ['wam-icml', 'edge-cloud', 'ml', 'ir'].includes(state.domain) ? state.domain : 'ALL',
        macroLineage: undefined,
        activeMacroIdeas: undefined,
        iterationIdeas: (rawIdeas.iterationIdeas || []).map((step) => ({
          ...step,
          sourcePapers: dehydratePaperList(step.sourcePapers, litKeySet),
        })),
      }
    : null;
  const faults = { faults: logger.getFaults() };

  const reportRaw = generateRunReport(runDir);
  const report = {
    markdown: reportRaw.markdown,
    reportPath: `runs/${runId}/REPORT.md`,
  };

  const disclosures = {
    icml: buildDisclosure(runDir, 'icml'),
    icdcs: buildDisclosure(runDir, 'icdcs'),
  };

  const wsDir = path.join(runDir, 'workspace');
  const wsRepo = new GitRepoManager(wsDir);
  const wsStatus = wsRepo.getStatus();
  const wsHistory = wsStatus.initialized ? wsRepo.getHistory(60) : { commits: [], failedRefs: [] };
  const git = {
    status: {
      ...wsStatus,
      repoDir: `runs/${runId}/workspace`,
    },
    ...wsHistory,
  };

  const gitShow = {};
  const gitShowAliases = {};
  if (wsStatus.initialized) {
    for (const c of wsHistory.commits) {
      try {
        const shown = wsRepo.showCommit(c.sha);
        gitShow[c.sha] = {
          ref: shown.ref,
          stat: shown.stat,
          patch: truncatePatch(shown.patch, 45000),
        };
        if (c.shortSha) gitShowAliases[c.shortSha] = c.sha;
      } catch {
        // ignore unresolvable ref
      }
    }
    for (const f of wsHistory.failedRefs) {
      try {
        const shown = wsRepo.showCommit(f.ref);
        gitShow[f.ref] = {
          ref: shown.ref,
          stat: shown.stat,
          patch: truncatePatch(shown.patch, 45000),
        };
        if (f.sha) gitShowAliases[f.sha] = f.ref;
        if (f.shortSha) gitShowAliases[f.shortSha] = f.ref;
      } catch {
        // ignore unresolvable ref
      }
    }
  }

  const iterations = {};
  const iterNums = new Set([0, ...(state.iterations || []).map((it) => Number(it.iteration))]);
  for (const iterNum of iterNums) {
    const artifacts = store.readIterationArtifacts(iterNum);
    if (!artifacts) continue;
    if (Array.isArray(artifacts.research?.references)) {
      artifacts.research.references = dehydratePaperList(
        artifacts.research.references.map((r) => enrichReferenceMetadata(r)),
        litKeySet,
      );
    }
    if (artifacts.proposal && artifacts['patch.diff'] && artifacts.proposal.newCode) {
      const { newCode: _omittedNewCode, ...compactProposal } = artifacts.proposal;
      artifacts.proposal = compactProposal;
    }
    iterations[String(iterNum)] = {
      iteration: iterNum,
      artifacts,
    };
  }

  return {
    summary: publicState,
    bundle: {
      detail,
      logs,
      agents,
      ideas,
      faults,
      report,
      disclosures,
      git,
      gitShow,
      gitShowAliases,
      iterations,
    },
  };
}

function exportProjectGit() {
  const repo = new GitRepoManager(PROJECT_ROOT);
  const rawStatus = repo.getStatus();
  const commits = rawStatus.initialized ? repo.getHistory(12).commits : [];
  const projectGit = {
    status: {
      ...rawStatus,
      repoDir: '.',
      clean: true,
      changes: [],
    },
    commits,
  };

  const projectGitShow = {};
  if (rawStatus.initialized) {
    for (const c of commits.slice(0, 10)) {
      try {
        const shown = repo.showCommit(c.sha);
        projectGitShow[c.sha] = {
          ref: shown.ref,
          stat: shown.stat,
          patch: truncatePatch(shown.patch, 6000),
        };
      } catch {
        // ignore
      }
    }
  }

  return { projectGit, projectGitShow };
}

function listFilesRecursive(dir, baseDir = dir) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...listFilesRecursive(full, baseDir));
    } else {
      const st = fs.statSync(full);
      out.push({
        relPath: path.relative(baseDir, full).replace(/\\/g, '/'),
        fullPath: full,
        bytes: st.size,
      });
    }
  }
  return out.sort((a, b) => a.relPath.localeCompare(b.relPath));
}

async function main() {
  console.log('[build:pages] Building GitHub Pages static site into docs/ ...');

  fs.rmSync(DOCS_DIR, { recursive: true, force: true });
  fs.mkdirSync(DOCS_FIGURES_DIR, { recursive: true });

  // 1. Copy top-level PNG figures from papers/figures/*.png -> docs/figures/*.png (strictly non-recursive)
  const copiedFigures = [];
  if (fs.existsSync(FIGURES_SRC_DIR)) {
    const topEntries = fs
      .readdirSync(FIGURES_SRC_DIR, { withFileTypes: true })
      .filter((entry) => entry.isFile() && /\.png$/i.test(entry.name))
      .sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of topEntries) {
      fs.copyFileSync(path.join(FIGURES_SRC_DIR, entry.name), path.join(DOCS_FIGURES_DIR, entry.name));
      copiedFigures.push(`./figures/${entry.name}`);
    }
  }

  // 2. Select up to 4 representative completed runs across tracks & prepare literature lookup
  const allLiterature = listAllLiterature({ domain: 'ALL', venue: 'ALL', orgType: 'ALL', search: '' });
  const litKeySet = new Set(allLiterature.map((p) => p.key).filter(Boolean));

  const selected = await selectRepresentativeRuns();
  console.log(`[build:pages] Selected ${selected.length} showcase run(s): ${selected.map((r) => r.runId).join(', ')}`);

  const runs = [];
  const runDetails = {};
  for (const item of selected) {
    const exported = exportSingleRun(item, litKeySet);
    runs.push(exported.summary);
    runDetails[item.runId] = exported.bundle;
  }

  // 3. Export global endpoints directly from src/ modules
  const { projectGit, projectGitShow } = exportProjectGit();
  const rawIdeaCatalog = getIdeaCatalog({ track: 'ALL' });
  const dehydrateIdeaNode = (n) => ({
    ...n,
    sourcePapers: dehydratePaperList(n.sourcePapers, litKeySet),
  });
  const ideaCatalog = {
    ...rawIdeaCatalog,
    currentIdeas: (rawIdeaCatalog.currentIdeas || []).map(dehydrateIdeaNode),
    historicalIdeas: (rawIdeaCatalog.historicalIdeas || []).map(dehydrateIdeaNode),
    timeline: (rawIdeaCatalog.timeline || []).map(dehydrateIdeaNode),
  };
  const tasteSkill = loadTasteSkillSpec();
  tasteSkill.skillPath = '.agents/skills/research-taste-critic/SKILL.md';

  const rawSnapshot = {
    mode: 'github-pages-static',
    version: '2.4.0',
    generatedAt: new Date().toISOString(),
    repository: 'https://github.com/jnlin-re/research-loop-studio',
    pagesUrl: 'https://jnlin-re.github.io/research-loop-studio/',
    figures: copiedFigures,
    health: {
      ok: true,
      mode: 'github-pages-static',
      version: '2.4.0',
      git: {
        available: projectGit.status.available,
        version: projectGit.status.version,
      },
      activeRuns: 0,
    },
    projectGit,
    projectGitShow,
    templates: {
      templates: BUILTIN_TEMPLATES.map((t) => ({
        ...t,
        sourceWorkspaceDir: `workspaces/${path.basename(t.sourceWorkspaceDir)}`,
      })),
    },
    tasteSkill,
    benchmarks: getBenchmarkDashboardData(),
    ideaCatalog,
    literature: allLiterature,
    deadlines: countdown(new Date()),
    curatedBib: { bibtex: curatedToBibtex() },
    agentsRoster: { roster: AGENT_ROSTER },
    runs,
    runDetails,
  };

  // 4. Deep-sanitize all strings to guarantee zero local user paths or secrets
  const snapshot = sanitizePayload(rawSnapshot);
  const snapshotJson = JSON.stringify(snapshot);
  const snapshotPath = path.join(DOCS_DIR, 'static-snapshot.json');
  fs.writeFileSync(snapshotPath, snapshotJson, 'utf8');

  // 5. Copy & transform frontend assets for GitHub Pages subpath (/research-loop-studio/)
  const srcHtml = fs.readFileSync(path.join(PUBLIC_DIR, 'index.html'), 'utf8');
  const pagesHtml = srcHtml
    .replace(/href="\/styles\.css"/g, 'href="./styles.css"')
    .replace(
      /<script\s+src="\/app\.js"><\/script>/g,
      `  <script>window.__STATIC_SNAPSHOT_URL__ = './static-snapshot.json';</script>\n  <script src="./app.js"></script>`,
    );
  fs.writeFileSync(path.join(DOCS_DIR, 'index.html'), pagesHtml, 'utf8');
  fs.copyFileSync(path.join(PUBLIC_DIR, 'styles.css'), path.join(DOCS_DIR, 'styles.css'));
  fs.copyFileSync(path.join(PUBLIC_DIR, 'app.js'), path.join(DOCS_DIR, 'app.js'));
  fs.writeFileSync(path.join(DOCS_DIR, '.nojekyll'), '', 'utf8');

  // 6. Strict verification: size limits & zero local user paths / secrets
  const files = listFilesRecursive(DOCS_DIR);
  const totalBytes = files.reduce((acc, f) => acc + f.bytes, 0);
  const snapshotBytes = fs.statSync(snapshotPath).size;

  if (snapshotBytes > 2.5 * 1024 * 1024) {
    throw new Error(`static-snapshot.json exceeds 2.5 MB limit (${(snapshotBytes / 1024 / 1024).toFixed(2)} MB)`);
  }
  if (totalBytes > 16 * 1024 * 1024) {
    throw new Error(`docs/ directory exceeds 16.0 MB limit (${(totalBytes / 1024 / 1024).toFixed(2)} MB)`);
  }

  const forbiddenCheckRe = /(?:[A-Za-z]:[\\/]+Users[\\/]|Users[\\/]+dell|\.t3[\\/]|\bsk-[A-Za-z0-9_-]{16,})/i;
  for (const f of files) {
    if (/\.(html|css|js|json|txt|md)$/i.test(f.relPath)) {
      const content = fs.readFileSync(f.fullPath, 'utf8');
      const m = forbiddenCheckRe.exec(content);
      if (m) {
        throw new Error(`Security/Path hygiene check failed in docs/${f.relPath}: matched "${m[0]}"`);
      }
    }
  }

  console.log('\n[build:pages] Generated GitHub Pages files in docs/:');
  for (const f of files) {
    console.log(`  - docs/${f.relPath.padEnd(36, ' ')} ${(f.bytes / 1024).toFixed(2).padStart(8, ' ')} KB (${f.bytes} bytes)`);
  }
  console.log(
    `[build:pages] SUCCESS: ${files.length} files, static-snapshot.json = ${(snapshotBytes / 1024).toFixed(2)} KB, total docs/ = ${(totalBytes / 1024 / 1024).toFixed(2)} MB (0 leaked paths/secrets).`,
  );
}

main().catch((err) => {
  console.error('[build:pages] FAILED:', err);
  process.exit(1);
});
