import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { AutoResearchOrchestrator } from './src/engine/orchestrator.mjs';
import { ResearchMemoryStore } from './src/engine/memory.mjs';
import { StructuredLogger } from './src/logger/structuredLogger.mjs';
import { GitRepoManager } from './src/engine/gitManager.mjs';
import { AGENT_ROSTER, MultiAgentCoordinator } from './src/engine/multiAgent.mjs';
import { BUILTIN_TEMPLATES, getTemplateById, PROJECT_ROOT } from './src/templates.mjs';
import { countdown } from './src/submission/deadlines.mjs';
import { verifyBibtex } from './src/submission/bibVerifier.mjs';
import { buildDisclosure } from './src/submission/disclosure.mjs';
import { generateRunReport } from './src/submission/reportGenerator.mjs';
import { curatedToBibtex, enrichReferenceMetadata, listAllLiterature } from './src/engine/curatedLiterature.mjs';
import {
  buildRunIdeaEvolution,
  createCustomIdeaAndScore,
  deleteCustomPersistedIdea,
  evolveIdeaAndPersist,
  getIdeaById,
  getIdeaCatalog,
} from './src/engine/ideaCatalog.mjs';
import { evaluateIdeaTaste, loadTasteSkillSpec } from './src/engine/tasteSkill.mjs';
import { getBenchmarkDashboardData } from './src/engine/benchmarkRegistry.mjs';
import { ResearchAgentClient } from './src/engine/llmClient.mjs';
import { surveyLiterature } from './src/engine/researchTools.mjs';

export const APP_VERSION = '2.4.0';
const SERVER_STARTED_AT = new Date().toISOString();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, 'public');
const FIGURES_DIR = path.join(PROJECT_ROOT, 'papers', 'figures');
const RUNS_DIR = path.join(PROJECT_ROOT, 'runs');
fs.mkdirSync(RUNS_DIR, { recursive: true });

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.pdf': 'application/pdf',
  '.txt': 'text/plain; charset=utf-8',
};

const activeOrchestrators = new Map();
const sseClients = new Map(); // runId -> Set<res>

function broadcastSse(runId, eventName, payload) {
  const clients = sseClients.get(runId);
  if (!clients || clients.size === 0) return;
  const msg = `event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`;
  for (const res of clients) {
    try {
      res.write(msg);
    } catch {
      clients.delete(res);
    }
  }
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

async function readBodyJson(req) {
  return new Promise((resolve, reject) => {
    let raw = '';
    req.on('data', (chunk) => {
      raw += chunk.toString('utf8');
      if (raw.length > 2_000_000) {
        reject(new Error('Payload too large'));
      }
    });
    req.on('end', () => {
      if (!raw.trim()) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch (err) {
        reject(new Error(`Invalid JSON body: ${err.message}`));
      }
    });
    req.on('error', reject);
  });
}

function listAllRuns() {
  const items = new Map();

  // 1. Read persisted runs from disk
  if (fs.existsSync(RUNS_DIR)) {
    for (const entry of fs.readdirSync(RUNS_DIR, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const runDir = path.join(RUNS_DIR, entry.name);
      const store = new ResearchMemoryStore(runDir);
      const state = store.readState();
      if (state) {
        const logs = StructuredLogger.readRunLogs(runDir);
        const faultCount = logs.filter((e) => e.fault).length;
        items.set(entry.name, {
          ...state,
          faultCount,
          logCount: logs.length,
          live: false,
        });
      }
    }
  }

  // 2. Overlay live in-memory orchestrators
  for (const [runId, orch] of activeOrchestrators.entries()) {
    items.set(runId, {
      ...orch.getPublicState(),
      live: true,
    });
  }

  return [...items.values()].sort((a, b) => String(b.createdAt || '').localeCompare(String(a.createdAt || '')));
}

function removeDirForce(targetDir) {
  if (!fs.existsSync(targetDir)) return;
  const makeWritable = (p) => {
    try {
      const st = fs.lstatSync(p);
      if (st.isDirectory()) {
        for (const entry of fs.readdirSync(p)) {
          makeWritable(path.join(p, entry));
        }
      }
      fs.chmodSync(p, 0o666);
    } catch {
      // ignore
    }
  };
  makeWritable(targetDir);
  fs.rmSync(targetDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 80 });
}

function getRunContext(runId) {
  const safeId = path.basename(runId);
  const runDir = path.join(RUNS_DIR, safeId);
  const orch = activeOrchestrators.get(safeId) || null;
  if (!orch && !fs.existsSync(runDir)) return null;
  const store = orch ? orch.memory : new ResearchMemoryStore(runDir);
  return { runId: safeId, runDir, orch, store };
}

function createRun(body) {
  const template = body.templateId ? getTemplateById(body.templateId) : null;
  const timestamp = new Date().toISOString().replace(/[-:T.Z]/g, '').slice(0, 14);
  const shortId = crypto.randomBytes(2).toString('hex');
  const slug = template ? template.id.split('-')[0] : 'custom';
  const runId = `run_${timestamp}_${slug}_${shortId}`;
  const runDir = path.join(RUNS_DIR, runId);

  const sourceWorkspaceDir = body.sourceWorkspaceDir || template?.sourceWorkspaceDir;
  if (!sourceWorkspaceDir || !fs.existsSync(sourceWorkspaceDir)) {
    throw new Error(`Workspace directory not found: ${sourceWorkspaceDir}`);
  }

  const config = {
    title: body.title || template?.name || `Custom AutoResearch (${runId})`,
    templateId: template?.id || 'custom',
    domain: body.domain || template?.domain || 'general',
    sourceWorkspaceDir,
    editableFiles: Array.isArray(body.editableFiles) && body.editableFiles.length
      ? body.editableFiles
      : template?.editableFiles || ['model.mjs'],
    evalCommand: body.evalCommand || template?.evalCommand || 'node eval.mjs',
    metricName: body.metricName || template?.metricName || 'primary_metric',
    metricJsonKey: body.metricJsonKey || template?.metricJsonKey || 'primary_metric',
    metricRegex: body.metricRegex || null,
    direction: body.direction || template?.direction || 'minimize',
    maxIterations: Math.max(1, Math.min(50, Number(body.maxIterations || template?.defaultMaxIterations || 6))),
    timeoutMs: Math.max(1000, Math.min(300000, Number(body.timeoutMs || template?.defaultTimeoutMs || 15000))),
    targetMetric: body.targetMetric !== undefined && body.targetMetric !== '' ? Number(body.targetMetric) : null,
    enableOnlineResearch: body.enableOnlineResearch !== false,
    autoRepair: body.autoRepair !== false,
    stepDelayMs: body.stepDelayMs !== undefined ? Number(body.stepDelayMs) : 220,
    llm: {
      provider: body.llm?.provider || 'builtin-local',
      baseUrl: body.llm?.baseUrl || 'https://api.openai.com/v1',
      apiKey: body.llm?.apiKey || '',
      model: body.llm?.model || (body.llm?.provider && body.llm.provider !== 'builtin-local' ? 'gpt-4o-mini' : 'local-autonomous-v1'),
    },
    subAgentLlm: body.subAgentLlm && body.subAgentLlm.provider
      ? {
          provider: body.subAgentLlm.provider,
          baseUrl: body.subAgentLlm.baseUrl || body.llm?.baseUrl || 'https://api.openai.com/v1',
          apiKey: body.subAgentLlm.apiKey || body.llm?.apiKey || '',
          model: body.subAgentLlm.model || 'gpt-4o-mini',
        }
      : null,
  };

  const orch = new AutoResearchOrchestrator({ runId, runDir, config });
  activeOrchestrators.set(runId, orch);

  orch.on('state', (state) => broadcastSse(runId, 'state', state));
  orch.on('log', (entry) => broadcastSse(runId, 'log', entry));
  orch.on('agents', (snap) => broadcastSse(runId, 'agents', snap));
  orch.on('agent_message', (msg) => broadcastSse(runId, 'agent_message', msg));

  if (body.autoStart !== false) {
    orch.start({ stepOnly: Boolean(body.stepOnly) });
  }

  return orch;
}

export function createServer() {
  const server = http.createServer(async (req, res) => {
    try {
      const parsedUrl = new URL(req.url, `http://${req.headers.host || '127.0.0.1'}`);
      const pathname = parsedUrl.pathname;
      const method = req.method || 'GET';

      // -------------------- API ROUTES --------------------
      if (pathname === '/api/health' && method === 'GET') {
        const gitInfo = GitRepoManager.getGitInfo(true);
        return sendJson(res, 200, {
          ok: true,
          version: APP_VERSION,
          startedAt: SERVER_STARTED_AT,
          pid: process.pid,
          nodeVersion: process.version,
          git: gitInfo,
          activeRuns: activeOrchestrators.size,
        });
      }

      // Project Root Git Management APIs
      if (pathname === '/api/project/git' && method === 'GET') {
        const repo = new GitRepoManager(PROJECT_ROOT);
        const status = repo.getStatus();
        const history = status.initialized ? repo.getHistory(30) : { commits: [], failedRefs: [] };
        return sendJson(res, 200, { status, commits: history.commits });
      }

      if (pathname === '/api/project/git/init' && method === 'POST') {
        const repo = new GitRepoManager(PROJECT_ROOT);
        const status = repo.init({ branch: 'main' });
        return sendJson(res, 200, { ok: true, status });
      }

      if (pathname === '/api/project/git/commit' && method === 'POST') {
        const body = await readBodyJson(req);
        const msg = String(body.message || '').trim() || `chore: checkpoint ${new Date().toISOString()}`;
        const repo = new GitRepoManager(PROJECT_ROOT);
        if (!repo.isGitRepo()) repo.init({ branch: 'main' });
        const commit = repo.commitAll(msg);
        return sendJson(res, 200, {
          ok: true,
          committed: Boolean(commit),
          commit,
          status: repo.getStatus(),
        });
      }

      if (pathname === '/api/project/git/show' && method === 'GET') {
        const ref = parsedUrl.searchParams.get('ref');
        const repo = new GitRepoManager(PROJECT_ROOT);
        const detail = repo.showCommit(ref);
        return sendJson(res, 200, detail);
      }

      if (pathname === '/api/templates' && method === 'GET') {
        return sendJson(res, 200, { templates: BUILTIN_TEMPLATES });
      }

      // ---------------- Research Idea Evolution, Taste Sub-Agent & Literature Provenance ----------------
      if (pathname === '/api/taste/skill' && method === 'GET') {
        return sendJson(res, 200, loadTasteSkillSpec());
      }
      if (pathname === '/api/benchmarks' && method === 'GET') {
        return sendJson(res, 200, getBenchmarkDashboardData());
      }
      if (pathname === '/api/ideas' && method === 'GET') {
        const track = parsedUrl.searchParams.get('track') || 'ALL';
        return sendJson(res, 200, getIdeaCatalog({ track }));
      }
      if (pathname === '/api/ideas/custom' && method === 'POST') {
        const body = await readBodyJson(req);
        const llmClient = body.llm?.provider ? new ResearchAgentClient(body.llm) : null;
        const created = await createCustomIdeaAndScore(body, { llmClient });
        return sendJson(res, 201, { idea: created, catalog: getIdeaCatalog({ track: 'ALL' }) });
      }
      const customDelMatch = pathname.match(/^\/api\/ideas\/custom\/([^/]+)$/);
      if (customDelMatch && method === 'DELETE') {
        const removed = deleteCustomPersistedIdea(decodeURIComponent(customDelMatch[1]));
        if (!removed) return sendJson(res, 404, { error: '仅可删除动态生成的自定义/迭代 Idea 节点' });
        return sendJson(res, 200, { ok: true, catalog: getIdeaCatalog({ track: 'ALL' }) });
      }
      const ideaReviewMatch = pathname.match(/^\/api\/ideas\/([^/]+)\/review$/);
      if (ideaReviewMatch && method === 'POST') {
        const ideaId = decodeURIComponent(ideaReviewMatch[1]);
        const idea = getIdeaById(ideaId);
        if (!idea) return sendJson(res, 404, { error: `Idea not found: ${ideaId}` });
        const body = await readBodyJson(req);
        const llmClient = body.llm?.provider ? new ResearchAgentClient(body.llm) : null;
        const review = await evaluateIdeaTaste(idea, { llmClient, forceRecompute: Boolean(body.forceRecompute) });
        return sendJson(res, 200, { ideaId, review });
      }
      const ideaIterMatch = pathname.match(/^\/api\/ideas\/([^/]+)\/iterate$/);
      if (ideaIterMatch && method === 'POST') {
        const ideaId = decodeURIComponent(ideaIterMatch[1]);
        const body = await readBodyJson(req);
        const llmClient = body.llm?.provider ? new ResearchAgentClient(body.llm) : null;
        const result = await evolveIdeaAndPersist(ideaId, {
          userGuidance: body.userGuidance || '',
          llmClient,
        });
        return sendJson(res, 201, { ...result, catalog: getIdeaCatalog({ track: body.track || 'ALL' }) });
      }
      const ideaDetailMatch = pathname.match(/^\/api\/ideas\/([^/]+)$/);
      if (ideaDetailMatch && method === 'GET') {
        const idea = getIdeaById(decodeURIComponent(ideaDetailMatch[1]));
        if (!idea) return sendJson(res, 404, { error: 'Idea not found' });
        return sendJson(res, 200, { idea });
      }
      if (pathname === '/api/literature' && method === 'GET') {
        const papers = listAllLiterature({
          domain: parsedUrl.searchParams.get('domain') || 'ALL',
          venue: parsedUrl.searchParams.get('venue') || 'ALL',
          orgType: parsedUrl.searchParams.get('orgType') || 'ALL',
          search: parsedUrl.searchParams.get('search') || '',
        });
        return sendJson(res, 200, { count: papers.length, papers });
      }
      if (pathname === '/api/literature/survey' && method === 'POST') {
        const body = await readBodyJson(req);
        const result = await surveyLiterature({
          query: String(body.query || ''),
          domain: body.domain || 'ALL',
          online: body.online !== false,
        });
        return sendJson(res, 200, result);
      }

      // ---------------- 2027 venue submission compliance ----------------
      if (pathname === '/api/submission/deadlines' && method === 'GET') {
        return sendJson(res, 200, countdown(new Date()));
      }
      if (pathname === '/api/submission/curated-bib' && method === 'GET') {
        return sendJson(res, 200, { bibtex: curatedToBibtex() });
      }
      if (pathname === '/api/submission/bib/verify' && method === 'POST') {
        const body = await readBodyJson(req);
        if (!String(body.bibtex || '').trim()) return sendJson(res, 400, { error: 'bibtex is empty' });
        const report = await verifyBibtex(String(body.bibtex), { offline: Boolean(body.offline) });
        return sendJson(res, 200, report);
      }
      if (pathname === '/api/submission/disclosure' && method === 'GET') {
        const runId = path.basename(parsedUrl.searchParams.get('runId') || '');
        const venue = parsedUrl.searchParams.get('venue') === 'icdcs' ? 'icdcs' : 'icml';
        const runDir = path.join(RUNS_DIR, runId);
        if (!runId || !fs.existsSync(runDir)) return sendJson(res, 404, { error: `Run not found: ${runId}` });
        return sendJson(res, 200, buildDisclosure(runDir, venue));
      }

      if (pathname === '/api/agents/roster' && method === 'GET') {
        return sendJson(res, 200, { roster: AGENT_ROSTER });
      }

      if (pathname === '/api/runs' && method === 'GET') {
        return sendJson(res, 200, { runs: listAllRuns() });
      }

      if (pathname === '/api/runs' && method === 'POST') {
        const body = await readBodyJson(req);
        const orch = createRun(body);
        return sendJson(res, 201, { runId: orch.runId, state: orch.getPublicState() });
      }

      // Match /api/runs/:runId/...
      const runMatch = pathname.match(/^\/api\/runs\/([^/]+)(?:\/(.*))?$/);
      if (runMatch) {
        const runId = decodeURIComponent(runMatch[1]);
        const sub = runMatch[2] || '';
        const ctx = getRunContext(runId);
        if (!ctx) return sendJson(res, 404, { error: `Run not found: ${runId}` });

        // GET /api/runs/:runId
        if (sub === '' && method === 'GET') {
          const state = ctx.orch ? ctx.orch.getPublicState() : ctx.store.readState();
          const logs = ctx.orch ? ctx.orch.logger.entries : StructuredLogger.readRunLogs(ctx.runDir);
          const faults = logs.filter((e) => e.fault).map((e) => ({
            eventId: e.id,
            seq: e.seq,
            ts: e.ts,
            iteration: e.iteration,
            phase: e.phase,
            level: e.level,
            location: e.location,
            ...e.fault,
          }));
          return sendJson(res, 200, {
            state: { ...state, faultCount: faults.length, logCount: logs.length, live: Boolean(ctx.orch) },
            faults,
            memoryMd: ctx.store.readMemoryMarkdown(),
            resultsTsv: ctx.store.readResultsTsv(),
            paths: {
              runDir: ctx.runDir,
              eventsJsonl: path.join(ctx.runDir, 'events.jsonl'),
              traceLog: path.join(ctx.runDir, 'trace.log'),
              memoryMd: ctx.store.memoryMdPath,
              resultsTsv: ctx.store.tsvPath,
            },
          });
        }

        // DELETE /api/runs/:runId — Remove a completed/stopped historical run
        if (sub === '' && method === 'DELETE') {
          if (ctx.orch && ctx.orch.state.status === 'RUNNING') {
            return sendJson(res, 409, { error: '运行中的任务无法直接删除，请先点击停止。' });
          }
          activeOrchestrators.delete(ctx.runId);
          sseClients.delete(ctx.runId);
          removeDirForce(ctx.runDir);
          return sendJson(res, 200, { ok: true, deleted: ctx.runId });
        }

        // GET /api/runs/:runId/report — Generate & return publication-ready REPORT.md
        if (sub === 'report' && method === 'GET') {
          const report = generateRunReport(ctx.runDir);
          return sendJson(res, 200, report);
        }

        // GET /api/runs/:runId/ideas — Macro idea lineage + dynamic per-iteration hypothesis evolution
        if (sub === 'ideas' && method === 'GET') {
          const liveState = ctx.orch ? ctx.orch.getPublicState() : null;
          const evolution = buildRunIdeaEvolution(ctx.runDir, liveState);
          if (!evolution) return sendJson(res, 404, { error: `Run state not found: ${runId}` });
          return sendJson(res, 200, evolution);
        }

        // Control endpoints: start / pause / step / stop
        if (['start', 'pause', 'step', 'stop'].includes(sub) && method === 'POST') {
          if (!ctx.orch) {
            return sendJson(res, 409, { error: 'This historical run is not attached to a live orchestrator. Create a new run to execute.' });
          }
          if (sub === 'start') ctx.orch.start({ stepOnly: false });
          else if (sub === 'step') ctx.orch.start({ stepOnly: true });
          else if (sub === 'pause') ctx.orch.pause();
          else if (sub === 'stop') ctx.orch.stop();
          return sendJson(res, 200, { ok: true, state: ctx.orch.getPublicState() });
        }

        // GET /api/runs/:runId/iterations/:iter
        const iterMatch = sub.match(/^iterations\/(\d+)$/);
        if (iterMatch && method === 'GET') {
          const iterNum = Number(iterMatch[1]);
          const artifacts = ctx.store.readIterationArtifacts(iterNum);
          if (!artifacts) return sendJson(res, 404, { error: `Artifacts for iteration ${iterNum} not found` });
          if (Array.isArray(artifacts.research?.references)) {
            artifacts.research.references = artifacts.research.references.map((r) => enrichReferenceMetadata(r));
          }
          return sendJson(res, 200, { iteration: iterNum, artifacts });
        }

        // GET /api/runs/:runId/logs
        if (sub === 'logs' && method === 'GET') {
          const queryOpts = {
            level: parsedUrl.searchParams.get('level') || null,
            phase: parsedUrl.searchParams.get('phase') || null,
            agentId: parsedUrl.searchParams.get('agentId') || null,
            iteration: parsedUrl.searchParams.get('iteration'),
            search: parsedUrl.searchParams.get('search') || null,
            onlyFaults: parsedUrl.searchParams.get('onlyFaults') === 'true',
            limit: Number(parsedUrl.searchParams.get('limit') || 600),
          };
          const logger = ctx.orch ? ctx.orch.logger : new StructuredLogger(ctx.runId, ctx.runDir);
          const entries = logger.query(queryOpts);
          return sendJson(res, 200, { total: logger.entries.length, filtered: entries.length, entries });
        }

        // GET /api/runs/:runId/agents — Multi-agent topology state & message bus
        if (sub === 'agents' && method === 'GET') {
          const state = ctx.orch ? ctx.orch.getPublicState() : ctx.store.readState();
          const messages = ctx.orch
            ? ctx.orch.coordinator.messages
            : MultiAgentCoordinator.readAgentBus(ctx.runDir);
          return sendJson(res, 200, {
            multiAgent: state?.multiAgent || { mode: 'multi-agent', leadAgentId: 'lead-coordinator', agents: AGENT_ROSTER, messageCount: messages.length },
            messages,
          });
        }

        // GET /api/runs/:runId/faults
        if (sub === 'faults' && method === 'GET') {
          const logger = ctx.orch ? ctx.orch.logger : new StructuredLogger(ctx.runId, ctx.runDir);
          return sendJson(res, 200, { faults: logger.getFaults() });
        }

        // GET /api/runs/:runId/git — Experiment workspace Git repo status, commits & archived failed refs
        if (sub === 'git' && method === 'GET') {
          const wsDir = path.join(ctx.runDir, 'workspace');
          const repo = new GitRepoManager(wsDir);
          const status = repo.getStatus();
          const history = status.initialized ? repo.getHistory(60) : { commits: [], failedRefs: [] };
          return sendJson(res, 200, { status, ...history });
        }

        // GET /api/runs/:runId/git/show?ref=... — Inspect full git show diff of any commit or failed ref
        if (sub === 'git/show' && method === 'GET') {
          const ref = parsedUrl.searchParams.get('ref');
          const wsDir = path.join(ctx.runDir, 'workspace');
          const repo = new GitRepoManager(wsDir);
          const detail = repo.showCommit(ref);
          return sendJson(res, 200, detail);
        }

        // GET /api/runs/:runId/events (SSE)
        if (sub === 'events' && method === 'GET') {
          res.writeHead(200, {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache, no-transform',
            Connection: 'keep-alive',
          });
          res.write(': connected\n\n');

          if (!sseClients.has(ctx.runId)) sseClients.set(ctx.runId, new Set());
          sseClients.get(ctx.runId).add(res);

          // Send initial state snapshot immediately
          const initState = ctx.orch ? ctx.orch.getPublicState() : ctx.store.readState();
          if (initState) {
            res.write(`event: state\ndata: ${JSON.stringify(initState)}\n\n`);
          }

          const heartbeat = setInterval(() => {
            try {
              res.write(`: ping ${Date.now()}\n\n`);
            } catch {
              clearInterval(heartbeat);
            }
          }, 15000);

          req.on('close', () => {
            clearInterval(heartbeat);
            sseClients.get(ctx.runId)?.delete(res);
          });
          return;
        }
      }

      // -------------------- PUBLICATION & SIMULATOR FIGURES --------------------
      const figMatch = pathname.match(/^\/figures\/([^/]+)$/);
      if (figMatch && (method === 'GET' || method === 'HEAD')) {
        const rawName = decodeURIComponent(figMatch[1]);
        const safeName = path.basename(rawName);
        const ext = path.extname(safeName).toLowerCase();
        if (safeName !== rawName || !['.png', '.pdf'].includes(ext)) {
          return sendJson(res, 404, { error: 'Not Found' });
        }
        const resolvedFiguresRoot = path.resolve(FIGURES_DIR);
        const figPath = path.resolve(resolvedFiguresRoot, safeName);
        if (
          !figPath.startsWith(resolvedFiguresRoot + path.sep) ||
          !fs.existsSync(figPath) ||
          !fs.statSync(figPath).isFile()
        ) {
          return sendJson(res, 404, { error: 'Not Found' });
        }
        res.writeHead(200, {
          'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
          'Cache-Control': 'no-cache',
        });
        if (method === 'HEAD') {
          res.end();
          return;
        }
        fs.createReadStream(figPath).pipe(res);
        return;
      }

      // -------------------- STATIC FILES --------------------
      let relFile = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
      const fullPath = path.resolve(PUBLIC_DIR, relFile);
      if (!fullPath.startsWith(PUBLIC_DIR) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        return sendJson(res, 404, { error: 'Not Found' });
      }
      const ext = path.extname(fullPath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
      fs.createReadStream(fullPath).pipe(res);
    } catch (err) {
      sendJson(res, 500, { error: err.message || 'Internal Server Error' });
    }
  });

  return server;
}

// Start server when run directly
const isDirect = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirect) {
  process.on('uncaughtException', (err) => {
    console.error('[AutoResearch Server] Uncaught Exception (guarded):', err);
  });
  process.on('unhandledRejection', (reason) => {
    console.error('[AutoResearch Server] Unhandled Rejection (guarded):', reason);
  });

  let port = Number(process.env.PORT || 4173);
  const host = process.env.HOST || '127.0.0.1';
  const server = createServer();
  let retries = 0;

  server.on('error', (err) => {
    if (err.code === 'EADDRINUSE' && retries < 10) {
      retries += 1;
      const nextPort = port + 1;
      console.warn(`[AutoResearch Server] 端口 ${port} 已被占用，自动切换至端口 ${nextPort}...`);
      port = nextPort;
      setTimeout(() => server.listen(port, host), 150);
      return;
    }
    console.error('[AutoResearch Server] 启动失败:', err.message);
    process.exit(1);
  });

  server.listen(port, host, () => {
    console.log(`\n=============================================================`);
    console.log(`  AutoResearch Loop Studio v${APP_VERSION} 已启动!`);
    console.log(`  可视化控制台: http://${host}:${port}`);
    console.log(`  日志与实验目录: ${RUNS_DIR}`);
    console.log(`=============================================================\n`);
  });
}

