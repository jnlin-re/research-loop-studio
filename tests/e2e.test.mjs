import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createServer } from '../server.mjs';
import { ExperimentSandbox } from '../src/engine/sandbox.mjs';
import { getTemplateById, PROJECT_ROOT } from '../src/templates.mjs';
import { reviewCodeRisks } from '../src/engine/criticRules.mjs';
import { parseBibtex, verifyBibtex } from '../src/submission/bibVerifier.mjs';
import { aoeDeadlineMs, countdown } from '../src/submission/deadlines.mjs';

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitForRunCompletion(baseUrl, runId, timeoutMs = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const res = await fetch(`${baseUrl}/api/runs/${runId}`);
    const data = await res.json();
    if (['COMPLETED', 'FAILED', 'STOPPED'].includes(data.state.status)) {
      return data;
    }
    await sleep(150);
  }
  throw new Error(`Timed out waiting for run ${runId}`);
}

async function runTests() {
  console.log('1. Testing sandbox editable-file guardrail...');
  const tmpSandboxDir = path.join(PROJECT_ROOT, 'runs', '_test_sandbox_guard');
  const mlTpl = getTemplateById('ml-nano-regression');
  const sb = new ExperimentSandbox({
    sourceWorkspaceDir: mlTpl.sourceWorkspaceDir,
    runWorkspaceDir: tmpSandboxDir,
    editableFiles: ['model.mjs'],
  });
  sb.prepare();
  let guardTriggered = false;
  try {
    sb.applyPatch('eval.mjs', '// hacked');
  } catch (err) {
    guardTriggered = /SANDBOX_VIOLATION/.test(err.message);
  }
  assert.equal(guardTriggered, true, 'Sandbox must block edits to immutable eval.mjs');
  fs.rmSync(tmpSandboxDir, { recursive: true, force: true });
  console.log('   PASS: Sandbox boundary guardrail enforced.');

  console.log('2. Starting HTTP + SSE server on ephemeral port...');
  const server = createServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  console.log(`   Server listening at ${baseUrl}`);

  try {
    // Check static dashboard & Light Mode default + API
    const htmlRes = await fetch(`${baseUrl}/`);
    assert.equal(htmlRes.status, 200);
    const html = await htmlRes.text();
    assert.ok(html.includes('AutoResearch Loop Studio'), 'Dashboard HTML should render');
    assert.ok(html.includes('data-theme="light"'), 'Dashboard should default to Light Mode');

    // Check Project Root Git API
    const projGitRes = await fetch(`${baseUrl}/api/project/git`);
    assert.equal(projGitRes.status, 200);
    const projGit = await projGitRes.json();
    assert.equal(projGit.status.available, true, 'Git executable must be detected');
    assert.equal(projGit.status.initialized, true, 'Project root must be an initialized Git repo');
    console.log(`   Project Git verified: ${projGit.status.branch} @ ${projGit.status.shortSha} (${projGit.status.version})`);

    const tplRes = await fetch(`${baseUrl}/api/templates`);
    const { templates } = await tplRes.json();
    assert.equal(templates.length, 4, 'Should expose 4 built-in templates (2 legacy + ICML 2027 + ICDCS 2027 tracks)');

    const rosterRes = await fetch(`${baseUrl}/api/agents/roster`);
    const { roster } = await rosterRes.json();
    assert.equal(roster.length, 6, 'Should expose 1 lead + 5 sub-agents roster');

    // 3. Run full 6-iteration ML closed loop
    console.log('3. Executing full 6-iteration ML closed-loop AutoResearch...');
    const mlCreate = await fetch(`${baseUrl}/api/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        templateId: 'ml-nano-regression',
        maxIterations: 6,
        enableOnlineResearch: false,
        stepDelayMs: 10,
        autoStart: true,
      }),
    });
    assert.equal(mlCreate.status, 201);
    const { runId: mlRunId } = await mlCreate.json();

    const mlResult = await waitForRunCompletion(baseUrl, mlRunId);
    assert.equal(mlResult.state.status, 'COMPLETED', `Expected COMPLETED, got ${mlResult.state.status}`);
    assert.equal(mlResult.state.iterations.length, 6, 'Should complete 6 iterations');

    console.log(
      `   ML Metrics: Baseline val_mse=${mlResult.state.baselineMetric} -> Best val_mse=${mlResult.state.bestMetric} (Iter #${mlResult.state.bestIteration})`,
    );
    assert.ok(
      mlResult.state.bestMetric < mlResult.state.baselineMetric * 0.1,
      `Expected >90% MSE reduction, got ${mlResult.state.baselineMetric} -> ${mlResult.state.bestMetric}`,
    );

    const mlStatuses = mlResult.state.iterations.map((i) => i.status);
    console.log(`   ML Iteration statuses: ${mlStatuses.join(', ')}`);
    assert.ok(mlStatuses.includes('KEEP'), 'Should have KEEP iterations');
    assert.ok(mlStatuses.includes('CRASH'), 'Should capture & recover from numerical explosion CRASH');
    assert.ok(mlStatuses.includes('DISCARD'), 'Should capture & rollback over-regularization DISCARD');

    // Verify structured fault diagnostics
    const faultCategories = mlResult.faults.map((f) => f.category);
    console.log(`   ML Fault categories localized: ${faultCategories.join(', ')}`);
    assert.ok(faultCategories.includes('NUMERICAL_INSTABILITY'), 'Should classify NaN/explosion as NUMERICAL_INSTABILITY');
    assert.ok(faultCategories.includes('METRIC_REGRESSION'), 'Should classify regression as METRIC_REGRESSION');

    // Verify per-iteration artifacts & diffs
    const iter3Res = await fetch(`${baseUrl}/api/runs/${mlRunId}/iterations/3`);
    const iter3 = await iter3Res.json();
    assert.ok(iter3.artifacts['patch.diff'], 'Iter 3 must contain unified diff');
    const iter3Output = `${iter3.artifacts['experiment_stdout.log'] || ''}\n${iter3.artifacts['experiment_stderr.log'] || ''}`;
    assert.ok(/Infinity|NaN|Numerical instability/i.test(iter3Output), 'Iter 3 output should capture numerical explosion evidence');

    // Verify Git Ratchet commits & archived failed refs in experiment workspace
    assert.equal(mlResult.state.gitEnabled, true, 'ML run must enable Git Ratchet');
    assert.ok(mlResult.state.gitBranch?.startsWith('autoresearch/'), 'ML run must use dedicated autoresearch/* branch');
    const mlGitRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/git`);
    const mlGit = await mlGitRes.json();
    assert.equal(mlGit.status.clean, true, 'Experiment Git working tree must be clean after Ratchet rollbacks');
    assert.equal(mlGit.commits.length, 5, 'Should have 1 baseline + 4 KEEP commits on champion branch');
    assert.equal(mlGit.failedRefs.length, 2, 'Should archive 1 CRASH + 1 DISCARD under refs/autoresearch/failed/*');
    const crashRef = mlGit.failedRefs.find((r) => r.kind === 'CRASH');
    assert.ok(crashRef, 'Should have archived CRASH Git ref');
    const gitShowRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/git/show?ref=${encodeURIComponent(crashRef.ref)}`);
    const gitShow = await gitShowRes.json();
    assert.ok(gitShow.patch.includes('high-order-poly-sgd') || gitShow.patch.includes('z[i] ** 5'), 'git show on archived CRASH ref should show failed patch');
    console.log(`   ML Git Ratchet verified: ${mlGit.commits.length} champion commits + ${mlGit.failedRefs.length} archived failed refs (clean working tree)`);

    // Verify Multi-Agent coordination, parallel dispatch, Critic pre-flight warnings & Message Bus
    const mlAgentsRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/agents`);
    const mlAgents = await mlAgentsRes.json();
    assert.equal(mlAgents.multiAgent.agents.length, 6, 'Run should track all 6 coordinated agents');
    const critic = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-critic');
    const researcher = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-researcher');
    const diagnostician = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-diagnostician');
    assert.equal(researcher.calls, 6, 'Sub-researcher must be dispatched 6 times');
    assert.equal(diagnostician.calls, 6, 'Sub-diagnostician must be dispatched 6 times in parallel');
    assert.ok(critic.warnings >= 2, `Sub-critic should flag >=2 pre-flight risks (Iter 3 & 5), got ${critic.warnings}`);
    assert.ok(mlAgents.messages.length >= 60, `Agent Message Bus should record full lead<->subagent traffic, got ${mlAgents.messages.length}`);

    // Verify per-agent log filter
    const criticLogsRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/logs?agentId=sub-critic`);
    const criticLogs = await criticLogsRes.json();
    assert.ok(criticLogs.entries.length >= 6, 'Per-agent log query should return sub-critic entries');
    assert.ok(mlResult.faults.every((f) => f.responsibleAgent === 'sub-engineer'), 'Faults should attribute responsibleAgent');
    console.log(
      `   ML Multi-Agent verified: 1 Lead + 5 Sub-Agents, ${mlAgents.messages.length} bus messages, Critic flagged ${critic.warnings} pre-flight warnings`,
    );

    // Verify logs query API
    const logsRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/logs?onlyFaults=true`);
    const logsData = await logsRes.json();
    assert.ok(logsData.entries.length >= 2, 'Fault-filtered log query should return crash & regression faults');
    assert.ok(fs.existsSync(mlResult.paths.eventsJsonl), 'events.jsonl must exist on disk');
    assert.ok(fs.existsSync(mlResult.paths.traceLog), 'trace.log must exist on disk');
    assert.ok(mlResult.memoryMd.includes('Confirmed Improvements'), 'MEMORY.md must be populated');
    assert.ok(mlResult.resultsTsv.includes('KEEP'), 'results.tsv must record ratchet decisions');

    // 4. Run full 4-iteration IR closed loop
    console.log('4. Executing full 4-iteration Hybrid Search Ranker (IR) closed-loop AutoResearch...');
    const irCreate = await fetch(`${baseUrl}/api/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        templateId: 'hybrid-search-ranker',
        maxIterations: 4,
        enableOnlineResearch: false,
        stepDelayMs: 10,
        autoStart: true,
      }),
    });
    assert.equal(irCreate.status, 201);
    const { runId: irRunId } = await irCreate.json();

    const irResult = await waitForRunCompletion(baseUrl, irRunId);
    assert.equal(irResult.state.status, 'COMPLETED');
    console.log(
      `   IR Metrics: Baseline ndcg5=${irResult.state.baselineMetric} -> Best ndcg5=${irResult.state.bestMetric} (Iter #${irResult.state.bestIteration})`,
    );
    const irStatuses = irResult.state.iterations.map((i) => i.status);
    console.log(`   IR Iteration statuses: ${irStatuses.join(', ')}`);
    assert.ok(
      irResult.state.bestMetric > irResult.state.baselineMetric + 0.10 && irResult.state.bestMetric >= 0.98,
      'IR NDCG@5 should improve by >0.10 and reach >= 0.98',
    );
    assert.ok(irStatuses.includes('DISCARD'), 'IR strict-AND ablation should regress and be rolled back');

    // ======================= 2027 venue tracks =======================
    console.log('5. Executing ICML 2027 track (streaming WAM inference) multi-agent closed loop...');
    const mkRun = async (templateId, maxIterations) => {
      const r = await fetch(`${baseUrl}/api/runs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ templateId, maxIterations, enableOnlineResearch: false, stepDelayMs: 5, autoStart: true }),
      });
      assert.equal(r.status, 201);
      return (await r.json()).runId;
    };
    const aRunId = await mkRun('icml2027-streaming-wam-inference', 7);
    const aRes = await waitForRunCompletion(baseUrl, aRunId, 60000);
    assert.equal(aRes.state.status, 'COMPLETED');
    const aStat = aRes.state.iterations.map((i) => i.status);
    console.log(`   Track A: ${aRes.state.baselineMetric} -> ${aRes.state.bestMetric}; statuses ${aStat.join(', ')}`);
    assert.deepEqual(aStat, ['KEEP', 'DISCARD', 'KEEP', 'KEEP', 'DISCARD', 'KEEP', 'KEEP']);
    assert.ok(aRes.state.baselineMetric < 0.15 && aRes.state.bestMetric > 0.75, 'Track A should climb from <0.15 to >0.75');
    const aReg = aRes.faults.filter((f) => f.category === 'METRIC_REGRESSION');
    assert.equal(aReg.length, 2);
    assert.ok(aReg.some((f) => /unbounded cache growth/.test(f.rootCause)), 'Iter 2 must be fused by the memory gate and say why');
    const aAgents = await (await fetch(`${baseUrl}/api/runs/${aRunId}/agents`)).json();
    assert.ok(aAgents.multiAgent.agents.find((a) => a.id === 'sub-critic').warnings >= 2, 'critic must pre-flag the two risky proposals');
    const aStage5 = await (await fetch(`${baseUrl}/api/runs/${aRunId}/iterations/5`)).json();
    assert.ok(aStage5.artifacts.critique.ruleIds.includes('CR-RLS-NOREG'), 'iter 5 critique must cite the missing-regularisation rule');
    const aGit = await (await fetch(`${baseUrl}/api/runs/${aRunId}/git`)).json();
    assert.equal(aGit.failedRefs.length, 2);
    assert.equal(aGit.status.clean, true);

    console.log('6. Executing ICDCS 2027 track (edge-cloud WAM scheduling) multi-agent closed loop...');
    const bRunId = await mkRun('icdcs2027-edge-cloud-wam', 6);
    const bRes = await waitForRunCompletion(baseUrl, bRunId, 60000);
    assert.equal(bRes.state.status, 'COMPLETED');
    const bStat = bRes.state.iterations.map((i) => i.status);
    console.log(`   Track B: ${bRes.state.baselineMetric} -> ${bRes.state.bestMetric}; statuses ${bStat.join(', ')}`);
    assert.deepEqual(bStat, ['KEEP', 'KEEP', 'CRASH', 'DISCARD', 'KEEP', 'KEEP']);
    assert.ok(bRes.state.bestMetric > 0.7 && bRes.state.baselineMetric < 0.25);
    const crash = bRes.faults.find((f) => f.category === 'RUNTIME_EXCEPTION');
    assert.ok(crash && /edge_cloud_scheduler\.mjs$/.test(crash.location.file) && Number.isInteger(crash.location.line), 'crash must be localised to file:line');
    const bStage3 = await (await fetch(`${baseUrl}/api/runs/${bRunId}/iterations/3`)).json();
    assert.ok(bStage3.artifacts.critique.ruleIds.includes('CR-NEG-MODULO-INDEX'), 'critic must pre-flag the ring-buffer bug');

    console.log('7. Static critic rules: positives and negatives...');
    const bad = (code) => reviewCodeRisks(code).ruleIds;
    assert.ok(bad("import fs from 'node:fs'; export const x = 1;").includes('CR-SANDBOX-ESCAPE'));
    assert.ok(bad('const m = Math.random(); export {m};').includes('CR-SEED-TAMPER'));
    assert.ok(bad('const slo = 1000; export {slo};').includes('CR-THRESHOLD-TAMPER'));
    assert.ok(bad("import { loadDataset } from './eval.mjs';").includes('CR-READ-IMMUTABLE'));
    assert.ok(bad('function solve(A){ /* ridge? no */ return A; }').includes('CR-RLS-NOREG'), 'comment text must not count as regularisation');
    assert.ok(bad('const ridgeDelta = 0.05; function solve(A){ return A; }').every((id) => id !== 'CR-RLS-NOREG'));
    assert.ok(bad('const frames = []; export function f(x){ frames.push(x); }').includes('CR-UNBOUNDED-GROWTH'));
    assert.ok(bad('const frames = []; export function f(x){ frames.push(x); if (frames.length > 8) frames.shift(); }').every((id) => id !== 'CR-UNBOUNDED-GROWTH'));
    for (const tpl of ['icml2027-streaming-wam-inference', 'icdcs2027-edge-cloud-wam']) {
      const t = getTemplateById(tpl);
      const base = fs.readFileSync(path.join(t.sourceWorkspaceDir, t.editableFiles[0]), 'utf8');
      assert.deepEqual(bad(base), [], `${tpl} baseline must be clean under the critic rules`);
    }
    const sbA = new ExperimentSandbox({
      sourceWorkspaceDir: getTemplateById('icml2027-streaming-wam-inference').sourceWorkspaceDir,
      runWorkspaceDir: path.join(PROJECT_ROOT, 'runs', '_test_sandbox_guard_a'),
      editableFiles: ['streaming_wam_engine.mjs'],
    });
    sbA.prepare();
    for (const f of ['eval.mjs', 'world.mjs', 'program.md']) {
      assert.throws(() => sbA.applyPatch(f, '// hacked'), /SANDBOX_VIOLATION/, `${f} must be immutable`);
    }
    fs.rmSync(path.join(PROJECT_ROOT, 'runs', '_test_sandbox_guard_a'), { recursive: true, force: true });

    console.log('8. Submission compliance: deadlines, bib verifier (mocked network), disclosure generator...');
    assert.equal(new Date(aoeDeadlineMs('2027-01-06')).toISOString(), '2027-01-07T11:59:59.000Z', 'AoE = UTC-12');
    const cd = countdown(new Date('2027-01-02T00:00:00Z'));
    const icdcs = cd.venues.find((v) => v.id === 'icdcs2027');
    assert.equal(icdcs.milestones.find((m) => m.id === 'abstract').days, 5); // ends 2027-01-07T11:59:59Z
    assert.equal(cd.venues.find((v) => v.id === 'icml2027').milestones.find((m) => m.id === 'openreview').urgency, 'passed');
    assert.equal(cd.next.venue, 'IEEE ICDCS 2027');
    const apiCd = await (await fetch(`${baseUrl}/api/submission/deadlines`)).json();
    assert.equal(apiCd.venues.length, 2);

    const bib = `
% a comment line
@misc{real, title = {Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift},
  author = {Ioffe, Sergey and Szegedy, Christian}, year = {2015}, eprint = {1502.03167}}
@misc{mislabeled, title = {Deep Residual Learning for Image Recognition}, author = {He, Kaiming}, year = {2015}, eprint = {1502.03167}}
@misc{ghost, title = {A Great Paper}, author = {Smith, John}, year = {2025}, eprint = {2511.99999}}
@misc{future, title = {Time Traveller}, author = {Doe, Jane}, year = {2025}, eprint = {2899.01234}}
@article{nodoi_title_only, title = {An Entirely Invented Title About Streaming Memory}, author = {Roe, Rick}, year = {2025}}
`;
    assert.equal(parseBibtex(bib).length, 5);
    const arxivXml = `<feed><entry><id>http://arxiv.org/abs/1502.03167v3</id><published>2015-02-11T00:00:00Z</published><title>Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift</title><author><name>Sergey Ioffe</name></author><author><name>Christian Szegedy</name></author></entry></feed>`;
    const mockFetch = async (url) => {
      const u = String(url);
      const ok = (text) => ({ ok: true, status: 200, text: async () => text });
      if (u.includes('arxiv.org') && u.includes('id_list=1502.03167')) return ok(arxivXml);
      if (u.includes('arxiv.org')) return ok('<feed></feed>'); // unknown id / no title hit
      if (u.includes('crossref.org')) return ok(JSON.stringify({ message: { items: [] } }));
      return { ok: false, status: 500, text: async () => '' };
    };
    const online = await verifyBibtex(bib, { fetchImpl: mockFetch });
    const st = Object.fromEntries(online.results.map((r) => [r.key, r.status]));
    assert.deepEqual(st, { real: 'verified', mislabeled: 'mismatch', ghost: 'not_found', future: 'not_found', nodoi_title_only: 'not_found' });
    assert.equal(online.ok, false);
    const offline = await verifyBibtex(bib, { offline: true });
    const so = Object.fromEntries(offline.results.map((r) => [r.key, r.status]));
    assert.equal(so.future, 'suspicious', 'impossible arXiv id is flagged even offline');
    assert.equal(so.real, 'unverified', 'offline mode must NOT claim verification');
    const down = await verifyBibtex(bib, { fetchImpl: async () => { throw new Error('ENOTFOUND'); } });
    assert.ok(down.results.every((r) => r.status === 'unverified' || r.status === 'suspicious'), 'network failure degrades honestly, never to verified');

    for (const venue of ['icml', 'icdcs']) {
      const d = await (await fetch(`${baseUrl}/api/submission/disclosure?runId=${aRunId}&venue=${venue}`)).json();
      assert.ok(d.latex.includes(aRunId) && d.latex.includes('AUTHORS TO CONFIRM'));
      assert.ok(d.latex.includes(venue === 'icml' ? '\\section*{AI Disclosure Statement}' : '\\section*{Acknowledgments}'));
      assert.ok(/deterministic, scripted built-in engine/.test(d.latex), 'must state truthfully that no external LLM produced the results');
      assert.equal(d.facts.keep, 5);
      assert.equal(d.facts.discard, 2);
    }

    console.log('\nALL E2E TESTS PASSED SUCCESSFULLY!');
    console.log(JSON.stringify({
      ml: {
        runId: mlRunId,
        baseline: mlResult.state.baselineMetric,
        best: mlResult.state.bestMetric,
        iterations: mlResult.state.iterations.map((i) => ({
          iter: i.iteration,
          status: i.status,
          metric: i.primaryMetric,
          bestAfter: i.bestAfter,
          title: i.hypothesisTitle,
          faultCategory: i.fault?.category || null,
        })),
      },
      ir: {
        runId: irRunId,
        baseline: irResult.state.baselineMetric,
        best: irResult.state.bestMetric,
        iterations: irResult.state.iterations.map((i) => ({
          iter: i.iteration,
          status: i.status,
          metric: i.primaryMetric,
          bestAfter: i.bestAfter,
          title: i.hypothesisTitle,
          faultCategory: i.fault?.category || null,
        })),
      },
    }, null, 2));
  } finally {
    server.close();
  }
}

runTests().catch((err) => {
  console.error('E2E TEST FAILED:', err);
  process.exit(1);
});


