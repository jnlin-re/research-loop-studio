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
    assert.equal(roster.length, 7, 'Should expose 1 lead + 6 sub-agents roster (including sub-taste-arbiter)');
    assert.ok(roster.some((a) => a.id === 'sub-taste-arbiter'), 'Roster must include sub-taste-arbiter');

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
    assert.ok(!mlStatuses.includes('CRASH'), 'Default autoRepair=true must eliminate ML Iter #3 CRASH via pre-flight repair');
    assert.ok(mlStatuses.includes('DISCARD'), 'Should capture & rollback over-regularization DISCARD');
    assert.equal(mlResult.state.iterations[2].autoRepaired, true, 'ML Iter #3 should record pre-flight autoRepair');

    // Verify structured fault diagnostics & report export
    const faultCategories = mlResult.faults.map((f) => f.category);
    console.log(`   ML Fault categories localized: ${faultCategories.join(', ')}`);
    assert.ok(faultCategories.includes('METRIC_REGRESSION'), 'Should classify regression as METRIC_REGRESSION');

    const reportRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/report`);
    assert.equal(reportRes.status, 200);
    const reportJson = await reportRes.json();
    assert.ok(reportJson.markdown.includes('AutoResearch 闭环研究总结报告') && fs.existsSync(reportJson.reportPath), 'Report API must write REPORT.md');

    // Verify per-iteration artifacts & diffs
    const iter3Res = await fetch(`${baseUrl}/api/runs/${mlRunId}/iterations/3`);
    const iter3 = await iter3Res.json();
    assert.ok(iter3.artifacts['patch.diff'], 'Iter 3 must contain unified diff');
    assert.equal(iter3.artifacts.critique.autoRepaired, true, 'Iter 3 critique must record pre-flight self-healing');

    // Verify Git Ratchet commits & archived failed refs in experiment workspace
    assert.equal(mlResult.state.gitEnabled, true, 'ML run must enable Git Ratchet');
    assert.ok(mlResult.state.gitBranch?.startsWith('autoresearch/'), 'ML run must use dedicated autoresearch/* branch');
    const mlGitRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/git`);
    const mlGit = await mlGitRes.json();
    assert.equal(mlGit.status.clean, true, 'Experiment Git working tree must be clean after Ratchet rollbacks');
    assert.ok(mlGit.commits.length >= 5, 'Should have baseline + >=4 KEEP commits on champion branch');
    assert.ok(mlGit.failedRefs.length >= 1, 'Should archive DISCARD under refs/autoresearch/failed/*');
    const failedRef = mlGit.failedRefs[0];
    const gitShowRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/git/show?ref=${encodeURIComponent(failedRef.ref)}`);
    const gitShow = await gitShowRes.json();
    assert.ok(gitShow.patch.length > 20, 'git show on archived failed ref should return full diff');
    console.log(`   ML Git Ratchet verified: ${mlGit.commits.length} champion commits + ${mlGit.failedRefs.length} archived failed refs (0 crashes, clean working tree)`);

    // Verify Multi-Agent coordination, parallel dispatch, Critic pre-flight warnings, Taste Arbiter & Message Bus
    const mlAgentsRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/agents`);
    const mlAgents = await mlAgentsRes.json();
    assert.equal(mlAgents.multiAgent.agents.length, 7, 'Run should track all 7 coordinated agents');
    const critic = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-critic');
    const tasteArbiter = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-taste-arbiter');
    const researcher = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-researcher');
    const diagnostician = mlAgents.multiAgent.agents.find((a) => a.id === 'sub-diagnostician');
    assert.equal(researcher.calls, 6, 'Sub-researcher must be dispatched 6 times');
    assert.equal(diagnostician.calls, 6, 'Sub-diagnostician must be dispatched 6 times in parallel');
    assert.equal(tasteArbiter.calls, 6, 'Sub-taste-arbiter must score every iteration proposal in parallel');
    assert.ok(critic.calls >= 7, 'Sub-critic must re-verify after pre-flight repair');
    assert.ok(critic.warnings >= 2, `Sub-critic should flag >=2 pre-flight risks (Iter 3 & 5), got ${critic.warnings}`);
    assert.ok(mlAgents.messages.length >= 70, `Agent Message Bus should record full lead<->subagent traffic, got ${mlAgents.messages.length}`);
    assert.ok(typeof iter3.artifacts.critique.tasteAssessment?.overallScore === 'number', 'Critique artifact must embed sub-taste-arbiter assessment');

    // Verify per-agent log filter
    const criticLogsRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/logs?agentId=sub-critic`);
    const criticLogs = await criticLogsRes.json();
    assert.ok(criticLogs.entries.length >= 6, 'Per-agent log query should return sub-critic entries');
    assert.ok(mlResult.faults.every((f) => f.responsibleAgent === 'sub-engineer'), 'Faults should attribute responsibleAgent');
    console.log(
      `   ML Multi-Agent verified: 1 Lead + 5 Sub-Agents, ${mlAgents.messages.length} bus messages, Critic intercepted & auto-repaired Iter #3`,
    );

    // Verify logs query API
    const logsRes = await fetch(`${baseUrl}/api/runs/${mlRunId}/logs?onlyFaults=true`);
    const logsData = await logsRes.json();
    assert.ok(logsData.entries.length >= 1, 'Fault-filtered log query should return regression fault');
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
    const mkRun = async (templateId, maxIterations, extra = {}) => {
      const r = await fetch(`${baseUrl}/api/runs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ templateId, maxIterations, enableOnlineResearch: false, stepDelayMs: 5, autoStart: true, ...extra }),
      });
      assert.equal(r.status, 201);
      return (await r.json()).runId;
    };
    const aRunId = await mkRun('icml2027-streaming-wam-inference', 7);
    const aRes = await waitForRunCompletion(baseUrl, aRunId, 60000);
    assert.equal(aRes.state.status, 'COMPLETED');
    const aStat = aRes.state.iterations.map((i) => i.status);
    console.log(`   Track A (autoRepair=true): ${aRes.state.baselineMetric} -> ${aRes.state.bestMetric}; statuses ${aStat.join(', ')}`);
    assert.ok(!aStat.includes('CRASH'), 'Track A must have 0 crashes');
    assert.ok(aRes.state.baselineMetric < 0.15 && aRes.state.bestMetric > 0.75, 'Track A should climb from <0.15 to >0.75');
    assert.equal(aRes.state.iterations[4].autoRepaired, true, 'Track A Iter #5 (CR-RLS-NOREG) must be auto-repaired pre-flight');
    const aReg = aRes.faults.filter((f) => f.category === 'METRIC_REGRESSION');
    assert.ok(aReg.some((f) => /unbounded cache growth/.test(f.rootCause)), 'Iter 2 must be fused by the memory gate and say why');
    const aAgents = await (await fetch(`${baseUrl}/api/runs/${aRunId}/agents`)).json();
    assert.ok(aAgents.multiAgent.agents.find((a) => a.id === 'sub-critic').warnings >= 2, 'critic must pre-flag the risky proposals');
    const aGit = await (await fetch(`${baseUrl}/api/runs/${aRunId}/git`)).json();
    assert.equal(aGit.status.clean, true);

    console.log('6. Executing ICDCS 2027 track (edge-cloud WAM scheduling) multi-agent closed loop...');
    const bRunId = await mkRun('icdcs2027-edge-cloud-wam', 6);
    const bRes = await waitForRunCompletion(baseUrl, bRunId, 60000);
    assert.equal(bRes.state.status, 'COMPLETED');
    const bStat = bRes.state.iterations.map((i) => i.status);
    console.log(`   Track B (autoRepair=true): ${bRes.state.baselineMetric} -> ${bRes.state.bestMetric}; statuses ${bStat.join(', ')}`);
    assert.ok(!bStat.includes('CRASH'), 'Track B must have 0 crashes when autoRepair=true (Iter #3 ring-buffer fixed pre-flight!)');
    assert.equal(bRes.state.iterations[2].autoRepaired, true, 'Track B Iter #3 ring-buffer negative modulo bug must be auto-repaired');
    assert.ok(bRes.state.bestMetric > 0.7 && bRes.state.baselineMetric < 0.25);

    // 6b. Explicitly verify raw crash rollback + file:line localization when autoRepair=false, then DELETE that test run!
    console.log('6b. Verifying raw crash-rollback & DELETE API with autoRepair=false...');
    const rawCrashRunId = await mkRun('icdcs2027-edge-cloud-wam', 3, { autoRepair: false });
    const rawCrashRes = await waitForRunCompletion(baseUrl, rawCrashRunId, 30000);
    assert.equal(rawCrashRes.state.iterations[2].status, 'CRASH', 'With autoRepair=false, Iter #3 should exercise raw CRASH rollback');
    const crash = rawCrashRes.faults.find((f) => f.category === 'RUNTIME_EXCEPTION');
    assert.ok(crash && /edge_cloud_scheduler\.mjs$/.test(crash.location.file) && Number.isInteger(crash.location.line), 'crash must be localised to file:line');
    const delRes = await fetch(`${baseUrl}/api/runs/${rawCrashRunId}`, { method: 'DELETE' });
    assert.equal(delRes.status, 200, 'DELETE /api/runs/:id must clean up temporary crash test run');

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
    const acl = cd.venues.find((v) => v.id === 'acl2027');
    assert.equal(acl.milestones.find((m) => m.id === 'arr_jan').days, 3); // ends 2027-01-05T11:59:59Z
    const icdcs = cd.venues.find((v) => v.id === 'icdcs2027');
    assert.equal(icdcs.milestones.find((m) => m.id === 'abstract').days, 5); // ends 2027-01-07T11:59:59Z
    assert.equal(cd.venues.find((v) => v.id === 'icml2027').milestones.find((m) => m.id === 'openreview').urgency, 'passed');
    assert.equal(cd.next.venue, 'ACL 2027 (via Jan ARR)');
    const apiCd = await (await fetch(`${baseUrl}/api/submission/deadlines`)).json();
    assert.equal(apiCd.venues.length, 3);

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
      assert.equal(d.facts.crash, 0, 'Track A must record 0 crashes');
      assert.ok(d.facts.keep >= 5, 'Track A must keep >= 5 improvements');
    }

    console.log('9. Verifying Research Taste Skill, Sub-Agent Idea Scoring & Iteration, Literature Provenance & DOM IDs...');
    const skillSpec = await (await fetch(`${baseUrl}/api/taste/skill`)).json();
    assert.equal(skillSpec.installed, true, 'research-taste-critic SKILL.md must be installed and readable');
    assert.equal(skillSpec.axes.length, 6, 'Taste rubric must expose 6 calibrated axes');
    assert.equal(skillSpec.canons.length, 5, 'Taste skill must expose 5 foundational canons including Embodied Three Rulers');

    const ideasRes = await (await fetch(`${baseUrl}/api/ideas`)).json();
    assert.ok(ideasRes.currentIdeas.length >= 4, 'Should expose >=4 current active ideas');
    assert.ok(ideasRes.historicalIdeas.length >= 6, 'Should expose >=6 historical / pivoted ideas (v1.0..v3.0-A/B)');
    for (const node of ideasRes.timeline) {
      assert.ok(node.whyUpdated && node.whyUpdated.triggerTitle, `Idea ${node.id} must explain whyUpdated`);
      assert.ok(node.tasteReview && typeof node.tasteReview.overallScore === 'number', `Idea ${node.id} must carry calibrated tasteReview`);
      assert.ok(node.tasteReview.killerBaseline, `Idea ${node.id} must define killerBaseline`);
      assert.ok(Array.isArray(node.tasteReview.harshCritiques) && node.tasteReview.harshCritiques.length === 3, `Idea ${node.id} must have 3 Reviewer #2 critiques`);
      assert.ok(Array.isArray(node.sourcePapers) && node.sourcePapers.length >= 3, `Idea ${node.id} must link >=3 source papers`);
      for (const sp of node.sourcePapers) {
        assert.ok(sp.venue && sp.venue.badge, `Paper ${sp.key || sp.title} must carry venue badge`);
        assert.ok(Array.isArray(sp.institutions) && sp.institutions.length >= 1, `Paper ${sp.key || sp.title} must carry institution tags`);
      }
    }
    const v10 = ideasRes.timeline.find((x) => x.id === 'idea-v1.0-pretrain-wam');
    const v30a = ideasRes.timeline.find((x) => x.id === 'idea-v3.0-icml-active');
    const v31a = ideasRes.timeline.find((x) => x.id === 'idea-v3.1-icml-spotlight');
    const v31b = ideasRes.timeline.find((x) => x.id === 'idea-v3.1-icdcs-spotlight');
    assert.ok(v10.tasteReview.overallScore < 5.0, 'v1.0 brute-force pretraining must be scored <5.0 Reject under 1-GPU budget');
    assert.ok(v31a.tasteReview.overallScore >= 8.4 && v31a.tasteReview.overallScore > v30a.tasteReview.overallScore + 1.0, 'v3.1-A must reach Spotlight (>=8.4) after subagent iteration');
    assert.ok(v31b.tasteReview.overallScore >= 8.4, 'v3.1-B must reach Spotlight (>=8.4) after subagent iteration');
    assert.ok(/A100/.test(v31a.hardwareFit) && /A100/.test(v31b.hardwareFit), 'Flagship v3.1 ideas must align with 1x A100 80GB node106 hardware quota');

    // Exercise custom Idea submission -> subagent scoring -> subagent iteration -> cleanup DELETE
    const customCreateRes = await fetch(`${baseUrl}/api/ideas/custom`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        track: 'wam-icml',
        version: 'v0.9-Test',
        targetVenue: 'ICML 2027',
        title: '测试提案：外挂旁路小网络与串联 3 模块测试遮挡失忆',
        oneLiner: '冻结底座，但外挂旁路 MLP 评估网串联 3 个补丁模块解决遮挡失忆',
        coreMechanism: '外挂小网络 + 旁路 MLP 评估网串联 3 个独立子模块',
        hardwareFit: '1 × NVIDIA A100 (80GB @ node106)',
      }),
    });
    assert.equal(customCreateRes.status, 201);
    const customCreated = await customCreateRes.json();
    const customId = customCreated.idea.id;
    assert.ok(typeof customCreated.idea.tasteReview.overallScore === 'number', 'Custom idea must be immediately scored by sub-taste-arbiter');

    const iterRes = await fetch(`${baseUrl}/api/ideas/${encodeURIComponent(customId)}/iterate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ userGuidance: '砍掉全部外挂小网络，改为原位闭式 O(1) 减法折叠并加入极简 EMA 基线消融' }),
    });
    assert.equal(iterRes.status, 201);
    const iterated = await iterRes.json();
    assert.ok(
      iterated.nextIdea.tasteReview.overallScore > customCreated.idea.tasteReview.overallScore,
      `Sub-agent iteration must improve taste score (${customCreated.idea.tasteReview.overallScore} -> ${iterated.nextIdea.tasteReview.overallScore})`,
    );
    // Clean up persisted test custom & iterated ideas
    assert.equal((await fetch(`${baseUrl}/api/ideas/custom/${encodeURIComponent(iterated.nextIdea.id)}`, { method: 'DELETE' })).status, 200);
    assert.equal((await fetch(`${baseUrl}/api/ideas/custom/${encodeURIComponent(customId)}`, { method: 'DELETE' })).status, 200);

    const v11 = await (await fetch(`${baseUrl}/api/ideas/idea-v1.1-addon-stacking`)).json();
    assert.equal(v11.idea.nextPivot.toVersion, 'v2.0', 'Historical v1.1 must explain pivot to v2.0 state folding');

    const bigTechLit = await (await fetch(`${baseUrl}/api/literature?orgType=big-tech`)).json();
    const univLit = await (await fetch(`${baseUrl}/api/literature?orgType=university`)).json();
    const labLit = await (await fetch(`${baseUrl}/api/literature?orgType=lab`)).json();
    const icmlLit = await (await fetch(`${baseUrl}/api/literature?venue=ICML`)).json();
    assert.ok(bigTechLit.count >= 8, `Expected >=8 big-tech papers, got ${bigTechLit.count}`);
    assert.ok(univLit.count >= 12, `Expected >=12 top-university papers, got ${univLit.count}`);
    assert.ok(labLit.count >= 10, `Expected >=10 famous-lab papers, got ${labLit.count}`);
    assert.ok(icmlLit.count >= 4, `Expected >=4 ICML papers, got ${icmlLit.count}`);

    const runIdeas = await (await fetch(`${baseUrl}/api/runs/${aRunId}/ideas`)).json();
    assert.equal(runIdeas.iterationIdeas.length, 8, 'Track A run ideas should include Iter #0 baseline + 7 iterations');
    assert.ok(runIdeas.iterationIdeas.some((s) => s.status === 'CURRENT_CHAMPION'), 'Run ideas must identify CURRENT_CHAMPION');
    assert.ok(
      runIdeas.iterationIdeas[1].sourcePapers.every((p) => p.venue?.badge && Array.isArray(p.institutions)),
      'Per-iteration run papers must carry hydrated venue and institution badges',
    );

    // Frontend DOM ID integrity check across index.html & app.js
    const indexHtml = fs.readFileSync(path.join(PROJECT_ROOT, 'public', 'index.html'), 'utf8');
    const appJs = fs.readFileSync(path.join(PROJECT_ROOT, 'public', 'app.js'), 'utf8');
    const htmlIds = new Set([...indexHtml.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
    const jsIds = [...new Set([...appJs.matchAll(/\$\('([^']+)'\)/g)].map((m) => m[1]))];
    const missingIds = jsIds.filter((id) => !htmlIds.has(id));
    assert.deepEqual(missingIds, [], `Missing DOM IDs in index.html: ${missingIds.join(', ')}`);
    console.log(`   Idea Center & Provenance verified: ${ideasRes.timeline.length} ideas, ${bigTechLit.count} big-tech / ${univLit.count} univ / ${labLit.count} lab papers, ${jsIds.length}/${jsIds.length} DOM IDs matched.`);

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


