import path from 'node:path';
import fs from 'node:fs';
import crypto from 'node:crypto';
import { AutoResearchOrchestrator } from './src/engine/orchestrator.mjs';
import { BUILTIN_TEMPLATES, getTemplateById, PROJECT_ROOT } from './src/templates.mjs';
import { StructuredLogger } from './src/logger/structuredLogger.mjs';
import { GitRepoManager } from './src/engine/gitManager.mjs';
import { MultiAgentCoordinator } from './src/engine/multiAgent.mjs';
import { ResearchMemoryStore } from './src/engine/memory.mjs';
import { countdown } from './src/submission/deadlines.mjs';
import { verifyBibtex } from './src/submission/bibVerifier.mjs';
import { buildDisclosure } from './src/submission/disclosure.mjs';
import { generateRunReport } from './src/submission/reportGenerator.mjs';
import { curatedToBibtex, listAllLiterature } from './src/engine/curatedLiterature.mjs';
import { buildRunIdeaEvolution, evolveIdeaAndPersist, getIdeaById, getIdeaCatalog } from './src/engine/ideaCatalog.mjs';
import { evaluateIdeaTaste, loadTasteSkillSpec, TASTE_AXES } from './src/engine/tasteSkill.mjs';
import { surveyLiterature } from './src/engine/researchTools.mjs';

const args = process.argv.slice(2);
const cmd = args[0] || 'help';

function parseFlags(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        flags[key] = true;
      } else {
        flags[key] = next;
        i++;
      }
    }
  }
  return flags;
}

async function main() {
  const flags = parseFlags(args.slice(1));

  if (cmd === 'templates') {
    console.log('\n内置可运行研究任务模板:\n');
    for (const t of BUILTIN_TEMPLATES) {
      console.log(`  - ${t.id}: ${t.name}`);
      console.log(`    指标: ${t.metricName} (${t.direction}), 可编辑文件: ${t.editableFiles.join(', ')}`);
    }
    return;
  }

  if (cmd === 'run') {
    const templateId = flags.template || 'ml-nano-regression';
    const template = getTemplateById(templateId);
    if (!template && !flags.workspace) {
      console.error(`未找到模板 "${templateId}"，请使用 --template ml-nano-regression|hybrid-search-ranker 或指定 --workspace`);
      process.exit(1);
    }

    const timestamp = new Date().toISOString().replace(/[-:T.Z]/g, '').slice(0, 14);
    const runId = `run_${timestamp}_${crypto.randomBytes(2).toString('hex')}`;
    const runDir = path.join(PROJECT_ROOT, 'runs', runId);

    const orch = new AutoResearchOrchestrator({
      runId,
      runDir,
      config: {
        title: flags.title || template?.name || 'Custom CLI Run',
        templateId: template?.id || 'custom',
        domain: flags.domain || template?.domain || 'general',
        sourceWorkspaceDir: flags.workspace || template.sourceWorkspaceDir,
        editableFiles: flags.editable ? flags.editable.split(',') : template.editableFiles,
        evalCommand: flags.eval || template.evalCommand,
        metricName: flags.metric || template.metricName,
        direction: flags.direction || template.direction,
        maxIterations: Number(flags.iterations || template?.defaultMaxIterations || 6),
        enableOnlineResearch: flags.offline ? false : true,
        autoRepair: flags['no-repair'] ? false : true,
        stepDelayMs: 0,
        llm: {
          provider: flags.provider || 'builtin-local',
          baseUrl: flags['base-url'] || 'https://api.openai.com/v1',
          apiKey: flags['api-key'] || process.env.OPENAI_API_KEY || '',
          model: flags.model || 'local-autonomous-v1',
        },
      },
    });

    orch.on('log', (entry) => {
      const icon =
        entry.level === 'ERROR' || entry.level === 'CRITICAL'
          ? '[ERR]'
          : entry.level === 'WARN'
            ? '[WRN]'
            : '[INF]';
      console.log(`${icon} [iter=${entry.iteration}] [${entry.phase}] ${entry.message}`);
      if (entry.fault) {
        console.log(`      └─ FAULT ${entry.fault.faultCode} (${entry.fault.category}): ${entry.fault.rootCause}`);
      }
    });

    await orch.start();

    const s = orch.getPublicState();
    console.log('\n================== 闭环研究汇总 ==================');
    console.log(`Run ID:     ${s.runId}`);
    console.log(`状态:       ${s.status} (${s.stopReason || ''})`);
    console.log(`指标 (${s.metricName}): Baseline=${s.baselineMetric} -> Best=${s.bestMetric} (Iter #${s.bestIteration})`);
    console.log(`故障记录数: ${s.faultCount}`);
    console.log(`结构化日志: ${path.join(runDir, 'events.jsonl')}`);
    console.log(`可读追踪日志: ${path.join(runDir, 'trace.log')}`);
    console.log(`长期记忆文档: ${path.join(runDir, 'MEMORY.md')}`);
    console.log(`实验台账 TSV: ${path.join(runDir, 'results.tsv')}`);
    return;
  }

  if (cmd === 'taste') {
    if (flags.skill) {
      const spec = loadTasteSkillSpec();
      console.log(`\nSkill: ${spec.name} (installed=${spec.installed})\n路径: ${spec.skillPath}\n`);
      console.log(spec.markdown);
      return;
    }
    const targetId = args[1] && !args[1].startsWith('--') ? args[1] : null;
    if (!targetId) {
      const cat = getIdeaCatalog({ track: flags.track || 'ALL' });
      console.log('\n================== 科研品味审稿官 (Area Chair Sub-Agent) 6 维校准评分总表 ==================\n');
      for (const n of cat.timeline) {
        const tr = n.tasteReview;
        console.log(`[${n.version.padEnd(7)}] ${String(tr?.overallScore ?? '—').padStart(4)}/10  [${(tr?.verdict || '—').padEnd(26)}]  ${n.title}`);
      }
      console.log('\n提示: 运行 `node cli.mjs taste <ideaId> [--iterate] [--guidance "..."]` 查看单篇毒舌评审或触发子Agent迭代。');
      return;
    }
    const idea = getIdeaById(targetId);
    if (!idea) {
      console.error(`未找到 Idea: ${targetId}`);
      process.exit(1);
    }
    if (flags.iterate) {
      const res = await evolveIdeaAndPersist(targetId, { userGuidance: flags.guidance || '' });
      console.log(`\n🎩 品味子智能体已完成迭代升级: ${idea.version} (${res.previousReview.overallScore}/10) -> ${res.nextIdea.version} (${res.nextIdea.tasteReview.overallScore}/10, Δ=${res.scoreDelta >= 0 ? '+' : ''}${res.scoreDelta})`);
      console.log(`新标题: ${res.nextIdea.title}`);
      console.log(`核心机制:\n${res.nextIdea.coreMechanism}`);
      return;
    }
    const rev = await evaluateIdeaTaste(idea);
    console.log(`\n🎩 [${idea.version}] ${idea.title}`);
    console.log(`综合品味得分: ${rev.overallScore}/10 · ${rev.verdictCn} (${rev.verdict})`);
    for (const ax of TASTE_AXES) {
      console.log(`  - ${ax.name.padEnd(14)} (${Math.round(ax.weight * 100)}%): ${rev.scores[ax.id]}/10`);
    }
    console.log(`\n⚔️ Killer Trivial Baseline: ${rev.killerBaseline}`);
    console.log(`\n🔥 Reviewer #2 三大挑刺:`);
    for (const c of rev.harshCritiques || []) {
      console.log(`  * [${c.type}] ${c.title}\n    ${c.detail}`);
    }
    return;
  }

  if (cmd === 'ideas') {
    const runId = args[1] && !args[1].startsWith('--') ? args[1] : null;
    if (runId) {
      const runDir = path.join(PROJECT_ROOT, 'runs', runId);
      if (!fs.existsSync(runDir)) {
        console.error(`未找到运行目录: ${runDir}`);
        process.exit(1);
      }
      const evo = buildRunIdeaEvolution(runDir);
      console.log(`\nRun ${runId} 动态假设/Idea 演进链 (${evo.title}):\n`);
      for (const st of evo.iterationIdeas) {
        console.log(`  [${st.version}] [${st.ratchetDecision}] ${st.title} (${st.deltaText})`);
        console.log(`    ├─ 为什么演进至此: ${st.whyUpdated.triggerTitle}`);
        console.log(`    └─ 来源论文: ${(st.sourcePapers || []).map((p) => `${p.venue?.badge || p.source} · ${p.title.slice(0, 42)}`).join(' | ') || '基线锚点'}\n`);
      }
      return;
    }
    const track = flags.track || 'ALL';
    const cat = getIdeaCatalog({ track });
    console.log(`\n================== AutoResearch Idea 演进与论文溯源总览 (track=${track}) ==================\n`);
    for (const n of cat.timeline) {
      console.log(`[${n.version}] [${n.statusLabel}] ${n.title}`);
      console.log(`  目标顶会: ${n.targetVenue}`);
      console.log(`  一句话摘要: ${n.oneLiner}`);
      console.log(`  为什么从 ${n.whyUpdated.fromVersion} 更新至此: ${n.whyUpdated.triggerTitle}`);
      if (n.nextPivot) {
        console.log(`  后续为何被 ${n.nextPivot.toVersion} 替代: ${n.nextPivot.reasonTitle}`);
      }
      console.log(`  来源论文 (${n.sourcePapers.length} 篇):`);
      for (const p of n.sourcePapers) {
        const orgs = (p.institutions || []).map((o) => o.short).join(' / ');
        console.log(`    - [${p.venue?.badge || 'Ref'}] [${orgs}] ${p.title}`);
      }
      console.log('');
    }
    return;
  }

  if (cmd === 'literature') {
    const query = flags.query || '';
    const domain = flags.domain || 'ALL';
    if (flags.online && query) {
      const res = await surveyLiterature({ query, domain, online: true });
      console.log(`\n实时文献调研 (query="${query}", status=${res.onlineStatus}, 耗时=${res.durationMs}ms):\n`);
      console.log(`--- 本地权威认证文献匹配 (${res.curatedCount}) ---`);
      for (const p of res.curated) {
        const orgs = (p.institutions || []).map((o) => o.short).join(' / ');
        console.log(`  [${p.venue?.badge}] [${orgs}] ${p.title} (${p.url || 'Book'})`);
      }
      console.log(`\n--- arXiv / GitHub 实时检索发现 (${res.liveCount}) ---`);
      for (const p of res.live) {
        console.log(`  [${p.venue?.badge || p.source}] ${p.title} (${p.url})`);
      }
      return;
    }
    const papers = listAllLiterature({ domain, venue: flags.venue || 'ALL', orgType: flags.org || 'ALL', search: query });
    console.log(`\n内置权威来源论文库 (共 ${papers.length} 篇):\n`);
    for (const p of papers) {
      const orgs = (p.institutions || []).map((o) => `${o.type === 'big-tech' ? '🏢' : o.type === 'university' ? '🎓' : '🔬'}${o.short}`).join(' · ');
      console.log(`  [${p.venue?.badge || p.source}] ${orgs}`);
      console.log(`    ${p.title}`);
      console.log(`    链接: ${p.url || '(经典专著)'}\n`);
    }
    return;
  }

  if (cmd === 'report') {
    const runId = args[1];
    if (!runId) {
      console.error('用法: node cli.mjs report <runId>');
      process.exit(1);
    }
    const runDir = path.join(PROJECT_ROOT, 'runs', runId);
    if (!fs.existsSync(runDir)) {
      console.error(`未找到运行目录: ${runDir}`);
      process.exit(1);
    }
    const { markdown, reportPath } = generateRunReport(runDir);
    console.log(markdown);
    console.log(`\n[已保存完整研究报告至]: ${reportPath}`);
    return;
  }

  if (cmd === 'diagnose') {
    const runId = args[1];
    if (!runId) {
      console.error('用法: node cli.mjs diagnose <runId>');
      process.exit(1);
    }
    const runDir = path.join(PROJECT_ROOT, 'runs', runId);
    if (!fs.existsSync(runDir)) {
      console.error(`未找到运行目录: ${runDir}`);
      process.exit(1);
    }
    const logger = new StructuredLogger(runId, runDir);
    const faults = logger.getFaults();
    console.log(`\nRun ${runId} 共记录 ${faults.length} 条故障/告警定位信息:\n`);
    for (const f of faults) {
      console.log(`[${f.faultCode}] Iter #${f.iteration} | Phase=${f.phase} | Category=${f.category}`);
      console.log(`  摘要: ${f.summary}`);
      console.log(`  根因: ${f.rootCause}`);
      if (f.location?.file) console.log(`  位置: ${f.location.file}${f.location.line ? `:${f.location.line}` : ''}`);
      console.log(`  建议: ${f.suggestedFix}\n`);
    }
    return;
  }

  if (cmd === 'deadlines') {
    const cd = countdown(new Date());
    console.log(`\n2027 顶会投稿倒计时 (AoE = UTC-12, 当前 ${cd.now})\n`);
    for (const v of cd.venues) {
      console.log(`${v.name}  [${v.track}]  ${v.site}`);
      for (const m of v.milestones) {
        const left = m.remainingMs < 0 ? `已过 ${-m.days} 天` : `剩余 ${m.days} 天 ${m.hours} 小时`;
        console.log(`  - ${m.label.padEnd(20)} ${m.date} AoE  ${left.padEnd(16)} [${m.urgency}]  来源: ${m.verified}`);
      }
      console.log(`  AI 披露: ${v.aiPolicy}\n`);
    }
    if (cd.next) console.log(`最近节点: ${cd.next.venue} · ${cd.next.label} (${cd.next.date} AoE, 剩余 ${cd.next.days} 天)`);
    return;
  }

  if (cmd === 'bib') {
    if (args[1] !== 'verify') {
      console.error('用法: node cli.mjs bib verify <file.bib> [--offline]   |   node cli.mjs bib verify --curated [--offline]');
      process.exit(1);
    }
    const bflags = parseFlags(args.slice(2));
    let text;
    if (bflags.curated) text = curatedToBibtex();
    else {
      const file = args.slice(2).find((a) => !a.startsWith('--'));
      if (!file || !fs.existsSync(file)) {
        console.error('请提供存在的 .bib 文件路径，或使用 --curated 验证系统内置文献库');
        process.exit(1);
      }
      text = fs.readFileSync(file, 'utf8');
    }
    const report = await verifyBibtex(text, { offline: Boolean(bflags.offline) });
    console.log(`\nBib 验真报告 (${report.offline ? '离线' : '联网 arXiv/Crossref'}): ` + JSON.stringify(report.counts));
    for (const r of report.results) {
      const icon = { verified: '✔', mismatch: '✗', not_found: '✗', suspicious: '✗', unverified: '?' }[r.status] || '?';
      console.log(`  ${icon} [${r.status.padEnd(10)}] ${r.key}  ${r.title.slice(0, 80)}`);
      for (const is of r.issues) console.log(`        ${is}`);
    }
    process.exitCode = report.ok ? 0 : 2;
    return;
  }

  if (cmd === 'disclosure') {
    const runId = args[1];
    const dflags = parseFlags(args.slice(2));
    if (!runId) {
      console.error('用法: node cli.mjs disclosure <runId> --venue icml|icdcs [--out file.tex]');
      process.exit(1);
    }
    const runDir = path.join(PROJECT_ROOT, 'runs', runId);
    const out = buildDisclosure(runDir, dflags.venue === 'icdcs' ? 'icdcs' : 'icml');
    console.log(`\n# ${out.where}\n`);
    console.log(out.latex);
    if (dflags.out && dflags.out !== true) {
      fs.writeFileSync(dflags.out, out.latex, 'utf8');
      console.log(`已写入 ${dflags.out}`);
    }
    return;
  }

  if (cmd === 'agents') {
    const runId = args[1];
    if (!runId) {
      console.error('用法: node cli.mjs agents <runId>');
      process.exit(1);
    }
    const runDir = path.join(PROJECT_ROOT, 'runs', runId);
    if (!fs.existsSync(runDir)) {
      console.error(`未找到运行目录: ${runDir}`);
      process.exit(1);
    }
    const store = new ResearchMemoryStore(runDir);
    const state = store.readState();
    const msgs = MultiAgentCoordinator.readAgentBus(runDir);
    console.log(`\nRun ${runId} 多智能体协同统计 (1 主协调官 + 5 次智能体):\n`);
    for (const a of state?.multiAgent?.agents || []) {
      console.log(`  ${a.icon} ${a.name} [${a.id}] — 调用 ${a.calls} 次 | 耗时 ${a.totalDurationMs}ms | 告警 ${a.warnings} | 异常 ${a.errors} | 模型 ${a.model}`);
    }
    console.log(`\n通信总线消息总数: ${msgs.length} (最近 12 条):`);
    for (const m of msgs.slice(-12)) {
      console.log(`  [${m.id}] Iter #${m.iteration} [${m.phase}] ${m.fromName} -> ${m.toName} (${m.type}/${m.status}): ${m.summary}`);
    }
    return;
  }

  if (cmd === 'git') {
    const sub = args[1] || 'status';
    if (sub === 'status') {
      const repo = new GitRepoManager(PROJECT_ROOT);
      const st = repo.getStatus();
      console.log('\n项目 Git 仓库状态:');
      console.log(JSON.stringify(st, null, 2));
      return;
    }
    if (sub === 'commit') {
      const msg = args.slice(2).join(' ').trim() || `chore: checkpoint ${new Date().toISOString()}`;
      const repo = new GitRepoManager(PROJECT_ROOT);
      if (!repo.isGitRepo()) repo.init({ branch: 'main' });
      const res = repo.commitAll(msg);
      console.log(res ? `已提交: ${res.shortSha} - ${res.message}` : '工作区干净，无需提交。');
      return;
    }
    if (sub === 'log') {
      const runId = args[2];
      const targetDir = runId ? path.join(PROJECT_ROOT, 'runs', runId, 'workspace') : PROJECT_ROOT;
      const repo = new GitRepoManager(targetDir);
      const st = repo.getStatus();
      const hist = repo.getHistory(30);
      console.log(`\nGit 仓库: ${targetDir} (分支: ${st.branch}, HEAD: ${st.shortSha})\n`);
      console.log('--- 主分支提交 (Champion Commits) ---');
      for (const c of hist.commits) {
        const tagStr = c.refs.length ? ` (${c.refs.join(', ')})` : '';
        console.log(`  ${c.shortSha}${tagStr}  ${c.subject}`);
      }
      if (hist.failedRefs.length) {
        console.log('\n--- 已归档失败/回滚实验 (Archived Failed Refs) ---');
        for (const f of hist.failedRefs) {
          console.log(`  ${f.shortSha} [${f.kind}] ${f.ref}  ${f.subject}`);
        }
      }
      return;
    }
    if (sub === 'show') {
      const runId = args[2];
      const ref = args[3];
      if (!runId || !ref) {
        console.error('用法: node cli.mjs git show <runId|project> <commitShaOrRef>');
        process.exit(1);
      }
      const targetDir = runId === 'project' ? PROJECT_ROOT : path.join(PROJECT_ROOT, 'runs', runId, 'workspace');
      const repo = new GitRepoManager(targetDir);
      const detail = repo.showCommit(ref);
      console.log(detail.stat);
      console.log('\n' + detail.patch);
      return;
    }
  }

  console.log(`AutoResearch Loop Studio CLI

用法:
  node cli.mjs templates
  node cli.mjs taste [--skill] | node cli.mjs taste <ideaId> [--iterate] [--guidance "<修改方向>"]
  node cli.mjs ideas [--track ALL|wam-icml|edge-cloud|ml|ir]
  node cli.mjs ideas <runId>
  node cli.mjs literature [--domain ALL|wam-icml|edge-cloud|ml|ir] [--org big-tech|university|lab] [--query "<kw>"] [--online]
  node cli.mjs run --template ml-nano-regression --iterations 6 [--offline]
  node cli.mjs run --template hybrid-search-ranker --iterations 4
  node cli.mjs run --workspace <dir> --editable target.mjs --eval "node eval.mjs" --provider openai-compatible --api-key <key> --model gpt-4o-mini
  node cli.mjs diagnose <runId>
  node cli.mjs report <runId>
  node cli.mjs agents <runId>
  node cli.mjs deadlines
  node cli.mjs bib verify <file.bib>|--curated [--offline]
  node cli.mjs disclosure <runId> --venue icml|icdcs [--out file.tex]
  node cli.mjs git status
  node cli.mjs git commit "<message>"
  node cli.mjs git log [runId]
  node cli.mjs git show <runId|project> <commitShaOrRef>
`);
}

main().catch((err) => {
  console.error('CLI Error:', err);
  process.exit(1);
});

