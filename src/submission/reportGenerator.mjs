import fs from 'node:fs';
import path from 'node:path';
import { ResearchMemoryStore } from '../engine/memory.mjs';
import { StructuredLogger } from '../logger/structuredLogger.mjs';
import { MultiAgentCoordinator } from '../engine/multiAgent.mjs';
import { GitRepoManager } from '../engine/gitManager.mjs';
import { computeUnifiedDiff } from '../engine/sandbox.mjs';

/**
 * Compile a comprehensive, publication-ready Markdown research report (REPORT.md) for a completed or paused run.
 */
export function generateRunReport(runDir) {
  const store = new ResearchMemoryStore(runDir);
  const state = store.readState();
  if (!state) throw new Error(`Run state not found in ${runDir}`);

  const logs = StructuredLogger.readRunLogs(runDir);
  const faults = logs.filter((e) => e.fault).map((e) => ({ eventId: e.id, iteration: e.iteration, phase: e.phase, ...e.fault }));
  const busMsgs = MultiAgentCoordinator.readAgentBus(runDir);

  const wsDir = path.join(runDir, 'workspace');
  const git = new GitRepoManager(wsDir);
  const gitStatus = git.getStatus();
  const gitHist = gitStatus.initialized ? git.getHistory(30) : { commits: [], failedRefs: [] };

  const baseVal = state.baselineMetric;
  const bestVal = state.bestMetric;
  let deltaPct = 'N/A';
  if (typeof baseVal === 'number' && typeof bestVal === 'number' && baseVal !== 0) {
    const rawPct =
      state.direction === 'minimize'
        ? ((baseVal - bestVal) / Math.abs(baseVal)) * 100
        : ((bestVal - baseVal) / Math.abs(baseVal)) * 100;
    deltaPct = `${rawPct >= 0 ? '+' : ''}${rawPct.toFixed(2)}%`;
  }

  const iters = state.iterations || [];
  const keptCount = iters.filter((i) => i.status === 'KEEP').length;
  const discardCount = iters.filter((i) => i.status === 'DISCARD').length;
  const crashCount = iters.filter((i) => i.status === 'CRASH').length;
  const repairedCount = iters.filter((i) => i.autoRepaired).length;

  const lines = [
    `# AutoResearch 闭环研究总结报告：${state.title}`,
    '',
    `- **Run ID**: \`${state.runId}\``,
    `- **模板 / 领域**: \`${state.templateId}\` (\`${state.domain}\`)`,
    `- **运行状态**: \`${state.status}\` (${state.stopReason || '进行中'})`,
    `- **推理引擎**: \`${state.provider} / ${state.model}\``,
    `- **Git 分支与版本**: \`${gitStatus.branch || state.gitBranch || 'snapshot'}\` @ \`${gitStatus.shortSha || state.bestSnapshotHash || '-'}\``,
    `- **生成时间**: ${new Date().toISOString()}`,
    '',
    '## 1. 核心指标演进概览',
    '',
    `- **主评测指标**: \`${state.metricName}\` (${state.direction === 'minimize' ? '越小越好 ↓' : '越大越好 ↑'})`,
    `- **初始基线 (Iter #0)**: \`${baseVal ?? 'N/A'}\``,
    `- **最优 Champion (Iter #${state.bestIteration ?? 0})**: \`${bestVal ?? 'N/A'}\` (**相对基线提升 ${deltaPct}**)` ,
    `- **实验统计**: 共 ${iters.length} 轮 — **KEEP**: ${keptCount} · **DISCARD**: ${discardCount} · **CRASH**: ${crashCount} · **自动自愈修复**: ${repairedCount}`,
    '',
    '| 轮次 | 状态 | 主指标 | 较前最优 Δ | 风控预审 / 自愈 | Git Commit / Ref | 核心假设方案 |',
    '| :---: | :---: | :---: | :---: | :---: | :---: | :--- |',
    `| #0 | BASELINE | ${baseVal ?? '—'} | 0 | — | \`${gitHist.commits[gitHist.commits.length - 1]?.shortSha || state.bestSnapshotHash || '-'}\` | Initial Baseline |`,
  ];

  for (const it of iters) {
    const mStr = typeof it.primaryMetric === 'number' ? it.primaryMetric.toFixed(6) : 'NaN/Crash';
    const dStr = typeof it.deltaVsPrevBest === 'number' ? `${it.deltaVsPrevBest >= 0 ? '+' : ''}${it.deltaVsPrevBest.toFixed(6)}` : '—';
    const criticStr = it.autoRepaired
      ? `🛠️ 自愈修复 (${it.repairStage || 'critic'})`
      : `${it.critiqueVerdict || '—'}${it.critiqueRiskScore ? ` (${it.critiqueRiskScore}/10)` : ''}`;
    const refStr = it.gitCommitSha ? `\`${it.gitCommitSha}\`` : `\`${it.snapshotHash || '-'}\``;
    lines.push(`| #${it.iteration} | **${it.status}** | \`${mStr}\` | \`${dStr}\` | ${criticStr} | ${refStr} | ${it.hypothesisTitle} |`);
  }

  lines.push('', '## 2. 多智能体主从协同与自愈统计', '');
  const agents = state.multiAgent?.agents || [];
  if (agents.length) {
    lines.push(
      `- **协同架构**: 1 主协调官 + ${agents.length - 1} 专业次智能体，共产生 **${busMsgs.length}** 条总线协作消息。`,
      '',
      '| 智能体角色 | 调用次数 | 累计耗时 | 风险预警 / 拦截 | 执行异常 | 模型 |',
      '| :--- | :---: | :---: | :---: | :---: | :--- |',
    );
    for (const a of agents) {
      lines.push(`| ${a.icon || ''} ${a.name} (\`${a.id}\`) | ${a.calls || 0} | ${a.totalDurationMs || 0}ms | ${a.warnings || 0} | ${a.errors || 0} | \`${a.model || '-'}\` |`);
    }
  } else {
    lines.push('- 该运行由早期单智能体模式生成。');
  }

  lines.push('', '## 3. 已验证有效改进路径 (Champion Wins)', '');
  const kept = iters.filter((i) => i.status === 'KEEP');
  if (!kept.length) {
    lines.push('- 暂无保留的改进方案。');
  } else {
    for (const it of kept) {
      const art = store.readIterationArtifacts(it.iteration) || {};
      lines.push(
        `### Iter #${it.iteration}: ${it.hypothesisTitle}`,
        `- **针对瓶颈**: ${it.primaryBottleneck || '—'}`,
        `- **指标跃升**: \`${it.prevBest}\` → \`${it.primaryMetric}\` (耗时 ${it.execDurationMs}ms)`,
        it.autoRepaired ? `- **闭环自愈**: ${it.repairNote || '风控审查官拦截原始缺陷后由代码工程师自动修复通过'}` : null,
        `- **方案依据**: ${art.proposal?.rationale || '—'}`,
        `- **复盘结论**: ${it.analysisSummary || '—'}`,
        '',
      );
    }
  }

  lines.push('## 4. 风险拦截、退化回滚与故障定位记录', '');
  if (!faults.length && !repairedCount) {
    lines.push('- 全程零未恢复故障与退化告警。');
  } else {
    for (const it of iters.filter((x) => x.autoRepaired)) {
      lines.push(`- **[Iter #${it.iteration} 闭环自愈成功]** 方案「${it.hypothesisTitle}」：${it.repairNote || '前置拦截并自动修复潜在崩溃缺陷'}。`);
    }
    for (const f of faults) {
      lines.push(
        `- **[${f.faultCode}] Iter #${f.iteration} (${f.category})**: ${f.summary}`,
        `  - 根因: ${f.rootCause || '—'}`,
        `  - 建议: ${f.suggestedFix || '—'}`,
      );
    }
  }

  // Compute net Git diff between baseline tag and current HEAD if available
  if (gitStatus.initialized && gitHist.commits.length >= 2) {
    const baseSha = gitHist.commits[gitHist.commits.length - 1].sha;
    const headSha = gitHist.commits[0].sha;
    const netDiff = git.exec(['diff', baseSha, headSha], { allowFailure: true });
    if (netDiff.ok && netDiff.stdout.trim()) {
      lines.push('', '## 5. 最终 Champion 相对初始基线的完整代码 Diff', '', '```diff', netDiff.stdout.slice(0, 12000), '```');
    }
  } else if (fs.existsSync(wsDir)) {
    // Fallback snapshot diff if non-git legacy run
    const cfgPath = path.join(runDir, 'config.json');
    if (fs.existsSync(cfgPath)) {
      try {
        const cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
        const target = cfg.editableFiles?.[0];
        if (target && cfg.sourceWorkspaceDir) {
          const origFile = path.join(cfg.sourceWorkspaceDir, target);
          const curFile = path.join(wsDir, target);
          if (fs.existsSync(origFile) && fs.existsSync(curFile)) {
            const diff = computeUnifiedDiff(fs.readFileSync(origFile, 'utf8'), fs.readFileSync(curFile, 'utf8'), target);
            lines.push('', '## 5. 最终 Champion 相对初始基线的完整代码 Diff', '', '```diff', diff.slice(0, 12000), '```');
          }
        }
      } catch {
        // ignore
      }
    }
  }

  const markdown = lines.filter((l) => l !== null).join('\n') + '\n';
  const reportPath = path.join(runDir, 'REPORT.md');
  fs.writeFileSync(reportPath, markdown, 'utf8');
  return { markdown, reportPath };
}
