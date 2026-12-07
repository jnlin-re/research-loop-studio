import fs from 'node:fs';
import path from 'node:path';

/**
 * Persistent Run State, Iteration Artifacts, results.tsv & Rolling MEMORY.md Store.
 * Inspired by karpathy/autoresearch (results.tsv) + AI-Scientist (rolling memory).
 */
export class ResearchMemoryStore {
  constructor(runDir) {
    this.runDir = path.resolve(runDir);
    fs.mkdirSync(this.runDir, { recursive: true });
    this.iterationsDir = path.join(this.runDir, 'iterations');
    fs.mkdirSync(this.iterationsDir, { recursive: true });
    this.configPath = path.join(this.runDir, 'config.json');
    this.statePath = path.join(this.runDir, 'state.json');
    this.tsvPath = path.join(this.runDir, 'results.tsv');
    this.memoryMdPath = path.join(this.runDir, 'MEMORY.md');

    if (!fs.existsSync(this.tsvPath)) {
      fs.writeFileSync(
        this.tsvPath,
        'iteration\tgit_commit\tprimary_metric\tdelta_vs_best\tstatus\tduration_ms\thypothesis\n',
        'utf8',
      );
    }
    if (!fs.existsSync(this.memoryMdPath)) {
      fs.writeFileSync(
        this.memoryMdPath,
        '# AutoResearch Rolling Memory\n\n## Confirmed Improvements (Ratchet Kept)\n- (none yet)\n\n## Failed / Regressed Dead-Ends (Do Not Repeat)\n- (none yet)\n\n## Active Research Leads & Open Hypotheses\n- Initial baseline audit pending.\n',
        'utf8',
      );
    }
  }

  saveConfig(config) {
    // Strip secrets before persisting to disk
    const sanitized = structuredClone(config);
    if (sanitized.llm && sanitized.llm.apiKey) {
      sanitized.llm.apiKey = sanitized.llm.apiKey ? '***REDACTED***' : '';
    }
    fs.writeFileSync(this.configPath, JSON.stringify(sanitized, null, 2), 'utf8');
  }

  saveState(state) {
    fs.writeFileSync(this.statePath, JSON.stringify(state, null, 2), 'utf8');
  }

  readState() {
    if (!fs.existsSync(this.statePath)) return null;
    try {
      return JSON.parse(fs.readFileSync(this.statePath, 'utf8'));
    } catch {
      return null;
    }
  }

  getIterationDir(iteration) {
    const dir = path.join(this.iterationsDir, `iter_${String(iteration).padStart(3, '0')}`);
    fs.mkdirSync(dir, { recursive: true });
    return dir;
  }

  saveIterationArtifact(iteration, filename, content) {
    const dir = this.getIterationDir(iteration);
    const full = path.join(dir, filename);
    const body = typeof content === 'string' ? content : JSON.stringify(content, null, 2);
    fs.writeFileSync(full, body, 'utf8');
    return full;
  }

  readIterationArtifacts(iteration) {
    const dir = path.join(this.iterationsDir, `iter_${String(iteration).padStart(3, '0')}`);
    if (!fs.existsSync(dir)) return null;
    const out = {};
    for (const file of fs.readdirSync(dir)) {
      const full = path.join(dir, file);
      const raw = fs.readFileSync(full, 'utf8');
      if (file.endsWith('.json')) {
        try {
          out[file.replace(/\.json$/, '')] = JSON.parse(raw);
        } catch {
          out[file] = raw;
        }
      } else {
        out[file] = raw;
      }
    }
    return out;
  }

  appendTsvRow({ iteration, snapshot, metric, deltaVsBest, status, durationMs, hypothesis }) {
    const cleanHyp = String(hypothesis || '').replace(/[\t\r\n]+/g, ' ').slice(0, 140);
    const metricStr = typeof metric === 'number' && Number.isFinite(metric) ? metric.toFixed(6) : 'NaN';
    const deltaStr = typeof deltaVsBest === 'number' && Number.isFinite(deltaVsBest)
      ? `${deltaVsBest >= 0 ? '+' : ''}${deltaVsBest.toFixed(6)}`
      : 'N/A';
    const row = `${iteration}\t${snapshot || '-'}\t${metricStr}\t${deltaStr}\t${status}\t${durationMs || 0}\t${cleanHyp}\n`;
    fs.appendFileSync(this.tsvPath, row, 'utf8');
  }

  readMemoryMarkdown() {
    if (!fs.existsSync(this.memoryMdPath)) return '';
    return fs.readFileSync(this.memoryMdPath, 'utf8');
  }

  readResultsTsv() {
    if (!fs.existsSync(this.tsvPath)) return '';
    return fs.readFileSync(this.tsvPath, 'utf8');
  }

  updateMemoryMarkdown({ runMeta, iterations }) {
    const kept = iterations.filter((it) => it.status === 'KEEP');
    const failed = iterations.filter((it) => it.status === 'DISCARD' || it.status === 'CRASH');
    const last = iterations[iterations.length - 1];

    const lines = [
      `# AutoResearch Rolling Memory — ${runMeta.title}`,
      '',
      `- **Run ID**: \`${runMeta.runId}\``,
      `- **Primary Metric**: \`${runMeta.metricName}\` (${runMeta.direction})`,
      `- **Baseline**: \`${runMeta.baselineMetric ?? 'N/A'}\` → **Best Champion**: \`${runMeta.bestMetric ?? 'N/A'}\` (iter #${runMeta.bestIteration ?? 0})`,
      `- **Total Iterations**: ${iterations.length} (Kept: ${kept.length}, Discarded/Crashed: ${failed.length})`,
      '',
      '## Confirmed Improvements (Ratchet Kept)',
    ];

    if (kept.length === 0) {
      lines.push('- No improvements kept yet.');
    } else {
      for (const it of kept) {
        const shaTag = it.gitCommitSha ? ` · commit \`${it.gitCommitSha}\`` : '';
        lines.push(
          `- **Iter #${it.iteration}** (\`${it.primaryMetric?.toFixed?.(5) ?? it.primaryMetric}\`, Δ=${it.deltaVsPrevBest >= 0 ? '+' : ''}${it.deltaVsPrevBest?.toFixed?.(5) ?? '0'}${shaTag}): ${it.hypothesisTitle} — ${it.analysisSummary || ''}`,
        );
      }
    }

    lines.push('', '## Failed / Regressed Dead-Ends (Avoid Repeating)');
    if (failed.length === 0) {
      lines.push('- No failed experiments yet.');
    } else {
      for (const it of failed) {
        const refTag = it.gitRef ? ` · ref \`${it.gitRef}\`` : '';
        const reason = it.fault ? `[${it.fault.category}] ${it.fault.summary}` : (it.analysisSummary || 'No improvement');
        lines.push(`- **Iter #${it.iteration}** (${it.status}${refTag}): ${it.hypothesisTitle} — ${reason}`);
      }
    }

    lines.push('', '## Next Research Direction');
    if (last?.nextResearchFocus) {
      lines.push(`- ${last.nextResearchFocus}`);
    } else {
      lines.push('- Continue systematic bottleneck diagnosis and targeted literature lookup.');
    }

    const md = lines.join('\n') + '\n';
    fs.writeFileSync(this.memoryMdPath, md, 'utf8');
    return md;
  }
}
