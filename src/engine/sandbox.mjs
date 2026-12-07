import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';
import { GitRepoManager } from './gitManager.mjs';

/**
 * Resolve a reliable Node.js executable for running experiments.
 * Works both with standard `node` on PATH and inside T3 Code's Electron runtime.
 */
export function resolveNodeRuntime() {
  const execPath = process.execPath;
  const env = { ...process.env };
  // If running under Electron with ELECTRON_RUN_AS_NODE=1, propagate it so child processes run as Node!
  if (process.versions.electron || /electron|t3 code/i.test(path.basename(execPath))) {
    env.ELECTRON_RUN_AS_NODE = '1';
  }
  return { execPath, env };
}

/**
 * Compute a clean unified diff between two text blobs (pure JS LCS diff, zero external deps).
 */
export function computeUnifiedDiff(oldText = '', newText = '', fileLabel = 'target.mjs', contextLines = 3) {
  const a = oldText.replace(/\r\n/g, '\n').split('\n');
  const b = newText.replace(/\r\n/g, '\n').split('\n');

  if (oldText === newText) {
    return `--- a/${fileLabel}\n+++ b/${fileLabel}\n(no changes)`;
  }

  // LCS dynamic programming (files are typically <2000 lines)
  const n = a.length;
  const m = b.length;
  const maxMatrix = 2500;
  let ops = [];

  if (n * m <= maxMatrix * maxMatrix && n <= maxMatrix && m <= maxMatrix) {
    const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
        else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) {
        ops.push({ type: ' ', text: a[i], oldLine: i + 1, newLine: j + 1 });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        ops.push({ type: '-', text: a[i], oldLine: i + 1, newLine: null });
        i++;
      } else {
        ops.push({ type: '+', text: b[j], oldLine: null, newLine: j + 1 });
        j++;
      }
    }
    while (i < n) {
      ops.push({ type: '-', text: a[i], oldLine: i + 1, newLine: null });
      i++;
    }
    while (j < m) {
      ops.push({ type: '+', text: b[j], oldLine: null, newLine: j + 1 });
      j++;
    }
  } else {
    // Fallback whole-file diff for huge files
    for (let i = 0; i < n; i++) ops.push({ type: '-', text: a[i], oldLine: i + 1, newLine: null });
    for (let j = 0; j < m; j++) ops.push({ type: '+', text: b[j], oldLine: null, newLine: j + 1 });
  }

  // Group into hunks with context
  const changedIdx = [];
  ops.forEach((op, idx) => {
    if (op.type !== ' ') changedIdx.push(idx);
  });

  if (changedIdx.length === 0) {
    return `--- a/${fileLabel}\n+++ b/${fileLabel}\n(no changes)`;
  }

  const ranges = [];
  for (const idx of changedIdx) {
    const start = Math.max(0, idx - contextLines);
    const end = Math.min(ops.length - 1, idx + contextLines);
    if (ranges.length && start <= ranges[ranges.length - 1][1] + 1) {
      ranges[ranges.length - 1][1] = Math.max(ranges[ranges.length - 1][1], end);
    } else {
      ranges.push([start, end]);
    }
  }

  const out = [`--- a/${fileLabel}`, `+++ b/${fileLabel}`];
  for (const [start, end] of ranges) {
    const slice = ops.slice(start, end + 1);
    const oldLines = slice.filter((o) => o.type !== '+');
    const newLines = slice.filter((o) => o.type !== '-');
    const oldStart = oldLines.length ? oldLines[0].oldLine : 1;
    const newStart = newLines.length ? newLines[0].newLine : 1;
    out.push(`@@ -${oldStart},${oldLines.length} +${newStart},${newLines.length} @@`);
    for (const o of slice) {
      out.push(`${o.type}${o.text}`);
    }
  }
  return out.join('\n');
}

export function diffStats(unifiedDiff = '') {
  let additions = 0;
  let deletions = 0;
  for (const line of unifiedDiff.split('\n')) {
    if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('@@')) continue;
    if (line.startsWith('+')) additions++;
    else if (line.startsWith('-')) deletions++;
  }
  return { additions, deletions };
}

/**
 * Isolated Workspace Sandbox with Karpathy-style Ratchet Snapshots & Editable-File Guardrails.
 * Works natively without requiring Git, while keeping cryptographic hashes of every state.
 */
export class ExperimentSandbox {
  constructor({ sourceWorkspaceDir, runWorkspaceDir, editableFiles = [], runId = 'run', enableGit = true }) {
    this.sourceWorkspaceDir = path.resolve(sourceWorkspaceDir);
    this.runWorkspaceDir = path.resolve(runWorkspaceDir);
    this.editableFiles = editableFiles.map((f) => f.replace(/\\/g, '/'));
    this.runId = runId;
    this.enableGit = enableGit;
    this.git = new GitRepoManager(this.runWorkspaceDir);
    this.gitEnabled = false;
    this.gitBranch = `autoresearch/${runId}`;
  }

  /**
   * Clone source workspace into an isolated per-run workspace directory and initialize a dedicated Git repo.
   */
  prepare() {
    if (fs.existsSync(this.runWorkspaceDir)) {
      fs.rmSync(this.runWorkspaceDir, { recursive: true, force: true });
    }
    this._copyDir(this.sourceWorkspaceDir, this.runWorkspaceDir);

    if (this.enableGit && this.git.isAvailable()) {
      this.git.init({ branch: this.gitBranch });
      this.gitEnabled = true;
    } else {
      this.gitEnabled = false;
    }
    return {
      runWorkspaceDir: this.runWorkspaceDir,
      gitEnabled: this.gitEnabled,
      gitBranch: this.gitEnabled ? this.gitBranch : null,
      gitVersion: this.gitEnabled ? GitRepoManager.getGitInfo().version : null,
    };
  }

  /**
   * Commit initial baseline state into Git (tag: iter-0-baseline).
   */
  commitBaseline({ metricName, metricValue, title = 'Initial Baseline' }) {
    if (!this.gitEnabled) return null;
    const msg = `baseline(iter-0): ${title} [${metricName}=${Number(metricValue).toFixed(6)}]`;
    return this.git.commitAll(msg, {
      body: `AutoResearch baseline commit\nMetric: ${metricName}=${metricValue}`,
      tag: 'iter-0-baseline',
      allowEmpty: true,
    });
  }

  /**
   * Commit a winning (KEEP) iteration onto the active research branch (tag: iter-N-keep).
   */
  commitKeep({ iteration, title, metricName, prevBest, metricValue, delta, bottleneck = '' }) {
    if (!this.gitEnabled) return null;
    const deltaStr = typeof delta === 'number' ? `${delta >= 0 ? '+' : ''}${delta.toFixed(6)}` : 'N/A';
    const msg = `keep(iter-${iteration}): ${title}`;
    const body = [
      `Metric (${metricName}): ${Number(prevBest).toFixed(6)} -> ${Number(metricValue).toFixed(6)} (delta=${deltaStr})`,
      bottleneck ? `Primary Bottleneck: ${bottleneck}` : '',
      `Run ID: ${this.runId}`,
    ]
      .filter(Boolean)
      .join('\n');
    return this.git.commitAll(msg, { body, tag: `iter-${iteration}-keep`, allowEmpty: true });
  }

  /**
   * Archive a failed (DISCARD / CRASH) iteration to `refs/autoresearch/failed/iter-N-<status>`
   * and perform a strict `git reset --hard HEAD && git clean -fd` rollback.
   */
  rollbackFailed({ iteration, status, title, details = '', fallbackSnapshot = null }) {
    if (this.gitEnabled) {
      return this.git.archiveFailedAndRollback({ iteration, status, title, details });
    }
    if (fallbackSnapshot) {
      this.restoreSnapshot(fallbackSnapshot);
    }
    return null;
  }

  _copyDir(src, dst) {
    fs.mkdirSync(dst, { recursive: true });
    for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
      if (entry.name === 'node_modules' || entry.name === '.git' || entry.name === 'runs') continue;
      const s = path.join(src, entry.name);
      const d = path.join(dst, entry.name);
      if (entry.isDirectory()) {
        this._copyDir(s, d);
      } else {
        fs.copyFileSync(s, d);
      }
    }
  }

  isEditable(relPath) {
    const norm = relPath.replace(/\\/g, '/').replace(/^\.\//, '');
    if (this.editableFiles.length === 0) return true;
    return this.editableFiles.includes(norm);
  }

  readFile(relPath) {
    const full = this._safeResolve(relPath);
    return fs.readFileSync(full, 'utf8');
  }

  listFiles() {
    const results = [];
    const walk = (dir, prefix = '') => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name === 'node_modules' || entry.name === '.git') continue;
        const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
        if (entry.isDirectory()) {
          walk(path.join(dir, entry.name), rel);
        } else {
          results.push(rel);
        }
      }
    };
    walk(this.runWorkspaceDir);
    return results;
  }

  /**
   * Snapshot editable files (for atomic rollback / ratchet history).
   */
  takeSnapshot() {
    const files = {};
    const targetList = this.editableFiles.length ? this.editableFiles : this.listFiles();
    for (const rel of targetList) {
      const full = this._safeResolve(rel);
      if (fs.existsSync(full)) {
        files[rel] = fs.readFileSync(full, 'utf8');
      }
    }
    const hash = crypto
      .createHash('sha256')
      .update(JSON.stringify(files))
      .digest('hex')
      .slice(0, 12);
    return { hash, ts: new Date().toISOString(), files };
  }

  restoreSnapshot(snapshot) {
    for (const [rel, content] of Object.entries(snapshot.files)) {
      const full = this._safeResolve(rel);
      fs.mkdirSync(path.dirname(full), { recursive: true });
      fs.writeFileSync(full, content, 'utf8');
    }
  }

  /**
   * Apply a patch to an editable file while enforcing sandbox boundary guardrails.
   */
  applyPatch(relPath, newContent) {
    const norm = relPath.replace(/\\/g, '/').replace(/^\.\//, '');
    if (!this.isEditable(norm)) {
      throw new Error(`SANDBOX_VIOLATION: File "${norm}" is immutable and outside editableFiles [${this.editableFiles.join(', ')}]`);
    }
    const full = this._safeResolve(norm);
    const oldContent = fs.existsSync(full) ? fs.readFileSync(full, 'utf8') : '';
    fs.writeFileSync(full, newContent, 'utf8');
    let unifiedDiff = '';
    if (this.gitEnabled && this.git.getHeadSha()) {
      unifiedDiff = this.git.diffWorkingTree(norm);
    }
    if (!unifiedDiff) {
      unifiedDiff = computeUnifiedDiff(oldContent, newContent, norm);
    }
    const stats = diffStats(unifiedDiff);
    return { file: norm, fullPath: full, oldContent, newContent, unifiedDiff, stats };
  }

  /**
   * Execute evaluation / experiment command in isolated child process with strict timeout.
   * Supports special token `$NODE` which resolves to the working Node.js runtime.
   */
  runCommand(commandStr, { timeoutMs = 15000 } = {}) {
    return new Promise((resolve) => {
      const startedAt = Date.now();
      const { execPath, env } = resolveNodeRuntime();

      // Determine how to invoke: if command starts with "node " or "$NODE ", invoke execPath directly for max reliability!
      const trimmed = commandStr.trim();
      let child;
      if (/^(\$NODE|node)\s+/i.test(trimmed)) {
        const rest = trimmed.replace(/^(\$NODE|node)\s+/i, '').trim();
        const args = this._splitArgs(rest);
        child = spawn(execPath, args, {
          cwd: this.runWorkspaceDir,
          env,
          windowsHide: true,
        });
      } else {
        child = spawn(trimmed, {
          cwd: this.runWorkspaceDir,
          env,
          shell: true,
          windowsHide: true,
        });
      }

      let stdout = '';
      let stderr = '';
      let timedOut = false;

      const timer = setTimeout(() => {
        timedOut = true;
        try {
          child.kill('SIGKILL');
        } catch {
          // ignore
        }
      }, timeoutMs);

      child.stdout.on('data', (chunk) => {
        stdout += chunk.toString('utf8');
        if (stdout.length > 200_000) stdout = stdout.slice(-200_000);
      });

      child.stderr.on('data', (chunk) => {
        stderr += chunk.toString('utf8');
        if (stderr.length > 200_000) stderr = stderr.slice(-200_000);
      });

      child.on('error', (err) => {
        clearTimeout(timer);
        resolve({
          exitCode: -1,
          timedOut,
          durationMs: Date.now() - startedAt,
          stdout,
          stderr: stderr + '\n' + err.message,
          command: commandStr,
        });
      });

      child.on('close', (code) => {
        clearTimeout(timer);
        resolve({
          exitCode: code === null ? -1 : code,
          timedOut,
          durationMs: Date.now() - startedAt,
          stdout,
          stderr,
          command: commandStr,
        });
      });
    });
  }

  _safeResolve(relPath) {
    const resolved = path.resolve(this.runWorkspaceDir, relPath);
    if (!resolved.startsWith(this.runWorkspaceDir)) {
      throw new Error(`SANDBOX_VIOLATION: Path traversal detected: ${relPath}`);
    }
    return resolved;
  }

  _splitArgs(str) {
    const args = [];
    let cur = '';
    let quote = null;
    for (let i = 0; i < str.length; i++) {
      const ch = str[i];
      if (quote) {
        if (ch === quote) quote = null;
        else cur += ch;
      } else if (ch === '"' || ch === "'") {
        quote = ch;
      } else if (/\s/.test(ch)) {
        if (cur) {
          args.push(cur);
          cur = '';
        }
      } else {
        cur += ch;
      }
    }
    if (cur) args.push(cur);
    return args;
  }
}
