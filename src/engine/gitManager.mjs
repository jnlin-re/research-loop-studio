import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

let cachedGitInfo = null;

/**
 * Locate git.exe across PATH, env var, and standard Windows install locations (including WinGet MinGit).
 */
export function detectGit(forceRefresh = false) {
  if (cachedGitInfo && !forceRefresh) return cachedGitInfo;

  const candidates = [];
  if (process.env.GIT_EXECUTABLE) candidates.push(process.env.GIT_EXECUTABLE);
  candidates.push('git');

  if (process.platform === 'win32') {
    const localAppData = process.env.LOCALAPPDATA || '';
    const userProfile = process.env.USERPROFILE || '';
    candidates.push(
      path.join(localAppData, 'Microsoft', 'WinGet', 'Links', 'git.exe'),
      'C:\\Program Files\\Git\\cmd\\git.exe',
      'C:\\Program Files\\Git\\bin\\git.exe',
      'C:\\Program Files (x86)\\Git\\cmd\\git.exe',
      path.join(localAppData, 'Programs', 'Git', 'cmd', 'git.exe'),
      path.join(userProfile, 'scoop', 'apps', 'git', 'current', 'cmd', 'git.exe'),
    );

    // Scan WinGet Packages folder for Git.MinGit / Git.Git portable binaries
    const wingetPkgs = path.join(localAppData, 'Microsoft', 'WinGet', 'Packages');
    if (fs.existsSync(wingetPkgs)) {
      try {
        for (const entry of fs.readdirSync(wingetPkgs, { withFileTypes: true })) {
          if (entry.isDirectory() && /^Git\.(MinGit|Git)/i.test(entry.name)) {
            const cmdGit = path.join(wingetPkgs, entry.name, 'cmd', 'git.exe');
            const binGit = path.join(wingetPkgs, entry.name, 'bin', 'git.exe');
            if (fs.existsSync(cmdGit)) candidates.push(cmdGit);
            if (fs.existsSync(binGit)) candidates.push(binGit);
          }
        }
      } catch {
        // ignore scan errors
      }
    }
  }

  for (const bin of candidates) {
    try {
      if (bin !== 'git' && !fs.existsSync(bin)) continue;
      const res = spawnSync(bin, ['--version'], {
        encoding: 'utf8',
        windowsHide: true,
        timeout: 4000,
      });
      if (res.status === 0 && /git version/i.test(res.stdout || '')) {
        cachedGitInfo = {
          available: true,
          executable: bin,
          version: (res.stdout || '').trim(),
        };
        return cachedGitInfo;
      }
    } catch {
      // try next candidate
    }
  }

  cachedGitInfo = {
    available: false,
    executable: null,
    version: null,
  };
  return cachedGitInfo;
}

/**
 * Git Repository Controller for both:
 * 1. Isolated per-run experiment workspaces (Karpathy-style Git Ratchet + archived failed refs)
 * 2. The root AutoResearch Studio project repository itself
 */
export class GitRepoManager {
  constructor(repoDir, { authorName = 'AutoResearch Agent', authorEmail = 'autoresearch@local' } = {}) {
    this.repoDir = path.resolve(repoDir);
    this.authorName = authorName;
    this.authorEmail = authorEmail;
  }

  static getGitInfo(forceRefresh = false) {
    return detectGit(forceRefresh);
  }

  isAvailable() {
    return detectGit().available;
  }

  isGitRepo() {
    return fs.existsSync(path.join(this.repoDir, '.git'));
  }

  exec(args, { allowFailure = false, timeoutMs = 15000 } = {}) {
    const info = detectGit();
    if (!info.available) {
      if (allowFailure) return { ok: false, code: -1, stdout: '', stderr: 'git executable not found' };
      throw new Error('Git is not installed or could not be located on this machine.');
    }
    const res = spawnSync(info.executable, args, {
      cwd: this.repoDir,
      encoding: 'utf8',
      windowsHide: true,
      timeout: timeoutMs,
      env: {
        ...process.env,
        GIT_TERMINAL_PROMPT: '0',
        GIT_AUTHOR_NAME: this.authorName,
        GIT_AUTHOR_EMAIL: this.authorEmail,
        GIT_COMMITTER_NAME: this.authorName,
        GIT_COMMITTER_EMAIL: this.authorEmail,
      },
    });
    const out = {
      ok: res.status === 0,
      code: res.status ?? -1,
      stdout: (res.stdout || '').trimEnd(),
      stderr: (res.stderr || '').trimEnd(),
    };
    if (!out.ok && !allowFailure) {
      throw new Error(`git ${args.join(' ')} failed (exit=${out.code}): ${out.stderr || out.stdout}`);
    }
    return out;
  }

  /**
   * Initialize a Git repository and set local identity + default branch.
   */
  init({ branch = 'main' } = {}) {
    fs.mkdirSync(this.repoDir, { recursive: true });
    if (!this.isGitRepo()) {
      const initRes = this.exec(['init', '-b', branch], { allowFailure: true });
      if (!initRes.ok) {
        this.exec(['init']);
        this.exec(['checkout', '-B', branch], { allowFailure: true });
      }
    }
    this.exec(['config', 'user.name', this.authorName]);
    this.exec(['config', 'user.email', this.authorEmail]);
    this.exec(['config', 'core.autocrlf', 'false']);
    this.exec(['config', 'core.quotepath', 'false']);
    return this.getStatus();
  }

  /**
   * Stage all changes and create a commit. Returns null if working tree is clean (unless allowEmpty).
   */
  commitAll(message, { body = '', tag = null, allowEmpty = false } = {}) {
    this.exec(['add', '-A']);
    const statusRes = this.exec(['status', '--porcelain']);
    if (!statusRes.stdout.trim() && !allowEmpty) {
      return null;
    }
    const args = ['commit', '-m', message];
    if (body) args.push('-m', body);
    if (allowEmpty) args.push('--allow-empty');
    this.exec(args);

    const sha = this.getHeadSha();
    const shortSha = this.getHeadSha(true);
    if (tag) {
      this.exec(['tag', '-f', tag, sha], { allowFailure: true });
    }
    return { sha, shortSha, tag, message };
  }

  /**
   * Archive a failed (DISCARD / CRASH) experiment state onto a non-polluting Git ref
   * `refs/autoresearch/failed/iter-N-<status>` AND then hard-reset the active branch back to HEAD!
   * This preserves 100% of failed experiments in Git for `git show` inspection without dirtying champion history.
   */
  archiveFailedAndRollback({ iteration, status, title, details = '' }) {
    const championSha = this.getHeadSha();
    const championBranch = this.getCurrentBranch();
    const refName = `refs/autoresearch/failed/iter-${iteration}-${String(status).toLowerCase()}`;
    let archivedSha = null;

    try {
      // Stage current failed edits & create a temporary commit on detached HEAD
      this.exec(['add', '-A']);
      const diffCheck = this.exec(['status', '--porcelain']);
      if (diffCheck.stdout.trim()) {
        // Create commit object directly using write-tree + commit-tree so active branch NEVER moves!
        const treeRes = this.exec(['write-tree']);
        const treeSha = treeRes.stdout.trim();
        const commitMsg = `${String(status).toLowerCase()}(iter-${iteration}): ${title}\n\n${details}`.trim();
        const commitRes = spawnSync(
          detectGit().executable,
          ['commit-tree', treeSha, '-p', championSha],
          {
            cwd: this.repoDir,
            input: commitMsg,
            encoding: 'utf8',
            windowsHide: true,
            env: {
              ...process.env,
              GIT_AUTHOR_NAME: this.authorName,
              GIT_AUTHOR_EMAIL: this.authorEmail,
              GIT_COMMITTER_NAME: this.authorName,
              GIT_COMMITTER_EMAIL: this.authorEmail,
            },
          },
        );
        if (commitRes.status === 0 && commitRes.stdout.trim()) {
          archivedSha = commitRes.stdout.trim();
          this.exec(['update-ref', refName, archivedSha]);
        }
      }
    } finally {
      // Always execute strict Git Ratchet rollback to champion HEAD
      this.exec(['reset', '--hard', championSha]);
      this.exec(['clean', '-fd']);
      if (championBranch && championBranch !== 'HEAD') {
        this.exec(['checkout', championBranch], { allowFailure: true });
      }
    }

    return {
      rolledBackTo: championSha.slice(0, 8),
      rolledBackToFull: championSha,
      archivedRef: archivedSha ? refName : null,
      archivedSha: archivedSha ? archivedSha.slice(0, 8) : null,
      archivedShaFull: archivedSha,
    };
  }

  /**
   * Compute native `git diff` against HEAD (including untracked/staged files if any).
   */
  diffWorkingTree(targetFile = null) {
    const args = ['diff', 'HEAD'];
    if (targetFile) args.push('--', targetFile);
    const res = this.exec(args, { allowFailure: true });
    return res.ok ? res.stdout : '';
  }

  getHeadSha(short = false) {
    const args = short ? ['rev-parse', '--short=8', 'HEAD'] : ['rev-parse', 'HEAD'];
    const res = this.exec(args, { allowFailure: true });
    return res.ok ? res.stdout.trim() : null;
  }

  getCurrentBranch() {
    const res = this.exec(['rev-parse', '--abbrev-ref', 'HEAD'], { allowFailure: true });
    return res.ok ? res.stdout.trim() : null;
  }

  /**
   * Return repository status (branch, HEAD, dirty files, git version).
   */
  getStatus() {
    const info = detectGit();
    if (!info.available || !this.isGitRepo()) {
      return {
        available: info.available,
        initialized: false,
        version: info.version,
        repoDir: this.repoDir,
        branch: null,
        headSha: null,
        shortSha: null,
        clean: true,
        changes: [],
      };
    }

    const branch = this.getCurrentBranch();
    const headSha = this.getHeadSha(false);
    const shortSha = this.getHeadSha(true);
    const porcelain = this.exec(['status', '--porcelain'], { allowFailure: true }).stdout;
    const changes = porcelain
      ? porcelain
          .split('\n')
          .filter(Boolean)
          .map((line) => ({
            code: line.slice(0, 2).trim(),
            file: line.slice(3).trim(),
          }))
      : [];

    return {
      available: true,
      initialized: true,
      version: info.version,
      repoDir: this.repoDir,
      branch,
      headSha,
      shortSha,
      clean: changes.length === 0,
      changes,
    };
  }

  /**
   * Return commit log on active branch + all archived failed experiment refs.
   */
  getHistory(limit = 40) {
    if (!this.isAvailable() || !this.isGitRepo()) {
      return { commits: [], failedRefs: [] };
    }

    const SEP = '\x1f';
    const REC = '\x1e';
    const fmt = ['%H', '%h', '%aI', '%an', '%s', '%b', '%D'].join(SEP) + REC;
    const logRes = this.exec(['log', `-${limit}`, `--pretty=format:${fmt}`], { allowFailure: true });
    const commits = [];
    if (logRes.ok && logRes.stdout) {
      for (const rec of logRes.stdout.split(REC)) {
        const trimmed = rec.trim();
        if (!trimmed) continue;
        const [sha, shortSha, date, author, subject, body, refs] = trimmed.split(SEP);
        commits.push({
          sha,
          shortSha,
          date,
          author,
          subject,
          body: (body || '').trim(),
          refs: (refs || '')
            .split(',')
            .map((r) => r.trim())
            .filter(Boolean),
          kind: /^keep\(/i.test(subject) ? 'KEEP' : /^baseline/i.test(subject) ? 'BASELINE' : 'COMMIT',
        });
      }
    }

    // List archived failed experiment refs under refs/autoresearch/failed/*
    const failedRefs = [];
    const refRes = this.exec(
      ['for-each-ref', '--sort=-committerdate', `--format=%(refname)${SEP}%(objectname)${SEP}%(objectname:short=8)${SEP}%(committerdate:iso-strict)${SEP}%(subject)`, 'refs/autoresearch/failed'],
      { allowFailure: true },
    );
    if (refRes.ok && refRes.stdout) {
      for (const line of refRes.stdout.split('\n').filter(Boolean)) {
        const [ref, sha, shortSha, date, subject] = line.split(SEP);
        failedRefs.push({
          ref,
          sha,
          shortSha,
          date,
          subject,
          kind: /crash/i.test(ref) ? 'CRASH' : 'DISCARD',
        });
      }
    }

    return { commits, failedRefs };
  }

  /**
   * Return full `git show` diff & stats for a given commit SHA or ref.
   */
  showCommit(ref) {
    if (!ref || !/^[a-zA-Z0-9._/\-~^]+$/.test(ref)) {
      throw new Error(`Invalid Git ref: ${ref}`);
    }
    const stat = this.exec(['show', '--stat', '--format=fuller', ref]);
    const patch = this.exec(['show', '--format=', ref]);
    return {
      ref,
      stat: stat.stdout,
      patch: patch.stdout,
    };
  }
}
