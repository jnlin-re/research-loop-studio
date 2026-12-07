// Dev tool: run every stage file of a ladder through the track's immutable eval in a temp workspace, print scores.
// usage: node tools/ladder_check.mjs <ladderDir> <workspaceDir> <engineFileName>
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import os from 'node:os';

const [ladderDir, workspaceDir, engineName] = process.argv.slice(2);
const files = fs.readdirSync(ladderDir).filter((f) => /^s\d+-.*\.mjs$/.test(f)).sort();
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ladder-'));
const env = { ...process.env, ELECTRON_RUN_AS_NODE: '1' };

function runEval(dir) {
  const r = spawnSync(process.execPath, ['eval.mjs'], { cwd: dir, env, encoding: 'utf8', timeout: 60000 });
  const line = (r.stdout || '').split('\n').find((l) => l.startsWith('EVAL_RESULT:'));
  if (!line) return { crashed: true, err: (r.stderr || '').split('\n').filter(Boolean).slice(0, 3).join(' | ') };
  const j = JSON.parse(line.slice('EVAL_RESULT:'.length));
  return { primary: j.primary_metric, sec: j.secondary };
}

for (const f of ['(baseline)', ...files]) {
  fs.rmSync(tmp, { recursive: true, force: true });
  fs.cpSync(workspaceDir, tmp, { recursive: true });
  if (f !== '(baseline)') fs.copyFileSync(path.join(ladderDir, f), path.join(tmp, engineName));
  const res = runEval(tmp);
  if (res.crashed) console.log(`${f.padEnd(40)} CRASH ${res.err}`);
  else {
    const s = res.sec;
    const keys = Object.entries(s)
      .filter(([k, v]) => typeof v === 'number')
      .map(([k, v]) => `${k}=${v}`)
      .join(' ');
    console.log(`${f.padEnd(40)} primary=${res.primary} ${s.gateFailed ? 'GATE_FAIL ' + s.gateReasons.join(';') : ''}\n    ${keys}`);
  }
}
fs.rmSync(tmp, { recursive: true, force: true });
