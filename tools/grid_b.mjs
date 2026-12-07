// quick parameter exploration around stage 5 (dev only)
import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os'; import { spawnSync } from 'node:child_process';
const base = fs.readFileSync('src/engine/ladders/edge-cloud/s5-damped-ls-speculative-rollout.mjs','utf8');
const variants = {
  'as-is': [],
  'stale400': [['staleDropMs: 150','staleDropMs: 400']],
  'stale80': [['staleDropMs: 150','staleDropMs: 80']],
  'keep.45b7': [['keepBase: 0.35','keepBase: 0.45'],['bitsBase: 6','bitsBase: 7']],
  'keep.25b5': [['keepBase: 0.35','keepBase: 0.25'],['bitsBase: 6','bitsBase: 5']],
  'backlog8': [['backlogHighMs: 15','backlogHighMs: 8']],
  'backlog30': [['backlogHighMs: 15','backlogHighMs: 30']],
  'salient.85b8': [['keepSalient: 0.7','keepSalient: 0.85']],
  'damp.4': [['dampingS: 0.25','dampingS: 0.4']],
  'damp.15': [['dampingS: 0.25','dampingS: 0.15']],
  'combo': [['staleDropMs: 150','staleDropMs: 400'],['backlogHighMs: 15','backlogHighMs: 8'],['keepSalient: 0.7','keepSalient: 0.85']],
};
const tmp = fs.mkdtempSync(path.join(os.tmpdir(),'grid-'));
for (const [name, subs] of Object.entries(variants)) {
  fs.rmSync(tmp,{recursive:true,force:true}); fs.cpSync('workspaces/icdcs2027-edge-cloud-wam', tmp, {recursive:true});
  let s = base; for (const [a,b] of subs) { if(!s.includes(a)) throw new Error(a); s = s.replace(a,b); }
  fs.writeFileSync(path.join(tmp,'edge_cloud_scheduler.mjs'), s);
  const r = spawnSync(process.execPath,['eval.mjs'],{cwd:tmp,env:{...process.env,ELECTRON_RUN_AS_NODE:'1'},encoding:'utf8'});
  const line = r.stdout.split('\n').find(l=>l.startsWith('EVAL_RESULT:')); const j = JSON.parse(line.slice(12));
  console.log(name.padEnd(14), j.primary_metric, JSON.stringify(j.secondary).replace(/"/g,'').slice(0,190));
}
