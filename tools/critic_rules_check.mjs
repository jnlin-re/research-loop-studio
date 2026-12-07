import fs from 'node:fs'; import path from 'node:path';
import { reviewCodeRisks } from '../src/engine/criticRules.mjs';
const roots = ['src/engine/ladders/wam-icml','src/engine/ladders/edge-cloud'];
for (const r of roots) for (const f of fs.readdirSync(r).filter(x=>/^s\d/.test(x)).sort()) {
  const res = reviewCodeRisks(fs.readFileSync(path.join(r,f),'utf8'));
  console.log(f.padEnd(44), res.ruleIds.length ? res.ruleIds.join(',') : 'CLEAN');
}
for (const f of ['workspaces/icml2027-streaming-wam-inference/streaming_wam_engine.mjs','workspaces/icdcs2027-edge-cloud-wam/edge_cloud_scheduler.mjs']) console.log(path.basename(f).padEnd(44), reviewCodeRisks(fs.readFileSync(f,'utf8')).ruleIds.join(',')||'CLEAN');
