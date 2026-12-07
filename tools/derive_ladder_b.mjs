// One-off authoring helper: derives later edge-cloud ladder stages from stage 1 by small, reviewable edits.
import fs from 'node:fs';
import path from 'node:path';

const dir = path.resolve('src/engine/ladders/edge-cloud');
const s1 = fs.readFileSync(path.join(dir, 's1-saliency-latent-compression.mjs'), 'utf8');
function sub(src, from, to, label) {
  if (!src.includes(from)) throw new Error(`anchor missing: ${label}`);
  return src.replace(from, to);
}
const write = (name, body) => fs.writeFileSync(path.join(dir, name), body);

// ---- stage 2: deadline-aware EDF batching with per-robot coalescing ----
const edf = `    schedule({ now, queue, serviceMs, maxBatch }) {
      // Coalesce: only the newest request per robot is worth serving; older ones are superseded.
      const newest = new Map();
      for (const q of queue) {
        const cur = newest.get(q.robotId);
        if (!cur || q.obsT > cur.obsT) newest.set(q.robotId, q);
      }
      const drop = queue.filter((q) => newest.get(q.robotId) !== q).map((q) => q.id);
      // Earliest-deadline-first; discard requests that can no longer be useful even if launched right now.
      const live = [];
      for (const q of [...newest.values()].sort((a, b) => a.deadlineT - b.deadlineT)) {
        if (now + serviceMs(1) > q.deadlineT + CONFIG.staleDropMs) drop.push(q.id);
        else live.push(q);
      }
      return { batch: live.slice(0, maxBatch).map((q) => q.id), drop };
    },`;
let s2 = s1;
s2 = sub(s2, ' * Stage 1 - saliency-aware latent-delta compression with backlog-driven (AIMD) rate control.\n * Contact-salient frames keep more channels at higher precision; the global compression scale backs off\n * multiplicatively when the shared uplink queue builds up and recovers additively when it drains.',
  ' * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.\n * Earliest-deadline-first dynamic batching with per-robot request coalescing (superseded frames are dropped) and\n * hopeless-request shedding, so one shared cloud GPU serves many arms without an ever-growing FIFO backlog.', 's2 header');
s2 = sub(s2, '  minScale: 0.25,\n', '  minScale: 0.25,\n  staleDropMs: 150,\n', 's2 cfg');
s2 = sub(s2, '    schedule({ queue }) {\n      return { batch: [queue[0].id] };\n    },', edf, 's2 schedule');
write('s2-deadline-aware-edf-batching.mjs', s2);

// ---- stage 3 (exploratory): jitter-aware speculative rollout using a fixed-size ring buffer ----
let s3 = s2;
s3 = sub(s3, ' * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.',
  ' * Stage 3 - jitter-aware speculative rollout: the edge keeps a 4-slot ring buffer of recent plan tails per robot\n * and extrapolates from the last two entries when the cloud plan is late.\n * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.', 's3 header');
s3 = sub(s3, 'export function createScheduler() {\n  let scale = 1.0;\n', 'export function createScheduler() {\n  let scale = 1.0;\n  const rings = new Map();\n', 's3 rings');
s3 = sub(s3, `    speculate({ chunk }) {
      return chunk[chunk.length - 1];
    },`, `    speculate({ robotId, t, chunk }) {
      if (!rings.has(robotId)) rings.set(robotId, { slots: new Array(4), head: 0 });
      const ring = rings.get(robotId);
      ring.slots[ring.head % 4] = { q: chunk[chunk.length - 1], t };
      ring.head += 1;
      const last = ring.slots[(ring.head - 1) % 4];
      const prev = ring.slots[(ring.head - 2) % 4];
      const velocity = (last.q - prev.q) / Math.max(1, last.t - prev.t);
      return last.q + velocity * CONFIG.extrapolationMs;
    },`, 's3 speculate');
s3 = sub(s3, '  staleDropMs: 150,\n', '  staleDropMs: 150,\n  extrapolationMs: 40,\n', 's3 cfg');
write('s3-ring-buffer-speculative-rollout.mjs', s3);

// ---- stage 4 (exploratory): maximum bandwidth squeeze ----
let s4 = s2;
s4 = sub(s4, ' * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.',
  ' * Stage 4 - maximum bandwidth squeeze: ship only 6% of the channels at 3 bits for every frame (salient or not)\n * to push the bandwidth-reduction term to its cap.\n * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.', 's4 header');
s4 = sub(s4, '  keepBase: 0.35,\n  bitsBase: 6,\n  keepSalient: 0.7,\n  bitsSalient: 8,\n', '  keepBase: 0.06,\n  bitsBase: 3,\n  keepSalient: 0.06,\n  bitsSalient: 3,\n', 's4 cfg');
write('s4-max-bandwidth-squeeze.mjs', s4);

// ---- stage 5: damped least-squares-slope speculative rollout (correct) ----
let s5 = s2;
s5 = sub(s5, ' * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.',
  ' * Stage 5 - jitter-aware speculative action rollout: when the plan chunk is exhausted (link outage / handover),\n * extrapolate along a least-squares slope of the last 5 chunk samples with exponential damping, so the edge\n * keeps moving plausibly for a few hundred ms and then converges to a hold instead of drifting away.\n * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.', 's5 header');
s5 = sub(s5, '  staleDropMs: 150,\n', '  staleDropMs: 150,\n  slopeWindow: 5,\n  dampingS: 0.25,\n', 's5 cfg');
s5 = sub(s5, `    speculate({ chunk }) {
      return chunk[chunk.length - 1];
    },`, `    speculate({ chunk, tauMs, planDtMs }) {
      const n = Math.min(CONFIG.slopeWindow, chunk.length);
      const ys = chunk.slice(chunk.length - n);
      const xm = (n - 1) / 2;
      const ym = ys.reduce((s, v) => s + v, 0) / n;
      let num = 0;
      let den = 0;
      for (let i = 0; i < n; i++) {
        num += (i - xm) * (ys[i] - ym);
        den += (i - xm) * (i - xm);
      }
      const slopePerS = den > 0 ? num / den / (planDtMs / 1000) : 0;
      const extraS = Math.max(0, tauMs - (chunk.length - 1) * planDtMs) / 1000;
      return chunk[chunk.length - 1] + slopePerS * CONFIG.dampingS * (1 - Math.exp(-extraS / CONFIG.dampingS));
    },`, 's5 speculate');
write('s5-damped-ls-speculative-rollout.mjs', s5);

// ---- stage 6: tail-latency control (tighter stale shedding + earlier back-off) ----
let s6 = s5;
s6 = sub(s6, ' * Stage 5 - jitter-aware speculative action rollout:', ' * Stage 6 - tail-latency control: shed requests earlier once they are 80 ms past their deadline (instead of 150 ms)\n * and start AIMD back-off when the uplink queue exceeds 8 ms (instead of 15 ms). Found by a small grid around stage 5.\n * Stage 5 - jitter-aware speculative action rollout:', 's6 header');
s6 = sub(s6, '  staleDropMs: 150,\n', '  staleDropMs: 80,\n', 's6 stale');
s6 = sub(s6, '  backlogHighMs: 15,\n', '  backlogHighMs: 8,\n', 's6 backlog');
write('s6-tail-latency-control.mjs', s6);
console.log('derived edge-cloud s2..s6');
