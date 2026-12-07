/**
 * IMMUTABLE DISTRIBUTED TRACE EVALUATOR (do not edit during AutoResearch runs).
 *
 * Discrete-event simulation of an edge<->cloud streaming-WAM deployment:
 *   edge robot (e.g. 8 GB RTX 4060 laptop / NUC)  --shared uplink FIFO-->  cloud GPU (batched video planner)
 *   --downlink-->  edge action expert at 100 Hz.  Plans are action chunks (10 samples, 33.3 ms apart).
 *
 * The editable scheduler decides: (1) payload encoding, (2) cloud batching/admission, (3) speculative rollout.
 *
 *   system_slo_score = 0.30*SLO(<100ms) + 0.15*(1 - min(1, P99_delivered/250ms)) + 0.10*min(1, bwReduction/0.9)
 *                    + 0.15*throughput + 0.30*trajectoryFidelity
 *   gate: trajectoryFidelity < 0.08 (rms tracking error > ~0.2 m)  =>  primary_metric = 0 (degenerate "compress everything" cheat)
 */
import { createScheduler } from './edge_cloud_scheduler.mjs';
import { TRACES, DURATION_S, PLAN_HZ, RAW_BYTES } from './traces.mjs';

const PLAN_DT = 1 / PLAN_HZ;
const CHUNK_N = 10;
const CONTROL_DT = 0.01;
const SLO_MS = 100;
const LOST_PENALTY_MS = 250;
const EDGE_COMPUTE_MS = 3;
const HEADER_BYTES = 256;
const SENDER_STALE_DROP_S = 0.5;
const MAX_BATCH = 8;
const serviceMs = (b) => 8 + 3.5 * b;
const GATE_FIDELITY = 0.08;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r) => Math.sqrt(-2 * Math.log(Math.max(1e-12, r()))) * Math.cos(2 * Math.PI * r());
const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
function percentile(a, p) {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}

function trajectory(robot, events) {
  const phi = robot * 0.9;
  return (t) => {
    let q = 0.35 * Math.sin(2 * Math.PI * 0.4 * t + phi) + 0.12 * Math.sin(2 * Math.PI * 1.1 * t + 2 * phi);
    for (const tc of events) q += 0.05 * Math.sin(2 * Math.PI * 7 * (t - tc)) * Math.exp(-(((t - tc) / 0.25) ** 2));
    return q;
  };
}
function saliencyAt(t, events) {
  let s = 0;
  for (const tc of events) s = Math.max(s, Math.exp(-(((t - tc) / 0.3) ** 2)));
  return s;
}
function fidelityOfEncoding(keepRatio, bits) {
  const coverage = 1 - Math.pow(1 - keepRatio, 4);
  return coverage * (1 - Math.pow(2, -(bits - 1)));
}
function inBlackout(trace, t) {
  return trace.blackouts.some(([s, e]) => t >= s && t < e);
}

function runTrace(trace) {
  const rand = mulberry32(trace.seed);
  const sched = createScheduler({ robots: trace.robots });
  const traj = Array.from({ length: trace.robots }, (_, r) => trajectory(r, trace.contactEvents.map((e) => e + r * 0.02)));
  const events = [];
  const push = (time, type, data) => { events.push({ time, type, data }); };
  const popNext = () => {
    let bi = 0;
    for (let i = 1; i < events.length; i++) if (events[i].time < events[bi].time) bi = i;
    return events.splice(bi, 1)[0];
  };

  const link = { bwMbps: trace.bw(0), e2eDelayMs: 40, lossRate: 0, uplinkBacklogMs: 0 };
  let uplinkFreeAt = 0;
  const queue = [];
  let gpuBusyUntil = 0;
  let wakeScheduledFor = -1;
  let nextId = 1;
  const reqs = new Map();
  const received = Array.from({ length: trace.robots }, () => []);
  let attempted = 0;
  let sentBytes = 0;
  let wireLatencyMs = [];
  const deliveredLatMs = [];
  let onTime = 0;

  const jitter = () => {
    let j = Math.abs(gauss(rand)) * trace.jitterSigmaMs;
    if (trace.spikeProb && rand() < trace.spikeProb) j += -Math.log(Math.max(1e-9, rand())) * (trace.spikeMeanMs || 50);
    return j;
  };

  for (let r = 0; r < trace.robots; r++) {
    for (let k = 0; k * PLAN_DT < DURATION_S - 0.35; k++) push(k * PLAN_DT + (r * PLAN_DT) / trace.robots, 'capture', { robot: r });
  }

  const tryLaunch = (now) => {
    if (now < gpuBusyUntil || queue.length === 0) return;
    const decision = sched.schedule({
      now: now * 1000,
      queue: queue.map((q) => ({ id: q.id, robotId: q.robot, obsT: q.obsT * 1000, arrivedT: q.arrivedT * 1000, deadlineT: q.obsT * 1000 + SLO_MS, bytes: q.bytes, saliency: q.saliency })),
      serviceMs,
      maxBatch: MAX_BATCH,
    }) || {};
    for (const id of decision.drop || []) {
      const i = queue.findIndex((q) => q.id === id);
      if (i >= 0) queue.splice(i, 1);
    }
    const batch = [];
    for (const id of decision.batch || []) {
      const i = queue.findIndex((q) => q.id === id);
      if (i >= 0 && batch.length < MAX_BATCH) batch.push(queue.splice(i, 1)[0]);
    }
    if (batch.length) {
      const done = now + serviceMs(batch.length) / 1000;
      gpuBusyUntil = done;
      push(done, 'gpuDone', { batch });
    } else if (decision.waitMs > 0 && queue.length) {
      const at = now + Math.min(50, decision.waitMs) / 1000;
      if (at > wakeScheduledFor) { wakeScheduledFor = at; push(at, 'wake', {}); }
    }
  };

  while (events.length) {
    const ev = popNext();
    const now = ev.time;
    if (ev.type === 'capture') {
      const r = ev.data.robot;
      attempted += 1;
      link.uplinkBacklogMs = Math.max(0, (uplinkFreeAt - now) * 1000);
      const sal = saliencyAt(now, trace.contactEvents.map((e) => e + r * 0.02));
      const enc = sched.encode({ robotId: r, t: now * 1000, saliency: sal, robots: trace.robots, link: { ...link } }) || {};
      const keepRatio = Math.min(1, Math.max(0.02, Number.isFinite(enc.keepRatio) ? enc.keepRatio : 1));
      const bits = Math.min(16, Math.max(1, Math.round(Number.isFinite(enc.bits) ? enc.bits : 16)));
      const bytes = Math.ceil(RAW_BYTES * keepRatio * (bits / 16)) + HEADER_BYTES;
      const start = Math.max(now, uplinkFreeAt);
      if (start - now > SENDER_STALE_DROP_S) { wireLatencyMs.push(LOST_PENALTY_MS); continue; } // sender-side stale discard
      const bw = Math.max(0.5, trace.bw(start));
      const txS = (bytes * 8) / (bw * 1e6);
      uplinkFreeAt = start + txS;
      sentBytes += bytes;
      push(uplinkFreeAt, 'uplinkDone', { bw });
      const lost = inBlackout(trace, start) || rand() < trace.loss(start);
      if (lost) { wireLatencyMs.push(LOST_PENALTY_MS); continue; }
      const id = nextId++;
      const req = { id, robot: r, obsT: now, bytes, saliency: sal, dist: 1 - fidelityOfEncoding(keepRatio, bits), arrivedT: 0 };
      reqs.set(id, req);
      req.arrivedT = uplinkFreeAt + (trace.rttMs(start) / 2 + jitter()) / 1000;
      push(req.arrivedT, 'cloudArrive', { id });
    } else if (ev.type === 'uplinkDone') {
      link.bwMbps = ev.data.bw;
    } else if (ev.type === 'cloudArrive') {
      queue.push(reqs.get(ev.data.id));
      tryLaunch(now);
    } else if (ev.type === 'wake') {
      tryLaunch(now);
    } else if (ev.type === 'gpuDone') {
      for (const req of ev.data.batch) {
        const lostDown = inBlackout(trace, now) || rand() < trace.loss(now);
        if (lostDown) { wireLatencyMs.push(LOST_PENALTY_MS); continue; }
        const arriveEdge = now + (trace.rttMs(now) / 2 + jitter()) / 1000;
        const chunk = [];
        for (let k = 0; k < CHUNK_N; k++) {
          const sigma = 0.003 + 0.0006 * k + 0.18 * req.dist * (1 + 2.5 * req.saliency);
          chunk.push(traj[req.robot](req.obsT + k * PLAN_DT) + sigma * gauss(rand));
        }
        push(arriveEdge, 'edgeRecv', { robot: req.robot, obsT: req.obsT, chunk, arriveEdge });
      }
      tryLaunch(now);
    } else if (ev.type === 'edgeRecv') {
      const d = ev.data;
      const latMs = (d.arriveEdge - d.obsT) * 1000 + EDGE_COMPUTE_MS;
      wireLatencyMs.push(Math.min(LOST_PENALTY_MS, latMs));
      deliveredLatMs.push(Math.min(LOST_PENALTY_MS, latMs));
      if (latMs <= SLO_MS) onTime += 1;
      received[d.robot].push({ obsT: d.obsT, arriveT: d.arriveEdge, chunk: d.chunk });
      link.e2eDelayMs = 0.8 * link.e2eDelayMs + 0.2 * latMs;
      link.lossRate = 0.98 * link.lossRate;
      sched.onDelivery?.({ robotId: d.robot, delayMs: latMs });
    }
  }
  // plans that never completed before the horizon count as lost
  while (wireLatencyMs.length < attempted) wireLatencyMs.push(LOST_PENALTY_MS);

  // --- edge control loop (100 Hz), evaluated after all deliveries are known ---
  const sqErr = [];
  for (let r = 0; r < trace.robots; r++) {
    const plans = received[r].sort((a, b) => a.arriveT - b.arriveT);
    let pi = 0;
    let latest = null;
    for (let t = 0.2; t < DURATION_S - 0.3; t += CONTROL_DT) {
      while (pi < plans.length && plans[pi].arriveT <= t) {
        if (!latest || plans[pi].obsT > latest.obsT) latest = plans[pi];
        pi += 1;
      }
      let q;
      if (!latest) {
        q = traj[r](0);
      } else {
        const tau = t - latest.obsT;
        const pos = tau / PLAN_DT;
        if (pos <= CHUNK_N - 1) {
          const i = Math.floor(pos);
          const f = pos - i;
          q = latest.chunk[i] * (1 - f) + latest.chunk[Math.min(CHUNK_N - 1, i + 1)] * f;
        } else {
          q = sched.speculate({
            robotId: r, t: t * 1000, tauMs: tau * 1000, chunk: latest.chunk.slice(), planDtMs: PLAN_DT * 1000,
            lastDeliveryAgeMs: (t - latest.arriveT) * 1000, link: { ...link },
          });
        }
      }
      if (typeof q !== 'number' || !Number.isFinite(q)) throw new Error(`Numerical instability detected: speculative action is ${q}`);
      const e = q - traj[r](t);
      sqErr.push(e * e);
    }
  }
  return {
    id: trace.id,
    attempted,
    sentBytes,
    rawBytes: attempted * RAW_BYTES,
    onTimeRate: onTime / Math.max(1, attempted),
    delivered: onTime,
    wireLatencyMs,
    deliveredLatMs,
    rms: Math.sqrt(mean(sqErr)),
    throughput: onTime / (trace.robots * PLAN_HZ * (DURATION_S - 0.35)),
  };
}

const results = TRACES.map(runTrace);
const pooledDelivered = results.flatMap((r) => r.deliveredLatMs); // tail latency of plans that actually arrived (losses are charged to SLO/throughput)
const slo = mean(results.map((r) => r.onTimeRate));
const p99 = pooledDelivered.length ? percentile(pooledDelivered, 0.99) : LOST_PENALTY_MS;
const bwReduction = 1 - results.reduce((s, r) => s + r.sentBytes, 0) / results.reduce((s, r) => s + r.rawBytes, 0);
const throughput = mean(results.map((r) => r.throughput));
const rms = mean(results.map((r) => r.rms));
const fidelity = Math.exp(-rms / 0.08);

const score = 0.3 * slo + 0.15 * (1 - Math.min(1, p99 / LOST_PENALTY_MS)) + 0.1 * Math.min(1, bwReduction / 0.9) + 0.15 * Math.min(1, throughput) + 0.3 * fidelity;
const gateFailed = fidelity < GATE_FIDELITY;
const gateReasons = gateFailed ? [`trajectory fidelity ${fidelity.toFixed(3)} < ${GATE_FIDELITY} (rms tracking error ${rms.toFixed(4)})`] : [];

for (const r of results) {
  console.log(`[eval] ${r.id.padEnd(22)} SLO=${(r.onTimeRate * 100).toFixed(1)}% p99=${(r.deliveredLatMs.length ? percentile(r.deliveredLatMs, 0.99) : LOST_PENALTY_MS).toFixed(0)}ms bwSaved=${((1 - r.sentBytes / r.rawBytes) * 100).toFixed(1)}% rms=${r.rms.toFixed(4)}`);
}
console.log(`[eval] pooled: SLO=${slo.toFixed(4)} p99=${p99.toFixed(1)}ms bwReduction=${bwReduction.toFixed(4)} throughput=${throughput.toFixed(4)} fidelity=${fidelity.toFixed(4)}`);
if (gateFailed) console.log(`[eval] GATE_FAIL: ${gateReasons.join(' | ')}`);

console.log('EVAL_RESULT: ' + JSON.stringify({
  primary_metric: Number((gateFailed ? 0 : score).toFixed(6)),
  secondary: {
    gateFailed,
    gateReasons,
    scoreIfUngated: Number(score.toFixed(6)),
    sloAttainment: Number(slo.toFixed(5)),
    p99EndToEndMs: Number(p99.toFixed(2)),
    bandwidthReduction: Number(bwReduction.toFixed(5)),
    effectiveThroughput: Number(throughput.toFixed(5)),
    trajectoryFidelity: Number(fidelity.toFixed(5)),
    rmsTrackingErrorM: Number(rms.toFixed(5)),
  },
  worstCases: gateFailed
    ? gateReasons.map((g) => ({ gateViolation: g }))
    : results
        .map((r) => ({ trace: r.id, slo: Number((r.onTimeRate).toFixed(3)), p99Ms: Number((r.deliveredLatMs.length ? percentile(r.deliveredLatMs, 0.99) : LOST_PENALTY_MS).toFixed(0)), rms: Number(r.rms.toFixed(4)) }))
        .sort((a, b) => a.slo - b.slo)
        .slice(0, 3),
}));




