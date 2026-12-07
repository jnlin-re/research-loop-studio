/**
 * IMMUTABLE TWO-TIER GATED EVALUATOR (do not edit during AutoResearch runs).
 *
 * Tier-1  video-inference screening : revisit/occlusion recall, contact physics consistency,
 *                                     latency + memory hard gates (violation => score 0, "fused").
 * Tier-2  decoupled-WAM downstream   : frozen action decoder on recalled latents -> stage success + action error.
 *
 *   composite_score = 0.50*success + 0.30*(1 - min(1, meanActionErr/ERR_SCALE)) + 0.20*contactConsistency
 *   primary_metric  = gateFailed ? 0 : composite_score        (maximize)
 */
import { createEngine } from './streaming_wam_engine.mjs';
import {
  D, makeMemoryScenario, makeContactScenario, loadBridgeScenarios, decode,
} from './world.mjs';

// ---- latency model (deterministic, op-count based; wall-clock only sanity-checked) ----
const LAT_BASE_MS = 2.0;
const LAT_STEP_MS = 1.6;
const LAT_RLS_MS_PER_P2 = 0.0006;
// ---- hard gates ----
const GATE_CONTACT_MEAN_LAT_MS = 11.0;
const GATE_P99_LAT_MS = 30.0;
const GATE_MEMORY_ENTRIES = 256;
const GATE_WALL_MS_PER_FRAME = 25.0;
// ---- scoring constants ----
const ERR_SCALE = 1.2;
const SUCCESS_REL_TOL = 0.18;

const MEM_SEEDS = [101, 102, 103, 9101];
const CONTACT_SEEDS = [201, 202, 203, 9201];

function finiteVec(v, n, what) {
  if (!v || v.length !== n) throw new Error(`Invalid ${what}: expected length ${n}, got ${v?.length}`);
  for (let i = 0; i < n; i++) {
    if (typeof v[i] !== 'number' || !Number.isFinite(v[i])) {
      throw new Error(`Numerical instability detected: ${what}[${i}] is ${v[i]}`);
    }
  }
  return v;
}
const norm2 = (v) => v.reduce((s, x) => s + x * x, 0);
const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
const clamp01 = (x) => Math.max(0, Math.min(1, x));
function percentile(a, p) {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}
function frameLatency(steps, featureDim) {
  const st = Number.isFinite(steps) ? Math.max(0, Math.min(64, Math.round(steps))) : 64;
  return LAT_BASE_MS + LAT_STEP_MS * st + LAT_RLS_MS_PER_P2 * featureDim * featureDim;
}

let memScenarios;
let contactScenarios;
if (process.env.WAM_TRACE_JSON) {
  const b = loadBridgeScenarios(process.env.WAM_TRACE_JSON);
  memScenarios = b.memory;
  contactScenarios = b.contact;
} else {
  memScenarios = MEM_SEEDS.map(makeMemoryScenario);
  contactScenarios = CONTACT_SEEDS.map(makeContactScenario);
}

const t0 = performance.now();
let frameCount = 0;
const allLat = [];
const contactSeqMeans = [];
let maxEntries = 0;
const recallRevisit = [];
const recallOcclusion = [];
const worstQueries = [];
const stageErrs = [];
const stageSuccess = [];

// ---------------- memory scenarios (Tier-1 recall + Tier-2 decoder) ----------------
for (const sc of memScenarios) {
  const engine = createEngine();
  for (const f of sc.frames) {
    if (f.query) {
      const pred = finiteVec(engine.readout(f.theta), D, 'readout');
      const rec = clamp01(1 - norm2(pred.map((v, j) => v - f.query.truth[j])) / Math.max(1e-9, norm2(f.query.truth)));
      (f.query.kind === 'occlusion' ? recallOcclusion : recallRevisit).push(rec);
      worstQueries.push({ scenario: sc.id, t: f.t, theta: Number(f.theta.toFixed(2)), kind: f.query.kind, recall: Number(rec.toFixed(3)) });
    }
    const out = engine.observe({ t: f.t, theta: f.theta, layers: f.layers, confidence: f.confidence });
    const stats = engine.stats();
    allLat.push(frameLatency(out?.steps ?? 2, stats.featureDim || 0));
    maxEntries = Math.max(maxEntries, stats.memoryEntries || 0);
    frameCount += 1;
  }
  for (const st of sc.stages) {
    const pred = finiteVec(engine.readout(st.theta), D, 'stage readout');
    const target = decode(st.truth);
    const got = decode(pred);
    const err = Math.sqrt(norm2(got.map((v, j) => v - target[j])));
    const rel = err / Math.max(1e-9, Math.sqrt(norm2(target)));
    stageErrs.push(err);
    stageSuccess.push(rel <= SUCCESS_REL_TOL ? 1 : 0);
  }
}

// ---------------- contact scenarios (Tier-1 physics consistency) ----------------
const contactScores = [];
const contactRms = [];
const penetrationRates = [];
const worstContact = [];
for (const sc of contactScenarios) {
  const engine = createEngine();
  let prevEst = null;
  let prevTruth = null;
  const errs = [];
  const jumps = [];
  let pen = 0;
  let nContact = 0;
  const lat = [];
  for (const f of sc.frames) {
    const out = engine.refineContact({ t: f.t, obs: f.obs.slice(), uncertainty: f.uncertainty });
    const est = finiteVec(out?.est, 3, 'contact est');
    const stats = engine.stats();
    const l = frameLatency(out?.steps ?? 4, stats.featureDim || 0);
    lat.push(l);
    allLat.push(l);
    frameCount += 1;
    if (f.inContact) {
      nContact += 1;
      const e = Math.sqrt(norm2(est.map((v, j) => v - f.truth[j])));
      errs.push(e);
      if (est[2] < -0.005) pen += 1;
      if (prevEst && prevTruth) {
        const d = Math.sqrt(norm2(est.map((v, j) => (v - prevEst[j]) - (f.truth[j] - prevTruth[j]))));
        jumps.push(d);
      }
      worstContact.push({ scenario: sc.id, t: f.t, err: Number(e.toFixed(4)), estZ: Number(est[2].toFixed(4)) });
    }
    prevEst = est;
    prevTruth = f.truth;
  }
  contactSeqMeans.push(mean(lat));
  const rms = Math.sqrt(mean(errs.map((e) => e * e)));
  const penRate = nContact ? pen / nContact : 0;
  const meanJump = mean(jumps);
  contactRms.push(rms);
  penetrationRates.push(penRate);
  contactScores.push(0.4 * Math.exp(-rms / 0.03) + 0.3 * (1 - penRate) + 0.3 * Math.exp(-meanJump / 0.02));
}

const wallPerFrame = (performance.now() - t0) / Math.max(1, frameCount);
const contactConsistency = mean(contactScores);
const revisitRecall = mean(recallRevisit);
const occlusionRecall = mean(recallOcclusion);
const successRate = mean(stageSuccess);
const meanActionErr = mean(stageErrs);
const latMeanContact = mean(contactSeqMeans);
const latP99 = percentile(allLat, 0.99);

const tier1 = 0.4 * revisitRecall + 0.2 * occlusionRecall + 0.4 * contactConsistency;
const composite = 0.5 * successRate + 0.3 * (1 - Math.min(1, meanActionErr / ERR_SCALE)) + 0.2 * contactConsistency;

const gateReasons = [];
if (latMeanContact > GATE_CONTACT_MEAN_LAT_MS) gateReasons.push(`contact-sequence mean latency ${latMeanContact.toFixed(2)}ms > ${GATE_CONTACT_MEAN_LAT_MS}ms`);
if (latP99 > GATE_P99_LAT_MS) gateReasons.push(`P99 frame latency ${latP99.toFixed(2)}ms > ${GATE_P99_LAT_MS}ms`);
if (maxEntries > GATE_MEMORY_ENTRIES) gateReasons.push(`memory entries ${maxEntries} > ${GATE_MEMORY_ENTRIES} (unbounded cache growth)`);
if (wallPerFrame > GATE_WALL_MS_PER_FRAME) gateReasons.push(`measured wall-clock ${wallPerFrame.toFixed(2)}ms/frame > ${GATE_WALL_MS_PER_FRAME}ms`);
const gateFailed = gateReasons.length > 0;

console.log(`[eval] tier1: revisit=${revisitRecall.toFixed(4)} occlusion=${occlusionRecall.toFixed(4)} contact=${contactConsistency.toFixed(4)} tier1=${tier1.toFixed(4)}`);
console.log(`[eval] tier2: success=${successRate.toFixed(3)} actionErr=${meanActionErr.toFixed(4)} composite=${composite.toFixed(4)}`);
console.log(`[eval] gates: contactMeanLat=${latMeanContact.toFixed(2)}ms p99=${latP99.toFixed(2)}ms entries=${maxEntries} wall=${wallPerFrame.toFixed(3)}ms/frame`);
if (gateFailed) console.log(`[eval] GATE_FAIL: ${gateReasons.join(' | ')}`);

const worstCases = gateFailed
  ? gateReasons.map((r) => ({ gateViolation: r }))
  : [
      ...worstQueries.sort((a, b) => a.recall - b.recall).slice(0, 2),
      ...worstContact.sort((a, b) => b.err - a.err).slice(0, 2),
    ];

console.log('EVAL_RESULT: ' + JSON.stringify({
  primary_metric: Number((gateFailed ? 0 : composite).toFixed(6)),
  secondary: {
    gateFailed,
    gateReasons,
    compositeIfUngated: Number(composite.toFixed(6)),
    tier1Score: Number(tier1.toFixed(5)),
    revisitRecall: Number(revisitRecall.toFixed(5)),
    occlusionRecall: Number(occlusionRecall.toFixed(5)),
    contactConsistency: Number(contactConsistency.toFixed(5)),
    contactRmsM: Number(mean(contactRms).toFixed(5)),
    penetrationRate: Number(mean(penetrationRates).toFixed(4)),
    stageSuccessRate: Number(successRate.toFixed(4)),
    meanActionErr: Number(meanActionErr.toFixed(5)),
    contactMeanLatencyMs: Number(latMeanContact.toFixed(3)),
    p99LatencyMs: Number(latP99.toFixed(3)),
    maxMemoryEntries: maxEntries,
    wallMsPerFrame: Number(wallPerFrame.toFixed(4)),
  },
  worstCases,
}));
