/**
 * IMMUTABLE WORLD SIMULATOR (do not edit during AutoResearch runs).
 *
 * A mathematically explicit stand-in for "streaming video world model -> decoupled WAM action head":
 *   - Scene appearance is a band-limited function of camera pose theta on a circle (latent dim D).
 *   - The streaming model emits NUM_LAYERS denoising-layer latents per frame. Shallow layers are noisy but
 *     unbiased; the deepest layer is smooth ("looks good") but systematically shrunk (biased) -> hurts actions.
 *   - Occluders replace a frame's latent with a plausible-but-wrong view at low (imperfect) confidence.
 *   - A separate contact scenario provides noisy rigid-body position observations with contact uncertainty.
 *   - A FROZEN linear action decoder maps a recalled latent to a target action (Tier-2 downstream signal).
 *
 * Real-trace bridge: set env WAM_TRACE_JSON=<file> to replace synthetic scenarios by offline trajectories exported
 * from a real PyTorch pipeline (see program.md "Bridge schema").  The engine never sees ground truth.
 */
import fs from 'node:fs';

export const D = 12;
export const NUM_LAYERS = 3;
export const LAYER_SIGMA = [0.55, 0.28, 0.06];
export const LAYER_SHRINK = [1.0, 0.96, 0.62];
export const FRAME_DT_S = 1 / 30;
const K_TRUE = 6;

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gauss(rand) {
  const u1 = Math.max(1e-12, rand());
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * rand());
}

/** Frozen action decoder (3 x D). Fixed seed, independent from scenario seeds. */
export const DECODER = (() => {
  const r = mulberry32(777);
  return Array.from({ length: 3 }, () => Array.from({ length: D }, () => gauss(r) / Math.sqrt(D) * 1.6));
})();

export function decode(feat) {
  return DECODER.map((row) => row.reduce((s, w, j) => s + w * feat[j], 0));
}

export function makeWorld(seed) {
  const rand = mulberry32(seed);
  const a = [];
  const b = [];
  for (let k = 1; k <= K_TRUE; k++) {
    const amp = 1.6 / Math.pow(k, 0.6);
    a.push(Array.from({ length: D }, () => gauss(rand) * amp));
    b.push(Array.from({ length: D }, () => gauss(rand) * amp));
  }
  const c = Array.from({ length: D }, () => gauss(rand) * 0.5);
  const y = (theta) => {
    const out = c.slice();
    for (let k = 1; k <= K_TRUE; k++) {
      const s = Math.sin(k * theta);
      const co = Math.cos(k * theta);
      for (let j = 0; j < D; j++) out[j] += a[k - 1][j] * s + b[k - 1][j] * co;
    }
    return out;
  };
  return { y, rand };
}

const SEGMENTS = [
  { from: 0.0, to: 2.2, n: 90 },
  { from: 2.2, to: 4.4, n: 110 },
  { from: 4.4, to: 6.1, n: 80 },
  { from: 6.1, to: 5.6, n: 60 },
  { from: 5.6, to: 5.6, n: 0 }, // revisit sweep is generated as jump-cut views below
];
const VIEW_LEN = 10;
const REVISIT_FRAMES = 240;
// frame windows (global frame index) in which an occluder is in view
const OCCLUSION_WINDOWS = [
  [130, 150], // first visit of a new arc (robustness only, not queried)
  [400, 430], // during the revisit sweep (queried: occlusion recall)
  [490, 515],
];
const REVISIT_START = 90 + 110 + 80 + 60;
export const STAGE_POSES = [0.7, 1.9, 3.2, 5.3];

export function makeMemoryScenario(seed) {
  const { y, rand } = makeWorld(seed);
  const frames = [];
  const viewRand = mulberry32((seed ^ 0xbeef) >>> 0);
  const thetaPlan = [];
  for (const seg of SEGMENTS) {
    for (let i = 0; i < seg.n; i++) thetaPlan.push(seg.from + ((seg.to - seg.from) * i) / seg.n);
  }
  let viewTheta = 0;
  for (let i = 0; i < REVISIT_FRAMES; i++) {
    if (i % VIEW_LEN === 0) viewTheta = 0.1 + 5.9 * viewRand(); // camera jumps back to an arc seen long ago
    thetaPlan.push(viewTheta + 0.01 * (i % VIEW_LEN));
  }
  let t = 0;
  for (const theta of thetaPlan) {
    {
      const occluded = OCCLUSION_WINDOWS.some(([s, e]) => t >= s && t < e);
      const truth = y(theta);
      const decoy = y(theta + Math.PI);
      const layers = [];
      for (let l = 0; l < NUM_LAYERS; l++) {
        const base = occluded ? decoy : truth;
        layers.push(base.map((v) => LAYER_SHRINK[l] * v + LAYER_SIGMA[l] * gauss(rand)));
      }
      const confidence = Math.min(1, Math.max(0, occluded ? 0.25 + 0.17 * gauss(rand) : 0.85 + 0.07 * gauss(rand)));
      let query = null;
      const rel = t - REVISIT_START;
      if (rel >= 0 && (rel % VIEW_LEN === 0 || (occluded && rel % 5 === 0))) {
        query = { kind: occluded ? 'occlusion' : 'revisit', truth };
      }
      frames.push({ t, theta, layers, confidence, query });
      t += 1;
    }
  }
  const stages = STAGE_POSES.map((theta) => ({ theta, truth: y(theta) }));
  return { id: `mem-${seed}`, frames, stages };
}

const CONTACT_FRAMES = 120;
export function makeContactScenario(seed) {
  const rand = mulberry32(seed);
  const v0 = [0.05 + 0.04 * rand(), 0.03 * (rand() - 0.5) * 2, -0.25];
  const frames = [];
  let pos = [0.3, 0.1, 0.25];
  let contactStart = -1;
  for (let t = 0; t < CONTACT_FRAMES; t++) {
    const sec = t * FRAME_DT_S;
    let truth;
    if (t < 30) {
      truth = [pos[0] + v0[0] * sec, pos[1] + v0[1] * sec, Math.max(0, pos[2] + v0[2] * sec)];
    } else if (t < 90) {
      if (contactStart < 0) contactStart = sec;
      const dt = sec - contactStart;
      const decay = 0.6 * (1 - Math.exp(-dt / 0.6));
      truth = [pos[0] + v0[0] * contactStart + v0[0] * decay, pos[1] + v0[1] * contactStart + v0[1] * decay, 0];
    } else {
      const base = frames[89].truth;
      truth = [base[0], base[1], 0.2 * (sec - 89 * FRAME_DT_S)];
    }
    const inContact = t >= 30 && t < 90;
    const sigma = inContact ? 0.045 : 0.012;
    const obs = truth.map((v) => v + sigma * gauss(rand));
    const uncertainty = Math.min(1, Math.max(0, sigma / 0.05 + 0.1 * gauss(rand)));
    frames.push({ t, obs, uncertainty, truth, inContact });
  }
  return { id: `contact-${seed}`, frames };
}

/** Optional bridge: offline trajectories exported from a real PyTorch Wan/VPP2/Long-WAM pipeline. */
export function loadBridgeScenarios(file) {
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  const toF = (a) => Float64Array.from(a);
  const memory = (raw.memoryScenarios || []).map((s) => ({
    id: s.id,
    frames: s.frames.map((f) => ({
      t: f.t, theta: f.theta, confidence: f.confidence,
      layers: f.layers.map(toF),
      query: f.query ? { kind: f.query.kind, truth: toF(f.query.truth) } : null,
    })),
    stages: (s.stages || []).map((st) => ({ theta: st.theta, truth: toF(st.truth) })),
  }));
  const contact = (raw.contactScenarios || []).map((s) => ({ id: s.id, frames: s.frames }));
  return { memory, contact };
}

