// One-off authoring helper: derives later ladder stages from stage 1 by small, reviewable edits.
// (The produced stage files are plain engine sources; this script is not used at run time.)
import fs from 'node:fs';
import path from 'node:path';

const dir = path.resolve('src/engine/ladders/wam-icml');
const s1 = fs.readFileSync(path.join(dir, 's1-rls-pose-memory.mjs'), 'utf8');

function sub(src, from, to, label) {
  if (!src.includes(from)) throw new Error(`anchor missing: ${label}`);
  return src.replace(from, to);
}

// ---- stage 3: confidence-gated robust RLS ----
let s3 = s1;
s3 = sub(s3, ' * Stage 1 - World-T3 style closed-form pose-keyed fast-weight memory (recursive least squares).\n * Memory M (D x P) maps Fourier pose-keys phi(theta) -> latent; updated online with a Tikhonov-initialised\n * covariance (C0 = I / ridgeDelta), so a revisit/occlusion readout never depends on a sliding window.',
  ' * Stage 3 - confidence-gated, confidence-weighted RLS.\n * Occluded frames show a plausible-but-wrong view at LOW confidence; the stage-1 memory absorbed those decoys.\n * Frames below `confidenceGate` are rejected and the rest are weighted by their confidence.', 's3 header');
s3 = sub(s3, '  forgetting: 1.0,\n', '  forgetting: 1.0,\n  confidenceGate: 0.5,\n', 's3 cfg');
s3 = sub(s3, '      rls.update(poseFeatures(frame.theta), fuseLayers(frame.layers), 1.0);\n',
  '      if (frame.confidence >= CONFIG.confidenceGate) {\n        rls.update(poseFeatures(frame.theta), fuseLayers(frame.layers), frame.confidence);\n      }\n', 's3 observe');
fs.writeFileSync(path.join(dir, 's3-confidence-gated-rls.mjs'), s3);

// ---- stage 4: contact physics prior + non-penetration projection ----
const contactTracker = `
/**
 * Rigid-body contact refinement: constant-velocity prior + uncertainty-weighted measurement gain, then a
 * non-penetration projection (z >= 0). \`steps\` proximal iterations converge toward the closed-form optimum.
 */
function createContactTracker() {
  let est = null;
  let vel = [0, 0, 0];
  return function refine(obs, uncertainty, steps) {
    if (!est) {
      est = [obs[0], obs[1], Math.max(0, obs[2])];
      return est.slice();
    }
    const gain = Math.min(1, Math.max(0.08, 1 - 0.95 * uncertainty));
    const pred = est.map((v, j) => v + vel[j]);
    const target = pred.map((p, j) => p + gain * (obs[j] - p));
    target[2] = Math.max(0, target[2]);
    let x = [obs[0], obs[1], Math.max(0, obs[2])];
    for (let s = 0; s < steps; s++) x = x.map((v, j) => v + 0.35 * (target[j] - v));
    const a = 0.35 * (1 - uncertainty) + 0.02; // learn velocity only when the observation is trustworthy
    vel = vel.map((v, j) => (1 - a) * v + a * (x[j] - est[j]));
    est = x;
    return est.slice();
  };
}
`;
let s4 = s3;
s4 = sub(s4, ' * Stage 3 - confidence-gated, confidence-weighted RLS.\n * Occluded frames show a plausible-but-wrong view at LOW confidence; the stage-1 memory absorbed those decoys.\n * Frames below `confidenceGate` are rejected and the rest are weighted by their confidence.',
  ' * Stage 4 - physics-guided contact refinement (constant-velocity rigid-body prior + non-penetration projection)\n * on top of the confidence-gated RLS memory. Fixed 5 proximal steps (within the contact latency gate).', 's4 header');
s4 = sub(s4, '  contactSteps: 4,\n', '  contactSteps: 5,\n', 's4 steps');
s4 = sub(s4, '\nfunction fuseLayers(layers) {', contactTracker + '\nfunction fuseLayers(layers) {', 's4 tracker');
s4 = sub(s4, '  let prevEst = null;\n', '  const refine = createContactTracker();\n', 's4 prevEst');
s4 = sub(s4, `    refineContact({ obs }) {
      let est = obs.slice();
      for (let s = 0; s < CONFIG.contactSteps; s++) {
        if (prevEst) est = est.map((v, j) => v + 0.2 * (prevEst[j] - v));
      }
      prevEst = est;
      return { est, steps: CONFIG.contactSteps };
    },`, `    refineContact({ obs, uncertainty }) {
      return { est: refine(obs, uncertainty, CONFIG.contactSteps), steps: CONFIG.contactSteps };
    },`, 's4 refineContact');
fs.writeFileSync(path.join(dir, 's4-physics-contact-prior.mjs'), s4);

// ---- stage 6: uncertainty-adaptive denoise step allocation ----
let s6 = s4;
s6 = sub(s6, ' * Stage 4 - physics-guided contact refinement (constant-velocity rigid-body prior + non-penetration projection)\n * on top of the confidence-gated RLS memory. Fixed 5 proximal steps (within the contact latency gate).',
  ' * Stage 6 - contact-uncertainty-driven coarse/fine denoise-step allocation (HDR-inspired).\n * Few steps while the object is in free motion, many steps once contact uncertainty is high; the average stays\n * inside the contact-sequence latency gate while contact frames get 8 steps instead of a uniform 5.', 's6 header');
s6 = sub(s6, '  contactSteps: 5,\n', '  contactStepsLow: 2,\n  contactStepsHigh: 8,\n  uncertaintyThreshold: 0.6,\n', 's6 cfg');
s6 = sub(s6, `    refineContact({ obs, uncertainty }) {
      return { est: refine(obs, uncertainty, CONFIG.contactSteps), steps: CONFIG.contactSteps };
    },`, `    refineContact({ obs, uncertainty }) {
      const steps = uncertainty > CONFIG.uncertaintyThreshold ? CONFIG.contactStepsHigh : CONFIG.contactStepsLow;
      return { est: refine(obs, uncertainty, steps), steps };
    },`, 's6 refineContact');
fs.writeFileSync(path.join(dir, 's6-adaptive-denoise-steps.mjs'), s6);

// ---- stage 7: decoupled multi-layer routing (VPP2-style) ----
let s7 = s6;
s7 = sub(s7, ' * Stage 6 - contact-uncertainty-driven coarse/fine denoise-step allocation (HDR-inspired).',
  ' * Stage 7 - decoupled multi-layer feature routing (VPP2-style): the deepest denoising layer is smooth but\n * shrunk (biased), so it is dropped from the action-facing memory; routing weights favour unbiased layers.\n * Stage 6 - contact-uncertainty-driven coarse/fine denoise-step allocation (HDR-inspired).', 's7 header');
s7 = sub(s7, '  layerWeights: [1 / 3, 1 / 3, 1 / 3],\n', '  layerWeights: [0.2, 0.8, 0.0],\n', 's7 weights');
fs.writeFileSync(path.join(dir, 's7-decoupled-layer-routing.mjs'), s7);
console.log('derived s3, s4, s6, s7');


