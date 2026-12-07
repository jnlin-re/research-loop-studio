/**
 * Stage 7 - decoupled multi-layer feature routing (VPP2-style): the deepest denoising layer is smooth but
 * shrunk (biased), so it is dropped from the action-facing memory; routing weights favour unbiased layers.
 * Stage 6 - contact-uncertainty-driven coarse/fine denoise-step allocation (HDR-inspired).
 * Few steps while the object is in free motion, many steps once contact uncertainty is high; the average stays
 * inside the contact-sequence latency gate while contact frames get 8 steps instead of a uniform 5.
 */
export const CONFIG = {
  fourierK: 7,
  ridgeDelta: 0.05, // Tikhonov strength: initial covariance C0 = I / ridgeDelta
  forgetting: 1.0,
  confidenceGate: 0.5,
  observeSteps: 2,
  contactStepsLow: 2,
  contactStepsHigh: 8,
  uncertaintyThreshold: 0.6,
  layerWeights: [0.2, 0.8, 0.0],
};

const D = 12;
const P = 2 * CONFIG.fourierK + 1;

function poseFeatures(theta) {
  const phi = new Float64Array(P);
  phi[0] = 1;
  for (let k = 1; k <= CONFIG.fourierK; k++) {
    phi[2 * k - 1] = Math.sin(k * theta);
    phi[2 * k] = Math.cos(k * theta);
  }
  return phi;
}

function createRls() {
  const M = Array.from({ length: D }, () => new Float64Array(P));
  const C = Array.from({ length: P }, (_, i) => {
    const row = new Float64Array(P);
    row[i] = 1 / CONFIG.ridgeDelta;
    return row;
  });
  const Cphi = new Float64Array(P);
  return {
    update(phi, y, w) {
      let q = 0;
      for (let i = 0; i < P; i++) {
        let s = 0;
        for (let j = 0; j < P; j++) s += C[i][j] * phi[j];
        Cphi[i] = s;
        q += phi[i] * s;
      }
      const denom = CONFIG.forgetting / w + q;
      for (let d = 0; d < D; d++) {
        let pred = 0;
        for (let j = 0; j < P; j++) pred += M[d][j] * phi[j];
        const e = (y[d] - pred) / denom;
        for (let j = 0; j < P; j++) M[d][j] += e * Cphi[j];
      }
      for (let i = 0; i < P; i++) {
        for (let j = 0; j < P; j++) C[i][j] = (C[i][j] - (Cphi[i] * Cphi[j]) / denom) / CONFIG.forgetting;
      }
    },
    predict(phi) {
      const out = new Float64Array(D);
      for (let d = 0; d < D; d++) {
        let s = 0;
        for (let j = 0; j < P; j++) s += M[d][j] * phi[j];
        out[d] = s;
      }
      return out;
    },
  };
}

/**
 * Rigid-body contact refinement: constant-velocity prior + uncertainty-weighted measurement gain, then a
 * non-penetration projection (z >= 0). `steps` proximal iterations converge toward the closed-form optimum.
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

function fuseLayers(layers) {
  const feat = new Float64Array(D);
  for (let l = 0; l < layers.length; l++) {
    for (let j = 0; j < D; j++) feat[j] += CONFIG.layerWeights[l] * layers[l][j];
  }
  return feat;
}

export function createEngine() {
  const rls = createRls();
  const refine = createContactTracker();

  return {
    observe(frame) {
      if (frame.confidence >= CONFIG.confidenceGate) {
        rls.update(poseFeatures(frame.theta), fuseLayers(frame.layers), frame.confidence);
      }
      return { steps: CONFIG.observeSteps };
    },

    readout(theta) {
      return rls.predict(poseFeatures(theta));
    },

    refineContact({ obs, uncertainty }) {
      const steps = uncertainty > CONFIG.uncertaintyThreshold ? CONFIG.contactStepsHigh : CONFIG.contactStepsLow;
      return { est: refine(obs, uncertainty, steps), steps };
    },

    stats() {
      return { memoryEntries: P, featureDim: P };
    },
  };
}
