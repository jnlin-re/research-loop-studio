/**
 * Stage 3 - confidence-gated, confidence-weighted RLS.
 * Occluded frames show a plausible-but-wrong view at LOW confidence; the stage-1 memory absorbed those decoys.
 * Frames below `confidenceGate` are rejected and the rest are weighted by their confidence.
 */
export const CONFIG = {
  fourierK: 7,
  ridgeDelta: 0.05, // Tikhonov strength: initial covariance C0 = I / ridgeDelta
  forgetting: 1.0,
  confidenceGate: 0.5,
  observeSteps: 2,
  contactSteps: 4,
  layerWeights: [1 / 3, 1 / 3, 1 / 3],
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

function fuseLayers(layers) {
  const feat = new Float64Array(D);
  for (let l = 0; l < layers.length; l++) {
    for (let j = 0; j < D; j++) feat[j] += CONFIG.layerWeights[l] * layers[l][j];
  }
  return feat;
}

export function createEngine() {
  const rls = createRls();
  let prevEst = null;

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

    refineContact({ obs }) {
      let est = obs.slice();
      for (let s = 0; s < CONFIG.contactSteps; s++) {
        if (prevEst) est = est.map((v, j) => v + 0.2 * (prevEst[j] - v));
      }
      prevEst = est;
      return { est, steps: CONFIG.contactSteps };
    },

    stats() {
      return { memoryEntries: P, featureDim: P };
    },
  };
}
