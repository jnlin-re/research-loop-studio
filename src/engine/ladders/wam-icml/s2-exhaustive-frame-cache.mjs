/**
 * Stage 2 (exploratory) - exhaustive per-frame cache with kernel-weighted nearest-pose retrieval.
 * Idea: never forget anything -> keep a record of EVERY frame and answer readouts by a Gaussian-kernel average.
 */
export const CONFIG = {
  kernelWidth: 0.08,
  observeSteps: 2,
  contactSteps: 4,
  layerWeights: [1 / 3, 1 / 3, 1 / 3],
};

const D = 12;

function angDist(a, b) {
  const d = Math.abs(a - b) % (2 * Math.PI);
  return Math.min(d, 2 * Math.PI - d);
}

export function createEngine() {
  const frames = [];
  let prevEst = null;

  return {
    observe(frame) {
      const feat = new Float64Array(D);
      for (let l = 0; l < frame.layers.length; l++) {
        for (let j = 0; j < D; j++) feat[j] += CONFIG.layerWeights[l] * frame.layers[l][j];
      }
      frames.push({ theta: frame.theta, feat, w: frame.confidence });
      return { steps: CONFIG.observeSteps };
    },

    readout(theta) {
      const out = new Float64Array(D);
      let wsum = 0;
      for (const f of frames) {
        const d = angDist(f.theta, theta);
        const k = f.w * Math.exp(-(d * d) / (2 * CONFIG.kernelWidth * CONFIG.kernelWidth));
        wsum += k;
        for (let j = 0; j < D; j++) out[j] += k * f.feat[j];
      }
      if (wsum < 1e-9) return out;
      for (let j = 0; j < D; j++) out[j] /= wsum;
      return out;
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
      return { memoryEntries: frames.length, featureDim: 0 };
    },
  };
}
