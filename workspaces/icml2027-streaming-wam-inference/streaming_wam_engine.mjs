/**
 * EDITABLE RESEARCH TARGET: streaming WAM inference engine (BASELINE).
 *
 * Interface contract (called by the immutable eval.mjs):
 *   observe({t, theta, layers[3][D], confidence}) -> { steps }        // per-frame streaming update
 *   readout(theta)                                -> Float64Array(D)  // recall latent for a camera pose
 *   refineContact({t, obs[3], uncertainty})       -> { est[3], steps }// contact-phase rigid-body denoising
 *   stats()                                       -> { memoryEntries, featureDim }
 *
 * Deliberate baseline bottlenecks:
 *   - memory is a 24-frame sliding window: anything out of view for >0.8 s is forgotten (no revisit/occlusion recall)
 *   - the three denoising-layer latents are averaged uniformly (the deepest, shrunk layer biases the action head)
 *   - occluded frames (low confidence) pollute the cache
 *   - contact refinement is raw observation + weak temporal smoothing: noisy, penetrates the table (z < 0)
 *   - fixed denoise step count regardless of contact uncertainty
 */
export const CONFIG = {
  windowFrames: 24,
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
  const cache = [];
  let prevEst = null;

  return {
    observe(frame) {
      const feat = new Float64Array(D);
      for (let l = 0; l < frame.layers.length; l++) {
        for (let j = 0; j < D; j++) feat[j] += CONFIG.layerWeights[l] * frame.layers[l][j];
      }
      cache.push({ theta: frame.theta, feat });
      if (cache.length > CONFIG.windowFrames) cache.shift();
      return { steps: CONFIG.observeSteps };
    },

    readout(theta) {
      let best = null;
      let bestD = Infinity;
      for (const c of cache) {
        const d = angDist(c.theta, theta);
        if (d < bestD) { bestD = d; best = c; }
      }
      if (!best || bestD > 0.35) return new Float64Array(D);
      return best.feat;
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
      return { memoryEntries: cache.length, featureDim: 0 };
    },
  };
}
