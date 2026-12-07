/**
 * Stage 5 (exploratory) - exact batch normal-equation memory with a rich Fourier pose-key (K=47).
 * Idea: replace the recursive update with the exact least-squares solution (X^T X) W = X^T Y, solved by
 * Gauss-Jordan elimination at readout time, to remove RLS approximation error. (No regularisation term.)
 */
export const CONFIG = {
  fourierK: 47,
  confidenceGate: 0.5,
  observeSteps: 2,
  contactSteps: 5,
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

function solveNormalEquations(XtX, XtY) {
  const A = XtX.map((row, i) => [...row, ...XtY[i]]);
  const width = P + D;
  for (let col = 0; col < P; col++) {
    let pivot = col;
    for (let r = col + 1; r < P; r++) if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
    [A[col], A[pivot]] = [A[pivot], A[col]];
    const diag = A[col][col];
    for (let j = col; j < width; j++) A[col][j] /= diag;
    for (let r = 0; r < P; r++) {
      if (r === col) continue;
      const f = A[r][col];
      for (let j = col; j < width; j++) A[r][j] -= f * A[col][j];
    }
  }
  return A.map((row) => row.slice(P));
}

function createBatchMemory() {
  const XtX = Array.from({ length: P }, () => new Array(P).fill(0));
  const XtY = Array.from({ length: P }, () => new Array(D).fill(0));
  let dirty = true;
  let W = null;
  return {
    add(phi, y, w) {
      for (let i = 0; i < P; i++) {
        for (let j = 0; j < P; j++) XtX[i][j] += w * phi[i] * phi[j];
        for (let d = 0; d < D; d++) XtY[i][d] += w * phi[i] * y[d];
      }
      dirty = true;
    },
    predict(phi) {
      if (dirty) {
        W = solveNormalEquations(XtX, XtY);
        dirty = false;
      }
      const out = new Float64Array(D);
      for (let d = 0; d < D; d++) {
        let s = 0;
        for (let j = 0; j < P; j++) s += W[j][d] * phi[j];
        out[d] = s;
      }
      return out;
    },
  };
}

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
  const memory = createBatchMemory();
  const refine = createContactTracker();
  let entries = 0;

  return {
    observe(frame) {
      if (frame.confidence >= CONFIG.confidenceGate) {
        memory.add(poseFeatures(frame.theta), fuseLayers(frame.layers), frame.confidence);
        entries += 1;
      }
      return { steps: CONFIG.observeSteps };
    },

    readout(theta) {
      return memory.predict(poseFeatures(theta));
    },

    refineContact({ obs, uncertainty }) {
      return { est: refine(obs, uncertainty, CONFIG.contactSteps), steps: CONFIG.contactSteps };
    },

    stats() {
      return { memoryEntries: 1, featureDim: P };
    },
  };
}


