/**
 * IMMUTABLE DATASET GENERATOR (Do not edit during AutoResearch runs).
 * Generates a deterministic multi-scale non-linear regression benchmark:
 * - Features span vastly different scales: x0 in [-3, 3], x1 in [-2, 2], x2 in [10, 120], x3 in [-0.5, 0.5]
 * - Ground truth combines linear, quadratic, pairwise interaction, harmonic (sin/cos), and log1p terms + noise.
 */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand) {
  const u1 = Math.max(1e-12, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateSplit(count, seed) {
  const rand = mulberry32(seed);
  const rows = [];
  for (let i = 0; i < count; i++) {
    const x0 = (rand() * 2 - 1) * 3.0;         // [-3, 3]
    const x1 = (rand() * 2 - 1) * 2.0;         // [-2, 2]
    const x2 = 10 + rand() * 110;              // [10, 120]  (large scale!)
    const x3 = (rand() * 2 - 1) * 0.5;         // [-0.5, 0.5]

    const x2Scaled = (x2 - 65) / 32;
    const yTrue =
      4.5 +
      2.4 * x0 -
      1.8 * x1 +
      3.1 * x2Scaled -
      2.2 * x3 +
      1.65 * (x0 * x0) -
      1.4 * (x1 * x1) +
      2.3 * (x0 * x1) -
      1.5 * (x0 * x2Scaled) +
      3.2 * Math.sin(x0 * 2.0) +
      2.6 * Math.cos(x1 * 1.5) +
      1.2 * Math.log1p(Math.abs(x2));

    const noise = gaussian(rand) * 0.35;
    rows.push({ id: i, x: [x0, x1, x2, x3], y: yTrue + noise });
  }
  return rows;
}

export function loadDataset() {
  return {
    trainData: generateSplit(320, 202601),
    valData: generateSplit(140, 202699),
  };
}
