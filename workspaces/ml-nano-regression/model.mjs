/**
 * EDITABLE RESEARCH TARGET: Baseline Linear Regression with Raw Unnormalized SGD.
 * Deliberate baseline bottlenecks:
 * - No feature standardization (x2 is 100x larger than x3)
 * - Purely linear model (cannot capture quadratic/interaction/harmonic terms)
 * - Tiny fixed learning rate to avoid immediate SGD explosion on raw x2
 */
export function fitAndPredict(trainData, valData) {
  const numFeatures = trainData[0].x.length;
  const weights = new Array(numFeatures).fill(0);
  let bias = 0;

  // Must keep lr very small because x2 spans [10, 120] without normalization
  const lr = 0.00012;
  const epochs = 120;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gW = new Array(numFeatures).fill(0);
    let gB = 0;
    for (let i = 0; i < trainData.length; i++) {
      const x = trainData[i].x;
      let pred = bias;
      for (let j = 0; j < numFeatures; j++) pred += weights[j] * x[j];
      const err = pred - trainData[i].y;
      gB += (2 * err) / trainData.length;
      for (let j = 0; j < numFeatures; j++) {
        gW[j] += (2 * err * x[j]) / trainData.length;
      }
    }
    bias -= lr * gB;
    for (let j = 0; j < numFeatures; j++) {
      weights[j] -= lr * gW[j];
    }
  }

  const predictSet = (rows) =>
    rows.map((r) => {
      let s = bias;
      for (let j = 0; j < numFeatures; j++) s += weights[j] * r.x[j];
      return s;
    });

  return {
    trainPreds: predictSet(trainData),
    valPreds: predictSet(valData),
    modelInfo: { architecture: 'baseline-raw-sgd-linear', params: numFeatures + 1, epochs },
  };
}
