/**
 * IMMUTABLE GROUND-TRUTH EVALUATOR (Do not edit during AutoResearch runs).
 */
import { loadDataset } from './data.mjs';
import { fitAndPredict } from './model.mjs';

function computeMetrics(rows, preds) {
  if (!Array.isArray(preds) || preds.length !== rows.length) {
    throw new Error(`Invalid prediction array length: expected ${rows.length}, got ${preds?.length}`);
  }
  let mse = 0;
  let mae = 0;
  let yMean = 0;
  for (const r of rows) yMean += r.y;
  yMean /= rows.length;

  let ssTot = 0;
  const errors = [];

  for (let i = 0; i < rows.length; i++) {
    const p = preds[i];
    if (typeof p !== 'number' || !Number.isFinite(p)) {
      throw new Error(`Numerical instability detected: prediction[${i}] is ${p}`);
    }
    const err = p - rows[i].y;
    const absErr = Math.abs(err);
    mse += err * err;
    mae += absErr;
    ssTot += (rows[i].y - yMean) ** 2;
    errors.push({
      id: rows[i].id,
      x: rows[i].x.map((v) => Number(v.toFixed(2))),
      yTrue: Number(rows[i].y.toFixed(3)),
      yPred: Number(p.toFixed(3)),
      absError: Number(absErr.toFixed(3)),
    });
  }

  mse /= rows.length;
  mae /= rows.length;
  const r2 = 1 - (mse * rows.length) / Math.max(1e-12, ssTot);
  errors.sort((a, b) => b.absError - a.absError);

  return { mse, mae, r2, worstCases: errors.slice(0, 5) };
}

const startedAt = Date.now();
const { trainData, valData } = loadDataset();
const { trainPreds, valPreds, modelInfo } = fitAndPredict(trainData, valData);

const trainStats = computeMetrics(trainData, trainPreds);
const valStats = computeMetrics(valData, valPreds);
const elapsedMs = Date.now() - startedAt;

console.log(`[eval] architecture=${modelInfo?.architecture || 'unknown'} elapsed=${elapsedMs}ms`);
console.log(`[eval] train_mse=${trainStats.mse.toFixed(6)} val_mse=${valStats.mse.toFixed(6)} val_r2=${valStats.r2.toFixed(4)}`);

const result = {
  primary_metric: Number(valStats.mse.toFixed(6)),
  secondary: {
    trainMse: Number(trainStats.mse.toFixed(6)),
    valMae: Number(valStats.mae.toFixed(6)),
    r2: Number(valStats.r2.toFixed(5)),
    elapsedMs,
    architecture: modelInfo?.architecture || 'unknown',
    params: modelInfo?.params || 0,
  },
  worstCases: valStats.worstCases,
};

console.log('EVAL_RESULT: ' + JSON.stringify(result));
