/**
 * IMMUTABLE RETRIEVAL EVALUATOR (Do not edit during AutoResearch runs).
 */
import { DOCUMENTS, EVAL_QUERIES } from './corpus.mjs';
import { buildIndex, rank } from './ranker.mjs';

function computeDcg(relevances) {
  return relevances.reduce((acc, rel, idx) => acc + (Math.pow(2, rel) - 1) / Math.log2(idx + 2), 0);
}

const t0 = Date.now();
const index = buildIndex(DOCUMENTS);
const indexMs = Date.now() - t0;

let sumNdcg = 0;
let sumMrr = 0;
let sumRecall = 0;
const queryStart = performance.now();
const perQuery = [];

for (const q of EVAL_QUERIES) {
  const results = rank(q.query, index, 5);
  if (!Array.isArray(results)) {
    throw new Error(`rank() must return an array for query ${q.id}`);
  }
  const topIds = results.slice(0, 5).map((r) => r.id);
  const rels = topIds.map((id) => q.relevances[id] || 0);
  const idealRels = Object.values(q.relevances).sort((a, b) => b - a).slice(0, 5);
  const idcg = computeDcg(idealRels);
  const dcg = computeDcg(rels);
  const ndcg5 = idcg > 0 ? dcg / idcg : 0;

  let mrr = 0;
  for (let i = 0; i < topIds.length; i++) {
    if ((q.relevances[topIds[i]] || 0) >= 2) {
      mrr = 1 / (i + 1);
      break;
    }
  }

  const totalRel = Object.keys(q.relevances).length;
  const hitCount = topIds.filter((id) => (q.relevances[id] || 0) > 0).length;
  const recall5 = totalRel > 0 ? hitCount / totalRel : 1;

  sumNdcg += ndcg5;
  sumMrr += mrr;
  sumRecall += recall5;

  perQuery.push({
    queryId: q.id,
    query: q.query,
    ndcg5: Number(ndcg5.toFixed(4)),
    top1: topIds[0] || null,
    expectedTop: Object.entries(q.relevances).sort((a, b) => b[1] - a[1])[0]?.[0],
  });
}

const avgQueryMs = (performance.now() - queryStart) / EVAL_QUERIES.length;
const meanNdcg5 = sumNdcg / EVAL_QUERIES.length;
const meanMrr = sumMrr / EVAL_QUERIES.length;
const meanRecall5 = sumRecall / EVAL_QUERIES.length;

perQuery.sort((a, b) => a.ndcg5 - b.ndcg5);

console.log(`[eval] indexMs=${indexMs} avgQueryMs=${avgQueryMs.toFixed(3)}`);
console.log(`[eval] ndcg5=${meanNdcg5.toFixed(5)} mrr=${meanMrr.toFixed(5)} recall5=${meanRecall5.toFixed(5)}`);

const result = {
  primary_metric: Number(meanNdcg5.toFixed(6)),
  secondary: {
    mrr: Number(meanMrr.toFixed(5)),
    recall5: Number(meanRecall5.toFixed(5)),
    avgQueryMs: Number(avgQueryMs.toFixed(3)),
    indexMs,
  },
  worstCases: perQuery.slice(0, 4),
};

console.log('EVAL_RESULT: ' + JSON.stringify(result));
