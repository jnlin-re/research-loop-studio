# Research Program: Hybrid Information Retrieval & Ranking Engine

## Objective
Maximize Normalized Discounted Cumulative Gain at rank 5 (`ndcg5`) across a 12-query engineering knowledge retrieval benchmark while keeping query latency low.

## Rules
1. **Editable File**: ONLY `ranker.mjs` may be modified.
2. **Immutable Harness**: `corpus.mjs` and `eval.mjs` MUST NOT be altered.
3. **Evaluation Contract**: `node eval.mjs` outputs `EVAL_RESULT: {...}` containing `primary_metric` (`ndcg5`, higher is better) along with `mrr`, `recall5`, `avgQueryMs`, and lowest-scoring failure queries (`worstCases`).
4. **Scientific Approach**:
   - Inspect failing queries and false-positive top results.
   - Apply principled IR techniques (stopword removal, IDF, BM25/BM25F, stemming, phrase bigrams, coverage weighting).
   - Verify no regression in recall or latency.
