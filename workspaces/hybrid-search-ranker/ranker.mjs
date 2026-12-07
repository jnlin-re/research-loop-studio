/**
 * EDITABLE RESEARCH TARGET: Naive Raw Term-Frequency Baseline Ranker.
 * Deliberate baseline bottlenecks:
 * - No stopword filtering ("how", "to", "for", "the" dominate scores)
 * - No IDF weighting or BM25 length normalization (long noisy docs win unfairly)
 * - Flat concatenation of title/tags/body without field weights
 * - Exact string token match only (no stemming or bigram phrase boost)
 */
export function tokenize(text = '') {
  return String(text)
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
}

export function buildIndex(docs) {
  return {
    docs: docs.map((doc) => {
      const tokens = tokenize(`${doc.title} ${(doc.tags || []).join(' ')} ${doc.body}`);
      const tf = new Map();
      for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
      return { doc, tf };
    }),
  };
}

export function rank(query, index, topK = 5) {
  const qTokens = tokenize(query);
  const scored = index.docs.map((entry) => {
    let score = 0;
    for (const qt of qTokens) {
      score += entry.tf.get(qt) || 0;
    }
    return { id: entry.doc.id, score };
  });
  scored.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
  return scored.slice(0, topK);
}
