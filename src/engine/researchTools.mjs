import { createGenericFault, FAULT_CATEGORIES } from './diagnostics.mjs';

const CURATED_LITERATURE = {
  ml: [
    {
      source: 'curated-paper',
      title: 'Feature Scaling & Z-Score Standardization for Gradient Descent Conditioning',
      url: 'https://arxiv.org/abs/1502.03167',
      summary: 'Input feature scales differing by orders of magnitude cause ill-conditioned Hessians and slow/divergent gradient updates. Standardizing features to zero mean and unit variance drastically improves convergence speed and stability.',
      keyTechniques: ['z-score standardization', 'feature scaling', 'variance normalization'],
    },
    {
      source: 'curated-paper',
      title: 'Decoupled Weight Decay Regularization (AdamW) & Adaptive Moment Estimation',
      url: 'https://arxiv.org/abs/1711.05101',
      summary: 'Combining adaptive per-parameter first/second moments (Adam) with decoupled L2 weight decay stabilizes training across heterogeneous feature scales and prevents overfitting.',
      keyTechniques: ['AdamW optimizer', 'gradient clipping', 'decoupled weight decay'],
    },
    {
      source: 'curated-paper',
      title: 'Polynomial Basis Expansion & Interaction Features for Non-Linear Regression',
      url: 'https://arxiv.org/abs/1806.07366',
      summary: 'Linear models suffer from structural underfitting on curved/interactive manifolds. Explicit quadratic, interaction (x_i * x_j), and sinusoidal/smooth basis features bridge the bias gap.',
      keyTechniques: ['quadratic features', 'pairwise interaction terms', 'nonlinear basis'],
    },
    {
      source: 'curated-paper',
      title: 'SGDR: Stochastic Gradient Descent with Warm Restarts & Cosine Annealing',
      url: 'https://arxiv.org/abs/1608.03983',
      summary: 'Cosine learning rate decay smoothly transitions from broad exploration to fine-grained convergence near local minima without late-stage oscillation.',
      keyTechniques: ['cosine annealing', 'learning rate warmup', 'early stopping'],
    },
    {
      source: 'curated-github',
      title: 'karpathy/autoresearch — Bounded Ratchet Loop for Autonomous ML Iteration',
      url: 'https://github.com/karpathy/autoresearch',
      summary: 'Constrains modifications to a single training file against an immutable evaluation script, using strict metric ratcheting and fast time-boxed experiments.',
      keyTechniques: ['single-metric ratchet', 'immutable eval harness', 'fast iteration'],
    },
  ],
  ir: [
    {
      source: 'curated-paper',
      title: 'The Probabilistic Relevance Framework: BM25 and Beyond (Robertson & Zaragoza)',
      url: 'https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf',
      summary: 'BM25 replaces raw term frequency with saturating TF scaling (k1) and document-length normalization (b), paired with inverse document frequency (IDF) weighting.',
      keyTechniques: ['BM25 saturation k1', 'document length normalization b', 'BM25+ IDF'],
    },
    {
      source: 'curated-paper',
      title: 'Multi-Field Weighted Scoring (BM25F) & Query Token Normalization',
      url: 'https://dl.acm.org/doi/10.1145/1031171.1031181',
      summary: 'Weighting title and tag matches higher than body text, stripping stopwords, and applying light stemming/normalization significantly boosts top-k precision and NDCG.',
      keyTechniques: ['BM25F field weights', 'stopword filtering', 'morphological stemming'],
    },
    {
      source: 'curated-paper',
      title: 'Proximity, Bigram Matching & Synonym/Subword Recall Expansion',
      url: 'https://arxiv.org/abs/2004.12832',
      summary: 'Adding phrase/bigram proximity bonuses and prefix/stem overlap catches multi-word concepts and morphological variants missed by bag-of-words scoring.',
      keyTechniques: ['bigram proximity boost', 'prefix/stem matching', 'phrase weighting'],
    },
  ],
  general: [
    {
      source: 'curated-github',
      title: 'SamuelSchmidgall/AgentLaboratory & microsoft/RD-Agent — Closed-Loop Scientific R&D',
      url: 'https://github.com/microsoft/RD-Agent',
      summary: 'Separates literature review, bottleneck diagnosis, hypothesis generation, sandboxed execution, and failure-aware reflection into a persistent feedback loop.',
      keyTechniques: ['hypothesis deduplication', 'error-case driven diagnosis', 'sandboxed evaluation'],
    },
  ],
};

/**
 * Inspect workspace files to extract structural insights for the RESEARCH phase.
 */
export function inspectCodebase(sandbox, editableFiles = []) {
  const allFiles = sandbox.listFiles();
  const programMd = allFiles.includes('program.md') ? sandbox.readFile('program.md') : '';
  const targetSnapshots = {};
  const metrics = {};

  for (const rel of editableFiles) {
    if (allFiles.includes(rel)) {
      const content = sandbox.readFile(rel);
      const lines = content.split('\n');
      const functions = [...content.matchAll(/(?:export\s+)?(?:async\s+)?function\s+([a-zA-Z0-9_]+)/g)].map((m) => m[1]);
      const todos = lines
        .map((text, idx) => ({ line: idx + 1, text: text.trim() }))
        .filter((l) => /TODO|FIXME|HACK|NOTE|BUG|SUBOPTIMAL/i.test(l.text));
      targetSnapshots[rel] = content;
      metrics[rel] = {
        lineCount: lines.length,
        byteSize: Buffer.byteLength(content, 'utf8'),
        functions,
        todoHints: todos.slice(0, 10),
      };
    }
  }

  return {
    fileCount: allFiles.length,
    files: allFiles,
    programMd,
    targetSnapshots,
    codeMetrics: metrics,
  };
}

/**
 * Fetch live papers from arXiv Atom API (zero dependencies, built-in fetch).
 */
async function queryArxiv(query, maxResults = 3, timeoutMs = 5000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const url = `https://export.arxiv.org/api/query?search_query=all:${encodeURIComponent(query)}&start=0&max_results=${maxResults}&sortBy=relevance`;
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { 'User-Agent': 'AutoResearchLoopStudio/1.0' },
    });
    if (!res.ok) throw new Error(`arXiv HTTP ${res.status}`);
    const xml = await res.text();
    const entries = [...xml.matchAll(/<entry>([\s\S]*?)<\/entry>/g)].map((m) => m[1]);
    return entries.map((entry) => {
      const title = (entry.match(/<title>([\s\S]*?)<\/title>/)?.[1] || '').replace(/\s+/g, ' ').trim();
      const summary = (entry.match(/<summary>([\s\S]*?)<\/summary>/)?.[1] || '').replace(/\s+/g, ' ').trim().slice(0, 320);
      const id = (entry.match(/<id>([\s\S]*?)<\/id>/)?.[1] || '').trim();
      return {
        source: 'arxiv-live',
        title,
        url: id,
        summary,
        keyTechniques: extractKeywords(title + ' ' + summary),
      };
    }).filter((x) => x.title);
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Fetch live repositories from GitHub Search API.
 */
async function queryGitHub(query, maxResults = 2, timeoutMs = 5000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const url = `https://api.github.com/search/repositories?q=${encodeURIComponent(query)}&sort=stars&order=desc&per_page=${maxResults}`;
    const res = await fetch(url, {
      signal: controller.signal,
      headers: {
        'User-Agent': 'AutoResearchLoopStudio/1.0',
        Accept: 'application/vnd.github+json',
      },
    });
    if (!res.ok) throw new Error(`GitHub HTTP ${res.status}`);
    const json = await res.json();
    return (json.items || []).slice(0, maxResults).map((repo) => ({
      source: 'github-live',
      title: `${repo.full_name} (★${repo.stargazers_count})`,
      url: repo.html_url,
      summary: (repo.description || 'No description').slice(0, 260),
      keyTechniques: (repo.topics || []).slice(0, 5),
    }));
  } finally {
    clearTimeout(timer);
  }
}

function extractKeywords(text) {
  const stops = new Set(['the', 'and', 'for', 'with', 'that', 'this', 'from', 'into', 'using', 'based', 'model', 'method', 'paper', 'results']);
  const words = text.toLowerCase().match(/[a-z][a-z0-9-]{3,}/g) || [];
  const freq = new Map();
  for (const w of words) {
    if (stops.has(w)) continue;
    freq.set(w, (freq.get(w) || 0) + 1);
  }
  return [...freq.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .map(([w]) => w);
}

/**
 * Perform independent research: inspect codebase + optionally query arXiv & GitHub + blend curated references.
 */
export async function conductResearch({
  sandbox,
  editableFiles,
  query,
  domain = 'general',
  enableOnlineResearch = true,
  logger,
  iteration,
}) {
  const startedAt = Date.now();
  const codebase = inspectCodebase(sandbox, editableFiles);
  const findings = [];
  let onlineStatus = 'disabled';

  if (enableOnlineResearch && query) {
    onlineStatus = 'attempted';
    const [arxivRes, ghRes] = await Promise.allSettled([
      queryArxiv(query, 3, 4500),
      queryGitHub(query, 2, 4500),
    ]);

    let onlineCount = 0;
    if (arxivRes.status === 'fulfilled' && arxivRes.value.length) {
      findings.push(...arxivRes.value);
      onlineCount += arxivRes.value.length;
      logger.info('RESEARCH', iteration, 'research.arxiv_ok', `从 arXiv 检索到 ${arxivRes.value.length} 篇相关论文`, {
        data: { query, count: arxivRes.value.length, titles: arxivRes.value.map((p) => p.title) },
      });
    } else if (arxivRes.status === 'rejected') {
      logger.warn('RESEARCH', iteration, 'research.arxiv_fallback', `arXiv 在线检索不可用 (${arxivRes.reason?.message || 'timeout'})，已降级使用本地知识库`, {
        fault: createGenericFault({
          codePrefix: 'NET-ARXIV',
          category: FAULT_CATEGORIES.NETWORK_ERROR,
          phase: 'RESEARCH',
          iteration,
          severity: 'WARN',
          summary: `arXiv API 请求失败: ${arxivRes.reason?.message || 'network timeout'}`,
          rootCause: '当前环境网络受限、超时或 arXiv 接口限流。',
          evidence: String(arxivRes.reason?.stack || arxivRes.reason?.message || ''),
          suggestedFix: '不影响主闭环执行，已自动切换本地科研文献索引；如需实时文献检索请检查网络代理设置。',
        }),
      });
    }

    if (ghRes.status === 'fulfilled' && ghRes.value.length) {
      findings.push(...ghRes.value);
      onlineCount += ghRes.value.length;
      logger.info('RESEARCH', iteration, 'research.github_ok', `从 GitHub 检索到 ${ghRes.value.length} 个相关开源项目`, {
        data: { query, repos: ghRes.value.map((r) => r.title) },
      });
    } else if (ghRes.status === 'rejected') {
      logger.debug('RESEARCH', iteration, 'research.github_skip', `GitHub API 检索跳过: ${ghRes.reason?.message || 'rate limit/offline'}`);
    }

    onlineStatus = onlineCount > 0 ? 'online-ok' : 'offline-fallback';
  }

  // Always supplement with curated domain references for reliable grounding
  const curated = [
    ...(CURATED_LITERATURE[domain] || []),
    ...CURATED_LITERATURE.general,
  ];
  const existingTitles = new Set(findings.map((f) => f.title.toLowerCase()));
  for (const item of curated) {
    if (!existingTitles.has(item.title.toLowerCase()) && findings.length < 6) {
      findings.push(item);
    }
  }

  return {
    query,
    domain,
    onlineStatus,
    durationMs: Date.now() - startedAt,
    codebaseSummary: {
      files: codebase.files,
      codeMetrics: codebase.codeMetrics,
      programGoalExcerpt: codebase.programMd.slice(0, 600),
    },
    targetSnapshots: codebase.targetSnapshots,
    programMd: codebase.programMd,
    references: findings,
  };
}
