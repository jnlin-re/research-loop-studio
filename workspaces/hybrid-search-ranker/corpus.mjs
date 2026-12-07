/**
 * IMMUTABLE CORPUS & RELEVANCE JUDGMENTS (Do not edit during AutoResearch runs).
 */
export const DOCUMENTS = [
  {
    id: 'doc-01',
    title: 'Distributed Cache Invalidation Strategies with Redis',
    tags: ['redis', 'caching', 'distributed', 'ttl', 'invalidation'],
    body: 'Effective cache invalidation prevents stale reads in high throughput web services. Combine write-through updates, pubsub invalidation events, and bounded TTL jitter to avoid thundering herd spikes when keys expire.',
  },
  {
    id: 'doc-02',
    title: 'Vector Search Indexing using HNSW Graphs',
    tags: ['vector', 'hnsw', 'ann', 'embeddings', 'search'],
    body: 'Hierarchical Navigable Small World (HNSW) graphs accelerate approximate nearest neighbor vector search with logarithmic hop latency. Tune efConstruction and M parameters to balance recall and memory footprint.',
  },
  {
    id: 'doc-03',
    title: 'Postgres Query Planner and B-Tree Composite Indexes',
    tags: ['postgresql', 'sql', 'indexing', 'btree', 'performance'],
    body: 'Composite B-tree indexes speed up multi-column WHERE filters and ORDER BY clauses when column order matches the leftmost prefix rule. Use EXPLAIN ANALYZE to detect sequential scans and stale statistics.',
  },
  {
    id: 'doc-04',
    title: 'Cosine Annealing and Learning Rate Warmup in Transformer Training',
    tags: ['transformer', 'optimizer', 'learning-rate', 'cosine', 'training'],
    body: 'Linear warmup stabilizes early attention gradients while cosine annealing smoothly decays step sizes toward convergence. Pair with AdamW decoupled weight decay and gradient norm clipping.',
  },
  {
    id: 'doc-05',
    title: 'Docker Multi-Stage Builds for Minimal Production Containers',
    tags: ['docker', 'containers', 'ci-cd', 'image-size'],
    body: 'Multi-stage Dockerfiles separate build toolchains from runtime layers, shrinking container images and reducing attack surfaces in production deployments.',
  },
  {
    id: 'doc-06',
    title: 'Observability with OpenTelemetry Distributed Tracing',
    tags: ['opentelemetry', 'tracing', 'logs', 'metrics', 'observability'],
    body: 'Propagate W3C traceparent headers across microservices to correlate spans, structured logs, and latency histograms for rapid root cause localization.',
  },
  {
    id: 'doc-07',
    title: 'Rate Limiting Algorithms: Token Bucket vs Sliding Window',
    tags: ['rate-limit', 'api-gateway', 'redis', 'throttling'],
    body: 'Protect backend APIs from traffic bursts using token bucket or sliding window counters stored atomically via Lua scripts in Redis.',
  },
  {
    id: 'doc-08',
    title: 'BM25 Lexical Scoring and Inverted Index Compression',
    tags: ['bm25', 'search', 'information-retrieval', 'inverted-index'],
    body: 'Okapi BM25 scores documents by saturating term frequency with k1 and normalizing document length via b, weighted by inverse document frequency across the corpus.',
  },
  {
    id: 'doc-09',
    title: 'Zero-Downtime Database Schema Migrations',
    tags: ['migrations', 'postgresql', 'database', 'expand-contract'],
    body: 'Apply expand-and-contract patterns: add nullable columns first, backfill asynchronously, switch application reads and writes, and drop legacy columns last without table locks.',
  },
  {
    id: 'doc-10',
    title: 'Autonomous Research Agents and Closed-Loop Experimentation',
    tags: ['agents', 'autoresearch', 'experiments', 'sandbox', 'ratchet'],
    body: 'Closed-loop research agents iterate through literature discovery, bottleneck diagnosis, hypothesis generation, sandboxed code execution, objective evaluation, and git ratchet rollbacks.',
  },
  {
    id: 'doc-11',
    title: 'WebSockets vs Server-Sent Events for Real-Time Dashboards',
    tags: ['sse', 'websockets', 'streaming', 'dashboard', 'http'],
    body: 'Server-Sent Events provide lightweight unidirectional HTTP streaming with automatic browser reconnection, ideal for live log tails and telemetry dashboards.',
  },
  {
    id: 'doc-12',
    title: 'Memory Leak Profiling in Node.js Event Loops',
    tags: ['nodejs', 'profiling', 'heap-snapshot', 'memory'],
    body: 'Capture periodic V8 heap snapshots to isolate retained closures, unremoved EventEmitter listeners, and unbounded in-memory caches causing RSS growth.',
  },
  {
    id: 'doc-13',
    title: 'General Engineering Handbook and How To Guide For Teams',
    tags: ['handbook', 'onboarding', 'process'],
    body: 'How to work in the engineering team with the right process for the project. This is the general guide for how to set up the workflow in the organization, how to communicate with the team, and how to review the work for the sprint. It covers how to write notes for the meeting and how to keep the documentation in the wiki for the team with the best checklist for the project.',
  },
  {
    id: 'doc-14',
    title: 'Hybrid Retrieval Combining Dense Embeddings and BM25',
    tags: ['hybrid-search', 'bm25', 'vector', 'rrf', 'rag'],
    body: 'Hybrid search merges lexical BM25 precision on exact identifiers with dense vector embeddings semantic recall using Reciprocal Rank Fusion (RRF).',
  },
  {
    id: 'doc-15',
    title: 'Kubernetes Horizontal Pod Autoscaling Best Practices',
    tags: ['kubernetes', 'autoscaling', 'hpa', 'cloud'],
    body: 'Configure custom request-latency metrics and stabilization windows on Kubernetes HPA controllers to prevent scaling oscillation during spiky workloads.',
  },
  {
    id: 'doc-16',
    title: 'Structured JSON Logging and Automated Fault Localization',
    tags: ['logging', 'diagnostics', 'root-cause', 'debugging'],
    body: 'Emit machine-parseable JSONL event streams annotated with phase, correlation ID, source file line, and fault taxonomy codes to pinpoint production failures quickly.',
  },
  {
    id: 'doc-17',
    title: 'Preventing Gradient Explosion with Clipping and Normalization',
    tags: ['gradients', 'clipping', 'normalization', 'training', 'stability'],
    body: 'Feature standardization and global L2 gradient clipping prevent NaN loss divergence when training deep or polynomial models on multi-scale tabular inputs.',
  },
  {
    id: 'doc-18',
    title: 'Long Unfocused Meeting Transcript About Office Logistics',
    tags: ['notes', 'misc'],
    body: 'In the meeting for the office, we talked about how to order lunch for the team and how to schedule the rooms for the week. Someone mentioned search for a coffee machine, cache of snacks, and vector of chairs in the room. Also how to plan the event for the month with the team in the building for the quarter.',
  },
];

// Relevance grades: 3 = exact primary target, 2 = strong related, 1 = partial related
export const EVAL_QUERIES = [
  {
    id: 'q1',
    query: 'how to fix stale reads in redis caching invalidation',
    relevances: { 'doc-01': 3, 'doc-07': 1 },
  },
  {
    id: 'q2',
    query: 'approximate nearest neighbor vector search with hnsw',
    relevances: { 'doc-02': 3, 'doc-14': 2, 'doc-08': 1 },
  },
  {
    id: 'q3',
    query: 'how to optimize postgresql composite btree index',
    relevances: { 'doc-03': 3, 'doc-09': 1 },
  },
  {
    id: 'q4',
    query: 'preventing exploding gradients and nan loss stability',
    relevances: { 'doc-17': 3, 'doc-04': 2 },
  },
  {
    id: 'q5',
    query: 'cosine learning rate schedule for transformer training',
    relevances: { 'doc-04': 3, 'doc-17': 1 },
  },
  {
    id: 'q6',
    query: 'real time streaming logs with server sent events dashboard',
    relevances: { 'doc-11': 3, 'doc-16': 2, 'doc-06': 1 },
  },
  {
    id: 'q7',
    query: 'combine dense embeddings with bm25 hybrid retrieval',
    relevances: { 'doc-14': 3, 'doc-08': 2, 'doc-02': 2 },
  },
  {
    id: 'q8',
    query: 'structured jsonl logging for root cause fault diagnosis',
    relevances: { 'doc-16': 3, 'doc-06': 2 },
  },
  {
    id: 'q9',
    query: 'closed loop autonomous research experiments sandbox ratchet',
    relevances: { 'doc-10': 3 },
  },
  {
    id: 'q10',
    query: 'debugging nodejs memory leaks with heap snapshots',
    relevances: { 'doc-12': 3 },
  },
  {
    id: 'q11',
    query: 'zero downtime database schema migration without locks',
    relevances: { 'doc-09': 3, 'doc-03': 1 },
  },
  {
    id: 'q12',
    query: 'api throttling token bucket sliding window rate limiter',
    relevances: { 'doc-07': 3, 'doc-01': 1 },
  },
];
