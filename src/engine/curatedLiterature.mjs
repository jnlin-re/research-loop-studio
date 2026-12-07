/**
 * Built-in reference library. Every paper entry carries a machine-checkable identifier (arXiv id or DOI), author list and
 * year so that "node cli.mjs bib verify --curated" can authenticate the whole library against arXiv / Crossref.
 * (Earlier revisions of this list contained entries whose URL pointed to a DIFFERENT paper - found by a manual audit of
 * the identifiers, then corrected. The verifier above now guards against that kind of mistake recurring.)
 */
export const CURATED_LITERATURE = {
  ml: [
    { source: 'curated-paper', key: 'ioffe2015batchnorm', title: 'Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift', authors: 'Ioffe, Sergey and Szegedy, Christian', year: 2015, arxivId: '1502.03167', url: 'https://arxiv.org/abs/1502.03167', summary: 'Normalising activations/features to zero mean and unit variance conditions the optimisation problem and allows larger stable learning rates; the same motivation underlies z-score feature standardisation for gradient descent.', keyTechniques: ['feature standardization', 'normalization', 'conditioning'] },
    { source: 'curated-paper', key: 'loshchilov2017adamw', title: 'Decoupled Weight Decay Regularization', authors: 'Loshchilov, Ilya and Hutter, Frank', year: 2017, arxivId: '1711.05101', url: 'https://arxiv.org/abs/1711.05101', summary: 'AdamW decouples weight decay from the adaptive gradient step, restoring the intended L2 regularisation behaviour of Adam-style optimisers.', keyTechniques: ['AdamW optimizer', 'decoupled weight decay'] },
    { source: 'curated-paper', key: 'kingma2014adam', title: 'Adam: A Method for Stochastic Optimization', authors: 'Kingma, Diederik P. and Ba, Jimmy', year: 2014, arxivId: '1412.6980', url: 'https://arxiv.org/abs/1412.6980', summary: 'Per-parameter first/second-moment adaptive step sizes make training robust to heterogeneous feature scales.', keyTechniques: ['Adam', 'adaptive moments'] },
    { source: 'curated-paper', key: 'loshchilov2016sgdr', title: 'SGDR: Stochastic Gradient Descent with Warm Restarts', authors: 'Loshchilov, Ilya and Hutter, Frank', year: 2016, arxivId: '1608.03983', url: 'https://arxiv.org/abs/1608.03983', summary: 'Cosine learning-rate annealing decays step sizes smoothly toward convergence without late-stage oscillation.', keyTechniques: ['cosine annealing', 'warm restarts'] },
    { source: 'curated-book', title: 'Pattern Recognition and Machine Learning (Bishop, 2006), Chapter 3: Linear Models for Regression', url: '', summary: 'Textbook treatment of basis-function expansion (polynomial, interaction, Fourier features) and ridge regularisation for non-linear regression with linear models. (Book — no online identifier; verify manually.)', keyTechniques: ['polynomial basis', 'interaction features', 'ridge regression'] },
    { source: 'curated-github', title: 'karpathy/autoresearch — Bounded Ratchet Loop for Autonomous ML Iteration', url: 'https://github.com/karpathy/autoresearch', summary: 'Constrains modifications to a single training file against an immutable evaluation script, using strict metric ratcheting and fast time-boxed experiments.', keyTechniques: ['single-metric ratchet', 'immutable eval harness', 'fast iteration'] },
  ],
  ir: [
    { source: 'curated-paper', key: 'robertson2009bm25', title: 'The Probabilistic Relevance Framework: BM25 and Beyond', authors: 'Robertson, Stephen and Zaragoza, Hugo', year: 2009, doi: '10.1561/1500000019', url: 'https://doi.org/10.1561/1500000019', summary: 'BM25 saturates term frequency (k1) and normalises document length (b), weighted by inverse document frequency.', keyTechniques: ['BM25 saturation k1', 'document length normalization b', 'IDF'] },
    { source: 'curated-paper', key: 'robertson2004bm25f', title: 'Simple BM25 extension to multiple weighted fields', authors: 'Robertson, Stephen and Zaragoza, Hugo and Taylor, Michael', year: 2004, doi: '10.1145/1031171.1031181', url: 'https://doi.org/10.1145/1031171.1031181', summary: 'BM25F combines title/tag/body evidence with per-field weights before the saturation step.', keyTechniques: ['BM25F', 'field weights'] },
    { source: 'curated-paper', key: 'metzler2005mrf', title: 'A Markov random field model for term dependencies', authors: 'Metzler, Donald and Croft, W. Bruce', year: 2005, doi: '10.1145/1076034.1076115', url: 'https://doi.org/10.1145/1076034.1076115', summary: 'Models term proximity and phrase (bigram) dependencies that bag-of-words scoring ignores.', keyTechniques: ['term proximity', 'bigram / phrase matching'] },
  ],
  'wam-icml': [
    { source: 'curated-paper', key: 'sun2024ttt', title: 'Learning to (Learn at Test Time): RNNs with Expressive Hidden States', authors: 'Sun, Yu and Li, Xinhao and Dalal, Karan and Xu, Jiarui and Vikram, Arjun and Zhang, Genghan and Dubois, Yann and Chen, Xinlei and Wang, Xiaolong and Koyejo, Sanmi and Hashimoto, Tatsunori and Guestrin, Carlos', year: 2024, arxivId: '2407.04620', url: 'https://arxiv.org/abs/2407.04620', summary: 'Hidden state is itself a model updated by self-supervised gradient steps at test time (TTT layers).', keyTechniques: ['test-time training', 'fast weights'] },
    { source: 'curated-paper', key: 'dalal2025oneminute', title: 'One-Minute Video Generation with Test-Time Training', authors: 'Dalal, Karan and Koceja, Daniel and Hussein, Gashon and Xu, Jiarui and Zhao, Yue and Song, Youjin and Han, Shihao and Cheung, Ka Chun and Kautz, Jan and Guestrin, Carlos and Hashimoto, Tatsunori and Koyejo, Sanmi and Choi, Yejin and Sun, Yu and Wang, Xiaolong', year: 2025, arxivId: '2504.05298', url: 'https://arxiv.org/abs/2504.05298', summary: 'TTT layers added to a pre-trained video diffusion transformer for long-context, multi-scene video generation.', keyTechniques: ['TTT-MLP', 'long video generation'] },
    { source: 'curated-paper', key: 'zhang2025lact', title: 'Test-Time Training Done Right', authors: 'Zhang, Tianyuan and Bi, Sai and Hong, Yicong and Zhang, Kai and Luan, Fujun and Yang, Songlin and Sunkavalli, Kalyan and Freeman, William T. and Tan, Hao', year: 2025, arxivId: '2505.23884', url: 'https://arxiv.org/abs/2505.23884', summary: 'Large-chunk test-time training improves hardware utilisation and scales TTT to long sequences.', keyTechniques: ['large chunk TTT', 'Muon', 'GPU utilisation'] },
    { source: 'curated-paper', key: 'hu2024vpp', title: 'Video Prediction Policy: A Generalist Robot Policy with Predictive Visual Representations', authors: 'Hu, Yucheng and Guo, Yanjiang and Wang, Pengchao and Chen, Xiaoyu and Wang, Yen-Jen and Zhang, Jianke and Sreenath, Koushil and Lu, Chaochao and Chen, Jianyu', year: 2024, arxivId: '2412.14803', url: 'https://arxiv.org/abs/2412.14803', summary: 'Conditions a robot policy on predictive representations extracted from intermediate layers of a video diffusion model.', keyTechniques: ['predictive visual representation', 'decoupled action head'] },
    { source: 'curated-paper', key: 'wan2025wan', title: 'Wan: Open and Advanced Large-Scale Video Generative Models', authors: 'Wan, Team and others', year: 2025, arxivId: '2503.20314', url: 'https://arxiv.org/abs/2503.20314', summary: 'Open video foundation models (1.3B and 14B) commonly used as backbones for video world models.', keyTechniques: ['video foundation model', 'Wan2.1'] },
    { source: 'curated-book', title: 'Adaptive Filter Theory (Haykin) — recursive least squares with forgetting factor and regularised initialisation', url: '', summary: 'Standard reference for RLS, covariance windup under forgetting, and Tikhonov-style initialisation. (Book — no online identifier; verify manually.)', keyTechniques: ['recursive least squares', 'forgetting factor', 'Tikhonov initialisation'] },
  ],
  'edge-cloud': [
    { source: 'curated-paper', key: 'crankshaw2016clipper', title: 'Clipper: A Low-Latency Online Prediction Serving System', authors: 'Crankshaw, Daniel and Wang, Xin and Zhou, Guilio and Franklin, Michael J. and Gonzalez, Joseph E. and Stoica, Ion', year: 2016, arxivId: '1612.03079', url: 'https://arxiv.org/abs/1612.03079', summary: 'Latency-aware adaptive batching (AIMD batch size) for low-latency model serving.', keyTechniques: ['adaptive batching', 'latency SLO'] },
    { source: 'curated-paper', key: 'kwon2023vllm', title: 'Efficient Memory Management for Large Language Model Serving with PagedAttention', authors: 'Kwon, Woosuk and Li, Zhuohan and Zhuang, Siyuan and Sheng, Ying and Zheng, Lianmin and Yu, Cody Hao and Gonzalez, Joseph E. and Zhang, Hao and Stoica, Ion', year: 2023, arxivId: '2309.06180', url: 'https://arxiv.org/abs/2309.06180', summary: 'Bounded, paged KV-cache management and continuous batching for high-throughput serving.', keyTechniques: ['paged KV cache', 'continuous batching'] },
    { source: 'curated-paper', key: 'kang2017neurosurgeon', title: 'Neurosurgeon: Collaborative Intelligence Between the Cloud and Mobile Edge', authors: 'Kang, Yiping and Hauswald, Johann and Gao, Cao and Rovinski, Austin and Mudge, Trevor and Mars, Jason and Tang, Lingjia', year: 2017, doi: '10.1145/3037697.3037698', url: 'https://doi.org/10.1145/3037697.3037698', summary: 'Partitions DNN execution between mobile edge and cloud to cut latency and energy.', keyTechniques: ['edge-cloud partitioning'] },
  ],
  general: [
    { source: 'curated-github', title: 'microsoft/RD-Agent — Closed-Loop Scientific R&D', url: 'https://github.com/microsoft/RD-Agent', summary: 'Separates literature review, bottleneck diagnosis, hypothesis generation, sandboxed execution, and failure-aware reflection into a persistent feedback loop.', keyTechniques: ['hypothesis deduplication', 'error-case driven diagnosis', 'sandboxed evaluation'] },
  ],
};

/** Export every paper-type curated entry as BibTeX so the whole library can be authenticated by the bib verifier. */
export function curatedToBibtex() {
  const out = [];
  for (const [domain, list] of Object.entries(CURATED_LITERATURE)) {
    for (const r of list) {
      if (r.source !== 'curated-paper') continue;
      const fields = [
        ['title', '{' + r.title + '}'],
        ['author', '{' + r.authors + '}'],
        ['year', '{' + r.year + '}'],
      ];
      if (r.arxivId) fields.push(['eprint', '{' + r.arxivId + '}'], ['archivePrefix', '{arXiv}']);
      if (r.doi) fields.push(['doi', '{' + r.doi + '}']);
      out.push('@' + (r.arxivId ? 'misc' : 'article') + '{' + r.key + ',  % domain: ' + domain + '\n' + fields.map(([k, v]) => '  ' + k + ' = ' + v).join(',\n') + '\n}');
    }
  }
  return out.join('\n\n') + '\n';
}

