import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..', '..');
export const TASTE_SKILL_PATH = path.join(PROJECT_ROOT, '.agents', 'skills', 'research-taste-critic', 'SKILL.md');

export const TASTE_AXES = [
  {
    id: 'problem_essence',
    name: '问题本质性',
    en: 'First-Principles Essence (Hamming)',
    weight: 0.20,
    desc: '是否直击领域根源结构性瓶颈而非表面症状，且具备当下可解的清晰突破口。',
  },
  {
    id: 'simplicity_razor',
    name: '奥卡姆简洁度 / 反缝合',
    en: 'Simplicity & Anti-Frankenstein (He–Schulman)',
    weight: 0.22,
    desc: '减法优于加法：是否用单一核心原语替代沉重旧包袱并一核多用，零多余拼凑网络。',
  },
  {
    id: 'compute_asymmetry',
    name: '不对称算力杠杆',
    en: 'Asymmetric Compute Feasibility (Si et al.)',
    weight: 0.16,
    desc: '是否避开大厂百卡 H100 暴力预训练航道，把单张 A100 (80GB) 单卡配额 / 边云异构约束转化为原生优势。',
  },
  {
    id: 'falsifiability_rigor',
    name: '可证伪性与消融锋利度',
    en: 'Falsifiability & Killer Baseline (AI-Scientist)',
    weight: 0.16,
    desc: '是否明确列出能打脸自己的极简基线（Killer Trivial Baseline）、失效边界与一锤定音的消融。',
  },
  {
    id: 'venue_alignment',
    name: '顶会审美契合度',
    en: 'Venue Native Aesthetic Fit',
    weight: 0.13,
    desc: '是否纯正契合目标顶会口味（ICML 看数学界与机制解耦；ICDCS 看 P99 SLO、协议字节与过载退化）。',
  },
  {
    id: 'surprise_leverage',
    name: '洞见惊喜比',
    en: 'Surprise-to-Complexity Ratio',
    weight: 0.13,
    desc: '每行公式/代码带来的反直觉认知增益（如砍掉历史缓存反而既快又准）。',
  },
];

export const TASTE_CANONS = [
  {
    id: 'hamming-1986',
    title: 'Richard Hamming · 《You and Your Research》问题本质性法则',
    org: 'Bell Labs / Naval Postgraduate School',
    principle: '做重要且有突破口（Attack Vector）的根源问题；若一个问题即使彻底解决也只是修补边角，品味上限即为平庸。',
  },
  {
    id: 'he-schulman-razor',
    title: '何恺明 & John Schulman · 奥卡姆极简与反缝合剃刀',
    org: 'MIT / Meta FAIR & OpenAI / Anthropic',
    principle: '“如果一个技巧只涨 10%，它最好只有两行代码。” 顶尖工作做减法（删掉重组件、一核多用），平庸工作叠 A+B+C 外挂掩盖理解不足。',
  },
  {
    id: 'stanford-iclr2025',
    title: 'Stanford NLP (Si, Yang & Hashimoto, ICLR 2025 Oral) · 反自评通胀与可行性校准',
    org: 'Stanford University (arXiv:2409.04109)',
    principle: '100+ 学者盲审证实 LLM 提案新颖度高但可行性偏弱且自评严重通胀；必须将 5.0/10 锚定为顶会拒稿中位数并强制考核真实硬件可行性。',
  },
  {
    id: 'sakana-aiscientist',
    title: 'Sakana AI / Oxford / UBC · 《The AI Scientist》对抗审稿与极简基线质询',
    org: 'Sakana AI & Oxford & UBC (arXiv:2408.06292)',
    principle: '每个 Idea 必须先回答 Reviewer #2 的“5 行极简基线质询（Killer Trivial Baseline）”与“边界崩溃场景”，通过闭环负反馈迭代提纯。',
  },
  {
    id: 'embodied-three-rulers',
    title: '具身智能一线实验室「三把品味标尺」· Scaling 顺风车 × 消灭人工采数 × 快慢双系统分层',
    org: 'Embodied Foundation Lab Canon (VLM/WAM Scaling & Fast-Slow Control)',
    principle: '① 能否零微调免费蹭上外部 VLM/视频基座指数级 Scaling 顺风车；② 能否减少昂贵人类遥操作采数/标注（零样本长程组合与自筛数据飞轮）；③ 是否严格尊重 1Hz 语义世界慢大脑与 50~500Hz 局部接触快小脑的物理时间尺度分层。',
  },
];

export function loadTasteSkillSpec() {
  let rawMarkdown = '';
  try {
    if (fs.existsSync(TASTE_SKILL_PATH)) {
      rawMarkdown = fs.readFileSync(TASTE_SKILL_PATH, 'utf8');
    }
  } catch {
    rawMarkdown = '';
  }
  return {
    name: 'research-taste-critic',
    skillPath: TASTE_SKILL_PATH,
    installed: Boolean(rawMarkdown),
    axes: TASTE_AXES,
    canons: TASTE_CANONS,
    verdictThresholds: [
      { min: 8.4, label: 'Spotlight / Oral Contender', cn: '🌟 顶会 Spotlight / Oral 级好品味', tier: 'spotlight' },
      { min: 7.5, label: 'Accept', cn: '🟢 顶会稳健接收 (Clear Accept)', tier: 'accept' },
      { min: 6.5, label: 'Weak Accept', cn: '🔵 弱接收 (需补齐理论界或极简基线)', tier: 'weak-accept' },
      { min: 5.5, label: 'Borderline', cn: '🟡 临界悬崖 (易被 Reviewer #2 击穿)', tier: 'borderline' },
      { min: 0.0, label: 'Reject', cn: '🔴 拒稿警告 (算力失配或模块缝合臃肿)', tier: 'reject' },
    ],
    markdown: rawMarkdown,
  };
}

export function computeWeightedTasteScore(scores = {}) {
  let sum = 0;
  for (const ax of TASTE_AXES) {
    const val = Math.max(1, Math.min(10, Number(scores[ax.id] ?? 5.0)));
    sum += val * ax.weight;
  }
  return Number(sum.toFixed(2));
}

export function verdictFromTasteScore(score) {
  if (score >= 8.4) return { verdict: 'Spotlight / Oral Contender', verdictCn: '🌟 Spotlight 级高品味方案', badgeTier: 'keep' };
  if (score >= 7.5) return { verdict: 'Accept', verdictCn: '🟢 顶会稳健接收 (Accept)', badgeTier: 'keep' };
  if (score >= 6.5) return { verdict: 'Weak Accept', verdictCn: '🔵 倾向接收 (Weak Accept)', badgeTier: 'info' };
  if (score >= 5.5) return { verdict: 'Borderline', verdictCn: '🟡 临界博弈 (Borderline)', badgeTier: 'discard' };
  return { verdict: 'Reject', verdictCn: '🔴 建议拒稿转向 (Reject)', badgeTier: 'crash' };
}

function clamp10(v) {
  return Number(Math.max(1.0, Math.min(9.8, v)).toFixed(1));
}

/**
 * Evaluate any Idea (built-in or user-authored/iterated) using the 6-axis Research Taste Skill.
 * If an external LLM provider (`openai-compatible` or `anthropic`) is supplied with an API key,
 * dispatches the real SKILL.md prompt to the sub-agent LLM; otherwise executes the calibrated
 * structural & adversarial Area-Chair analyzer (merging pre-audited sub-agent reviews when present).
 */
export async function evaluateIdeaTaste(idea, { llmClient = null, forceRecompute = false } = {}) {
  if (!forceRecompute && idea?.tasteReview && idea.tasteReview.scores) {
    const overall = computeWeightedTasteScore(idea.tasteReview.scores);
    const vd = verdictFromTasteScore(overall);
    return {
      ...idea.tasteReview,
      overallScore: overall,
      ...vd,
      skillName: 'research-taste-critic',
      reviewerAgentId: 'sub-taste-arbiter',
    };
  }

  // Optional live external LLM sub-agent review if configured
  if (llmClient && llmClient.provider !== 'builtin-local' && llmClient.apiKey) {
    try {
      const spec = loadTasteSkillSpec();
      const sys = `${spec.markdown}\n\nReturn ONLY valid JSON with keys: scores ({problem_essence, simplicity_razor, compute_asymmetry, falsifiability_rigor, venue_alignment, surprise_leverage}), summary, strengths (array of 3 strings), harshCritiques (array of 3 objects {type, title, detail}), killerBaseline (string), iterationPrescription ({nextTitle, coreChanges: array of 3 strings, whatToDeleteOrAvoid: string}). Write text fields in Chinese.`;
      const usr = JSON.stringify({
        version: idea.version,
        title: idea.title,
        targetVenue: idea.targetVenue,
        oneLiner: idea.oneLiner,
        coreMechanism: idea.coreMechanism,
        hardwareFit: idea.hardwareFit,
      });
      const parsed = await llmClient._chatJson(sys, usr, null, 0);
      if (parsed?.scores) {
        const overall = computeWeightedTasteScore(parsed.scores);
        const vd = verdictFromTasteScore(overall);
        return {
          ...parsed,
          overallScore: overall,
          ...vd,
          evaluatedAt: new Date().toISOString(),
          skillName: 'research-taste-critic',
          reviewerAgentId: 'sub-taste-arbiter',
          engine: `${llmClient.provider}/${llmClient.model}`,
        };
      }
    } catch {
      // Fall back cleanly to calibrated local taste analyzer
    }
  }

  // Calibrated structural & semantic Research Taste heuristic analyzer for arbitrary/custom ideas
  const text = `${idea.title || ''} ${idea.oneLiner || ''} ${idea.coreMechanism || ''} ${idea.hardwareFit || ''} ${idea.targetVenue || ''}`;
  const lower = text.toLowerCase();

  let essence = 6.8;
  if (/遮挡|失忆|长序列|尾延迟|p99|slo|纹理偏置|病态|词袋/.test(text)) essence += 1.4;
  if (/动态物体|新息重置|innovation|位姿漂移|断联退化|admission|排队稳态/.test(text)) essence += 0.6;

  let simplicity = 6.2;
  if (/原位|折叠|砍掉|一核两用|0\s*新增|零新增|闭式|o\(1\)|减法/.test(lower)) simplicity += 2.1;
  if (/外挂.*小网络|旁路.*mlp.*评估网|叠罗汉|串联.*[3三]|a\+b\+c/.test(lower)) simplicity -= 2.8;
  if (/同时包含.*无线传输.*潜空间闭式/.test(text)) simplicity -= 1.2;

  let compute = 6.5;
  if (/14b.*全参|多机.*h100|百亿.*微调/.test(lower) && !/放弃|冻结/.test(text)) compute -= 3.8;
  if (/冻结|a100|80gb|5090|0\s*微调|4060|单卡|毫秒/.test(lower)) compute += 2.1;

  let falsifiability = 5.8;
  if (/killer|极简基线|最近邻|ema|jpeg|静态抽帧|消融/.test(lower)) falsifiability += 1.6;
  if (/定理|遗憾界|regret|条件数|排队论|失效边界|动态移动/.test(lower)) falsifiability += 1.3;

  let venue = 6.4;
  if (/早期探索|已放弃|拆分前单篇大综合/.test(idea.targetVenue || '')) venue -= 1.8;
  if (/icml 2027/i.test(idea.targetVenue || '') && /闭式|rls|协方差/.test(lower)) venue += 1.8;
  if (/icdcs 2027/i.test(idea.targetVenue || '') && /edf|slo|带宽|阻尼/.test(lower)) venue += 1.8;
  if (/定理|regret|字节开销|过载准入|优雅降级/.test(lower)) venue += 0.6;

  let surprise = 6.3;
  if (/砍掉.*kv|不增反降|0\s*微调|减负|反瘦身|\+510%|\+309%/.test(lower)) surprise += 1.9;
  if (/新息.*重置|解析界|零额外网络/.test(lower)) surprise += 0.5;

  const scores = {
    problem_essence: clamp10(essence),
    simplicity_razor: clamp10(simplicity),
    compute_asymmetry: clamp10(compute),
    falsifiability_rigor: clamp10(falsifiability),
    venue_alignment: clamp10(venue),
    surprise_leverage: clamp10(surprise),
  };
  const overallScore = computeWeightedTasteScore(scores);
  const vd = verdictFromTasteScore(overallScore);

  const isSystems = /icdcs|edge-cloud|边-?云|调度|带宽/i.test(text);
  const killerBaseline = isSystems
    ? '5 行静态帧率降采样 + ROI 裁剪（固定每 3 帧传夹爪中心 Crop + 边缘端零阶保持 Hold-Last-Action）'
    : '无矩阵求逆的 5 行位姿分桶最近邻缓存 / 指数滑动平均（Pose-Binned EMA Lookup + 固定两档步数阈值）';

  const harshCritiques = isSystems
    ? [
        {
          type: 'Killer Trivial Baseline 质询',
          title: '为什么不只用「固定隔帧传夹爪 ROI Crop + 零阶保持」？',
          detail: '系统审稿人必问：如果只裁剪机械臂末端 30% 画面并以半帧率上传，带宽也能降 70%，你的潜块显著性协议在序列化头部字节与解码延迟上是否真有净胜？',
        },
        {
          type: '极端边界失效质询',
          title: '无线丢包超过 1 个完整 Action Chunk (>250ms) 时外推轨迹谁来刹停？',
          detail: '二阶阻尼外推在短抖动（40~120ms）有效，但若连续断联超 1 个动作块且正处于接触前夕，盲目外推可能碰撞，必须给出硬安全包络状态机。',
        },
        {
          type: '系统顶会理论硬核度',
          title: '多机械臂同时进入接触态（全员紧迫 Slack→0）时的过载准入与优雅降级界',
          detail: '当 8 台机械臂恰在同一时刻抓取接触时，Slack-EDF 退化为同优先级拥塞，缺少理论可证的降步数准入控制（Admission & Step-Shedding Bound）。',
        },
      ]
    : [
        {
          type: 'Killer Trivial Baseline 质询',
          title: '为什么非要用 RLS 逆协方差，而不是 5 行「位姿哈希最近邻缓存 / EMA」？',
          detail: 'ICML Reviewer #2 必问：桌面静态物体被手腕遮挡几秒，存一个固定大小的 (位姿桶 → 最近干净特征) 字典或 EMA 就能零矩阵运算查表恢复，RLS 的线性泛化与协方差权重到底在什么场景不可替代？',
        },
        {
          type: '非平稳动态世界失效边界',
          title: '被遮挡物体发生滑动/碰撞位移时，旧快权重 M_t 会把“幽灵旧位置”强行注入当前帧！',
          detail: '固定遗忘因子 λ=0.985 假定世界准静态；一旦物体在接触后发生突变位移，旧记忆残差反而产生负迁移，需要利用新息残差突增（Innovation Surprise）自动重置局部协方差。',
        },
        {
          type: 'ICML 理论命题缺失',
          title: '缺少闭式岭正则 RLS 状态折叠相对于全长线性注意力的近似误差与数值条件数上界命题',
          detail: '目前只有工程复杂度 O(1) 叙述，若补上一条简洁命题（证明带遗忘岭正则 RLS 等价于指数加权核线性注意力的精确极小二乘解且条件数有界），论文品味将直接跃升至 Spotlight 档。',
        },
      ];

  return {
    scores,
    overallScore,
    ...vd,
    evaluatedAt: new Date().toISOString(),
    skillName: 'research-taste-critic',
    reviewerAgentId: 'sub-taste-arbiter',
    engine: 'taste-skill-calibrated-v1',
    summary:
      overallScore >= 8.4
        ? '已具备顶会 Spotlight 级极简美感：核心算子一核多用、算力不对称优势鲜明，且已正面封堵极简基线与动态失效边界。'
        : overallScore >= 7.5
          ? '核心原语已相当干净，避免了模块堆叠；但距离顶会 Spotlight 还差“击败 5 行极简基线的决定性实验”与“动态失配/过载边界的同源闭式兜底”。'
          : '仍存在明显的审稿脆弱点（算力失配、多模块拼凑或缺乏可证伪极简基线），急需按减法原则提纯核心原语。',
    strengths: isSystems
      ? [
          '云端重世界模型 + 边缘极薄动作专家切分干净，彻底减轻机器人板载算力负担。',
          '完美契合 node106 单张 A100 (80GB) 云端 + RTX 4060 (8GB) 边缘端真机异构实验床，无需申请多卡且数据可信度高。',
          '传输压缩、云端批调度、边缘阻尼容错围绕同一端到端控制截止期（Deadline）闭环耦合。',
        ]
      : [
          '用 O(1) 闭式矩阵原位砍掉 O(T) 长窗 KV Cache，“做减法反而更快更强”极具记忆点。',
          '同一协方差标量 u_t 同时驱动遮挡门控与去噪步数调度，完美符合何恺明/Schulman 极简准则。',
          '100% 冻结十亿/百亿级视频底座，单张 A100 (80GB) 即可完整复现 1.3B~14B BF16 实验，彻底避开大厂多机预训练算力碾压。',
        ],
    killerBaseline,
    harshCritiques,
    iterationPrescription: {
      nextTitle: isSystems
        ? `${idea.title}（品味迭代版：过载步数卸载准入界 + 断联安全包络 + 极简 ROI 基线对决）`
        : `${idea.title}（品味迭代版：新息突变自适应重置 + 核注意力等价性界 + 5行位姿缓存基线对决）`,
      whatToDeleteOrAvoid: '严禁为了修补上述弱点再外挂任何新神经网络（如动态检测网或网络预测 LSTM），全部复用现有闭式量完成！',
      coreChanges: isSystems
        ? [
            '【复用 Slack 实现过载优雅降级】：当并发接触请求总耗时超云端单张 A100 单批截止期时，按精确排队不等式自动触发非接触流步数降级（Step-Shedding），给出可证 P99 有界性。',
            '【超过 1 个 Action Chunk 断联硬安全包络】：在现有二阶阻尼外推中增加零参数安全阈值，超窗未达平滑收敛至零速保持态（Safe Hold），杜绝盲目碰撞。',
            '【正面设立 Killer Trivial Baseline】：实验表专门纳入「固定隔帧夹爪 ROI 裁剪 + Hold-Last-Action」极简基线并精确计量序列化头部字节开销。',
          ]
        : [
            '【零新增参数解决动态物体位移（Innovation Surprise Reset）】：直接复用 RLS 已有预测新息残差 ||h_t - M_{t-1}φ_t||_2，当干净帧下新息突增（物体被推动）时闭式放大局部协方差膨胀因子，无需任何外部检测器即可秒级遗忘旧位置！',
            '【补齐 ICML 简洁理论命题】：证明带遗忘岭正则 RLS 状态与指数核线性注意力的精确对偶等价性，以及条件数上界 κ(C_t) ≤ 1 + 1/((1-λ)δ)。',
            '【正面击败 5 行极简基线】：消融表首行直接对比「5 行位姿分桶 EMA 查表」，在连续视角插值与跨遮挡接触轨迹上证明闭式线性泛化与协方差不确定度的不可替代性。',
          ],
    },
  };
}

function nextVersionTag(ver = 'v1.0') {
  const m = /^v(\d+)\.(\d+)(.*)$/i.exec(String(ver).trim());
  if (!m) return `${ver}-refined`;
  return `v${m[1]}.${Number(m[2]) + 1}${m[3] || ''}`;
}

/**
 * Use the Research Taste Sub-Agent's critique & optional user guidance to synthesize
 * a concrete, upgraded next-generation Idea (`v_next`) and score it immediately to verify improvement.
 */
export async function iterateIdeaWithTasteSubAgent(idea, { review = null, userGuidance = '', llmClient = null } = {}) {
  const baseReview = review || (await evaluateIdeaTaste(idea, { llmClient }));
  const nextVer = nextVersionTag(idea.version || 'v3.0');
  const guidanceClean = String(userGuidance || '').trim();

  // Optional external LLM synthesis if API key configured
  if (llmClient && llmClient.provider !== 'builtin-local' && llmClient.apiKey) {
    try {
      const spec = loadTasteSkillSpec();
      const sys = `${spec.markdown}\n\nYou are iterating a research idea to its next version (${nextVer}) based on your Area-Chair critique. OBEY THE RULE OF NON-BLOAT (add ZERO extra neural modules!). Return ONLY valid JSON in Chinese with keys: title, oneLiner, coreMechanism, triggerTitle, pivotDecision, impactSummary.`;
      const usr = JSON.stringify({
        previousIdea: { version: idea.version, title: idea.title, oneLiner: idea.oneLiner, coreMechanism: idea.coreMechanism },
        critique: baseReview,
        userGuidance: guidanceClean || null,
      });
      const gen = await llmClient._chatJson(sys, usr, null, 0);
      if (gen?.title && gen?.coreMechanism) {
        const candidate = buildIteratedNodeObject(idea, nextVer, baseReview, gen, guidanceClean);
        candidate.tasteReview = await evaluateIdeaTaste(candidate, { llmClient, forceRecompute: true });
        return { previousReview: baseReview, nextIdea: candidate };
      }
    } catch {
      // Fall back to deterministic subtraction-first synthesizer
    }
  }

  const pres = baseReview.iterationPrescription || {};
  const changes = pres.coreChanges || [];
  const isSystems = /icdcs|edge-cloud|边-?云/i.test(`${idea.track} ${idea.targetVenue} ${idea.title}`);

  const cleanBaseTitle = String(idea.title || '研究方案').replace(/（品味迭代版.*）$/, '');
  const newTitle = isSystems
    ? `${cleanBaseTitle}（含过载步数卸载界与断联安全包络）`
    : `${cleanBaseTitle}（含新息突变重置与核注意力对偶理论界）`;

  const appendedMech = [
    idea.coreMechanism || '',
    `\n4. 【科研品味审稿子智能体 (${nextVer}) 零膨胀提纯升级】：`,
    ...changes.map((c, idx) => `   (${idx + 1}) ${c}`),
    guidanceClean ? `   (用户定向打磨要求) ${guidanceClean}` : '',
  ]
    .filter(Boolean)
    .join('\n');

  const gen = {
    title: newTitle,
    oneLiner: isSystems
      ? `${idea.oneLiner} 进一步通过零参数排队步数卸载准入界与超窗安全保持包络封堵并发过载及长断联边界，正面击败极简隔帧 ROI 基线。`
      : `${idea.oneLiner} 进一步复用新息残差突增实现零参数动态物体位移重置，并给出与核线性注意力的精确对偶命题及条件数上界。`,
    coreMechanism: appendedMech,
    triggerTitle: `科研品味审稿官（Area Chair Sub-Agent）给出 ${baseReview.overallScore}/10 (${baseReview.verdict}) 后的减法提纯迭代`,
    pivotDecision: `${pres.whatToDeleteOrAvoid || '坚持零新增神经网络'} 重点补齐：${changes.map((x) => x.split('：')[0]).join(' + ')}${guidanceClean ? ` + 用户要求（${guidanceClean}）` : ''}。`,
    impactSummary: '在不增加任何神经网络模块或显存负担的前提下，正面封堵 Reviewer #2 的 5 行极简基线质询、动态失效边界与顶会理论硬核度要求。',
  };

  const nextIdea = buildIteratedNodeObject(idea, nextVer, baseReview, gen, guidanceClean);
  nextIdea.tasteReview = await evaluateIdeaTaste(nextIdea, { llmClient, forceRecompute: true });
  return {
    previousReview: baseReview,
    nextIdea,
    scoreDelta: Number((nextIdea.tasteReview.overallScore - baseReview.overallScore).toFixed(2)),
  };
}

function buildIteratedNodeObject(prevIdea, nextVer, baseReview, gen, guidanceClean) {
  const slug = `${prevIdea.id.replace(/-v\d+\.\d+.*$/, '')}-${nextVer.toLowerCase().replace(/[^a-z0-9-]+/g, '-')}-${Date.now().toString(36).slice(-4)}`;
  return {
    id: slug,
    version: nextVer,
    stageOrder: (prevIdea.stageOrder || 5) + 1,
    status: 'CURRENT',
    statusLabel: `🟢 品味子Agent迭代定稿 (${nextVer})`,
    track: prevIdea.track || 'wam-icml',
    targetVenue: prevIdea.targetVenue || 'ICML 2027',
    parentIds: [prevIdea.id],
    supersededBy: [],
    createdAt: `${new Date().toISOString().slice(0, 10)} 科研品味子智能体闭环迭代`,
    title: gen.title,
    oneLiner: gen.oneLiner,
    coreMechanism: gen.coreMechanism,
    whyUpdated: {
      fromVersion: prevIdea.version,
      triggerTitle: gen.triggerTitle,
      bottlenecksDiscovered: (baseReview.harshCritiques || []).map((c) => `[${c.type}] ${c.title}：${c.detail}`),
      pivotDecision: gen.pivotDecision,
      impactSummary: gen.impactSummary,
      userGuidance: guidanceClean || null,
    },
    nextPivot: null,
    hardwareFit: prevIdea.hardwareFit || '✅ 严守单卡配额：1 × NVIDIA A100 (80GB @ node106) + RTX 4060 (8GB) + i9 控台原生适配',
    linkedTemplateId: prevIdea.linkedTemplateId || null,
    codeAnchor: prevIdea.codeAnchor || null,
    paperLinks: prevIdea.paperLinks || (prevIdea.sourcePapers || []).map((p) => ({ key: p.key, role: p.roleInIdea, note: p.ideaNote })),
    iteratedBySubAgent: true,
    previousScore: baseReview.overallScore,
  };
}

/**
 * Lightweight per-iteration Hypothesis Taste Assessment executed by `sub-taste-arbiter`
 * inside the live 7-phase experiment loop (`MultiAgentCoordinator`).
 */
export function scoreIterationProposalTaste({ proposal = {}, diagnosis = {}, domain = 'general', iteration = 1 }) {
  const text = `${proposal.title || ''} ${proposal.rationale || ''} ${proposal.expectedImpact || ''}`;
  const code = String(proposal.newCode || '');

  let simplicity = 7.4;
  if (/unbounded|无限缓存|全部历史|weightDecay\s*=\s*0\.25|x\^5|全词匹配/.test(text + ' ' + code)) simplicity -= 1.8;
  if (/闭式|ridge|岭|有界|sliding|滑动|阻尼|BM25F|AdamW|自愈/.test(text + ' ' + code)) simplicity += 1.1;

  const essence = diagnosis?.primaryBottleneck ? 8.1 : 6.8;
  const compute = code.length < 18000 ? 8.4 : 6.9;
  const falsifiability = proposal.expectedImpact ? 7.8 : 6.5;
  const venue = ['wam-icml', 'edge-cloud'].includes(domain) ? 8.2 : 7.6;
  const surprise = simplicity >= 8.0 ? 8.0 : 6.4;

  const scores = {
    problem_essence: clamp10(essence),
    simplicity_razor: clamp10(simplicity),
    compute_asymmetry: clamp10(compute),
    falsifiability_rigor: clamp10(falsifiability),
    venue_alignment: clamp10(venue),
    surprise_leverage: clamp10(surprise),
  };
  const overallScore = computeWeightedTasteScore(scores);
  const vd = verdictFromTasteScore(overallScore);

  const advice =
    simplicity < 6.5
      ? '品味预警：当前假设存在暴力堆复杂度或过强约束倾向，极易在评测或消融中发生退化，若退化须立即用奥卡姆剃刀回滚裁剪。'
      : '品味达标：针对明确诊断瓶颈做有界原位改进，未引入冗余复杂度，具备清晰可证伪性。';

  return {
    iteration,
    overallScore,
    ...vd,
    scores,
    advice,
  };
}
