import { ResearchMemoryStore } from './memory.mjs';
import { enrichReferenceMetadata, getPaperByKey, listAllLiterature } from './curatedLiterature.mjs';

/**
 * Structured Idea Evolution & Literature Provenance Catalog.
 *
 * Captures:
 *   1. Current Active Ideas (`status: 'CURRENT'`) vs Historical / Pivoted / Superseded Ideas (`'REJECTED' | 'SUPERSEDED'`).
 *   2. Explicit pivot rationale (`whyUpdated` & `nextPivot`) explaining *why* we updated each idea along the timeline.
 *   3. Exact source paper provenance (`sourcePapers`) hydrated with Top-Conference Venue badges and
 *      Big-Tech / Top-University / Famous-Lab tags from `curatedLiterature.mjs`.
 *   4. Live Run Hypothesis Evolution (`buildRunIdeaEvolution`) turning any closed-loop run's iterations
 *      into a clickable micro-idea evolution timeline.
 */

const RAW_IDEA_NODES = [
  {
    id: 'idea-v1.0-pretrain-wam',
    version: 'v1.0',
    stageOrder: 1,
    status: 'REJECTED',
    statusLabel: '已否决转向 (算力壁垒)',
    track: 'dual-root',
    targetVenue: '早期探索设想（已放弃）',
    parentIds: [],
    supersededBy: ['idea-v1.1-addon-stacking'],
    createdAt: '2026-12-07 阶段一：初始方向调研',
    title: '端到端微调大规模视频世界动作模型（14B 视频底座全参 / 大规模后训练）',
    oneLiner: '最初设想直接收集/合成海量机械臂轨迹，在 14B 级开源视频生成底座上联合微调未来帧预测与动作解码器。',
    coreMechanism:
      '沿用大厂标准预训练-后训练路线：对 Wan2.1-14B 或同级视频 Diffusion Transformer 进行跨任务机器人视频微调，同时联合训练逆动力学动作策略头。',
    whyUpdated: {
      fromVersion: '立项起点 (v0)',
      triggerTitle: '具身智能从静态 VLA 迈向具备物理预测能力的 World Action Model (WAM)',
      bottlenecksDiscovered: [
        '传统静态视觉编码器（CLIP/SigLIP）缺乏三维物理动态与未来接触预测能力（VPP / DreamGen 共同指出）。',
      ],
      pivotDecision: '切入极具潜力的 Video World Model → Action Policy 赛道。',
      impactSummary: '锁定了 2026–2027 具身智能最热门的 WAM 大方向，但尚未找到适合单卡/中小团队的不对称切入点。',
    },
    nextPivot: {
      toVersion: 'v1.1',
      reasonTitle: '为什么放弃 v1.0？—— 正面撞车大厂算力军备竞赛，单卡完全不可行',
      reasons: [
        '算力硬约束：微调百亿级视频扩散底座动辄需要 32~128 张 H100 跑数千 GPU 小时，单张 RTX 5090 (32GB) 连 14B BF16 激活加优化器状态都放不下。',
        '生态位重叠：NVIDIA GEAR Lab (DreamGen/Cosmos)、Google DeepMind (Genie)、Physical Intelligence (π0) 正在重金投入训练侧规模定律，跟随微调毫无学术辨识度。',
        '战略转向：决定 100% 冻结预训练视频世界模型权重，将主战场全面转移到大厂尚未解决的「测试期（Test-Time）流式闭环推理瓶颈」！',
      ],
    },
    hardwareFit: '❌ 不匹配现有硬件（需多机 8×H100 80GB 集群，已被否决）',
    linkedTemplateId: null,
    codeAnchor: null,
    paperLinks: [
      {
        key: 'jang2025dreamgen',
        role: '反面算力警示 & 物理底座佐证',
        note: '证明视频世界模型泛化极强，但其重度微调与批量合成路线在大厂算力之外难以复制，促使我们转向冻结底座的推理侧创新。',
      },
      {
        key: 'bruce2024genie',
        role: '交互式世界模型奠基',
        note: '11B 世界模型虽能动作可控生成，但推理帧率远达不到真实机器人高频闭环要求，暴露出推理侧的核心研究空白。',
      },
      {
        key: 'wan2025wan',
        role: '开源视频底座选型',
        note: '提供 1.3B（显存友好）与 14B 开源权重，提示我们应直接冻结复用其 1.3B/FP8 底座而非重训。',
      },
    ],
  },

  {
    id: 'idea-v1.1-addon-stacking',
    version: 'v1.1',
    stageOrder: 2,
    status: 'SUPERSEDED',
    statusLabel: '历史过渡版 (存在臃肿隐患)',
    track: 'dual-root',
    targetVenue: 'ICML 2027 早期草案（已重构）',
    parentIds: ['idea-v1.0-pretrain-wam'],
    supersededBy: ['idea-v2.0-inplace-rls-folding'],
    createdAt: '2026-12-07 阶段二：转向推理侧外接插件',
    title: '冻结视频底座 + 外挂旁路记忆小网络、独立不确定度评估网与长窗 KV Cache',
    oneLiner: '不动底座权重，在推理侧保留长历史滑动窗口 KV Cache，并额外外挂一个在线梯度记忆 MLP 与一个不确定度评估小网络。',
    coreMechanism:
      '为了解决流式执行时的手腕遮挡失忆与固定去噪步数慢两个问题，在原模型外围串联：① 长帧历史 KV 缓存；② 基于在线 SGD 的 TTT-MLP 旁路记忆模块；③ 预测接触难度的独立评估头。',
    whyUpdated: {
      fromVersion: 'v1.0',
      triggerTitle: '彻底摆脱重训大模型算力泥潭，确立「冻结底座 · 纯推理侧改造」路线',
      bottlenecksDiscovered: [
        'v1.0 训练视频底座成本过高，而开源 WAM（如 VPP）在测试期流式运行时存在遮挡失忆、长序列显存膨胀与固定步数慢三大硬伤。',
      ],
      pivotDecision: '100% 冻结视频底座，改为在推理期（Test-Time）外挂模块增强记忆与动态步数控制。',
      impactSummary: '单张消费级旗舰卡即可开展研究，但外围叠加多个模块带来了严重的“系统臃肿”新问题。',
    },
    nextPivot: {
      toVersion: 'v2.0',
      reasonTitle: '为什么更新掉 v1.1？—— 拒绝「你外接、别人也外接」的臃肿缝合怪架构！',
      reasons: [
        '架构臃肿（Frankenstein 审稿风险）：在保留长窗 KV Cache 的同时再叠记忆网 + 评估网，参数与延迟层层累加，不仅工程笨重，投 ICML 也会被批为“A+B+C 拼凑”。',
        '长窗 KV 显存/延迟随帧数线性爆炸：在沙箱第 2 轮实验中，无界历史缓存直接触发显存惩罚熔断（METRIC_REGRESSION）。',
        '内循环在线 SGD 抖动与低效：MIT & Adobe 的 LaCT (ICLR 2026) 指出逐帧小批量在线梯度更新在 GPU 上利用率不足 5%，且学习率微调极易引起机械臂动作高频抖动。',
      ],
    },
    hardwareFit: '⚠️ 单张 RTX 5090 可跑，但长序列 KV Cache 与多层旁路外挂会蚕食并发 Batch 显存',
    linkedTemplateId: 'icml2027-streaming-wam-inference',
    codeAnchor: 'workspaces/icml2027-streaming-wam-inference/streaming_wam_engine.mjs',
    paperLinks: [
      {
        key: 'sun2024ttt',
        role: '测试时快权重核心启发',
        note: '启发把历史信息压进动态快权重，但其内循环梯度步在低延迟控制回路里存在步长超参敏感问题。',
      },
      {
        key: 'dalal2025oneminute',
        role: '视频 DiT + TTT 先驱对照',
        note: '证明短窗口配合快权重能维持长视频一致性，但其 TTT-MLP 仍需离线微调视频骨干。',
      },
      {
        key: 'zhang2025lact',
        role: '推翻细粒度 SGD 的关键论据',
        note: '揭示逐帧小步梯度型 TTT 的硬件低效（<5% FLOPs），直接推动我们转向免梯度闭式矩阵递推（RLS）。',
      },
    ],
  },

  {
    id: 'idea-v2.0-inplace-rls-folding',
    version: 'v2.0',
    stageOrder: 3,
    status: 'SUPERSEDED',
    statusLabel: '核心突破版 (已进一步补齐双档特征路由)',
    track: 'wam-icml',
    targetVenue: 'ICML 2027 核心算子成型',
    parentIds: ['idea-v1.1-addon-stacking'],
    supersededBy: ['idea-v2.1-two-tier-rerouting'],
    createdAt: '2026-12-08 阶段三：原位状态折叠瘦身',
    title: '同槽位原位状态折叠：2 帧局部 KV + O(1) 闭式岭正则 RLS 快权重（一核两用反瘦身）',
    oneLiner: '不是往外叠插件，而是直接砍掉肥胖的长历史 KV Cache，原位替换为固定 ~12MB 的闭式 RLS 矩阵，并用同一个协方差标量同时驱动遮挡修复与自适应去噪步数。',
    coreMechanism:
      '① 砍掉 O(T) 长窗 KV，仅留初始锚点帧 + 2 帧局部滑动窗口；② 用带遗忘因子 λ 与 Tikhonov 岭正则 δI 的 Sherman-Morrison 闭式 RLS 矩阵 M_t 原位记住三维位姿到干净潜特征的映射（0 新增训练参数）；③ 直接复用 RLS 自带的预测协方差标量 u_t = φ_t^T C_t φ_t（<0.05ms）同时充当遮挡门控和接触态去噪步数调度器。',
    whyUpdated: {
      fromVersion: 'v1.1',
      triggerTitle: '从「外挂堆叠（变胖）」跃迁为「原位替换与状态折叠（整体反而瘦身）」',
      bottlenecksDiscovered: [
        'v1.1 外挂多个独立小网络既拖慢推理又缺乏统一数学核；同时无正则的原始 RLS 在持续遗忘下会出现协方差风车发散（被风控官 CR-RLS-NOREG 精准拦截）。',
      ],
      pivotDecision: '确立「加 1 个极薄闭式算子，替掉原模型最肥的长 KV Cache」+「单一协方差核同时解决记忆门控与步数分配」。',
      impactSummary: '长程状态显存从 O(T) 降为 O(1) 常数（~12MB），0 微调即可原位接入现成 WAM，彻底消除“缝合怪”质疑。',
    },
    nextPivot: {
      toVersion: 'v2.1',
      reasonTitle: '为什么从 v2.0 升级到 v2.1？—— 发现视频深层纹理偏置 & 明确「0 微调 vs 微调动作头」边界',
      reasons: [
        '深层像素纹理偏置：深入对比 Stanford UVA (RSS 2025) 与 VPP (ICML 2025) 后发现，视频扩散最末层特征过度编码光影纹理，而精细接触几何藏在浅/中去噪层。',
        '明确动作头适配边界：需要清晰划分什么时候「完全 0 微调直接原位接入」（同层特征坐标系不变），什么时候「1~2h 轻量微调薄动作头」（跨层特征重路由）。',
      ],
    },
    hardwareFit: '✅ 单张 RTX 5090 (32GB) 极度宽裕，状态开销恒定 ~12MB',
    linkedTemplateId: 'icml2027-streaming-wam-inference',
    codeAnchor: 'workspaces/icml2027-streaming-wam-inference/streaming_wam_engine.mjs',
    paperLinks: [
      {
        key: 'behrouz2025titans',
        role: '长短期双尺度耦合启发',
        note: '借鉴短期精确注意力 + 长期带遗忘记忆的分工，但我们将需预训练的神经记忆替换为零训练参数的闭式 RLS。',
      },
      {
        key: 'xiao2024streamingllm',
        role: '锚点帧 + 极短局部 KV 依据',
        note: '支撑保留初始锚点帧与 2 帧短滑动窗口以稳定注意力分布，滑出帧不再丢弃而是折叠进 RLS 矩阵。',
      },
      {
        key: 'haykin2014adaptive',
        role: '闭式 RLS 与正则有界性理论',
        note: '提供 Sherman-Morrison 秩-1 更新、遗忘因子与 Tikhonov 岭正则防协方差爆炸的严格数学证明。',
      },
    ],
  },

  {
    id: 'idea-v2.1-two-tier-rerouting',
    version: 'v2.1',
    stageOrder: 4,
    status: 'SUPERSEDED',
    statusLabel: '双轨拆分前整合版 (已正交拆分为 v3.0 双篇)',
    track: 'dual-root',
    targetVenue: '拆分前单篇大综合方案',
    parentIds: ['idea-v2.0-inplace-rls-folding'],
    supersededBy: ['idea-v3.0-icml-active', 'idea-v3.0-icdcs-active'],
    createdAt: '2026-12-08 阶段四：补齐双档动作头路由与边云场景',
    title: '双档特征重路由（0 微调原位接入 + 1~2h 跨层校准）耦合边-云无线协同推理',
    oneLiner: '补齐了「0 微调单层原位修复 + 轻量微调跨层几何重路由」两档实验设计，但最初尝试把算法推导与边云无线调度塞进同一篇论文。',
    coreMechanism:
      '同时包含潜空间闭式 RLS 状态折叠、跨去噪层无偏几何特征路由，以及云端 GPU 与边缘机械臂之间的无线传输与截止期调度。',
    whyUpdated: {
      fromVersion: 'v2.0',
      triggerTitle: '攻克视频生成深层纹理偏置，并厘清推理侧接入对动作头的零侵入/轻校准两档范式',
      bottlenecksDiscovered: [
        '单看视频模型最深层特征在精细插孔/接触阶段仍有微小几何漂移；同时真实机械臂（如 RTX 4060 8GB 边缘端）本地算力装不下完整视频世界模型+多路并发。',
      ],
      pivotDecision: '设计 Tier-1（0 微调同层残差修复）+ Tier-2（冻结底座、5090 单卡 1~2h 轻量微调跨层投影动作头），并引入边云切分架构。',
      impactSummary: '算法上限与真实物理部署闭环全部打通，但单篇论文承载两个领域的贡献会导致审稿焦点失焦。',
    },
    nextPivot: {
      toVersion: 'v3.0-A & v3.0-B',
      reasonTitle: '为什么拆分为当前定稿的 v3.0 双轨 Idea？—— 契合不同顶会审美 + 榨干三机异构硬件红利！',
      reasons: [
        '顶会审稿口味正交：ICML 审稿人看重闭式状态折叠的数学优雅性、O(1) 复杂度界与 LIBERO/CALVIN 严格消融；系统顶会（ICDCS）看重无线抖动、P99 尾延迟违约率、带宽削减率与多租户 GPU 动态批调度。',
        '完美匹配现有三台真机：1× RTX 5090 (32GB) 当云端推理服务器 + FOOL (RTX 4060 8GB) 当边缘机械臂控制器 + DESKTOP-6TPL87K (i9-14900) 当闭环调度与仿真控台。',
        '零重叠双发双保险：2027 年 1 月中下旬先后冲刺 IEEE ICDCS 2027 (01-13 AoE) 与 ICML 2027 (01-22 AoE)，两篇论文问题定义、公式与评测指标完全正交！',
      ],
    },
    hardwareFit: '✅ 直接催生「5090 云端 + 4060 边缘端 + i9 控台」黄金异构实验床',
    linkedTemplateId: 'icml2027-streaming-wam-inference',
    codeAnchor: 'workspaces/icml2027-streaming-wam-inference/streaming_wam_engine.mjs',
    paperLinks: [
      {
        key: 'hu2024vpp',
        role: 'Tier-1 零微调原位接入基座',
        note: '开源现成 WAM 权重，不改变第 L 层特征坐标系即可验证 0 微调即插即用收益。',
      },
      {
        key: 'li2025uva',
        role: 'Tier-2 跨层去偏路由启发',
        note: '证明跳过冗余像素纹理、直取几何运动潜表征能兼顾精度与实时控制速度。',
      },
      {
        key: 'black2024pi0',
        role: '云端慢骨干 + 边缘快动作专家分界',
        note: '50Hz 独立轻量 Action Expert 天然适合放在边缘端 4060 运行，重骨干留在云端 5090。',
      },
    ],
  },

  {
    id: 'idea-v3.0-icml-active',
    version: 'v3.0-A',
    stageOrder: 5,
    status: 'CURRENT',
    statusLabel: '🟢 目前主攻 Idea · 算法主线',
    track: 'wam-icml',
    targetVenue: 'ICML 2027（截稿 2027-01-22 AoE）',
    parentIds: ['idea-v2.1-two-tier-rerouting'],
    supersededBy: [],
    createdAt: '2026-12-08 定稿执行中（多智能体沙箱已跑通 7 轮无崩溃）',
    title: '流式世界动作模型（Streaming WAM）的原位闭式 RLS 状态折叠与协方差引导自适应推理',
    oneLiner: '在 100% 冻结视频世界模型底座的前提下，用固定 O(1) 大小的闭式岭正则 RLS 快权重原位替代长窗 KV Cache，并以同一协方差不确定度统一驱动遮挡残差补全与接触自适应去噪步数。',
    coreMechanism:
      '1. 【同槽位原位折叠瘦身】：保留初始锚点帧 + 2 帧极短局部 KV，将滑出窗口的干净潜特征通过 Sherman-Morrison 秩-1 闭式 RLS（遗忘因子 λ=0.985, Tikhonov 岭正则 δI）压缩进恒定 ~12MB 快权重矩阵 M_t，长序列状态显存由 O(T) 降为 O(1)。\n' +
      '2. 【一核两用零冗余参数】：直接读取 RLS 逆协方差吐出的解析不确定度标量 u_t = φ(θ_t)^T C_t φ(θ_t)，既作为手腕遮挡时的同分布特征补全门控 h̃_t = c_t h_t + (1-c_t) M_t φ_t，又作为自由空间（1~2 步）到精细接触（4~6 步）的自适应去噪步数控制器。\n' +
      '3. 【双档动作头实验体系】：主表同时提供「档位 1：0 微调原位接入现成 WAM（不改特征坐标系，零侵入）」与「档位 2：冻结视频底座，在单张 5090 上 1~2h 轻量校准跨层（浅/中几何 + 深层语义）薄投影动作头」。',
    whyUpdated: {
      fromVersion: 'v2.1',
      triggerTitle: '剥离网络通信耦合，锻造纯正、自洽、反臃肿的 ICML 机器学习核心算法论文',
      bottlenecksDiscovered: [
        '解决了早期方案“外挂叠罗汉变臃肿”、“内循环 SGD 步长抖动”、“无正则 RLS 协方差发散”以及“视频深层像素纹理偏置”四大核心痛点。',
      ],
      pivotDecision: '将整篇论文凝聚在单一数学核（Ridge-Regularized Closed-Form RLS Fast Weights & Covariance Uncertainty）之上，所有组件共享同一状态矩阵，0 新增可训练旁路评估网。',
      impactSummary: '在内置流式 WAM 评测基准上，综合得分（composite_score）由基线 0.1290 跃升至 0.7869（+510%），全程 0 崩溃，状态内存严格恒定 O(1)。',
    },
    nextPivot: null,
    hardwareFit: '✅ 单张 RTX 5090 (32GB, 原生 FP8/BF16) 即可独立跑完 1.3B~5B 冻结底座 + LIBERO/CALVIN 全部主实验与消融',
    linkedTemplateId: 'icml2027-streaming-wam-inference',
    codeAnchor: 'workspaces/icml2027-streaming-wam-inference/streaming_wam_engine.mjs',
    paperLinks: [
      {
        key: 'hu2024vpp',
        role: '核心基线 & 0 微调接入宿主',
        note: 'ICML 2025 Spotlight (清华 IIIS / UC Berkeley)，直接在其预测视觉表征层做原位闭式状态折叠对比。',
      },
      {
        key: 'li2025uva',
        role: '跨层几何去偏理论支撑',
        note: 'RSS 2025 (Stanford)，支撑跳过高频像素纹理、重路由中浅层接触几何特征的设计。',
      },
      {
        key: 'sun2024ttt',
        role: '测试时快权重核心对照基线',
        note: 'ICML 2025 Spotlight (Stanford / Berkeley / UCSD / Meta FAIR)，在同槽位对比我们的闭式 RLS 与其在线 SGD TTT。',
      },
      {
        key: 'dalal2025oneminute',
        role: '视频扩散短窗 + 快权重先驱',
        note: 'CVPR 2025 (NVIDIA / Stanford / Berkeley)，我们相比其 TTT-MLP 省去了昂贵的视频骨干微调且单步更新亚毫秒级。',
      },
      {
        key: 'zhang2025lact',
        role: '硬件效率与大块延迟对照',
        note: 'ICLR 2026 (MIT / Adobe)，论证为何逐帧闭环机器人不能攒大 Chunk，凸显秩-1 闭式 RLS 的低延迟优势。',
      },
      {
        key: 'behrouz2025titans',
        role: '长短期双尺度记忆对照',
        note: 'NeurIPS 2025 (Google Research)，实现免预训练的测试时双尺度空间记忆替代。',
      },
      {
        key: 'wan2025wan',
        role: '冻结开源视频世界底座',
        note: '阿里通义实验室旗舰开源 Wan2.1-1.3B，单张 5090 显存占用极低。',
      },
    ],
  },

  {
    id: 'idea-v3.0-icdcs-active',
    version: 'v3.0-B',
    stageOrder: 5,
    status: 'CURRENT',
    statusLabel: '🟢 目前主攻 Idea · 系统副线',
    track: 'edge-cloud',
    targetVenue: 'IEEE ICDCS 2027（截稿 2027-01-13 AoE）',
    parentIds: ['idea-v2.1-two-tier-rerouting'],
    supersededBy: [],
    createdAt: '2026-12-08 定稿执行中（多智能体沙箱已跑通 6 轮无崩溃）',
    title: '截止期感知的边-云协同流式 WAM 实时推理系统：显著性潜块传输、Slack-EDF 批调度与阻尼推测外推',
    oneLiner: '把重型视频世界底座留在云端 RTX 5090 集中动态组批，边缘机械臂端（RTX 4060 8GB）彻底卸下视频大模型包袱，仅跑极薄动作专家与物理阻尼推测外推回路。',
    coreMechanism:
      '1. 【动作显著性引导增量潜块上行（Saliency Latent Patching）】：仅上传机械臂末端夹爪交互区与高运动变化区的压缩潜块，静态背景复用云端锚点缓存，无线带宽削减 >75%。\n' +
      '2. 【云端相位感知 Slack-EDF 自适应批调度】：在单张云端 RTX 5090 (32GB) 服务多台并发机械臂时，按接触紧迫度计算剩余截止期裕度（Slack），紧急接触态优先窄批抢占保 P99 SLO，自由移动态宽批合并榨干 GPU 吞吐。\n' +
      '3. 【边缘端二阶物理阻尼推测外推（Damped Speculative Rollout）】：网络突发抖动或云端响应未达时，本地 4060 在动作块环形缓冲区上执行带指数速度衰减与安全力矩限幅的平滑外推，彻底消除急停抽搐与环缓越界崩溃。',
    whyUpdated: {
      fromVersion: 'v2.1',
      triggerTitle: '独立成篇冲击分布式系统旗舰会议 IEEE ICDCS 2027，让边缘机器人端彻底“减负瘦身”',
      bottlenecksDiscovered: [
        '边缘端板载 GPU（如 8GB 4060 Laptop）无法同时高帧率跑十亿级视频扩散模型与高频控制；而朴素全帧上云面临带宽拥塞、FIFO 排队饿死接触态请求、以及断网急停三大系统故障。',
      ],
      pivotDecision: '围绕「云端 5090 集中算力 + 边缘 4060 极致轻量化 + 网络/调度/控制跨层协同」构建纯正分布式具身系统论文。',
      impactSummary: '在内置多机械臂网络抖动 Trace 基准上，系统 SLO 综合得分（system_slo_score）由基线 0.1771 跃升至 0.7241（+309%），风控官前置拦截并自愈负模越界隐患，全程 0 崩溃。',
    },
    nextPivot: null,
    hardwareFit: '✅ 真机完美闭环：RTX 5090 (32GB) 云端多并发组批服务器 ↔ FOOL (RTX 4060 8GB) 边缘机械臂客户端 ↔ i9-14900 压测与监控台',
    linkedTemplateId: 'icdcs2027-edge-cloud-wam',
    codeAnchor: 'workspaces/icdcs2027-edge-cloud-wam/edge_cloud_scheduler.mjs',
    paperLinks: [
      {
        key: 'kang2017neurosurgeon',
        role: '边云模型切分奠基文献',
        note: 'ACM ASPLOS 2017 (Univ. of Michigan)，我们将静态 CNN 层切分推进到流式 WAM 的「视频潜空间 ↔ 动作专家」切分。',
      },
      {
        key: 'ichnowski2022fogros2',
        role: '云雾协同机器人系统先驱',
        note: 'IEEE ICRA 2023 (UC Berkeley AUTOLab / BAIR)，在其全帧 ROS2 卸载基础上引入面向 WAM 潜空间显著性的增量压缩。',
      },
      {
        key: 'kwon2023vllm',
        role: '云端有界状态槽与连续组批',
        note: 'ACM SOSP 2023 (UC Berkeley Sky Lab / UCSD)，启发云端 5090 多机械臂有界 KV 状态池管理。',
      },
      {
        key: 'crankshaw2016clipper',
        role: '延迟 SLO 自适应批大小控制',
        note: 'USENIX NSDI 2017 (UC Berkeley RISELab)，我们将均质延迟批调度扩展为区分机械臂接触相位的 Slack-EDF 抢占批调度。',
      },
      {
        key: 'xiao2024streamingllm',
        role: '流式锚点 + 有界窗口缓存',
        note: 'ICLR 2024 (MIT HAN Lab / Meta AI / CMU)，支撑云端每台机械臂会话维持恒定显存水位。',
      },
      {
        key: 'black2024pi0',
        role: '边缘端轻量高频动作专家依据',
        note: 'RSS 2025 (Physical Intelligence)，支撑将 50Hz 轻量动作解码器部署在边缘 4060 本地。',
      },
    ],
  },

  {
    id: 'idea-ml-active',
    version: 'v1.0-ML',
    stageOrder: 6,
    status: 'CURRENT',
    statusLabel: '🟢 基准验证赛道 · 机器学习优化',
    track: 'ml',
    targetVenue: '闭环沙箱基准赛道 A (ML Optimization)',
    parentIds: [],
    supersededBy: [],
    createdAt: '内置自动化科研验证基线',
    title: '病态尺度非线性回归的闭环特征标准化、多项式/傅里叶基扩展与解耦正则 AdamW 优化',
    oneLiner: '验证多智能体系统从欠拟合线性基线出发，自主完成 Z-Score 标准化、非线性交叉基构造、步长防爆自愈与过强正则回滚的完整科学闭环。',
    coreMechanism:
      '依次通过输入特征零均值单位方差标准化改善条件数 → 构造二阶交叉与周期傅里叶基函数打破线性表达瓶颈 → 风控官前置修复过大步长防 float64 溢出 → 引入 Adam 一二阶自适应矩、解耦权重衰减与余弦退火收敛。',
    whyUpdated: {
      fromVersion: '原始欠拟合线性基线 (val_mse = 62.89)',
      triggerTitle: '多智能体根据最差样本残差结构逐轮自主演进假设，并通过 Git Ratchet 自动剔除过强正则退化',
      bottlenecksDiscovered: [
        '原始特征量纲跨度相差百倍导致梯度震荡；纯线性假设无法拟合交叉项与周期项；盲目加大步长或权重衰减会导致发散或欠拟合。',
      ],
      pivotDecision: '由调研员、诊断专家、工程师、风控审查官闭环协同，6 轮内将验证集 MSE 压低 99.8%（62.8876 → 0.1209）。',
      impactSummary: '完整验证了风控前置自愈（Iter #3 零崩溃）与 Git Ratchet 退化自动回滚（Iter #5 DISCARD 归档）。',
    },
    nextPivot: null,
    hardwareFit: '✅ 任意 CPU（如本机 i9-14900）毫秒级完成全部 6 轮闭环验证',
    linkedTemplateId: 'ml-nano-regression',
    codeAnchor: 'workspaces/ml-nano-regression/model.mjs',
    paperLinks: [
      { key: 'ioffe2015batchnorm', role: '特征标准化改善条件数', note: 'ICML 2015 (Google Research)' },
      { key: 'kingma2014adam', role: '自适应一二阶矩梯度更新', note: 'ICLR 2015 (Univ. of Amsterdam / Toronto)' },
      { key: 'loshchilov2017adamw', role: '解耦权重衰减正则化', note: 'ICLR 2019 (Univ. of Freiburg)' },
      { key: 'loshchilov2016sgdr', role: '余弦退火平滑收敛', note: 'ICLR 2017 (Univ. of Freiburg)' },
    ],
  },

  {
    id: 'idea-ir-active',
    version: 'v1.0-IR',
    stageOrder: 6,
    status: 'CURRENT',
    statusLabel: '🟢 基准验证赛道 · 混合信息检索',
    track: 'ir',
    targetVenue: '闭环沙箱基准赛道 B (Information Retrieval)',
    parentIds: [],
    supersededBy: [],
    createdAt: '内置自动化科研验证基线',
    title: '多字段加权 BM25F 词频饱和、MRF 有序短语邻近度加成与技术同义词软扩展检索排序',
    oneLiner: '验证多智能体系统从朴素词频匹配出发，融合 Microsoft Research BM25F 与 UMass SIGIR MRF 短语依赖，并自动回滚过严布尔过滤退化。',
    coreMechanism:
      '引入逆文档频率平滑与文档长度归一化 BM25 → 升级为标题/标签/正文差异化加权的 BM25F → 叠加马尔可夫随机场（MRF）双词有序短语与窗口邻近度奖励 → 软同义词扩展（自动识别并回滚损害召回率的硬布尔 AND 过滤）。',
    whyUpdated: {
      fromVersion: '朴素扁平词频打分基线 (ndcg5 = 0.8637)',
      triggerTitle: '诊断 Top-5 错排查询样本，针对长文档噪声、标题权重缺失与词组语义割裂逐轮迭代',
      bottlenecksDiscovered: [
        '扁平词频偏向冗长正文而淹没精准标题命中；词袋独立假设无法区分紧邻技术词组与散落单字；硬性全词命中过滤（Iter #3）会误杀同义表述导致召回暴跌。',
      ],
      pivotDecision: '保留 BM25F + MRF 短语邻近度主干，回滚硬布尔过滤并改用低权重技术同义词软扩展，NDCG@5 升至 0.9904。',
      impactSummary: '直观展示多智能体如何通过反事实消融识破“看似合理实则伤召回”的错误 Idea 并迅速转向。',
    },
    nextPivot: null,
    hardwareFit: '✅ 任意 CPU 毫秒级完成全部 4 轮闭环验证',
    linkedTemplateId: 'hybrid-search-ranker',
    codeAnchor: 'workspaces/hybrid-search-ranker/ranker.mjs',
    paperLinks: [
      { key: 'robertson2004bm25f', role: '多字段非线性饱和前加权 BM25F', note: 'ACM CIKM 2004 (Microsoft Research Cambridge)' },
      { key: 'robertson2009bm25', role: '概率相关性与长度归一化理论', note: 'FnTIR 2009 (Microsoft Research / Yahoo! Research)' },
      { key: 'metzler2005mrf', role: '马尔可夫随机场有序短语邻近度', note: 'ACM SIGIR 2005 (UMass Amherst CIIR Lab)' },
    ],
  },
];

function hydrateIdeaNode(node) {
  const sourcePapers = (node.paperLinks || [])
    .map((link) => {
      const paper = getPaperByKey(link.key);
      if (!paper) return null;
      return {
        ...paper,
        roleInIdea: link.role,
        ideaNote: link.note,
      };
    })
    .filter(Boolean);

  return {
    ...node,
    sourcePapers,
  };
}

export function getIdeaCatalog({ track = 'ALL' } = {}) {
  const allNodes = RAW_IDEA_NODES.map(hydrateIdeaNode);
  const filtered =
    !track || track === 'ALL'
      ? allNodes
      : allNodes.filter((n) => {
          if (track === 'wam-icml') return n.track === 'wam-icml' || n.track === 'dual-root';
          if (track === 'edge-cloud') return n.track === 'edge-cloud' || n.track === 'dual-root';
          return n.track === track;
        });

  const currentIdeas = filtered.filter((n) => n.status === 'CURRENT');
  const historicalIdeas = filtered.filter((n) => n.status !== 'CURRENT');
  const allPapers = listAllLiterature({ domain: track === 'ALL' ? 'ALL' : track });

  // Venue & institution summary stats
  const venueSet = new Set();
  const bigTechSet = new Set();
  const univSet = new Set();
  const labSet = new Set();
  for (const p of listAllLiterature()) {
    if (p.venue?.badge) venueSet.add(p.venue.badge);
    for (const ins of p.institutions || []) {
      if (ins.type === 'big-tech') bigTechSet.add(ins.short || ins.name);
      if (ins.type === 'university') univSet.add(ins.short || ins.name);
      if (ins.type === 'lab') labSet.add(ins.short || ins.name);
    }
  }

  return {
    updatedAt: '2026-12-08',
    summary: {
      totalIdeas: allNodes.length,
      currentCount: allNodes.filter((n) => n.status === 'CURRENT').length,
      historicalCount: allNodes.filter((n) => n.status !== 'CURRENT').length,
      totalVerifiedSources: listAllLiterature().length,
      distinctVenues: [...venueSet],
      bigTechOrgs: [...bigTechSet],
      topUniversities: [...univSet],
      famousLabs: [...labSet],
    },
    currentIdeas,
    historicalIdeas,
    timeline: filtered,
    literatureCount: allPapers.length,
  };
}

export function getIdeaById(ideaId) {
  const raw = RAW_IDEA_NODES.find((n) => n.id === ideaId);
  return raw ? hydrateIdeaNode(raw) : null;
}

/**
 * Synthesize the dynamic per-iteration hypothesis evolution chain from a real AutoResearch run directory.
 * Lets the user click into any iteration of an experiment and see:
 *   - What the idea/hypothesis was in Iter #k,
 *   - Whether it is the Current Champion, Historical Superseded Step, or Discarded/Rolled-back Idea,
 *   - WHY the multi-agent loop updated its idea from Iter #(k-1) to Iter #k,
 *   - Which Top-Conf / Big-Tech / Top-Univ papers grounded that iteration.
 */
export function buildRunIdeaEvolution(runDir, liveState = null) {
  const store = new ResearchMemoryStore(runDir);
  const state = liveState || store.readState();
  if (!state) return null;

  const domain = state.domain || 'general';
  const macroCatalog = getIdeaCatalog({
    track: ['wam-icml', 'edge-cloud', 'ml', 'ir'].includes(domain) ? domain : 'ALL',
  });

  const iters = state.iterations || [];
  const steps = [];

  // Iteration 0: Baseline anchor
  steps.push({
    stepId: `${state.runId}-iter-0`,
    iteration: 0,
    version: 'Iter #0 (基线)',
    title: '初始未优化基线代码 (Baseline Anchor)',
    status: state.bestIteration === 0 ? 'CURRENT_CHAMPION' : 'HISTORICAL_BASELINE',
    ratchetDecision: 'BASELINE',
    metricName: state.metricName,
    metricBefore: state.baselineMetric,
    metricAfter: state.baselineMetric,
    deltaText: '基准锚点',
    oneLiner: `在不可变评测脚本 (${state.evalCommand || 'node eval.mjs'}) 上测得初始基线 ${state.metricName} = ${state.baselineMetric}。`,
    whyUpdated: {
      fromVersion: '初始沙箱快照',
      triggerTitle: '建立严格可复现的单一指标 Ratchet 起点',
      diagnosisEvidence: '锁定初始 Git Commit 作为后续改进保留或回滚的客观标尺。',
      pivotDecision: '启动 1 主协调官 + 5 次智能体闭环，进入第 1 轮文献调研与最差样本故障诊断。',
    },
    critiqueSummary: null,
    nextFocus: '扫描目标代码瓶颈并检索领域权威文献提出首个改进 Idea。',
    sourcePapers: [],
  });

  let prevAnalysisFocus = '从初始基线最显著的性能短板切入改进';
  let prevTitle = '初始基线 (Iter #0)';
  let prevDecision = 'BASELINE';

  for (const it of iters) {
    const art = store.readIterationArtifacts(it.iteration) || {};
    const proposal = art.proposal || {};
    const diagnosis = art.diagnosis || {};
    const research = art.research || {};
    const critique = art.critique || null;
    const analysis = art.analysis || {};

    const isChampion = it.iteration === state.bestIteration && it.status === 'KEEP';
    let ideaStatus = 'HISTORICAL_SUPERSEDED';
    if (isChampion) ideaStatus = 'CURRENT_CHAMPION';
    else if (it.status === 'DISCARD') ideaStatus = 'REJECTED_ROLLBACK';
    else if (it.status === 'CRASH') ideaStatus = 'CRASH_ROLLBACK';

    const enrichedPapers = (research.references || []).map((r) => enrichReferenceMetadata(r));

    const bottlenecks = (diagnosis.bottlenecks || []).map((b) => `[${b.area}] ${b.description}`).slice(0, 3);
    const triggerFromPrev =
      prevDecision === 'DISCARD' || prevDecision === 'CRASH'
        ? `上一轮 (${prevTitle}) 触发 ${prevDecision} 被 Git Ratchet 自动回滚，记忆库标记避坑并转向新方向`
        : `在上一轮 (${prevTitle}) 锁定新基线后，诊断专家暴露了下一层瓶颈`;

    const beforeVal = it.metricBefore;
    const afterVal = it.metricAfter;
    let deltaText = '无有效指标';
    if (typeof beforeVal === 'number' && typeof afterVal === 'number') {
      const diff = afterVal - beforeVal;
      const sign = diff >= 0 ? '+' : '';
      deltaText = `${beforeVal.toFixed(5)} → ${afterVal.toFixed(5)} (${sign}${diff.toFixed(5)})`;
    }

    steps.push({
      stepId: `${state.runId}-iter-${it.iteration}`,
      iteration: it.iteration,
      version: `Iter #${it.iteration}`,
      title: proposal.title || it.hypothesisTitle || `第 ${it.iteration} 轮改进假设`,
      status: ideaStatus,
      ratchetDecision: it.status,
      autoRepaired: Boolean(it.autoRepaired || critique?.autoRepaired),
      gitCommitSha: it.gitCommitSha || null,
      gitArchiveRef: it.gitArchiveRef || null,
      metricName: state.metricName,
      metricBefore: beforeVal,
      metricAfter: afterVal,
      deltaText,
      targetFile: proposal.targetFile || (state.editableFiles && state.editableFiles[0]) || '',
      oneLiner: proposal.rationale || it.summary || diagnosis.summary || '',
      expectedImpact: proposal.expectedImpact || '',
      whyUpdated: {
        fromVersion: prevTitle,
        triggerTitle: triggerFromPrev,
        prevCarryoverFocus: prevAnalysisFocus,
        diagnosisSummary: diagnosis.summary || '基于代码静态检查与评测样本误差分布定位瓶颈。',
        bottlenecks,
        pivotDecision: proposal.rationale || '结合调研文献与诊断证据生成针对性补丁。',
      },
      critiqueSummary: critique
        ? {
            verdict: critique.verdict,
            riskScore: critique.riskScore,
            autoRepaired: Boolean(critique.autoRepaired),
            repairNote: critique.repairNote || null,
            summary: critique.summary || '',
          }
        : null,
      outcomeReason:
        analysis.summary ||
        (it.status === 'KEEP'
          ? '指标优于当前最优基线，Git Ratchet 锁定提交并晋升为新基线。'
          : '未能超越当前最优基线，Git Ratchet 自动回滚工作区并归档失败快照供后续轮次避坑。'),
      nextFocus: analysis.nextResearchFocus || '继续根据残差与记忆台账推进下一轮假设。',
      sourcePapers: enrichedPapers,
    });

    prevAnalysisFocus = analysis.nextResearchFocus || prevAnalysisFocus;
    prevTitle = `Iter #${it.iteration}: ${proposal.title || it.hypothesisTitle || ''}`;
    prevDecision = it.status;
  }

  return {
    runId: state.runId,
    title: state.title,
    domain,
    metricName: state.metricName,
    direction: state.direction,
    baselineMetric: state.baselineMetric,
    bestMetric: state.bestMetric,
    bestIteration: state.bestIteration,
    macroLineage: macroCatalog.timeline,
    activeMacroIdeas: macroCatalog.currentIdeas,
    iterationIdeas: steps,
  };
}
