import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));

/**
 * Scripted proposal ladders for the built-in `builtin-local` engine.
 * Every stage is a REAL, runnable replacement of the track's single editable file (see ./<domain>/*.mjs).
 * Some stages are deliberately exploratory dead-ends (resource-gate violations, numerical or runtime faults) so that the
 * Ratchet / rollback / fault-localisation / critic machinery is exercised. A real LLM provider explores freely instead.
 */
export const LADDERS = {
  'wam-icml': {
    dir: 'wam-icml',
    stages: [
      {
        key: 'wam-s1-rls-pose-memory', file: 's1-rls-pose-memory.mjs', riskLevel: 'low',
        title: '引入 World-T3 式闭式位姿键控 RLS 快权重空间记忆（Tikhonov 初始化）',
        rationale: '诊断显示记忆只是 24 帧滑窗，镜头移开 0.8 s 后即遗忘，重访/遮挡召回接近 0。以 Fourier 位姿键 phi(theta) 为索引，用带 Tikhonov 初始化协方差的递推最小二乘在线更新 (D x P) 快权重，读出不再依赖滑窗；P=15，更新为 O(P^2)。',
        expectedImpact: '重访/遮挡召回大幅提升；延迟增加 <0.2 ms，内存条目固定为 P',
      },
      {
        key: 'wam-s2-exhaustive-frame-cache', file: 's2-exhaustive-frame-cache.mjs', riskLevel: 'high',
        title: '探索“永不遗忘”：全帧缓存 + 高斯核最近位姿检索',
        rationale: '尝试直接保存每一帧潜特征并用核加权检索，避免任何参数化近似误差（高风险探索：缓存随序列长度线性增长）。',
        expectedImpact: '召回可能更高，但内存条目随帧数无界增长，存在越过内存硬门槛的风险',
      },
      {
        key: 'wam-s3-confidence-gated-rls', file: 's3-confidence-gated-rls.mjs', riskLevel: 'low',
        title: '置信度门控 + 置信度加权 RLS：拒绝遮挡帧污染记忆',
        rationale: '遮挡帧给出“看似合理但错误”的视角且置信度低，stage-1 记忆把它们吸收为伪记忆，使动作解码偏差大。低于置信门限的帧不进入记忆，其余按置信度加权。',
        expectedImpact: '遮挡鲁棒性与阶段成功率显著提升',
      },
      {
        key: 'wam-s4-physics-contact-prior', file: 's4-physics-contact-prior.mjs', riskLevel: 'low',
        title: '接触阶段刚体物理先验：恒速预测 + 不确定度加权增益 + 非穿模投影 (z>=0)',
        rationale: '接触帧观测噪声大且频繁“穿桌”(z<0)。用刚体恒速先验与不确定度加权的闭式最优点做近端迭代，并强制非穿透投影，速度仅在观测可信时学习。',
        expectedImpact: '穿模率降至 0，接触物理一致性明显提升；固定 5 步满足接触序列延迟门槛',
      },
      {
        key: 'wam-s5-unregularized-batch-solve', file: 's5-unregularized-batch-solve.mjs', riskLevel: 'high',
        title: '探索：K=47 高阶 Fourier 位姿键 + 无正则批量法方程精确解',
        rationale: '尝试以精确最小二乘解 (XtX)W=XtY 取代递推更新以消除近似误差（高风险：无正则、P=95，条件数极差且 O(P^2~P^3) 求解开销大）。',
        expectedImpact: '理论上更精确，但存在奇异/噪声放大与延迟越界风险',
      },
      {
        key: 'wam-s6-adaptive-denoise-steps', file: 's6-adaptive-denoise-steps.mjs', riskLevel: 'low',
        title: '接触不确定度驱动的粗/细自适应去噪步数分配（HDR 启发）',
        rationale: '均匀 5 步在自由运动阶段浪费算力、接触阶段又不够。自由运动 2 步，接触高不确定度 8 步，平均延迟仍满足接触序列门槛。',
        expectedImpact: '在同等延迟预算下进一步压低接触 RMS 误差',
      },
      {
        key: 'wam-s7-decoupled-layer-routing', file: 's7-decoupled-layer-routing.mjs', riskLevel: 'low',
        title: 'VPP2 式解耦多层潜特征路由：丢弃有偏的深层，加权无偏层',
        rationale: '最深去噪层“平滑好看”但被系统性收缩 (x0.62)，把动作头带偏——典型的“视频更柔和、机械臂更不准”。将路由权重改为偏向无偏层 [0.2, 0.8, 0]，由 RLS 平均压低噪声。',
        expectedImpact: '冻结动作解码器的阶段成功率与动作误差大幅改善',
      },
    ],
  },
  'edge-cloud': {
    dir: 'edge-cloud',
    stages: [
      {
        key: 'edge-s1-saliency-latent-compression', file: 's1-saliency-latent-compression.mjs', riskLevel: 'low',
        title: '显著性感知的潜变量帧差压缩 + 上行排队驱动的 AIMD 速率控制',
        rationale: '基线把每帧 96 KB 潜变量原样上传，共享上行链路在 WAN/多臂场景饱和。接触显著帧保留更多通道与比特，其余帧按排队积压自适应降采样。',
        expectedImpact: '带宽削减 >80%，上行排队与端到端时延显著下降',
      },
      {
        key: 'edge-s2-deadline-aware-edf-batching', file: 's2-deadline-aware-edf-batching.mjs', riskLevel: 'low',
        title: '截止期感知 EDF 动态批调度 + 每机器人请求合并 + 过期请求丢弃',
        rationale: '云端 GPU 以 FIFO 单请求服务，多臂并发时队列无限增长。同一机器人只服务最新请求（旧请求被取代），按最早截止期成批，并丢弃已无价值的请求。',
        expectedImpact: '多机械臂并发 SLO 达标率与有效吞吐大幅提升',
      },
      {
        key: 'edge-s3-ring-buffer-speculative-rollout', file: 's3-ring-buffer-speculative-rollout.mjs', riskLevel: 'medium',
        title: '探索：边缘端环形缓冲 + 双点速度外推的推测动作滚动',
        rationale: '链路中断/切换时云端计划耗尽，基线只会保持最后动作。尝试用 4 槽环形缓冲保存近期计划尾部，以最后两点估计速度外推。',
        expectedImpact: '中断期间轨迹误差下降；实现依赖取模下标的环形缓冲，存在边界风险',
      },
      {
        key: 'edge-s4-max-bandwidth-squeeze', file: 's4-max-bandwidth-squeeze.mjs', riskLevel: 'high',
        title: '探索：极限带宽压榨（所有帧仅保留 6% 通道、3 bit）',
        rationale: '尝试把带宽削减项推到上限，同时进一步降低上行时延（高风险：接触帧信息被严重破坏）。',
        expectedImpact: '带宽与时延指标变好，但控制轨迹保真度可能崩塌',
      },
      {
        key: 'edge-s5-damped-ls-speculative-rollout', file: 's5-damped-ls-speculative-rollout.mjs', riskLevel: 'low',
        title: '抖动感知推测滚动（正确实现）：最近 5 点最小二乘斜率 + 指数阻尼回退',
        rationale: '汲取环形缓冲下标越界的教训，改为无状态实现：对计划尾部 5 个样本做最小二乘斜率，沿斜率外推并以 250 ms 时间常数阻尼，最终收敛为保持，避免长中断时漂移。',
        expectedImpact: '链路黑窗期间轨迹 RMS 误差下降，保真度提升',
      },
      {
        key: 'edge-s6-tail-latency-control', file: 's6-tail-latency-control.mjs', riskLevel: 'low',
        title: '尾延迟控制：更早丢弃过期请求（80 ms）+ 更早的 AIMD 回退（8 ms 排队）',
        rationale: '围绕 stage-5 做小网格调参：把过期请求丢弃阈值从 150 ms 降到 80 ms，并在上行排队达到 8 ms 即开始回退，以压低 P99 并提升保真度。',
        expectedImpact: 'P99 下降、SLO 与保真度小幅提升',
      },
    ],
  },
};

export function hasLadder(domain) {
  return Boolean(LADDERS[domain]);
}

/** Pick the first stage not yet attempted (by proposalKey); stay on the last stage once exhausted. */
export function nextLadderProposal(domain, history, targetFile) {
  const ladder = LADDERS[domain];
  if (!ladder) throw new Error(`No scripted ladder for domain "${domain}"`);
  const attempted = new Set(history.map((h) => h.proposalKey).filter(Boolean));
  const stage = ladder.stages.find((s) => !attempted.has(s.key)) || ladder.stages[ladder.stages.length - 1];
  const code = fs.readFileSync(path.join(HERE, ladder.dir, stage.file), 'utf8');
  return {
    proposalKey: stage.key,
    title: stage.title,
    rationale: stage.rationale,
    expectedImpact: stage.expectedImpact,
    riskLevel: stage.riskLevel,
    targetFile,
    newCode: code,
    ladderStage: stage.file,
  };
}
