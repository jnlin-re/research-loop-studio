import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { VENUES } from './submission/deadlines.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const PROJECT_ROOT = path.resolve(__dirname, '..');

export const BUILTIN_TEMPLATES = [
  {
    id: 'ml-nano-regression',
    name: 'ML 非线性回归与优化器自动研究 (Karpathy Autoresearch 范式)',
    domain: 'ml',
    description:
      '参考 karpathy/autoresearch 范式：仅允许修改 model.mjs，在不可变数据集与评测脚本 eval.mjs 上循环进行文献调研、残差瓶颈诊断、特征/优化器改进、沙箱实验与 Ratchet 自动回滚（含数值发散与过正则退化的故障定位演练）。',
    sourceWorkspaceDir: path.join(PROJECT_ROOT, 'workspaces', 'ml-nano-regression'),
    editableFiles: ['model.mjs'],
    evalCommand: 'node eval.mjs',
    metricName: 'val_mse',
    metricJsonKey: 'primary_metric',
    direction: 'minimize',
    defaultMaxIterations: 6,
    defaultTimeoutMs: 12000,
    recommendedTarget: 0.25,
  },
  {
    id: 'hybrid-search-ranker',
    name: '混合检索引擎排序算法自动研究 (IR BM25F / NDCG@5)',
    domain: 'ir',
    description:
      '从原始词频基线 ranker.mjs 出发，自动分析检索失败查询案例、检索 IR 文献，迭代实现停用词过滤、IDF、BM25F 多字段加权、词干提取与 Bigram 短语匹配，自动回滚低召回激进策略，持续提升 NDCG@5。',
    sourceWorkspaceDir: path.join(PROJECT_ROOT, 'workspaces', 'hybrid-search-ranker'),
    editableFiles: ['ranker.mjs'],
    evalCommand: 'node eval.mjs',
    metricName: 'ndcg5',
    metricJsonKey: 'primary_metric',
    direction: 'maximize',
    defaultMaxIterations: 4,
    defaultTimeoutMs: 12000,
    recommendedTarget: 0.96,
  },
  {
    id: 'icml2027-streaming-wam-inference',
    name: 'ICML 2027 · 流式视频世界模型推理优化 → 解耦 WAM（World-T3 RLS 记忆 + HDR 自适应去噪 + VPP2 路由）',
    domain: 'wam-icml',
    venue: 'icml2027',
    description:
      '算法层赛道：仅允许修改 streaming_wam_engine.mjs。两级门控评测——Tier-1 视角重访/遮挡召回、接触帧物理一致性与延迟/内存硬门槛；Tier-2 将召回的潜特征送入冻结的动作解码器，评测长程抗遮挡多阶段成功率与动作误差，复合分 composite_score 防止“视频好看但动作变差”。内置数学仿真基准，并预留 WAM_TRACE_JSON 真实 PyTorch 离线轨迹桥接。',
    sourceWorkspaceDir: path.join(PROJECT_ROOT, 'workspaces', 'icml2027-streaming-wam-inference'),
    editableFiles: ['streaming_wam_engine.mjs'],
    evalCommand: 'node eval.mjs',
    metricName: 'composite_score',
    metricJsonKey: 'primary_metric',
    direction: 'maximize',
    defaultMaxIterations: 7,
    defaultTimeoutMs: 30000,
    recommendedTarget: 0.9,
  },
  {
    id: 'icdcs2027-edge-cloud-wam',
    name: 'ICDCS 2027 · 边-云协同流式 WAM 实时推理调度（显著性压缩 + 推测滚动 + 截止期批调度）',
    domain: 'edge-cloud',
    venue: 'icdcs2027',
    description:
      '分布式系统层赛道：仅允许修改 edge_cloud_scheduler.mjs。在稳定 LAN、WAN 抖动+切换黑窗、带宽骤降+突发丢包、6 臂共享上行突发四类 Trace 下，评测 100 ms SLO 达标率、P99 尾延迟、带宽削减、多机器人有效吞吐与控制轨迹保真度，综合分 system_slo_score；保真度崩塌触发门控熔断。注意这是 Trace 驱动仿真，非真机测量。',
    sourceWorkspaceDir: path.join(PROJECT_ROOT, 'workspaces', 'icdcs2027-edge-cloud-wam'),
    editableFiles: ['edge_cloud_scheduler.mjs'],
    evalCommand: 'node eval.mjs',
    metricName: 'system_slo_score',
    metricJsonKey: 'primary_metric',
    direction: 'maximize',
    defaultMaxIterations: 6,
    defaultTimeoutMs: 30000,
    recommendedTarget: 0.9,
  },
];

export function getVenueForTemplate(template) {
  return template?.venue ? VENUES[template.venue] || null : null;
}

export function getTemplateById(id) {
  return BUILTIN_TEMPLATES.find((t) => t.id === id) || null;
}

