import path from 'node:path';
import { fileURLToPath } from 'node:url';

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
];

export function getTemplateById(id) {
  return BUILTIN_TEMPLATES.find((t) => t.id === id) || null;
}
