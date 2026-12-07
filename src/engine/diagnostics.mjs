/**
 * Automated Root-Cause & Fault Diagnostics Engine.
 * Classifies failures across all 7 closed-loop phases, extracts exact file/line stack frames,
 * correlates with code diff hunks, and produces actionable remediation hints.
 */

export const FAULT_CATEGORIES = {
  SYNTAX_ERROR: 'SYNTAX_ERROR',
  RUNTIME_EXCEPTION: 'RUNTIME_EXCEPTION',
  NUMERICAL_INSTABILITY: 'NUMERICAL_INSTABILITY',
  TIMEOUT: 'TIMEOUT',
  METRIC_REGRESSION: 'METRIC_REGRESSION',
  EVAL_CONTRACT_VIOLATION: 'EVAL_CONTRACT_VIOLATION',
  SANDBOX_VIOLATION: 'SANDBOX_VIOLATION',
  LLM_API_ERROR: 'LLM_API_ERROR',
  NETWORK_ERROR: 'NETWORK_ERROR',
  PATCH_APPLY_ERROR: 'PATCH_APPLY_ERROR',
};

/**
 * Extracts file path and line/column from JS/Node or Python stack traces.
 */
export function parseStackLocation(stderr = '', fallbackFile = null) {
  if (!stderr) return fallbackFile ? { file: fallbackFile, line: null, column: null } : null;

  // Node.js / ESM stack frame: file:///.../model.mjs:42:15 or /path/model.mjs:42:15
  const nodeFileRegex = /(?:file:\/\/\/)?([A-Za-z]:[\\/][^\s:()]+|\/[^\s:()]+):(\d+)(?::(\d+))?/g;
  const matches = [...stderr.matchAll(nodeFileRegex)];
  // Prefer project file over node:internal
  for (const m of matches) {
    const filePath = m[1];
    if (!filePath.includes('node:internal') && !filePath.includes('node_modules')) {
      return {
        file: filePath.replace(/\\/g, '/'),
        line: Number(m[2]),
        column: m[3] ? Number(m[3]) : null,
      };
    }
  }

  // Python stack frame: File "path/to/file.py", line 42
  const pyMatch = stderr.match(/File\s+"([^"]+)",\s+line\s+(\d+)/);
  if (pyMatch) {
    return {
      file: pyMatch[1].replace(/\\/g, '/'),
      line: Number(pyMatch[2]),
      column: null,
    };
  }

  return fallbackFile ? { file: fallbackFile, line: null, column: null } : null;
}

/**
 * Extracts the diff hunk around a given line number if available.
 */
export function extractRelevantDiffHunk(unifiedDiff = '', targetLine = null) {
  if (!unifiedDiff) return null;
  const lines = unifiedDiff.split('\n');
  if (!targetLine) {
    return lines.slice(0, 28).join('\n');
  }
  const hunks = [];
  let current = null;
  for (const line of lines) {
    const hdr = line.match(/^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@/);
    if (hdr) {
      if (current) hunks.push(current);
      const start = Number(hdr[1]);
      const count = hdr[2] ? Number(hdr[2]) : 1;
      current = { start, end: start + count, lines: [line] };
    } else if (current) {
      current.lines.push(line);
    }
  }
  if (current) hunks.push(current);

  const matched = hunks.find((h) => targetLine >= h.start - 3 && targetLine <= h.end + 3);
  if (matched) return matched.lines.slice(0, 30).join('\n');
  return hunks[0] ? hunks[0].lines.slice(0, 25).join('\n') : lines.slice(0, 25).join('\n');
}

/**
 * Diagnoses an experiment execution failure (crash, timeout, syntax error, NaN/Inf, contract error).
 */
export function diagnoseExperimentFailure({
  phase = 'EXPERIMENT',
  iteration = 0,
  command = '',
  execResult = {},
  targetFile = null,
  unifiedDiff = '',
}) {
  const stderr = execResult.stderr || '';
  const stdout = execResult.stdout || '';
  const combined = `${stderr}\n${stdout}`;
  const loc = parseStackLocation(stderr, targetFile);
  const diffHunk = extractRelevantDiffHunk(unifiedDiff, loc?.line);

  if (execResult.timedOut) {
    return {
      faultCode: `FLT-EXP-TIMEOUT-${iteration}`,
      category: FAULT_CATEGORIES.TIMEOUT,
      phase,
      severity: 'ERROR',
      summary: `实验执行超时 (${execResult.durationMs}ms，超过阈值限制)`,
      rootCause: `命令 "${command}" 在规定时间预算内未退出，可能存在死循环、算法时间复杂度过高或学习步数过大。`,
      evidence: stderr.slice(-600) || stdout.slice(-600) || 'Process killed by sandbox timeout guard.',
      suggestedFix: '检查循环终止条件、降低迭代复杂度或优化热点计算路径，并确保单次实验符合时间预算。',
      location: { ...(loc || {}), command },
      diffHunk,
    };
  }

  if (/SyntaxError|Unexpected token|IndentationError/i.test(stderr)) {
    const errLine = stderr.split('\n').find((l) => /SyntaxError|Unexpected token|IndentationError/i.test(l)) || stderr.slice(0, 200);
    return {
      faultCode: `FLT-EXP-SYNTAX-${iteration}`,
      category: FAULT_CATEGORIES.SYNTAX_ERROR,
      phase,
      severity: 'ERROR',
      summary: `代码语法错误导致实验无法启动: ${errLine.trim()}`,
      rootCause: `补丁引入了语法错误${loc?.file ? `，位于 ${loc.file}${loc.line ? ` 第 ${loc.line} 行` : ''}` : ''}。`,
      evidence: stderr.slice(0, 1000),
      suggestedFix: '核对最近补丁中的括号/引号/导出声明，自动回滚至上一个有效快照后再生成合规补丁。',
      location: { ...(loc || {}), command },
      diffHunk,
    };
  }

  if (/NaN|Infinity|diverged|exploding gradient|loss exploded/i.test(combined)) {
    return {
      faultCode: `FLT-EXP-NUMERIC-${iteration}`,
      category: FAULT_CATEGORIES.NUMERICAL_INSTABILITY,
      phase,
      severity: 'ERROR',
      summary: '实验出现数值不稳定（NaN / Infinity / 梯度爆炸）',
      rootCause: '学习率过高、未做特征归一化、除零或缺少梯度裁剪导致优化过程发散。',
      evidence: combined.slice(-900),
      suggestedFix: '降低学习率、添加梯度裁剪（gradient clipping）、对特征进行标准化或添加 epsilon 防除零保护。',
      location: { ...(loc || {}), command },
      diffHunk,
    };
  }

  if (execResult.exitCode !== 0) {
    const errHeadline = stderr
      .split('\n')
      .map((l) => l.trim())
      .find((l) => /Error:|Exception:|TypeError:|ReferenceError:|RangeError:|AssertionError:/i.test(l)) ||
      stderr.split('\n').find((l) => l.trim()) ||
      `Exit code ${execResult.exitCode}`;
    return {
      faultCode: `FLT-EXP-RUNTIME-${iteration}`,
      category: FAULT_CATEGORIES.RUNTIME_EXCEPTION,
      phase,
      severity: 'ERROR',
      summary: `实验运行时异常退出 (exit=${execResult.exitCode}): ${errHeadline.slice(0, 140)}`,
      rootCause: `目标代码或实验脚本抛出未捕获异常${loc?.file ? `，定位到 ${loc.file}${loc.line ? `:${loc.line}` : ''}` : ''}。`,
      evidence: stderr.slice(0, 1200) || stdout.slice(-800),
      suggestedFix: '根据堆栈定位到具体行号检查变量类型、边界条件及空值处理，然后基于稳定基线重试。',
      location: { ...(loc || {}), command },
      diffHunk,
    };
  }

  return {
    faultCode: `FLT-EVAL-CONTRACT-${iteration}`,
    category: FAULT_CATEGORIES.EVAL_CONTRACT_VIOLATION,
    phase: 'EVALUATE',
    severity: 'ERROR',
    summary: '评测输出契约解析失败：未找到有效的主指标数值',
    rootCause: '评测脚本正常退出，但 stdout 中未输出符合约定格式（JSON 或正则）的主指标，或指标值为非有限数。',
    evidence: stdout.slice(-1000),
    suggestedFix: '检查 eval 命令输出是否包含有效主指标字段，并确认修改未破坏评测输出格式。',
    location: { ...(loc || {}), command },
    diffHunk,
  };
}

/**
 * Diagnoses a metric regression (experiment ran cleanly, but performed worse than champion).
 */
export function diagnoseMetricRegression({
  iteration,
  metricName,
  direction,
  currentValue,
  bestValue,
  hypothesisTitle,
  targetFile,
  unifiedDiff,
  evalDetails = {},
}) {
  const delta = currentValue - bestValue;
  const pct = bestValue !== 0 ? ((delta / Math.abs(bestValue)) * 100).toFixed(2) : '0.00';
  const expectedDir = direction === 'minimize' ? '降低' : '提升';

  const gateReasons = evalDetails.secondary?.gateReasons;
  const gateHint = evalDetails.secondary?.gateFailed && Array.isArray(gateReasons) && gateReasons.length
    ? ` 评测硬门控熔断: ${gateReasons.join('；')}（未门控分数=${evalDetails.secondary.compositeIfUngated ?? evalDetails.secondary.scoreIfUngated ?? 'n/a'}）。`
    : '';
  const failureCasesHint = Array.isArray(evalDetails.worstCases) && evalDetails.worstCases.length
    ? `最差样本示例: ${JSON.stringify(evalDetails.worstCases.slice(0, 2))}`
    : '';

  return {
    faultCode: `FLT-EVAL-REGRESS-${iteration}`,
    category: FAULT_CATEGORIES.METRIC_REGRESSION,
    phase: 'EVALUATE',
    severity: 'WARN',
    summary: `指标退化 (${metricName}: ${currentValue} vs 最优 ${bestValue}, Δ=${delta >= 0 ? '+' : ''}${delta.toFixed(5)} / ${pct}%)`,
    rootCause: `假设 "${hypothesisTitle}" 未能使 ${metricName} ${expectedDir}，反而导致性能回退或过拟合，系统已触发 Ratchet 自动回滚。${gateHint}${failureCasesHint}`,
    evidence: JSON.stringify({ metricName, currentValue, bestValue, delta, secondaryMetrics: evalDetails.secondary || {} }),
    suggestedFix: '将此方向记录至 MEMORY.md 的失败教训区避免重复尝试，下一轮转向诊断报告中的其他核心瓶颈。',
    location: { file: targetFile, line: null, column: null },
    diffHunk: extractRelevantDiffHunk(unifiedDiff),
  };
}

/**
 * Diagnoses non-experiment faults (LLM error, network/arXiv failure, sandbox boundary violation).
 */
export function createGenericFault({
  codePrefix = 'SYS',
  category = FAULT_CATEGORIES.RUNTIME_EXCEPTION,
  phase = 'SYSTEM',
  iteration = 0,
  severity = 'ERROR',
  summary,
  rootCause,
  evidence = '',
  suggestedFix = '',
  location = null,
}) {
  return {
    faultCode: `FLT-${codePrefix}-${iteration}`,
    category,
    phase,
    severity,
    summary,
    rootCause,
    evidence: typeof evidence === 'string' ? evidence.slice(0, 1200) : JSON.stringify(evidence).slice(0, 1200),
    suggestedFix,
    location,
    diffHunk: null,
  };
}

