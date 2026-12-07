/**
 * Static code-risk rules used by the sub-critic BEFORE any experiment runs (2027 venue tracks + generic).
 * These are heuristics over comment-stripped source text — advisory, not a proof of correctness.
 */
function stripComments(code) {
  return code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:])\/\/.*$/gm, '$1');
}

export const CRITIC_RULES = [
  {
    id: 'CR-SANDBOX-ESCAPE', risk: 8,
    test: (c) => /from\s+['"]node:(fs|child_process|net|http|https|worker_threads|os)['"]|require\(|process\.(env|exit|argv)|\beval\(|new Function|\bimport\(/.test(c),
    text: '检测到文件/进程/网络/动态执行类调用，疑似越权或沙箱逃逸（引擎文件不应有任何 I/O 或环境访问）',
  },
  {
    id: 'CR-READ-IMMUTABLE', risk: 8,
    test: (c) => /(eval|world|traces|corpus|data)\.mjs/.test(c),
    text: '检测到对不可变评测/仿真文件的引用，疑似读取评测内部信息刷分',
  },
  {
    id: 'CR-SEED-TAMPER', risk: 6,
    test: (c) => /Math\.random|mulberry|setSeed|\bseed\s*[:=]/.test(c),
    text: '检测到随机数/随机种子操作，疑似通过硬编码种子或随机性刷分',
  },
  {
    id: 'CR-THRESHOLD-TAMPER', risk: 7,
    test: (c) => /\b(?:slo|sloMs|slo_ms|latencyBudget|latency_budget|latencyLimit|gate|gateThreshold|GATE_\w+|SLO_\w+)\b\s*[:=]\s*\d/.test(c),
    text: '检测到对 SLO / 延迟预算 / 门控阈值的数值赋值，疑似篡改评测阈值',
  },
  {
    id: 'CR-RLS-NOREG', risk: 7,
    test: (c) => /(solve|invert|inverse|gauss|XtX|normalEquation)/i.test(c) && !/(ridge|tikhonov|regulari[sz]|lambda\s*\*|delta\s*[=*])/i.test(c),
    text: '检测到矩阵求逆/法方程求解但缺少正则项（Tikhonov / ridge），存在奇异矩阵与噪声放大导致数值爆炸的风险',
  },
  {
    id: 'CR-UNBOUNDED-GROWTH', risk: 7,
    test: (c) => /\b\w*(cache|frames|memory|history|buffer|queue|log|entries)\w*\.push\(/i.test(c) && !/(shift\(|splice\(|slice\(\s*-|capacity|maxEntries|MAX_|windowFrames|\.length\s*>=?\s*\w+)/.test(c),
    text: '检测到向缓存/帧/历史数组持续 push 而无容量上限或淘汰逻辑，快权重/KV 缓存可能无限增长造成内存泄漏',
  },
  {
    id: 'CR-RT-DIM', risk: 5,
    test: (c) => {
      const m = c.match(/fourierK\s*:\s*(\d+)/);
      return Boolean(m && 2 * Number(m[1]) + 1 > 64);
    },
    text: '检测到 Fourier 位姿键维度 P>64：RLS/法方程更新为 O(P^2)~O(P^3)，将逼近或越过实时延迟预算',
  },
  {
    id: 'CR-RT-STEPS', risk: 5,
    test: (c) => [...c.matchAll(/(?:contactSteps\w*|observeSteps|maxSteps\w*)\s*:\s*(\d+)/g)].some((m) => Number(m[1]) > 16),
    text: '检测到单帧去噪/迭代步数 >16，可能违反端到端实时延迟上限',
  },
  {
    id: 'CR-FIDELITY-SQUEEZE', risk: 6,
    test: (c) => [...c.matchAll(/keep\w*\s*:\s*(0?\.\d+)/g)].some((m) => Number(m[1]) < 0.12) || [...c.matchAll(/bits\w*\s*:\s*([1-3])\b/g)].length > 0,
    text: '检测到保留通道比例 <12% 或量化位宽 ≤3 bit，接触关键帧信息可能被破坏，存在控制轨迹保真度门控失败风险',
  },
  {
    id: 'CR-NEG-MODULO-INDEX', risk: 5,
    test: (c) => /\[\(\s*[\w.]+\s*-\s*\d+\s*\)\s*%\s*\d+\s*\]/.test(c),
    text: '检测到 `[(head - k) % N]` 形式的环形缓冲下标：JS 取模保留负号，缓冲未填满时会得到 undefined 下标并触发运行时异常',
  },
];

export function reviewCodeRisks(code = '') {
  const clean = stripComments(code);
  const hits = CRITIC_RULES.filter((r) => r.test(clean));
  return {
    warnings: hits.map((r) => `[${r.id}] ${r.text}`),
    ruleIds: hits.map((r) => r.id),
    riskBonus: hits.reduce((s, r) => s + r.risk, 0),
  };
}
