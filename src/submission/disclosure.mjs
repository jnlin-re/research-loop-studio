import fs from 'node:fs';
import path from 'node:path';

/**
 * AI-use disclosure generator, driven by a real run ledger (state.json / config.json / agent_bus.jsonl / results.tsv).
 *
 * It states only what the ledger can prove (which engine/model ran, how many iterations, what was kept/rolled back) and
 * leaves every claim about HUMAN verification as an explicit AUTHORS-TO-CONFIRM placeholder: a disclosure that asserts
 * human checking nobody did would itself be a compliance problem.
 * Venue wording/placement must be re-checked against the official 2027 author instructions.
 */
function readJson(p) {
  try {
    return JSON.parse(fs.readFileSync(p, 'utf8'));
  } catch {
    return null;
  }
}

function tex(s = '') {
  return String(s)
    .replace(/\\/g, '\\textbackslash{}')
    .replace(/([&%$#_{}])/g, '\\$1')
    .replace(/~/g, '\\textasciitilde{}')
    .replace(/\^/g, '\\textasciicircum{}');
}

export function collectLedgerFacts(runDir) {
  const state = readJson(path.join(runDir, 'state.json'));
  if (!state) throw new Error(`No state.json in ${runDir} — is this a valid run directory?`);
  const config = readJson(path.join(runDir, 'config.json')) || {};
  const busPath = path.join(runDir, 'agent_bus.jsonl');
  let busMessages = 0;
  const agentsSeen = new Set();
  if (fs.existsSync(busPath)) {
    for (const line of fs.readFileSync(busPath, 'utf8').split('\n').filter(Boolean)) {
      try {
        const m = JSON.parse(line);
        busMessages += 1;
        agentsSeen.add(m.from);
        agentsSeen.add(m.to);
      } catch {
        // ignore partial line
      }
    }
  }
  const iters = state.iterations || [];
  const count = (s) => iters.filter((i) => i.status === s).length;
  const provider = state.provider || config.llm?.provider || 'builtin-local';
  const subProvider = config.subAgentLlm?.provider || null;
  const external = provider !== 'builtin-local';
  return {
    runId: state.runId,
    title: state.title,
    templateId: state.templateId,
    metricName: state.metricName,
    direction: state.direction,
    baselineMetric: state.baselineMetric,
    bestMetric: state.bestMetric,
    bestIteration: state.bestIteration,
    iterationsRun: iters.length,
    keep: count('KEEP'),
    discard: count('DISCARD'),
    crash: count('CRASH'),
    faults: iters.filter((i) => i.fault).length,
    provider,
    model: state.model,
    subAgentProvider: subProvider,
    subAgentModel: config.subAgentLlm?.model || null,
    external,
    gitBranch: state.gitBranch || null,
    busMessages,
    agents: [...agentsSeen].filter((a) => a && a !== 'ALL'),
    createdAt: state.createdAt,
    status: state.status,
  };
}

function engineSentence(f) {
  if (!f.external) {
    return `The proposal engine used in these runs was the deterministic, scripted built-in engine of AutoResearch Loop Studio (no external generative language model was queried while producing the reported results)`;
  }
  const sub = f.subAgentModel ? ` (lead agent) and ${f.subAgentProvider}/${f.subAgentModel} (sub-agents)` : '';
  return `Candidate hypotheses and code patches in these runs were proposed by an external large language model, ${f.provider}/${f.model}${sub}`;
}

export function buildDisclosure(runDir, venue = 'icml') {
  const f = collectLedgerFacts(runDir);
  const ledger =
    `The reported experiments were executed through ${f.iterationsRun} closed-loop iterations of the AutoResearch Loop Studio ` +
    `(run \\texttt{${tex(f.runId)}}, ${f.agents.length} cooperating roles, ${f.busMessages} logged inter-role messages): ` +
    `${f.keep} candidate change(s) were kept, ${f.discard} were rolled back after a metric regression and ${f.crash} were rolled back after a crash; ` +
    `\\texttt{${tex(f.metricName)}} moved from ${f.baselineMetric} (baseline) to ${f.bestMetric} (best, iteration ${f.bestIteration}). ` +
    `Every iteration's code diff, evaluator output and rollback decision is stored in a Git repository and a structured JSONL log.`;

  const codingAid =
    `The AutoResearch Loop Studio software itself was written with the assistance of an AI coding agent ` +
    `\\textbf{[AUTHORS TO CONFIRM: model/product names and which components]}.`;
  const humanClaim =
    `\\textbf{[AUTHORS TO CONFIRM BEFORE SUBMISSION: state here only what was actually done --- e.g. that the authors designed the research question, ` +
    `reviewed and take full responsibility for all text, equations, code, results and references, and verified every citation against its source.]}`;

  let latex;
  let where;
  if (venue === 'icml') {
    where = 'ICML 2027: place as an UNNUMBERED section before References (next to Acknowledgements / Impact Statement); it is stated not to count toward the page limit.';
    latex =
`% === ICML 2027 AI Disclosure Statement (generated ${new Date().toISOString().slice(0, 10)} from run ${f.runId}) ===
% Verify wording and placement against the official ICML 2027 author instructions before submitting.
\\section*{AI Disclosure Statement}
Generative AI tools were used in the following parts of this work. ${tex(engineSentence(f))}.
${ledger}
${codingAid}
${humanClaim}
`;
  } else {
    where = 'ICDCS 2027 (IEEE): place the disclosure in the Acknowledgments section.';
    latex =
`% === IEEE ICDCS 2027 Acknowledgments --- AI-use disclosure (generated ${new Date().toISOString().slice(0, 10)} from run ${f.runId}) ===
% Verify wording against the official ICDCS 2027 / IEEE author guidelines before submitting.
\\section*{Acknowledgments}
\\textbf{Use of AI.} ${tex(engineSentence(f))}. AI assistance covered automated experiment search and logging for the scheduling/system-layer evaluation (code candidates, evaluator runs and rollback bookkeeping), not the statement of results.
${ledger}
${codingAid}
${humanClaim}
`;
  }
  return { venue, facts: f, where, latex };
}

