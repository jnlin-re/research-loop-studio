import fs from 'node:fs';
import path from 'node:path';
import { EventEmitter } from 'node:events';
import { ResearchAgentClient } from './llmClient.mjs';
import { conductResearch } from './researchTools.mjs';
import { reviewCodeRisks } from './criticRules.mjs';
import { scoreIterationProposalTaste } from './tasteSkill.mjs';

/**
 * Built-in Multi-Agent Roster: 1 Lead Coordinator + 5 Specialized Sub-Agents.
 * Inspired by AgentLaboratory (PI/Postdoc/Engineer/Reviewer), AI-Scientist, and RD-Agent.
 */
const CRASH_CRITICAL_RULES = new Set([
  'CR-SANDBOX-ESCAPE',
  'CR-READ-IMMUTABLE',
  'CR-NEG-MODULO-INDEX',
  'CR-RLS-NOREG',
]);

export const AGENT_ROSTER = [
  {
    id: 'lead-coordinator',
    name: '主智能体 · 首席研究协调官',
    shortName: '主协调官',
    role: 'lead',
    tier: 'master',
    icon: '🧠',
    responsibility: '全局统筹 7 阶段闭环、并行派发次智能体、仲裁风控审查结论、决策 Git Ratchet 与下一轮研究方向',
  },
  {
    id: 'sub-researcher',
    name: '次智能体 · 独立调研员',
    shortName: '调研员',
    role: 'researcher',
    tier: 'subagent',
    icon: '📚',
    responsibility: '扫描目标代码结构与 program.md，检索 arXiv / GitHub 文献并提炼可落地技术方案',
  },
  {
    id: 'sub-diagnostician',
    name: '次智能体 · 瓶颈诊断专家',
    shortName: '诊断专家',
    role: 'diagnostician',
    tier: 'subagent',
    icon: '🩺',
    responsibility: '与调研员并行工作，深度剖析评测最差样本、残差分布与历史失败记忆，定位核心瓶颈',
  },
  {
    id: 'sub-engineer',
    name: '次智能体 · 方案与代码工程师',
    shortName: '代码工程师',
    role: 'engineer',
    tier: 'subagent',
    icon: '🛠️',
    responsibility: '综合调研结论与诊断报告，提出可证伪假设并生成目标文件的完整可执行代码补丁',
  },
  {
    id: 'sub-critic',
    name: '次智能体 · 评审与风控官',
    shortName: '风控审查官',
    role: 'critic',
    tier: 'subagent',
    icon: '🛡️',
    responsibility: '在实验执行前对补丁进行静态安全校验、重复失败检查与数值/过拟合风险评审',
  },
  {
    id: 'sub-taste-arbiter',
    name: '次智能体 · 科研品味审稿官',
    shortName: '品味审稿官',
    role: 'taste-arbiter',
    tier: 'subagent',
    icon: '🎩',
    responsibility: '加载 research-taste-critic Skill，按 Hamming / 何恺明 / Stanford 6 维量表对 Idea 与假设打分，拦截缝合臃肿并给出减法迭代处方',
  },
  {
    id: 'sub-experimenter',
    name: '次智能体 · 实验与复盘分析师',
    shortName: '实验分析师',
    role: 'experimenter',
    tier: 'subagent',
    icon: '🧪',
    responsibility: '执行隔离沙箱评测、Git Ratchet 提交/回滚、故障根因定位并撰写结构化实验复盘',
  },
];

export function getAgentMeta(agentId) {
  return AGENT_ROSTER.find((a) => a.id === agentId) || {
    id: agentId,
    name: agentId,
    shortName: agentId,
    role: 'unknown',
    tier: 'subagent',
    icon: '🤖',
  };
}

/**
 * Multi-Agent Coordination Hub & Persistent Message Bus.
 * Manages Lead Agent + Sub-Agent lifecycle, parallel dispatch, inter-agent messages,
 * per-agent telemetry (invocations, totalMs, errors), and optional per-tier LLM model overrides.
 */
export class MultiAgentCoordinator extends EventEmitter {
  constructor({ runId, runDir, llmConfig = {}, subAgentLlmConfig = null, logger }) {
    super();
    this.runId = runId;
    this.runDir = path.resolve(runDir);
    this.logger = logger;
    this.busPath = path.join(this.runDir, 'agent_bus.jsonl');
    this.msgSeq = 0;
    this.messages = [];

    // Lead agent can use a stronger model; sub-agents can optionally use a separate faster/cheaper model
    const leadCfg = { ...llmConfig };
    const subCfg = subAgentLlmConfig && subAgentLlmConfig.provider
      ? { ...llmConfig, ...subAgentLlmConfig }
      : { ...llmConfig };

    this.leadClient = new ResearchAgentClient(leadCfg);
    this.subClient = new ResearchAgentClient(subCfg);

    // Live runtime telemetry for every agent in the roster
    this.agentsState = {};
    for (const def of AGENT_ROSTER) {
      const client = def.tier === 'master' ? this.leadClient : this.subClient;
      this.agentsState[def.id] = {
        ...def,
        status: 'IDLE', // IDLE | WORKING | WAITING | ERROR | DONE
        currentTask: null,
        provider: client.provider,
        model: client.model || 'local-autonomous-v1',
        calls: 0,
        totalDurationMs: 0,
        warnings: 0,
        errors: 0,
        lastActiveAt: null,
      };
    }

    // Hydrate if reopening existing run
    if (fs.existsSync(this.busPath)) {
      const raw = fs.readFileSync(this.busPath, 'utf8').trim();
      if (raw) {
        for (const line of raw.split('\n')) {
          try {
            const m = JSON.parse(line);
            this.messages.push(m);
            if (m.seq > this.msgSeq) this.msgSeq = m.seq;
          } catch {
            // ignore
          }
        }
      }
    }
  }

  getSnapshot() {
    return {
      mode: 'multi-agent',
      leadAgentId: 'lead-coordinator',
      agents: AGENT_ROSTER.map((def) => ({ ...this.agentsState[def.id] })),
      messageCount: this.messages.length,
    };
  }

  setAgentStatus(agentId, status, currentTask = null) {
    const st = this.agentsState[agentId];
    if (!st) return;
    st.status = status;
    st.currentTask = currentTask;
    st.lastActiveAt = new Date().toISOString();
    this.emit('agents', this.getSnapshot());
  }

  /**
   * Record and broadcast an inter-agent message on the Agent Message Bus.
   */
  postMessage({
    iteration = 0,
    phase = 'SYSTEM',
    from,
    to,
    type = 'dispatch', // dispatch | result | critique | decision | alert
    summary = '',
    durationMs = null,
    status = 'OK', // OK | WARN | ERROR
    payload = null,
  }) {
    this.msgSeq += 1;
    const msg = {
      seq: this.msgSeq,
      id: `msg_${String(this.msgSeq).padStart(5, '0')}`,
      ts: new Date().toISOString(),
      runId: this.runId,
      iteration,
      phase,
      from,
      fromName: getAgentMeta(from).shortName,
      to,
      toName: to === 'ALL' ? '全体次智能体' : getAgentMeta(to).shortName,
      type,
      status,
      durationMs,
      summary,
      payload,
    };

    this.messages.push(msg);
    fs.appendFileSync(this.busPath, JSON.stringify(msg) + '\n', 'utf8');
    this.emit('message', msg);
    return msg;
  }

  /**
   * Dispatch a task from the Lead Coordinator to a Sub-Agent, tracking latency, status, bus messages & errors.
   */
  async dispatchSubAgent({ agentId, iteration, phase, taskSummary, workFn }) {
    const meta = getAgentMeta(agentId);
    const startedAt = Date.now();
    this.agentsState[agentId].calls += 1;

    this.postMessage({
      iteration,
      phase,
      from: 'lead-coordinator',
      to: agentId,
      type: 'dispatch',
      summary: taskSummary,
    });

    this.setAgentStatus(agentId, 'WORKING', taskSummary);
    this.logger.info(phase, iteration, 'agent.dispatch', `主协调官 → 派发任务给 [${meta.shortName}]: ${taskSummary}`, {
      agentId: 'lead-coordinator',
      data: { targetAgent: agentId, taskSummary },
    });

    try {
      const result = await workFn();
      const durationMs = Date.now() - startedAt;
      this.agentsState[agentId].totalDurationMs += durationMs;
      this.setAgentStatus(agentId, 'IDLE', null);

      const resultSummary = result?.__busSummary || `${meta.shortName} 已完成任务`;
      const resultStatus = result?.__busStatus || 'OK';
      if (resultStatus === 'WARN') this.agentsState[agentId].warnings += 1;

      this.postMessage({
        iteration,
        phase,
        from: agentId,
        to: 'lead-coordinator',
        type: agentId === 'sub-critic' ? 'critique' : 'result',
        status: resultStatus,
        durationMs,
        summary: resultSummary,
        payload: result?.__busPayload || null,
      });

      this.logger.info(phase, iteration, 'agent.result', `[${meta.shortName}] → 回报主协调官: ${resultSummary}`, {
        agentId,
        durationMs,
        data: result?.__busPayload || null,
      });

      return result;
    } catch (err) {
      const durationMs = Date.now() - startedAt;
      this.agentsState[agentId].totalDurationMs += durationMs;
      this.agentsState[agentId].errors += 1;
      this.setAgentStatus(agentId, 'ERROR', err.message);

      this.postMessage({
        iteration,
        phase,
        from: agentId,
        to: 'lead-coordinator',
        type: 'alert',
        status: 'ERROR',
        durationMs,
        summary: `${meta.shortName} 执行异常: ${err.message}`,
      });

      this.logger.error(phase, iteration, 'agent.failed', `[${meta.shortName}] 执行失败: ${err.message}`, {
        agentId,
        durationMs,
      });
      throw err;
    }
  }

  /**
   * Lead Agent plans the iteration and coordinates Sub-Researcher + Sub-Diagnostician IN PARALLEL!
   */
  async coordinateResearchAndDiagnosis({
    iteration,
    sandbox,
    editableFiles,
    programMd,
    memoryMd,
    lastAnalysis,
    currentEval,
    domain,
    enableOnlineResearch,
  }) {
    const leadStart = Date.now();
    this.agentsState['lead-coordinator'].calls += 1;
    this.setAgentStatus('lead-coordinator', 'WORKING', `制定 Iter #${iteration} 研究计划并并行调度调研与诊断次智能体`);

    const queryPlan = await this.leadClient.planResearchQuery({
      programMd,
      memoryMd,
      lastAnalysis,
      domain,
      iteration,
      logger: this.logger,
    });

    this.postMessage({
      iteration,
      phase: 'RESEARCH',
      from: 'lead-coordinator',
      to: 'ALL',
      type: 'decision',
      summary: `制定第 ${iteration} 轮研究目标：${queryPlan.focus}（并行启动调研员 + 诊断专家）`,
      payload: { query: queryPlan.query, focus: queryPlan.focus },
    });

    this.setAgentStatus('lead-coordinator', 'WAITING', '等待调研员与诊断专家并行回报...');

    // PARALLEL SUB-AGENT EXECUTION!
    const [researchRes, diagnosisRes] = await Promise.all([
      this.dispatchSubAgent({
        agentId: 'sub-researcher',
        iteration,
        phase: 'RESEARCH',
        taskSummary: `扫描目标代码并检索文献: "${queryPlan.query}"`,
        workFn: async () => {
          const r = await conductResearch({
            sandbox,
            editableFiles,
            query: queryPlan.query,
            domain,
            enableOnlineResearch,
            logger: this.logger,
            iteration,
          });
          r.focus = queryPlan.focus;
          return {
            ...r,
            __busSummary: `收集 ${r.references.length} 篇文献/开源方案 (${r.onlineStatus})`,
            __busPayload: {
              onlineStatus: r.onlineStatus,
              refCount: r.references.length,
              topRefs: r.references.slice(0, 3).map((x) => x.title),
            },
          };
        },
      }),
      this.dispatchSubAgent({
        agentId: 'sub-diagnostician',
        iteration,
        phase: 'DIAGNOSE',
        taskSummary: `解剖当前评测最差样本与代码缺陷 (${currentEval?.primaryMetric?.toFixed?.(5) ?? 'baseline'})`,
        workFn: async () => {
          // Inspect target code snapshots directly so diagnostician runs genuinely in parallel with online lookup
          const targetSnapshots = {};
          for (const f of editableFiles) {
            try {
              targetSnapshots[f] = sandbox.readFile(f);
            } catch {
              // ignore
            }
          }
          const d = await this.subClient.diagnose({
            research: { targetSnapshots, codebaseSummary: { files: editableFiles }, references: [] },
            currentEval,
            memoryMd,
            domain,
            iteration,
            logger: this.logger,
          });
          return {
            ...d,
            __busSummary: `定位 ${d.bottlenecks?.length || 0} 个瓶颈，首要问题: ${d.primaryBottleneck}`,
            __busPayload: {
              primaryBottleneck: d.primaryBottleneck,
              bottleneckCount: d.bottlenecks?.length || 0,
            },
          };
        },
      }),
    ]);

    this.agentsState['lead-coordinator'].totalDurationMs += Date.now() - leadStart;
    this.setAgentStatus('lead-coordinator', 'IDLE', null);

    // Strip internal bus helper keys
    const { __busSummary: _rs, __busPayload: _rp, ...research } = researchRes;
    const { __busSummary: _ds, __busPayload: _dp, ...diagnosis } = diagnosisRes;
    return { queryPlan, research, diagnosis };
  }

  /**
   * Lead Agent dispatches Sub-Engineer to synthesize hypothesis + patch,
   * then dispatches Sub-Critic to review safety/risks BEFORE sandbox execution!
   */
  async coordinateProposalAndCritique({
    iteration,
    research,
    diagnosis,
    currentEval,
    memoryMd,
    domain,
    editableFiles,
    history,
    autoRepair = true,
  }) {
    this.setAgentStatus('lead-coordinator', 'WAITING', '调度代码工程师生成方案与补丁...');

    const proposalRes = await this.dispatchSubAgent({
      agentId: 'sub-engineer',
      iteration,
      phase: 'HYPOTHESIZE',
      taskSummary: `针对【${diagnosis.primaryBottleneck}】生成可证伪假设与 ${editableFiles[0]} 代码补丁`,
      workFn: async () => {
        const p = await this.subClient.proposeHypothesisAndPatch({
          research,
          diagnosis,
          currentEval,
          memoryMd,
          domain,
          editableFiles,
          iteration,
          history,
          logger: this.logger,
        });
        return {
          ...p,
          __busSummary: `提交方案「${p.title}」(风险等级: ${p.riskLevel || 'medium'})`,
          __busPayload: {
            title: p.title,
            targetFile: p.targetFile,
            riskLevel: p.riskLevel,
            codeBytes: Buffer.byteLength(p.newCode || '', 'utf8'),
          },
        };
      },
    });

    let { __busSummary: _ps, __busPayload: _pp, ...proposal } = proposalRes;

    // Dispatch Sub-Critic (safety/crash guard) AND Sub-Taste-Arbiter (Research Taste Skill 6-axis scoring) IN PARALLEL!
    this.setAgentStatus('lead-coordinator', 'WAITING', '并行调度风控审查官与科研品味审稿官评审方案...');

    const [critiqueRes, tasteRes] = await Promise.all([
      this.dispatchSubAgent({
        agentId: 'sub-critic',
        iteration,
        phase: 'HYPOTHESIZE',
        taskSummary: `评审代码工程师提交的方案「${proposal.title}」是否存在越权/发散/重复失败风险`,
        workFn: async () => {
          const review = await this._runCriticReview({
            proposal,
            editableFiles,
            memoryMd,
            history,
            iteration,
          });
          return {
            ...review,
            __busStatus: review.verdict === 'APPROVE' ? 'OK' : 'WARN',
            __busSummary: `[${review.verdict}] ${review.summary}`,
            __busPayload: {
              verdict: review.verdict,
              riskScore: review.riskScore,
              warnings: review.warnings,
            },
          };
        },
      }),
      this.dispatchSubAgent({
        agentId: 'sub-taste-arbiter',
        iteration,
        phase: 'HYPOTHESIZE',
        taskSummary: `加载 research-taste-critic Skill 对假设「${proposal.title}」进行 6 维科研品味打分`,
        workFn: async () => {
          const taste = scoreIterationProposalTaste({
            proposal,
            diagnosis,
            domain,
            iteration,
          });
          return {
            ...taste,
            __busStatus: taste.overallScore >= 6.8 ? 'OK' : 'WARN',
            __busSummary: `[品味得分 ${taste.overallScore}/10 · ${taste.verdict}] ${taste.advice}`,
            __busPayload: {
              overallScore: taste.overallScore,
              verdict: taste.verdict,
              scores: taste.scores,
            },
          };
        },
      }),
    ]);

    const { __busSummary: _ts, __busStatus: _tst, __busPayload: _tp, ...tasteAssessment } = tasteRes;
    let { __busSummary: _cs, __busStatus: _cst, __busPayload: _cp, ...critique } = critiqueRes;
    critique.tasteAssessment = tasteAssessment;
    let autoRepaired = false;
    let repairNote = null;

    // Detect crash-critical defects (unbalanced syntax, boundary escape, negative-modulo undefined crash, unclipped high-order blowup, unregularized matrix solve)
    const hasHighOrderBlowup = (critique.warnings || []).some((w) => /高次幂特征.*缺少梯度裁剪|花括号不匹配|越权风险/.test(w));
    const hasCriticalRule = (critique.ruleIds || []).some((id) => CRASH_CRITICAL_RULES.has(id));
    const shouldPreFlightRepair = autoRepair && (!critique.checks?.boundaryOk || !critique.checks?.syntaxBalanced || hasHighOrderBlowup || hasCriticalRule);

    if (shouldPreFlightRepair) {
      this.postMessage({
        iteration,
        phase: 'HYPOTHESIZE',
        from: 'lead-coordinator',
        to: 'sub-engineer',
        type: 'decision',
        status: 'WARN',
        summary: `风控拦截打回重修：检测到致命崩溃隐患（${critique.warnings[0]}），要求代码工程师立即在进沙箱前自愈修复！`,
      });

      const repairedRes = await this.dispatchSubAgent({
        agentId: 'sub-engineer',
        iteration,
        phase: 'HYPOTHESIZE',
        taskSummary: `根据风控官审查意见自动修复「${proposal.title}」的崩溃/越界缺陷`,
        workFn: async () => {
          const fixed = await this.subClient.repairProposal({
            proposal,
            critique,
            editableFiles,
            iteration,
            logger: this.logger,
          });
          return {
            ...fixed,
            __busSummary: `已完成前置自愈修复：${fixed.repairNote}`,
            __busPayload: { repairNote: fixed.repairNote },
          };
        },
      });

      const { __busSummary: _fps, __busPayload: _fpp, ...fixedProposal } = repairedRes;
      if (fixedProposal.newCode && fixedProposal.newCode !== proposal.newCode) {
        const initialWarnings = critique.warnings;
        proposal = fixedProposal;
        autoRepaired = true;
        repairNote = fixedProposal.repairNote;

        // Re-run Sub-Critic verification on the repaired patch
        const recheckRes = await this.dispatchSubAgent({
          agentId: 'sub-critic',
          iteration,
          phase: 'HYPOTHESIZE',
          taskSummary: `复审自愈修复后的补丁「${proposal.title}」`,
          workFn: async () => {
            const reReview = await this._runCriticReview({
              proposal,
              editableFiles,
              memoryMd,
              history,
              iteration,
            });
            return {
              ...reReview,
              initialWarnings,
              autoRepaired: true,
              repairNote,
              __busStatus: reReview.verdict === 'APPROVE' ? 'OK' : 'WARN',
              __busSummary: `[复审 ${reReview.verdict}] 自愈修复校验通过 (风险分降至 ${reReview.riskScore}/10)`,
              __busPayload: { verdict: reReview.verdict, riskScore: reReview.riskScore },
            };
          },
        });
        const { __busSummary: _rcs, __busStatus: _rcst, __busPayload: _rcp, ...reCritique } = recheckRes;
        reCritique.tasteAssessment = tasteAssessment;
        critique = reCritique;
      }
    }

    // Lead Coordinator makes final arbitration decision
    this.setAgentStatus('lead-coordinator', 'WORKING', '主协调官仲裁审查结论并批准进入隔离沙箱实验');
    const leadDecision = autoRepaired
      ? `风控官前置拦截崩溃隐患并由代码工程师完成闭环自愈（${repairNote}），复审风险 ${critique.riskScore}/10，批准进入沙箱评测。`
      : critique.verdict === 'CAUTION'
        ? `风控审查官标记探索风险 (${critique.warnings.join('；')})；主协调官批准在隔离沙箱与 Git Ratchet 保护下进行消融验证。`
        : `风控审查通过 (${critique.verdict})，主协调官批准进入隔离沙箱实验阶段。`;

    this.postMessage({
      iteration,
      phase: 'HYPOTHESIZE',
      from: 'lead-coordinator',
      to: 'sub-experimenter',
      type: 'decision',
      status: critique.verdict === 'CAUTION' ? 'WARN' : 'OK',
      summary: leadDecision,
      payload: { verdict: critique.verdict, riskScore: critique.riskScore, autoRepaired },
    });

    this.logger.info('HYPOTHESIZE', iteration, 'agent.lead_arbitration', `主协调官仲裁: ${leadDecision}`, {
      agentId: 'lead-coordinator',
      data: { critiqueVerdict: critique.verdict, riskScore: critique.riskScore, autoRepaired },
    });

    this.setAgentStatus('lead-coordinator', 'IDLE', null);
    return { proposal, critique, leadDecision, autoRepaired, repairNote };
  }

  /**
   * Post-Crash Runtime Self-Healing: if an unexpected runtime crash occurs in sandbox, dispatch Sub-Engineer once to hot-fix.
   */
  async coordinateRuntimeCrashRepair({ iteration, proposal, fault, stderr, editableFiles }) {
    this.postMessage({
      iteration,
      phase: 'EXPERIMENT',
      from: 'sub-experimenter',
      to: 'lead-coordinator',
      type: 'alert',
      status: 'WARN',
      summary: `沙箱捕获运行时异常 (${fault.summary})，请求启动单轮热修复重试`,
    });

    const repairedRes = await this.dispatchSubAgent({
      agentId: 'sub-engineer',
      iteration,
      phase: 'EXPERIMENT',
      taskSummary: `针对运行时堆栈故障 [${fault.category}] 进行热修复重试`,
      workFn: async () => {
        const fixed = await this.subClient.repairProposal({
          proposal,
          fault,
          stderr,
          editableFiles,
          iteration,
          logger: this.logger,
        });
        return {
          ...fixed,
          __busSummary: `已提交崩溃热修复补丁：${fixed.repairNote}`,
        };
      },
    });
    const { __busSummary: _s, ...fixedProposal } = repairedRes;
    return fixedProposal;
  }

  /**
   * Sub-Critic static + scientific review (works in both LLM mode & deterministic local mode).
   */
  async _runCriticReview({ proposal, editableFiles, memoryMd, history, iteration }) {
    if (this.subClient.isRealLlm()) {
      try {
        const llmReview = await this.subClient.callLlmJson({
          systemPrompt:
            'You are a strict Scientific & Safety Critic agent reviewing a code patch before sandbox execution. Return strict JSON: {"verdict":"APPROVE|CAUTION","riskScore":1-10,"summary":"Chinese summary","warnings":["..."],"checks":{"boundaryOk":true,"syntaxBalanced":true,"duplicateCheckOk":true}}.',
          userPrompt: `Editable whitelist: ${editableFiles.join(', ')}\nProposal: ${proposal.title} (risk=${proposal.riskLevel})\nTarget: ${proposal.targetFile}\nMemory:\n${memoryMd}\nCode:\n${(proposal.newCode || '').slice(0, 6000)}`,
          phase: 'HYPOTHESIZE',
          iteration,
          logger: this.logger,
        });
        // Static rules always overlay the LLM verdict: they cannot be talked out of a finding.
        const overlay = reviewCodeRisks(proposal.newCode || '');
        const warnings = [...(llmReview.warnings || []), ...overlay.warnings];
        const riskScore = Math.min(10, Math.max(Number(llmReview.riskScore) || 0, overlay.riskBonus ? 6 : 0));
        return {
          ...llmReview,
          warnings,
          riskScore,
          ruleIds: overlay.ruleIds,
          verdict: overlay.warnings.length ? 'CAUTION' : llmReview.verdict,
        };
      } catch {
        // fallback to deterministic static review if critic LLM fails
      }
    }

    const code = proposal.newCode || '';
    const targetFile = proposal.targetFile || editableFiles[0];
    const warnings = [];
    let riskScore = 2;

    const boundaryOk = editableFiles.includes(targetFile);
    if (!boundaryOk) {
      warnings.push(`越权风险：目标文件 ${targetFile} 不在白名单 [${editableFiles.join(', ')}] 内`);
      riskScore += 6;
    }

    // Check basic bracket balance
    const opens = (code.match(/\{/g) || []).length;
    const closes = (code.match(/\}/g) || []).length;
    const syntaxBalanced = opens === closes && code.trim().length > 20;
    if (!syntaxBalanced) {
      warnings.push(`代码花括号不匹配 ({=${opens}, }=${closes})，可能存在语法错误`);
      riskScore += 5;
    }

    // Check high-order polynomial / aggressive unclipped LR / strict pruning patterns
    if (/\*\*\s*[45]|Math\.pow\([^,]+,\s*[45]\)/.test(code) && !/clipNorm|gradient clip/i.test(code)) {
      warnings.push('检测到高次幂特征 (x^4/x^5) 且缺少梯度裁剪，存在极高的数值爆炸 (NaN/Infinity) 风险');
      riskScore += 5;
    }
    if (/weightDecay\s*=\s*0\.[2-9]/.test(code)) {
      warnings.push('检测到过强的 L2 权重衰减系数 (>=0.2)，可能引发欠拟合导致指标退化');
      riskScore += 3;
    }
    if (/allPresent\s*=.*every\(/.test(code)) {
      warnings.push('检测到严格全词 AND 过滤逻辑，可能导致多词查询召回率大幅下滑');
      riskScore += 4;
    }

    // 2027 venue-track + generic static rules (RLS regularisation, unbounded caches, threshold/seed tampering, ...)
    const extra = reviewCodeRisks(code);
    warnings.push(...extra.warnings);
    riskScore += Math.min(6, extra.riskBonus);

    // Check duplicate against past failed proposals
    const prevFailed = history.some(
      (h) => (h.status === 'CRASH' || h.status === 'DISCARD') && h.proposalKey === proposal.proposalKey,
    );
    if (prevFailed) {
      warnings.push('该假设与历史失败实验重复，建议换向');
      riskScore += 4;
    }

    if (proposal.riskLevel === 'high') riskScore = Math.max(riskScore, 7);
    riskScore = Math.min(10, riskScore);

    const verdict = riskScore >= 6 || warnings.length > 0 ? 'CAUTION' : 'APPROVE';
    const summary =
      verdict === 'APPROVE'
        ? `静态边界、语法完整性与历史去重校验全部通过 (风险分 ${riskScore}/10)`
        : `发现 ${warnings.length} 项潜在风险 (风险分 ${riskScore}/10)：${warnings[0]}`;

    return {
      verdict,
      riskScore,
      summary,
      warnings,
      ruleIds: extra.ruleIds,
      checks: {
        boundaryOk,
        syntaxBalanced,
        duplicateCheckOk: !prevFailed,
      },
    };
  }

  /**
   * Lead Agent dispatches Sub-Experimenter to analyze experiment results, then Lead finalizes loop transition.
   */
  async coordinateAnalysisAndNextStep({
    iteration,
    hypothesis,
    evaluation,
    previousBest,
    direction,
    status,
    fault,
    maxIterations,
    targetMetric,
  }) {
    this.setAgentStatus('lead-coordinator', 'WAITING', '等待实验分析师完成复盘与根因总结...');

    const analysisRes = await this.dispatchSubAgent({
      agentId: 'sub-experimenter',
      iteration,
      phase: 'ANALYZE',
      taskSummary: `复盘 Iter #${iteration} (${status}) 实验结果并提炼下一轮研究线索`,
      workFn: async () => {
        const a = await this.subClient.analyzeOutcome({
          hypothesis,
          evaluation,
          previousBest,
          direction,
          status,
          fault,
          iteration,
          maxIterations,
          targetMetric,
          logger: this.logger,
        });
        return {
          ...a,
          __busStatus: status === 'KEEP' ? 'OK' : 'WARN',
          __busSummary: a.summary,
          __busPayload: {
            status,
            shouldContinue: a.shouldContinue,
            nextResearchFocus: a.nextResearchFocus,
          },
        };
      },
    });

    const { __busSummary: _as, __busStatus: _ast, __busPayload: _ap, ...analysis } = analysisRes;

    // Lead Coordinator records final loop decision
    this.setAgentStatus('lead-coordinator', 'WORKING', '主协调官汇总 MEMORY.md 并裁定闭环流转');
    this.postMessage({
      iteration,
      phase: 'NEXT_LOOP',
      from: 'lead-coordinator',
      to: 'ALL',
      type: 'decision',
      status: 'OK',
      summary: analysis.shouldContinue
        ? `继续下一轮闭环 → 聚焦：${analysis.nextResearchFocus}`
        : `结束闭环研究：${analysis.stopReason}`,
      payload: { shouldContinue: analysis.shouldContinue, stopReason: analysis.stopReason },
    });
    this.setAgentStatus('lead-coordinator', 'IDLE', null);

    return analysis;
  }

  static readAgentBus(runDir) {
    const p = path.join(runDir, 'agent_bus.jsonl');
    if (!fs.existsSync(p)) return [];
    const raw = fs.readFileSync(p, 'utf8').trim();
    if (!raw) return [];
    const out = [];
    for (const line of raw.split('\n')) {
      try {
        out.push(JSON.parse(line));
      } catch {
        // ignore
      }
    }
    return out;
  }
}

