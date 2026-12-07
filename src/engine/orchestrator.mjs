import path from 'node:path';
import { EventEmitter } from 'node:events';
import { StructuredLogger } from '../logger/structuredLogger.mjs';
import { ExperimentSandbox } from './sandbox.mjs';
import { ResearchMemoryStore } from './memory.mjs';
import { MultiAgentCoordinator } from './multiAgent.mjs';
import {
  diagnoseExperimentFailure,
  diagnoseMetricRegression,
  createGenericFault,
  FAULT_CATEGORIES,
} from './diagnostics.mjs';

export const LOOP_PHASES = [
  'RESEARCH',
  'DIAGNOSE',
  'HYPOTHESIZE',
  'EXPERIMENT',
  'EVALUATE',
  'ANALYZE',
  'NEXT_LOOP',
];

/**
 * Parse primary metric & structured payload from evaluator stdout.
 */
export function parseEvaluationOutput(stdout = '', { metricJsonKey = 'primary_metric', metricRegex = null } = {}) {
  const lines = stdout.trim().split('\n').map((l) => l.trim()).filter(Boolean);
  // 1. Try parsing JSON from explicit marker line or last valid JSON line
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].replace(/^EVAL_RESULT:\s*/i, '');
    if (line.startsWith('{') && line.endsWith('}')) {
      try {
        const obj = JSON.parse(line);
        const val = Number(obj[metricJsonKey] ?? obj.primaryMetric ?? obj.metric);
        if (Number.isFinite(val)) {
          return {
            ok: true,
            primaryMetric: val,
            secondary: obj.secondary || obj.metrics || {},
            worstCases: obj.worstCases || obj.failureCases || [],
            raw: obj,
          };
        }
      } catch {
        // continue scanning
      }
    }
  }

  // 2. Fallback regex extraction
  if (metricRegex) {
    const re = new RegExp(metricRegex);
    const m = stdout.match(re);
    if (m && m[1] !== undefined) {
      const val = Number(m[1]);
      if (Number.isFinite(val)) {
        return { ok: true, primaryMetric: val, secondary: {}, worstCases: [], raw: { matched: m[0] } };
      }
    }
  }

  return { ok: false, primaryMetric: null, secondary: {}, worstCases: [], raw: null };
}

/**
 * Closed-Loop Auto-Research Orchestrator.
 */
export class AutoResearchOrchestrator extends EventEmitter {
  constructor({ runId, runDir, config }) {
    super();
    this.runId = runId;
    this.runDir = path.resolve(runDir);
    this.config = {
      title: config.title || `Research Run ${runId}`,
      templateId: config.templateId || 'custom',
      domain: config.domain || 'general',
      sourceWorkspaceDir: config.sourceWorkspaceDir,
      editableFiles: config.editableFiles || ['model.mjs'],
      evalCommand: config.evalCommand || 'node eval.mjs',
      metricName: config.metricName || 'val_mse',
      metricJsonKey: config.metricJsonKey || 'primary_metric',
      metricRegex: config.metricRegex || null,
      direction: config.direction || 'minimize', // 'minimize' | 'maximize'
      maxIterations: Number(config.maxIterations || 6),
      timeoutMs: Number(config.timeoutMs || 15000),
      targetMetric: config.targetMetric ?? null,
      enableOnlineResearch: config.enableOnlineResearch !== false,
      autoRepair: config.autoRepair !== false,
      stepDelayMs: Number(config.stepDelayMs ?? 120),
      llm: config.llm || { provider: 'builtin-local' },
      subAgentLlm: config.subAgentLlm || null,
    };

    this.logger = new StructuredLogger(this.runId, this.runDir);
    this.memory = new ResearchMemoryStore(this.runDir);
    this.sandbox = new ExperimentSandbox({
      sourceWorkspaceDir: this.config.sourceWorkspaceDir,
      runWorkspaceDir: path.join(this.runDir, 'workspace'),
      editableFiles: this.config.editableFiles,
      runId: this.runId,
      enableGit: config.enableGit !== false,
    });
    this.coordinator = new MultiAgentCoordinator({
      runId: this.runId,
      runDir: this.runDir,
      llmConfig: this.config.llm,
      subAgentLlmConfig: this.config.subAgentLlm,
      logger: this.logger,
    });

    this.logger.on('log', (entry) => this.emit('log', entry));
    this.coordinator.on('agents', (snap) => this.emit('agents', snap));
    this.coordinator.on('message', (msg) => this.emit('agent_message', msg));

    this.state = {
      runId: this.runId,
      title: this.config.title,
      templateId: this.config.templateId,
      domain: this.config.domain,
      status: 'IDLE', // IDLE | RUNNING | PAUSED | COMPLETED | STOPPED | FAILED
      currentPhase: 'INIT',
      currentIteration: 0,
      maxIterations: this.config.maxIterations,
      metricName: this.config.metricName,
      direction: this.config.direction,
      targetMetric: this.config.targetMetric,
      provider: this.config.llm.provider || 'builtin-local',
      model: this.config.llm.model || 'local-autonomous-v1',
      multiAgent: this.coordinator.getSnapshot(),
      baselineMetric: null,
      bestMetric: null,
      bestIteration: 0,
      bestSnapshotHash: null,
      gitEnabled: false,
      gitBranch: null,
      gitHeadSha: null,
      gitVersion: null,
      stopReason: null,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      phaseTimings: {},
      iterations: [],
      baselineEval: null,
    };

    this._championSnapshot = null;
    this._latestEval = null;
    this._lastAnalysis = null;
    this._stopRequested = false;
    this._pauseRequested = false;
    this._stepOnly = false;
    this._runningPromise = null;
    this._initialized = false;
  }

  _updateState(patch = {}) {
    Object.assign(this.state, patch, {
      multiAgent: this.coordinator.getSnapshot(),
      updatedAt: new Date().toISOString(),
    });
    this.memory.saveState(this.state);
    this.emit('state', this.getPublicState());
  }

  getPublicState() {
    return {
      ...this.state,
      faultCount: this.logger.getFaults().length,
      logCount: this.logger.entries.length,
    };
  }

  isImproved(candidate, currentBest) {
    if (currentBest === null || currentBest === undefined) return true;
    const eps = 1e-9;
    if (this.config.direction === 'minimize') {
      return candidate < currentBest - eps;
    }
    return candidate > currentBest + eps;
  }

  async _delay(ms) {
    if (ms > 0) await new Promise((r) => setTimeout(r, ms));
  }

  /**
   * Prepare isolated workspace and run baseline evaluation (Iteration #0).
   */
  async initialize() {
    if (this._initialized) return;
    this.memory.saveConfig(this.config);
    this._updateState({ status: 'RUNNING', currentPhase: 'INIT', currentIteration: 0 });

    this.logger.info('INIT', 0, 'run.init_start', `初始化闭环研究环境: ${this.config.title}`, {
      data: {
        domain: this.config.domain,
        editableFiles: this.config.editableFiles,
        evalCommand: this.config.evalCommand,
        metricName: this.config.metricName,
        direction: this.config.direction,
        provider: this.config.llm.provider,
      },
    });

    const prep = this.sandbox.prepare();
    const workDir = prep.runWorkspaceDir;
    this._championSnapshot = this.sandbox.takeSnapshot();
    this.logger.info(
      'INIT',
      0,
      'sandbox.prepared',
      prep.gitEnabled
        ? `已创建隔离实验沙箱并初始化 Git 仓库 (分支: ${prep.gitBranch}, ${prep.gitVersion})`
        : `已创建隔离实验沙箱并记录初始快照 (${this._championSnapshot.hash})`,
      {
        location: { file: workDir },
        data: {
          snapshotHash: this._championSnapshot.hash,
          gitEnabled: prep.gitEnabled,
          gitBranch: prep.gitBranch,
          gitVersion: prep.gitVersion,
          files: this.sandbox.listFiles(),
        },
      },
    );

    // Run Baseline Evaluation (Iteration 0)
    const baseStart = Date.now();
    this.logger.info('EVALUATE', 0, 'baseline.eval_start', `运行基线评测命令: ${this.config.evalCommand}`, {
      location: { command: this.config.evalCommand },
    });

    const execRes = await this.sandbox.runCommand(this.config.evalCommand, { timeoutMs: this.config.timeoutMs });
    this.memory.saveIterationArtifact(0, 'experiment_stdout.log', execRes.stdout);
    this.memory.saveIterationArtifact(0, 'experiment_stderr.log', execRes.stderr);

    const parsed = parseEvaluationOutput(execRes.stdout, this.config);
    if (execRes.exitCode !== 0 || execRes.timedOut || !parsed.ok) {
      const fault = diagnoseExperimentFailure({
        phase: 'INIT',
        iteration: 0,
        command: this.config.evalCommand,
        execResult: execRes,
        targetFile: this.config.editableFiles[0],
      });
      this.logger.critical('INIT', 0, 'baseline.eval_failed', `基线评测失败: ${fault.summary}`, {
        durationMs: Date.now() - baseStart,
        location: fault.location,
        fault,
      });
      this._updateState({ status: 'FAILED', stopReason: `基线评测失败: ${fault.summary}` });
      throw new Error(`Baseline evaluation failed: ${fault.summary}`);
    }

    this._latestEval = {
      ...parsed,
      durationMs: execRes.durationMs,
    };

    const baselineCommit = this.sandbox.commitBaseline({
      metricName: this.config.metricName,
      metricValue: parsed.primaryMetric,
      title: this.config.title,
    });
    const baseRefHash = baselineCommit?.shortSha || this._championSnapshot.hash;

    if (baselineCommit) {
      this.logger.info(
        'INIT',
        0,
        'git.commit_baseline',
        `Git 基线提交完成: ${baselineCommit.shortSha} (tag: ${baselineCommit.tag})`,
        { data: baselineCommit },
      );
    }

    this.memory.saveIterationArtifact(0, 'evaluation.json', {
      ...this._latestEval,
      gitCommit: baselineCommit,
    });
    this.memory.appendTsvRow({
      iteration: 0,
      snapshot: baseRefHash,
      metric: parsed.primaryMetric,
      deltaVsBest: 0,
      status: 'BASELINE',
      durationMs: execRes.durationMs,
      hypothesis: 'Initial Baseline',
    });

    this.logger.info(
      'INIT',
      0,
      'baseline.eval_done',
      `基线评测完成: ${this.config.metricName} = ${parsed.primaryMetric.toFixed(6)} (${execRes.durationMs}ms)`,
      {
        durationMs: Date.now() - baseStart,
        data: {
          primaryMetric: parsed.primaryMetric,
          secondary: parsed.secondary,
          worstCases: parsed.worstCases,
          gitCommit: baselineCommit,
        },
      },
    );

    this._updateState({
      baselineMetric: parsed.primaryMetric,
      bestMetric: parsed.primaryMetric,
      bestIteration: 0,
      bestSnapshotHash: baseRefHash,
      gitEnabled: this.sandbox.gitEnabled,
      gitBranch: this.sandbox.gitEnabled ? this.sandbox.gitBranch : null,
      gitHeadSha: baselineCommit?.shortSha || null,
      gitVersion: prep.gitVersion,
      baselineEval: this._latestEval,
    });

    this._initialized = true;
  }

  /**
   * Start or resume the autonomous closed loop.
   */
  start({ stepOnly = false } = {}) {
    if (this._runningPromise) return this._runningPromise;
    this._stopRequested = false;
    this._pauseRequested = false;
    this._stepOnly = stepOnly;

    this._runningPromise = this._runLoop()
      .catch((err) => {
        if (this.state.status !== 'FAILED') {
          this.logger.critical('SYSTEM', this.state.currentIteration, 'run.crashed', `引擎异常中断: ${err.message}`, {
            fault: createGenericFault({
              codePrefix: 'ORCH-CRASH',
              category: FAULT_CATEGORIES.RUNTIME_EXCEPTION,
              phase: this.state.currentPhase,
              iteration: this.state.currentIteration,
              summary: err.message,
              rootCause: '编排器在执行闭环阶段遇到未恢复异常。',
              evidence: err.stack || err.message,
              suggestedFix: '查看对应阶段的错误日志与故障详情。',
            }),
          });
          this._updateState({ status: 'FAILED', stopReason: err.message });
        }
      })
      .finally(() => {
        this._runningPromise = null;
      });

    return this._runningPromise;
  }

  pause() {
    this._pauseRequested = true;
    this.logger.info('SYSTEM', this.state.currentIteration, 'run.pause_requested', '收到暂停指令，当前迭代完成后将挂起');
  }

  stop() {
    this._stopRequested = true;
    this.logger.warn('SYSTEM', this.state.currentIteration, 'run.stop_requested', '收到终止指令，即将安全停止闭环');
  }

  async _runLoop() {
    if (!this._initialized) {
      await this.initialize();
    } else {
      this._updateState({ status: 'RUNNING' });
    }

    while (!this._stopRequested && this.state.currentIteration < this.config.maxIterations) {
      const nextIter = this.state.currentIteration + 1;
      const shouldContinue = await this._executeSingleIteration(nextIter);

      if (!shouldContinue) {
        this._updateState({ status: 'COMPLETED', currentPhase: 'COMPLETED' });
        this.logger.info('NEXT_LOOP', nextIter, 'run.completed', `闭环研究已完成: ${this.state.stopReason || 'done'}`);
        return;
      }

      if (this._stopRequested) {
        this._updateState({ status: 'STOPPED', stopReason: '用户手动停止' });
        return;
      }

      if (this._pauseRequested || this._stepOnly) {
        this._updateState({ status: 'PAUSED' });
        this.logger.info('NEXT_LOOP', nextIter, 'run.paused', this._stepOnly ? '单步迭代执行完毕，等待下一步指示' : '已按请求暂停研究闭环');
        return;
      }
    }

    if (this._stopRequested) {
      this._updateState({ status: 'STOPPED', stopReason: '用户手动停止' });
    } else if (this.state.status === 'RUNNING') {
      this._updateState({
        status: 'COMPLETED',
        currentPhase: 'COMPLETED',
        stopReason: this.state.stopReason || `已完成全部 ${this.config.maxIterations} 轮闭环研究`,
      });
    }
  }

  async _executeSingleIteration(iteration) {
    const iterStartedAt = Date.now();
    const prevBest = this.state.bestMetric;
    const phaseTimings = {};

    this._updateState({ currentIteration: iteration, currentPhase: 'RESEARCH', phaseTimings });
    this.logger.info('RESEARCH', iteration, 'iter.start', `========== 开始第 ${iteration}/${this.config.maxIterations} 轮多智能体闭环研究 ==========`, {
      agentId: 'lead-coordinator',
    });

    // ------------------------------------------------------------------
    // PHASE 1 & 2 (PARALLEL SUB-AGENTS): RESEARCH + DIAGNOSE
    // Lead Coordinator dispatches Sub-Researcher & Sub-Diagnostician in parallel!
    // ------------------------------------------------------------------
    const p12Start = Date.now();
    const memoryMd = this.memory.readMemoryMarkdown();
    const programMd = this.sandbox.listFiles().includes('program.md') ? this.sandbox.readFile('program.md') : '';

    const { research, diagnosis } = await this.coordinator.coordinateResearchAndDiagnosis({
      iteration,
      sandbox: this.sandbox,
      editableFiles: this.config.editableFiles,
      programMd,
      memoryMd,
      lastAnalysis: this._lastAnalysis,
      currentEval: this._latestEval,
      domain: this.config.domain,
      enableOnlineResearch: this.config.enableOnlineResearch,
    });

    const parallelMs = Date.now() - p12Start;
    phaseTimings.RESEARCH = research.durationMs || parallelMs;
    phaseTimings.DIAGNOSE = Math.max(1, parallelMs - Math.floor(phaseTimings.RESEARCH * 0.4));

    const researchArtifact = this.memory.saveIterationArtifact(iteration, 'research.json', {
      ...research,
      targetSnapshots: undefined,
    });
    const diagArtifact = this.memory.saveIterationArtifact(iteration, 'diagnosis.json', diagnosis);

    this.logger.info('RESEARCH', iteration, 'phase.end', `[调研员] 收集 ${research.references.length} 条文献/开源参考 (${research.onlineStatus})`, {
      agentId: 'sub-researcher',
      durationMs: phaseTimings.RESEARCH,
      location: { artifactPath: researchArtifact },
      data: { onlineStatus: research.onlineStatus, refCount: research.references.length },
    });

    this._updateState({ currentPhase: 'DIAGNOSE', phaseTimings });
    this.logger.info('DIAGNOSE', iteration, 'phase.end', `[诊断专家] ${diagnosis.summary}`, {
      agentId: 'sub-diagnostician',
      durationMs: phaseTimings.DIAGNOSE,
      location: { artifactPath: diagArtifact },
      data: { primaryBottleneck: diagnosis.primaryBottleneck, bottleneckCount: diagnosis.bottlenecks?.length || 0 },
    });
    await this._delay(this.config.stepDelayMs);

    // ------------------------------------------------------------------
    // PHASE 3: HYPOTHESIZE & PRE-FLIGHT CRITIQUE
    // Lead dispatches Sub-Engineer -> then Sub-Critic reviews -> Lead arbitrates
    // ------------------------------------------------------------------
    const p3Start = Date.now();
    this._updateState({ currentPhase: 'HYPOTHESIZE', phaseTimings });

    let { proposal, critique, leadDecision, autoRepaired, repairNote } = await this.coordinator.coordinateProposalAndCritique({
      iteration,
      research,
      diagnosis,
      currentEval: this._latestEval,
      memoryMd,
      domain: this.config.domain,
      editableFiles: this.config.editableFiles,
      history: this.state.iterations,
      autoRepair: this.config.autoRepair,
    });
    let repairStage = autoRepaired ? 'pre-flight-critic' : null;
    phaseTimings.HYPOTHESIZE = Date.now() - p3Start;

    const proposalArtifact = this.memory.saveIterationArtifact(iteration, 'proposal.json', {
      proposalKey: proposal.proposalKey || `iter-${iteration}`,
      title: proposal.title,
      rationale: proposal.rationale,
      expectedImpact: proposal.expectedImpact,
      riskLevel: proposal.riskLevel || 'medium',
      targetFile: proposal.targetFile || this.config.editableFiles[0],
      authorAgent: 'sub-engineer',
      autoRepaired,
      repairNote,
    });
    this.memory.saveIterationArtifact(iteration, 'critique.json', {
      ...critique,
      reviewerAgent: 'sub-critic',
      leadDecision,
      autoRepaired,
      repairNote,
    });

    this.logger.info('HYPOTHESIZE', iteration, 'phase.end', `[代码工程师 + 风控审查官] 假设「${proposal.title}」评审结论: ${critique.verdict} (风险分 ${critique.riskScore}/10)`, {
      agentId: 'sub-engineer',
      durationMs: phaseTimings.HYPOTHESIZE,
      location: { file: proposal.targetFile, artifactPath: proposalArtifact },
      data: { expectedImpact: proposal.expectedImpact, riskLevel: proposal.riskLevel, critiqueVerdict: critique.verdict, riskScore: critique.riskScore },
    });
    await this._delay(this.config.stepDelayMs);

    // ------------------------------------------------------------------
    // PHASE 4: EXPERIMENT (次智能体：实验分析师执行隔离沙箱实验)
    // ------------------------------------------------------------------
    const p4Start = Date.now();
    this._updateState({ currentPhase: 'EXPERIMENT', phaseTimings });
    this.coordinator.setAgentStatus('sub-experimenter', 'WORKING', `应用补丁并执行沙箱评测: ${this.config.evalCommand}`);
    const targetFile = proposal.targetFile || this.config.editableFiles[0];
    let patchResult = null;
    let execResult = null;
    let fault = null;
    let status = 'CRASH';
    let evaluation = { primaryMetric: null, secondary: {}, worstCases: [], durationMs: 0 };

    try {
      patchResult = this.sandbox.applyPatch(targetFile, proposal.newCode);
      const diffPath = this.memory.saveIterationArtifact(iteration, 'patch.diff', patchResult.unifiedDiff);
      this.logger.info(
        'EXPERIMENT',
        iteration,
        'sandbox.patch_applied',
        `[实验分析师] 补丁已应用至 ${targetFile} (+${patchResult.stats.additions} / -${patchResult.stats.deletions} 行)`,
        {
          agentId: 'sub-experimenter',
          location: { file: targetFile, artifactPath: diffPath },
          data: patchResult.stats,
        },
      );

      this.logger.info('EXPERIMENT', iteration, 'sandbox.exec_start', `[实验分析师] 启动独立实验评测: ${this.config.evalCommand}`, {
        agentId: 'sub-experimenter',
        location: { command: this.config.evalCommand },
      });

      execResult = await this.sandbox.runCommand(this.config.evalCommand, { timeoutMs: this.config.timeoutMs });
      const stdoutPath = this.memory.saveIterationArtifact(iteration, 'experiment_stdout.log', execResult.stdout);
      const stderrPath = this.memory.saveIterationArtifact(iteration, 'experiment_stderr.log', execResult.stderr);

      phaseTimings.EXPERIMENT = Date.now() - p4Start;
      this.logger.info(
        'EXPERIMENT',
        iteration,
        'sandbox.exec_done',
        `[实验分析师] 实验进程退出 (code=${execResult.exitCode}, timeout=${execResult.timedOut}, ${execResult.durationMs}ms)`,
        {
          agentId: 'sub-experimenter',
          durationMs: phaseTimings.EXPERIMENT,
          location: { command: this.config.evalCommand, artifactPath: execResult.exitCode === 0 ? stdoutPath : stderrPath },
          data: { exitCode: execResult.exitCode, timedOut: execResult.timedOut, execDurationMs: execResult.durationMs },
        },
      );
    } catch (err) {
      phaseTimings.EXPERIMENT = Date.now() - p4Start;
      const isSandboxGuard = /SANDBOX_VIOLATION/.test(err.message);
      fault = createGenericFault({
        codePrefix: isSandboxGuard ? 'SBX-GUARD' : 'PATCH',
        category: isSandboxGuard ? FAULT_CATEGORIES.SANDBOX_VIOLATION : FAULT_CATEGORIES.PATCH_APPLY_ERROR,
        phase: 'EXPERIMENT',
        iteration,
        severity: 'ERROR',
        summary: err.message,
        rootCause: isSandboxGuard
          ? '代码工程师尝试修改不可变评测文件或越界路径，被沙箱安全边界拦截。'
          : '补丁应用过程发生文件写入错误。',
        evidence: err.stack || err.message,
        suggestedFix: `仅允许修改白名单文件: [${this.config.editableFiles.join(', ')}]`,
        location: { file: targetFile },
      });
      fault.responsibleAgent = 'sub-engineer';
      fault.criticVerdict = critique.verdict;
      this.logger.error('EXPERIMENT', iteration, 'sandbox.patch_failed', fault.summary, {
        agentId: 'sub-experimenter',
        durationMs: phaseTimings.EXPERIMENT,
        location: fault.location,
        fault,
      });
    }
    this.coordinator.setAgentStatus('sub-experimenter', 'IDLE', null);
    await this._delay(this.config.stepDelayMs);

    // ------------------------------------------------------------------
    // PHASE 5: EVALUATE (客观测评 & Ratchet 决策)
    // ------------------------------------------------------------------
    const p5Start = Date.now();
    this._updateState({ currentPhase: 'EVALUATE', phaseTimings });
    let deltaVsPrevBest = null;
    let deltaVsBaseline = null;
    let postSnapshotHash = this.state.gitHeadSha || this._championSnapshot.hash;
    let gitResult = null;

    if (!fault && execResult) {
      let parsed = parseEvaluationOutput(execResult.stdout, this.config);

      // Runtime Crash Self-Heal Retry: if unexpected crash/explosion happened and autoRepair is enabled, allow 1 hot-fix retry!
      if ((execResult.exitCode !== 0 || execResult.timedOut || !parsed.ok) && this.config.autoRepair && !autoRepaired) {
        const firstFault = diagnoseExperimentFailure({
          phase: 'EXPERIMENT',
          iteration,
          command: this.config.evalCommand,
          execResult,
          targetFile,
          unifiedDiff: patchResult?.unifiedDiff || '',
        });
        this.logger.warn('EXPERIMENT', iteration, 'sandbox.self_heal_start', `[闭环自愈] 捕获运行时崩溃 (${firstFault.summary})，触发代码工程师自动热修复重试...`, {
          agentId: 'sub-experimenter',
          location: firstFault.location,
        });
        // Restore clean baseline before applying hotfix
        this.sandbox.restoreSnapshot(this._championSnapshot);
        const hotfixed = await this.coordinator.coordinateRuntimeCrashRepair({
          iteration,
          proposal,
          fault: firstFault,
          stderr: `${execResult.stderr || ''}\n${execResult.stdout || ''}`,
          editableFiles: this.config.editableFiles,
        });
        if (hotfixed?.newCode && hotfixed.newCode !== proposal.newCode) {
          proposal = hotfixed;
          autoRepaired = true;
          repairStage = 'runtime-self-heal';
          repairNote = hotfixed.repairNote || '运行时堆栈热修复成功';
          patchResult = this.sandbox.applyPatch(targetFile, proposal.newCode);
          this.memory.saveIterationArtifact(iteration, 'patch.diff', patchResult.unifiedDiff);
          execResult = await this.sandbox.runCommand(this.config.evalCommand, { timeoutMs: this.config.timeoutMs });
          this.memory.saveIterationArtifact(iteration, 'experiment_stdout.log', execResult.stdout);
          this.memory.saveIterationArtifact(iteration, 'experiment_stderr.log', execResult.stderr);
          parsed = parseEvaluationOutput(execResult.stdout, this.config);
        }
      }

      if (execResult.exitCode !== 0 || execResult.timedOut || !parsed.ok) {
        status = 'CRASH';
        fault = diagnoseExperimentFailure({
          phase: 'EXPERIMENT',
          iteration,
          command: this.config.evalCommand,
          execResult,
          targetFile,
          unifiedDiff: patchResult?.unifiedDiff || '',
        });
        fault.responsibleAgent = 'sub-engineer';
        fault.criticVerdict = critique.verdict;
        fault.criticNote = critique.summary;
        evaluation = {
          primaryMetric: null,
          secondary: {},
          worstCases: [],
          durationMs: execResult.durationMs,
          exitCode: execResult.exitCode,
          timedOut: execResult.timedOut,
        };
        // Automatic Git Ratchet Rollback (archive failed ref + git reset --hard HEAD)
        gitResult = this.sandbox.rollbackFailed({
          iteration,
          status: 'CRASH',
          title: proposal.title,
          details: `Fault: ${fault.faultCode} (${fault.category})\n${fault.summary}`,
          fallbackSnapshot: this._championSnapshot,
        });
        postSnapshotHash = gitResult?.archivedSha || gitResult?.rolledBackTo || this._championSnapshot.hash;
        this.logger.error(
          'EVALUATE',
          iteration,
          'ratchet.crash_rollback',
          gitResult
            ? `实验崩溃：已归档失败提交至 ${gitResult.archivedRef || 'none'} (${gitResult.archivedSha || '-'})，并执行 git reset --hard 回滚至 ${gitResult.rolledBackTo}`
            : `实验失败并已自动回滚至快照 ${this._championSnapshot.hash}: ${fault.summary}`,
          {
            location: fault.location,
            fault,
            data: { gitResult },
          },
        );
      } else {
        evaluation = {
          primaryMetric: parsed.primaryMetric,
          secondary: parsed.secondary,
          worstCases: parsed.worstCases,
          durationMs: execResult.durationMs,
          exitCode: execResult.exitCode,
        };
        deltaVsPrevBest = parsed.primaryMetric - prevBest;
        deltaVsBaseline = parsed.primaryMetric - this.state.baselineMetric;

        if (this.isImproved(parsed.primaryMetric, prevBest)) {
          status = 'KEEP';
          this._championSnapshot = this.sandbox.takeSnapshot();
          gitResult = this.sandbox.commitKeep({
            iteration,
            title: proposal.title,
            metricName: this.config.metricName,
            prevBest,
            metricValue: parsed.primaryMetric,
            delta: deltaVsPrevBest,
            bottleneck: diagnosis.primaryBottleneck,
          });
          postSnapshotHash = gitResult?.shortSha || this._championSnapshot.hash;
          this._latestEval = evaluation;

          this._updateState({
            bestMetric: parsed.primaryMetric,
            bestIteration: iteration,
            bestSnapshotHash: postSnapshotHash,
            gitHeadSha: gitResult?.shortSha || this.state.gitHeadSha,
          });

          this.logger.info(
            'EVALUATE',
            iteration,
            'ratchet.kept',
            `[KEEP] 新最优达成! ${this.config.metricName}: ${prevBest.toFixed(6)} → ${parsed.primaryMetric.toFixed(6)} (Δ=${deltaVsPrevBest >= 0 ? '+' : ''}${deltaVsPrevBest.toFixed(6)})${gitResult ? ` · git commit ${gitResult.shortSha} (${gitResult.tag})` : ''}`,
            {
              data: {
                metric: parsed.primaryMetric,
                prevBest,
                deltaVsPrevBest,
                deltaVsBaseline,
                snapshotHash: postSnapshotHash,
                gitCommit: gitResult,
                secondary: parsed.secondary,
              },
            },
          );
        } else {
          status = 'DISCARD';
          fault = diagnoseMetricRegression({
            iteration,
            metricName: this.config.metricName,
            direction: this.config.direction,
            currentValue: parsed.primaryMetric,
            bestValue: prevBest,
            hypothesisTitle: proposal.title,
            targetFile,
            unifiedDiff: patchResult?.unifiedDiff || '',
            evalDetails: evaluation,
          });
          fault.responsibleAgent = 'sub-engineer';
          fault.criticVerdict = critique.verdict;
          fault.criticNote = critique.summary;
          // Automatic Git Ratchet Rollback
          gitResult = this.sandbox.rollbackFailed({
            iteration,
            status: 'DISCARD',
            title: proposal.title,
            details: `Metric regression: ${this.config.metricName}=${parsed.primaryMetric} vs best=${prevBest}`,
            fallbackSnapshot: this._championSnapshot,
          });
          postSnapshotHash = gitResult?.archivedSha || gitResult?.rolledBackTo || this._championSnapshot.hash;
          this.logger.warn(
            'EVALUATE',
            iteration,
            'ratchet.discard_rollback',
            gitResult
              ? `[DISCARD] 指标未优于最优 (${parsed.primaryMetric.toFixed(6)} vs ${prevBest.toFixed(6)})，已归档至 ${gitResult.archivedRef || '-'} 并 git reset --hard 回滚至 ${gitResult.rolledBackTo}`
              : `[DISCARD] 指标未优于当前最优 (${parsed.primaryMetric.toFixed(6)} vs ${prevBest.toFixed(6)})，已自动回滚至 ${this._championSnapshot.hash}`,
            {
              location: fault.location,
              fault,
              data: { metric: parsed.primaryMetric, prevBest, deltaVsPrevBest, gitResult },
            },
          );
        }
      }
    } else if (fault) {
      // Sandbox guard or patch failure -> ensure clean rollback
      gitResult = this.sandbox.rollbackFailed({
        iteration,
        status: 'CRASH',
        title: proposal.title,
        details: fault.summary,
        fallbackSnapshot: this._championSnapshot,
      });
    }

    phaseTimings.EVALUATE = Date.now() - p5Start;
    this.memory.saveIterationArtifact(iteration, 'evaluation.json', {
      status,
      primaryMetric: evaluation.primaryMetric,
      prevBest,
      deltaVsPrevBest,
      deltaVsBaseline,
      secondary: evaluation.secondary,
      worstCases: evaluation.worstCases,
      durationMs: evaluation.durationMs,
      snapshotHash: postSnapshotHash,
      gitResult,
      fault,
    });

    this.memory.appendTsvRow({
      iteration,
      snapshot: postSnapshotHash,
      metric: evaluation.primaryMetric,
      deltaVsBest: deltaVsPrevBest,
      status,
      durationMs: evaluation.durationMs,
      hypothesis: proposal.title,
    });
    await this._delay(this.config.stepDelayMs);

    // ------------------------------------------------------------------
    // PHASE 6: ANALYZE (实验分析师复盘 + 主协调官决策更新 MEMORY.md)
    // ------------------------------------------------------------------
    const p6Start = Date.now();
    this._updateState({ currentPhase: 'ANALYZE', phaseTimings });

    const analysis = await this.coordinator.coordinateAnalysisAndNextStep({
      iteration,
      hypothesis: proposal,
      evaluation,
      previousBest: prevBest,
      direction: this.config.direction,
      status,
      fault,
      maxIterations: this.config.maxIterations,
      targetMetric: this.config.targetMetric,
    });
    this._lastAnalysis = analysis;
    phaseTimings.ANALYZE = Date.now() - p6Start;

    const analysisArtifact = this.memory.saveIterationArtifact(iteration, 'analysis.json', analysis);
    this.logger.info('ANALYZE', iteration, 'phase.end', `[实验分析师] ${analysis.summary}`, {
      agentId: 'sub-experimenter',
      durationMs: phaseTimings.ANALYZE,
      location: { artifactPath: analysisArtifact },
      data: { keyTakeaways: analysis.keyTakeaways, nextResearchFocus: analysis.nextResearchFocus },
    });

    const iterRecord = {
      iteration,
      proposalKey: proposal.proposalKey || `iter-${iteration}`,
      status, // KEEP | DISCARD | CRASH
      hypothesisTitle: proposal.title,
      riskLevel: proposal.riskLevel || 'medium',
      targetFile,
      primaryBottleneck: diagnosis.primaryBottleneck,
      primaryMetric: evaluation.primaryMetric,
      prevBest,
      bestAfter: this.state.bestMetric,
      deltaVsPrevBest,
      deltaVsBaseline,
      secondary: evaluation.secondary || {},
      snapshotHash: postSnapshotHash,
      gitCommitSha: gitResult?.shortSha || gitResult?.archivedSha || null,
      gitRef: gitResult?.tag || gitResult?.archivedRef || null,
      diffStats: patchResult?.stats || { additions: 0, deletions: 0 },
      durationMs: Date.now() - iterStartedAt,
      execDurationMs: evaluation.durationMs || 0,
      phaseTimings: { ...phaseTimings },
      analysisSummary: analysis.summary,
      nextResearchFocus: analysis.nextResearchFocus,
      referenceCount: research.references.length,
      onlineStatus: research.onlineStatus,
      critiqueVerdict: critique.verdict,
      critiqueRiskScore: critique.riskScore,
      autoRepaired,
      repairStage,
      repairNote,
      fault: fault
        ? {
            faultCode: fault.faultCode,
            category: fault.category,
            phase: fault.phase,
            severity: fault.severity,
            summary: fault.summary,
            rootCause: fault.rootCause,
            suggestedFix: fault.suggestedFix,
            responsibleAgent: fault.responsibleAgent || 'sub-engineer',
            criticVerdict: fault.criticVerdict || null,
            location: fault.location,
          }
        : null,
      ts: new Date().toISOString(),
    };

    const nextIterations = [...this.state.iterations, iterRecord];
    this.memory.updateMemoryMarkdown({
      runMeta: {
        runId: this.runId,
        title: this.config.title,
        metricName: this.config.metricName,
        direction: this.config.direction,
        baselineMetric: this.state.baselineMetric,
        bestMetric: this.state.bestMetric,
        bestIteration: this.state.bestIteration,
      },
      iterations: nextIterations,
    });

    this.logger.info('ANALYZE', iteration, 'memory.updated', '已将本轮实验结论与失败教训沉淀至 MEMORY.md 与 results.tsv');

    // ------------------------------------------------------------------
    // PHASE 7: NEXT_LOOP (闭环流转决策)
    // ------------------------------------------------------------------
    this._updateState({
      currentPhase: 'NEXT_LOOP',
      iterations: nextIterations,
      stopReason: analysis.stopReason || this.state.stopReason,
      phaseTimings,
    });

    if (analysis.shouldContinue) {
      this.logger.info('NEXT_LOOP', iteration, 'loop.continue', `闭环继续 → 下一轮调研焦点: ${analysis.nextResearchFocus}`);
    } else {
      this.logger.info('NEXT_LOOP', iteration, 'loop.stop', `满足收敛/停止条件: ${analysis.stopReason}`);
    }

    await this._delay(this.config.stepDelayMs);
    return analysis.shouldContinue;
  }
}
