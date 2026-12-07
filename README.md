# AutoResearch Loop Studio — 闭环自主研究与故障定位系统

一个零外部依赖、开箱即用的**闭环自主研究系统 (Closed-Loop Autonomous Research System)**，融合了 GitHub 上最受认可的开源 Auto-Research 架构思想：

- **Andrej Karpathy `karpathy/autoresearch`（Karpathy Loop）**：严格隔离不可变评测脚本 (`eval.mjs`) 与单一/白名单可编辑目标文件 (`model.mjs` / `ranker.mjs`)，以 `program.md` 作为研究宪章，采用 **Ratchet（棘轮机制）** 自动保留提升并回滚退化/崩溃，持续产出 `results.tsv`。
- **Sakana AI `AI-Scientist` & `SamuelSchmidgall/AgentLaboratory`**：完整的 7 阶段科研闭环（独立文献与代码调研 → 瓶颈诊断 → 提出假设方案 → 沙箱实验 → 客观测评 → 分析沉淀 `MEMORY.md` → 驱动下一轮继续调研）。
- **Microsoft `RD-Agent`**：面向工程优化的故障感知反馈闭环与可视化监控控制台。

---

## 多智能体主从协同架构 (1 主协调官 + 5 专业次智能体)

系统内置真实的主从多智能体编排与通信总线（`src/engine/multiAgent.mjs` + `runs/<runId>/agent_bus.jsonl`），支持为主智能体与次智能体分别指定不同模型（如主协调官用强推理模型，次智能体用高速模型）：

| 层级 | 智能体 | 核心职责 |
| :--- | :--- | :--- |
| **主智能体** | `🧠 lead-coordinator` 首席研究协调官 | 全局统筹 7 阶段闭环、**并行派发**调研与诊断次智能体、仲裁风控评审意见、决策 Git Ratchet 与下一轮研究方向 |
| **次智能体 1** | `📚 sub-researcher` 独立调研员 | 扫描代码结构与 `program.md`，实时检索 arXiv / GitHub 文献并提炼技术方案 |
| **次智能体 2** | `🩺 sub-diagnostician` 瓶颈诊断专家 | **与调研员并行运行**，剖析评测最差样本与历史失败记忆，量化定位核心瓶颈 |
| **次智能体 3** | `🛠️ sub-engineer` 方案与代码工程师 | 综合调研与诊断结果，生成可证伪假设与目标文件完整代码补丁 |
| **次智能体 4** | `🛡️ sub-critic` 评审与风控官 | **实验前前置审查**补丁的白名单边界、语法完整性、历史重复失败与数值发散风险 |
| **次智能体 5** | `🧪 sub-experimenter` 实验与复盘分析师 | 沙箱执行评测、Git Ratchet 提交/归档回滚、故障根因定位并撰写结构化复盘 |

## 核心 7 阶段闭环流程

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                                                                     ▼
  │   [1. RESEARCH 独立调研] ──▶ [2. DIAGNOSE 发现问题] ──▶ [3. HYPOTHESIZE 改进方案]
  │          ▲                                                          │
  │          │                                                          ▼
  │   [7. NEXT_LOOP 继续调研] ◀── [6. ANALYZE 分析沉淀] ◀── [5. EVALUATE 客观测评] ◀── [4. EXPERIMENT 沙箱实验]
  │                                     │                         │
  │                                     ▼                         ▼
  │                                 MEMORY.md               KEEP (锁定新最优)
  │                                results.tsv            DISCARD / CRASH (自动回滚 + 根因日志)
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 快速启动

### 1. 一键启动可视化控制台 (Windows)
双击 `start.cmd`，或在 PowerShell 中运行：
```powershell
.\start.ps1
```
启动器会自动检测本机 `node`（如未全局安装则自动使用 T3 Code 内置 Node.js 24 运行时），并自动打开浏览器访问：`http://127.0.0.1:4173`。

### 2. 命令行模式 (CLI)
```powershell
# 查看内置研究模板
node cli.mjs templates

# 运行 ML 非线性回归闭环研究（6 轮）
node cli.mjs run --template ml-nano-regression --iterations 6

# 运行混合检索引擎 (BM25F / NDCG@5) 闭环研究（4 轮）
node cli.mjs run --template hybrid-search-ranker --iterations 4

# 查看某次运行的全部故障根因定位报告
node cli.mjs diagnose <runId>

# Git 版本管理（项目主仓库 & 每次实验的独立 Git 仓库）
node cli.mjs git status
node cli.mjs git commit "feat: save checkpoint"
node cli.mjs git log [runId]
node cli.mjs git show <runId|project> <commitShaOrRef>
```

---

## Git 版本管理与棘轮机制 (Git Ratchet)

系统采用**双层 Git 管理**（自动检测本机 `git` / WinGet `MinGit`）：
1. **项目主仓库 (`.git` + `.gitignore`)**：版本化管理引擎源码、前端界面、研究模板与测试用例（`runs/` 默认忽略以避免嵌套仓库冲突），支持在可视化控制台的「🔀 Git 版本与提交历史」页或 CLI 一键 `git status` / `git commit` / `git show`。
2. **实验沙箱独立仓库 (`runs/<runId>/workspace/.git`)**：
   - 每次研究自动创建独立分支 `autoresearch/<runId>`，基线打上 `iter-0-baseline` 标签。
   - **KEEP（指标提升）**：自动 `git add -A && git commit` 提交至主分支并打标签 `iter-N-keep`，记录真实 Commit SHA 至 `results.tsv`、`MEMORY.md` 与 `events.jsonl`。
   - **DISCARD / CRASH（退化或崩溃）**：通过 `git commit-tree` 将失败现场无污染地归档至 `refs/autoresearch/failed/iter-N-<status>`，随后严格执行 `git reset --hard HEAD && git clean -fd` 回滚至上一个最优提交——既保持主线干净，又可随时 `git show` 回溯任何一次失败实验！

### 3. 接入真实 LLM（可选）
系统内置 **本地自主研究引擎 (`builtin-local`)**（免 API Key 开箱即用，可真实运行代码诊断、补丁生成、沙箱实验与故障回滚）。
如需对**任意自定义本地项目**运行自主研究，可在可视化界面点击「+ 新建闭环研究」或 CLI 指定：
- `openai-compatible`（支持 OpenAI、DeepSeek、SiliconFlow、OpenRouter、本地 Ollama 等）
- `anthropic`（Claude Messages API）

---

## 结构化日志与故障根因定位体系

每次研究运行在 `runs/<runId>/` 下自动落盘完整审计链路：

| 文件 / 目录 | 作用 |
| :--- | :--- |
| `events.jsonl` | 机器可解析结构化事件流（含 `seq`、`id`、`iteration`、`phase`、`level`、`durationMs`、`location`、`fault`、`data`） |
| `trace.log` | 人类可读的带时间戳/阶段标签/故障块追踪日志 |
| `MEMORY.md` | 跨轮次滚动研究记忆（已确认有效方案 + 失败教训黑名单 + 下一轮研究方向） |
| `results.tsv` | Karpathy 风格实验台账（每轮快照哈希、主指标、Δ、KEEP/DISCARD/CRASH、耗时、假设标题） |
| `iterations/iter_00N/` | 单轮全量现场：`research.json`、`diagnosis.json`、`proposal.json`、`patch.diff`、`experiment_stdout.log`、`experiment_stderr.log`、`evaluation.json`、`analysis.json` |

### 故障自动分类 (Fault Taxonomy)
`src/engine/diagnostics.mjs` 自动识别并定位以下 10 类问题，提取文件/行号堆栈与相关 Diff Hunk：
- `SYNTAX_ERROR`（语法错误）
- `RUNTIME_EXCEPTION`（运行时异常）
- `NUMERICAL_INSTABILITY`（NaN / Infinity / 梯度爆炸）
- `TIMEOUT`（沙箱执行超时）
- `METRIC_REGRESSION`（指标退化并触发 Ratchet 回滚）
- `EVAL_CONTRACT_VIOLATION`（评测输出契约解析失败）
- `SANDBOX_VIOLATION`（越权修改不可变文件被拦截）
- `LLM_API_ERROR`（大模型接口异常）
- `NETWORK_ERROR`（arXiv/GitHub 检索失败并自动降级）
- `PATCH_APPLY_ERROR`（补丁写入异常）
