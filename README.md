# Research Loop Studio — 闭环自主研究与故障定位可视化系统

> 🌐 **在线交互看板 (GitHub Pages 免后端预览)**：[**https://jnlin-re.github.io/research-loop-studio/**](https://jnlin-re.github.io/research-loop-studio/)  
> 📦 **完整代码仓库**：[**https://github.com/jnlin-re/research-loop-studio**](https://github.com/jnlin-re/research-loop-studio)（含 Node.js 实时多智能体闭环引擎、冻结 `3.6B π0.5 / 5.00B Wan2.2` 单卡 A100 实验桥接、**ICML 2027 (`SP-NW-Kin v4.8`)** 与 **ACL 2027 (`v3.6-ACL`)** 双顶会 LaTeX 论文手稿及全部出版级矢量图表）

一个零外部依赖、开箱即用的**闭环自主研究系统 (Closed-Loop Autonomous Research System)**，融合了主流开源闭环科研智能体架构思想：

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

# 查看某次运行的全部故障根因定位报告 / 导出完整研究总结报告
node cli.mjs diagnose <runId>
node cli.mjs report <runId>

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


---

## 2027 顶会双赛道：ICML 2027 × ICDCS 2027（正交 Auto-Research）

同一条主线「流式视频世界模型推理优化 → 解耦接入具身 WAM」切成两个互不重叠的赛道，共用同一套闭环基建（多智能体 + Git Ratchet + 结构化日志）：

| 赛道 | 工作区 | 唯一可编辑文件 | 不可变评测 | 主指标 (maximize) | 基线 → 最优（内置引擎实测） |
| :-- | :-- | :-- | :-- | :-- | :-- |
| **A · ICML 2027（算法层）** | `workspaces/icml2027-streaming-wam-inference` | `streaming_wam_engine.mjs` | `world.mjs` + `eval.mjs` | `composite_score` | 0.129 → 0.787 |
| **B · ICDCS 2027（系统层）** | `workspaces/icdcs2027-edge-cloud-wam` | `edge_cloud_scheduler.mjs` | `traces.mjs` + `eval.mjs` | `system_slo_score` | 0.177 → 0.724 |

```powershell
node cli.mjs run --template icml2027-streaming-wam-inference --offline
node cli.mjs run --template icdcs2027-edge-cloud-wam --offline
```

**范围与诚实声明**
- 两条赛道的评测都是**可复现的数学/Trace 仿真**，不是真实 GPU 或真机测量。赛道 A 预留了 `WAM_TRACE_JSON` 桥接（schema 见其 `program.md`）来接入真实 `Wan2.1 + VPP2/Long-WAM` 离线轨迹；真实导出脚本需要 CUDA GPU，本机（Intel UHD 770，无 NVIDIA GPU）无法验证。
- 内置 `builtin-local` 引擎的“提案”来自**脚本化阶梯** `src/engine/ladders/*`：每个阶段都是真实可运行的完整文件，其中夹杂故意的失败探索（门控熔断 / 运行时异常）以演练 Ratchet、回滚、故障定位与风控预审。它不是在自由搜索；接入 `openai-compatible` / `anthropic` 才会自由探索。
- `sub-critic` 的静态规则（`src/engine/criticRules.mjs`）是对去注释源码的启发式检查（RLS 缺正则、无界缓存、读取评测文件、随机种子/阈值篡改、实时维度/步数、过度压缩、负下标取模等），属于**预警而非证明**；这些规则与阶梯由同一方撰写，命中情况不构成独立验证。

## 投稿合规中心（Web: 📅 投稿合规 / CLI）

```powershell
node cli.mjs deadlines                         # AoE 倒计时（逐条标注日期来源）
node cli.mjs bib verify refs.bib               # 联网：arXiv / Crossref 验真；--offline 仅做格式/幻觉特征检查
node cli.mjs bib verify --curated              # 验证系统内置文献库本身
node cli.mjs disclosure <runId> --venue icml   # ICML「AI Disclosure Statement」LaTeX
node cli.mjs disclosure <runId> --venue icdcs  # IEEE ICDCS「Acknowledgments」AI 披露段落
```

- 验真状态：`verified`（记录存在且标题/第一作者一致）、`mismatch`（标识符能解析但标题/作者对不上）、`not_found`、`suspicious`（离线时已发现硬伤）、`unverified`（离线/网络失败，**不会**被当作通过）。`verified` 只证明“这篇论文存在且与条目一致”，不证明它支持你的论点。
- 披露声明只陈述台账能证明的事实（引擎/模型、迭代数、KEEP/回滚计数、指标变化）；“作者已人工核验”等表述被刻意留为 `[AUTHORS TO CONFIRM]` 占位符，措辞与位置请对照官方 2027 作者须知。
