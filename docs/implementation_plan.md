# IdeaKit (`ideakit`) 工程架构规范与源码级合并实施方案 (v2.1)

## 一、 项目定位与两条核心准入铁律

本项目构建一个聚焦 **AI/CS 垂直领域科研构思生成与评测（Idea Generation & Evaluation）** 的标准 Python 工具包（包名 **`ideakit`**）。

全工程严格执行以下**三条硬性边界**：
1. **100% 推理期免训练（Training-Free / Inference-Native）**：全库不包含任何模型微调（SFT / DPO / RL）流程。用户**只需挂载本地 `vLLM` 端点或提供云端商业/聚合 `API Key`** 即可运行全部构思与评测方法。任何依赖专属微调权重或特殊训练控制符的方法（如 `CycleResearcher`、`LDC`、`MoRI`、`HypER`）均不混入本库。
2. **100% 真实官方开源源码对标（Verified Open-Source Codebase Only）**：仅收录拥有真实、完整官方开源 GitHub 代码库的方法与评测器；对于闭源系统（如 Google `Co-Scientist`）、空壳占位仓库（如 `kyZhao-1/Deep-Ideation`、`UniverseTBD/hypogen-cs`）或未开放代码工作（如 `MindFlow`、`Tree-of-Ideas`、`IdeaSynth`），坚决不做猜测式“伪复现”。
3. **零重型外部基础设施绑架（Zero Heavy External Infra）**：平替原开源研究脚本中笨重的外部依赖（如 `CoI-Agent` 的 Java JDK11 + GROBID、`SciPIP` 的本地 Neo4j 图数据库、`NOVA` 的私有 FAISS HTTP 服务、`VirSci / SciMuse` 的数十 GB 离线静态数据包），统一收敛至 **`OpenAlex + Semantic Scholar + arXiv/Ar5iv + GitHub` 异步检索客户端 + 本地 SQLite 缓存 + 纯内存知识结构 + 纯 NumPy 向量几何计算**。

---

## 二、 统一四层架构设计（如何严丝合缝覆盖全部 16 个真开源方法）

### 第 1 层：云边协同模型与学术检索底座 (`ideakit.backends`)
1. **`AsyncLLMGateway` (`backends/llm.py`)**
   - 支持本地 `vLLM`、标准 OpenAI-Compatible 网关与主流云端 API；支持 `RuntimeModelRouting` 角色级路由（`default_llm` 主力生成、`cheap_llm` 高频轻量检索改写/粗筛、`critic_llm` 严谨度审查与锦标赛裁判）。
   - **推理模型思维链无损兼容**：针对 `DeepSeek-R1`、`Qwen3-Thinking`、`QwQ` 等模型，自动识别并剥离 `reasoning_content` 或 `<think>...</think>` 标签独立归档至轨迹日志，避免在开启思维链时强行施加第 0 Token JSON 语法锁扼杀推理深度，并内置确定性 JSON 提取修复与轻量 Schema 自愈重试。
2. **`UnifiedEmbeddingClient` & 纯 NumPy 几何库 (`backends/embeddings.py`)**
   - 统一对接 `/v1/embeddings`（默认适配本地 `vllm serve BAAI/bge-m3 --task embed --port 8001` 及各类云端向量 API），配 SQLite 向量缓存。
   - 纯 `NumPy` 实现：余弦相似度矩阵、贪心阈值去重（对齐 Stanford `0.8` 阈值）、K-Means / 邻近图聚类（对齐 `NOVA`）、核矩阵特征值指数熵（`Vendi Score`）与最大独立有效集（`Yield`）。
3. **`UnifiedLiteratureClient` & 三重防穿越时间锁 (`backends/literature.py` & `backends/cache.py`)**
   - 集成 **`OpenAlex`（免 Key 高速主源）+ `Semantic Scholar` + `arXiv / Ar5iv HTML 章节提取` + `GitHub REST 搜索`**，所有请求落盘本地 SQLite 缓存。
   - **Strict Temporal Firewall（`cutoff_date` 历史回测防泄漏）**：当设置 `cutoff_date` 时，① 强制过滤论文发表日 `<= cutoff_date`；② 屏蔽包含未来引用的今日总引用数排序；③ 校验 arXiv 版本时间戳防止未来修订版泄漏；④ GitHub 检索自动附加 `created:<=YYYY-MM-DD pushed:<=YYYY-MM-DD`。

### 第 2 层：四种按需构建的轻量内存知识结构 (`ideakit.core.knowledge`)
- **`PaperPool`**：结构化文献列表 + 可选实证观测样本/实验失败日志（支撑 `stanford_ideator`, `ai_scientist_ideator`, `moose_hierarchical`, `nova`, `hyporefine`, `ideaspark`, `iris_mcts`, `flowpie`, `ideagent_qd`）。
- **`CitationChain`**：沿引用时间脉络串联的前驱 → 核心锚点 → 演进趋势双向链（支撑 `chain_of_ideas`，免除 Java GROBID）。
- **`ConceptGraph`**：从检索文献与 OpenAlex Concepts 实时构建的实体共现与跨子领域远距概念桥接图（支撑 `research_agent`, `scimon`, `scimuse`, `sciagents`, `scipip`，免除 Neo4j 与 Zenodo 离线大包）。
- **`ScholarGraph`**：从相关代表作实时提取的多元学者研究画像与学者-论文异构二部图（支撑 `virsci` 与 `research_town`，免除百 GB AMiner 离线库）。

### 第 3 层：五类可自定义原子算子 × 四种标准执行引擎 (`ideakit.core.operator` & `engines`)
- **五类标准原子算子基类**（均接收并返回共享状态黑板 `IdeationState`，支持 `OpA | OpB` 管道串联、`OpA & OpB` 并行分支及 `@register_operator` 用户自定义扩展）：
  1. `GroundingOperator`（文献检索、演化链构建、主动搜索规划、概念寻路、学者建图）
  2. `ProposerOperator`（种子超量采样、趋势外推、双路径脑暴、15 模式卡起草、层次节点扩展；全局内置 ICML'26 `Verbalized Sampling` 可选开关）
  3. `CritiqueOperator`（两阶段检索查重、五维并行审稿、模式常见拒稿死法审计、动态问题树与前提证伪）
  4. `EvolutionOperator`（近邻对比差异化变异、文献+数据样本 UCB 协同精炼、锁死创新核 `Protected Novel Core` 的可行性修复、种子扩写）
  5. `SelectorOperator`（5 轮 Swiss 瑞士轮锦标赛、Pairwise Elo 对战排序、质量-多样性 `Yield` 归档选择）
- **四种标准执行引擎**：
  1. `PipelineEngine`：单向多阶段流水线
  2. `LoopEngine`：带最大轮数、收敛判据与预算门控的反馈闭环引擎（支持循环内动态补检索）
  3. `TreeQDEngine`：支持由粗到细层次束搜索树（`MOOSE-Chem2`）、UCT/流引导 MCTS 树（`IRIS` / `FlowPIE`）与谱系质量-多样性网格（`IDEAgent`）
  4. `CommunityEngine`：支持虚拟科研团队组内/跨组讨论（`VirSci`）、二部图 `TextGNN` 研讨室状态机（`ResearchTown`）与概念路径多角色推演（`SciAgents` / `SciMuse`）

### 第 4 层：三级渐进式提案 Schema 与全开源顶会评测套件 (`ideakit.core.schema` & `eval`)
- **三级渐进式提案结构**（避免早期超量发散时强迫生成庞大 JSON 浪费 8~10 倍 Token 并抑制创造力）：
  1. `IdeaSeed`：轻量痛点 + 一句话核心机制（~150 tokens，用于超量采样、树节点扩展与快速余弦去重）
  2. `IdeaCard`：五段式标准匿名提案卡（`title`, `research_question`, `motivation_and_gap`, `core_method`, `experiment_outline`），作为迭代精炼与公平消偏评测的统一中间态
  3. `CSResearchProposal`：终审胜出 Top-$K$ 方案的完整 AI/CS 顶会级可执行提案（含 SOTA 瓶颈机理、模块/数学形式化设计、推荐数据集与强 Baseline 矩阵、核心消融实验、MVP 最小先导验证实验、算力档位与潜在风险）
- **全开源顶会评测套件 (`ideakit.eval`)**：
  1. `CardNormalizer`：送审前强制统一匿名五段式格式与字数上限，消除排版与长度偏见
  2. `InnoEvalReviewer`（对齐 **ICML 2026 Main** `zjunlp/InnoEval`）：异构检索证据锚定 + 多视角评审团五维评分
  3. `TreePopperSoundnessAuditor`（对齐 **EMNLP 2025 Main** `YuanChang98/tree-review` + **ICML 2025 Main** `snap-stanford/POPPER` + **ICLR 2026 Main** *Ideation-Execution Gap*）：动态递归问题树、可证伪性探针与 MVP 可执行性核查
  4. `IdeationArena` & 集合几何指标：A/B 位置交换对称双盲 Bradley-Terry Elo 排行榜、`IdeaBench` (KDD'25) / `LiveIdeaBench` (*Nat. Comm.*'26) 评测协议，以及 `Vendi Score` 与 `Yield` 集合质量-多样性指标

---

## 三、 收录方法与官方开源源码精确对标清单

| 交付批次 | 方法标识 (`method=`) | 正式发表出处 / 机构 | 官方开源仓库 & 核心对标源码文件 | 所属知识结构 & 执行引擎 |
| :--- | :--- | :--- | :--- | :--- |
| **Milestone 2** | `vanilla` / `bon_rag` | 标准对照基线 | 内置实现 (含算力对齐 `Best-of-N` RAG + Swiss Ranker) | `PaperPool` · `PipelineEngine` |
| **Milestone 2** | `stanford_ideator` | **ICLR 2025 Main** (Stanford) | `NoviScl/AI-Researcher` (`lit_review.py`, `grounded_idea_gen.py`, `tournament_ranking.py`) | `PaperPool` · `PipelineEngine` |
| **Milestone 2** | `chain_of_ideas` | **EMNLP 2025 Findings** (DAMO) | `DAMO-NLP-SG/CoI-Agent` (`main.py`, `agents.py`: `DeepResearchAgent`, `ReviewAgent`) | `CitationChain` · `PipelineEngine` |
| **Milestone 2** | `ideaspark` | *arXiv 2026.07* (Microsoft/NTU) | `microsoft/ResearchStudio` (`ResearchStudio-Idea/skills/idea_spark/`) | `PaperPool` (+15 模式卡) · `PipelineEngine` |
| **Milestone 2** | `scipip` | *arXiv 2024.10* (ZJU) | `cheerss/SciPIP` (文献差距推导 + 发散脑暴双路融合) | `ConceptGraph` · `PipelineEngine` |
| **Milestone 2** | `research_agent` | **NAACL 2025 Main** (KAIST/MSR) | `JinheonBaek/ResearchAgent` (`research_pipeline.py`, `knowledge/store.py`, `problem_validator.py`) | `ConceptGraph` · `LoopEngine` |
| **Milestone 2** | `scimon` | **ACL 2024 Main** (UIUC/AI2) | `EagleW/CLBD` (实体/语义近邻灵感检索 + 近邻文献对比差异化变异) | `ConceptGraph` · `LoopEngine` |
| **Milestone 2** | `nova` | **ACL 2025 Findings** (CMU/Westlake) | `hflyzju/Nova` (`main.py`, `src/plan_and_iteration.py`, `agent/*`) | `PaperPool` · `LoopEngine` |
| **Milestone 2** | `ai_scientist_ideator` | ***Nature* 2026.03** (Sakana/Oxford) | `SakanaAI/AI-Scientist-v2` (`ai_scientist/perform_ideation_temp_free.py`, `generate_ideas.py`) | `PaperPool` · `LoopEngine` |
| **Milestone 2** | `hyporefine` | **ACL 2025 Main** (UChicago) | `ChicagoHAI/hypothesis-generation` (`hypogenic/*` 文献先验 + 观测反例 UCB 更新) | `PaperPool` (+样本) · `LoopEngine` |
| **Milestone 3** | `moose_hierarchical` | **ICLR'25 & NeurIPS'25 Main** (NTU) | `ZonglinY/MOOSE-Chem` (`inspiration_screening.py`) & `MOOSE-Chem2` (`hierarchy_greedy.py`) | `PaperPool` · `TreeQDEngine` |
| **Milestone 3** | `iris_mcts` | **ACL 2025 Demo** (Yale/TCS) | `Anikethh/IRIS-Interactive-Research-Ideation-System` (UCT-MCTS + 动态文献问答合成) | `PaperPool` · `TreeQDEngine` |
| **Milestone 3** | `flowpie` | *arXiv 2026.03* (CAS SIAT) | `AIforIP/FlowPIE` (流引导 MCTS 构思评分反向制导文献检索 + 种群演化) | `PaperPool` · `TreeQDEngine` |
| **Milestone 3** | `ideagent_qd` | *arXiv 2026.07* (NTU DeCLaRe) | `declare-lab/IDEAgent` (`scripts/run_ideagent.py` 谱系记忆 + 锁核修复 + QD `Yield` 搜索) | `PaperPool` · `TreeQDEngine` |
| **Milestone 3** | `virsci` | **ACL 2025 Main** (SH AI Lab/Oxford) | `open-sciencelab/Virtual-Scientists` (`sci_platform/*` 多元学者画像组队与跨组评议) | `ScholarGraph` · `CommunityEngine` |
| **Milestone 3** | `research_town` | **ICML 2025 Main** (UIUC) | `ulab-uiuc/research-town` (`backend/*` 学者-论文二部图 `AGG-global TextGNN` 状态机) | `ScholarGraph` · `CommunityEngine` |
| **Milestone 3** | `scimuse` | ***PNAS* 2026.11** (Max Planck) | `artificial-scientist-lab/SciMuse` (跨子领域高潜概念对采样 + Pairwise Elo 趣味性排序) | `ConceptGraph` · `CommunityEngine` |
| **Milestone 3** | `sciagents` | ***Adv. Materials* 2025** (MIT) | `lamm-mit/SciAgentsDiscovery` (概念图随机游走路径 + `Ontologist-Scientist-Critic` 推演) | `ConceptGraph` · `CommunityEngine` |
| **全局插件** | `use_verbalized_sampling` | **ICML 2026 Main** (Stanford) | `CHATS-lab/verbalize-sampling` (显式输出多组候选及概率分布并按权重采样) | `ProposerOperator` 全局可选增强 |

---

## 四、 工程目录结构与四步开发里程碑

```text
IdeaKit/
├── pyproject.toml
├── README.md
├── configs/
│   ├── vllm_local.yaml
│   └── cloud_api.example.yaml
├── docs/
│   ├── implementation_plan.md
│   ├── ideation_survey_dashboard.html
│   └── SERVER_MILESTONES.md
├── src/ideakit/
│   ├── __init__.py
│   ├── core/
│   │   ├── schema.py                      # IdeaSeed, IdeaCard, CSResearchProposal, PaperRecord
│   │   ├── config.py                      # EndpointConfig, RuntimeModelRouting, LiteratureConfig, BudgetConfig
│   │   ├── state.py                       # IdeationState, BudgetLedger, ReasoningTraceEntry
│   │   ├── knowledge.py                   # PaperPool, CitationChain, ConceptGraph, ScholarGraph
│   │   ├── operator.py                    # BaseOperator & 5 类算子抽象协议 + `|` / `&` 组合器
│   │   ├── engines.py                     # PipelineEngine, LoopEngine, TreeQDEngine, CommunityEngine
│   │   └── registry.py                    # @register_method / @register_operator 注册中心
│   ├── backends/
│   │   ├── llm.py                         # 异步 vLLM / API Key 网关 (<think> 剥离 + JSON 自愈解析 + 并发限流)
│   │   ├── embeddings.py                  # 异步向量客户端 + 纯 NumPy 几何/聚类/Vendi/Yield 计算库
│   │   ├── cache.py                       # 本地 SQLite 持久化缓存 (文献 + 向量 + LLM 响应)
│   │   └── literature.py                  # OpenAlex + S2 + arXiv/Ar5iv + GitHub 异步客户端 (含三重时间锁)
│   ├── operators/
│   │   ├── grounding_ops.py
│   │   ├── proposer_ops.py
│   │   ├── critique_ops.py
│   │   ├── evolution_ops.py
│   │   └── selector_ops.py
│   ├── methods/
│   │   ├── baselines.py                   # vanilla, bon_rag
│   │   ├── pipeline_methods.py            # stanford_ideator, chain_of_ideas, ideaspark, scipip
│   │   ├── loop_methods.py                # research_agent, scimon, nova, ai_scientist_ideator, hyporefine
│   │   ├── tree_qd_methods.py             # moose_hierarchical, iris_mcts, flowpie, ideagent_qd
│   │   └── community_methods.py           # virsci, research_town, scimuse, sciagents
│   ├── eval/
│   │   ├── normalizer.py                  # CanonicalCardNormalizer (五段式匿名消偏)
│   │   ├── reviewers.py                   # InnoEval + TreeReview + POPPER + ExecutionGap
│   │   └── arena_metrics.py               # 双盲对称 Bradley-Terry Elo 竞技场 + IdeaBench/LiveIdeaBench + Vendi/Yield
│   └── cli.py
└── tests/
    ├── test_smoke.py
    ├── test_core_and_backends.py
    ├── test_pipeline_and_loop_methods.py
    ├── test_tree_and_community_methods.py
    └── test_eval_and_cli.py
```

### 分阶段实施与验收标准

1. **Milestone 0（已完成 — 工程骨架与核心契约锁定）**
   - 交付 `pyproject.toml`、`configs/`、`docs/`、`src/ideakit/core/` 核心协议与数据类型定义、`cli.py` 骨架及 `tests/test_smoke.py`，支持服务器 `pip install -e ".[dev]"` 与 `pytest` 即装即测。
2. **Milestone 1（底座实现 — `backends/` + `core/knowledge.py` & `engines.py` 完整运行时）**
   - 完成 `AsyncLLMGateway`（本地 `vLLM` + 云端 API 路由、`<think>` 剥离归档、JSON Schema 自愈）、`UnifiedEmbeddingClient` + NumPy 几何计算、SQLite 缓存、`OpenAlex + S2 + arXiv/Ar5iv + GitHub` 带时间锁异步检索，以及 4 类知识结构自动构建器与 `tests/test_core_and_backends.py` 全量测试。
3. **Milestone 2（主力方法合并 — `PipelineEngine` + `LoopEngine` 共 9 个开源方法 + 2 基线）**
   - 逐仓精读官方源码与 `prompts/`，落地 5 类通用原子算子库及 `vanilla`, `bon_rag`, `stanford_ideator`, `chain_of_ideas`, `ideaspark`, `scipip`, `research_agent`, `scimon`, `nova`, `ai_scientist_ideator`, `hyporefine`（含 `Verbalized Sampling` 全局采样开关），打通 `ideakit.generate()` 并通过 `tests/test_pipeline_and_loop_methods.py`。
4. **Milestone 3（进阶方法合并 — `TreeQDEngine` + `CommunityEngine` 共 7 个开源方法）**
   - 逐仓对齐落地 `moose_hierarchical`, `iris_mcts`, `flowpie`, `ideagent_qd`, `virsci`, `research_town`, `scimuse`, `sciagents`，完成全部 18 个注册 `method=` 选项并通过 `tests/test_tree_and_community_methods.py`。
5. **Milestone 4（全开源顶会评测套件与 CLI 完整交付）**
   - 落地 `CardNormalizer`、`InnoEval`、`TreeReview + POPPER`、双盲 `IdeationArena`、`Vendi / Yield` 指标集及完整 `ideakit` CLI 命令（`run` / `arena` / `eval` / `methods` / `check-endpoint`），通过全套单元测试与服务器真实 `vLLM` 端到端冒烟验证。
