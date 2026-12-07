# Milestone 2 开发与验收规范：五大原子算子库 + Pipeline/Loop 首批 11 个方法

> **执行说明（致服务器端编程 Agent）**：
> 你正在 `/home/laip/zyx/ideagen/IdeaKit` 中开发 `ideakit`。请完整阅读本规范及 `docs/implementation_plan.md`，严格基于当前仓库已完成的 `core/` 与 `backends/` 真实接口完成 **Milestone 2**。

---

## 0. 环境安全红线与前置检查

1. **Python 环境唯一路径**：`/home/laip/miniconda3/envs/vllm_d/bin/python`（CLI 路径 `/home/laip/miniconda3/envs/vllm_d/bin/ideakit`）。
2. **严禁改动环境依赖**：Milestone 2 为纯 Python 算法与架构代码，**严禁安装、升级或卸载任何包**，确保 `vllm`、`torch`、`triton` 版本零变动。
3. **Git 快照检查**：开发前先运行 `git status`；若 Milestone 1 改动尚未 commit，请先执行一次本地 commit（`git commit -m "feat(m1): ..."`，**不要执行 `git push`**），使 Milestone 1 与 Milestone 2 提交历史清晰分离。

---

## 1. 运行时资源挂载与三项底层加固

在编写具体算子前，先打通 `IdeationState` 与 `backends/` 的运行时连接，并消除以下三个工程隐患：

### 1.1 本地回环地址绕过系统代理一致性（`backends/llm.py` & `backends/embeddings.py`）
- 实验室 GPU 服务器通常配置了 `HTTP_PROXY` / `HTTPS_PROXY` 用于访问 arXiv / OpenAlex。
- 请核查 `AsyncLLMGateway` 与 `UnifiedEmbeddingClient`：当 `EndpointConfig.base_url` 指向本地回环地址（`localhost`、`127.0.0.1`、`0.0.0.0`、`::1`）且未由外部注入自定义 client 时，底层必须使用 `httpx.AsyncClient(trust_env=False, timeout=...)` 传给 `AsyncOpenAI(..., http_client=...)`（并在 `aclose()` 中关闭内部创建的 `httpx.AsyncClient`），防止本地 `vLLM` 请求误走系统代理报 `502 Bad Gateway`。

### 1.2 零显存本地轻量向量回退模式 `provider="local_ngram"`（`core/config.py` & `backends/embeddings.py`）
- 为方便服务器在**仅启动单个生成大模型 `vLLM` 脚本（未额外在 8001 端口启动 Embedding 模型进程）**时也能流畅做余弦去重、聚类与 `Vendi/Yield` 评测：
  - 将 `EndpointConfig.provider` 的 `Literal` 扩展为 `Literal["vllm", "openai_compatible", "cloud", "local_ngram"]`。
  - 当 `endpoint.provider == "local_ngram"` 时，`UnifiedEmbeddingClient.aembed(...)` 不发网络请求，直接用纯 `NumPy` 确定性字符/词元 $n$-gram Feature Hashing（如 `dim=512`，对单词及 `3-5` 字符 `ngram` 做稳定哈希累加后做 L2 归一化）生成向量并正常记录 `embedding_calls`。

### 1.3 `RuntimeResources` 与 `ParallelOperator` (`OpA & OpB`) 安全深拷贝及增量记账
- **新增 `RuntimeResources`（`src/ideakit/core/state.py`）**：
  - 统一持有 `cache: SQLiteCache`、`llm: AsyncLLMGateway`、`embeddings: UnifiedEmbeddingClient`、`literature: UnifiedLiteratureClient`，支持 `RuntimeResources.from_config(config: IdeaKitConfig)` 与 `async def aclose(self) -> None`。
  - **关键深拷贝不变量**：实现 `def __deepcopy__(self, memo: dict[int, Any]) -> RuntimeResources: return self`（并通过 `PrivateAttr` 或排除序列化字段挂载到 `IdeationState`），提供 `state.bind_runtime(runtime: RuntimeResources) -> IdeationState` 与 `state.get_runtime() -> RuntimeResources`（未绑定时按 `state.config` 懒加载并绑定）。这样 `ParallelOperator` 执行 `state.model_copy(deep=True)` 时，各并行分支安全共享同一个连接池、并发信号量与 SQLite 缓存，绝不触发 `sqlite3.Connection` 或锁对象无法 `deepcopy` 的报错。
- **修复 `ParallelOperator.arun` 增量账本统计（`src/ideakit/core/operator.py`）**：
  - 在 `ParallelOperator.arun(state)` 启动并行分支前，先调用 `state.get_runtime()` 确保各分支共享同一 `RuntimeResources`，并记录父状态进入前的基线值：`base_llm = state.ledger.llm_calls`、`base_emb = state.ledger.embedding_calls`、`base_pt = state.ledger.prompt_tokens`、`base_ct = state.ledger.completion_tokens`、`base_traces = len(state.reasoning_traces)`。
  - 分支合并时，**仅累加每个分支相对基线的增量**（`res.ledger.llm_calls - base_llm` 等）与新增的 `res.reasoning_traces[base_traces:]`，同步合并 `rejected_history`、`citation_chains`、`concept_graph`、`scholar_graph`，避免前置调用次数在 `&` 并行后被翻倍重复计算，并在合并后校验 `state.config.budget` 上限。
- **更新顶层入口 `src/ideakit/__init__.py`**：
  - `agenerate(...)` 与 `generate(...)` 增加可选参数 `runtime: RuntimeResources | None = None`。若外部传入 `runtime` 则绑定并不在结束时关闭；若未传入，则在内部创建并在 `try ... finally` 中自动执行 `await runtime.aclose()`。
  - 在 `src/ideakit/__init__.py` 导入 `ideakit.operators` 与 `ideakit.methods`，确保 `import ideakit` 时全部算子与方法自动完成注册。

---

## 2. 五大可插拔原子算子库规范（`src/ideakit/operators/`）

所有具体算子必须继承对应抽象基类（`GroundingOperator` / `ProposerOperator` / `CritiqueOperator` / `EvolutionOperator` / `SelectorOperator`），使用 `@register_operator(...)` 注册，并在 `src/ideakit/operators/__init__.py` 统一导出。**严禁写成空洞 Prompt 包装器，必须忠实还原各开源仓的真实控制流、数据结构与数学计算！**

### 2.1 `src/ideakit/operators/grounding_ops.py`
1. **`FlatLiteratureRetriever(limit_per_source: int = 8, sources: list[str] | None = None, populate_graphs: bool = False)`**
   - 调用 `runtime.literature.search_papers(state.topic, limit_per_source=limit_per_source, sources=sources, cutoff_date=state.config.literature.cutoff_date)` 写入 `state.knowledge.paper_pool`（若 `populate_graphs=True` 同步调用 `state.knowledge.populate_from_papers(...)`）。
2. **`QueryRewriteRetriever(num_queries: int = 4, limit_per_query: int = 6)`** — 对标 `NoviScl/AI-Researcher` (`lit_review.py`)
   - 调用 `runtime.llm.agenerate_structured(..., role="cheap", state=state)` 将 `state.topic` 拆解改写为 `num_queries` 条互补英文学术检索词；并发检索并去重合并入 `PaperPool`，记录 `state.metadata["rewritten_queries"]`。
3. **`BidirectionalCitationChainBuilder(anchor_k: int = 3, max_chain_len: int = 5)`** — 对标 `DAMO-NLP-SG/CoI-Agent` (`DeepResearchAgent`)
   - 检索文献后调用 `CitationChain.build_from_papers(...)` 构建「前驱基石 $\to$ 锚点工作 $\to$ 演进前沿」引用链写入 `state.knowledge.citation_chains`，并用 `role="cheap"` 提取每条链的渐进演进趋势摘要（`problem_shift`、`method_delta`、`remaining_bottleneck`）存入 `state.metadata["coi_evolution_trends"]`。
4. **`EntityCooccurrenceBuilder(limit_per_source: int = 10)`** — 对标 `JinheonBaek/ResearchAgent` (`knowledge/store.py`) & `EagleW/CLBD` (`SciMON`)
   - 检索文献填充 `PaperPool`，构建 `state.knowledge.concept_graph`，提取围绕主题的高频共现技术实体及跨簇桥接概念对（`find_bridging_concept_pairs`）存入 `state.metadata["entity_neighborhood"]`。
5. **`ActiveSearchPlannerRetriever(queries_per_iter: int = 3, limit_per_query: int = 5)`** — 对标 `hflyzju/Nova` (`src/plan_and_iteration.py`)
   - 专供 `LoopEngine` 迭代内主动扩充外部知识：读取当前 `PaperPool`、已产出的 `seeds`/`cards` 以及 `state.metadata.setdefault("executed_queries", [])` 中的历史查询，用 `role="cheap"` 主动规划**未曾检索过的新外部知识方向**，检索新论文并入 `PaperPool` 并追加记录新查询至 `executed_queries`。
6. **`EmpiricalObservationIngestor(observations: list[EmpiricalObservation | dict[str, Any]] | None = None, synthesize_if_empty: bool = True, max_synthetic: int = 4)`** — 对标 `ChicagoHAI/hypothesis-generation` (`HypoRefine`)
   - 若传入真实实验/错误观测样本 `observations`，直接标准化写入 `state.knowledge.paper_pool.observations`；若为空且 `synthesize_if_empty=True`，从 `PaperPool` 文献局限性与反常实验现象（或领域典型失效案例）自动合成 `max_synthetic` 条结构化 `EmpiricalObservation`，确保 `hyporefine` 既支持真实观测数据，又能仅凭 `topic` 开箱运行。

### 2.2 `src/ideakit/operators/proposer_ops.py`
1. **全局插件 `VerbalizedSamplingMixin`** — 对标 **ICML 2026 Main** `CHATS-lab/verbalize-sampling`
   - 所有 `ProposerOperator` 共用：当 `state.use_verbalized_sampling == True` 时，结构化生成 Schema 显式要求一次性输出一组差异化候选（含非平庸长尾构思）及对应口头化先验概率 $p_1, \dots, p_M$；代码将其归一化使 $\sum_i p_i = 1.0$，按概率权重无放回采样/保留多样候选，并将归一化概率写入 `IdeaSeed.prior_probability`（若直接产出 `IdeaCard` 则同步写入 `card.scores["prior_probability"]`）。
2. **`DirectProposer(mode: Literal["zero_shot", "cot", "rag"] = "rag", num_candidates: int | None = None)`**
   - 标准基线生成器（`zero_shot` 忽略文献池直接生成；`cot` 先做瓶颈机理分析再生成；`rag` 基于 `PaperPool` 生成 `IdeaSeed`）。
3. **`OvergenerateSeedProposer(overgen_factor: int = 4, subset_size: int = 6, seed: int = 42)`** — 对标 `NoviScl/AI-Researcher` (`grounded_idea_gen.py`)
   - 超量生成 `target = max(state.num_ideas * overgen_factor, 8)` 个轻量 `IdeaSeed`；通过固定随机种子对 `PaperPool` 做多轮子集洗牌抽样（每批展示不同组合的 `subset_size` 篇论文摘要），并发产出异构种子，避免所有采样坍缩到同一篇高引摘要。
4. **`TrendExtrapolationProposer(num_candidates: int | None = None)`** — 对标 `DAMO-NLP-SG/CoI-Agent` (`main.py`)
   - 沿 `state.knowledge.citation_chains` 与 `coi_evolution_trends` 的时间演进链做未来一步（$t_0 \to t_{+1}$）方向外推，生成演进脉络清晰的 `IdeaSeed`。
5. **`MLConferencePatternCardProposer(top_k_patterns: int = 3)`** — 对标 `microsoft/ResearchStudio` (`ResearchStudio-Idea/skills/idea_spark/`)
   - 内置不少于 **15 张 AI/CS 顶会经典创新模式与审稿死法卡片常量 `ML_IDEATION_PATTERNS`**（每张卡片结构含 `pattern_id`、`name`、`bottleneck_signature`、`mechanism_blueprint`、`fatal_reviewer_flaws`，覆盖：表征坍缩几何正则、训练-推理目标错位对齐、二次复杂度稀疏/低秩近似、隐式偏置显式化、双层/元反馈自适应控制、失败模式细粒度分治、跨粒度一致性桥接、测试期算力动态分配、因果混淆解耦、合成难例自博弈课程、离散-连续可微松弛、变分/对偶界收紧、KV/状态有损压缩记忆、跨模态/图同构结构迁移、评测指标失真重校准）。
   - 先结合 `PaperPool` 诊断瓶颈并匹配最契合的 `top_k_patterns` 张模式卡，再基于模式卡逐一生成 `IdeaCard`（初始化 `protected_novel_core`，并在 `state.metadata["card_pattern_map"]` 记录每张卡绑定的 `pattern_id`）。
6. **`DualPathBrainstormProposer(num_per_path: int | None = None)`** — 对标 `cheerss/SciPIP`
   - 双路互补发散：**路径 A** 基于 `PaperPool` 局限与 `ConceptGraph` 桥接概念对自底向上推导；**路径 B** 刻意屏蔽现有论文具体解法，围绕 `state.topic` 做第一性原理独立脑暴以防先验锚定偏见；随后合并/交叉融合两路 `IdeaSeed`。
7. **`ProblemMethodExpProposer(num_candidates: int | None = None)`** — 对标 `JinheonBaek/ResearchAgent` (`research_pipeline.py`)
   - 结合核心文献与 `ConceptGraph` 实体邻域，按 `Problem -> Method -> Experiment` 三步结构化实例化初始 `IdeaCard` 列表（填入 `protected_novel_core`）。
8. **`HistoryConditionedProposer(batch_size: int = 2)`** — 对标 `SakanaAI/AI-Scientist-v2` (`perform_ideation_temp_free.py`)
   - 在 `LoopEngine` 每轮迭代中，将已有 `state.cards` 摘要与 `state.rejected_history` 显式写入提示上下文，强制模型探索尚未覆盖的新区域并追加新 `IdeaCard`。

### 2.3 `src/ideakit/operators/critique_ops.py`
1. **`NearestPriorArtCollisionChecker(queries_per_card: int = 2, collision_sim_threshold: float = 0.85)`** — 对标 `SciMON` / `AI-Scientist` / `IdeaSpark`
   - 对每张 `IdeaCard` 提取 `title + core_method` 检索词发起**二次文献检索**（新文献并入 `PaperPool`）；计算卡片与最近邻文献的向量最高余弦相似度 `max_prior_sim`，并用 `role="critic"` 判定机制实质重合度，写入 `card.scores["max_prior_sim"]`、`card.scores["novelty_score"]`（$1\text{–}10$）、`card.scores["collision_flag"]`（撞车 `1.0` / 未撞车 `0.0`），把撞车的近邻论文与重合细节追加到 `card.critique_history`（严重撞车记入 `state.rejected_history`）。
2. **`ParallelFiveCriteriaValidators(pass_threshold: float = 3.8)`** — 对标 `JinheonBaek/ResearchAgent` (`*_validator.py`)
   - 使用 `role="critic"` 对每张 `IdeaCard` 按 ResearchAgent 原版 **5 维 $1\text{–}5$ 分标准**（`clarity`, `relevance`, `originality`, `feasibility`, `significance`）并发评审，写入全部 5 项明细与均值 `card.scores["validator_mean"]`，并将低分项改进建议写入 `card.critique_history`。
3. **`PatternFailureModeAuditor()`** — 对标 `microsoft/ResearchStudio` (`IdeaSpark`)
   - 根据 `card_pattern_map` 取出每张卡所属模式卡的 `fatal_reviewer_flaws`（该类论文最常见的顶会拒稿硬伤），用 `role="critic"` 做针对性毒辣审计，写入 `card.scores["pattern_audit_score"]` 与 `card.critique_history`。
4. **`CounterexampleEvaluatorUCB(alpha: float = 1.0)`** — 对标 `ChicagoHAI/hypothesis-generation` (`HypoRefine` `hypogenic`)
   - 用 `state.knowledge.paper_pool.observations` 检验每张候选假设 `IdeaCard`：统计评估次数 $n_h \ge 1$ 与可解释观测命中率 $\hat{\mu}_h \in [0, 1]$，严格按公式计算 UCB 得分：
     $$\text{UCB}(h) = \hat{\mu}_h + \alpha \sqrt{\frac{\ln(t + 1)}{n_h}}$$
     （$t$ 为全局累计评估总步数），写入 `card.scores["empirical_acc"]`、`card.scores["ucb_visits"]`、`card.scores["ucb_score"]`，并将未能被高分假设解释的反例样本汇总至 `state.metadata["unexplained_observations"]` 及 `card.critique_history`。

### 2.4 `src/ideakit/operators/evolution_ops.py`
1. **`SeedToCardExpander(max_seeds: int | None = None)`**：将未展开的 `state.seeds` 扩写为五段式 `IdeaCard`（`protected_novel_core = seed.core_insight`，保留 `prior_probability` 与 `inspiration_paper_ids`）。
2. **`CardToProposalFinalizer(top_k: int | None = None)`**：将排名前 `top_k or state.num_ideas` 的 `IdeaCard` 深化为完整 `CSResearchProposal`（含形式化方法、数据集与指标、强 Baseline、消融矩阵、可证伪 `mvp_pilot_experiment`、`compute_tier`、风险局限及 `final_rank_score`）。
3. **`ExperimentReviewRefiner()`** — 对标 `DAMO-NLP-SG/CoI-Agent` (`ReviewAgent`)：针对实验协议漏洞、基线缺失与指标错配迭代完善 `IdeaCard`。
4. **`NoveltyDifferentialMutator()`** — 对标 `EagleW/CLBD` (`SciMON`)：仅对 `collision_flag == 1.0` 或 `novelty_score < 7.0` 的卡片，结合 `critique_history` 中的撞车近邻文献做显式技术差分变异以拉开创新距离，递增 `card.scores["mutation_step"]`。
5. **`NovaIterativeExpander(spawn_new_seeds: int = 2)`** — 对标 `hflyzju/Nova` (`src/plan_and_iteration.py`)：吸收 `ActiveSearchPlannerRetriever` 新检索文献，对已有候选做跨文献机制深化与子模块分解（MethodDecomp），并补生 `spawn_new_seeds` 个覆盖新空白的种子。
6. **`LowScoreTargetedRefiner(target_score: float = 4.0)`** — 对标 `JinheonBaek/ResearchAgent`：仅针对 `validator_mean < target_score`（或存在低分单项）的卡片按五维审稿意见精准修补薄弱环节。
7. **`ToolAssistedNoveltyReflector(max_reflections: int = 2)`** — 对标 `SakanaAI/AI-Scientist-v2` (`perform_ideation_temp_free.py`)：对卡片执行多轮自我反思与可验证性打磨，彻底重复且无法挽救的废案记入 `state.rejected_history` 并移除。
8. **`SynergisticHypothesisRefiner(num_counterexample_cards: int = 2)`** — 对标 `ChicagoHAI/hypothesis-generation` (`HypoRefine`)：结合 `unexplained_observations` 反例样本与 `PaperPool` 文献机理，专门生成能解释反例边界的新 `IdeaCard`。
9. **`ProtectedCoreRefiner()`** — 对标 `IdeaSpark` / `IDEAgent`：根据 `critique_history` 修补工程可行性与实验严谨度，但**强约束保留 `card.protected_novel_core` 不被抹平退化**（若模型输出丢失该字段则回填校验）。

### 2.5 `src/ideakit/operators/selector_ops.py`
1. **`CosineDeduplicator(threshold: float = 0.80, target: Literal["auto", "seeds", "cards"] = "auto")`** — 对标 Stanford `0.8` 阈值贪心去重（淘汰项标题记入 `state.rejected_history`）。
2. **`ClusterRepresentativeSelector(k: int | None = None)`** — 对标 `hflyzju/Nova` 语义聚类选各簇最优代表。
3. **`SwissTournamentRanker(rounds: int = 5, swap_positions: bool = True)`** — 对标 Stanford `tournament_ranking.py` & `NOVA`：
   - 实现标准 **$R$ 轮瑞士轮积分赛**：按当前积分分档就近配对、**禁止已交手对重复配对**（`played_pairs`）、奇数池给未轮空最低分卡记一次轮空 `+0.5`（所有配对耗尽时优雅提前收束）；
   - `swap_positions=True` 时，每场对局并发调用 `role="critic"` 执行 `(A vs B)` 与 `(B vs A)` 对称位置交换双盲裁判（两胜得 `1.0`，一胜一负各得 `0.5`）；
   - 按 `swiss_points` 降序重排 `state.cards` 并写入 `card.scores["swiss_points"]`。
4. **`LiteratureDataUnionSelector(top_k: int | None = None)`** — 对标 `HypoRefine`：按各半配额取「高文献新颖度卡片」与「高实证 `ucb_score` 卡片」的去重并集。

---

## 3. 注册第一批 11 个方法预设（`src/ideakit/methods/`）

在 `src/ideakit/methods/__init__.py` 导入以下三个模块触发 `@register_method` 注册：

| 模块文件 | 注册 `method` 名称 | `venue` & `official_repo` | 核心算子组装链 |
| :--- | :--- | :--- | :--- |
| `baselines.py` | `vanilla` | `Baseline` (`built-in`) | `[FlatLiteratureRetriever (if mode=='rag')] -> DirectProposer(mode) -> SeedToCardExpander -> CardToProposalFinalizer` |
| `baselines.py` | `bon_rag` | `Compute-Matched Baseline` (`built-in`) | `FlatLiteratureRetriever \| OvergenerateSeedProposer \| CosineDeduplicator(0.80) \| SeedToCardExpander \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `pipeline_methods.py` | `stanford_ideator` | `ICLR 2025 Main` (`NoviScl/AI-Researcher`) | `QueryRewriteRetriever \| OvergenerateSeedProposer \| CosineDeduplicator(0.80) \| SeedToCardExpander \| SwissTournamentRanker(5) \| CardToProposalFinalizer` |
| `pipeline_methods.py` | `chain_of_ideas` | `EMNLP 2025 Findings` (`DAMO-NLP-SG/CoI-Agent`) | `BidirectionalCitationChainBuilder \| TrendExtrapolationProposer \| SeedToCardExpander \| ExperimentReviewRefiner \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `pipeline_methods.py` | `ideaspark` | `arXiv 2026.07` (`microsoft/ResearchStudio`) | `QueryRewriteRetriever \| MLConferencePatternCardProposer \| NearestPriorArtCollisionChecker \| PatternFailureModeAuditor \| ProtectedCoreRefiner \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `pipeline_methods.py` | `scipip` | `arXiv 2024.10` (`cheerss/SciPIP`) | `EntityCooccurrenceBuilder \| DualPathBrainstormProposer \| CosineDeduplicator(0.80) \| SeedToCardExpander \| NearestPriorArtCollisionChecker \| ProtectedCoreRefiner \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `loop_methods.py` | `research_agent` | `NAACL 2025 Main` (`JinheonBaek/ResearchAgent`) | `EntityCooccurrenceBuilder \| ProblemMethodExpProposer \| LoopEngine([ParallelFiveCriteriaValidators, LowScoreTargetedRefiner], max_iters=3, stop_condition=...) \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `loop_methods.py` | `scimon` | `ACL 2024 Main` (`EagleW/CLBD`) | `EntityCooccurrenceBuilder \| OvergenerateSeedProposer \| CosineDeduplicator(0.80) \| SeedToCardExpander \| LoopEngine([NearestPriorArtCollisionChecker, NoveltyDifferentialMutator], max_iters=3, stop_condition=...) \| NearestPriorArtCollisionChecker \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `loop_methods.py` | `nova` | `ACL 2025 Findings` (`hflyzju/Nova`) | `FlatLiteratureRetriever \| OvergenerateSeedProposer(overgen_factor=2) \| LoopEngine([ActiveSearchPlannerRetriever, NovaIterativeExpander, CosineDeduplicator(0.82)], max_iters=3) \| SeedToCardExpander \| ClusterRepresentativeSelector \| SwissTournamentRanker(5) \| CardToProposalFinalizer` |
| `loop_methods.py` | `ai_scientist_ideator` | `Nature 2026.03` (`SakanaAI/AI-Scientist-v2`) | `FlatLiteratureRetriever \| LoopEngine([HistoryConditionedProposer, ToolAssistedNoveltyReflector, NearestPriorArtCollisionChecker], max_iters=3, stop_condition=...) \| CosineDeduplicator(0.82) \| SwissTournamentRanker(3) \| CardToProposalFinalizer` |
| `loop_methods.py` | `hyporefine` | `ACL 2025 Main` (`ChicagoHAI/hypothesis-generation`) | `(FlatLiteratureRetriever & EmpiricalObservationIngestor) \| DualPathBrainstormProposer \| SeedToCardExpander \| LoopEngine([CounterexampleEvaluatorUCB, SynergisticHypothesisRefiner], max_iters=3) \| CounterexampleEvaluatorUCB \| LiteratureDataUnionSelector \| CardToProposalFinalizer` |

---

## 4. 离线机制级单元测试规范（`tests/test_pipeline_and_loop_methods.py`）

构建纯离线确定性 Mock `RuntimeResources`（无需外网、无需启动 `vLLM` 进程，2 秒内跑完），必须包含并绿灯通过以下测试项：
1. **注册表与 CLI 检查**：`ideakit.list_methods()` 精确包含 11 个方法；`ideakit methods` 命令行输出全部 11 个方法表格；`provider="local_ngram"` 无需网络即可生成归一化向量并完成余弦去重。
2. **11 方法全参数化端到端测试**：`@pytest.mark.parametrize` 跑通全部 11 个 `method`（含 `vanilla` 的 `zero_shot`/`cot`/`rag` 三模式），均产出合法 `CSResearchProposal` 且 `budget_summary["llm_calls"] > 0`。
3. **专属算法机制不变量断言**：
   - `stanford_ideator` / `SwissTournamentRanker`：验证 `0.80` 余弦去重淘汰克隆种子、`swiss_points` 写入、无重复交手对，且 `swap_positions=True` 消除位置偏置；
   - `chain_of_ideas` & `ideaspark`：验证 `citation_chains` 非空、`ML_IDEATION_PATTERNS >= 15` 张、且 `ProtectedCoreRefiner` 严格保留 `protected_novel_core`；
   - `scimon` / `nova` / `research_agent` / `ai_scientist_ideator`：验证 `scimon` 撞车后触发二次检索与变异（`mutation_step >= 1`）、`nova` 跨轮次新增 `executed_queries` 并做聚类选代表、`research_agent` 产出完整 5 维评分、`ai_scientist_ideator` 维护跨轮次历史归档；
   - `hyporefine` & `&` 并行组合器：验证 `ucb_score` 数值与 $\hat{\mu}_h + \alpha \sqrt{\ln(t+1)/n_h}$ 精确相等，且 `OpA & OpB` 无 `deepcopy` 报错、无账本调用次数重复翻倍；
   - `use_verbalized_sampling=True` & 用户自定义 `@register_operator`：验证 `prior_probability` 位于 `(0, 1]`，且用户自定义 10 行算子通过 `|` 组合可由 `ideakit.agenerate(topic=..., pipeline=...)` 直接运行。

---

## 5. 验收命令与汇报模板

1. 运行 `/home/laip/miniconda3/envs/vllm_d/bin/python -m pytest -v`（全量绿灯通过）。
2. 运行 `/home/laip/miniconda3/envs/vllm_d/bin/ruff check src tests`（0 告警 / 0 错误）。
3. 运行 `/home/laip/miniconda3/envs/vllm_d/bin/ideakit methods` 核验输出。
4. 将 `docs/SERVER_MILESTONES.md` 中的 `Milestone 2` 勾选为 `[x]`，执行本地 `git commit -m "feat(m2): implement 5 atomic operator modules and 11 pipeline/loop ideation methods"`（暂不 `git push`）。
5. 按以下格式输出简明验收汇报：
   - `vllm_d` 核心包未受影响确认 & Git commit hash；
   - 新增/修改文件列表及 5 大算子模块注册算子清单；
   - `ideakit methods` 11 个已注册方法输出摘要；
   - `pytest -v` 与 `ruff check` 结果。
