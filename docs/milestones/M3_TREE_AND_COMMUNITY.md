# Milestone 3 开发与验收规范：树搜索/QD 引擎 & 学术社区图引擎（第二批 8 个方法预设）

> **执行说明（致服务器端编程 Agent）**：
> 本阶段在 Milestone 2 已落地的 5 大算子库与 11 个方法基础上，深化 `TreeQDEngine` 与 `CommunityEngine` 的真实树搜索、质量-多样性（Quality-Diversity）谱系归档与异构学术社区图消息传递机制，并补齐剩余 **8 个真开源免训练方法预设**（使全库注册方法总数达到 **19 个**：17 个真开源顶刊/顶会/知名开源方法 + 2 个标准对照基线）。

---

## 0. 环境安全红线

1. 全程仅使用 `/home/laip/miniconda3/envs/vllm_d/bin/python` 运行测试与 CLI，**严禁安装、升级或卸载任何第三方包**，保护 `vllm` / `torch` / `triton`。
2. 开始前确认 `pytest -v` 现有测试全部通过。

---

## 1. 深化 `TreeQDEngine` 与树/QD 专属算子 + 4 个方法（`src/ideakit/methods/tree_qd_methods.py`）

完善 `src/ideakit/core/engines.py` 中的 `TreeQDEngine`（定义显式树节点数据结构 `SearchTreeNode` 与谱系归档结构，存入 `state.metadata["search_tree"]` / `state.metadata["qd_archive"]`）并在 `src/ideakit/operators/` 中补充对应算子，严格还原以下 4 个官方开源仓的核心算法机制：

### 1.1 `moose_hierarchical` — 对标 **ICLR 2025 Main** `ZonglinY/MOOSE-Chem` (`inspiration_screening.py`) & **NeurIPS 2025 Main** `ZonglinY/MOOSE-Chem2` (`hierarchy_greedy.py`)
- **知识结构 & 引擎**：`PaperPool` · `TreeQDEngine(mode="hierarchical_beam")`
- **核心源码级机制**：
  1. **Evolutionary Inspiration Screening（演化灵感筛选）**：从 `PaperPool` 中按「与研究问题底层瓶颈的结构互补度而非表面词面重合度」做多轮锦标赛式灵感文献组筛选；
  2. **4-Level Coarse-to-Fine Hierarchical Beam Search（四级由粗到细层次束搜索树，`beam_width=3`）**：
     - **Level 1（抽象原理突破 / Conceptual Direction）**：结合筛选出的灵感文献生成高层解决路径分支并评分剪枝保留 Top-$B$；
     - **Level 2（架构/模块机理 / Architectural Module）**：在每个保留父节点下展开具体模块交互机制并剪枝保留 Top-$B$；
     - **Level 3（形式化算法/目标函数细节 / Mathematical & Algorithmic Detail）**：细化损失函数、推理流程或理论近似保证并剪枝保留 Top-$B$；
     - **Level 4（可证伪实验与边界校验 / Verification Protocol）**：补全关键实验验证设计，汇入 `state.cards` 并由 `CardToProposalFinalizer` 生成终稿。

### 1.2 `iris_mcts` — 对标 **ACL 2025 Demo** `Anikethh/IRIS-Interactive-Research-Ideation-System`
- **知识结构 & 引擎**：`PaperPool` · `TreeQDEngine(mode="uct_mcts")`
- **核心源码级机制**：
  1. **显式 UCT-MCTS 搜索树**：每个树节点 $v$ 维护候选状态 `IdeaCard`、访问次数 $N(v)$、累计价值 $W(v)$ 与均值 $\bar{Q}(v) = W(v)/N(v)$；
  2. **Selection（UCT 选择）**：从根节点递归按标准 UCT 公式选择子节点直至可扩展节点：
     $$\text{UCT}(v) = \bar{Q}(v) + c_{\text{uct}} \sqrt{\frac{\ln N(\text{parent}(v))}{N(v)}}$$
  3. **Multi-Action Expansion（四类构思动作扩展）**：支持四类离散动作——`expand_mechanism`（深化核心机制）、`retrieve_qa_synthesis`（针对当前节点技术疑问生成子问题并发起文献检索问答合成补证）、`critique_and_fix`（对抗挑刺修补）、`cross_pollinate`（与树中另一高分分支交叉融合）；
  4. **Evaluation & Backpropagation**：`role="critic"` 评估新节点质量奖励 $r \in [0, 1]$，沿父链一路反向传播更新所有祖先的 $(N, W)$；搜索预算结束后按高价值+高访问提取最优叶/内节点卡片进入终审。

### 1.3 `flowpie` — 对标 *arXiv 2026.03* `AIforIP/FlowPIE`
- **知识结构 & 引擎**：`PaperPool` · `TreeQDEngine(mode="flow_guided_mcts")`
- **核心源码级机制**：
  1. **Bidirectional Idea-Literature Co-Evolution（构思评分反向制导文献检索）**：区别于静态先检后生的普通 MCTS，FlowPIE 根据当前树节点的**精细分项得分缺口（如 `novelty` 偏低 vs `feasibility` 偏低）计算信息增益流权重**，反向生成针对性的新文献检索式调用 `literature.search_papers` 动态补入节点专属证据池；
  2. **Population Evolution（种群交叉与定向变异）**：每完成若干步流引导树扩展，在当前树前沿精英种群（Pareto/Top Frontier）上执行跨分支杂交（Crossover）与瓶颈变异（Mutation），消除单棵树局部最优陷阱。

### 1.4 `ideagent_qd` — 对标 *arXiv 2026.07* `declare-lab/IDEAgent` (`scripts/run_ideagent.py`)
- **知识结构 & 引擎**：`PaperPool` · `TreeQDEngine(mode="quality_diversity")`
- **核心源码级机制**：
  1. **Persistent Lineage Memory（持久谱系记忆）**：记录每一代候选从父节点到子节点的演化轨迹（`lineage_id`）及历史失败/被拒原因（`state.rejected_history`），避免不同分支重复踩同一死胡同；
  2. **Protected Novel Core Refinement（锁死创新核修补）**：调用 `ProtectedCoreRefiner` 在修复可行性与严谨度硬伤时，强制保护 `card.protected_novel_core` 不被磨平；
  3. **Quality-Diversity (QD) Niche Grid & MIS `Yield` Selection**：将候选方案映射到「行为描述符网格（如方法学范式类别 × 算力/实现复杂度档位，或基于向量的语义生态位簇）」，每个生态位保留最高严谨度精英（MAP-Elites 风格归档），最终结合 `compute_yield_mis`（跨过严谨度门槛的最大语义独立方案集）选出既严谨又彼此截然不同的 Top-$K$ 方案。

---

## 2. 深化 `CommunityEngine` 与学术社区图算子 + 4 个方法（`src/ideakit/methods/community_methods.py`）

完善 `src/ideakit/core/engines.py` 中的 `CommunityEngine` 并在 `operators/` 中补充多智能体学者图/概念图算子，全部基于**按需动态构建的内存 `ScholarGraph` 与 `ConceptGraph`**（零百 GB 离线数据库负担），严格还原以下 4 个官方开源仓的核心机制：

### 2.1 `virsci` — 对标 **ACL 2025 Main** `open-sciencelab/Virtual-Scientists` (`sci_platform/*`)
- **知识结构 & 引擎**：`ScholarGraph` · `CommunityEngine(mode="intra_inter_team")`
- **核心源码级机制**：
  1. **Dynamic Scholar Graph & Balanced Team Assembly**：从检索文献实时调用 `ScholarGraph.build_from_papers(...)` 提取学者研究画像；组建虚拟科研团队时，显式平衡**过往合作熟悉度（`coauthors` 邻接）与跨方向多样性（非合作远距学者）**，选出 `Team Lead + 2~3 Domain Specialists`；
  2. **Intra-Team Multi-Turn Discussion + Inter-Team Peer Review**：先在组内按各自学者代表作视角做多轮头脑风暴与方案打磨生成团队 `IdeaCard`，再引入**外部未参与该组的独立学者画像团队（Inter-Team Critic）**模拟跨组同行盲审与修改定稿。

### 2.2 `research_town` — 对标 **ICML 2025 Main** `ulab-uiuc/research-town` (`backend/*`)
- **知识结构 & 引擎**：`ScholarGraph` · `CommunityEngine(mode="bipartite_textgnn_fsm")`
- **核心源码级机制**：
  1. **Scholar-Paper Heterogeneous Bipartite Graph & `AGG-global` TextGNN Message Passing**：利用 `ScholarGraph` 的「学者节点 $\leftrightarrow$ 论文节点」异构二部图拓扑，实现论文核心文本级消息传递算子 `AGG-global`（聚合目标学者一跳代表作消息 + 二跳合作学者邻域研究空白文本表示）；
  2. **Four-State Research Community FSM（研讨室四态有限状态机）**：严格驱动 `Brainstorm (聚合邻域起草) -> Discuss (多学者互补增益) -> Review (持不同文献背景审稿人打分质询) -> Rebuttal (作者回应质疑并针对性修订方案)` 完整状态流转，并将状态迁移轨迹存入 `state.metadata["research_town_fsm_log"]`。

### 2.3 `scimuse` — 对标 ***PNAS* 2026.11** `artificial-scientist-lab/SciMuse`
- **知识结构 & 引擎**：`ConceptGraph` · `CommunityEngine(mode="concept_pair_elo")`
- **核心源码级机制**：
  1. **Cross-Cluster High-Potential Concept Pair Sampling**：构建 `ConceptGraph`，调用 `find_bridging_concept_pairs(...)` 挖掘「各自高频重要、但直接共现极少、存在二跳/三跳潜在结构桥梁」的跨子领域高潜概念对 $(c_a, c_b)$；
  2. **Concept-Bridge Proposal Synthesis & Pairwise Elo Interestingness Ranking**：围绕每组跨界概念对合成交叉研究 `IdeaCard`，随后通过双盲成对比较（Pairwise Comparison）更新每张卡的 **Elo 趣味性等级分（`elo_rating`，初始 `1000.0`，标准 $K=32$ Logistic 更新）**，按 Elo 分数选出最具跨界启发性的 Top-$K$ 提案。

### 2.4 `sciagents` — 对标 ***Advanced Materials* 2025** `lamm-mit/SciAgentsDiscovery`
- **知识结构 & 引擎**：`ConceptGraph` · `CommunityEngine(mode="ontologist_swarm")`
- **核心源码级机制**：
  1. **Knowledge Graph Multi-Hop Path Sampling**：在 `ConceptGraph` 上采样连接不同技术概念簇的多跳语义路径 $c_1 \to c_2 \to \dots \to c_L$（$L \in [3, 5]$）；
  2. **5-Role Ontologist Multi-Agent Swarm**：严格按原论文角色链协同推演——
     - `Ontologist`：形式化定义路径上各概念节点在 AI/CS 语境下的精确映射与结构类比关系；
     - `Scientist_1`：沿路径正向推导创新的算法架构/机制假设（产出 `IdeaCard` 初稿）；
     - `Scientist_2`：深化数学/系统实现细节、算力复杂度与实验验证协议；
     - `Critic`：从理论前提漏洞、退化边界与实验混杂因子发起严苛证伪质询；
     - `Planner`：吸收 `Critic` 质询完成闭环修补并固化 `CSResearchProposal`。

---

## 3. 注册表汇总与离线机制级测试（`tests/test_tree_and_community_methods.py`）

1. 在 `src/ideakit/methods/__init__.py` 中导入 `tree_qd_methods` 与 `community_methods`，确保 `ideakit.list_methods()` 完整列出全部 **19 个注册方法**：
   - 基线（2）：`vanilla`, `bon_rag`
   - Pipeline（4）：`stanford_ideator`, `chain_of_ideas`, `ideaspark`, `scipip`
   - Loop（5）：`research_agent`, `scimon`, `nova`, `ai_scientist_ideator`, `hyporefine`
   - Tree/QD（4）：`moose_hierarchical`, `iris_mcts`, `flowpie`, `ideagent_qd`
   - Community（4）：`virsci`, `research_town`, `scimuse`, `sciagents`
2. 编写离线确定性单元测试 `tests/test_tree_and_community_methods.py`（无需外网、无需启动 `vLLM`，3 秒内跑通）：
   - 参数化验证新增全部 8 个方法通过 `await ideakit.agenerate(..., method=m, num_ideas=2, runtime=mock_runtime)` 端到端产出合法 `CSResearchProposal`；
   - 专项断言每个方法的专属核心机制：
     - `moose_hierarchical` 真实经历 4 层层次束剪枝；
     - `iris_mcts` 树节点满足 UCT 选择与父链访问次数 $N(\text{root}) = \sum N(\text{children}) + 1$ 反向传播守恒不变量；
     - `flowpie` 在树搜索中途动态触发了反向制导的新文献查询；
     - `ideagent_qd` 维护了多生态位 QD 归档、保留 `protected_novel_core` 并通过 `compute_yield_mis` 筛选；
     - `virsci` 构建非空 `ScholarGraph` 并包含组内讨论与跨组评议两阶段记录；
     - `research_town` 执行二部图 `AGG-global` 邻域聚合并完整走完 `Brainstorm -> Discuss -> Review -> Rebuttal` 四态状态机；
     - `scimuse` 采样跨簇概念对并计算出差异化 `elo_rating`；
     - `sciagents` 采样概念图路径并依次经过 `Ontologist -> Scientist_1 -> Scientist_2 -> Critic -> Planner` 五角色轨迹；
     - 预算门控验证：当 `BudgetConfig(max_llm_calls=...)` 在树搜索中途触顶且 `graceful_on_budget_limit=True` 时，引擎平滑收敛产出当前最优结果而不崩溃。

---

## 4. 验收命令与汇报模板

1. 运行 `/home/laip/miniconda3/envs/vllm_d/bin/python -m pytest -v`（全量绿灯通过）。
2. 运行 `/home/laip/miniconda3/envs/vllm_d/bin/ruff check src tests`（0 告警 / 0 错误）。
3. 运行 `/home/laip/miniconda3/envs/vllm_d/bin/ideakit methods` 确认终端清晰输出全部 **19 个注册方法**。
4. 将 `docs/SERVER_MILESTONES.md` 中的 `Milestone 3` 勾选为 `[x]`，执行本地 `git commit -m "feat(m3): implement TreeQDEngine, CommunityEngine, and 8 tree/community ideation methods"`（暂不 `git push`）。
5. 输出简明验收汇报（环境确认、新增文件列表、19 个注册方法总表、`pytest -v` 与 `ruff` 统计）。
