# IdeaKit 服务器端分阶段开发进度追踪表 (`SERVER_MILESTONES.md`)

本文件用于在本地规划端与 GPU 服务器实现端之间同步开发进度。每完成一个 Milestone，请在服务器上运行对应验收命令并将结果同步反馈，以获取下一阶段的精细实现 Prompt。

---

## 进度总览

- [x] **Milestone 0：仓库初始化、权威文献核验与 `core/` 核心数据契约锁定**
  - `pyproject.toml`、`configs/`、`docs/`、`src/ideakit/core/` 接口契约与 `tests/test_smoke.py` 就绪
- [x] **Milestone 1：云边双引擎推理网关、SQLite 缓存、五源时间锁学术检索与四大内存知识图结构**
  - 目标文件：`src/ideakit/backends/{llm,embeddings,cache,literature}.py`, `src/ideakit/core/{knowledge,engines}.py`, `tests/test_core_and_backends.py`
  - 验收命令：`pytest tests/test_smoke.py tests/test_core_and_backends.py -v` 及 `ideakit check-endpoint --config configs/vllm_local.yaml`
- [ ] **Milestone 2：五大原子算子库 + 第一批主力开源方法合并（Pipeline & Loop 共 9 方法 + 2 基线 + VS 插件）**
  - 目标文件：`src/ideakit/operators/*.py`, `src/ideakit/methods/{baselines,pipeline_methods,loop_methods}.py`, `tests/test_pipeline_and_loop_methods.py`
  - 覆盖方法：`vanilla`, `bon_rag`, `stanford_ideator`, `chain_of_ideas`, `ideaspark`, `scipip`, `research_agent`, `scimon`, `nova`, `ai_scientist_ideator`, `hyporefine` (+ `use_verbalized_sampling`)
  - 验收命令：`pytest tests/test_pipeline_and_loop_methods.py -v`
- [ ] **Milestone 3：第二批进阶开源方法合并（Tree/QD 搜索 & 学术社区图引擎 共 7 方法）**
  - 目标文件：`src/ideakit/methods/{tree_qd_methods,community_methods}.py`, `tests/test_tree_and_community_methods.py`
  - 覆盖方法：`moose_hierarchical`, `iris_mcts`, `flowpie`, `ideagent_qd`, `virsci`, `research_town`, `scimuse`, `sciagents`
  - 验收命令：`pytest tests/test_tree_and_community_methods.py -v`
- [ ] **Milestone 4：全开源顶会评测套件 (`eval/`)、双盲 Elo 竞技场与完整 CLI 交付**
  - 目标文件：`src/ideakit/eval/{normalizer,reviewers,arena_metrics}.py`, `src/ideakit/cli.py`, `tests/test_eval_and_cli.py`
  - 覆盖评测：`CardNormalizer` + `InnoEval` (ICML'26) + `TreeReview` (EMNLP'25) + `POPPER` (ICML'25) + `IdeationArena` + `Vendi / Yield`
  - 验收命令：`pytest -v` 及服务器真实 `vLLM` / API 端到端 `ideakit run` 与 `ideakit arena` 实测
