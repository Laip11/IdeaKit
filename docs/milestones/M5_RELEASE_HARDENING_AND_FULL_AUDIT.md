# Milestone 5（v1.0 正式开源发布级打磨）：19 方法全量真机实测、高并发压力/容错测试、标准打包与旗舰级双语文档

> **定位说明**：
> Milestone 0–4 完成了功能架构闭环（`58/58` 离线单测 + `stanford_ideator` 单方法真机冒烟）。但距离一个**可直接公开发布、经得起外部研究者 `pip install` 严苛检验的成熟开源库（`v1.0.0 Release-Ready`）**，还必须打穿以下 **五大发布级质量关卡**。任何在真机全量实测与压力测试中暴露的真实边界 Bug，必须在源码层根治并补齐回归测试！

---

## 0. 环境与共享 GPU 安全红线（保持不变）

1. Python 环境唯一路径：`/home/laip/miniconda3/envs/vllm_d/bin/python`，**严禁改动 `vllm`、`torch`、`triton` 等已有核心包**。
2. 共享 GPU (`0-3` 卡) 红线：启动 `vLLM` 前必查 `nvidia-smi`，挑选最空闲卡（如 GPU 1），按 **「给他人预留 10GB 显存余量、其余尽量吃满（如 `0.84`）」** 启动临时 `vLLM`（用 `setsid` 独立进程组管理，严禁修改 `/home/laip/zyx/models/vllm_scripts` 原脚本，全部实验结束后按自身 PGID 干净释放显存并二次核验 `nvidia-smi`）。

---

## 关卡 1：全部 19 个方法 + 全部插件功能的真实 `vLLM` 全矩阵实测（杜绝「仅靠 Mock 通过」）

之前仅真机跑了 `stanford_ideator`。真实 Thinking 模型（如 `Qwen3.5-9B` / `Qwen3.8-27B-FP8`）与真实外网学术 API 在复杂图/树方法上往往会暴露出 Mock 测不出的 Schema 畸变（如字符串型数字 `"8.5"`、非预期 `compute_tier` 枚举名、空引用链、稀疏概念图断连等）。

1. 编写可复现的真机全矩阵审计脚本 `scripts/run_live_release_audit.py`（结果落盘至 `docs/benchmarks/live_audit_report.json` 与 `docs/benchmarks/LIVE_BENCHMARK_REPORT.md`）：
   - **19 个注册 `method=` 逐一真机端到端跑通**（每个方法在真实本地 `vLLM` + 真实学术检索下至少完整跑通 `num_ideas=2`，记录耗时、LLM 调用次数、Prompt/Completion Tokens、提取的思维链条数、产出提案完整性）：
     - 基线（2）：`vanilla`（分别实测 `zero_shot` / `cot` / `rag` 三子模式）、`bon_rag`
     - Pipeline（4）：`stanford_ideator`、`chain_of_ideas`、`ideaspark`、`scipip`
     - Loop（5）：`research_agent`、`scimon`、`nova`、`ai_scientist_ideator`、`hyporefine`（同时实测「自动合成观测」与「显式传入 `EmpiricalObservation` 失败日志」两种用法）
     - Tree/QD（4）：`moose_hierarchical`、`iris_mcts`、`flowpie`、`ideagent_qd`
     - Community（4）：`virsci`、`research_town`、`scimuse`、`sciagents`
   - **全部横切插件与高级特性真机核验**：
     - `use_verbalized_sampling=True`（ICML'26 显式概率分布抗坍缩插件）真机跑通并校验 `prior_probability`；
     - 用户自定义 `@register_operator` 算子通过 `|` 与 `&` 组合真机跑通；
     - `RuntimeModelRouting` 多角色路由（`default` / `cheap` / `critic`）与 `cutoff_date="2024-06-01"` 时间锁真机核验（断言实时检索回的所有文献发表日 `<= 2024-06-01` 且 `citation_count is None`）；
   - **四大引擎代表方法真机 `IdeationArena` 双盲对战实验**：
     - 在同一 AI/CS 前沿课题上，对四大引擎代表方法（如 `vanilla` vs `stanford_ideator` vs `nova` vs `iris_mcts` vs `virsci`）运行真实的 `IdeationArena`（对称双盲 Bradley-Terry Elo）+ `InnoEval` + `TreePopper` + `Vendi / Yield` 对比实验，生成真实基准评测表供写入 `README.md`！
2. **源码级根治所有真机暴露问题**：
   - 例如 Pydantic 字段容错校验器（`field_validator(mode="before")` 自动把模型输出的 `"8.5"` / `"8/10"` 转为 `float`、把非标准 `compute_tier` 字符串智能归一映射到最近合法档位、稀疏 `CitationChain` / `ConceptGraph` / `ScholarGraph` 零边时的优雅退化合成等），每修一处同步加入单测防止回退。

---

## 关卡 2：高并发压力测试与极端边界混沌容错测试（`tests/test_stress_and_resilience.py` + 真机并发压测）

1. **SQLite 缓存高并发锁竞争压测**：
   - 检查并加固 `SQLiteCache`：确保启用 `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=10000;` 及必要的写入锁保护；
   - 单测并发启动 **200 个异步读写/过期清理协程** 轰击同一 `.sqlite3` 文件，断言 **0 次 `sqlite3.OperationalError: database is locked`**、0 数据损坏。
2. **真实 `vLLM` 高并发吞吐与稳定性压测**：
   - 在 `MAX_NUM_SEQS=32` 的本地 `vLLM` 实例上，使用 `asyncio.gather` 并发打满 **16~32 路结构化推理请求与多主题并行构思任务**，统计总耗时、吞吐量（`tokens/s`）、P50/P95 延迟、错误率（要求 0 未捕获异常、0 `ResourceWarning` 未关闭连接泄漏）及 GPU 显存峰值稳定性，写入 `docs/benchmarks/LIVE_BENCHMARK_REPORT.md`。
3. **极端恶劣输入与故障注入混沌测试（Chaos & Boundary Fuzzing）**：
   - **零文献饥饿边界（Zero-Paper Starvation）**：当外网断连或极冷门查询导致所有检索源返回 `0` 篇论文时，验证全部 **4 类知识结构 + 19 个方法** 均能优雅降级走完（绝不出现 `IndexError`、`ZeroDivisionError` 或 `np.vstack([])` 空数组崩溃！）；
   - **极小候选池边界（`num_ideas=1` / 单卡池）**：当候选池仅剩 `1` 张卡片时，验证 `CosineDeduplicator`、`ClusterRepresentativeSelector`、`SwissTournamentRanker`、`PairwiseEloRanker`、`YieldMISSelector`、`compute_set_metrics`（`Vendi Score = 1.0`）与 `IdeationArena` 全部平滑返回零报错；
   - **脏输出与瞬态故障风暴**：注入截断的 `<think>` 标签（无闭合 `</think>`）、Markdown 代码块包裹的残缺 JSON、尾随逗号、字符串分数、HTTP 429/502 瞬态错误，验证 `tenacity` 退避重试与 JSON 自愈 100% 恢复。

---

## 关卡 3：开发者体验（DX）、可观测性与实时进度反馈

1. **实时进度回调与终端体验**：
   - 当一个方法执行 30~60 次 LLM 调用耗时 1~3 分钟时，终端不能假死黑屏：为 `IdeationState` / `agenerate` 增加轻量可选 `on_step` 进度回调钩子，并在 CLI `ideakit run / eval / arena` 中用 `rich.status` / 实时阶段日志动态展示当前执行到的算子名称与实时累计 `llm_calls / tokens`（同时提供 `--quiet / -q` 静默开关方便批处理脚本）。
2. **干净的日志命名空间与轨迹导出**：
   - 统一使用 `logging.getLogger("ideakit.*")`，不污染 Python root logger；
   - CLI `ideakit run` 支持 `--save-traces`（可选将剥离出的完整 `reasoning_traces` 与中间树/图元数据一并导出到 JSON，方便科研复盘分析）。

---

## 关卡 4：成熟开源工程规范、类型标记（PEP 561）、CI 与离线 Wheel 洁净室安装验证

1. **开源许可证与类型分发文件**：
   - 在仓库根目录补齐标准 **`LICENSE`** 文件（与 `pyproject.toml` 声明的 `Apache-2.0` 严格一致）；
   - 新增 **`src/ideakit/py.typed`** 空标记文件（PEP 561），并确保 `pyproject.toml` 打包时包含 `py.typed`，使外部用户获得完整 IDE 类型提示。
2. **GitHub Actions 自动化 CI（`.github/workflows/ci.yml`）**：
   - 配置标准 CI 工作流：在 `push` / `pull_request` 时矩阵测试 Python `3.10`、`3.11`、`3.12`，自动执行 `ruff check src tests`、`pytest -v` 及构建打包校验。
3. **构建产物与跨目录洁净导入验证**：
   - 构建或校验打包文件树，确保 `core / backends / operators / methods / eval` 五大子包与 `py.typed` 完整无缺，且未混入 `.ideakit_cache` 或测试垃圾；
   - 切换工作目录至 `/tmp`（彻底脱离仓库根目录），运行 `/home/laip/miniconda3/envs/vllm_d/bin/python -c "import ideakit; ..."` 与 `ideakit info`，确保不存在任何写死相对仓库路径的隐式依赖。

---

## 关卡 5：旗舰级开源双语文档（`README.md` + `README_zh.md`）与可运行 `examples/`

1. **旗舰级双语 `README.md`（国际开源社区标准英文主文档）+ `README_zh.md`（详尽中文文档）**：
   - 顶部互链切换（`English | 简体中文`）+ 状态徽章（Apache-2.0 License, Python 3.10+, Training-Free, vLLM & Cloud API Native, 19 Methods, 50 Operators）；
   - **定位与核心痛点对比表**：对比传统单论文研究脚本（依赖 GROBID / Neo4j / 百 GB 离线包 / 专属 SFT 权重 / 闭源猜测）与 `IdeaKit` 的统一免训练优势；
   - **60 秒极速上手**：同时给出 ① 本地 `vLLM`（含双端口标准模式 & 单端口 `local_ngram` 零额外显存模式）与 ② 云端商业/聚合 API Key（OpenAI / DeepSeek / Claude / 百炼 / SiliconFlow）的最小可运行代码与 YAML 配置；
   - **19 个注册方法全景速查表**（含发表顶刊/顶会、官方开源仓库致谢链接、所属知识图结构、执行引擎、适用场景与典型 LLM 调用预算）；
   - **50 个原子算子乐高混搭 & 10 行代码 `@register_operator` 自定义算子实战教程**；
   - **消偏评测（`CanonicalCardNormalizer` + `InnoEval` + `TreePopper`）与 `IdeationArena` 双盲 Elo 打榜 + `cutoff_date` 历史回测教程**；
   - **真机实测 Benchmark 数据表**（填入关卡 1 & 2 在 RTX PRO 5000 72GB 上跑出的真实多方法对比数据与并发吞吐指标！）；
   - 致谢（Credits to all 23 upstream open-source repositories）与 BibTeX 引用格式。
2. **可一键运行的 `examples/` 示例目录（并编写自动化测试校验所有示例与 README 代码片段无语法/属性错误！）**：
   - `examples/01_quickstart_vllm_and_api.py`
   - `examples/02_custom_operator_composition.py`
   - `examples/03_multi_method_arena_and_eval.py`
   - **强制要求**：在测试套件中对 `examples/*.py`（支持传入 Mock runtime 或 `--mock` 标志快速自检）做真实执行测试，彻底杜绝文档示例代码写错字段名（如旧版草案中的 `c.compute_heavy`）的尴尬！

---

## 6. 最终验收标准与汇报模板

1. `pytest -v`（含原有 58 项 + 新增压力/混沌/打包/示例自检测试）**100% 通过**，`ruff check src tests examples scripts` **0 告警**。
2. `docs/benchmarks/LIVE_BENCHMARK_REPORT.md` 完整记录 **19/19 方法真机 `vLLM` 100% 跑通明细**、**四大引擎代表方法真机 `IdeationArena` Elo 实验结果** 及 **高并发压测吞吐/延迟报告**。
3. 临时 `vLLM` 进程组干净关闭，`nvidia-smi` 确认 GPU 显存完全恢复原状。
4. 更新 `docs/SERVER_MILESTONES.md` 新增并勾选 `Milestone 5 (v1.0 Release Hardening)`，完成本地 `git commit`（暂不自动 `git push`），输出完整 v1.0 发布级验收报告。
