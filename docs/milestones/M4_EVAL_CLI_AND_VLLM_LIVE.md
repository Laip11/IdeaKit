# Milestone 4 开发与验收规范：全开源顶会评测套件、完整 CLI 与共享 GPU 真实 `vLLM` 挂载实测

> **执行说明（致服务器端编程 Agent）**：
> 本阶段是 `ideakit` 的收官交付阶段，包含两部分：
> 1. 完成 **全开源免训练评测套件 (`src/ideakit/eval/`)** 与 **完整命令行工具 (`src/ideakit/cli.py`)** 并通过全部离线单元测试；
> 2. 结合服务器上 `/home/laip/miniconda3/envs/vllm_d` 环境、`/home/laip/zyx/models/vllm_scripts` 部署脚本以及 `0-3` 号共享 GPU 的实时空闲显存，**按「预留 10GB 安全余量、其余尽量吃满（如 `0.80` 左右）」计算 `GPU_MEMORY_UTILIZATION` 拉起（或连接）本地 `vLLM` 服务**，完成真实大模型端到端构思生成与评测实测。

---

## 0. 环境与共享 GPU 安全红线（最高优先级）

1. **Python 环境红线**：全程使用 `/home/laip/miniconda3/envs/vllm_d/bin/python`，**严禁升级或改动 `vllm`、`torch`、`triton` 或任何已有依赖**。
2. **共享 GPU (`0-3` 号卡) 共存红线**：
   - `0-3` 号卡上当前有其他用户运行轻量任务（占用少量显存）。**严禁影响、抢占或 kill 其他用户的任何进程！**
   - **严禁直接修改或覆盖 `/home/laip/zyx/models/vllm_scripts/` 下的原始脚本文件**（只读查看脚本内容，通过环境变量如 `CUDA_VISIBLE_DEVICES=... GPU_MEMORY_UTILIZATION=...` 或在本仓库 `configs/` 下生成配置来启动/对接）。
   - 启动 `vLLM` 前必须先执行 `nvidia-smi` 查看 `0-3` 号卡每张卡的 `Memory-Usage`；**不要保守只开 `0.50` 浪费显存**，而是按公式 **`GPU_MEMORY_UTILIZATION = min(0.88, floor(((空闲显存GB - 10) / 单卡总显存GB) * 100) / 100)`** 尽可能吃满显卡以拉高 KV Cache 并发（例如 80GB 卡他人仅占 4GB、剩 76GB，留 10GB 后可用 66GB，直接开到 **`0.80` ~ `0.82`**！只需确保给卡上他人留够 **10GB** 空闲余量即可）。

---

## 1. 全开源免训练顶会评测套件（`src/ideakit/eval/`）

在 `src/ideakit/eval/__init__.py` 统一导出核心评测类与便捷函数，并在 `src/ideakit/__init__.py` 暴露顶层 `aevaluate`、`evaluate`、`aarena`、`arena`。

### 1.1 前置格式与长度消偏器 `src/ideakit/eval/normalizer.py`
- **`CanonicalCardNormalizer(max_words_per_field: int = 120, max_total_words: int = 480, use_llm_rewrite: bool = False)`** — 针对 *Style Wins, Substance Loses* (`arXiv:2608.01666`) 揭示的大模型裁判排版/长度偏见：
  - 将任意方法输出的 `CSResearchProposal` 或 `IdeaCard` 统一映射为**匿名标准五段式 `IdeaCard`**（剥离方法名、花哨 Markdown 装饰符、自夸形容词套话，并将各字段词数/字符数确定性截断或等长压缩至统一上限）；
  - 计算消偏诊断指标 `StyleAuditMetrics`（原始字数、标准化后字数、压缩比、格式标记密度），确保不同方法送入 `InnoEval` 或 `IdeationArena` 时长度与格式严格对齐。

### 1.2 多视角证据审查与递归证伪器 `src/ideakit/eval/reviewers.py`
1. **`InnoEvalReviewer`** — 对标 **ICML 2026 Main** `zjunlp/InnoEval`：
   - **Step 1（异构外部证据锚定）**：针对待评方案自动提取核心技术主张检索词，调用 `UnifiedLiteratureClient`（`OpenAlex + S2 + arXiv + GitHub`，自动复用本地 SQLite 缓存并遵守 `cutoff_date` 时间锁）拉取真实外部先验文献与开源仓库证据包；
   - **Step 2（多视角评审委员会并发评审）**：用 `role="critic"` 组建 4 个互补视角评审员——`LiteratureNoveltyJudge`（对照外部检索证据核查是否撞车）、`MethodologySoundnessJudge`（推导理论与模块自洽性）、`EmpiricalFeasibilityJudge`（核查基线、消融与算力可行性）、`ImpactAreaChair`（综合学术意义与校准总分）；
   - 输出结构化 `InnoEvalReport`：5 维 $1\text{–}10$ 校准评分（`novelty`, `soundness`, `feasibility`, `significance`, `clarity`）、加权总分 `overall_score`、引用的外部真实文献/仓库证据 ID 列表及审稿意见摘要。
2. **`TreePopperAuditor(max_depth: int = 2, max_branches: int = 3)`** — 对标 **EMNLP 2025 Main** `YuanChang98/tree-review` + **ICML 2025 Main** `snap-stanford/POPPER` + **ICLR 2026 Main** *Ideation-Execution Gap*：
   - **Dynamic Question Tree（自顶向下动态递归问题树）**：围绕方案核心有效性与新颖性声明，先生成高层质疑问题节点，仅对存疑节点递归追问叶级可核查子问题（大幅节省评审 Token）；
   - **POPPER Sequential Falsification & Execution-Gap Audit**：针对叶问题设计可证伪性检验（是否存在未控制的混淆变量、是否漏掉平凡强基线、`mvp_pilot_experiment` 能否在宣称的 `compute_tier` 下真正证伪核心假设），输出 `TreePopperReport`（问题树结构、`falsification_risk_score`、`execution_readiness_score`、致命前提漏洞清单）。

### 1.3 双盲对称 Elo 竞技场与集合几何指标 `src/ideakit/eval/arena_metrics.py`
1. **`IdeationArena(swap_positions: bool = True, dimensions: tuple[str, ...] = ("overall", "novelty", "soundness", "feasibility", "significance"), initial_elo: float = 1000.0)`** — 对标 **EMNLP 2026 Main** *Research Ideation Arena* & *CoI Idea Arena*：
   - 接收同一 `topic` 下多个方法生成的提案字典 `dict[method_name, list[CSResearchProposal | IdeaCard]]`（或直接传入 `methods: list[str]` 自动调用 `agenerate` 生成后对战）；
   - **强制前置消偏**：所有参赛提案必须先经 `CanonicalCardNormalizer` 转为等长匿名五段式卡片（以匿名代号 `Proposal A` / `Proposal B` 呈现）；
   - **A/B 位置交换对称双盲对局**：每对跨方法样本并发执行 `(A vs B)` 与 `(B vs A)` 两次 `role="critic"` 评判（仅当两次一致判同一方胜才记胜负 `1.0 / 0.0`，前后矛盾记平局 `0.5 / 0.5`，彻底消除位置偏见）；
   - **纯 NumPy Bradley-Terry / Elo 极大似然拟合**：基于全部成对胜负平矩阵，使用纯 `NumPy` 迭代 MM / Luce 谱算法（带平滑正则以防全胜发散）拟合每个方法在各维度上的 **Bradley-Terry Elo 等级分（均值锚定 `1000.0`）** 与胜率矩阵，输出结构化 `ArenaLeaderboard`。
2. **集合级多样性与质量-多样性指标 `compute_set_metrics(...)`**：
   - 复用 `backends/embeddings.py` 中的 `compute_vendi_score` 与 `compute_yield_mis`，一次性输出提案集合的：
     - `vendi_score`（核矩阵特征值指数熵，衡量有效独立语义方向数）；
     - `yield_count` & `yield_indices`（跨过质量分数门槛且两两余弦相似度 $< \tau$ 的最大独立有效创意数 MIS）；
     - `intra_set_distinctness`（集合内两两 `1 - cosine_sim` 均值 IDI）；
   - 提供轻量基准协议辅助函数 `build_backtest_config(cutoff_date: str)`（支持 **KDD'25 `IdeaBench`** 富参考文献上下文回测模式与 ***Nature Communications* '26 `LiveIdeaBench`** 极简关键词发散测试模式）。

---

## 2. 完善 `ideakit` CLI 全套命令（`src/ideakit/cli.py`）

保留已有的 `methods`、`validate-config`、`check-endpoint` 命令，新增/完善以下核心子命令（使用 `rich` 表格/面板美观渲染终端摘要，并支持 `-o / --output <path.json>` 导出完整 JSON）：
1. **`ideakit operators`**：以 `rich` 表格列出全部已注册的原子算子名称与所属槽位类别。
2. **`ideakit run`**：
   - 参数：`--topic / -t <str>`、`--method / -m <str>`（默认 `stanford_ideator`）、`--config / -c <yaml>`（可选）、`--num-ideas / -n <int>`（默认 `4`）、`--vs / --no-vs`（开启 ICML'26 `Verbalized Sampling`）、`--cutoff-date <YYYY-MM-DD>`（可选时间锁覆盖）、`--output / -o <json_path>`（可选）。
   - 执行构思生成，终端打印每条 `CSResearchProposal` 的标题、核心方法摘要、MVP 先导验证实验、算力档位及本次运行的 Token/调用次数账本汇总，并按需写入 JSON 文件。
3. **`ideakit eval`**：
   - 参数：`--input / -i <proposals.json>`、`--config / -c <yaml>`、`--mode <innoeval|treepopper|all>`（默认 `all`）、`--quality-threshold <float>`（默认 `6.5`）、`--output / -o <eval_report.json>`。
   - 读取 `ideakit run` 导出的提案 JSON，先做 `CanonicalCardNormalizer` 标准化，再运行对应评审器 + `compute_set_metrics`（`Vendi Score` / `Yield` / `IDI`），打印完整评分报告。
4. **`ideakit arena`**：
   - 参数：`--topic / -t <str>`、`--methods <comma_separated>`（如 `vanilla,stanford_ideator,nova`）或 `--inputs <file1.json,file2.json>`、`--config / -c <yaml>`、`--num-ideas / -n <int>`（默认 `2`）、`--output / -o <arena_result.json>`。
   - 执行消偏双盲对称对战，终端以 `rich` 排行榜表格输出各方法的 Bradley-Terry Elo 分数、胜平负统计与 `Vendi / Yield` 对比。

---

## 3. 离线全量单元测试（`tests/test_eval_and_cli.py`）

编写纯离线确定性测试 `tests/test_eval_and_cli.py`，验证：
1. `CanonicalCardNormalizer` 能剥离冗余格式并将超长提案与简短提案压缩对齐至上限词数内；
2. `InnoEvalReviewer` 正确检索外部证据（且携带 `cutoff_date` 时不泄漏未来引用数）并汇总 4 角色 5 维校准评分；
3. `TreePopperAuditor` 正确展开深度受控的动态质疑问题树并输出证伪风险与 MVP 可执行性诊断；
4. `IdeationArena` 在对称 Mock 裁判下位置交换无偏，且当方法 A 真实质量显著优于 B 优于 C 时，拟合出的 Bradley-Terry Elo 满足 `Elo(A) > Elo(B) > Elo(C)`；
5. `compute_set_metrics` 的 `vendi_score`、`yield_count`、`intra_set_distinctness` 数学精度正确；
6. CLI `operators`、`methods`、`run`、`eval`、`arena`（通过离线 Mock 注入）全部退出码为 `0` 且 JSON 落盘格式完整。

---

## 4. 服务器共享 GPU (`0-3` 卡) + `/home/laip/zyx/models/vllm_scripts` 真实端到端实测

在离线单测 **100% 全绿通过**之后，请按以下安全步骤完成真实本地 `vLLM` 端到端冒烟实测：

1. **只读侦察显卡空闲状态与已有脚本**：
   - 运行 `nvidia-smi` 查看 `0-3` 号卡每张卡的总显存、当前已用显存和空闲显存；
   - 查看 `ls -la /home/laip/zyx/models/vllm_scripts` 及脚本内容（**严禁修改原脚本**），同时查看 `/home/laip/zyx/models/` 下有哪些已下载好的生成模型（以及是否有 `bge` / `embedding` 向量模型），并检查当前机器是否已有正在监听的 `vLLM` 端口（如 `ss -tlnp`）。
2. **预留 10GB 余量最大化利用显存挂载 `vLLM`（若尚未运行）**：
   - 从 `/home/laip/zyx/models/vllm_scripts` 中挑选一个适合当前 `0-3` 号卡空闲显存的主力开源生成模型脚本（甚至可充分利用高显存占比跑更大尺寸或更高并发的主力模型）；
   - 挑选空闲显存最充裕的 GPU 卡号，按 **`(空闲显存GB - 10) / 总显存GB`** 计算 `GPU_MEMORY_UTILIZATION`（例如开到 **`0.78` ~ `0.85`**，给他人留 10GB 即可，尽量吃满显卡保证高并发吞吐！），在 `/home/laip/miniconda3/envs/vllm_d` 环境下后台拉起 `vLLM`，轮询 `/v1/models` 直至就绪。
   - **生成服务器实测配置文件 `configs/server_live.yaml`**：将 `default_llm` 对准刚启动的本地 `vLLM` 端口与真实 served model 名称；若 `/home/laip/zyx/models` 中有本地 Embedding 模型且显存宽裕可低占比（`0.10`）拉起，否则直接将 `embedding.provider` 设为 `"local_ngram"`（零额外显存占用！）。
3. **执行真实端到端 CLI 验收**：
   - 运行 `/home/laip/miniconda3/envs/vllm_d/bin/ideakit check-endpoint -c configs/server_live.yaml` 确认连通状态 `OK`；
   - 运行一次真实的 `/home/laip/miniconda3/envs/vllm_d/bin/ideakit run -t "Adaptive test-time compute allocation for reasoning LLMs" -m stanford_ideator -n 2 -c configs/server_live.yaml -o /tmp/ideakit_live_run.json`；
   - 运行一次真实的 `/home/laip/miniconda3/envs/vllm_d/bin/ideakit eval -i /tmp/ideakit_live_run.json -c configs/server_live.yaml -o /tmp/ideakit_live_eval.json`；
   - 实测验证通过后：**若该 `vLLM` 进程是你为本次验收临时拉起的，请干净关闭你刚拉起的临时 `vLLM` 进程（仅关闭你记录的自身 PID，严禁误杀他人进程！）以释放显卡资源**，并在汇报中附上你实测验证通过的一键启动命令，方便用户后续跑正式实验时随时一键拉起。

---

## 5. 最终验收与汇报模板

1. 确认 `/home/laip/miniconda3/envs/vllm_d/bin/python -m pytest -v` 全套测试套件（M0 + M1 + M2 + M3 + M4）100% 通过，`ruff check src tests` 0 告警。
2. 将 `docs/SERVER_MILESTONES.md` 中的 `Milestone 4` 勾选为 `[x]`，同步更新根目录 `README.md` 的完整 19 方法列表、CLI 用法与低显存挂载 `vLLM` 示例，执行本地 `git commit -m "feat(m4): complete open-source evaluation suite, CLI, and live vLLM server config"`（暂不自动 `git push`）。
3. 输出完整收官汇报：
   - 全套 `pytest -v` 通过总数与 `ruff` 状态；
   - 服务器 `0-3` 卡实测选用的 `vllm_scripts` 脚本名、`GPU_MEMORY_UTILIZATION` 参数、`configs/server_live.yaml` 配置内容；
   - 真实 `vLLM` 跑出的 `CSResearchProposal` 样例摘要与 `InnoEval + TreePopper + Vendi/Yield` 实测评分结果。
