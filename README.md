# IdeaKit

**IdeaKit** (`ideakit`) 是一个专注于 **AI/CS 科研构思生成与评测（Research Idea Generation & Evaluation）** 的现代化 Python 工具包。

全库严格遵循两项核心准则构建：
1. **100% 推理期免训练架构（Training-Free / Inference-Native）**：无需任何模型微调，用户**只需挂载本地 `vLLM` 服务或填入云端 `API Key`**，即可开箱运行全部方法，无需额外安装 Java GROBID、Neo4j 或数十 GB 离线图数据库。
2. **100% 真实开源源码级对齐（Verified Open-Source Only）**：仅收录并统一重构具备真实官方开源代码的代表性方法与评测框架，保留各论文原版核心控制流、超参数与提示协议，同时支持通过 **5 类原子算子（Operators）** 跨论文自由混搭或使用 `@register_operator` 注入自定义算子。

---

## 核心四层统一架构

```text
User Input (Topic / Optional Seed Papers / Empirical Logs + vLLM URL or Cloud API Key)
   │
   ▼
[Layer 1: Unified Backends]        ideakit.backends
   ├── AsyncLLMGateway             vLLM 高并发 / 云端 API / Main-Cheap-Critic 角色路由 / <think> 思维链归档 / JSON 自愈
   ├── UnifiedEmbeddingClient      /v1/embeddings (vLLM bge-m3 / Cloud) + 零显存 local_ngram + 纯 NumPy 几何库 (去重 / 聚类 / Vendi / Yield)
   └── UnifiedLiteratureClient     OpenAlex + Semantic Scholar + arXiv/Ar5iv + GitHub + SQLite 缓存 + 四重时间锁
   │
   ▼
[Layer 2: Knowledge Structures]    ideakit.core.knowledge (纯内存按需构建，平替 GROBID / Neo4j / 离线 FAISS)
   ├── PaperPool                   平面文献与实证观测样本池
   ├── CitationChain               前驱 → 核心锚点 → 演进趋势双向文献链
   ├── ConceptGraph                跨文献实体共现与跨子领域远距概念桥接图
   └── ScholarGraph                实时领域学者画像与学者-论文异构二部图
   │
   ▼
[Layer 3: Operators × Engines]     ideakit.operators & ideakit.core.engines
   ├── 5 类可插拔原子算子 (50 个):  Grounding | Proposer | Critique | Evolution | Selector (+ Tree/QD & Community)
   └── 4 类标准执行引擎:             PipelineEngine | LoopEngine | TreeQDEngine | CommunityEngine
   │
   ▼
[Layer 4: Progressive Schema & Eval] ideakit.core.schema & ideakit.eval
   ├── 三级渐进提案对象:             IdeaSeed (轻量发散) → IdeaCard (匿名五段式消偏卡) → CSResearchProposal (完整可执行蓝图)
   └── 全开源顶会评测套件:           CanonicalCardNormalizer + InnoEval (ICML'26) + TreePopper (EMNLP'25+ICML'25) + IdeationArena (BT-Elo) + Vendi/Yield
```

---

## 收录方法全景矩阵（17 个真开源免训练方法 + 2 个对照基线 + 1 个全局采样插件）

> 完整论文标题、研究机构、出版收录页直达链接与源码映射详见 [`docs/ideation_survey_dashboard.html`](docs/ideation_survey_dashboard.html) 与 [`docs/implementation_plan.md`](docs/implementation_plan.md)。

| 执行引擎分类 | 方法标识 (`method=`) | 发表出处 | 对齐的官方开源仓库 | 核心推理机制 |
| :--- | :--- | :--- | :--- | :--- |
| **对照基线** | `vanilla` / `bon_rag` | 标准基线 | 内置标准实现 | Zero-Shot / CoT / Static RAG 及算力对齐 `Best-of-N` RAG + Swiss Ranker |
| **1. 单向流水线**<br>`PipelineEngine` | `stanford_ideator` | **ICLR 2025 Main** | `NoviScl/AI-Researcher` | 检索改写 → 超量种子采样 → `0.8` 余弦去重 → 提案扩写 → 5 轮 Swiss 瑞士轮锦标赛 |
| | `chain_of_ideas` | **EMNLP 2025 Findings** | `DAMO-NLP-SG/CoI-Agent` | 构建双向文献演进链 → 归纳演化趋势外推新构思 → 实验方案审稿迭代 |
| | `ideaspark` | *arXiv 2026.07* (Microsoft) | `microsoft/ResearchStudio` | 顶会 15 张经典创新模式与常见拒稿死法审计卡 + `ProtectedCoreRefiner` |
| | `scipip` | *arXiv 2024.10* | `cheerss/SciPIP` | 文献痛点推导与无束缚发散脑暴双路径并行生成与交叉合成 |
| **2. 反馈迭代环**<br>`LoopEngine` | `research_agent` | **NAACL 2025 Main** | `JinheonBaek/ResearchAgent` | 实体共现图增强 + Problem-Method-Exp 起草 + 5 准则并行打分定向修补 |
| | `scimon` | **ACL 2024 Main** | `EagleW/CLBD` | 实体/语义近邻灵感检索 + 对比最相似现存文献强制做差异化变异 |
| | `nova` | **ACL 2025 Findings** | `hflyzju/Nova` | 主动外部知识检索规划（Plan-then-Retrieval）多轮扩充异构种子池与聚类选代表 |
| | `ai_scientist_ideator` | ***Nature* (2026.03)** | `SakanaAI/AI-Scientist-v2` | 对齐无模板构思引擎 `perform_ideation_temp_free.py`：历史归档 + 自主查重反思 |
| | `hyporefine` | **ACL 2025 Main** | `ChicagoHAI/hypothesis-generation` | 文献理论先验归纳 + 实验失败样本/观测日志 UCB 奖励协同精炼 |
| **3. 树与网格搜索**<br>`TreeQDEngine` | `moose_hierarchical` | **ICLR'25 & NeurIPS'25 Main** | `ZonglinY/MOOSE-Chem` / `MOOSE-Chem2` | 演化灵感筛选 + 四级由粗到细层次束搜索树（`beam_width=3`） |
| | `iris_mcts` | **ACL 2025 Demo** | `Anikethh/IRIS-...` | 显式 UCT-MCTS 四动作树扩展（含检索问答合成）与父链反向传播 |
| | `flowpie` | *arXiv 2026.03* | `AIforIP/FlowPIE` | 流引导 MCTS 让构思细项分缺口反向制导新文献检索 + 精英种群杂交变异 |
| | `ideagent_qd` | *arXiv 2026.07* | `declare-lab/IDEAgent` | 持久谱系记忆追踪 + 锁死创新核修复 + QD 生态位归档与 `Yield` MIS 搜索 |
| **4. 社区图协同**<br>`CommunityEngine` | `virsci` | **ACL 2025 Main** | `open-sciencelab/Virtual-Scientists` | 动态 `ScholarGraph` 平衡合作/多样性组队 + 组内研讨 + 跨组盲审定稿 |
| | `research_town` | **ICML 2025 Main** | `ulab-uiuc/research-town` | 学者-论文异构二部图 `AGG-global TextGNN` + `Brainstorm->Discuss->Review->Rebuttal` 状态机 |
| | `scimuse` | ***PNAS* (2026.11)** | `artificial-scientist-lab/SciMuse` | 跨子领域远距高潜概念对采样 + K=32 成对 Elo 趣味性对战遴选 |
| | `sciagents` | ***Adv. Materials* (2025)** | `lamm-mit/SciAgentsDiscovery` | 概念图多跳路径寻优 + `Ontologist->Scientist_1->Scientist_2->Critic->Planner` 五角色推演 |
| **全局采样插件** | `use_verbalized_sampling` | **ICML 2026 Main** | `CHATS-lab/verbalize-sampling` | 显式输出多组候选及归一化先验概率并按权重采样，所有方法一键开启抗模式坍缩 |

---

## 快速安装与使用

### 1. 服务器开发环境安装（保护已有 `vllm` / `torch` / `triton`）

```bash
git clone git@github.com:Laip11/IdeaKit.git
cd IdeaKit
uv pip install --python /home/laip/miniconda3/envs/vllm_d/bin/python -e ".[dev]"
/home/laip/miniconda3/envs/vllm_d/bin/python -m pytest -v
```

### 2. 共享 GPU（无额外 Embedding 显存开销）快速挂载 `vLLM`

若服务器上仅需拉起单个生成大模型（不额外占用显存部署 Embedding 实例），可在配置文件中将 `embedding.provider` 设为 `"local_ngram"`（零显存占用，纯 NumPy 确定性向量化），并按剩余空闲显存预留 10GB 余量拉起本地 `vLLM`：

```bash
# 示例：在空闲约 70.5 GiB 的 72GB GPU 上按 (70.54 - 10) / 71.69 = 0.84 启动 Qwen3.5-9B
CUDA_VISIBLE_DEVICES=1 GPU_IDS=1 PORT=9015 \
  MODEL_PATH=/data/laip/model/Qwen/Qwen3.5-9B MODEL_NAME=Qwen3.5-9B \
  GPU_MEMORY_UTILIZATION=0.84 MAX_MODEL_LEN=32768 MAX_NUM_SEQS=32 \
  bash /home/laip/zyx/models/vllm_scripts/Text/qwen3.8-27b-FP8.sh
```

随后校验并运行：

```bash
ideakit check-endpoint -c configs/server_live.yaml
ideakit run -t "Adaptive test-time compute allocation for reasoning LLMs" -m stanford_ideator -n 2 -c configs/server_live.yaml -o /tmp/run.json
ideakit eval -i /tmp/run.json -c configs/server_live.yaml -o /tmp/eval.json
ideakit arena -t "Adaptive test-time compute allocation for reasoning LLMs" --methods vanilla,stanford_ideator,nova -n 2 -c configs/server_live.yaml -o /tmp/arena.json
```

### 3. 全套 CLI 命令一览

```bash
ideakit info                              # 查看版本与已注册方法/算子数量
ideakit methods                           # 表格列出全部 19 个注册方法
ideakit operators                         # 表格列出全部 50 个原子算子及所属槽位
ideakit validate-config -c <yaml>         # 校验 YAML 配置契约
ideakit check-endpoint -c <yaml>          # 异步探测 LLM 与 Embedding 端点连通性
ideakit run -t "..." -m <method> -c <yaml> -o run.json
ideakit eval -i run.json -c <yaml> --mode all -o eval.json
ideakit arena -t "..." --methods m1,m2 -c <yaml> -o arena.json
```

### 4. Python SDK 调用与自定义算子示例

```python
import ideakit
from ideakit import BaseOperator, EndpointConfig, IdeationState, RuntimeModelRouting, register_operator

routing = RuntimeModelRouting(
    default_llm=EndpointConfig(provider="vllm", model="Qwen3.5-9B", base_url="http://127.0.0.1:9015/v1", max_tokens=8192),
    embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
)

# 1. 一键生成研究提案（19 种内置方法任选）
result = ideakit.generate(
    "KV-cache compression for long-horizon reasoning agents",
    method="stanford_ideator",
    routing=routing,
    num_ideas=4,
    use_verbalized_sampling=True,
)

# 2. 一键顶会级评测（InnoEval + TreeReview/POPPER + Vendi/Yield）
eval_report = ideakit.evaluate(result.proposals, topic=result.topic, mode="all")

# 3. 双盲对称 Bradley-Terry Elo 竞技场对比
leaderboard = ideakit.arena(result.topic, methods=["vanilla", "stanford_ideator", "nova"], num_ideas=2)

# 4. 约 10 行注册自定义算子并管道组合
@register_operator("vram_constraint_filter")
class VRAMConstraintFilter(BaseOperator):
    async def arun(self, state: IdeationState) -> IdeationState:
        state.cards = [c for c in state.cards if "cluster" not in c.experiment_outline.lower()]
        return state
```

---

## 文档与开发路线导航

- [`docs/implementation_plan.md`](docs/implementation_plan.md)：v2.1 完整工程架构规范、数据契约与四阶段文件级开发蓝图
- [`docs/ideation_survey_dashboard.html`](docs/ideation_survey_dashboard.html)：交互式权威文献核验（含出版收录页直达链接）与架构映射看板
- [`docs/SERVER_MILESTONES.md`](docs/SERVER_MILESTONES.md)：服务器端分阶段实施与测试验收进度表
- [`docs/milestones/`](docs/milestones/)：Milestone 2–4 文件级工程实施与共享 GPU 实测指南
