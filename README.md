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
   ├── UnifiedEmbeddingClient      /v1/embeddings (vLLM bge-m3 / Cloud) + 纯 NumPy 几何库 (余弦去重 / 聚类 / Vendi / Yield)
   └── UnifiedLiteratureClient     OpenAlex + Semantic Scholar + arXiv/Ar5iv + GitHub + SQLite 缓存 + 严格时间锁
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
   ├── 5 类可插拔原子算子:           Grounding | Proposer | Critique | Evolution | Selector
   └── 4 类标准执行引擎:             PipelineEngine | LoopEngine | TreeQDEngine | CommunityEngine
   │
   ▼
[Layer 4: Progressive Schema & Eval] ideakit.core.schema & ideakit.eval
   ├── 三级渐进提案对象:             IdeaSeed (轻量发散) → IdeaCard (匿名五段式消偏卡) → CSResearchProposal (完整可执行蓝图)
   └── 全开源顶会评测套件:           CardNormalizer + InnoEval (ICML'26) + TreeReview (EMNLP'25) + POPPER (ICML'25) + Arena
```

---

## 收录方法全景矩阵（16 个真开源免训练方法 + 2 个对照基线 + 1 个全局采样插件）

> 完整论文标题、研究机构、出版收录页直达链接与源码映射详见 [`docs/ideation_survey_dashboard.html`](docs/ideation_survey_dashboard.html) 与 [`docs/implementation_plan.md`](docs/implementation_plan.md)。

| 执行引擎分类 | 方法标识 (`method=`) | 发表出处 | 对齐的官方开源仓库 | 核心推理机制 |
| :--- | :--- | :--- | :--- | :--- |
| **对照基线** | `vanilla` / `bon_rag` | 标准基线 | 内置标准实现 | Zero-Shot / CoT / Static RAG 及算力对齐 `Best-of-N` RAG + Ranker |
| **1. 单向流水线**<br>`PipelineEngine` | `stanford_ideator` | **ICLR 2025 Main** | `NoviScl/AI-Researcher` | 检索改写 → 超量种子采样 → `0.8` 余弦去重 → 提案扩写 → 5 轮 Swiss 瑞士轮锦标赛 |
| | `chain_of_ideas` | **EMNLP 2025 Findings** | `DAMO-NLP-SG/CoI-Agent` | 构建双向文献演进链 → 归纳演化趋势外推新构思 → 实验方案审稿迭代 |
| | `ideaspark` | *arXiv 2026.07* (Microsoft) | `microsoft/ResearchStudio` | 顶会 1,947 篇 Oral/Reject 归纳 15 张创新模式与常见拒稿死法审计卡 |
| | `scipip` | *arXiv 2024.10* (高频基线) | `cheerss/SciPIP` | 文献痛点推导与无束缚发散脑暴双路径并行生成与交叉合成 |
| **2. 反馈迭代环**<br>`LoopEngine` | `research_agent` | **NAACL 2025 Main** | `JinheonBaek/ResearchAgent` | 引用邻域 + 跨文献实体共现增强 + 5 个准则对齐审稿智能体并行打分修订 |
| | `scimon` | **ACL 2024 Main** | `EagleW/CLBD` | 实体/语义近邻灵感检索 + 对比最相似现存文献强制做差异化变异 |
| | `nova` | **ACL 2025 Findings** | `hflyzju/Nova` | 主动外部知识检索规划（Plan-then-Retrieval）多轮扩充异构种子池与聚类去重 |
| | `ai_scientist_ideator` | ***Nature* (2026.03)** | `SakanaAI/AI-Scientist-v2` | 对齐无模板纯构思引擎 `perform_ideation_temp_free.py`：自主检索查重 + 多轮反思 |
| | `hyporefine` | **ACL 2025 Main** | `ChicagoHAI/hypothesis-generation` | 文献理论先验归纳 + 实验失败样本/观测日志 UCB 奖励协同精炼 |
| **3. 树与网格搜索**<br>`TreeQDEngine` | `moose_hierarchical` | **ICLR'25 & NeurIPS'25 Main** | `ZonglinY/MOOSE-Chem2` | 灵感粗筛 + 由粗到细四级启发式束搜索树（含失败假设记忆跳出局部最优） |
| | `iris_mcts` | **ACL 2025 Demo** | `Anikethh/IRIS-...` | 自适应测试时算力 UCT-MCTS 树扩展与文献问答合成（支持单步交互转向） |
| | `flowpie` | *arXiv 2026.03* | `AIforIP/FlowPIE` | 流引导 MCTS 让构思评分反向制导下一步文献探索（检索-构思协同演化） |
| | `ideagent_qd` | *arXiv 2026.07* | `declare-lab/IDEAgent` | 谱系记忆追踪 + 锁死创新核修复 + 质量-多样性（QD）搜索直接最大化 `Yield` |
| **4. 社区图协同**<br>`CommunityEngine` | `virsci` | **ACL 2025 Main** | `open-sciencelab/Virtual-Scientists` | 基于领域学者发表画像组建高认知多样性虚拟团队：组内研讨 + 跨组新颖性评议 |
| | `research_town` | **ICML 2025 Main** | `ulab-uiuc/research-town` | 学者-论文异构二部图 `AGG-global TextGNN` 消息传递与虚拟研讨室状态机 |
| | `scimuse` | ***PNAS* (2026.11)** | `artificial-scientist-lab/SciMuse` | 跨子领域远距高潜概念对采样注入 + Zero-Shot Elo 学术趣味性对战遴选 |
| | `sciagents` | ***Adv. Materials* (2025)** | `lamm-mit/SciAgentsDiscovery` | 概念共现图跨领域路径寻优 + `Ontologist-Scientist-Critic` 多角色协作推演 |
| **全局采样插件** | `use_verbalized_sampling` | **ICML 2026 Main** | `CHATS-lab/verbalize-sampling` | 显式输出多组候选及概率分布并按权重采样，所有方法均可一键开启抗模式坍缩 |

---

## 快速安装与使用

### 1. 服务器开发环境安装

```bash
git clone git@github.com:Laip11/IdeaKit.git
cd IdeaKit
pip install -e ".[dev]"
pytest
```

### 2. Python SDK 调用与自定义算子示例

```python
import ideakit
from ideakit import EndpointConfig, RuntimeModelRouting, BaseOperator, IdeationState, register_operator

# 方式 A：对接服务器本地双实例 vLLM (或加载 configs/vllm_local.yaml)
routing = RuntimeModelRouting(
    default_llm=EndpointConfig(provider="vllm", model="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1"),
    embedding=EndpointConfig(provider="vllm", model="BAAI/bge-m3", base_url="http://127.0.0.1:8001/v1"),
)

# 一行调用任意开源预设方法 (Milestone 2/3 交付后全量可用)
result = ideakit.generate(
    method="stanford_ideator",
    topic="KV-cache compression for long-horizon reasoning agents",
    routing=routing,
    num_ideas=4,
)

# 方式 B：用户仅需十余行即可注册自定义算子并拼入流水线
@register_operator("vram_constraint_filter")
class VRAMConstraintFilter(BaseOperator):
    async def arun(self, state: IdeationState) -> IdeationState:
        state.cards = [c for c in state.cards if "80G" in c.experiment_outline or not c.compute_heavy]
        return state
```

---

## 文档与开发路线导航

- [`docs/implementation_plan.md`](docs/implementation_plan.md)：v2.1 完整工程架构规范、数据契约与四阶段文件级开发蓝图
- [`docs/ideation_survey_dashboard.html`](docs/ideation_survey_dashboard.html)：交互式权威文献核验（含出版收录页直达链接）与架构映射看板
- [`docs/SERVER_MILESTONES.md`](docs/SERVER_MILESTONES.md)：服务器端分阶段实施与测试验收进度表
