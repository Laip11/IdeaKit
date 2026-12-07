<div align="center">

# IdeaKit

**统一免训练开源 AI/CS 科研构思生成与消偏评测工具包**

[English](README.md) | **简体中文**

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Paradigm](https://img.shields.io/badge/Training--Free-Inference--Native-purple.svg)](#核心定位与痛点对比)
[![Methods](https://img.shields.io/badge/Registered_Methods-19-orange.svg)](#收录方法全景矩阵19-个方法--全局采样插件)
[![Operators](https://img.shields.io/badge/Atomic_Operators-50-teal.svg)](#50-个原子算子乐高混搭与自定义扩展)
[![CI](https://img.shields.io/badge/CI-Ruff_%2B_Pytest_%2B_PEP_561-brightgreen.svg)](.github/workflows/ci.yml)

</div>

---

**IdeaKit** (`ideakit`) 将 **17 个经源码核验的免训练开源 AI/CS 科研构思算法**、**2 个算力对齐基准**、**1 个全局抗坍缩插件（ICML 2026 Verbalized Sampling）** 以及 **4 大顶会级自动化评测与对战框架** 统一到一个轻量、可扩展、**100% 推理期免训练**的现代 Python 工具包中。

全库无需安装 Java GROBID、Neo4j 图数据库、百 GB 离线文献包或专属 SFT 微调权重——**只需挂载本地 `vLLM`（支持单卡零额外显存的 `local_ngram` 模式）或填入云端 `API Key`**，即可一键复现、自由混搭并消偏对比所有方法。

---

## 核心定位与痛点对比

| 对比维度 | 传统单篇论文开源研究脚本 | IdeaKit `v1.0.0` |
| :--- | :--- | :--- |
| **环境与重基础设施** | 常见重度依赖 Java GROBID、Neo4j、百 GB 离线语料包或专属训练权重 | **纯 `pip install`**：纯内存按需构建 `PaperPool` / `CitationChain` / `ConceptGraph` / `ScholarGraph` + WAL `SQLiteCache` |
| **模型与接口兼容** | 写死单家 API 或零散正则解析，遇到 Thinking 模型或 LaTeX 反斜杠即崩溃 | 统一 `AsyncLLMGateway`：兼容 `vLLM` / 云端 API / `default-cheap-critic` 三角色路由、`<think>` 分离归档、JSON 与 LaTeX 自愈 |
| **跨论文扩展复用** | 各代码库字典与流程互不兼容，难以消融单个创新模块 | 统一三级渐进对象（`IdeaSeed` → `IdeaCard` → `CSResearchProposal`）+ **50 个** `\|` / `&` 可组合 `@register_operator` 原子算子 |
| **公平消偏评测** | 行文冗长、Markdown 排版与位置偏差严重污染 LLM 裁判 | `CanonicalCardNormalizer` + `InnoEval` + `TreePopper` + 对称双盲 `IdeationArena` (BT-Elo) + `Vendi / Yield` |
| **历史回测防泄漏** | 未来高引论文与 arXiv 更新日期直接导致基准泄漏失真 | 覆盖 OpenAlex / S2 / arXiv / Ar5iv / GitHub 的严格四重 `cutoff_date` 时间防火墙 |

---

## 统一四层架构

```text
User Input (研究主题 / 可选种子文献 / 实验观测日志 + 本地 vLLM URL 或云端 API Key)
   │
   ▼
[Layer 1: Unified Backends]         ideakit.backends
   ├── AsyncLLMGateway              vLLM 高并发 / 云端 API / 三角色路由 / <think> 思维链归档 / JSON+LaTeX 自愈
   ├── UnifiedEmbeddingClient       /v1/embeddings (bge-m3 / 云端) + 零显存 local_ngram + 纯 NumPy Vendi / Yield / K-Means++
   └── UnifiedLiteratureClient      OpenAlex + Semantic Scholar + arXiv/Ar5iv + GitHub + WAL SQLiteCache + 四重时间锁
   │
   ▼
[Layer 2: Knowledge Structures]     ideakit.core.knowledge（100% 内存按需构建）
   ├── PaperPool                    平面文献与实验失败观测样本池
   ├── CitationChain                前驱 → 核心锚点 → 趋势外推双向演进文献链
   ├── ConceptGraph                 跨文献概念实体共现与远距概念桥接图
   └── ScholarGraph                 实时领域学者画像与学者-论文异构二部图
   │
   ▼
[Layer 3: Operators × Engines]      ideakit.operators & ideakit.core.engines
   ├── 50 个原子算子                Grounding | Proposer | Critique | Evolution | Selector | Tree/QD | Community
   └── 4 大执行引擎                 PipelineEngine | LoopEngine | TreeQDEngine | CommunityEngine
   │
   ▼
[Layer 4: Progressive Schema & Eval] ideakit.core.schema & ideakit.eval
   ├── 三级渐进提案对象             IdeaSeed (轻量发散) → IdeaCard (匿名五段式消偏卡) → CSResearchProposal (可执行科研蓝图)
   └── 消偏评测与竞技场             CanonicalCardNormalizer + InnoEval (ICML'26) + TreePopper + IdeationArena (BT-Elo) + Vendi/Yield
```

---

## 60 秒极速上手

### 安装部署

```bash
git clone https://github.com/Laip11/IdeaKit.git
cd IdeaKit
pip install -e ".[dev]"
pytest -v
```

> **共享 GPU / `vLLM` 环境说明**：本包仅依赖轻量纯 Python 与 NumPy 库，绝不改动或升级已有 `vllm`、`torch`、`triton` 版本。

### 方式一（A1）：单端口本地 `vLLM` + 零额外显存 `local_ngram` 向量化（最推荐服务器场景）

仅启动单个生成/推理 `vLLM` 服务，Embedding 直接启用纯 NumPy 零显存 `local_ngram`：

```bash
vllm serve /path/to/Qwen3.5-9B --served-model-name Qwen3.5-9B --port 9015 --reasoning-parser qwen3
```

```python
import ideakit
from ideakit import EndpointConfig, RuntimeModelRouting

routing = RuntimeModelRouting(
    default_llm=EndpointConfig(
        provider="vllm",
        model="Qwen3.5-9B",
        base_url="http://127.0.0.1:9015/v1",
        max_tokens=8192,
    ),
    embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512", base_url=None),
)

result = ideakit.generate(
    "KV-cache compression for long-horizon reasoning agents",
    method="stanford_ideator",
    routing=routing,
    num_ideas=4,
    use_verbalized_sampling=True,
    on_step=lambda step, st: print(f"[{step}] calls={st.ledger.llm_calls} tokens={st.ledger.total_tokens}"),
)
for p in result.proposals:
    print(f"- {p.title} [{p.compute_tier}]\n  MVP: {p.mvp_pilot_experiment}")
```

### 方式一（A2）：双端口标准 `vLLM`（生成大模型 + 独立 `BAAI/bge-m3` 向量端口）

直接使用 [`configs/vllm_local.yaml`](configs/vllm_local.yaml)：

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8000
CUDA_VISIBLE_DEVICES=2   vllm serve BAAI/bge-m3 --task embed --port 8001
ideakit check-endpoint -c configs/vllm_local.yaml
ideakit run -t "Adaptive test-time compute allocation" -m nova -n 4 -c configs/vllm_local.yaml --save-traces -o nova_run.json
```

### 方式二（B）：云端商业 / 聚合 API Key（OpenAI / DeepSeek / Claude / 百炼 / SiliconFlow）

使用 [`configs/cloud_api.example.yaml`](configs/cloud_api.example.yaml)（内置 `${ENV_VAR}` 占位符注入密钥，避免明文落盘）：

```bash
export DEEPSEEK_API_KEY="sk-..."
export SILICONFLOW_API_KEY="sk-..."
ideakit check-endpoint -c configs/cloud_api.example.yaml
ideakit run -t "Uncertainty-calibrated speculative decoding" -m virsci -n 2 -c configs/cloud_api.example.yaml -o virsci.json
```

也可直接一键运行内置示例（附加 `--mock` 可零外网秒级离线自检）：

```bash
python examples/01_quickstart_vllm_and_api.py --mock
python examples/02_custom_operator_composition.py --mock
python examples/03_multi_method_arena_and_eval.py --mock
```

---

## 收录方法全景矩阵（19 个方法 + 全局采样插件）

全部 **19 个注册方法** 与 `use_verbalized_sampling` 插件均保持论文核心算法与超参协议，统一输出可执行 `CSResearchProposal`：

| 执行引擎 | 方法标识 (`method=`) | 发表出处 | 对齐官方仓库 | 知识结构 | 核心机制与适用场景 | 真机调用 (`n=2`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **对照基线** | `vanilla` | 标准基线 | Built-in | `PaperPool` | 支持 `zero_shot / cot / rag` 三模式对照 | 5–6 |
| | `bon_rag` | 算力对齐基线 | Built-in | `PaperPool` | RAG 过采样 → 0.80 余弦去重 → Swiss 排序 | 42 |
| **1. `PipelineEngine`** | `stanford_ideator` | **ICLR 2025 Main** | [AI-Researcher](https://github.com/NoviScl/AI-Researcher) | `PaperPool` | 检索改写 → 随机子集超采样 → 0.80 去重 → 5 轮瑞士轮 | 54 |
| | `chain_of_ideas` | **EMNLP 2025 Findings** | [CoI-Agent](https://github.com/DAMO-NLP-SG/CoI-Agent) | `CitationChain` | 双向演进文献链 → 趋势外推 → 实验方案审稿加固 | 26 |
| | `ideaspark` | *arXiv 2026.07* | [ResearchStudio](https://github.com/microsoft/ResearchStudio) | `PaperPool` | 15 张顶会创新模式卡 + 拒稿死法审计 + 创新核保护 | 51 |
| | `scipip` | *arXiv 2024.10* | [SciPIP](https://github.com/cheerss/SciPIP) | `ConceptGraph` | 文献瓶颈推导与无约束脑暴双路径并行杂交 + 查重 | 45 |
| **2. `LoopEngine`** | `research_agent` | **NAACL 2025 Main** | [ResearchAgent](https://github.com/JinheonBaek/ResearchAgent) | `ConceptGraph` | 实体共现图增强 + PME 起草 + 5 准则并行打分定向修补 | 19 |
| | `scimon` | **ACL 2024 Main** | [CLBD](https://github.com/EagleW/CLBD) | `ConceptGraph` | 邻域概念联想 + 二次撞车检索 + 差异化新颖性变异 | 52 |
| | `nova` | **ACL 2025 Findings** | [Nova](https://github.com/hflyzju/Nova) | `PaperPool` | 主动检索规划迭代循环 + K-Means++ 聚类选代表 | 40 |
| | `ai_scientist_ideator` | ***Nature* 2026.03** | [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2) | `PaperPool` | 基于历史归档与拒稿记忆的条件生成 + 多轮自我反思裁枝 | 38 |
| | `hyporefine` | **ACL 2025 Main** | [hypothesis-generation](https://github.com/ChicagoHAI/hypothesis-generation) | `PaperPool` + Obs | 文献先验归纳 + 实验失败日志 `UCB` 反例协同精炼 | 54–64 |
| **3. `TreeQDEngine`** | `moose_hierarchical` | **ICLR'25 & NeurIPS'25 Main** | [MOOSE-Chem](https://github.com/ZonglinY/MOOSE-Chem) | `PaperPool` | 演化灵感互补筛选 + 四级由粗到细层次束搜索树 | 39 |
| | `iris_mcts` | **ACL 2025 Demo** | [IRIS](https://github.com/Anikethh/IRIS-Interactive-Research-Ideation-System) | `PaperPool` | 四动作 UCT-MCTS（含 QA 检索合成）与严格反向传播 | 16 |
| | `flowpie` | *arXiv 2026.03* | [FlowPIE](https://github.com/AIforIP/FlowPIE) | `PaperPool` | 细项分缺口信息增益流反向制导新检索 + 周期精英杂交 | 29 |
| | `ideagent_qd` | *arXiv 2026.07* | [IDEAgent](https://github.com/declare-lab/IDEAgent) | `PaperPool` + Lineage | 持久谱系记忆 + MAP-Elites QD 生态位归档 + `Yield` MIS | 36 |
| **4. `CommunityEngine`** | `virsci` | **ACL 2025 Main** | [Virtual-Scientists](https://github.com/open-sciencelab/Virtual-Scientists) | `ScholarGraph` | 协同/异质学者组队 → 组内多轮研讨 → 跨组盲审定稿 | 7 |
| | `research_town` | **ICML 2025 Main** | [research-town](https://github.com/ulab-uiuc/research-town) | `ScholarGraph` | 学者-论文二部图 TextGNN 消息传递 + 4 态研讨状态机 | 6 |
| | `scimuse` | ***PNAS* 2026.11** | [SciMuse](https://github.com/artificial-scientist-lab/SciMuse) | `ConceptGraph` | 跨子领域远距桥接概念对采样 + K=32 趣味性 Elo 对战 | 15 |
| | `sciagents` | ***Adv. Materials* 2025** | [SciAgentsDiscovery](https://github.com/lamm-mit/SciAgentsDiscovery) | `ConceptGraph` | 多跳概念路径寻优 + 五角色学者蜂群接力推演 | 17 |
| **全局插件** | `use_verbalized_sampling` | **ICML 2026 Main** | [verbalize-sampling](https://github.com/CHATS-lab/verbalize-sampling) | Any | 显式分布超采样生成与 `prior_probability` 加权采样抗坍缩 | `+0–2` |

---

## 50 个原子算子乐高混搭与自定义扩展

全部方法均由 5 类标准槽位 + Tree/QD & Community 算子拼装（`ideakit operators` 查看完整清单）。支持 `|` 串行、`&` 并行（含精确预算账本增量归并）以及约 10 行代码通过 `@register_operator` 注入自定义算子：

```python
import ideakit
from ideakit import BaseOperator, IdeationState, register_operator
from ideakit.operators import (
    CardToProposalFinalizer,
    CosineDeduplicator,
    DirectProposer,
    FlatLiteratureRetriever,
    SeedToCardExpander,
)

@register_operator("vram_constraint_filter")
class VRAMConstraintFilter(BaseOperator):
    async def arun(self, state: IdeationState) -> IdeationState:
        kept = [c for c in state.cards if "cluster" not in c.experiment_outline.lower()]
        if kept:
            state.cards = kept
        return state

custom_pipeline = (
    FlatLiteratureRetriever()
    | (DirectProposer(mode="cot") & DirectProposer(mode="rag"))
    | CosineDeduplicator(threshold=0.80)
    | SeedToCardExpander()
    | VRAMConstraintFilter()
    | CardToProposalFinalizer()
)
result = ideakit.generate("Efficient test-time scaling", pipeline=custom_pipeline, include_traces=True)
```

---

## 消偏评测、`IdeationArena` 与时间锁历史回测

```python
import ideakit
from ideakit import build_backtest_config

# 1. 构建严格时间防火墙回测配置（阻断截止日后文献并屏蔽引文数泄漏）
backtest_cfg = build_backtest_config(cutoff_date="2024-06-01", protocol="liveideabench")

# 2. 对称双盲调位 Bradley-Terry Elo 竞技场
board = ideakit.arena(
    "Adaptive test-time compute allocation for reasoning LLMs",
    methods=["vanilla", "stanford_ideator", "nova", "iris_mcts", "virsci"],
    num_ideas=2,
    config=backtest_cfg,
)

# 3. 顶会全套评测（InnoEval + TreePopper + Vendi Score / MIS Yield）
report = ideakit.evaluate(proposals, topic=topic, mode="all", config=backtest_cfg)
```

---

## 服务器真机实测基准（`RTX PRO 5000 72GB` + `Qwen3.5-9B`）

完整可复现实验数据归档于 [`docs/benchmarks/LIVE_BENCHMARK_REPORT.md`](docs/benchmarks/LIVE_BENCHMARK_REPORT.md) 与 [`docs/benchmarks/live_audit_report.json`](docs/benchmarks/live_audit_report.json)（由 [`scripts/run_live_release_audit.py`](scripts/run_live_release_audit.py) 在本地 `Qwen3.5-9B` + 零显存 `local_ngram` + 实时学术检索下跑出）。

- **全量矩阵核验**：全部 **19 个注册方法 / 22 组配置 100% PASS**（`stopped_by_budget=False`），累计完成 **666 次真实 LLM 推理调用**、**3,154,569 tokens** 与 **648 条可追溯思维链归档**。
- **横切高级特性**：`use_verbalized_sampling=True`（**PASS**，校验 `8` 条种子先验分布）、自定义 `@register_operator` `| &`（**PASS**）、`RuntimeModelRouting` 三角色路由 + `cutoff_date="2024-06-01"` 时间防火墙（**PASS**，实测检回 `6/6` 文献发表日均 `<= 2024-06-01` 且引文数 100% 屏蔽为 `None`）。

### 五大代表方法真实双盲 `IdeationArena` 与多维评测排行榜

| 排名 | 方法 | Bradley-Terry Elo | 胜-平-负 | 胜率 | InnoEval 综合 | 新颖度 | 可执行就绪度 | Vendi Score | Yield (MIS) |
| ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `virsci` | **1156.64** | 5-3-0 | 81.2% | **8.04** | **8.75** | 6.75 | 1.8390 | 2/2 |
| 2 | `iris_mcts` | **1028.93** | 2-5-1 | 56.2% | 7.38 | 8.25 | 4.50 | 1.5415 | 2/2 |
| 3 | `stanford_ideator` | **999.08** | 2-4-2 | 50.0% | 7.53 | 7.75 | **7.50** | 1.9077 | 2/2 |
| 4 | `nova` | **939.12** | 2-2-4 | 37.5% | 7.70 | 8.00 | 6.50 | 1.9100 | 2/2 |
| 5 | `vanilla` | **876.22** | 1-2-5 | 25.0% | 7.61 | 8.00 | 3.75 | 1.9847 | 2/2 |

### 高并发 `vLLM` 吞吐与稳定性压测（`MAX_NUM_SEQS=32`）

- **24 路并发结构化推理**：总耗时 **73.19s**，生成吞吐达 **1,204.34 completion tok/s**（总吞吐 **1,393.40 tok/s**），P50 延迟 **68.15s**、P95 延迟 **73.11s**。
- **4 主题并行构思任务**：总耗时 **226.68s** 稳定完成。
- **零泄漏零故障**：`0` 未捕获异常、`0` `ResourceWarning` 连接泄漏，峰值显存稳定在 **63,338 / 73,415 MiB**（全程安全预留 `9,493 MiB` 余量）。

---

## 全套 CLI 命令一览

```bash
ideakit info                                      # 查看版本、已注册方法数 (19) 与算子数 (50)
ideakit methods                                   # 表格列出全部 19 个注册开源方法
ideakit operators                                 # 表格列出全部 50 个原子算子与槽位分类
ideakit validate-config -c <yaml>                 # 校验 YAML 配置契约
ideakit check-endpoint -c <yaml>                  # 异步探测 LLM 与 Embedding 端点连通性
ideakit run -t "..." -m stanford_ideator -n 4 -c <yaml> --save-traces -o run.json
ideakit eval -i run.json -c <yaml> --mode all -o eval.json
ideakit arena -t "..." --methods vanilla,stanford_ideator,nova,iris_mcts,virsci -c <yaml> -o arena.json
```

---

## 致谢（23 个上游开源项目与评测基座）

IdeaKit 向以下 23 个卓越开源学术项目致敬（完整文献收录页直达链接与源码映射表见 [`docs/ideation_survey_dashboard.html`](docs/ideation_survey_dashboard.html) 与 [`docs/implementation_plan.md`](docs/implementation_plan.md)）：

- **科研构思算法 (17)**：`NoviScl/AI-Researcher`、`DAMO-NLP-SG/CoI-Agent`、`microsoft/ResearchStudio`、`cheerss/SciPIP`、`JinheonBaek/ResearchAgent`、`EagleW/CLBD` (SciMON)、`hflyzju/Nova`、`SakanaAI/AI-Scientist-v2`、`ChicagoHAI/hypothesis-generation` (HypoRefine)、`ZonglinY/MOOSE-Chem` & `MOOSE-Chem2`、`Anikethh/IRIS-Interactive-Research-Ideation-System`、`AIforIP/FlowPIE`、`declare-lab/IDEAgent`、`open-sciencelab/Virtual-Scientists` (VirSci)、`ulab-uiuc/research-town`、`artificial-scientist-lab/SciMuse`、`lamm-mit/SciAgentsDiscovery`。
- **采样与评测基准 (6)**：`CHATS-lab/verbalize-sampling`、**InnoEval** (ICML'26)、**TreeReview** (EMNLP'25)、**POPPER** (ICML'25)、**IdeaBench** / **LiveIdeaBench**、**Vendi Score**。

---

## 许可证与引用

本项目基于 [Apache License 2.0](LICENSE) 开源。

```bibtex
@software{ideakit2026,
  title  = {IdeaKit: Unified Training-Free Research Idea Generation and Evaluation Toolkit},
  author = {IdeaKit Contributors},
  year   = {2026},
  url    = {https://github.com/Laip11/IdeaKit},
  note   = {Version 1.0.0}
}
```
