<div align="center">

# IdeaKit

**Unified Training-Free, Open-Source AI/CS Research Idea Generation & Evaluation Toolkit**

**English** | [简体中文](README_zh.md)

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Paradigm](https://img.shields.io/badge/Training--Free-Inference--Native-purple.svg)](#why-ideakit)
[![Methods](https://img.shields.io/badge/Registered_Methods-19-orange.svg)](#19-method-panorama)
[![Operators](https://img.shields.io/badge/Atomic_Operators-50-teal.svg)](#50-atomic-operators--custom-lego-composition)
[![CI](https://img.shields.io/badge/CI-Ruff_%2B_Pytest_%2B_PEP_561-brightgreen.svg)](.github/workflows/ci.yml)

</div>

---

**IdeaKit** (`ideakit`) unifies **17 verified open-source AI/CS research ideation algorithms**, **2 compute-matched baselines**, **1 global anti-collapse plugin (ICML 2026 Verbalized Sampling)**, and **4 top-venue evaluation & benchmarking protocols** inside one lightweight, extensible, **100% training-free** Python package.

Every method, operator, and reviewer runs directly against either **local `vLLM` servers** (including a **zero-VRAM `local_ngram`** embedding mode for single-GPU setups) or **any OpenAI-compatible Cloud API** (OpenAI, DeepSeek, Claude, DashScope, SiliconFlow, OpenRouter)—with **zero Java GROBID, Neo4j, Docker, or multi-100GB offline graph database dependencies**.

---

## Why IdeaKit?

| Dimension | Legacy Per-Paper Research Scripts | IdeaKit `v1.0.0` |
| :--- | :--- | :--- |
| **Deployment & Infra** | Often requires Java GROBID, Neo4j, 100GB+ MAG/S2 dumps, or custom LoRA/SFT checkpoints | **Pure `pip install`**: in-memory `PaperPool`, `CitationChain`, `ConceptGraph`, `ScholarGraph` + WAL `SQLiteCache` |
| **Model Backends** | Hardcoded OpenAI calls or fragile custom prompts | Unified `AsyncLLMGateway`: local `vLLM`, Cloud APIs, `default/cheap/critic` role routing, `<think>` extraction, deterministic JSON + LaTeX self-healing |
| **Method Compatibility** | Non-interoperable scripts & incompatible JSON dicts | Shared 3-tier Pydantic schemas (`IdeaSeed` → `IdeaCard` → `CSResearchProposal`) with 50 composable `@register_operator` building blocks |
| **Fair Evaluation** | Verbose Markdown / style bias corrupts LLM judges | `CanonicalCardNormalizer` + `InnoEval` + `TreePopper` + symmetric position-swapped `IdeationArena` (BT-Elo) + `Vendi / Yield` |
| **Historical Backtesting** | Future citations & post-cutoff arXiv updates leak ground truth | Strict 4-rule `cutoff_date` temporal firewall across OpenAlex, Semantic Scholar, arXiv, Ar5iv, and GitHub |

---

## Unified Four-Layer Architecture

```text
User Input (Topic / Optional Seed Papers / Empirical Logs + vLLM URL or Cloud API Key)
   │
   ▼
[Layer 1: Unified Backends]         ideakit.backends
   ├── AsyncLLMGateway              High-concurrency vLLM / Cloud API / Role Routing / <think> Trace Archive / Self-Healing JSON
   ├── UnifiedEmbeddingClient       /v1/embeddings (bge-m3 / Cloud) + Zero-VRAM local_ngram + Pure-NumPy Vendi / Yield / K-Means++
   └── UnifiedLiteratureClient      OpenAlex + Semantic Scholar + arXiv/Ar5iv + GitHub + WAL SQLiteCache + 4-Rule cutoff_date Firewall
   │
   ▼
[Layer 2: Knowledge Structures]     ideakit.core.knowledge (100% In-Memory On-Demand)
   ├── PaperPool                    Flat paper & empirical observation pool
   ├── CitationChain                Bidirectional predecessor → anchor → extrapolated evolution chain
   ├── ConceptGraph                 Cross-paper entity co-occurrence & bridging concept-pair graph
   └── ScholarGraph                 Dynamic researcher profiles & author-paper bipartite community graph
   │
   ▼
[Layer 3: Operators × Engines]      ideakit.operators & ideakit.core.engines
   ├── 50 Atomic Operators          Grounding | Proposer | Critique | Evolution | Selector | Tree/QD | Community
   └── 4 Execution Engines          PipelineEngine | LoopEngine | TreeQDEngine | CommunityEngine
   │
   ▼
[Layer 4: Progressive Schema & Eval] ideakit.core.schema & ideakit.eval
   ├── 3-Tier Proposal Schemas      IdeaSeed (~150 tok) → IdeaCard (anonymous 5-field) → CSResearchProposal (executable blueprint)
   └── Debiased Evaluation Suite    CanonicalCardNormalizer + InnoEval (ICML'26) + TreePopper + IdeationArena (BT-Elo) + Vendi/Yield
```

---

## 60-Second Quickstart

### Installation

```bash
git clone https://github.com/Laip11/IdeaKit.git
cd IdeaKit
pip install -e ".[dev]"
pytest -v
```

> **Note for GPU servers running `vLLM`**: IdeaKit ships lightweight pure-Python + NumPy runtime dependencies only and preserves existing `vllm`, `torch`, and `triton` pins.

### Option A1: Local `vLLM` (Single-GPU Zero-VRAM Embedding Mode via `local_ngram`)

Serve your reasoning or instruction model on a single GPU port (`--reasoning-parser qwen3` or `--reasoning-parser deepseek_r1`), and use `provider="local_ngram"` for zero-VRAM deterministic vectorization:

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

### Option A2: Local Dual-Port `vLLM` (`Qwen3-32B` + Dedicated `BAAI/bge-m3` Embeddings)

Use [`configs/vllm_local.yaml`](configs/vllm_local.yaml) directly when running both an LLM server (`:8000`) and a dedicated embedding server (`:8001`):

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8000
CUDA_VISIBLE_DEVICES=2   vllm serve BAAI/bge-m3 --task embed --port 8001
ideakit check-endpoint -c configs/vllm_local.yaml
ideakit run -t "Adaptive test-time compute allocation" -m nova -n 4 -c configs/vllm_local.yaml --save-traces -o nova_run.json
```

### Option B: Cloud / Aggregator API Keys (OpenAI / DeepSeek / Claude / DashScope / SiliconFlow)

Use [`configs/cloud_api.example.yaml`](configs/cloud_api.example.yaml) with `${ENV_VAR}` placeholders so secrets never touch disk or git:

```bash
export DEEPSEEK_API_KEY="sk-..."
export SILICONFLOW_API_KEY="sk-..."
ideakit check-endpoint -c configs/cloud_api.example.yaml
ideakit run -t "Uncertainty-calibrated speculative decoding" -m virsci -n 2 -c configs/cloud_api.example.yaml -o virsci.json
```

Or run the bundled self-check examples right now (add `--mock` for zero-network offline execution):

```bash
python examples/01_quickstart_vllm_and_api.py --mock
python examples/02_custom_operator_composition.py --mock
python examples/03_multi_method_arena_and_eval.py --mock
```

---

## 19-Method Panorama

All **19 built-in methods** (+ global `use_verbalized_sampling=True` plugin) preserve each paper's core control flow while outputting unified `CSResearchProposal` objects:

| Engine | Method ID (`method=`) | Venue | Verified Upstream Repo | Knowledge Structure | Key Mechanism & Best Use Case | Live Audit Calls (`n=2`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Baselines** | `vanilla` | Baseline | Built-in | `PaperPool` | `mode="zero_shot" \| "cot" \| "rag"`; fast reference baseline | 5–6 |
| | `bon_rag` | Compute Baseline | Built-in | `PaperPool` | Overgenerate RAG seeds → 0.80 cosine dedup → Swiss ranker | 42 |
| **1. `PipelineEngine`** | `stanford_ideator` | **ICLR 2025 Main** | [AI-Researcher](https://github.com/NoviScl/AI-Researcher) | `PaperPool` | Query rewrite → shuffled batch overgen → 0.80 dedup → 5-round Swiss tournament | 54 |
| | `chain_of_ideas` | **EMNLP 2025 Findings** | [CoI-Agent](https://github.com/DAMO-NLP-SG/CoI-Agent) | `CitationChain` | Chronological anchor chains → trend extrapolation → experiment protocol review | 26 |
| | `ideaspark` | *arXiv 2026.07* | [ResearchStudio](https://github.com/microsoft/ResearchStudio) | `PaperPool` | 15 ML innovation patterns + fatal flaw audit + `ProtectedCoreRefiner` | 51 |
| | `scipip` | *arXiv 2024.10* | [SciPIP](https://github.com/cheerss/SciPIP) | `ConceptGraph` | Dual-path lit-grounded + paper-blind brainstorm + collision check | 45 |
| **2. `LoopEngine`** | `research_agent` | **NAACL 2025 Main** | [ResearchAgent](https://github.com/JinheonBaek/ResearchAgent) | `ConceptGraph` | Entity co-occurrence graph + Problem-Method-Exp + 5-criteria repair loop | 19 |
| | `scimon` | **ACL 2024 Main** | [CLBD](https://github.com/EagleW/CLBD) | `ConceptGraph` | Secondary prior-art retrieval + differential novelty mutation loop | 52 |
| | `nova` | **ACL 2025 Findings** | [Nova](https://github.com/hflyzju/Nova) | `PaperPool` | Plan-then-retrieval active search loop + K-Means++ cluster representatives | 40 |
| | `ai_scientist_ideator` | ***Nature* 2026.03** | [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2) | `PaperPool` | History-conditioned generation + multi-round self-reflection pruning archive | 38 |
| | `hyporefine` | **ACL 2025 Main** | [hypothesis-generation](https://github.com/ChicagoHAI/hypothesis-generation) | `PaperPool` + Obs | Theory prior + `EmpiricalObservation` failure-log UCB counterexample refinement | 54–64 |
| **3. `TreeQDEngine`** | `moose_hierarchical` | **ICLR'25 & NeurIPS'25 Main** | [MOOSE-Chem](https://github.com/ZonglinY/MOOSE-Chem) | `PaperPool` | Complementary inspiration screening + 4-level coarse-to-fine beam search | 39 |
| | `iris_mcts` | **ACL 2025 Demo** | [IRIS](https://github.com/Anikethh/IRIS-Interactive-Research-Ideation-System) | `PaperPool` | 4-action UCT-MCTS (`retrieve_qa_synthesis`, etc.) + strict backprop conservation | 16 |
| | `flowpie` | *arXiv 2026.03* | [FlowPIE](https://github.com/AIforIP/FlowPIE) | `PaperPool` | Sub-score deficit info-gain flow reverse queries + periodic frontier crossover | 29 |
| | `ideagent_qd` | *arXiv 2026.07* | [IDEAgent](https://github.com/declare-lab/IDEAgent) | `PaperPool` + Lineage | Persistent lineage tracking + MAP-Elites QD niche archive + MIS `Yield` | 36 |
| **4. `CommunityEngine`** | `virsci` | **ACL 2025 Main** | [Virtual-Scientists](https://github.com/open-sciencelab/Virtual-Scientists) | `ScholarGraph` | Coauthor + distant scholar team assembly → intra-discussion → inter-review | 7 |
| | `research_town` | **ICML 2025 Main** | [research-town](https://github.com/ulab-uiuc/research-town) | `ScholarGraph` | Bipartite TextGNN aggregation + `Brainstorm→Discuss→Review→Rebuttal` FSM | 6 |
| | `scimuse` | ***PNAS* 2026.11** | [SciMuse](https://github.com/artificial-scientist-lab/SciMuse) | `ConceptGraph` | Cross-cluster bridging concept-pair mining + K=32 logistic Elo ranking | 15 |
| | `sciagents` | ***Adv. Materials* 2025** | [SciAgentsDiscovery](https://github.com/lamm-mit/SciAgentsDiscovery) | `ConceptGraph` | Multi-hop concept path sampling + 5-role `Ontologist→Scientists→Critic→Planner` | 17 |
| **Global Plugin** | `use_verbalized_sampling` | **ICML 2026 Main** | [verbalize-sampling](https://github.com/CHATS-lab/verbalize-sampling) | Any | Oversamples diverse long-tail candidates with normalized `prior_probability` | `+0–2` calls |

---

## 50 Atomic Operators & Custom Lego Composition

Every method decomposes cleanly into 5 architectural slots + Tree/QD & Community operators (`ideakit operators` lists all 50). Compose them using `|` (sequential pipeline) and `&` (parallel delta-ledger merge), or inject custom domain checks in ~10 lines:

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

## Debiased Evaluation, Double-Blind Arena & Historical Backtesting

```python
import ideakit
from ideakit import build_backtest_config

# 1. Enforce strict pre-cutoff literature retrieval (blocks post-cutoff papers & masks citation counts)
backtest_cfg = build_backtest_config(cutoff_date="2024-06-01", protocol="liveideabench")

# 2. Symmetric position-swapped double-blind Bradley-Terry Elo Arena across methods
board = ideakit.arena(
    "Adaptive test-time compute allocation for reasoning LLMs",
    methods=["vanilla", "stanford_ideator", "nova", "iris_mcts", "virsci"],
    num_ideas=2,
    config=backtest_cfg,
)

# 3. Full InnoEval + TreePopper + Set Vendi/Yield evaluation
report = ideakit.evaluate(proposals, topic=topic, mode="all", config=backtest_cfg)
```

---

## Live GPU Benchmarks (`RTX PRO 5000 72GB` + `Qwen3.5-9B`)

Full reproducible audit logs are archived in [`docs/benchmarks/LIVE_BENCHMARK_REPORT.md`](docs/benchmarks/LIVE_BENCHMARK_REPORT.md) and [`docs/benchmarks/live_audit_report.json`](docs/benchmarks/live_audit_report.json) (executed via [`scripts/run_live_release_audit.py`](scripts/run_live_release_audit.py) with local `Qwen3.5-9B` + zero-VRAM `local_ngram` + live academic search).

- **Full Matrix Verification**: **22/22 runs (100% of all 19 methods)** passed end-to-end with `stopped_by_budget=False`, totaling **666 real LLM calls**, **3,154,569 tokens**, and **648 archived reasoning traces**.
- **Cross-Cutting Plugins**: `use_verbalized_sampling=True` (**PASS**, 8 seeds with calibrated priors), Custom `@register_operator` `| &` (**PASS**), and `RuntimeModelRouting` + `cutoff_date="2024-06-01"` temporal firewall (**PASS**, `6/6` live papers verified `<= 2024-06-01` with `citation_count=None`).

### 5-Method Representative Double-Blind `IdeationArena` + Multi-Metric Evaluation

| Rank | Method | Bradley-Terry Elo | W-D-L | Win Rate | InnoEval Overall | Novelty | Execution Readiness | Vendi Score | Yield (MIS) |
| ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `virsci` | **1156.64** | 5-3-0 | 81.2% | **8.04** | **8.75** | 6.75 | 1.8390 | 2/2 |
| 2 | `iris_mcts` | **1028.93** | 2-5-1 | 56.2% | 7.38 | 8.25 | 4.50 | 1.5415 | 2/2 |
| 3 | `stanford_ideator` | **999.08** | 2-4-2 | 50.0% | 7.53 | 7.75 | **7.50** | 1.9077 | 2/2 |
| 4 | `nova` | **939.12** | 2-2-4 | 37.5% | 7.70 | 8.00 | 6.50 | 1.9100 | 2/2 |
| 5 | `vanilla` | **876.22** | 1-2-5 | 25.0% | 7.61 | 8.00 | 3.75 | 1.9847 | 2/2 |

### High-Concurrency `vLLM` Stress & Resource Stability (`MAX_NUM_SEQS=32`)

- **24 Concurrent Structured Calls**: Completed in **73.19s** (**1,204.34 completion tok/s** / **1,393.40 total tok/s**; P50 = **68.15s**, P95 = **73.11s**).
- **4 Concurrent Multi-Topic Runs**: Completed in **226.68s** cleanly.
- **Zero-Leak Guarantee**: `0` uncaught exceptions, `0` `ResourceWarning` leaks, GPU peak VRAM **63,338 / 73,415 MiB** (`9,493 MiB` free headroom preserved).

---

## Full CLI Reference

```bash
ideakit info                                      # Version, method count (19), operator count (50)
ideakit methods                                   # Table of all 19 registered open-source methods
ideakit operators                                 # Table of all 50 atomic operators & slot categories
ideakit validate-config -c <yaml>                 # Validate YAML routing, literature & budget contract
ideakit check-endpoint -c <yaml>                  # Async probe of all LLM roles & embedding endpoints
ideakit run -t "..." -m stanford_ideator -n 4 -c <yaml> --save-traces -o run.json
ideakit eval -i run.json -c <yaml> --mode all -o eval.json
ideakit arena -t "..." --methods vanilla,stanford_ideator,nova,iris_mcts,virsci -c <yaml> -o arena.json
```

---

## Credits & Upstream Open-Source Repositories

IdeaKit stands on the shoulders of **23 open-source research codebases** (full paper links & code mappings in [`docs/ideation_survey_dashboard.html`](docs/ideation_survey_dashboard.html) and [`docs/implementation_plan.md`](docs/implementation_plan.md)):

- **Ideation Systems (17)**: `NoviScl/AI-Researcher`, `DAMO-NLP-SG/CoI-Agent`, `microsoft/ResearchStudio`, `cheerss/SciPIP`, `JinheonBaek/ResearchAgent`, `EagleW/CLBD` (SciMON), `hflyzju/Nova`, `SakanaAI/AI-Scientist-v2`, `ChicagoHAI/hypothesis-generation` (HypoRefine), `ZonglinY/MOOSE-Chem` & `MOOSE-Chem2`, `Anikethh/IRIS-Interactive-Research-Ideation-System`, `AIforIP/FlowPIE`, `declare-lab/IDEAgent`, `open-sciencelab/Virtual-Scientists` (VirSci), `ulab-uiuc/research-town`, `artificial-scientist-lab/SciMuse`, `lamm-mit/SciAgentsDiscovery`.
- **Sampling & Evaluation Frameworks (6)**: `CHATS-lab/verbalize-sampling`, **InnoEval** (ICML'26), **TreeReview** (EMNLP'25), **POPPER** (ICML'25), **IdeaBench** / **LiveIdeaBench**, **Vendi Score**.

---

## Citation & License

Licensed under the [Apache License 2.0](LICENSE).

```bibtex
@software{ideakit2026,
  title  = {IdeaKit: Unified Training-Free Research Idea Generation and Evaluation Toolkit},
  author = {IdeaKit Contributors},
  year   = {2026},
  url    = {https://github.com/Laip11/IdeaKit},
  note   = {Version 1.0.0}
}
```
