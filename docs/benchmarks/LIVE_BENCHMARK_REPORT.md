# IdeaKit v1.0.0 Live GPU Audit & Benchmark Report

- **Generated At (UTC)**: `2026-12-07T18:39:56.833200+00:00`
- **Model Endpoint**: `Qwen3.5-9B` @ `http://127.0.0.1:9015/v1` (Embedding: `local_ngram` zero-VRAM)
- **Benchmark Topic**: `Adaptive test-time compute allocation for reasoning LLMs`
- **GPU Hardware**: GPU 0 NVIDIA RTX PRO 5000 72GB Blackwell (73415 MiB)

---

## 1. Full 19-Method (22-Run) Live Matrix Verification

| Case / Method | Engine | Venue | Status | Time (s) | LLM Calls | Total Tokens | Thinking Traces | Proposals | Budget Stop |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `vanilla (zero_shot)` | `PipelineEngine` | Baseline | **PASS** | 329.58 | 6 | 30,626 | 6 | 2 | `False` |
| `vanilla (cot)` | `PipelineEngine` | Baseline | **PASS** | 229.86 | 5 | 25,076 | 5 | 2 | `False` |
| `vanilla (rag)` | `PipelineEngine` | Baseline | **PASS** | 263.17 | 5 | 26,511 | 5 | 2 | `False` |
| `bon_rag` | `PipelineEngine` | Compute-Matched Baseline | **PASS** | 961.74 | 42 | 192,078 | 40 | 2 | `False` |
| `stanford_ideator` | `PipelineEngine` | ICLR 2025 Main | **PASS** | 1417.71 | 54 | 212,655 | 54 | 2 | `False` |
| `chain_of_ideas` | `PipelineEngine` | EMNLP 2025 Findings | **PASS** | 712.28 | 26 | 115,725 | 26 | 2 | `False` |
| `ideaspark` | `PipelineEngine` | arXiv 2026.07 | **PASS** | 1556.59 | 51 | 257,953 | 50 | 2 | `False` |
| `scipip` | `PipelineEngine` | arXiv 2024.10 | **PASS** | 1143.76 | 45 | 203,376 | 44 | 2 | `False` |
| `research_agent` | `LoopEngine` | NAACL 2025 Main | **PASS** | 787.95 | 19 | 75,128 | 19 | 2 | `False` |
| `scimon` | `LoopEngine` | ACL 2024 Main | **PASS** | 1363.00 | 52 | 208,600 | 52 | 2 | `False` |
| `nova` | `LoopEngine` | ACL 2025 Findings | **PASS** | 1500.28 | 40 | 181,599 | 39 | 2 | `False` |
| `ai_scientist_ideator` | `LoopEngine` | Nature 2026.03 | **PASS** | 1350.20 | 38 | 169,545 | 37 | 2 | `False` |
| `hyporefine (auto obs)` | `LoopEngine` | ACL 2025 Main | **PASS** | 1790.05 | 64 | 401,187 | 56 | 2 | `False` |
| `hyporefine (explicit logs)` | `LoopEngine` | ACL 2025 Main | **PASS** | 1475.33 | 54 | 308,724 | 52 | 2 | `False` |
| `moose_hierarchical` | `TreeQDEngine` | ICLR'25 & NeurIPS'25 Main | **PASS** | 1209.74 | 39 | 187,135 | 38 | 2 | `False` |
| `iris_mcts` | `TreeQDEngine` | ACL 2025 Demo | **PASS** | 1014.82 | 16 | 73,951 | 16 | 2 | `False` |
| `flowpie` | `TreeQDEngine` | arXiv 2026.03 | **PASS** | 1657.51 | 29 | 125,575 | 28 | 2 | `False` |
| `ideagent_qd` | `TreeQDEngine` | arXiv 2026.07 | **PASS** | 1381.50 | 36 | 172,966 | 36 | 2 | `False` |
| `virsci` | `CommunityEngine` | ACL 2025 Main | **PASS** | 388.53 | 7 | 33,944 | 7 | 2 | `False` |
| `research_town` | `CommunityEngine` | ICML 2025 Main | **PASS** | 433.43 | 6 | 25,152 | 6 | 2 | `False` |
| `scimuse` | `CommunityEngine` | PNAS 2026.11 | **PASS** | 914.52 | 15 | 57,569 | 15 | 2 | `False` |
| `sciagents` | `CommunityEngine` | Adv. Materials 2025 | **PASS** | 429.28 | 17 | 69,494 | 17 | 2 | `False` |

**Summary**: **22/22** runs passed (`100%` of all 19 registered methods), accumulating **666** real LLM calls, **3,154,569** total tokens, and **648** archived `<think>`/`reasoning` traces.

---

## 2. Cross-Cutting Plugins & Temporal Firewall Live Verification

| Feature Verified | Status | Evidence |
| :--- | :---: | :--- |
| `use_verbalized_sampling=True` (ICML'26) | **PASS** | `8` seeds with priors `[0.12, 0.13, 0.11, 0.15, 0.12]`, `2` proposals |
| Custom `@register_operator` (`\|` & `&`) | **PASS** | `2` proposals in `205.47s` (`6` calls) |
| `RuntimeModelRouting` + `cutoff_date=2024-06-01` | **PASS** | `6` live papers retrieved, `all_within_cutoff=True`, `all_citations_masked=True` |

---

## 3. Five-Method Representative Double-Blind `IdeationArena` & Multi-Metric Benchmark

| Rank | Method | Bradley-Terry Elo | W-D-L | Win Rate | InnoEval Overall | Novelty | Execution Readiness | Vendi Score | Yield (MIS) |
| ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `virsci` | **1156.64** | 5-3-0 | 81.2% | 8.04 | 8.75 | 6.75 | 1.8390 | 2/2 |
| 2 | `iris_mcts` | **1028.93** | 2-5-1 | 56.2% | 7.38 | 8.25 | 4.50 | 1.5415 | 2/2 |
| 3 | `stanford_ideator` | **999.08** | 2-4-2 | 50.0% | 7.53 | 7.75 | 7.50 | 1.9077 | 2/2 |
| 4 | `nova` | **939.12** | 2-2-4 | 37.5% | 7.70 | 8.00 | 6.50 | 1.9100 | 2/2 |
| 5 | `vanilla` | **876.22** | 1-2-5 | 25.0% | 7.61 | 8.00 | 3.75 | 1.9847 | 2/2 |

*(Arena duration: `285.32s`, Eval duration: `655.76s`)*

---

## 4. High-Concurrency Live `vLLM` Stress & Resource Stability Benchmark

- **Concurrent Structured Requests**: `24` parallel calls completed in **73.19s**
- **Generation Throughput**: **1204.34 completion tok/s** (**1393.4 total tok/s**)
- **Per-Request Latency**: P50 = **68.15s**, P95 = **73.11s**
- **Parallel Multi-Topic Ideation Runs**: `4` concurrent runs finished in **226.68s**
- **Reliability**: `0` uncaught errors, `0` `ResourceWarning` leaks
- **Peak Observed GPU 0 VRAM**: `63338 / 73415 MiB` (`9493 MiB` free headroom)
