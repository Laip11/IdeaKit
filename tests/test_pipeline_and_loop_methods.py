"""Offline mechanism-level unit tests for Milestone 2 operators and 11 Pipeline/Loop methods."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

import ideakit
from ideakit import (
    BaseOperator,
    CSResearchProposal,
    EndpointConfig,
    IdeaCard,
    IdeaKitConfig,
    IdeationState,
    LiteratureConfig,
    PaperRecord,
    RuntimeModelRouting,
    RuntimeResources,
    register_operator,
)
from ideakit.backends import (
    AsyncLLMGateway,
    SQLiteCache,
    UnifiedEmbeddingClient,
    UnifiedLiteratureClient,
    greedy_cosine_deduplicate,
)
from ideakit.cli import app
from ideakit.operators import (
    ML_IDEATION_PATTERNS,
    ClusterRepresentativeSelector,
    CosineDeduplicator,
    CounterexampleEvaluatorUCB,
    NearestPriorArtCollisionChecker,
    NoveltyDifferentialMutator,
    ProtectedCoreRefiner,
    SwissTournamentRanker,
)
from ideakit.operators.proposer_ops import DirectProposer

EXPECTED_11_METHODS = {
    "vanilla",
    "bon_rag",
    "stanford_ideator",
    "chain_of_ideas",
    "ideaspark",
    "scipip",
    "research_agent",
    "scimon",
    "nova",
    "ai_scientist_ideator",
    "hyporefine",
}


# ---------------------------------------------------------------------------
# Offline deterministic Mock RuntimeResources
# ---------------------------------------------------------------------------


def _make_chat_resp(payload: dict[str, Any]) -> SimpleNamespace:
    msg = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False), reasoning_content=None)
    usage = SimpleNamespace(prompt_tokens=20, completion_tokens=30)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class SchemaAwareFakeOpenAI:
    """Deterministic schema-driven Mock OpenAI client covering every Milestone 2 operator."""

    def __init__(
        self,
        *,
        always_pick_a: bool = False,
        force_collision_once: bool = False,
        low_five_criteria_once: bool = False,
        corrupt_protected_core: bool = False,
        discard_second_card: bool = False,
    ) -> None:
        self.always_pick_a = always_pick_a
        self.force_collision_once = force_collision_once
        self.low_five_criteria_once = low_five_criteria_once
        self.corrupt_protected_core = corrupt_protected_core
        self.discard_second_card = discard_second_card
        self.prompts: list[str] = []
        self._call_idx = 0
        self._collision_triggered = False
        self._five_criteria_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> SimpleNamespace:
        self._call_idx += 1
        messages = kwargs.get("messages", [])
        msg_text = "\n".join(str(m.get("content", "")) for m in messages)
        prompt = (
            msg_text
            + "\n"
            + json.dumps(kwargs.get("response_format") or {}, ensure_ascii=False)
            + "\n"
            + json.dumps(kwargs.get("extra_body") or {}, ensure_ascii=False)
        )
        self.prompts.append(msg_text)

        # Route deterministically based on injected JSON Schema properties / keywords
        if '"queries"' in prompt:
            idx = self._call_idx
            return _make_chat_resp(
                {
                    "queries": [
                        f"speculative kv cache compression query {idx}a",
                        f"attention sink quantization query {idx}b",
                        f"sparse token eviction query {idx}c",
                    ]
                }
            )

        if '"problem_shift"' in prompt:
            return _make_chat_resp(
                {
                    "problem_shift": "Moved from static token dropping to dynamic KV compression.",
                    "method_delta": "Added query-aware block sketching.",
                    "remaining_bottleneck": "Draft-target distribution mismatch on long reasoning traces.",
                    "extrapolated_future_direction": "Joint calibrated KV sketching + speculative verification.",
                }
            )

        if '"observations"' in prompt and '"input_context"' in prompt:
            return _make_chat_resp(
                {
                    "observations": [
                        {
                            "input_context": "32k context math reasoning",
                            "observed_behavior": "Attention sinks lose accuracy when evicted below 4% budget.",
                            "metric_or_error": "Pass@1 drops 12%",
                        },
                        {
                            "input_context": "Batch size 32 serving",
                            "observed_behavior": "Unaligned sparse kernels increase latency.",
                            "metric_or_error": "+18% latency",
                        },
                    ]
                }
            )

        if '"selected_pattern_ids"' in prompt:
            return _make_chat_resp(
                {
                    "selected_pattern_ids": [
                        "lossy_state_kv_compression",
                        "test_time_dynamic_compute",
                        "metric_distortion_recal",
                    ],
                    "diagnosed_bottleneck": "Memory bandwidth bottleneck on long reasoning KV cache.",
                }
            )

        if '"refined_seeds"' in prompt and '"new_seeds"' in prompt:
            idx = self._call_idx
            return _make_chat_resp(
                {
                    "refined_seeds": [],
                    "new_seeds": [
                        {
                            "title": f"Adaptive Sketching Seed {idx}-1",
                            "bottleneck": "Fixed compression ratio hurts hard reasoning steps",
                            "core_insight": f"Entropy-triggered KV sketching mechanism #{idx}-1",
                        },
                        {
                            "title": f"Residual Error Feedback Seed {idx}-2",
                            "bottleneck": "Quantization drift over 16k tokens",
                            "core_insight": f"Low-rank residual error compensation #{idx}-2",
                        },
                    ],
                }
            )

        if '"seeds"' in prompt and '"bottleneck"' in prompt:
            idx = self._call_idx
            return _make_chat_resp(
                {
                    "seeds": [
                        {
                            "title": f"Orthogonal KV Sketching #{idx}A",
                            "bottleneck": "KV memory grows linearly with reasoning chain length",
                            "core_insight": f"Project evicted KV blocks onto orthogonal Walsh-Hadamard bases #{idx}A",
                            "inspiration_paper_ids": ["P1"],
                            "prior_probability": 0.45,
                        },
                        {
                            "title": f"Dual-Rate Speculative Eviction #{idx}B",
                            "bottleneck": "Draft model sees stale KV states after pruning",
                            "core_insight": f"Synchronize draft and verifier eviction masks via dual-rate entropy #{idx}B",
                            "inspiration_paper_ids": ["P2"],
                            "prior_probability": 0.35,
                        },
                        {
                            "title": f"Spectral Sink Preservation #{idx}C",
                            "bottleneck": "Tail attention sinks drift during multi-turn CoT",
                            "core_insight": f"Maintain spectral invariant anchors for sink tokens #{idx}C",
                            "inspiration_paper_ids": ["P1"],
                            "prior_probability": 0.20,
                        },
                    ]
                }
            )

        if '"cards"' in prompt and '"core_method"' in prompt and '"research_question"' in prompt:
            idx = self._call_idx
            return _make_chat_resp(
                {
                    "cards": [
                        {
                            "title": f"Invariant KV Core #{idx}A",
                            "research_question": "How to bound KV approximation error during long reasoning?",
                            "motivation_and_gap": "Existing heuristic eviction lacks worst-case drift bounds.",
                            "core_method": f"Certified spectral sketching for KV blocks #{idx}A",
                            "experiment_outline": "Evaluate on AIME24 and LongBench against H2O and SnapKV.",
                            "protected_novel_core": f"Certified spectral sketching invariant #{idx}A",
                            "inspiration_paper_ids": ["P1"],
                            "prior_probability": 0.6,
                        },
                        {
                            "title": f"Adaptive Draft Masking #{idx}B",
                            "research_question": "Can draft models predict verifier KV importance?",
                            "motivation_and_gap": "Decoupled draft/target KV pruning causes acceptance rate drop.",
                            "core_method": f"Joint cross-attention mask distillation #{idx}B",
                            "experiment_outline": "Measure tokens/sec and accuracy on Qwen3-32B.",
                            "protected_novel_core": f"Joint cross-attention mask distillation #{idx}B",
                            "inspiration_paper_ids": ["P2"],
                            "prior_probability": 0.4,
                        },
                    ]
                }
            )

        if '"is_collision"' in prompt and '"novelty_score"' in prompt:
            if self.force_collision_once and not self._collision_triggered:
                self._collision_triggered = True
                return _make_chat_resp(
                    {
                        "novelty_score": 3.5,
                        "is_collision": True,
                        "overlap_explanation": "Overlaps closely with PriorPaper1 heavy-hitter eviction.",
                    }
                )
            return _make_chat_resp(
                {
                    "novelty_score": 8.2,
                    "is_collision": False,
                    "overlap_explanation": "Clear mechanistic separation from prior art.",
                }
            )

        if '"clarity"' in prompt and '"feasibility"' in prompt:
            self._five_criteria_count += 1
            if self.low_five_criteria_once and self._five_criteria_count == 1:
                return _make_chat_resp(
                    {
                        "clarity": 3.0,
                        "relevance": 4.2,
                        "originality": 4.0,
                        "feasibility": 3.1,
                        "significance": 4.1,
                        "feedback": "Clarify memory overhead and add ablations.",
                    }
                )
            return _make_chat_resp(
                {
                    "clarity": 4.4,
                    "relevance": 4.5,
                    "originality": 4.3,
                    "feasibility": 4.2,
                    "significance": 4.4,
                    "feedback": "Solid across all five dimensions.",
                }
            )

        if '"pattern_audit_score"' in prompt:
            return _make_chat_resp(
                {
                    "pattern_audit_score": 8.0,
                    "flaw_findings": ["Check wall-clock kernel latency."],
                    "remediation": "Benchmark fused Triton kernel vs PyTorch.",
                }
            )

        if '"verdicts"' in prompt and '"obs_id"' in prompt:
            # Mark first observation explained, second unexplained to exercise SynergisticHypothesisRefiner
            return _make_chat_resp(
                {
                    "verdicts": [
                        {"obs_id": "obs_1", "explained": True},
                        {"obs_id": "obs_2", "explained": False},
                    ],
                    "notes": "Explained obs_1; obs_2 needs kernel-aware explanation.",
                }
            )

        if '"discard"' in prompt and '"reflection_note"' in prompt:
            discard_flag = self.discard_second_card and (self._call_idx % 2 == 0)
            return _make_chat_resp(
                {
                    "refined_title": "",
                    "refined_method": "Verified refined mechanism with explicit complexity bound.",
                    "refined_experiment": "Includes memory footprint + latency ablation.",
                    "reflection_note": "Checked edge cases and baseline fairness.",
                    "discard": discard_flag,
                }
            )

        if '"winner"' in prompt and '"rationale"' in prompt:
            if self.always_pick_a:
                return _make_chat_resp({"winner": "A", "rationale": "Position A bias test."})
            return _make_chat_resp(
                {"winner": "A" if self._call_idx % 2 == 1 else "B", "rationale": "Balanced verdict."}
            )

        if '"formal_method_design"' in prompt and '"mvp_pilot_experiment"' in prompt:
            return _make_chat_resp(
                {
                    "title": f"Executable Proposal #{self._call_idx}",
                    "research_question": "How to compress reasoning KV caches with bounded error?",
                    "sota_bottleneck_analysis": "Standard eviction ignores downstream reasoning dependencies.",
                    "formal_method_design": "Given KV states K,V, apply orthogonal sketch projection Phi(K).",
                    "datasets_and_metrics": ["AIME24 (Pass@1)", "LongBench (F1, tok/s)"],
                    "strong_baselines": ["H2O", "SnapKV", "PyramidKV"],
                    "ablation_matrix": ["w/o orthogonal basis", "compression ratio 2x/4x/8x"],
                    "mvp_pilot_experiment": "Run 100-problem AIME subset on single A100 comparing 4x compression.",
                    "compute_tier": "lab_2_4x48g",
                    "risk_factors_and_limitations": ["Extra projection overhead at short context lengths."],
                }
            )

        if '"research_question"' in prompt and '"core_method"' in prompt and '"experiment_outline"' in prompt:
            if '"protected_novel_core"' in prompt:
                return _make_chat_resp(
                    {
                        "title": "Refined Card Title",
                        "research_question": "Refined RQ",
                        "motivation_and_gap": "Sharpened gap statement with citations.",
                        "core_method": "Refined engineering method with fused kernel.",
                        "experiment_outline": "Refined protocol with strong baselines.",
                        "protected_novel_core": "" if self.corrupt_protected_core else "Preserved core",
                        "review_summary": "Updated card details.",
                    }
                )
            return _make_chat_resp(
                {
                    "title": f"Expanded Card #{self._call_idx}",
                    "research_question": "Can structured KV compression preserve reasoning accuracy?",
                    "motivation_and_gap": "Heuristic pruning fails on multi-hop chains.",
                    "core_method": "Spectral KV sketching with residual feedback.",
                    "experiment_outline": "Compare against SnapKV and H2O on GSM8K/AIME.",
                }
            )

        return _make_chat_resp({"status": "ok"})


def _build_mock_runtime(
    tmp_path: Path,
    *,
    fake_openai: SchemaAwareFakeOpenAI | None = None,
    use_local_ngram: bool = True,
) -> RuntimeResources:
    cfg = IdeaKitConfig(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="mock-llm", structured_mode="json_schema"),
            embedding=EndpointConfig(
                provider="local_ngram" if use_local_ngram else "vllm",
                model="local-ngram-512",
            ),
        ),
        literature=LiteratureConfig(cache_db_path=str(tmp_path / "cache.sqlite3")),
    )
    cache = SQLiteCache(tmp_path / "cache.sqlite3")
    client = fake_openai or SchemaAwareFakeOpenAI()
    llm = AsyncLLMGateway(
        routing=cfg.routing,
        cache=cache,
        clients={"default": client, "cheap": client, "critic": client},
    )
    embeddings = UnifiedEmbeddingClient(endpoint=cfg.routing.embedding, cache=cache)

    def mock_http(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.openalex.org/works" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "display_name": "Heavy-Hitter KV Cache Eviction",
                            "publication_year": 2023,
                            "publication_date": "2023-06-01",
                            "abstract_inverted_index": {"Evicting": [0], "low-attention": [1], "KV": [2], "tokens.": [3]},
                            "concepts": [{"display_name": "KV Cache"}, {"display_name": "Transformers"}],
                            "referenced_works": [],
                        },
                        {
                            "id": "https://openalex.org/W2",
                            "display_name": "SnapKV: Prompt-Aware KV Compression",
                            "publication_year": 2024,
                            "publication_date": "2024-04-15",
                            "abstract_inverted_index": {"Clustering": [0], "salient": [1], "KV": [2], "heads.": [3]},
                            "concepts": [{"display_name": "Transformers"}, {"display_name": "Speculative Decoding"}],
                            "referenced_works": ["https://openalex.org/W1"],
                        },
                    ]
                },
            )
        if "semanticscholar.org" in url:
            return httpx.Response(200, json={"data": []})
        if "export.arxiv.org" in url:
            return httpx.Response(200, text='<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>')
        return httpx.Response(404)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_http))
    literature = UnifiedLiteratureClient(config=cfg.literature, cache=cache, http_client=http_client)
    return RuntimeResources(cache=cache, llm=llm, embeddings=embeddings, literature=literature)


# ---------------------------------------------------------------------------
# 1. Registry, CLI, local_ngram & Loopback Hardening Tests
# ---------------------------------------------------------------------------


def test_registry_cli_and_local_ngram_hardening(tmp_path: Path) -> None:
    registered_names = {spec.name for spec in ideakit.list_methods()}
    assert EXPECTED_11_METHODS.issubset(registered_names)

    runner = CliRunner()
    res = runner.invoke(app, ["methods"])
    assert res.exit_code == 0
    for name in EXPECTED_11_METHODS:
        assert name in res.output


@pytest.mark.asyncio
async def test_local_ngram_embeddings_and_loopback_aclose(tmp_path: Path) -> None:
    emb_client = UnifiedEmbeddingClient(
        endpoint=EndpointConfig(provider="local_ngram", model="ngram-512"),
        cache=SQLiteCache(tmp_path / "ngram.sqlite3"),
    )
    state = IdeationState(topic="KV cache compression")
    texts = [
        "Orthogonal KV cache sketching for long reasoning",
        "Orthogonal KV cache sketching for long reasoning",  # exact duplicate
        "Reinforcement learning from verifiable math proofs",
    ]
    mat = await emb_client.aembed(texts, state=state)
    assert mat.shape == (3, 512)
    assert mat.dtype == np.float32
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-5)
    assert state.ledger.embedding_calls == 1

    kept, kept_idx = greedy_cosine_deduplicate(texts, mat, threshold=0.80)
    assert kept_idx == [0, 2]
    assert len(kept) == 2
    await emb_client.aclose()

    # Verify loopback trust_env=False and clean aclose() for both LLM and Embedding clients
    gw = AsyncLLMGateway(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="Qwen3", base_url="http://127.0.0.1:8000/v1")
        )
    )
    client = gw._get_client("default", gw.routing.default_llm)
    assert client is not None
    assert len(gw._owned_http_clients) == 1
    assert gw._owned_http_clients[0]._transport is not None
    await gw.aclose()
    assert len(gw._owned_http_clients) == 0


# ---------------------------------------------------------------------------
# 2. All 11 Methods Parametrized End-to-End Test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method_name", "kwargs"),
    [
        ("vanilla", {"mode": "zero_shot"}),
        ("vanilla", {"mode": "cot"}),
        ("vanilla", {"mode": "rag"}),
        ("bon_rag", {"overgen_factor": 2, "swiss_rounds": 2}),
        ("stanford_ideator", {"num_queries": 2, "overgen_factor": 2, "swiss_rounds": 2}),
        ("chain_of_ideas", {"anchor_k": 2, "max_chain_len": 3, "swiss_rounds": 2}),
        ("ideaspark", {"num_queries": 2, "top_k_patterns": 2, "swiss_rounds": 2}),
        ("scipip", {"swiss_rounds": 2}),
        ("research_agent", {"max_iters": 2, "swiss_rounds": 2}),
        ("scimon", {"max_iters": 2, "swiss_rounds": 2}),
        ("nova", {"max_iters": 2, "swiss_rounds": 2}),
        ("ai_scientist_ideator", {"max_iters": 2, "swiss_rounds": 2}),
        ("hyporefine", {"max_iters": 2}),
    ],
)
async def test_all_11_methods_end_to_end(
    tmp_path: Path,
    method_name: str,
    kwargs: dict[str, Any],
) -> None:
    rt = _build_mock_runtime(tmp_path)
    cfg = IdeaKitConfig(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="mock-llm"),
            embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
        )
    )
    result = await ideakit.agenerate(
        "KV-cache compression for reasoning models",
        method=method_name,
        config=cfg,
        runtime=rt,
        num_ideas=2,
        **kwargs,
    )
    assert result.method == method_name
    assert 1 <= len(result.proposals) <= 2
    assert all(isinstance(p, CSResearchProposal) for p in result.proposals)
    assert all(p.formal_method_design and p.mvp_pilot_experiment for p in result.proposals)
    assert result.budget_summary["llm_calls"] > 0
    await rt.aclose()


# ---------------------------------------------------------------------------
# 3. Mechanism-Level Invariant Assertions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cosine_dedup_and_swiss_swap_debiasing(tmp_path: Path) -> None:
    # 1. Verify 0.80 cosine deduplicator eliminates clones and records rejected_history
    rt = _build_mock_runtime(tmp_path, fake_openai=SchemaAwareFakeOpenAI(always_pick_a=True))
    state = IdeationState(topic="KV cache", num_ideas=2).bind_runtime(rt)
    state.cards = [
        IdeaCard(
            card_id="c1",
            title="Orthogonal KV Sketching",
            research_question="RQ1",
            motivation_and_gap="Gap1",
            core_method="Project evicted KV blocks onto Walsh-Hadamard bases.",
            experiment_outline="Exp1",
        ),
        IdeaCard(
            card_id="c2_clone",
            title="Orthogonal KV Sketching",
            research_question="RQ1",
            motivation_and_gap="Gap1",
            core_method="Project evicted KV blocks onto Walsh-Hadamard bases.",
            experiment_outline="Exp1",
        ),
        IdeaCard(
            card_id="c3",
            title="Test-Time Compute Router",
            research_question="RQ2",
            motivation_and_gap="Gap2",
            core_method="Route tokens dynamically via calibrated entropy thresholds.",
            experiment_outline="Exp2",
        ),
    ]
    state = await CosineDeduplicator(threshold=0.80, target="cards").arun(state)
    assert [c.card_id for c in state.cards] == ["c1", "c3"]
    assert any("Orthogonal KV Sketching" in r for r in state.rejected_history)

    # 2. Verify SwissTournamentRanker: no repeated pairs + position bias neutralized when swap_positions=True
    state = await SwissTournamentRanker(rounds=3, swap_positions=True).arun(state)
    # 2 cards -> max 1 unique round before pairings exhaust cleanly
    assert len(state.metadata["swiss_played_pairs"]) == 1
    assert state.cards[0].scores["swiss_points"] == pytest.approx(0.5)
    assert state.cards[1].scores["swiss_points"] == pytest.approx(0.5)
    await rt.aclose()


@pytest.mark.asyncio
async def test_ideaspark_15_patterns_and_protected_core_invariant(tmp_path: Path) -> None:
    assert len(ML_IDEATION_PATTERNS) >= 15
    rt = _build_mock_runtime(
        tmp_path,
        fake_openai=SchemaAwareFakeOpenAI(corrupt_protected_core=True),
    )
    state = IdeationState(topic="Long-CoT reasoning", num_ideas=2).bind_runtime(rt)
    original_core = "Spectral invariant attention sink anchor preservation"
    state.cards = [
        IdeaCard(
            card_id="c_spark",
            title="Sink Anchors",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Initial method",
            experiment_outline="Exp",
            protected_novel_core=original_core,
            critique_history=["Add strong baseline."],
        )
    ]
    state = await ProtectedCoreRefiner().arun(state)
    assert state.cards[0].protected_novel_core == original_core
    await rt.aclose()


@pytest.mark.asyncio
async def test_scimon_collision_mutation_and_nova_clustering(tmp_path: Path) -> None:
    # SciMON collision -> mutation_step >= 1
    rt = _build_mock_runtime(
        tmp_path,
        fake_openai=SchemaAwareFakeOpenAI(force_collision_once=True),
    )
    state = IdeationState(topic="KV pruning", num_ideas=2).bind_runtime(rt)
    state.knowledge.paper_pool.add_papers(
        [PaperRecord(paper_id="P1", title="Heavy-Hitter KV Eviction", abstract="Evict KV tokens.")]
    )
    state.cards = [
        IdeaCard(
            card_id="c_col",
            title="Heavy-Hitter KV Eviction",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Evict low attention KV tokens.",
            experiment_outline="Exp",
        )
    ]
    state = await NearestPriorArtCollisionChecker().arun(state)
    assert state.cards[0].scores["collision_flag"] == 1.0
    state = await NoveltyDifferentialMutator().arun(state)
    assert state.cards[0].scores["mutation_step"] >= 1.0

    # NOVA ClusterRepresentativeSelector default k = min(len(cards), max(num_ideas * 2, 4))
    state2 = IdeationState(topic="KV pruning", num_ideas=2).bind_runtime(rt)
    state2.cards = [
        IdeaCard(
            card_id=f"nc_{i}",
            title=f"Distinct Idea {i} {'alpha' if i % 2 == 0 else 'omega'}",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method=f"Mechanism variant number {i} using {'sketching' if i < 3 else 'routing'}.",
            experiment_outline="Exp",
            scores={"novelty_score": float(i)},
        )
        for i in range(6)
    ]
    state2 = await ClusterRepresentativeSelector(k=None).arun(state2)
    assert len(state2.cards) == 4  # min(6, max(2*2, 4)) == 4
    await rt.aclose()


@pytest.mark.asyncio
async def test_research_agent_five_criteria_and_ai_scientist_history(tmp_path: Path) -> None:
    rt = _build_mock_runtime(
        tmp_path,
        fake_openai=SchemaAwareFakeOpenAI(low_five_criteria_once=True, discard_second_card=True),
    )
    res_ra = await ideakit.agenerate(
        "Reasoning KV cache",
        method="research_agent",
        runtime=rt,
        num_ideas=2,
        max_iters=2,
        swiss_rounds=2,
    )
    assert len(res_ra.cards) >= 1
    for dim in ("clarity", "relevance", "originality", "feasibility", "significance", "validator_mean"):
        assert dim in res_ra.cards[0].scores

    res_ais = await ideakit.agenerate(
        "Reasoning KV cache",
        method="ai_scientist_ideator",
        runtime=rt,
        num_ideas=2,
        max_iters=2,
        swiss_rounds=2,
    )
    assert len(res_ais.proposals) >= 1
    await rt.aclose()


@pytest.mark.asyncio
async def test_hyporefine_ucb_formula_and_parallel_operator_delta_ledger(tmp_path: Path) -> None:
    rt = _build_mock_runtime(tmp_path)
    alpha = 1.25
    state = IdeationState(topic="KV failure modes", num_ideas=2).bind_runtime(rt)
    state.knowledge.paper_pool.observations = [
        # obs_1 explained=True, obs_2 explained=False per mock -> empirical_acc = 0.5
        {"obs_id": "obs_1", "input_context": "ctx1", "observed_behavior": "beh1"},
        {"obs_id": "obs_2", "input_context": "ctx2", "observed_behavior": "beh2"},
    ]
    # Convert dicts cleanly via model_validate
    from ideakit.core.schema import EmpiricalObservation

    state.knowledge.paper_pool.observations = [
        EmpiricalObservation.model_validate(o) for o in state.knowledge.paper_pool.observations
    ]
    state.cards = [
        IdeaCard(
            card_id="c_u1",
            title="Card 1",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Method 1",
            experiment_outline="Exp 1",
        ),
        IdeaCard(
            card_id="c_u2",
            title="Card 2",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Method 2",
            experiment_outline="Exp 2",
        ),
    ]
    state = await CounterexampleEvaluatorUCB(alpha=alpha).arun(state)
    t = state.metadata["ucb_total_steps"]
    assert t == 2
    for c in state.cards:
        expected_ucb = c.scores["empirical_acc"] + alpha * math.sqrt(
            math.log(t + 1) / c.scores["ucb_visits"]
        )
        assert c.scores["ucb_score"] == pytest.approx(expected_ucb, rel=1e-6)

    # ParallelOperator (&) delta ledger and shared RuntimeResources invariant
    class BranchOp(BaseOperator):
        def __init__(self, tag: str, extra_calls: int) -> None:
            self.name = f"branch_{tag}"
            self.tag = tag
            self.extra_calls = extra_calls

        async def arun(self, s: IdeationState) -> IdeationState:
            assert s.get_runtime() is rt  # shared runtime preserved across deep copy
            for _ in range(self.extra_calls):
                s.ledger.record_llm_usage(prompt_tokens=10, completion_tokens=5)
            s.rejected_history.append(f"rej_{self.tag}")
            return s

    base_state = IdeationState(topic="Parallel ledger test").bind_runtime(rt)
    base_state.ledger.record_llm_usage(prompt_tokens=100, completion_tokens=50)  # pre-existing 1 call
    combined = BranchOp("a", 2) & BranchOp("b", 3)
    merged_state = await combined.arun(base_state)
    assert merged_state.ledger.llm_calls == 1 + 2 + 3
    assert merged_state.ledger.prompt_tokens == 100 + 20 + 30
    assert merged_state.ledger.completion_tokens == 50 + 10 + 15
    assert set(merged_state.rejected_history) == {"rej_a", "rej_b"}
    await rt.aclose()


@pytest.mark.asyncio
async def test_verbalized_sampling_and_custom_operator_pipeline(tmp_path: Path) -> None:
    rt = _build_mock_runtime(tmp_path)

    # 1. Verbalized Sampling normalizes prior_probability in (0, 1]
    state = IdeationState(topic="VS test", num_ideas=3, use_verbalized_sampling=True).bind_runtime(rt)
    state = await DirectProposer(mode="zero_shot", num_candidates=3).arun(state)
    assert len(state.seeds) == 3
    probs = [s.prior_probability for s in state.seeds]
    assert all(p is not None and 0.0 < p <= 1.0 for p in probs)
    assert sum(p for p in probs if p is not None) == pytest.approx(1.0, abs=1e-5)

    # 2. User-defined ~10-line custom operator composed with `|`
    @register_operator("custom_m2_tagger")
    class CustomTagger(BaseOperator):
        async def arun(self, s: IdeationState) -> IdeationState:
            s.metadata["custom_tagged"] = True
            for c in s.cards:
                c.scores["custom_bonus"] = 1.0
            return s

    pipeline = DirectProposer(mode="zero_shot", num_candidates=2) | ideakit.operators.SeedToCardExpander() | CustomTagger() | ideakit.operators.CardToProposalFinalizer()
    result = await ideakit.agenerate(
        "Custom operator topic",
        pipeline=pipeline,
        runtime=rt,
        num_ideas=2,
    )
    assert len(result.proposals) == 2
    assert result.cards[0].scores["custom_bonus"] == 1.0
    await rt.aclose()
