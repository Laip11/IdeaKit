"""Offline mechanism-level unit tests for Milestone 3 Tree/QD & Community methods."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import ideakit
from ideakit import (
    BudgetConfig,
    CSResearchProposal,
    EndpointConfig,
    IdeaCard,
    IdeaKitConfig,
    IdeationState,
    LiteratureConfig,
    RuntimeModelRouting,
    RuntimeResources,
)
from ideakit.backends import (
    AsyncLLMGateway,
    SQLiteCache,
    UnifiedEmbeddingClient,
    UnifiedLiteratureClient,
)
from ideakit.cli import app
from ideakit.core.engines import TreeQDEngine
from ideakit.methods.tree_qd_methods import build_iris_mcts
from ideakit.operators import (
    ConceptPathSampler,
    EntityCooccurrenceBuilder,
    OntologistSwarmOperator,
    PairwiseEloRanker,
    ScholarGraphBuilder,
    YieldMISSelector,
)

EXPECTED_19_METHODS = {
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
    "moose_hierarchical",
    "iris_mcts",
    "flowpie",
    "ideagent_qd",
    "virsci",
    "research_town",
    "scimuse",
    "sciagents",
}


def _make_chat_resp(payload: dict[str, Any]) -> SimpleNamespace:
    msg = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False), reasoning_content=None)
    usage = SimpleNamespace(prompt_tokens=20, completion_tokens=30)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class TreeCommunityFakeOpenAI:
    """Deterministic schema-driven Mock OpenAI client for Milestone 3 operators."""

    def __init__(self, *, asymmetric_elo_winner: bool = False) -> None:
        self.asymmetric_elo_winner = asymmetric_elo_winner
        self._call_idx = 0
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> SimpleNamespace:
        self._call_idx += 1
        idx = self._call_idx
        messages = kwargs.get("messages", [])
        msg_text = "\n".join(str(m.get("content", "")) for m in messages)
        blob = (
            msg_text
            + "\n"
            + json.dumps(kwargs.get("response_format") or {}, ensure_ascii=False)
            + "\n"
            + json.dumps(kwargs.get("extra_body") or {}, ensure_ascii=False)
        )
        self.prompts.append(msg_text)

        # 1. MOOSE EvolutionaryInspirationScreener
        if '"complementarity_reason"' in blob and '"groups"' in blob:
            return _make_chat_resp(
                {
                    "groups": [
                        {
                            "paper_ids": ["W1", "W2"],
                            "complementarity_reason": "Combines KV eviction with speculative verification.",
                            "score": 0.9,
                        },
                        {
                            "paper_ids": ["W2", "W3"],
                            "complementarity_reason": "Bridges graph spectral compression with block pruning.",
                            "score": 0.85,
                        },
                    ]
                }
            )

        # 2. MOOSE HierarchicalBeamExpander
        if '"branches"' in blob:
            return _make_chat_resp(
                {
                    "branches": [
                        {
                            "title": f"Beam Branch {idx}A",
                            "research_question": "How to bound KV sketching drift?",
                            "motivation_and_gap": "Heuristic eviction lacks error bounds.",
                            "core_method": f"Orthogonal Walsh-Hadamard KV projection #{idx}A",
                            "experiment_outline": "Evaluate on LongBench and AIME24.",
                            "protected_novel_core": f"Orthogonal KV projection #{idx}A",
                        },
                        {
                            "title": f"Beam Branch {idx}B",
                            "research_question": "Can dual-rate masks align draft & verifier?",
                            "motivation_and_gap": "Misaligned KV masks hurt acceptance rate.",
                            "core_method": f"Dual-rate entropy mask distillation #{idx}B",
                            "experiment_outline": "Measure tokens/sec on Qwen3-32B.",
                            "protected_novel_core": f"Dual-rate mask distillation #{idx}B",
                        },
                    ]
                }
            )

        # 3. MOOSE HierarchicalBeamEvaluator
        if '"score"' in blob and '"rationale"' in blob and '"winner"' not in blob:
            return _make_chat_resp(
                {"score": 0.65 + (idx % 3) * 0.1, "rationale": "Strong structural alignment."}
            )

        # 4. FlowPIE Reverse Query
        if '"target_weakness"' in blob and '"query"' in blob:
            return _make_chat_resp(
                {
                    "query": f"speculative decoding kv cache error bound step {idx}",
                    "target_weakness": "rigor",
                }
            )

        # 5. MCTS Critic / FlowPIE Population Evaluator
        if '"reward"' in blob and '"novelty"' in blob and '"rigor"' in blob:
            return _make_chat_resp(
                {
                    "reward": 0.78,
                    "novelty": 0.82,
                    "feasibility": 0.74,
                    "rigor": 0.76,
                    "critique": "Well-grounded mechanism; tighten complexity bound.",
                }
            )

        # 6. IRIS / FlowPIE Node Card Expansion
        if '"sub_question"' in blob and '"core_method"' in blob:
            return _make_chat_resp(
                {
                    "title": f"MCTS Node Idea #{idx}",
                    "research_question": "How to preserve attention sinks under 4x KV compression?",
                    "motivation_and_gap": "Static eviction drops critical multi-hop bridges.",
                    "core_method": f"Query-aware spectral sketching + sink anchors #{idx}",
                    "experiment_outline": "Ablate compression ratio 2x/4x/8x on AIME24.",
                    "protected_novel_core": f"Spectral sketching sink anchors #{idx}",
                    "sub_question": "Does sink spectral norm predict reasoning retention?",
                }
            )

        # 7. IDEAgent QD Mutator
        if '"candidates"' in blob and '"lineage_note"' in blob:
            paradigm_tag = "spectral" if idx % 2 == 0 else "entropy"
            return _make_chat_resp(
                {
                    "candidates": [
                        {
                            "title": f"QD Offspring {idx}A ({paradigm_tag})",
                            "research_question": "How to diversify KV compression paradigms?",
                            "motivation_and_gap": "Single-niche search collapses.",
                            "core_method": f"{paradigm_tag.title()} quantized block sketching #{idx}A",
                            "experiment_outline": "Evaluate across 1x24G and 4x80G setups.",
                            "protected_novel_core": f"Protected {paradigm_tag} core #{idx}A",
                            "lineage_note": f"Mutated from parent gen {idx}",
                        },
                        {
                            "title": f"QD Offspring {idx}B (systems)",
                            "research_question": "How to coalesce sparse KV reads?",
                            "motivation_and_gap": "Uncoalesced paging slows GPU decode.",
                            "core_method": f"Paged warp-aligned KV compaction #{idx}B",
                            "experiment_outline": "Profile Triton kernel latency.",
                            "protected_novel_core": f"Protected warp compaction core #{idx}B",
                            "lineage_note": f"Systems niche branch {idx}",
                        },
                    ]
                }
            )

        # 8. IDEAgent QD Niche Evaluator
        if '"rigor_score"' in blob and '"paradigm"' in blob and '"compute_tier"' in blob:
            paradigms = ("architectural", "optimization", "systems", "theoretical")
            tiers = ("consumer_1x24g", "lab_2_4x48g", "academic_4_8x80g")
            return _make_chat_resp(
                {
                    "rigor_score": 0.72 + (idx % 4) * 0.06,
                    "paradigm": paradigms[idx % len(paradigms)],
                    "compute_tier": tiers[idx % len(tiers)],
                    "critique": "Verified niche separation and feasible protocol.",
                }
            )

        # 9. OvergenerateSeedProposer
        if '"seeds"' in blob and '"bottleneck"' in blob:
            return _make_chat_resp(
                {
                    "seeds": [
                        {
                            "title": f"Seed {idx}A Spectral KV",
                            "bottleneck": "Linear KV growth",
                            "core_insight": f"Orthogonal KV projection #{idx}A",
                            "inspiration_paper_ids": ["W1"],
                            "prior_probability": 0.6,
                        },
                        {
                            "title": f"Seed {idx}B Adaptive Routing",
                            "bottleneck": "Uniform token compute",
                            "core_insight": f"Calibrated test-time KV routing #{idx}B",
                            "inspiration_paper_ids": ["W2"],
                            "prior_probability": 0.4,
                        },
                    ]
                }
            )

        # 10. VirSci Intra-Team Discussion Turn
        if '"proposed_title"' in blob and '"core_mechanism"' in blob:
            return _make_chat_resp(
                {
                    "synthesis": f"Team consensus round {idx}: combine systems paging with spectral bounds.",
                    "proposed_title": "Paged Spectral KV Compression",
                    "core_mechanism": "Fuse warp-aligned KV pages with Walsh-Hadamard sketching.",
                    "experiment_plan": "Benchmark throughput and accuracy on Qwen3-32B.",
                }
            )

        # 11. VirSci Inter-Team Peer Review
        if '"revised_method"' in blob and '"review_score"' in blob:
            return _make_chat_resp(
                {
                    "review_score": 8.4,
                    "critique": "Add memory overhead breakdown vs SnapKV.",
                    "revised_method": "Fused warp-aligned KV pages with bounded spectral sketch error.",
                    "revised_experiment": "Evaluate on LongBench + memory-bandwidth roofline profile.",
                }
            )

        # 12. SciAgents 5-Role Swarm
        if '"role_summary"' in blob and '"protected_novel_core"' in blob:
            return _make_chat_resp(
                {
                    "role_summary": f"Role execution step #{idx} completed along concept path.",
                    "title": f"SciAgents Swarm Discovery #{idx}",
                    "research_question": "How do ontological invariants unify KV compression and graph routing?",
                    "motivation_and_gap": "Subfields treat attention and graphs separately.",
                    "core_method": f"Graph-isomorphic spectral KV routing #{idx}",
                    "experiment_outline": "Test on multi-hop reasoning and needle retrieval.",
                    "protected_novel_core": f"Graph-isomorphic spectral invariant #{idx}",
                }
            )

        # 13. ResearchTown FSM (and generic _CardListOutput)
        if '"summary"' in blob and '"review_score"' in blob:
            return _make_chat_resp(
                {
                    "summary": f"FSM transition step #{idx} completed.",
                    "review_score": 8.2,
                    "cards": [
                        {
                            "title": f"ResearchTown Card {idx}A",
                            "research_question": "How to couple bipartite scholar priors with KV pruning?",
                            "motivation_and_gap": "Ignores cross-paper failure patterns.",
                            "core_method": f"Neighborhood-informed adaptive KV sketching #{idx}A",
                            "experiment_outline": "Compare against SnapKV on LongBench.",
                            "protected_novel_core": f"Adaptive KV sketching #{idx}A",
                        },
                        {
                            "title": f"ResearchTown Card {idx}B",
                            "research_question": "Can coauthor-inspired ensembles stabilize compression?",
                            "motivation_and_gap": "Single-metric pruning is brittle.",
                            "core_method": f"Multi-criteria saliency fusion for KV eviction #{idx}B",
                            "experiment_outline": "Measure AIME24 Pass@1 at 4x compression.",
                            "protected_novel_core": f"Multi-criteria saliency fusion #{idx}B",
                        },
                    ],
                }
            )

        if '"cards"' in blob:
            return _make_chat_resp(
                {
                    "cards": [
                        {
                            "title": f"Bridge Discovery {idx}A",
                            "research_question": "Can bridging concept A and B eliminate KV drift?",
                            "motivation_and_gap": "Bridging pair has zero prior direct co-occurrence.",
                            "core_method": f"Cross-cluster spectral-routing KV engine #{idx}A",
                            "experiment_outline": "Evaluate LongBench and AIME24.",
                            "protected_novel_core": f"Cross-cluster spectral-routing core #{idx}A",
                        },
                        {
                            "title": f"Bridge Discovery {idx}B",
                            "research_question": "Can low-rank dual bounds calibrate dynamic eviction?",
                            "motivation_and_gap": "Eviction lacks dual guarantees.",
                            "core_method": f"Dual-bounded low-rank KV compression #{idx}B",
                            "experiment_outline": "Measure perplexity and tok/s.",
                            "protected_novel_core": f"Dual-bounded low-rank core #{idx}B",
                        },
                    ]
                }
            )

        # 14. Pairwise Elo / Swiss Ranking
        if '"winner"' in blob and '"rationale"' in blob:
            if self.asymmetric_elo_winner:
                # Deterministically favor whichever card has "Alpha" in its description
                a_part = msg_text.split("[B]")[0] if "[B]" in msg_text else msg_text
                winner = "A" if "Alpha" in a_part else "B"
                return _make_chat_resp({"winner": winner, "rationale": "Alpha preferred."})
            return _make_chat_resp({"winner": "A" if idx % 2 == 1 else "B", "rationale": "Clear win."})

        # 15. CardToProposalFinalizer
        if '"formal_method_design"' in blob and '"mvp_pilot_experiment"' in blob:
            return _make_chat_resp(
                {
                    "title": f"Finalized M3 Proposal #{idx}",
                    "research_question": "How to compress reasoning KV caches with theoretical and systems efficiency?",
                    "sota_bottleneck_analysis": "Heuristic eviction breaks long-horizon CoT consistency.",
                    "formal_method_design": "Apply spectral sketching Phi(K,V) with warp-aligned paging.",
                    "datasets_and_metrics": ["AIME24 (Pass@1)", "LongBench (F1, tok/s)"],
                    "strong_baselines": ["H2O", "SnapKV", "PyramidKV"],
                    "ablation_matrix": ["w/o spectral sketch", "w/o sink anchors"],
                    "mvp_pilot_experiment": "100-problem AIME24 pilot at 4x KV budget on single A100.",
                    "compute_tier": "lab_2_4x48g",
                    "risk_factors_and_limitations": ["Modest kernel launch overhead on short prompts."],
                }
            )

        # 16. SeedToCardExpander fallback
        if '"research_question"' in blob and '"core_method"' in blob:
            return _make_chat_resp(
                {
                    "title": f"Expanded Seed Card #{idx}",
                    "research_question": "How to preserve reasoning quality under tight KV budgets?",
                    "motivation_and_gap": "Existing eviction is brittle on multi-hop chains.",
                    "core_method": f"Structured KV sketching method #{idx}",
                    "experiment_outline": "Compare against SnapKV and H2O.",
                }
            )

        return _make_chat_resp({"status": "ok"})


def _build_m3_mock_runtime(
    tmp_path: Path,
    *,
    fake_openai: TreeCommunityFakeOpenAI | None = None,
) -> RuntimeResources:
    cfg = IdeaKitConfig(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="mock-llm", structured_mode="json_schema"),
            embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
        ),
        literature=LiteratureConfig(cache_db_path=str(tmp_path / "m3_cache.sqlite3")),
    )
    cache = SQLiteCache(tmp_path / "m3_cache.sqlite3")
    client = fake_openai or TreeCommunityFakeOpenAI()
    llm = AsyncLLMGateway(
        routing=cfg.routing,
        cache=cache,
        clients={"default": client, "cheap": client, "critic": client},
    )
    embeddings = UnifiedEmbeddingClient(endpoint=cfg.routing.embedding, cache=cache)

    call_counter = {"oa": 0}

    def mock_http(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.openalex.org/works" in url:
            call_counter["oa"] += 1
            n = call_counter["oa"]
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": f"https://openalex.org/W{n}1",
                            "display_name": f"KV Eviction Dynamics ({n})",
                            "publication_year": 2023,
                            "publication_date": "2023-05-01",
                            "abstract_inverted_index": {"Dynamic": [0], "KV": [1], "pruning": [2]},
                            "authorships": [
                                {
                                    "author": {"id": "A1", "display_name": "Alice Zhang"},
                                    "institutions": [{"display_name": "MIT"}],
                                },
                                {
                                    "author": {"id": "A2", "display_name": "Bob Li"},
                                    "institutions": [{"display_name": "CMU"}],
                                },
                            ],
                            "concepts": [
                                {"display_name": "KV Cache"},
                                {"display_name": "Transformers"},
                            ],
                            "referenced_works": [],
                        },
                        {
                            "id": f"https://openalex.org/W{n}2",
                            "display_name": f"Speculative Graph Routing ({n})",
                            "publication_year": 2024,
                            "publication_date": "2024-03-01",
                            "abstract_inverted_index": {"Graph": [0], "routing": [1], "speeds": [2], "decode": [3]},
                            "authorships": [
                                {
                                    "author": {"id": "A1", "display_name": "Alice Zhang"},
                                    "institutions": [{"display_name": "MIT"}],
                                },
                                {
                                    "author": {"id": "A3", "display_name": "Carol Wang"},
                                    "institutions": [{"display_name": "Berkeley"}],
                                },
                            ],
                            "concepts": [
                                {"display_name": "Transformers"},
                                {"display_name": "Speculative Decoding"},
                            ],
                            "referenced_works": [f"https://openalex.org/W{n}1"],
                        },
                        {
                            "id": f"https://openalex.org/W{n}3",
                            "display_name": f"Spectral Bounds for Long Context ({n})",
                            "publication_year": 2025,
                            "publication_date": "2025-01-15",
                            "abstract_inverted_index": {"Spectral": [0], "sketching": [1], "bounds": [2]},
                            "authorships": [
                                {
                                    "author": {"id": "A4", "display_name": "Dave Patel"},
                                    "institutions": [{"display_name": "Oxford"}],
                                },
                            ],
                            "concepts": [
                                {"display_name": "Speculative Decoding"},
                                {"display_name": "Spectral Sketching"},
                            ],
                            "referenced_works": [f"https://openalex.org/W{n}2"],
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
# 1. Registry & CLI check for all 19 methods
# ---------------------------------------------------------------------------


def test_all_19_methods_registered_and_cli_listed() -> None:
    names = {spec.name for spec in ideakit.list_methods()}
    assert EXPECTED_19_METHODS.issubset(names)

    runner = CliRunner()
    res = runner.invoke(app, ["methods"])
    assert res.exit_code == 0
    for name in EXPECTED_19_METHODS:
        assert name in res.output


# ---------------------------------------------------------------------------
# 2. Parametrized E2E across all 8 Tree/QD & Community methods
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name",
    [
        "moose_hierarchical",
        "iris_mcts",
        "flowpie",
        "ideagent_qd",
        "virsci",
        "research_town",
        "scimuse",
        "sciagents",
    ],
)
async def test_all_8_tree_and_community_methods_e2e(tmp_path: Path, method_name: str) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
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
    )
    assert result.method == method_name
    assert 1 <= len(result.proposals) <= 2
    assert all(isinstance(p, CSResearchProposal) for p in result.proposals)
    assert all(p.formal_method_design and p.mvp_pilot_experiment for p in result.proposals)
    assert result.budget_summary["llm_calls"] > 0
    await rt.aclose()


# ---------------------------------------------------------------------------
# 3. Tree & QD Mechanism Invariants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_moose_4_level_beam_pruning(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    runner = ideakit.get_method_spec("moose_hierarchical").builder(beam_width=2, branches_per_node=2)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)

    assert len(final_state.metadata.get("screened_inspirations", [])) >= 1
    beam_history = final_state.metadata["search_tree"]["beam_history"]
    assert len(beam_history) == 4
    assert [entry["level"] for entry in beam_history] == [1, 2, 3, 4]
    assert all(entry["kept"] <= 2 for entry in beam_history)
    await rt.aclose()


@pytest.mark.asyncio
async def test_iris_mcts_visit_conservation_and_qa_retrieval(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    runner = build_iris_mcts(max_steps=5)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)

    tree = final_state.metadata["search_tree"]
    nodes = tree["nodes"]
    root = nodes["root"]
    children_visit_sum = sum(nodes[cid]["visits"] for cid in root["children_ids"])
    # Strict MCTS conservation invariant: N(root) == sum(N(children)) + 1
    assert root["visits"] == children_visit_sum + 1
    assert len(final_state.metadata.get("iris_qa_queries", [])) >= 1
    assert len(final_state.knowledge.paper_pool.all_papers()) >= 3
    await rt.aclose()


@pytest.mark.asyncio
async def test_flowpie_reverse_query_and_crossover(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    runner = ideakit.get_method_spec("flowpie").builder(max_steps=4, crossover_every=2)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)

    dyn_queries = final_state.metadata.get("flowpie_dynamic_queries", [])
    assert len(dyn_queries) >= 1
    nodes = final_state.metadata["search_tree"]["nodes"]
    assert any(node.get("action") == "flow_crossover" for node in nodes.values())
    await rt.aclose()


@pytest.mark.asyncio
async def test_ideagent_qd_archive_protected_core_and_yield_fallback(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    runner = ideakit.get_method_spec("ideagent_qd").builder(max_steps=3)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)

    qd_archive = final_state.metadata.get("qd_archive", {})
    assert len(qd_archive.get("cells", {})) >= 2
    assert "yield_mis_size" in final_state.metadata
    assert all(c.protected_novel_core for c in final_state.cards)

    # Verify YieldMISSelector non-empty fallback when quality_threshold exceeds all scores
    fallback_state = IdeationState(topic="Fallback test", num_ideas=2).bind_runtime(rt)
    fallback_state.cards = [
        IdeaCard(
            card_id="f1",
            title="Alpha Sketching",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Orthogonal Walsh-Hadamard KV projection",
            experiment_outline="Exp",
            scores={"rigor_score": 0.6},
        ),
        IdeaCard(
            card_id="f2",
            title="Beta Routing",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Entropy-aware test-time compute routing",
            experiment_outline="Exp",
            scores={"rigor_score": 0.5},
        ),
    ]
    fallback_state = await YieldMISSelector(quality_threshold=0.99).arun(fallback_state)
    assert fallback_state.metadata["yield_mis_size"] == 0
    assert len(fallback_state.cards) >= 1
    assert fallback_state.cards[0].card_id == "f1"
    await rt.aclose()


# ---------------------------------------------------------------------------
# 4. Community & Knowledge-Graph Mechanism Invariants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_virsci_scholar_graph_intra_and_inter_review(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    runner = ideakit.get_method_spec("virsci").builder(team_size=3, turns=2)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)

    assert len(final_state.knowledge.scholar_graph.scholars) >= 4
    teams = final_state.metadata.get("virsci_teams", {})
    assert len(teams.get("team_ids", [])) >= 2
    assert len(final_state.metadata.get("virsci_intra_discussion", [])) == 2
    assert len(final_state.metadata.get("virsci_inter_review", [])) >= 1
    await rt.aclose()


@pytest.mark.asyncio
async def test_research_town_textgnn_and_four_state_fsm(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    runner = ideakit.get_method_spec("research_town").builder()
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)

    agg = final_state.metadata.get("textgnn_aggregated_messages", [])
    assert len(agg) >= 1
    assert "one_hop_papers" in agg[0] and "two_hop_coauthors" in agg[0]

    fsm_log = final_state.metadata.get("research_town_fsm_log", [])
    assert [entry["state"] for entry in fsm_log] == ["Brainstorm", "Discuss", "Review", "Rebuttal"]
    await rt.aclose()


@pytest.mark.asyncio
async def test_scimuse_concept_pairs_and_elo_rating_math(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(
        tmp_path,
        fake_openai=TreeCommunityFakeOpenAI(asymmetric_elo_winner=True),
    )
    runner = ideakit.get_method_spec("scimuse").builder(num_pairs=3, elo_rounds=2)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    final_state = await runner.arun(state)
    assert len(final_state.metadata.get("scimuse_concept_pairs", [])) >= 1

    # Direct asymmetric Elo check: Alpha beats Beta -> Alpha > 1000 + 15, Beta < 1000 - 15
    elo_state = IdeationState(topic="Elo check", num_ideas=2).bind_runtime(rt)
    elo_state.cards = [
        IdeaCard(
            card_id="c_alpha",
            title="Alpha Concept Bridge",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Alpha bridges KV Cache and Spectral Sketching",
            experiment_outline="Exp",
        ),
        IdeaCard(
            card_id="c_beta",
            title="Beta Concept Bridge",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="Beta applies heuristic token drop",
            experiment_outline="Exp",
        ),
    ]
    elo_state = await PairwiseEloRanker(rounds=2, k_factor=32.0, initial_rating=1000.0).arun(elo_state)
    assert elo_state.cards[0].card_id == "c_alpha"
    # Round 1: 1016.0 vs 984.0; Round 2: exact K=32 Logistic update from 1016.0 vs 984.0
    exp_r2 = 1.0 / (1.0 + 10.0 ** ((984.0 - 1016.0) / 400.0))
    expected_alpha = 1016.0 + 32.0 * (1.0 - exp_r2)
    expected_beta = 984.0 + 32.0 * (0.0 - (1.0 - exp_r2))
    assert elo_state.cards[0].scores["elo_rating"] == pytest.approx(expected_alpha, abs=1e-3)
    assert elo_state.cards[1].scores["elo_rating"] == pytest.approx(expected_beta, abs=1e-3)
    await rt.aclose()


@pytest.mark.asyncio
async def test_sciagents_concept_paths_and_five_role_swarm(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    state = IdeationState(topic="KV cache compression", num_ideas=2).bind_runtime(rt)
    state = await EntityCooccurrenceBuilder().arun(state)
    state = await ConceptPathSampler(num_paths=2, min_len=3, max_len=5).arun(state)
    paths = state.metadata["sciagents_concept_paths"]
    assert len(paths) == 2
    assert all(3 <= len(p) <= 5 for p in paths)

    state = await OntologistSwarmOperator().arun(state)
    trace = state.metadata["sciagents_role_trace"]
    path_0_roles = [entry["role"] for entry in trace if entry["path_idx"] == 0]
    assert path_0_roles == ["Ontologist", "Scientist_1", "Scientist_2", "Critic", "Planner"]
    await rt.aclose()


# ---------------------------------------------------------------------------
# 5. Budget Limit Graceful Convergence Test (TreeQDEngine + Finalizer Fallback)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tree_qd_budget_cap_graceful_convergence(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    cfg = IdeaKitConfig(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="mock-llm"),
            embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
        ),
        budget=BudgetConfig(max_llm_calls=6, max_total_tokens=200_000),
    )
    # iris_mcts with max_steps=6 needs ~12+ LLM calls -> hits cap mid-tree and falls back cleanly
    result = await ideakit.agenerate(
        "KV-cache compression under tight budget",
        method="iris_mcts",
        config=cfg,
        runtime=rt,
        num_ideas=2,
        max_steps=6,
    )
    assert len(result.proposals) >= 1
    assert result.proposals[0].evaluation_report.get("budget_fallback") is True
    assert result.budget_summary["llm_calls"] <= 6

    # Also verify direct TreeQDEngine preserves stopped_by_budget flag
    direct_state = IdeationState(topic="Direct budget", config=cfg, num_ideas=2).bind_runtime(rt)
    engine = TreeQDEngine(
        mode="uct_mcts",
        expander=ideakit.operators.MCTSMultiActionExpander(),
        evaluator=ideakit.operators.MCTSCriticEvaluator(),
        max_steps=6,
        graceful_on_budget_limit=True,
    )
    direct_state = await engine.arun(direct_state)
    assert direct_state.metadata.get("stopped_by_budget") is True
    assert len(direct_state.cards) >= 1
    await rt.aclose()


# ---------------------------------------------------------------------------
# Keep unused import clean check: ScholarGraphBuilder verified directly too
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scholar_graph_builder_populates_bipartite_edges(tmp_path: Path) -> None:
    rt = _build_m3_mock_runtime(tmp_path)
    state = IdeationState(topic="KV cache compression").bind_runtime(rt)
    state = await ScholarGraphBuilder().arun(state)
    assert len(state.knowledge.scholar_graph.scholars) >= 4
    assert len(state.knowledge.scholar_graph.bipartite_edges) >= 4
    await rt.aclose()
