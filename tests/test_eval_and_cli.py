"""Offline unit tests for Milestone 4 evaluation suite, CLI commands, and vLLM 0.33 thinking safeguards."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

import ideakit
import ideakit.cli as cli_mod
from ideakit import (
    CanonicalCardNormalizer,
    CSResearchProposal,
    EndpointConfig,
    IdeaCard,
    IdeaKitConfig,
    IdeationArena,
    IdeationResult,
    InnoEvalReviewer,
    LiteratureConfig,
    RuntimeModelRouting,
    RuntimeResources,
    TreePopperAuditor,
    build_backtest_config,
    compute_set_metrics,
)
from ideakit.backends import (
    AsyncLLMGateway,
    SQLiteCache,
    UnifiedEmbeddingClient,
    UnifiedLiteratureClient,
)
from ideakit.eval import fit_bradley_terry_elo


def _make_chat_resp(
    payload: dict[str, Any] | str,
    *,
    reasoning: str | None = None,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    msg = SimpleNamespace(content=text, reasoning_content=None, reasoning=reasoning)
    usage = SimpleNamespace(prompt_tokens=20, completion_tokens=30)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        usage=usage,
    )


class EvalFakeOpenAI:
    """Schema-driven deterministic Mock OpenAI client for InnoEval, TreePopper, Arena, and CLI."""

    def __init__(
        self,
        *,
        always_pick_a: bool = False,
        rank_order: dict[str, int] | None = None,
    ) -> None:
        self.always_pick_a = always_pick_a
        self.rank_order = rank_order or {"MethodA": 3, "MethodB": 2, "MethodC": 1}
        self._call_idx = 0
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

        # 1. InnoEval 4 judges
        if "[ImpactAreaChair]" in msg_text:
            return _make_chat_resp(
                {
                    "significance": 8.4,
                    "clarity": 8.0,
                    "summary": "High potential impact and clear protocol.",
                }
            )
        if "[LiteratureNoveltyJudge]" in msg_text:
            return _make_chat_resp({"score": 8.5, "summary": "Distinct from prior art."})
        if "[MethodologySoundnessJudge]" in msg_text:
            return _make_chat_resp({"score": 8.2, "summary": "Sound formulation."})
        if "[EmpiricalFeasibilityJudge]" in msg_text:
            return _make_chat_resp({"score": 7.8, "summary": "Feasible within claimed tier."})

        # 2. TreePopper dynamic question tree & POPPER audit
        if '"questions"' in blob and '"evidence_or_probe"' in blob:
            if "Parent doubtful question" in msg_text:
                return _make_chat_resp(
                    {
                        "questions": [
                            {
                                "question": "Does orthogonal sketching bound L2 attention drift?",
                                "status": "verified",
                                "evidence_or_probe": "Parseval identity preserves norm.",
                            },
                            {
                                "question": "Does sparse kernel beat FlashAttention wall-clock?",
                                "status": "falsified",
                                "evidence_or_probe": "Unfused gather degrades throughput at batch=1.",
                            },
                        ]
                    }
                )
            return _make_chat_resp(
                {
                    "questions": [
                        {
                            "question": "Are attention sinks preserved under 4x compression?",
                            "status": "verified",
                            "evidence_or_probe": "First 4 tokens pinned.",
                        },
                        {
                            "question": "Does speedup hold on real GPU kernels?",
                            "status": "doubtful",
                            "evidence_or_probe": "Needs wall-clock kernel profile.",
                        },
                        {
                            "question": "Are baselines compute-matched?",
                            "status": "verified",
                            "evidence_or_probe": "Matched KV budget with SnapKV.",
                        },
                    ]
                }
            )

        if '"falsification_risk_score"' in blob and '"execution_readiness_score"' in blob:
            return _make_chat_resp(
                {
                    "falsification_risk_score": 3.5,
                    "execution_readiness_score": 8.1,
                    "fatal_premise_flaws": ["Verify batch=1 Triton kernel overhead."],
                    "mvp_audit_verdict": "MVP pilot on 100 AIME problems can falsify core claim within budget.",
                }
            )

        # 3. IdeationArena multi-dim judge
        if '"winners"' in blob and '"rationale"' in blob:
            if self.always_pick_a:
                return _make_chat_resp(
                    {
                        "winners": {
                            "overall": "A",
                            "novelty": "A",
                            "soundness": "A",
                            "feasibility": "A",
                            "significance": "A",
                        },
                        "rationale": "Always A bias test.",
                    }
                )
            # Determine A vs B quality from rank_order keys embedded in card text
            part_a, part_b = msg_text.split("[Proposal B]") if "[Proposal B]" in msg_text else (msg_text, "")
            score_a = max((v for k, v in self.rank_order.items() if k in part_a), default=0)
            score_b = max((v for k, v in self.rank_order.items() if k in part_b), default=0)
            w = "A" if score_a > score_b else ("B" if score_b > score_a else "TIE")
            return _make_chat_resp(
                {
                    "winners": {
                        "overall": w,
                        "novelty": w,
                        "soundness": w,
                        "feasibility": w,
                        "significance": w,
                    },
                    "rationale": f"Quality order {score_a} vs {score_b}",
                }
            )

        # 4. Milestone 2/CLI `run` fallback schemas (vanilla/stanford_ideator)
        if '"queries"' in blob:
            return _make_chat_resp({"queries": [f"adaptive reasoning kv query {idx}"]})
        if '"seeds"' in blob:
            return _make_chat_resp(
                {
                    "seeds": [
                        {
                            "title": f"Adaptive Compute Router #{idx}A",
                            "bottleneck": "Uniform token compute",
                            "core_insight": f"Entropy-triggered depth routing #{idx}A",
                            "inspiration_paper_ids": ["W1"],
                        },
                        {
                            "title": f"Orthogonal KV Sketching #{idx}B",
                            "bottleneck": "KV memory growth",
                            "core_insight": f"Walsh-Hadamard KV projection #{idx}B",
                            "inspiration_paper_ids": ["W1"],
                        },
                    ]
                }
            )
        if '"winner"' in blob:
            return _make_chat_resp({"winner": "A" if idx % 2 == 1 else "B", "rationale": "Match."})
        if '"formal_method_design"' in blob:
            return _make_chat_resp(
                {
                    "title": f"CLI Proposal #{idx}",
                    "research_question": "How to allocate test-time compute dynamically?",
                    "sota_bottleneck_analysis": "Fixed reasoning budgets waste FLOPs.",
                    "formal_method_design": "Route steps via calibrated entropy score.",
                    "datasets_and_metrics": ["AIME24 (Pass@1)"],
                    "strong_baselines": ["Self-Consistency", "Best-of-N"],
                    "ablation_matrix": ["w/o entropy calibration"],
                    "mvp_pilot_experiment": "100-problem AIME24 pilot on single GPU.",
                    "compute_tier": "lab_2_4x48g",
                    "risk_factors_and_limitations": ["Threshold calibration shift."],
                }
            )
        if '"research_question"' in blob and '"core_method"' in blob:
            return _make_chat_resp(
                {
                    "title": f"Expanded Card #{idx}",
                    "research_question": "How to route test-time compute?",
                    "motivation_and_gap": "Static step count is suboptimal.",
                    "core_method": "Entropy-gated adaptive compute allocation.",
                    "experiment_outline": "Evaluate on MATH and AIME24.",
                }
            )

        return _make_chat_resp({"status": "ok"})


def _build_eval_runtime(
    tmp_path: Path,
    *,
    fake_openai: EvalFakeOpenAI | None = None,
    cutoff_date: str | None = None,
) -> RuntimeResources:
    cfg = IdeaKitConfig(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="mock-llm", structured_mode="json_schema"),
            embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
        ),
        literature=LiteratureConfig(
            cutoff_date=cutoff_date,
            cache_db_path=str(tmp_path / "m4_cache.sqlite3"),
        ),
    )
    cache = SQLiteCache(tmp_path / "m4_cache.sqlite3")
    client = fake_openai or EvalFakeOpenAI()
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
                            "id": "https://openalex.org/W10",
                            "display_name": "Adaptive Reasoning Compute (2024)",
                            "publication_year": 2024,
                            "publication_date": "2024-06-01",
                            "cited_by_count": 320,
                            "abstract_inverted_index": {"Adaptive": [0], "compute": [1], "allocation.": [2]},
                        },
                        {
                            "id": "https://openalex.org/W99",
                            "display_name": "Future 2025 Paper",
                            "publication_year": 2025,
                            "publication_date": "2025-05-01",
                            "cited_by_count": 999,
                            "abstract_inverted_index": {"Future": [0], "leak.": [1]},
                        },
                    ]
                },
            )
        if "api.github.com/search/repositories" in url:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "full_name": "org/adaptive-cot",
                            "description": "Open-source adaptive test-time compute repo",
                            "html_url": "https://github.com/org/adaptive-cot",
                            "language": "Python",
                            "stargazers_count": 500,
                            "created_at": "2024-05-01T00:00:00Z",
                            "pushed_at": "2024-08-01T00:00:00Z",
                        },
                        {
                            "full_name": "org/future-repo",
                            "description": "Future 2025 repo",
                            "html_url": "https://github.com/org/future-repo",
                            "language": "Python",
                            "stargazers_count": 9000,
                            "created_at": "2025-02-01T00:00:00Z",
                            "pushed_at": "2025-03-01T00:00:00Z",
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
    lit = UnifiedLiteratureClient(config=cfg.literature, cache=cache, http_client=http_client)
    return RuntimeResources(cache=cache, llm=llm, embeddings=embeddings, literature=lit)


# ---------------------------------------------------------------------------
# 1. CanonicalCardNormalizer tests
# ---------------------------------------------------------------------------


def test_canonical_card_normalizer_strips_style_and_caps_length() -> None:
    long_method = " ".join(["spectral", "projection", "mechanism"] * 90)
    bloated = CSResearchProposal(
        proposal_id="p_bloat",
        title="## **Revolutionary** [stanford_ideator] Groundbreaking KV Sketch 🚀",
        research_question="Can **unprecedented** compression preserve accuracy?",
        sota_bottleneck_analysis="- Existing *methods* suffer **dramatically** on long CoT.",
        formal_method_design=f"### Formal Core\n{long_method}",
        datasets_and_metrics=["AIME24"],
        strong_baselines=["SnapKV"],
        ablation_matrix=["w/o sketch"],
        mvp_pilot_experiment="Run 100 problems on 1xA100.",
    )

    normalizer = CanonicalCardNormalizer(max_words_per_field=50, max_total_words=140)
    bundle = normalizer.normalize(bloated, anonymous_id="Proposal A")

    assert bundle.card.card_id == "Proposal A"
    assert "[stanford_ideator]" not in bundle.card.title
    assert "**" not in bundle.card.title and "#" not in bundle.card.core_method
    assert "groundbreaking" not in bundle.card.title.lower()
    assert "revolutionary" not in bundle.card.title.lower()
    assert "🚀" not in bundle.card.title
    assert bundle.audit.normalized_words <= 140
    assert bundle.audit.original_words > bundle.audit.normalized_words
    assert bundle.audit.compression_ratio < 1.0
    assert bundle.audit.stripped_boilerplate_count >= 3


# ---------------------------------------------------------------------------
# 2. InnoEvalReviewer & TreePopperAuditor tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_innoeval_with_cutoff_and_treepopper_dynamic_tree(tmp_path: Path) -> None:
    cfg = build_backtest_config("2024-10-01", protocol="ideabench")
    rt = _build_eval_runtime(tmp_path, cutoff_date="2024-10-01")
    proposal = CSResearchProposal(
        proposal_id="p_live",
        title="Adaptive Compute Allocation",
        research_question="How to adapt reasoning depth per query?",
        sota_bottleneck_analysis="Fixed token depth wastes compute on easy prompts.",
        formal_method_design="Use entropy-based halting gates per reasoning step.",
        datasets_and_metrics=["AIME24 (Pass@1)"],
        strong_baselines=["Best-of-N"],
        ablation_matrix=["w/o halting gate"],
        mvp_pilot_experiment="Run 100 AIME problems at 2x budget cap.",
        compute_tier="lab_2_4x48g",
    )

    # InnoEval respects cutoff_date (no 2025 paper/repo) and returns 4-judge 5-dim scores
    inno = InnoEvalReviewer()
    inno_rep = await inno.areview(proposal, topic="Adaptive compute", config=cfg, runtime=rt)
    assert inno_rep.evidence_paper_ids == ["W10"]
    assert inno_rep.evidence_github_repos == ["org/adaptive-cot"]
    assert len(inno_rep.panel_summaries) == 4
    expected_overall = round(
        0.25 * inno_rep.novelty
        + 0.25 * inno_rep.soundness
        + 0.20 * inno_rep.feasibility
        + 0.20 * inno_rep.significance
        + 0.10 * inno_rep.clarity,
        4,
    )
    assert inno_rep.overall_score == pytest.approx(expected_overall, abs=1e-4)

    # TreePopper expands ONLY doubtful nodes up to max_depth=2
    auditor = TreePopperAuditor(max_depth=2, max_branches=3)
    pop_rep = await auditor.aaudit(proposal, topic="Adaptive compute", config=cfg, runtime=rt)
    assert len(pop_rep.question_tree) == 3
    statuses = {n.status: n for n in pop_rep.question_tree}
    assert len(statuses["verified"].children) == 0
    assert len(statuses["doubtful"].children) == 2
    assert all(child.depth == 2 for child in statuses["doubtful"].children)
    assert pop_rep.execution_readiness_score == pytest.approx(8.1)
    assert len(pop_rep.fatal_premise_flaws) >= 1
    await rt.aclose()


# ---------------------------------------------------------------------------
# 3. IdeationArena, Bradley-Terry Elo, and Set Metrics tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ideation_arena_debiasing_bradley_terry_and_set_metrics(tmp_path: Path) -> None:
    def _prop(pid: str, tag: str, method_text: str) -> CSResearchProposal:
        return CSResearchProposal(
            proposal_id=pid,
            title=f"{tag} Proposal",
            research_question=f"RQ for {tag}",
            sota_bottleneck_analysis=f"Gap for {tag}",
            formal_method_design=f"{tag}: {method_text}",
            mvp_pilot_experiment="Pilot experiment",
        )

    submissions = {
        "MethodA": [
            _prop("a1", "MethodA", "Orthogonal Walsh-Hadamard spectral sketching for KV caches"),
            _prop("a2", "MethodA", "Reinforcement learning over formal Lean proof trees"),
        ],
        "MethodB": [
            _prop("b1", "MethodB", "Entropy-guided dynamic halting in speculative decoding"),
            _prop("b2", "MethodB", "Graph-isomorphic message passing for molecular docking"),
        ],
        "MethodC": [
            _prop("c1", "MethodC", "Heuristic uniform token pruning baseline"),
            _prop("c2", "MethodC", "Random prompt perturbation baseline"),
        ],
    }

    # 1. Biased judge always picking A -> neutralized to 1000.0 for all methods under swap_positions=True
    rt_biased = _build_eval_runtime(tmp_path / "biased", fake_openai=EvalFakeOpenAI(always_pick_a=True))
    arena_biased = IdeationArena(swap_positions=True)
    board_biased = await arena_biased.arun("Test topic", submissions=submissions, runtime=rt_biased)
    assert all(entry.overall_elo == pytest.approx(1000.0, abs=0.1) for entry in board_biased.entries)
    assert all(entry.draws == 4 and entry.wins == 0 for entry in board_biased.entries)
    await rt_biased.aclose()

    # 2. Ordered quality A > B > C -> Elo(A) > Elo(B) > Elo(C) and mean == 1000.0
    rt_ordered = _build_eval_runtime(tmp_path / "ordered", fake_openai=EvalFakeOpenAI())
    arena_ordered = IdeationArena(swap_positions=True)
    board = await arena_ordered.arun("Test topic", submissions=submissions, runtime=rt_ordered)
    elo_map = {e.method: e.overall_elo for e in board.entries}
    assert elo_map["MethodA"] > elo_map["MethodB"] > elo_map["MethodC"]
    assert np.mean(list(elo_map.values())) == pytest.approx(1000.0, abs=0.1)

    # 3. Direct Bradley-Terry unit check & compute_set_metrics precision
    bt_elos = fit_bradley_terry_elo(
        ["X", "Y"],
        np.array([[0.0, 4.0], [0.0, 0.0]], dtype=np.float64),
    )
    assert bt_elos["X"] > 1000.0 > bt_elos["Y"]

    distinct_cards = [
        IdeaCard(
            card_id="d1",
            title="Alpha Spectral Walsh-Hadamard Sketching",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="walsh hadamard orthogonal spectral projection",
            experiment_outline="Exp",
            scores={"overall_score": 8.0},
        ),
        IdeaCard(
            card_id="d2",
            title="Beta Quantum Annealing Compiler",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="ising spin hamiltonian adiabatic scheduling",
            experiment_outline="Exp",
            scores={"overall_score": 7.5},
        ),
        IdeaCard(
            card_id="d3",
            title="Gamma Formal Lean Theorem Prover",
            research_question="RQ",
            motivation_and_gap="Gap",
            core_method="dependent type tactic synthesis search",
            experiment_outline="Exp",
            scores={"overall_score": 5.0},  # below threshold 6.5
        ),
    ]
    metrics = await compute_set_metrics(
        distinct_cards,
        embeddings_client=rt_ordered.embeddings,
        quality_threshold=6.5,
        sim_threshold=0.75,
    )
    assert metrics.num_items == 3
    assert metrics.vendi_score > 2.5
    assert metrics.yield_count == 2
    assert metrics.yield_indices == [0, 1]
    assert metrics.intra_set_distinctness > 0.75
    await rt_ordered.aclose()


# ---------------------------------------------------------------------------
# 4. vLLM 0.33 message.reasoning & length-truncation repair fallback tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_033_reasoning_field_and_length_repair_fallback() -> None:
    class SimpleModel(BaseModel):
        answer: str

    recorded_kwargs: list[dict[str, Any]] = []

    class TruncatingThenRecoveringClient:
        def __init__(self) -> None:
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> SimpleNamespace:
            self.calls += 1
            recorded_kwargs.append(kwargs)
            if self.calls == 1:
                # Truncated due to long reasoning without final JSON
                return _make_chat_resp(
                    "",
                    reasoning="Very long thinking chain from vLLM 0.33 message.reasoning...",
                    finish_reason="length",
                )
            if self.calls == 2:
                return _make_chat_resp("{broken json", reasoning="Still thinking", finish_reason="length")
            # Final repair turn should receive chat_template_kwargs.enable_thinking=False
            return _make_chat_resp('{"answer": "recovered"}', finish_reason="stop")

    fake = TruncatingThenRecoveringClient()
    gw = AsyncLLMGateway(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="Qwen3.8-27B-FP8", extract_reasoning_trace=True)
        ),
        clients={"default": fake},
    )
    state = ideakit.IdeationState(topic="Reasoning safeguard")
    out = await gw.agenerate_structured(
        [{"role": "user", "content": "Return JSON"}],
        SimpleModel,
        state=state,
        max_repair_retries=2,
    )
    assert out.answer == "recovered"
    assert len(state.reasoning_traces) >= 1
    assert "vLLM 0.33 message.reasoning" in state.reasoning_traces[0].reasoning_text
    assert recorded_kwargs[-1].get("extra_body") == {"chat_template_kwargs": {"enable_thinking": False}}


# ---------------------------------------------------------------------------
# 5. Full CLI offline tests (operators, methods, run, eval, arena)
# ---------------------------------------------------------------------------


def test_cli_operators_methods_run_eval_and_arena(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_mod,
        "_create_runtime",
        lambda cfg: _build_eval_runtime(tmp_path / "cli_rt", fake_openai=EvalFakeOpenAI()),
    )
    runner = CliRunner()

    res_ops = runner.invoke(cli_mod.app, ["operators"])
    assert res_ops.exit_code == 0
    assert "flat_literature_retriever" in res_ops.output
    assert "swiss_tournament_ranker" in res_ops.output

    res_methods = runner.invoke(cli_mod.app, ["methods"])
    assert res_methods.exit_code == 0
    assert "stanford_ideator" in res_methods.output

    run_json = tmp_path / "run_out.json"
    res_run = runner.invoke(
        cli_mod.app,
        [
            "run",
            "-t",
            "Adaptive test-time compute",
            "-m",
            "vanilla",
            "-n",
            "2",
            "-o",
            str(run_json),
        ],
    )
    assert res_run.exit_code == 0
    assert run_json.exists()
    loaded_run = IdeationResult.model_validate_json(run_json.read_text(encoding="utf-8"))
    assert len(loaded_run.proposals) >= 1

    eval_json = tmp_path / "eval_out.json"
    res_eval = runner.invoke(
        cli_mod.app,
        [
            "eval",
            "-i",
            str(run_json),
            "--mode",
            "all",
            "-o",
            str(eval_json),
        ],
    )
    assert res_eval.exit_code == 0
    assert eval_json.exists()
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert "innoeval" in eval_payload and "treepopper" in eval_payload and "set_metrics" in eval_payload

    arena_json = tmp_path / "arena_out.json"
    res_arena = runner.invoke(
        cli_mod.app,
        [
            "arena",
            "-t",
            "Adaptive test-time compute",
            "--methods",
            "vanilla,bon_rag",
            "-n",
            "2",
            "-o",
            str(arena_json),
        ],
    )
    assert res_arena.exit_code == 0
    assert arena_json.exists()
    arena_payload = json.loads(arena_json.read_text(encoding="utf-8"))
    assert arena_payload["total_matches"] >= 1
