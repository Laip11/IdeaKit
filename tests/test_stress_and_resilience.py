"""Milestone 5 stress, concurrency, chaos/boundary resilience, DX, packaging, and example tests."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, Field
from typer.testing import CliRunner

import ideakit
from ideakit import (
    BudgetConfig,
    CitationChain,
    ConceptGraph,
    CSResearchProposal,
    EndpointConfig,
    IdeaCard,
    IdeaKitConfig,
    PaperPool,
    RuntimeModelRouting,
    RuntimeResources,
    ScholarGraph,
    cli,
    compute_set_metrics,
    list_methods,
    list_operators,
)
from ideakit.backends.cache import SQLiteCache
from ideakit.backends.embeddings import UnifiedEmbeddingClient
from ideakit.backends.literature import UnifiedLiteratureClient
from ideakit.backends.llm import (
    AsyncLLMGateway,
    extract_json_text,
    extract_reasoning_and_clean,
    parse_and_validate_json,
    repair_json_string,
)
from ideakit.core.coercion import (
    as_clean_str,
    coerce_compute_tier,
    coerce_float_in_range,
    coerce_question_status,
    coerce_winner,
)
from ideakit.core.state import IdeationState
from ideakit.eval.arena_metrics import IdeationArena
from ideakit.operators.selector_ops import (
    ClusterRepresentativeSelector,
    CosineDeduplicator,
    PairwiseEloRanker,
    SwissTournamentRanker,
    YieldMISSelector,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StrictDemoModel(BaseModel):
    title: str
    score: float = Field(ge=0.0, le=10.0)
    tags: list[str] = Field(default_factory=list)


def _build_chaos_mock_runtime(tmp_path: Path) -> RuntimeResources:
    """Build an offline RuntimeResources returning 0 papers and handling all 19 methods."""
    cache = SQLiteCache(tmp_path / "chaos_cache.sqlite3")
    call_counter = {"n": 0}

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            call_counter["n"] += 1
            idx = call_counter["n"]
            prompt = str(kwargs["messages"][-1]["content"])

            if "Compare Candidate A and Candidate B" in prompt or "Judge which cross-disciplinary" in prompt:
                payload: dict[str, Any] = {"winner": "Proposal A", "rationale": "Stronger."}
            elif "Compare two anonymized proposals" in prompt:
                payload = {
                    "winners": {"overall": "Proposal A", "novelty": "A", "soundness": "Draw", "feasibility": "A", "significance": "B"},
                    "rationale": "Synergy test.",
                }
            elif "Evaluate candidate IdeaCard for Quality-Diversity" in prompt:
                payload = {
                    "rigor_score": "85%",
                    "paradigm": "systems",
                    "compute_tier": "1x24GB",
                    "critique": "Solid niche candidate.",
                }
            elif "Audit this IdeaCard ruthlessly" in prompt:
                payload = {"pattern_audit_score": "8/10", "flaw_findings": "Missing compute ablation", "remediation": "Add table"}
            elif "Evaluate novelty collision risk" in prompt:
                payload = {"novelty_score": "8.4", "is_collision": "false", "overlap_explanation": "Distinct"}
            elif "Review this research IdeaCard on ResearchAgent's 5 criteria" in prompt:
                payload = {"clarity": "8/10", "relevance": "4.5", "originality": "4.2", "feasibility": "4.0", "significance": "4.3", "feedback": "Good"}
            elif "Evaluate whether the following hypothesis card explains each empirical observation" in prompt:
                payload = {"verdicts": [{"obs_id": "syn_obs_1_1", "explained": "true"}], "notes": "Consistent."}
            elif "Synthesize" in prompt and "empirical observations" in prompt:
                payload = {
                    "observations": [
                        {"input_context": "64k horizon", "observed_behavior": "accuracy drops 15%", "metric_or_error": "EM=-15%"}
                    ]
                }
            elif "Select up to" in prompt and "pattern_id" in prompt:
                payload = {"selected_pattern_ids": ["lossy_state_kv_compression", "test_time_dynamic_compute"], "diagnosed_bottleneck": "Memory bottleneck"}
            elif "Decompose/deepen existing seeds into `refined_seeds`" in prompt:
                payload = {
                    "refined_seeds": [{"seed_id": "s1", "title": f"Refined Seed {idx}", "core_insight": "Insight"}],
                    "new_seeds": [{"title": f"Novel Gap Seed {idx}", "bottleneck": "Gap", "core_insight": "New core"}],
                }
            elif "set discard=true ONLY if" in prompt:
                payload = {"refined_title": f"Refined Title {idx}", "refined_method": f"Refined Method {idx}", "reflection_note": "Verified", "discard": "false"}
            elif "Active Swarm Role:" in prompt:
                payload = {
                    "role_summary": f"Role step {idx}",
                    "title": f"Swarm Idea {idx}",
                    "research_question": "How to couple multi-hop concepts?",
                    "motivation_and_gap": "Existing paths stay isolated.",
                    "core_method": f"Swarm mechanism {idx}",
                    "experiment_outline": "Controlled ablation across hops.",
                }
            elif "VirSci Intra-Team Discussion" in prompt:
                payload = {
                    "synthesis": f"Team synthesis {idx}",
                    "proposed_title": f"VirSci Team Concept {idx}",
                    "core_mechanism": f"Team mechanism {idx}",
                    "experiment_plan": "Benchmark on reasoning suites.",
                }
            elif "External Reviewer Panel:" in prompt:
                payload = {"review_score": "8.2", "critique": "Strong synergy.", "revised_method": f"Revised team method {idx}"}
            elif "[FSM State:" in prompt:
                payload = {
                    "summary": f"FSM step summary {idx}",
                    "review_score": "8/10",
                    "cards": [
                        {"title": f"FSM Card {idx}", "core_method": f"FSM method {idx}", "experiment_outline": "Run pilot"},
                        {"title": f"FSM Card {idx}b", "core_method": f"FSM method {idx}b", "experiment_outline": "Run ablation"},
                    ],
                }
            elif "Beam Level" in prompt and "candidate branches in `branches`" in prompt:
                payload = {
                    "branches": [
                        {"title": f"Beam Branch {idx}A", "core_method": f"Hierarchical op {idx}A"},
                        {"title": f"Beam Branch {idx}B", "core_method": f"Hierarchical op {idx}B"},
                    ]
                }
            elif "Evaluate Beam Level" in prompt:
                payload = {"score": "82%", "rationale": "Coherent hierarchy."}
            elif "Evaluate MCTS node" in prompt or "Evaluate FlowPIE node" in prompt:
                payload = {"reward": "8.5", "novelty": "0.85", "feasibility": "80%", "rigor": 0.88, "critique": "Strong path."}
            elif "Formulate a targeted literature search query" in prompt:
                payload = {"query": "adaptive rollout verification bounds", "target_weakness": "rigor"}
            elif (
                "Review and strengthen the experimental protocol" in prompt
                or "differential novelty mutation" in prompt
                or "Repair weak dimensions of this IdeaCard" in prompt
                or "STRICTLY preserving its Protected Novel Core" in prompt
            ):
                payload = {"core_method": f"Mutated method {idx}", "experiment_outline": "Ablated baseline matrix", "review_summary": "Hardened."}
            elif "Promote this winning IdeaCard into a top-venue CSResearchProposal" in prompt:
                payload = {
                    "title": f"Hardened Proposal {idx}",
                    "research_question": f"Can mechanism {idx} overcome resource bottlenecks?",
                    "sota_bottleneck_analysis": "Prior baselines fail under zero-literature or extreme regimes.",
                    "formal_method_design": f"Formal unified algorithm #{idx} with convergence guarantee.",
                    "datasets_and_metrics": ["MATH-500 (Pass@1)", "GSM8K"],
                    "strong_baselines": ["Direct CoT", "Best-of-N"],
                    "ablation_matrix": ["w/o core mechanism"],
                    "mvp_pilot_experiment": f"Pilot test #{idx} on 200 examples.",
                    "compute_tier": "1x24GB",
                    "risk_factors_and_limitations": "Sensitive to calibration temperature.",
                }
            elif "Mutate/synthesize" in prompt and "candidate IdeaCards" in prompt:
                payload = {
                    "candidates": [
                        {
                            "title": f"QD Candidate {idx}A",
                            "research_question": "How to diversify Pareto elites?",
                            "motivation_and_gap": "Single-objective collapse.",
                            "core_method": f"QD Niche Method {idx}A",
                            "experiment_outline": "MAP-Elites coverage curve.",
                        }
                    ]
                }
            elif "Expand this IdeaSeed into a rigorous 5-field IdeaCard" in prompt or "Synthesize an improved child IdeaCard" in prompt or "stronger child IdeaCard" in prompt or "Frontier Crossover" in prompt:
                payload = {
                    "title": f"Structured Card {idx}",
                    "research_question": f"How does mechanism {idx} improve reasoning?",
                    "motivation_and_gap": "Current baselines stall on long trajectories.",
                    "core_method": f"Adaptive control law #{idx}",
                    "experiment_outline": "Controlled benchmark with strong baselines.",
                }
            elif "Team discussion outcome" in prompt or "Problem -> Method -> Experiment" in prompt or "history_conditioned" in prompt or "Previously proposed ideas" in prompt or "unexplained counterexample" in prompt.lower() or "Cross-cluster high-potential bridging" in prompt or "Draft 1-2 complete IdeaCards" in prompt:
                payload = {
                    "cards": [
                        {
                            "title": f"Batch Card {idx}A",
                            "research_question": "RQ A",
                            "motivation_and_gap": "Gap A",
                            "core_method": f"Core A {idx}",
                            "experiment_outline": "Exp A",
                            "prior_probability": 0.65,
                        },
                        {
                            "title": f"Batch Card {idx}B",
                            "research_question": "RQ B",
                            "motivation_and_gap": "Gap B",
                            "core_method": f"Core B {idx}",
                            "experiment_outline": "Exp B",
                            "prior_probability": 0.35,
                        },
                    ],
                }
            elif "academic search queries" in prompt or "NEW, previously unexecuted search queries" in prompt:
                payload = {"queries": [f"query {idx}a", f"query {idx}b"]}
            else:
                payload = {
                    "seeds": [
                        {
                            "title": f"Seed Hypothesis {idx}A",
                            "bottleneck": "Compute saturation under long horizons.",
                            "core_insight": f"Mechanism {idx}A allocates step-level verification dynamically.",
                            "prior_probability": "60%",
                        },
                        {
                            "title": f"Seed Hypothesis {idx}B",
                            "bottleneck": "Lack of uncertainty calibration across rollouts.",
                            "core_insight": f"Mechanism {idx}B prunes degenerate paths via entropy bounds.",
                            "prior_probability": "0.4",
                        },
                    ]
                }

            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(payload),
                            reasoning_content=f"Trace reasoning step {idx}",
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=25),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    routing = RuntimeModelRouting(
        default_llm=EndpointConfig(provider="vllm", model="mock-qwen", temperature=0.0),
        embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
    )
    llm = AsyncLLMGateway(
        routing=routing,
        cache=cache,
        clients={"default": fake_client, "cheap": fake_client, "critic": fake_client},
    )
    embeddings = UnifiedEmbeddingClient(endpoint=routing.embedding, cache=cache)
    lit = UnifiedLiteratureClient(cache=cache)

    async def _zero_papers(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    lit.search_papers = _zero_papers  # type: ignore[method-assign]
    lit.search_github = _zero_papers  # type: ignore[method-assign]
    return RuntimeResources(cache=cache, llm=llm, embeddings=embeddings, literature=lit)


@pytest.mark.asyncio
async def test_sqlite_cache_200_concurrent_coroutines_zero_locks(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrent_stress.sqlite3"
    cache_a = SQLiteCache(db_file)
    cache_b = SQLiteCache(db_file)
    try:
        async def _worker(i: int) -> None:
            target_cache = cache_a if i % 2 == 0 else cache_b
            key = f"stress_key_{i % 40}"
            ok = target_cache.set("llm_cache", key, {"idx": i, "payload": "x" * 64}, ttl=60.0 if i % 5 else 0.001)
            assert ok is True
            await asyncio.sleep(0)
            _ = target_cache.get("llm_cache", key)
            if i % 10 == 0:
                target_cache.purge_expired("llm_cache")

        await asyncio.gather(*(_worker(i) for i in range(200)))
        assert cache_a.is_available
        assert cache_b.is_available
        assert cache_a.set("llm_cache", "final_probe", {"ok": True})
        assert cache_b.get("llm_cache", "final_probe") == {"ok": True}
    finally:
        cache_a.close()
        cache_b.close()


@pytest.mark.asyncio
async def test_zero_paper_starvation_all_structures_and_19_methods(tmp_path: Path) -> None:
    # 1. All 4 in-memory knowledge structures tolerate empty paper list
    pool = PaperPool.from_papers([])
    assert pool.all_papers() == []
    chain = CitationChain.build_from_papers([])
    assert chain.links == []
    cg = ConceptGraph.build_from_papers([])
    assert cg.find_bridging_concept_pairs() == []
    # Also test sparse zero-edge ConceptGraph fallback
    cg.concepts.update({"KV Compression", "Entropy Bounds", "Speculative Decoding"})
    pairs = cg.find_bridging_concept_pairs(top_k=3)
    assert len(pairs) >= 1
    sg = ScholarGraph.build_from_papers([])
    assert sg.scholars == {}

    # 2. All 19 built-in registered methods complete cleanly with 0 papers returned
    rt = _build_chaos_mock_runtime(tmp_path)
    cfg = IdeaKitConfig(budget=BudgetConfig(preset="thorough", max_llm_calls=200, max_total_tokens=2_000_000))
    specs = [s for s in list_methods() if s.venue != "UnitTest"]
    assert len(specs) == 19
    try:
        for spec in specs:
            res = await ideakit.agenerate(
                "Zero-paper resilience benchmark topic",
                method=spec.name,
                config=cfg,
                runtime=rt,
                num_ideas=1,
            )
            assert len(res.proposals) >= 1, f"Method '{spec.name}' produced empty proposals on 0 papers"
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_single_card_and_odd_card_edge_cases(tmp_path: Path) -> None:
    rt = _build_chaos_mock_runtime(tmp_path)
    try:
        def _mk_card(cid: str, title: str) -> IdeaCard:
            return IdeaCard(
                card_id=cid,
                title=title,
                research_question="RQ?",
                motivation_and_gap="Gap.",
                core_method=f"Method {title}",
                experiment_outline="Exp.",
                scores={"rigor_score": 0.9},
            )

        # Single card through every selector
        single_state = IdeationState(topic="Single card edge", num_ideas=1).bind_runtime(rt)
        single_state.cards = [_mk_card("c1", "Solo Concept")]
        for op in (
            CosineDeduplicator(threshold=0.8),
            ClusterRepresentativeSelector(k=1),
            SwissTournamentRanker(rounds=3),
            PairwiseEloRanker(rounds=2),
            YieldMISSelector(quality_threshold=0.5),
        ):
            single_state = await op.arun(single_state)
        assert len(single_state.cards) == 1

        # Odd 3 cards in PairwiseEloRanker (verifies bye rotation without crash)
        odd_state = IdeationState(topic="Odd card Elo", num_ideas=2).bind_runtime(rt)
        odd_state.cards = [_mk_card("c1", "Alpha"), _mk_card("c2", "Beta"), _mk_card("c3", "Gamma")]
        odd_state = await PairwiseEloRanker(rounds=3).arun(odd_state)
        assert len(odd_state.cards) == 3
        assert all("elo_rating" in c.scores for c in odd_state.cards)

        # compute_set_metrics on 1 item -> Vendi Score == 1.0, IDI == 0.0
        prop = CSResearchProposal(
            proposal_id="p1",
            title="Solo Proposal",
            research_question="RQ",
            sota_bottleneck_analysis="Gap",
            formal_method_design="Method",
            mvp_pilot_experiment="Exp",
        )
        sm = await compute_set_metrics([prop], embeddings_client=rt.embeddings)
        assert sm.vendi_score == pytest.approx(1.0)
        assert sm.intra_set_distinctness == pytest.approx(0.0)
        assert sm.num_items == 1

        # Arena on single-card submissions and single method
        board_two = await IdeationArena(swap_positions=True).arun(
            "Solo Arena",
            submissions={"m1": [prop], "m2": [prop]},
            runtime=rt,
        )
        assert board_two.total_matches == 1
        assert len(board_two.entries) == 2

        board_one = await IdeationArena().arun(
            "One Method Arena",
            submissions={"only_m": [prop]},
            runtime=rt,
        )
        assert board_one.total_matches == 0
        assert board_one.entries[0].overall_elo == pytest.approx(1000.0)
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_chaos_dirty_outputs_coercion_and_http_429_502_retries(tmp_path: Path) -> None:
    # 1. Unclosed <think> and unclosed markdown JSON fence with dangling key/trailing comma
    dirty_text = (
        '```json\n{"title": "Truncated Think $\\alpha + \\underline{x} + \\u03b1$", "score": 8.5, "tags": ["a", ], "dangling":\n'
        "<think>unfinished chain of thought never closed"
    )
    cleaned, reasoning = extract_reasoning_and_clean(dirty_text)
    assert "<think>" not in cleaned
    assert "unfinished chain of thought" in reasoning

    # Also verify unescaped single backslashes inside JSON (LaTeX \alpha / \underline) repair cleanly
    latex_json = '{"title": "Loss \\alpha + \\underline{x} + \\u03b1", "score": 8.5, "tags": ["a", ], "dangling":'
    repaired_latex = repair_json_string(latex_json)
    parsed_latex = parse_and_validate_json(repaired_latex, _StrictDemoModel)
    assert "alpha" in parsed_latex.title and "underline" in parsed_latex.title

    extracted = extract_json_text(dirty_text)
    repaired = repair_json_string(extracted)
    parsed = parse_and_validate_json(repaired, _StrictDemoModel)
    assert "Truncated Think" in parsed.title
    assert parsed.score == pytest.approx(8.5)
    assert parsed.tags == ["a"]

    # 2. Deterministic coercion helpers
    assert coerce_float_in_range("8/10", 1.0, 10.0, default=5.0) == pytest.approx(8.0)
    assert coerce_float_in_range("8/10", 1.0, 5.0, default=3.0) == pytest.approx(4.0)
    assert coerce_float_in_range("85%", 0.0, 1.0, default=0.5, allow_rescaling_to_unit=True) == pytest.approx(0.85)
    assert coerce_float_in_range("8.5", 0.0, 1.0, default=0.5, allow_rescaling_to_unit=True) == pytest.approx(0.85)
    assert coerce_compute_tier("1x RTX 4090 24GB") == "consumer_1x24g"
    assert coerce_compute_tier("Multi-node H100 cluster") == "cluster_multi_node"
    assert coerce_winner("Proposal A") == "A"
    assert coerce_winner("Draw") == "TIE"
    assert coerce_question_status("Confirmed & valid") == "verified"
    assert coerce_question_status("Refuted premise") == "falsified"
    assert as_clean_str(["x", "y"]) == "x; y"

    # 3. HTTP 429 & 502 transient fault storm recovery via tenacity
    attempts = {"count": 0}
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")

    class _StormCompletions:
        async def create(self, **kwargs: Any) -> Any:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise httpx.HTTPStatusError("rate limited", request=req, response=httpx.Response(429, request=req))
            if attempts["count"] == 2:
                raise httpx.HTTPStatusError("bad gateway", request=req, response=httpx.Response(502, request=req))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"title": "Recovered", "score": 9.0, "tags": ["ok"]}'),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
            )

    cache = SQLiteCache(tmp_path / "storm_cache.sqlite3")
    gateway = AsyncLLMGateway(
        routing=RuntimeModelRouting(default_llm=EndpointConfig(provider="vllm", model="mock", temperature=0.0)),
        cache=cache,
        clients={"default": SimpleNamespace(chat=SimpleNamespace(completions=_StormCompletions()))},
        retry_min_wait=0.01,
        retry_max_wait=0.05,
        max_retries=4,
    )
    try:
        out = await gateway.agenerate_structured([{"role": "user", "content": "Test storm"}], _StrictDemoModel)
        assert attempts["count"] == 3
        assert out.title == "Recovered"
        assert EndpointConfig(model="m").request_timeout == pytest.approx(300.0)
        assert gateway.timeout == pytest.approx(300.0)
    finally:
        await gateway.aclose()
        cache.close()


def test_dx_progress_callback_save_traces_and_clean_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. ideakit root logger has NullHandler and does not attach root handlers
    pkg_logger = logging.getLogger("ideakit")
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

    # 2. CLI `ideakit run --quiet --save-traces` records traces & metadata without crashing
    rt = _build_chaos_mock_runtime(tmp_path)
    monkeypatch.setattr(cli, "_create_runtime", lambda cfg: rt)

    out_path = tmp_path / "run_with_traces.json"
    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "run",
            "-t",
            "Test-time scaling",
            "-m",
            "vanilla",
            "-n",
            "1",
            "--save-traces",
            "--quiet",
            "-o",
            str(out_path),
        ],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(saved["proposals"]) == 1
    assert saved["reasoning_trace_count"] >= 1
    assert len(saved["reasoning_traces"]) == saved["reasoning_trace_count"]
    assert isinstance(saved["run_metadata"], dict)


def test_packaging_wheel_clean_tmp_import_and_mock_examples(tmp_path: Path) -> None:
    # 1. Verify license and PEP 561 py.typed exist
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "src" / "ideakit" / "py.typed").is_file()
    assert len(list_methods()) >= 19
    assert len(list_operators()) >= 50

    # 2. Build wheel cleanly without touching environment packages & inspect wheel archive
    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(wheel_dir), str(REPO_ROOT)],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(wheel_dir.glob("ideakit-1.0.0-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
    assert "ideakit/py.typed" in names
    for pkg in ("core", "backends", "operators", "methods", "eval"):
        assert any(n.startswith(f"ideakit/{pkg}/") for n in names)
    assert not any(".ideakit_cache" in n or n.startswith("tests/") for n in names)

    # 3. Verify clean import outside repo root (cwd=/tmp, no PYTHONPATH pointing to repo)
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ideakit; "
                "assert ideakit.__version__ == '1.0.0'; "
                "assert len(ideakit.list_methods()) == 19; "
                "assert len(ideakit.list_operators()) == 50"
            ),
        ],
        cwd="/tmp",
        env=clean_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    # 4. Execute every example script with `--mock` to catch schema or API drift
    example_scripts = sorted((REPO_ROOT / "examples").glob("*.py"))
    assert len(example_scripts) == 3
    for script in example_scripts:
        ex_res = subprocess.run(
            [sys.executable, str(script), "--mock"],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        assert ex_res.returncode == 0
