"""Example 03: Multi-method Double-Blind Arena, InnoEval + TreePopper Audit & Temporal Backtest Config."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ideakit
from ideakit import (
    CSResearchProposal,
    EndpointConfig,
    IdeaKitConfig,
    RuntimeModelRouting,
    RuntimeResources,
    build_backtest_config,
)
from ideakit.backends.cache import SQLiteCache
from ideakit.backends.embeddings import UnifiedEmbeddingClient
from ideakit.backends.literature import UnifiedLiteratureClient
from ideakit.backends.llm import AsyncLLMGateway


def _build_mock_runtime() -> RuntimeResources:
    cache = SQLiteCache("/tmp/ideakit_examples/ex03_cache.sqlite3")

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            prompt = str(kwargs["messages"][-1]["content"])
            if "winners" in prompt or "Compare two anonymized proposals" in prompt:
                payload = {
                    "winners": {
                        "overall": "A",
                        "novelty": "A",
                        "soundness": "TIE",
                        "feasibility": "A",
                        "significance": "A",
                    },
                    "rationale": "Proposal A provides concrete falsifiable ablations.",
                }
            elif "POPPER" in prompt:
                payload = {
                    "falsification_risk_score": 3.2,
                    "execution_readiness_score": 8.4,
                    "fatal_premise_flaws": [],
                    "mvp_audit_verdict": "Pilot experiment cleanly falsifies main hypothesis.",
                }
            elif "TreeReview Root Question" in prompt or "leaf sub-questions" in prompt:
                payload = {
                    "questions": [
                        {
                            "question": "Does adaptive verifier depth generalize under domain shift?",
                            "status": "verified",
                            "evidence_or_probe": "Cross-benchmark calibration curve included.",
                        }
                    ]
                }
            elif "ImpactAreaChair" in prompt:
                payload = {"significance": 8.2, "clarity": 8.5, "summary": "Well-scoped contribution."}
            else:
                payload = {"score": 8.1, "summary": "Solid novelty and feasibility."}
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=50, completion_tokens=40),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    routing = RuntimeModelRouting(
        default_llm=EndpointConfig(provider="vllm", model="mock-critic", temperature=0.0),
        embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
    )
    lit = UnifiedLiteratureClient(cache=cache)

    async def _empty_lit(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    lit.search_papers = _empty_lit  # type: ignore[method-assign]
    lit.search_github = _empty_lit  # type: ignore[method-assign]
    return RuntimeResources(
        cache=cache,
        llm=AsyncLLMGateway(routing=routing, cache=cache, clients={"default": fake_client, "cheap": fake_client, "critic": fake_client}),
        embeddings=UnifiedEmbeddingClient(endpoint=routing.embedding, cache=cache),
        literature=lit,
    )


async def run_example(*, config_path: Path | None = None, mock: bool = False) -> None:
    backtest_cfg = build_backtest_config(
        cutoff_date="2024-06-01",
        protocol="liveideabench",
        base_config=IdeaKitConfig.from_yaml(config_path) if config_path else None,
    )
    assert backtest_cfg.literature.cutoff_date == "2024-06-01"

    topic = "Adaptive test-time compute allocation for reasoning LLMs"
    sample_submissions = {
        "stanford_ideator": [
            CSResearchProposal(
                proposal_id="p_st_1",
                title="Uncertainty-Gated Rollout Pruning",
                research_question="Can step-level entropy gate test-time tree search width?",
                sota_bottleneck_analysis="Fixed beam search wastes rollouts on solved prefixes.",
                formal_method_design="Monitor token entropy normalized over top-5 logits to prune early.",
                mvp_pilot_experiment="Compare pass@1 vs tokens on MATH-500 subset.",
            )
        ],
        "vanilla": [
            CSResearchProposal(
                proposal_id="p_van_1",
                title="Best-of-N Reranking Prompt",
                research_question="Does sampling N times improve math accuracy?",
                sota_bottleneck_analysis="Single pass suffers variance.",
                formal_method_design="Generate N samples and score with ORM.",
                mvp_pilot_experiment="Run Best-of-8 on GSM8K.",
            )
        ],
    }

    if mock:
        rt = _build_mock_runtime()
        try:
            leaderboard = await ideakit.aarena(
                topic,
                submissions=sample_submissions,
                runtime=rt,
                swap_positions=True,
            )
            eval_report = await ideakit.aevaluate(
                sample_submissions["stanford_ideator"],
                topic=topic,
                mode="all",
                runtime=rt,
            )
        finally:
            await rt.aclose()
    else:
        leaderboard = await ideakit.aarena(
            topic,
            submissions=sample_submissions,
            config=backtest_cfg,
            swap_positions=True,
        )
        eval_report = await ideakit.aevaluate(
            sample_submissions["stanford_ideator"],
            topic=topic,
            mode="all",
            config=backtest_cfg,
        )

    print("Arena Top Entry:", leaderboard.entries[0].method, f"Elo={leaderboard.entries[0].overall_elo:.2f}")
    print("Set Metrics:", eval_report["set_metrics"])


def main() -> None:
    parser = argparse.ArgumentParser(description="IdeaKit Arena, Evaluation & Backtest Example")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument("--mock", action="store_true", help="Run offline deterministic check.")
    args = parser.parse_args()
    asyncio.run(run_example(config_path=args.config, mock=args.mock))


if __name__ == "__main__":
    main()
