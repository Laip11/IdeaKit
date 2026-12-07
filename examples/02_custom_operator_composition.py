"""Example 02: Register a custom `@register_operator` and compose `|` & `&` pipelines with `on_step`."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ideakit
from ideakit import (
    BaseOperator,
    EndpointConfig,
    IdeaKitConfig,
    IdeationState,
    RuntimeModelRouting,
    RuntimeResources,
    register_operator,
)
from ideakit.backends.cache import SQLiteCache
from ideakit.backends.embeddings import UnifiedEmbeddingClient
from ideakit.backends.literature import UnifiedLiteratureClient
from ideakit.backends.llm import AsyncLLMGateway
from ideakit.operators import (
    CardToProposalFinalizer,
    CosineDeduplicator,
    DirectProposer,
    FlatLiteratureRetriever,
    SeedToCardExpander,
)


@register_operator("vram_constraint_filter")
class VRAMConstraintFilter(BaseOperator):
    """Filter out cluster-scale experiments when targeting single-GPU lab deployments."""

    async def arun(self, state: IdeationState) -> IdeationState:
        filtered = [c for c in state.cards if "64x" not in c.experiment_outline.lower()]
        if filtered:
            state.cards = filtered
        return state


def _build_mock_runtime() -> RuntimeResources:
    cache = SQLiteCache("/tmp/ideakit_examples/ex02_cache.sqlite3")

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            prompt = str(kwargs["messages"][-1]["content"])
            if "CSResearchProposal" in prompt:
                payload = {
                    "title": "Single-GPU Structured Sparsity Controller",
                    "research_question": "Can online block-sparsity achieve 2x speedup on 1x24GB GPUs?",
                    "sota_bottleneck_analysis": "Dense KV and MLP sweeps saturate consumer VRAM bandwidth.",
                    "formal_method_design": "Dynamic top-k activation routing calibrated via Fisher saliency.",
                    "datasets_and_metrics": ["Wikitext-103 (PPL)", "Throughput (tok/s)"],
                    "strong_baselines": ["Magnitude Pruning", "Wanda"],
                    "ablation_matrix": ["w/o online calibration"],
                    "mvp_pilot_experiment": "Benchmark perplexity vs latency on RTX 4090.",
                    "compute_tier": "consumer_1x24g",
                    "risk_factors_and_limitations": ["Routing index overhead below 25% sparsity."],
                }
            elif "IdeaCard" in prompt:
                payload = {
                    "title": "Single-GPU Structured Sparsity Controller",
                    "research_question": "Can online block-sparsity run fast on 1x24GB GPUs?",
                    "motivation_and_gap": "Static pruning lags behind input-dependent routing.",
                    "core_method": "Online Fisher-calibrated block sparsity.",
                    "experiment_outline": "Run single-GPU RTX 4090 benchmark.",
                }
            else:
                payload = {
                    "seeds": [
                        {
                            "title": "Single-GPU Structured Sparsity Controller",
                            "bottleneck": "Dense inference starves VRAM bandwidth.",
                            "core_insight": "Input-conditioned block sparsity fitted on-the-fly.",
                        }
                    ]
                }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=40, completion_tokens=30),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    routing = RuntimeModelRouting(
        default_llm=EndpointConfig(provider="vllm", model="mock-model", temperature=0.0),
        embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
    )
    lit = UnifiedLiteratureClient(cache=cache)

    async def _empty_lit(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    lit.search_papers = _empty_lit  # type: ignore[method-assign]
    return RuntimeResources(
        cache=cache,
        llm=AsyncLLMGateway(routing=routing, cache=cache, clients={"default": fake_client, "cheap": fake_client, "critic": fake_client}),
        embeddings=UnifiedEmbeddingClient(endpoint=routing.embedding, cache=cache),
        literature=lit,
    )


async def run_example(*, config_path: Path | None = None, mock: bool = False) -> None:
    custom_pipeline = (
        FlatLiteratureRetriever()
        | (DirectProposer(mode="cot", num_candidates=1) & DirectProposer(mode="rag", num_candidates=1))
        | CosineDeduplicator(threshold=0.85)
        | SeedToCardExpander()
        | VRAMConstraintFilter()
        | CardToProposalFinalizer()
    )

    progress_log: list[str] = []

    def _track(step_name: str, state: IdeationState) -> None:
        progress_log.append(f"{step_name}(calls={state.ledger.llm_calls})")

    if mock:
        rt = _build_mock_runtime()
        try:
            result = await ideakit.agenerate(
                "Memory-efficient test-time scaling on single GPUs",
                pipeline=custom_pipeline,
                runtime=rt,
                num_ideas=2,
                on_step=_track,
            )
        finally:
            await rt.aclose()
    else:
        cfg = IdeaKitConfig.from_yaml(config_path) if config_path else IdeaKitConfig()
        result = await ideakit.agenerate(
            "Memory-efficient test-time scaling on single GPUs",
            pipeline=custom_pipeline,
            config=cfg,
            num_ideas=2,
            on_step=_track,
        )

    print(f"Pipeline '{result.method}' produced {len(result.proposals)} proposal(s).")
    print(f"Progress steps observed: {len(progress_log)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="IdeaKit Custom Operator Composition Example")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument("--mock", action="store_true", help="Run offline deterministic check.")
    args = parser.parse_args()
    asyncio.run(run_example(config_path=args.config, mock=args.mock))


if __name__ == "__main__":
    main()
