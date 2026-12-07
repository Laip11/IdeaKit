"""Example 01: 60-second quickstart with local vLLM (single-port local_ngram) or Cloud APIs."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ideakit
from ideakit import EndpointConfig, IdeaKitConfig, RuntimeModelRouting, RuntimeResources
from ideakit.backends.cache import SQLiteCache
from ideakit.backends.embeddings import UnifiedEmbeddingClient
from ideakit.backends.literature import UnifiedLiteratureClient
from ideakit.backends.llm import AsyncLLMGateway


def _build_offline_mock_runtime(tmp_dir: Path) -> RuntimeResources:
    """Create a deterministic zero-network RuntimeResources for offline verification."""
    cache = SQLiteCache(tmp_dir / "ex01_cache.sqlite3")

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            user_text = str(kwargs["messages"][-1]["content"])
            if "Rank" in user_text or "Compare Candidate" in user_text:
                payload = {"winner": "A", "rationale": "Stronger falsifiable mechanism."}
            elif "CSResearchProposal" in user_text:
                payload = {
                    "title": "Salient-Block Quantized KV-Cache with Residual Compensation",
                    "research_question": "How to halve KV-cache memory during long-horizon reasoning without entropy collapse?",
                    "sota_bottleneck_analysis": "Uniform KV eviction drops late-step backtracking anchors.",
                    "formal_method_design": "Keep top-k attention sinks + 2-bit residual block quantization.",
                    "datasets_and_metrics": ["AIME-2024 (Pass@1)", "GSM8K-Long (Mem MB)"],
                    "strong_baselines": ["StreamingLLM", "H2O"],
                    "ablation_matrix": ["w/o residual compensation"],
                    "mvp_pilot_experiment": "Evaluate Pass@1 delta at 16k tokens on Qwen3.5-9B.",
                    "compute_tier": "consumer_1x24g",
                    "risk_factors_and_limitations": ["Quantization kernel overhead at batch=1."],
                }
            elif "IdeaCard" in user_text:
                payload = {
                    "title": "Salient-Block Quantized KV-Cache",
                    "research_question": "How to compress reasoning KV-cache cleanly?",
                    "motivation_and_gap": "Reasoning rollouts blow up KV memory.",
                    "core_method": "Residual error-feedback KV block quantization.",
                    "experiment_outline": "Measure Pass@1 vs KV memory budget.",
                }
            else:
                payload = {
                    "queries": ["KV cache compression reasoning", "attention sink eviction"],
                    "seeds": [
                        {
                            "title": "Residual-Compensated KV Quantization",
                            "bottleneck": "Eviction loses rare backtracking tokens.",
                            "core_insight": "Compress rather than drop medium-saliency blocks with residual feedback.",
                            "prior_probability": 0.6,
                        },
                        {
                            "title": "Step-Boundary KV Checkpointing",
                            "bottleneck": "Linear KV growth across verified steps.",
                            "core_insight": "Merge verified intermediate reasoning trace states into summary vectors.",
                            "prior_probability": 0.4,
                        },
                    ],
                }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=64, completion_tokens=48),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    routing = RuntimeModelRouting(
        default_llm=EndpointConfig(provider="vllm", model="mock-qwen", temperature=0.0),
        embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512"),
    )
    llm = AsyncLLMGateway(routing=routing, cache=cache, clients={"default": fake_client, "cheap": fake_client, "critic": fake_client})
    embeddings = UnifiedEmbeddingClient(endpoint=routing.embedding, cache=cache)
    lit = UnifiedLiteratureClient(cache=cache)

    async def _mock_search(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    lit.search_papers = _mock_search  # type: ignore[method-assign]
    return RuntimeResources(cache=cache, llm=llm, embeddings=embeddings, literature=lit)


async def run_example(*, config_path: Path | None = None, mock: bool = False) -> None:
    topic = "KV-cache compression for long-horizon reasoning agents"
    if mock:
        rt = _build_offline_mock_runtime(Path("/tmp/ideakit_examples"))
        try:
            result = await ideakit.agenerate(
                topic,
                method="stanford_ideator",
                runtime=rt,
                num_ideas=2,
                use_verbalized_sampling=True,
                on_step=lambda step, st: print(f"  [step] {step} (llm_calls={st.ledger.llm_calls})"),
            )
        finally:
            await rt.aclose()
    else:
        cfg = IdeaKitConfig.from_yaml(config_path) if config_path else IdeaKitConfig(
            routing=RuntimeModelRouting(
                default_llm=EndpointConfig(
                    provider="vllm",
                    model="Qwen3.5-9B",
                    base_url="http://127.0.0.1:9015/v1",
                    max_tokens=8192,
                ),
                embedding=EndpointConfig(provider="local_ngram", model="local-ngram-512", base_url=None),
            )
        )
        result = await ideakit.agenerate(
            topic,
            method="stanford_ideator",
            config=cfg,
            num_ideas=2,
            use_verbalized_sampling=True,
        )

    print(f"Method: {result.method} | Proposals: {len(result.proposals)} | Ledger: {result.budget_summary}")
    for idx, prop in enumerate(result.proposals, start=1):
        print(f"  [{idx}] {prop.title} (tier={prop.compute_tier})")


def main() -> None:
    parser = argparse.ArgumentParser(description="IdeaKit Quickstart Example")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config (vLLM or Cloud API).")
    parser.add_argument("--mock", action="store_true", help="Run with offline deterministic mock runtime.")
    args = parser.parse_args()
    asyncio.run(run_example(config_path=args.config, mock=args.mock))


if __name__ == "__main__":
    main()
