"""Standard baseline ideation methods (`vanilla` and compute-matched `bon_rag`)."""

from __future__ import annotations

from typing import Literal

from ideakit.core.engines import PipelineEngine
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_method
from ideakit.operators.evolution_ops import CardToProposalFinalizer, SeedToCardExpander
from ideakit.operators.grounding_ops import FlatLiteratureRetriever
from ideakit.operators.proposer_ops import DirectProposer, OvergenerateSeedProposer
from ideakit.operators.selector_ops import CosineDeduplicator, SwissTournamentRanker


@register_method(
    "vanilla",
    venue="Baseline",
    official_repo="built-in",
    engine_type="PipelineEngine",
    description="Standard direct baseline supporting zero_shot, cot, and rag modes.",
)
def build_vanilla(
    mode: Literal["zero_shot", "cot", "rag"] = "rag",
    num_candidates: int | None = None,
) -> BaseOperator:
    steps: list[BaseOperator] = []
    if mode == "rag":
        steps.append(FlatLiteratureRetriever())
    steps.extend(
        [
            DirectProposer(mode=mode, num_candidates=num_candidates),
            SeedToCardExpander(),
            CardToProposalFinalizer(),
        ]
    )
    return PipelineEngine(steps, name=f"vanilla_{mode}")


@register_method(
    "bon_rag",
    venue="Compute-Matched Baseline",
    official_repo="built-in",
    engine_type="PipelineEngine",
    description="Best-of-N RAG baseline with overgeneration, cosine deduplication, and Swiss ranking.",
)
def build_bon_rag(
    overgen_factor: int = 4,
    swiss_rounds: int = 3,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            OvergenerateSeedProposer(overgen_factor=overgen_factor),
            CosineDeduplicator(threshold=0.80),
            SeedToCardExpander(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="bon_rag",
    )
