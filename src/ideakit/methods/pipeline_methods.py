"""PipelineEngine open-source ideation methods: Stanford, CoI-Agent, IdeaSpark, and SciPIP."""

from __future__ import annotations

from ideakit.core.engines import PipelineEngine
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_method
from ideakit.operators.critique_ops import (
    NearestPriorArtCollisionChecker,
    PatternFailureModeAuditor,
)
from ideakit.operators.evolution_ops import (
    CardToProposalFinalizer,
    ExperimentReviewRefiner,
    ProtectedCoreRefiner,
    SeedToCardExpander,
)
from ideakit.operators.grounding_ops import (
    BidirectionalCitationChainBuilder,
    EntityCooccurrenceBuilder,
    QueryRewriteRetriever,
)
from ideakit.operators.proposer_ops import (
    DualPathBrainstormProposer,
    MLConferencePatternCardProposer,
    OvergenerateSeedProposer,
    TrendExtrapolationProposer,
)
from ideakit.operators.selector_ops import CosineDeduplicator, SwissTournamentRanker


@register_method(
    "stanford_ideator",
    venue="ICLR 2025 Main",
    official_repo="NoviScl/AI-Researcher",
    engine_type="PipelineEngine",
    description="Query decomposition, shuffled subset seed overgeneration, 0.80 cosine dedup, and 5-round Swiss ranking.",
)
def build_stanford_ideator(
    num_queries: int = 4,
    overgen_factor: int = 4,
    swiss_rounds: int = 5,
) -> BaseOperator:
    return PipelineEngine(
        [
            QueryRewriteRetriever(num_queries=num_queries),
            OvergenerateSeedProposer(overgen_factor=overgen_factor),
            CosineDeduplicator(threshold=0.80),
            SeedToCardExpander(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="stanford_ideator",
    )


@register_method(
    "chain_of_ideas",
    venue="EMNLP 2025 Findings",
    official_repo="DAMO-NLP-SG/CoI-Agent",
    engine_type="PipelineEngine",
    description="Bidirectional citation chain construction, trend extrapolation, experiment review, and Swiss ranking.",
)
def build_chain_of_ideas(
    anchor_k: int = 3,
    max_chain_len: int = 5,
    swiss_rounds: int = 3,
) -> BaseOperator:
    return PipelineEngine(
        [
            BidirectionalCitationChainBuilder(anchor_k=anchor_k, max_chain_len=max_chain_len),
            TrendExtrapolationProposer(),
            SeedToCardExpander(),
            ExperimentReviewRefiner(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="chain_of_ideas",
    )


@register_method(
    "ideaspark",
    venue="arXiv 2026.07",
    official_repo="microsoft/ResearchStudio",
    engine_type="PipelineEngine",
    description="15 ML pattern card matching, prior-art collision check, failure-mode audit, and protected-core refinement.",
)
def build_ideaspark(
    num_queries: int = 4,
    top_k_patterns: int = 3,
    swiss_rounds: int = 3,
) -> BaseOperator:
    return PipelineEngine(
        [
            QueryRewriteRetriever(num_queries=num_queries),
            MLConferencePatternCardProposer(top_k_patterns=top_k_patterns),
            NearestPriorArtCollisionChecker(),
            PatternFailureModeAuditor(),
            ProtectedCoreRefiner(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="ideaspark",
    )


@register_method(
    "scipip",
    venue="arXiv 2024.10",
    official_repo="cheerss/SciPIP",
    engine_type="PipelineEngine",
    description="Concept graph grounding, lit+blind dual-path brainstorming, collision check, and protected-core refinement.",
)
def build_scipip(swiss_rounds: int = 3) -> BaseOperator:
    return PipelineEngine(
        [
            EntityCooccurrenceBuilder(),
            DualPathBrainstormProposer(),
            CosineDeduplicator(threshold=0.80),
            SeedToCardExpander(),
            NearestPriorArtCollisionChecker(),
            ProtectedCoreRefiner(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="scipip",
    )
