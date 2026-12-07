"""Pluggable atomic ideation operators extracted from verified open-source repositories."""

from __future__ import annotations

from ideakit.operators.critique_ops import (
    CounterexampleEvaluatorUCB,
    NearestPriorArtCollisionChecker,
    ParallelFiveCriteriaValidators,
    PatternFailureModeAuditor,
)
from ideakit.operators.evolution_ops import (
    CardToProposalFinalizer,
    ExperimentReviewRefiner,
    LowScoreTargetedRefiner,
    NovaIterativeExpander,
    NoveltyDifferentialMutator,
    ProtectedCoreRefiner,
    SeedToCardExpander,
    SynergisticHypothesisRefiner,
    ToolAssistedNoveltyReflector,
)
from ideakit.operators.grounding_ops import (
    ActiveSearchPlannerRetriever,
    BidirectionalCitationChainBuilder,
    EmpiricalObservationIngestor,
    EntityCooccurrenceBuilder,
    FlatLiteratureRetriever,
    QueryRewriteRetriever,
)
from ideakit.operators.proposer_ops import (
    ML_IDEATION_PATTERNS,
    DirectProposer,
    DualPathBrainstormProposer,
    HistoryConditionedProposer,
    MLConferencePatternCardProposer,
    OvergenerateSeedProposer,
    ProblemMethodExpProposer,
    TrendExtrapolationProposer,
    VerbalizedSamplingMixin,
)
from ideakit.operators.selector_ops import (
    ClusterRepresentativeSelector,
    CosineDeduplicator,
    LiteratureDataUnionSelector,
    SwissTournamentRanker,
)

__all__ = [
    "ML_IDEATION_PATTERNS",
    "ActiveSearchPlannerRetriever",
    "BidirectionalCitationChainBuilder",
    "CardToProposalFinalizer",
    "ClusterRepresentativeSelector",
    "CosineDeduplicator",
    "CounterexampleEvaluatorUCB",
    "DirectProposer",
    "DualPathBrainstormProposer",
    "EmpiricalObservationIngestor",
    "EntityCooccurrenceBuilder",
    "ExperimentReviewRefiner",
    "FlatLiteratureRetriever",
    "HistoryConditionedProposer",
    "LiteratureDataUnionSelector",
    "LowScoreTargetedRefiner",
    "MLConferencePatternCardProposer",
    "NearestPriorArtCollisionChecker",
    "NovaIterativeExpander",
    "NoveltyDifferentialMutator",
    "OvergenerateSeedProposer",
    "ParallelFiveCriteriaValidators",
    "PatternFailureModeAuditor",
    "ProblemMethodExpProposer",
    "ProtectedCoreRefiner",
    "QueryRewriteRetriever",
    "SeedToCardExpander",
    "SwissTournamentRanker",
    "SynergisticHypothesisRefiner",
    "ToolAssistedNoveltyReflector",
    "TrendExtrapolationProposer",
    "VerbalizedSamplingMixin",
]
