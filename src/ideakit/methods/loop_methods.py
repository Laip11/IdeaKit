"""LoopEngine open-source ideation methods: ResearchAgent, SciMON, NOVA, AI-Scientist, HypoRefine."""

from __future__ import annotations

from typing import Any

from ideakit.core.engines import LoopEngine, PipelineEngine
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_method
from ideakit.core.schema import EmpiricalObservation
from ideakit.core.state import IdeationState
from ideakit.operators.critique_ops import (
    CounterexampleEvaluatorUCB,
    NearestPriorArtCollisionChecker,
    ParallelFiveCriteriaValidators,
)
from ideakit.operators.evolution_ops import (
    CardToProposalFinalizer,
    LowScoreTargetedRefiner,
    NovaIterativeExpander,
    NoveltyDifferentialMutator,
    SeedToCardExpander,
    SynergisticHypothesisRefiner,
    ToolAssistedNoveltyReflector,
)
from ideakit.operators.grounding_ops import (
    ActiveSearchPlannerRetriever,
    EmpiricalObservationIngestor,
    EntityCooccurrenceBuilder,
    FlatLiteratureRetriever,
)
from ideakit.operators.proposer_ops import (
    DualPathBrainstormProposer,
    HistoryConditionedProposer,
    OvergenerateSeedProposer,
    ProblemMethodExpProposer,
)
from ideakit.operators.selector_ops import (
    ClusterRepresentativeSelector,
    CosineDeduplicator,
    LiteratureDataUnionSelector,
    SwissTournamentRanker,
)


@register_method(
    "research_agent",
    venue="NAACL 2025 Main",
    official_repo="JinheonBaek/ResearchAgent",
    engine_type="LoopEngine",
    description="Entity co-occurrence grounding, Problem-Method-Exp drafting, and 5-criteria iterative validation.",
)
def build_research_agent(
    max_iters: int = 3,
    pass_threshold: float = 3.8,
    swiss_rounds: int = 3,
) -> BaseOperator:
    def _stop_when_all_pass(state: IdeationState, iteration: int) -> bool:
        if iteration == 0 or not state.cards:
            return False
        return all(c.scores.get("validator_mean", 0.0) >= pass_threshold for c in state.cards)

    return PipelineEngine(
        [
            EntityCooccurrenceBuilder(),
            ProblemMethodExpProposer(),
            LoopEngine(
                [
                    ParallelFiveCriteriaValidators(pass_threshold=pass_threshold),
                    LowScoreTargetedRefiner(target_score=pass_threshold),
                ],
                max_iters=max_iters,
                stop_condition=_stop_when_all_pass,
                name="research_agent_loop",
            ),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="research_agent",
    )


@register_method(
    "scimon",
    venue="ACL 2024 Main",
    official_repo="EagleW/CLBD",
    engine_type="LoopEngine",
    description="Entity-neighborhood grounding, collision checking, and differential novelty mutation loop.",
)
def build_scimon(
    max_iters: int = 3,
    swiss_rounds: int = 3,
) -> BaseOperator:
    def _stop_when_novel(state: IdeationState, iteration: int) -> bool:
        if iteration == 0 or not state.cards:
            return False
        return all(
            c.scores.get("collision_flag", 1.0) == 0.0 and c.scores.get("novelty_score", 0.0) >= 7.0
            for c in state.cards
        )

    return PipelineEngine(
        [
            EntityCooccurrenceBuilder(),
            OvergenerateSeedProposer(),
            CosineDeduplicator(threshold=0.80),
            SeedToCardExpander(),
            LoopEngine(
                [
                    NearestPriorArtCollisionChecker(),
                    NoveltyDifferentialMutator(),
                ],
                max_iters=max_iters,
                stop_condition=_stop_when_novel,
                name="scimon_loop",
            ),
            NearestPriorArtCollisionChecker(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="scimon",
    )


@register_method(
    "nova",
    venue="ACL 2025 Findings",
    official_repo="hflyzju/Nova",
    engine_type="LoopEngine",
    description="Active search planning loop, iterative seed decomposition, clustering, and 5-round Swiss ranking.",
)
def build_nova(
    max_iters: int = 3,
    swiss_rounds: int = 5,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            OvergenerateSeedProposer(overgen_factor=2),
            LoopEngine(
                [
                    ActiveSearchPlannerRetriever(),
                    NovaIterativeExpander(),
                    CosineDeduplicator(threshold=0.82),
                ],
                max_iters=max_iters,
                name="nova_loop",
            ),
            SeedToCardExpander(),
            ClusterRepresentativeSelector(),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="nova",
    )


@register_method(
    "ai_scientist_ideator",
    venue="Nature 2026.03",
    official_repo="SakanaAI/AI-Scientist-v2",
    engine_type="LoopEngine",
    description="History-conditioned ideation loop with self-reflection pruning and prior-art collision verification.",
)
def build_ai_scientist_ideator(
    max_iters: int = 3,
    swiss_rounds: int = 3,
) -> BaseOperator:
    def _stop_when_enough_novel(state: IdeationState, iteration: int) -> bool:
        if iteration == 0:
            return False
        valid_novel = [
            c
            for c in state.cards
            if c.scores.get("collision_flag", 1.0) == 0.0 and c.scores.get("novelty_score", 0.0) >= 6.0
        ]
        return len(valid_novel) >= state.num_ideas * 2

    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            LoopEngine(
                [
                    HistoryConditionedProposer(),
                    ToolAssistedNoveltyReflector(),
                    NearestPriorArtCollisionChecker(),
                ],
                max_iters=max_iters,
                stop_condition=_stop_when_enough_novel,
                name="ai_scientist_loop",
            ),
            CosineDeduplicator(threshold=0.82),
            SwissTournamentRanker(rounds=swiss_rounds),
            CardToProposalFinalizer(),
        ],
        name="ai_scientist_ideator",
    )


@register_method(
    "hyporefine",
    venue="ACL 2025 Main",
    official_repo="ChicagoHAI/hypothesis-generation",
    engine_type="LoopEngine",
    description="Parallel lit+observation grounding, UCB counterexample refinement loop, and lit/data union selection.",
)
def build_hyporefine(
    observations: list[EmpiricalObservation | dict[str, Any]] | None = None,
    max_iters: int = 3,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever() & EmpiricalObservationIngestor(observations=observations),
            DualPathBrainstormProposer(),
            SeedToCardExpander(),
            LoopEngine(
                [
                    CounterexampleEvaluatorUCB(),
                    SynergisticHypothesisRefiner(),
                ],
                max_iters=max_iters,
                name="hyporefine_loop",
            ),
            CounterexampleEvaluatorUCB(),
            LiteratureDataUnionSelector(),
            CardToProposalFinalizer(),
        ],
        name="hyporefine",
    )
