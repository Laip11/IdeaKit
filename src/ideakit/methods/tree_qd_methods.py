"""TreeQDEngine open-source ideation methods: MOOSE-Chem2, IRIS, FlowPIE, and IDEAgent."""

from __future__ import annotations

from ideakit.core.engines import PipelineEngine, TreeQDEngine
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_method
from ideakit.operators.evolution_ops import CardToProposalFinalizer, SeedToCardExpander
from ideakit.operators.grounding_ops import (
    EvolutionaryInspirationScreener,
    FlatLiteratureRetriever,
)
from ideakit.operators.proposer_ops import OvergenerateSeedProposer
from ideakit.operators.selector_ops import YieldMISSelector
from ideakit.operators.tree_qd_ops import (
    FlowGuidedMCTSExpander,
    FlowGuidedPopulationEvaluator,
    HierarchicalBeamEvaluator,
    HierarchicalBeamExpander,
    MCTSCriticEvaluator,
    MCTSMultiActionExpander,
    QDLineageMutatorExpander,
    QDNicheEvaluator,
)


@register_method(
    "moose_hierarchical",
    venue="ICLR'25 & NeurIPS'25 Main",
    official_repo="ZonglinY/MOOSE-Chem",
    engine_type="TreeQDEngine",
    description="Evolutionary inspiration screening and 4-level coarse-to-fine hierarchical beam search.",
)
def build_moose_hierarchical(
    beam_width: int = 3,
    branches_per_node: int = 2,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            EvolutionaryInspirationScreener(),
            TreeQDEngine(
                mode="hierarchical_beam",
                expander=HierarchicalBeamExpander(branches_per_node=branches_per_node),
                evaluator=HierarchicalBeamEvaluator(),
                max_steps=4,
                beam_width=beam_width,
                name="moose_beam_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="moose_hierarchical",
    )


@register_method(
    "iris_mcts",
    venue="ACL 2025 Demo",
    official_repo="Anikethh/IRIS-Interactive-Research-Ideation-System",
    engine_type="TreeQDEngine",
    description="Explicit UCT-MCTS with 4-action expansion (incl. QA retrieval synthesis) and backpropagation.",
)
def build_iris_mcts(
    max_steps: int = 6,
    c_uct: float = 1.414,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            TreeQDEngine(
                mode="uct_mcts",
                expander=MCTSMultiActionExpander(),
                evaluator=MCTSCriticEvaluator(),
                max_steps=max_steps,
                c_uct=c_uct,
                name="iris_mcts_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="iris_mcts",
    )


@register_method(
    "flowpie",
    venue="arXiv 2026.03",
    official_repo="AIforIP/FlowPIE",
    engine_type="TreeQDEngine",
    description="Flow-guided bidirectional idea-literature MCTS with periodic frontier population crossover.",
)
def build_flowpie(
    max_steps: int = 6,
    crossover_every: int = 2,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            TreeQDEngine(
                mode="flow_guided_mcts",
                expander=FlowGuidedMCTSExpander(),
                evaluator=FlowGuidedPopulationEvaluator(),
                max_steps=max_steps,
                crossover_every=crossover_every,
                name="flowpie_mcts_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="flowpie",
    )


@register_method(
    "ideagent_qd",
    venue="arXiv 2026.07",
    official_repo="declare-lab/IDEAgent",
    engine_type="TreeQDEngine",
    description="Persistent lineage memory, protected-core QD niche archive, and MIS Yield selection.",
)
def build_ideagent_qd(
    max_steps: int = 4,
    quality_threshold: float = 0.5,
    sim_threshold: float = 0.75,
) -> BaseOperator:
    return PipelineEngine(
        [
            FlatLiteratureRetriever(),
            OvergenerateSeedProposer(overgen_factor=2),
            SeedToCardExpander(),
            TreeQDEngine(
                mode="quality_diversity",
                expander=QDLineageMutatorExpander(),
                evaluator=QDNicheEvaluator(),
                selector=YieldMISSelector(
                    quality_threshold=quality_threshold,
                    sim_threshold=sim_threshold,
                ),
                max_steps=max_steps,
                name="ideagent_qd_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="ideagent_qd",
    )
