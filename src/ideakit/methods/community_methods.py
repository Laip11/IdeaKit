"""CommunityEngine open-source ideation methods: VirSci, ResearchTown, SciMuse, and SciAgents."""

from __future__ import annotations

from ideakit.core.engines import CommunityEngine, PipelineEngine
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_method
from ideakit.operators.community_ops import (
    BalancedScholarTeamAssembler,
    BipartiteTextGNNAggregator,
    ConceptBridgeProposer,
    InterTeamPeerReviewOperator,
    IntraTeamDiscussionOperator,
    OntologistSwarmOperator,
    ResearchTownFSMOperator,
)
from ideakit.operators.evolution_ops import CardToProposalFinalizer
from ideakit.operators.grounding_ops import (
    ConceptPathSampler,
    EntityCooccurrenceBuilder,
    ScholarGraphBuilder,
)
from ideakit.operators.selector_ops import PairwiseEloRanker


@register_method(
    "virsci",
    venue="ACL 2025 Main",
    official_repo="open-sciencelab/Virtual-Scientists",
    engine_type="CommunityEngine",
    description="Dynamic ScholarGraph, balanced coauthor/diverse team assembly, intra-team discussion, and inter-team peer review.",
)
def build_virsci(
    team_size: int = 3,
    turns: int = 2,
) -> BaseOperator:
    return PipelineEngine(
        [
            ScholarGraphBuilder(),
            CommunityEngine(
                mode="intra_inter_team",
                steps=[
                    BalancedScholarTeamAssembler(team_size=team_size),
                    IntraTeamDiscussionOperator(turns=turns),
                    InterTeamPeerReviewOperator(),
                ],
                name="virsci_community_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="virsci",
    )


@register_method(
    "research_town",
    venue="ICML 2025 Main",
    official_repo="ulab-uiuc/research-town",
    engine_type="CommunityEngine",
    description="Scholar-paper bipartite AGG-global TextGNN aggregation + Brainstorm->Discuss->Review->Rebuttal FSM.",
)
def build_research_town() -> BaseOperator:
    return PipelineEngine(
        [
            ScholarGraphBuilder(),
            CommunityEngine(
                mode="bipartite_textgnn_fsm",
                steps=[
                    BipartiteTextGNNAggregator(),
                    ResearchTownFSMOperator(),
                ],
                name="research_town_community_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="research_town",
    )


@register_method(
    "scimuse",
    venue="PNAS 2026.11",
    official_repo="artificial-scientist-lab/SciMuse",
    engine_type="CommunityEngine",
    description="Cross-cluster ConceptGraph bridging pair sampling and K=32 pairwise Elo interestingness ranking.",
)
def build_scimuse(
    num_pairs: int = 4,
    elo_rounds: int = 3,
) -> BaseOperator:
    return PipelineEngine(
        [
            EntityCooccurrenceBuilder(),
            CommunityEngine(
                mode="concept_pair_elo",
                steps=[
                    ConceptBridgeProposer(num_pairs=num_pairs),
                    PairwiseEloRanker(rounds=elo_rounds),
                ],
                name="scimuse_community_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="scimuse",
    )


@register_method(
    "sciagents",
    venue="Adv. Materials 2025",
    official_repo="lamm-mit/SciAgentsDiscovery",
    engine_type="CommunityEngine",
    description="Multi-hop ConceptGraph path sampling and 5-role Ontologist-Scientists-Critic-Planner swarm.",
)
def build_sciagents(
    num_paths: int = 3,
    min_len: int = 3,
    max_len: int = 5,
) -> BaseOperator:
    return PipelineEngine(
        [
            EntityCooccurrenceBuilder(),
            ConceptPathSampler(num_paths=num_paths, min_len=min_len, max_len=max_len),
            CommunityEngine(
                mode="ontologist_swarm",
                steps=[OntologistSwarmOperator()],
                name="sciagents_community_engine",
            ),
            CardToProposalFinalizer(),
        ],
        name="sciagents",
    )
