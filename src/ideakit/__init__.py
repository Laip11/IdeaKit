"""Top-level public SDK interface for IdeaKit."""

from __future__ import annotations

import asyncio
from typing import Any

from ideakit.core.config import (
    BudgetConfig,
    EndpointConfig,
    IdeaKitConfig,
    LiteratureConfig,
    RuntimeModelRouting,
)
from ideakit.core.engines import CommunityEngine, LoopEngine, PipelineEngine, TreeQDEngine
from ideakit.core.knowledge import (
    CitationChain,
    ConceptGraph,
    KnowledgeWorkspace,
    PaperPool,
    ScholarGraph,
)
from ideakit.core.operator import (
    BaseOperator,
    CritiqueOperator,
    EvolutionOperator,
    GroundingOperator,
    ProposerOperator,
    SelectorOperator,
)
from ideakit.core.registry import (
    MethodSpec,
    get_method_spec,
    list_methods,
    list_operators,
    register_method,
    register_operator,
)
from ideakit.core.schema import (
    CSResearchProposal,
    EmpiricalObservation,
    IdeaCard,
    IdeaSeed,
    IdeationResult,
    PaperRecord,
)
from ideakit.core.state import BudgetLedger, IdeationState

__version__ = "0.1.0"


async def agenerate(
    topic: str,
    *,
    method: str | None = None,
    pipeline: BaseOperator | None = None,
    routing: RuntimeModelRouting | None = None,
    config: IdeaKitConfig | None = None,
    num_ideas: int = 4,
    use_verbalized_sampling: bool = False,
    **method_kwargs: Any,
) -> IdeationResult:
    """Run an open-source preset method or a user-composed custom operator pipeline asynchronously."""
    if (method is None) == (pipeline is None):
        raise ValueError("Provide exactly one of `method='...'` or `pipeline=<BaseOperator>`.")

    resolved_cfg = config or IdeaKitConfig()
    if routing is not None:
        resolved_cfg = resolved_cfg.model_copy(update={"routing": routing})

    state = IdeationState(
        topic=topic,
        num_ideas=num_ideas,
        use_verbalized_sampling=use_verbalized_sampling,
        config=resolved_cfg,
    )

    if pipeline is not None:
        runner = pipeline
        method_label = pipeline.name
    else:
        assert method is not None
        spec = get_method_spec(method)
        runner = spec.builder(**method_kwargs)
        method_label = spec.name

    final_state = await runner.arun(state)
    return final_state.to_result(method_label)


def generate(
    topic: str,
    *,
    method: str | None = None,
    pipeline: BaseOperator | None = None,
    routing: RuntimeModelRouting | None = None,
    config: IdeaKitConfig | None = None,
    num_ideas: int = 4,
    use_verbalized_sampling: bool = False,
    **method_kwargs: Any,
) -> IdeationResult:
    """Synchronous convenience wrapper around agenerate()."""
    return asyncio.run(
        agenerate(
            topic,
            method=method,
            pipeline=pipeline,
            routing=routing,
            config=config,
            num_ideas=num_ideas,
            use_verbalized_sampling=use_verbalized_sampling,
            **method_kwargs,
        )
    )


__all__ = [
    "BaseOperator",
    "BudgetConfig",
    "BudgetLedger",
    "CSResearchProposal",
    "CitationChain",
    "CommunityEngine",
    "ConceptGraph",
    "CritiqueOperator",
    "EmpiricalObservation",
    "EndpointConfig",
    "EvolutionOperator",
    "GroundingOperator",
    "IdeaCard",
    "IdeaKitConfig",
    "IdeaSeed",
    "IdeationResult",
    "IdeationState",
    "KnowledgeWorkspace",
    "LiteratureConfig",
    "LoopEngine",
    "MethodSpec",
    "PaperPool",
    "PaperRecord",
    "PipelineEngine",
    "ProposerOperator",
    "RuntimeModelRouting",
    "ScholarGraph",
    "SelectorOperator",
    "TreeQDEngine",
    "__version__",
    "agenerate",
    "generate",
    "list_methods",
    "list_operators",
    "register_method",
    "register_operator",
]
