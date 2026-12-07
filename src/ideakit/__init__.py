"""Top-level public SDK interface for IdeaKit."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

from ideakit.core.config import (
    BudgetConfig,
    EndpointConfig,
    IdeaKitConfig,
    LiteratureConfig,
    RuntimeModelRouting,
)
from ideakit.core.engines import (
    CommunityEngine,
    LoopEngine,
    PipelineEngine,
    QDArchive,
    QDNicheEntry,
    SearchTree,
    SearchTreeNode,
    TreeQDEngine,
)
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
from ideakit.core.state import BudgetLedger, IdeationState, RuntimeResources
from ideakit.eval import (
    ArenaLeaderboard,
    CanonicalCardNormalizer,
    IdeationArena,
    InnoEvalReport,
    InnoEvalReviewer,
    SetMetricsReport,
    TreePopperAuditor,
    TreePopperReport,
    build_backtest_config,
    compute_set_metrics,
)

__version__ = "1.0.0"

logging.getLogger("ideakit").addHandler(logging.NullHandler())


async def agenerate(
    topic: str,
    *,
    method: str | None = None,
    pipeline: BaseOperator | None = None,
    routing: RuntimeModelRouting | None = None,
    config: IdeaKitConfig | None = None,
    runtime: RuntimeResources | None = None,
    num_ideas: int = 4,
    use_verbalized_sampling: bool = False,
    on_step: Callable[[str, IdeationState], Any] | None = None,
    include_traces: bool = False,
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
    if on_step is not None:
        state.bind_progress_callback(on_step)
    owns_runtime = runtime is None
    if runtime is not None:
        state.bind_runtime(runtime)

    if pipeline is not None:
        runner = pipeline
        method_label = pipeline.name
    else:
        assert method is not None
        spec = get_method_spec(method)
        runner = spec.builder(**method_kwargs)
        method_label = spec.name

    try:
        final_state = await runner.arun(state)
    finally:
        if owns_runtime and state.has_runtime():
            await state.get_runtime().aclose()
    return final_state.to_result(method_label, include_traces=include_traces)


def generate(
    topic: str,
    *,
    method: str | None = None,
    pipeline: BaseOperator | None = None,
    routing: RuntimeModelRouting | None = None,
    config: IdeaKitConfig | None = None,
    runtime: RuntimeResources | None = None,
    num_ideas: int = 4,
    use_verbalized_sampling: bool = False,
    on_step: Callable[[str, IdeationState], Any] | None = None,
    include_traces: bool = False,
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
            runtime=runtime,
            num_ideas=num_ideas,
            use_verbalized_sampling=use_verbalized_sampling,
            on_step=on_step,
            include_traces=include_traces,
            **method_kwargs,
        )
    )


async def aevaluate(
    items: Sequence[CSResearchProposal | IdeaCard] | CSResearchProposal | IdeaCard,
    *,
    topic: str = "",
    mode: Literal["innoeval", "treepopper", "all"] = "all",
    quality_threshold: float = 6.5,
    config: IdeaKitConfig | None = None,
    runtime: RuntimeResources | None = None,
) -> dict[str, Any]:
    """Asynchronously evaluate proposals/cards using InnoEval, TreePopper, and set metrics."""
    item_list: list[CSResearchProposal | IdeaCard] = (
        [items] if isinstance(items, (CSResearchProposal, IdeaCard)) else list(items)
    )
    resolved_cfg = config or IdeaKitConfig()
    owns_runtime = runtime is None
    rt = runtime or RuntimeResources.from_config(resolved_cfg)
    try:
        inno_reports: list[InnoEvalReport] = []
        popper_reports: list[TreePopperReport] = []
        inno_reviewer = InnoEvalReviewer()
        popper_auditor = TreePopperAuditor()

        if mode in ("innoeval", "all"):
            inno_reports = list(
                await asyncio.gather(
                    *(
                        inno_reviewer.areview(it, topic=topic, config=resolved_cfg, runtime=rt)
                        for it in item_list
                    )
                )
            )
        if mode in ("treepopper", "all"):
            popper_reports = list(
                await asyncio.gather(
                    *(
                        popper_auditor.aaudit(it, topic=topic, config=resolved_cfg, runtime=rt)
                        for it in item_list
                    )
                )
            )

        scores_for_yield: list[float] | None = (
            [r.overall_score for r in inno_reports]
            if inno_reports
            else (
                [r.execution_readiness_score for r in popper_reports]
                if popper_reports
                else None
            )
        )
        set_metrics = await compute_set_metrics(
            item_list,
            embeddings_client=rt.embeddings,
            scores=scores_for_yield,
            quality_threshold=quality_threshold,
        )
        return {
            "innoeval": [r.model_dump() for r in inno_reports],
            "treepopper": [r.model_dump() for r in popper_reports],
            "set_metrics": set_metrics.model_dump(),
        }
    finally:
        if owns_runtime:
            await rt.aclose()


def evaluate(
    items: Sequence[CSResearchProposal | IdeaCard] | CSResearchProposal | IdeaCard,
    *,
    topic: str = "",
    mode: Literal["innoeval", "treepopper", "all"] = "all",
    quality_threshold: float = 6.5,
    config: IdeaKitConfig | None = None,
    runtime: RuntimeResources | None = None,
) -> dict[str, Any]:
    """Synchronous convenience wrapper around aevaluate()."""
    return asyncio.run(
        aevaluate(
            items,
            topic=topic,
            mode=mode,
            quality_threshold=quality_threshold,
            config=config,
            runtime=runtime,
        )
    )


async def aarena(
    topic: str,
    *,
    submissions: dict[str, Sequence[CSResearchProposal | IdeaCard]] | None = None,
    methods: Sequence[str] | None = None,
    num_ideas: int = 2,
    swap_positions: bool = True,
    config: IdeaKitConfig | None = None,
    runtime: RuntimeResources | None = None,
) -> ArenaLeaderboard:
    """Run a double-blind symmetric Bradley-Terry Elo arena asynchronously."""
    arena_runner = IdeationArena(swap_positions=swap_positions)
    return await arena_runner.arun(
        topic,
        submissions=submissions,
        methods=methods,
        num_ideas=num_ideas,
        config=config,
        runtime=runtime,
    )


def arena(
    topic: str,
    *,
    submissions: dict[str, Sequence[CSResearchProposal | IdeaCard]] | None = None,
    methods: Sequence[str] | None = None,
    num_ideas: int = 2,
    swap_positions: bool = True,
    config: IdeaKitConfig | None = None,
    runtime: RuntimeResources | None = None,
) -> ArenaLeaderboard:
    """Synchronous convenience wrapper around aarena()."""
    return asyncio.run(
        aarena(
            topic,
            submissions=submissions,
            methods=methods,
            num_ideas=num_ideas,
            swap_positions=swap_positions,
            config=config,
            runtime=runtime,
        )
    )


__all__ = [
    "ArenaLeaderboard",
    "BaseOperator",
    "BudgetConfig",
    "BudgetLedger",
    "CSResearchProposal",
    "CanonicalCardNormalizer",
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
    "IdeationArena",
    "IdeationResult",
    "IdeationState",
    "InnoEvalReport",
    "InnoEvalReviewer",
    "KnowledgeWorkspace",
    "LiteratureConfig",
    "LoopEngine",
    "MethodSpec",
    "PaperPool",
    "PaperRecord",
    "PipelineEngine",
    "ProposerOperator",
    "QDArchive",
    "QDNicheEntry",
    "RuntimeModelRouting",
    "RuntimeResources",
    "ScholarGraph",
    "SearchTree",
    "SearchTreeNode",
    "SelectorOperator",
    "SetMetricsReport",
    "TreePopperAuditor",
    "TreePopperReport",
    "TreeQDEngine",
    "__version__",
    "aarena",
    "aevaluate",
    "agenerate",
    "arena",
    "build_backtest_config",
    "compute_set_metrics",
    "evaluate",
    "generate",
    "list_methods",
    "list_operators",
    "register_method",
    "register_operator",
]

# Auto-register all built-in atomic operators and open-source preset methods on import.
import ideakit.methods as _methods  # noqa: F401
import ideakit.operators as _operators  # noqa: F401
