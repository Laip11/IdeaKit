"""Four standard execution engines driving all 16 verified open-source ideation methods."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from ideakit.core.operator import BaseOperator, SequentialOperator
from ideakit.core.state import BudgetExceededError, IdeationState


class PipelineEngine(BaseOperator):
    """Engine 1: High-throughput sequential workflow (Stanford, CoI-Agent, SciPIP, IdeaSpark)."""

    def __init__(self, steps: list[BaseOperator], name: str = "pipeline_engine") -> None:
        self.chain = SequentialOperator(steps)
        self.name = name

    async def arun(self, state: IdeationState) -> IdeationState:
        return await self.chain.arun(state)


class LoopEngine(BaseOperator):
    """Engine 2: Goal-directed iterative feedback loop (SciMON, NOVA, ResearchAgent, AI-Scientist, HypoRefine)."""

    def __init__(
        self,
        body: list[BaseOperator] | BaseOperator,
        max_iters: int = 3,
        stop_condition: Callable[[IdeationState, int], bool] | None = None,
        graceful_on_budget_limit: bool = True,
        name: str = "loop_engine",
    ) -> None:
        self.body = SequentialOperator(body) if isinstance(body, list) else body
        self.max_iters = max(1, max_iters)
        self.stop_condition = stop_condition
        self.graceful_on_budget_limit = graceful_on_budget_limit
        self.name = name

    async def arun(self, state: IdeationState) -> IdeationState:
        current = state
        for iteration in range(self.max_iters):
            current.metadata["loop_iteration"] = iteration
            if self.stop_condition is not None and self.stop_condition(current, iteration):
                break
            try:
                current = await self.body.arun(current)
            except BudgetExceededError:
                if not self.graceful_on_budget_limit:
                    raise
                current.metadata["stopped_by_budget"] = True
                break
        return current


class TreeQDEngine(BaseOperator):
    """Engine 3: Hierarchical beam tree, co-evolving MCTS, and Quality-Diversity lineage search.

    Modes (implemented in Milestone 3):
      - 'hierarchical_beam'       -> MOOSE-Chem & MOOSE-Chem2
      - 'uct_mcts'                -> IRIS (ACL 2025)
      - 'flow_guided_mcts'        -> FlowPIE
      - 'quality_diversity'       -> IDEAgent
    """

    def __init__(
        self,
        mode: Literal["hierarchical_beam", "uct_mcts", "flow_guided_mcts", "quality_diversity"],
        expander: BaseOperator | None = None,
        evaluator: BaseOperator | None = None,
        selector: BaseOperator | None = None,
        max_steps: int = 8,
        graceful_on_budget_limit: bool = True,
        name: str = "tree_qd_engine",
    ) -> None:
        self.mode = mode
        self.expander = expander
        self.evaluator = evaluator
        self.selector = selector
        self.max_steps = max_steps
        self.graceful_on_budget_limit = graceful_on_budget_limit
        self.name = name

    async def arun(self, state: IdeationState) -> IdeationState:
        state.metadata["tree_qd_mode"] = self.mode
        try:
            for step in range(self.max_steps):
                state.metadata["tree_step"] = step
                if self.expander is not None:
                    state = await self.expander.arun(state)
                if self.evaluator is not None:
                    state = await self.evaluator.arun(state)
        except BudgetExceededError:
            if not self.graceful_on_budget_limit:
                raise
            state.metadata["stopped_by_budget"] = True
        if self.selector is not None:
            try:
                state = await self.selector.arun(state)
            except BudgetExceededError:
                if not self.graceful_on_budget_limit:
                    raise
                state.metadata["stopped_by_budget"] = True
        return state


class CommunityEngine(BaseOperator):
    """Engine 4: Multi-agent scholar team & knowledge-graph message-passing engine.

    Modes (implemented in Milestone 3):
      - 'intra_inter_team'        -> VirSci (ACL 2025 Main)
      - 'bipartite_textgnn_fsm'   -> ResearchTown (ICML 2025 Main)
      - 'concept_pair_elo'        -> SciMuse (PNAS 2026)
      - 'ontologist_swarm'        -> SciAgents (Advanced Materials 2025)
    """

    def __init__(
        self,
        mode: Literal["intra_inter_team", "bipartite_textgnn_fsm", "concept_pair_elo", "ontologist_swarm"],
        steps: list[BaseOperator] | None = None,
        graceful_on_budget_limit: bool = True,
        name: str = "community_engine",
    ) -> None:
        self.mode = mode
        self.steps = steps or []
        self.graceful_on_budget_limit = graceful_on_budget_limit
        self.name = name

    async def arun(self, state: IdeationState) -> IdeationState:
        state.metadata["community_mode"] = self.mode
        for op in self.steps:
            try:
                state = await op.arun(state)
            except BudgetExceededError:
                if not self.graceful_on_budget_limit:
                    raise
                state.metadata["stopped_by_budget"] = True
                break
        return state
