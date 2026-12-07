"""Five pluggable atomic operator protocols with `|` sequential and `&` parallel composition."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from ideakit.core.state import IdeationState


class BaseOperator(ABC):
    """Base protocol for all reusable atomic ideation operators."""

    name: str = "base_operator"

    @abstractmethod
    async def arun(self, state: IdeationState) -> IdeationState:
        """Mutate or enrich the shared IdeationState asynchronously and return it."""

    def run(self, state: IdeationState) -> IdeationState:
        """Synchronous convenience wrapper around arun()."""
        return asyncio.run(self.arun(state))

    def __or__(self, other: BaseOperator) -> SequentialOperator:
        return SequentialOperator([self, other])

    def __and__(self, other: BaseOperator) -> ParallelOperator:
        return ParallelOperator([self, other])


class SequentialOperator(BaseOperator):
    """Declarative `OpA | OpB` sequential pipeline combinator."""

    def __init__(self, operators: list[BaseOperator]) -> None:
        flat: list[BaseOperator] = []
        for op in operators:
            if isinstance(op, SequentialOperator):
                flat.extend(op.operators)
            else:
                flat.append(op)
        self.operators = flat
        self.name = " | ".join(op.name for op in self.operators)

    async def arun(self, state: IdeationState) -> IdeationState:
        current = state
        for op in self.operators:
            current = await op.arun(current)
        return current


class ParallelOperator(BaseOperator):
    """Declarative `OpA & OpB` parallel branch combinator merging candidate pools & knowledge."""

    def __init__(self, operators: list[BaseOperator]) -> None:
        self.operators = operators
        self.name = " & ".join(op.name for op in self.operators)

    async def arun(self, state: IdeationState) -> IdeationState:
        snapshots = [state.model_copy(deep=True) for _ in self.operators]
        results = await asyncio.gather(*(op.arun(snap) for op, snap in zip(self.operators, snapshots)))

        seen_seeds = {s.seed_id for s in state.seeds}
        seen_cards = {c.card_id for c in state.cards}
        seen_props = {p.proposal_id for p in state.proposals}

        for res in results:
            state.knowledge.paper_pool.add_papers(res.knowledge.paper_pool.all_papers())
            for obs in res.knowledge.paper_pool.observations:
                if obs not in state.knowledge.paper_pool.observations:
                    state.knowledge.paper_pool.observations.append(obs)
            for s in res.seeds:
                if s.seed_id not in seen_seeds:
                    seen_seeds.add(s.seed_id)
                    state.seeds.append(s)
            for c in res.cards:
                if c.card_id not in seen_cards:
                    seen_cards.add(c.card_id)
                    state.cards.append(c)
            for p in res.proposals:
                if p.proposal_id not in seen_props:
                    seen_props.add(p.proposal_id)
                    state.proposals.append(p)
            state.ledger.llm_calls += res.ledger.llm_calls
            state.ledger.embedding_calls += res.ledger.embedding_calls
            state.ledger.prompt_tokens += res.ledger.prompt_tokens
            state.ledger.completion_tokens += res.ledger.completion_tokens
            state.reasoning_traces.extend(res.reasoning_traces)
        return state


class GroundingOperator(BaseOperator):
    """Slot 1: Populate PaperPool, CitationChain, ConceptGraph, or ScholarGraph."""


class ProposerOperator(BaseOperator):
    """Slot 2: Divergent generation of IdeaSeeds or IdeaCards from grounded knowledge."""


class CritiqueOperator(BaseOperator):
    """Slot 3: Novelty collision checking, peer-review scoring, and falsification diagnosis."""


class EvolutionOperator(BaseOperator):
    """Slot 4: Differential mutation, UCB refinement, protected-core repair, and proposal expansion."""


class SelectorOperator(BaseOperator):
    """Slot 5: Swiss tournament, Elo ranking, cosine deduplication, and QD Yield selection."""
