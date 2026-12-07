"""Five pluggable atomic operator protocols with `|` sequential and `&` parallel composition."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from ideakit.core.state import BudgetExceededError, IdeationState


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
            current.emit_progress(op.name)
            current = await op.arun(current)
        return current


class ParallelOperator(BaseOperator):
    """Declarative `OpA & OpB` parallel branch combinator merging candidate pools & knowledge."""

    def __init__(self, operators: list[BaseOperator]) -> None:
        self.operators = operators
        self.name = " & ".join(op.name for op in self.operators)

    async def arun(self, state: IdeationState) -> IdeationState:
        rt = state.get_runtime()
        base_llm = state.ledger.llm_calls
        base_emb = state.ledger.embedding_calls
        base_pt = state.ledger.prompt_tokens
        base_ct = state.ledger.completion_tokens
        base_traces = len(state.reasoning_traces)
        base_chains = len(state.knowledge.citation_chains)
        base_meta_keys = set(state.metadata.keys())

        snapshots: list[IdeationState] = []
        for _ in self.operators:
            snap = state.model_copy(deep=True)
            snap.bind_runtime(rt)
            if state._on_step is not None:
                snap.bind_progress_callback(state._on_step)
            snapshots.append(snap)

        results = await asyncio.gather(*(op.arun(snap) for op, snap in zip(self.operators, snapshots)))

        seen_seeds = {s.seed_id for s in state.seeds}
        seen_cards = {c.card_id for c in state.cards}
        seen_props = {p.proposal_id for p in state.proposals}
        seen_rejected = set(state.rejected_history)
        seen_concept_edges = {
            (min(e.source, e.target), max(e.source, e.target), e.relation)
            for e in state.knowledge.concept_graph.edges
        }
        seen_scholar_edges = {
            (e.author_id, e.paper_id, e.role)
            for e in state.knowledge.scholar_graph.bipartite_edges
        }

        for res in results:
            state.knowledge.paper_pool.add_papers(res.knowledge.paper_pool.all_papers())
            for obs in res.knowledge.paper_pool.observations:
                if obs not in state.knowledge.paper_pool.observations:
                    state.knowledge.paper_pool.observations.append(obs)
            state.knowledge.citation_chains.extend(res.knowledge.citation_chains[base_chains:])
            state.knowledge.concept_graph.concepts.update(res.knowledge.concept_graph.concepts)
            for edge in res.knowledge.concept_graph.edges:
                edge_key = (min(edge.source, edge.target), max(edge.source, edge.target), edge.relation)
                if edge_key not in seen_concept_edges:
                    seen_concept_edges.add(edge_key)
                    state.knowledge.concept_graph.edges.append(edge)
            state.knowledge.scholar_graph.scholars.update(res.knowledge.scholar_graph.scholars)
            for s_edge in res.knowledge.scholar_graph.bipartite_edges:
                s_key = (s_edge.author_id, s_edge.paper_id, s_edge.role)
                if s_key not in seen_scholar_edges:
                    seen_scholar_edges.add(s_key)
                    state.knowledge.scholar_graph.bipartite_edges.append(s_edge)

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
            for rej in res.rejected_history:
                if rej not in seen_rejected:
                    seen_rejected.add(rej)
                    state.rejected_history.append(rej)
            for k, v in res.metadata.items():
                if k not in base_meta_keys or state.metadata.get(k) != v:
                    state.metadata[k] = v

            state.ledger.llm_calls += max(0, res.ledger.llm_calls - base_llm)
            state.ledger.embedding_calls += max(0, res.ledger.embedding_calls - base_emb)
            state.ledger.prompt_tokens += max(0, res.ledger.prompt_tokens - base_pt)
            state.ledger.completion_tokens += max(0, res.ledger.completion_tokens - base_ct)
            state.reasoning_traces.extend(res.reasoning_traces[base_traces:])

        budget = state.config.budget
        if state.ledger.llm_calls > budget.max_llm_calls:
            raise BudgetExceededError(
                f"Exceeded max_llm_calls budget ({state.ledger.llm_calls} > {budget.max_llm_calls})."
            )
        if state.ledger.total_tokens > budget.max_total_tokens:
            raise BudgetExceededError(
                f"Exceeded max_total_tokens budget ({state.ledger.total_tokens} > {budget.max_total_tokens})."
            )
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
