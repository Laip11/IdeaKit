"""Slot 1: Grounding operators populating PaperPool, CitationChain, ConceptGraph, and Observations."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from ideakit.backends.literature import deduplicate_and_merge_papers
from ideakit.core.knowledge import CitationChain
from ideakit.core.operator import GroundingOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import EmpiricalObservation, PaperRecord
from ideakit.core.state import IdeationState


class _QueryListOutput(BaseModel):
    queries: list[str] = Field(default_factory=list)


class _EvolutionTrendOutput(BaseModel):
    problem_shift: str = ""
    method_delta: str = ""
    remaining_bottleneck: str = ""
    extrapolated_future_direction: str = ""


class _SyntheticObservationItem(BaseModel):
    input_context: str
    observed_behavior: str
    metric_or_error: str = ""


class _SyntheticObservationsOutput(BaseModel):
    observations: list[_SyntheticObservationItem] = Field(default_factory=list)


def _format_paper_snippets(papers: list[PaperRecord], max_papers: int = 8) -> str:
    if not papers:
        return "(no papers retrieved yet)"
    lines: list[str] = []
    for p in papers[:max_papers]:
        abs_snippet = (p.abstract or "").strip()[:220]
        lines.append(f"- [{p.paper_id}] ({p.year or '?'}) {p.title}: {abs_snippet}")
    return "\n".join(lines)


@register_operator("flat_literature_retriever")
class FlatLiteratureRetriever(GroundingOperator):
    """Retrieve topic-level academic literature into PaperPool (and optionally populate graphs)."""

    def __init__(
        self,
        limit_per_source: int = 8,
        sources: list[str] | None = None,
        populate_graphs: bool = False,
    ) -> None:
        self.limit_per_source = max(1, limit_per_source)
        self.sources = list(sources) if sources is not None else None
        self.populate_graphs = populate_graphs

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        papers = await runtime.literature.search_papers(
            state.topic,
            limit_per_source=self.limit_per_source,
            sources=self.sources,
            cutoff_date=state.config.literature.cutoff_date,
        )
        if self.populate_graphs:
            state.knowledge.populate_from_papers(papers)
        else:
            state.knowledge.paper_pool.add_papers(papers)
        executed = state.metadata.setdefault("executed_queries", [])
        if state.topic not in executed:
            executed.append(state.topic)
        return state


@register_operator("query_rewrite_retriever")
class QueryRewriteRetriever(GroundingOperator):
    """Decompose topic into complementary academic queries and retrieve concurrently (AI-Researcher)."""

    def __init__(self, num_queries: int = 4, limit_per_query: int = 6) -> None:
        self.num_queries = max(1, num_queries)
        self.limit_per_query = max(1, limit_per_query)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        prompt = (
            f"Research topic: {state.topic}\n"
            f"Generate {self.num_queries} complementary, specific English academic search queries "
            "covering core bottlenecks, algorithmic mechanisms, strong baselines, and failure modes."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _QueryListOutput,
            role="cheap",
            state=state,
            step_name="query_rewrite",
        )
        queries = [q.strip() for q in out.queries if q and q.strip()][: self.num_queries]
        if not queries:
            queries = [state.topic]
        state.metadata["rewritten_queries"] = queries

        executed = state.metadata.setdefault("executed_queries", [])
        for q in queries:
            if q not in executed:
                executed.append(q)

        cutoff = state.config.literature.cutoff_date
        batches = await asyncio.gather(
            *(
                runtime.literature.search_papers(
                    q,
                    limit_per_source=self.limit_per_query,
                    cutoff_date=cutoff,
                )
                for q in queries
            )
        )
        all_papers = [p for batch in batches for p in batch]
        merged = deduplicate_and_merge_papers(all_papers)
        state.knowledge.paper_pool.add_papers(merged)
        return state


@register_operator("bidirectional_citation_chain_builder")
class BidirectionalCitationChainBuilder(GroundingOperator):
    """Build evolutionary citation chains and synthesize progressive trends (CoI-Agent)."""

    def __init__(self, anchor_k: int = 3, max_chain_len: int = 5) -> None:
        self.anchor_k = max(1, anchor_k)
        self.max_chain_len = max(2, max_chain_len)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        if not state.knowledge.paper_pool.all_papers():
            papers = await runtime.literature.search_papers(
                state.topic,
                limit_per_source=8,
                cutoff_date=state.config.literature.cutoff_date,
            )
            state.knowledge.paper_pool.add_papers(papers)

        pool_papers = state.knowledge.paper_pool.all_papers()
        if not pool_papers:
            return state

        # Select up to anchor_k distinct anchor papers sorted by connectivity and recency
        by_id = {p.paper_id: p for p in pool_papers}
        sorted_anchors = sorted(
            pool_papers,
            key=lambda p: (
                len([r for r in p.referenced_ids if r in by_id]),
                p.year or 0,
                p.paper_id,
            ),
            reverse=True,
        )[: self.anchor_k]

        chains = [
            CitationChain.build_from_papers(
                pool_papers,
                anchor_paper_id=anchor.paper_id,
                max_links=self.max_chain_len,
            )
            for anchor in sorted_anchors
        ]

        async def _summarize_chain(chain: CitationChain, idx: int) -> dict[str, Any]:
            chain_text = "\n".join(
                f"{i + 1}. [{lnk.year or '?'}] {lnk.title}: {lnk.problem_addressed} | {lnk.key_mechanism}"
                for i, lnk in enumerate(chain.links)
            )
            prompt = (
                f"Topic: {state.topic}\n"
                f"Analyze the chronological evolution chain anchored at {chain.anchor_paper_id}:\n"
                f"{chain_text}\n"
                "Summarize the problem_shift, method_delta, remaining_bottleneck, and extrapolated_future_direction."
            )
            trend = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _EvolutionTrendOutput,
                role="cheap",
                state=state,
                step_name=f"coi_trend_{idx}",
            )
            chain.synthesized_trend = (
                f"Problem shift: {trend.problem_shift} | "
                f"Method delta: {trend.method_delta} | "
                f"Bottleneck: {trend.remaining_bottleneck}"
            ).strip()
            chain.extrapolated_future_direction = trend.extrapolated_future_direction
            return {
                "anchor_paper_id": chain.anchor_paper_id,
                "problem_shift": trend.problem_shift,
                "method_delta": trend.method_delta,
                "remaining_bottleneck": trend.remaining_bottleneck,
                "extrapolated_future_direction": trend.extrapolated_future_direction,
            }

        trend_summaries = await asyncio.gather(
            *(_summarize_chain(chain, idx) for idx, chain in enumerate(chains))
        )
        state.knowledge.citation_chains.extend(chains)
        state.metadata["coi_evolution_trends"] = list(trend_summaries)
        return state


@register_operator("entity_cooccurrence_builder")
class EntityCooccurrenceBuilder(GroundingOperator):
    """Build ConceptGraph and extract high-frequency & bridging concept pairs (ResearchAgent / SciMON)."""

    def __init__(self, limit_per_source: int = 10) -> None:
        self.limit_per_source = max(1, limit_per_source)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        papers = await runtime.literature.search_papers(
            state.topic,
            limit_per_source=self.limit_per_source,
            cutoff_date=state.config.literature.cutoff_date,
        )
        state.knowledge.paper_pool.add_papers(papers)
        all_papers = state.knowledge.paper_pool.all_papers()
        state.knowledge.concept_graph.populate_from_papers(all_papers)

        cg = state.knowledge.concept_graph
        concept_degrees = sorted(
            (
                (c, sum(w for _, w in cg.neighbors(c)))
                for c in cg.concepts
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        bridging = cg.find_bridging_concept_pairs(top_k=8)
        state.metadata["entity_neighborhood"] = {
            "top_concepts": [c for c, _ in concept_degrees[:12]],
            "bridging_pairs": [[a, b, round(score, 4)] for a, b, score in bridging],
        }
        return state


@register_operator("active_search_planner_retriever")
class ActiveSearchPlannerRetriever(GroundingOperator):
    """Iteratively plan novel unexecuted literature queries inside LoopEngine (NOVA)."""

    def __init__(self, queries_per_iter: int = 3, limit_per_query: int = 5) -> None:
        self.queries_per_iter = max(1, queries_per_iter)
        self.limit_per_query = max(1, limit_per_query)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        executed: list[str] = list(state.metadata.setdefault("executed_queries", []))
        executed_lower = {q.strip().lower() for q in executed}
        pool_papers = state.knowledge.paper_pool.all_papers()
        seed_titles = [s.title for s in state.seeds[:6]] + [c.title for c in state.cards[:6]]

        prompt = (
            f"Topic: {state.topic}\n"
            f"Already executed queries: {executed}\n"
            f"Current candidate titles: {seed_titles}\n"
            f"Known papers:\n{_format_paper_snippets(pool_papers, max_papers=6)}\n\n"
            f"Plan {self.queries_per_iter} NEW, previously unexecuted search queries to bridge gaps."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _QueryListOutput,
            role="cheap",
            state=state,
            step_name="active_search_plan",
        )
        fresh_queries: list[str] = []
        for q in out.queries:
            cleaned = q.strip()
            if cleaned and cleaned.lower() not in executed_lower:
                fresh_queries.append(cleaned)
                executed_lower.add(cleaned.lower())
            if len(fresh_queries) >= self.queries_per_iter:
                break

        if not fresh_queries:
            fallback_q = f"{state.topic} mechanism gap round {len(executed) + 1}"
            if fallback_q.lower() not in executed_lower:
                fresh_queries.append(fallback_q)

        if fresh_queries:
            batches = await asyncio.gather(
                *(
                    runtime.literature.search_papers(
                        q,
                        limit_per_source=self.limit_per_query,
                        cutoff_date=state.config.literature.cutoff_date,
                    )
                    for q in fresh_queries
                )
            )
            merged = deduplicate_and_merge_papers([p for batch in batches for p in batch])
            state.knowledge.paper_pool.add_papers(merged)
            executed.extend(fresh_queries)
            state.metadata["executed_queries"] = executed
        return state


@register_operator("empirical_observation_ingestor")
class EmpiricalObservationIngestor(GroundingOperator):
    """Ingest real empirical failure cases or synthesize structured observations from PaperPool (HypoRefine)."""

    def __init__(
        self,
        observations: list[EmpiricalObservation | dict[str, Any]] | None = None,
        synthesize_if_empty: bool = True,
        max_synthetic: int = 4,
    ) -> None:
        self.observations = list(observations) if observations is not None else []
        self.synthesize_if_empty = synthesize_if_empty
        self.max_synthetic = max(1, max_synthetic)

    async def arun(self, state: IdeationState) -> IdeationState:
        existing_ids = {obs.obs_id for obs in state.knowledge.paper_pool.observations}

        for idx, item in enumerate(self.observations):
            obs = (
                item
                if isinstance(item, EmpiricalObservation)
                else EmpiricalObservation.model_validate(item)
            )
            if obs.obs_id not in existing_ids:
                existing_ids.add(obs.obs_id)
                state.knowledge.paper_pool.observations.append(obs)
            elif not obs.obs_id:
                obs_copy = obs.model_copy(update={"obs_id": f"obs_{idx + 1}"})
                state.knowledge.paper_pool.observations.append(obs_copy)

        if not state.knowledge.paper_pool.observations and self.synthesize_if_empty:
            runtime = state.get_runtime()
            papers = state.knowledge.paper_pool.all_papers()
            prompt = (
                f"Topic: {state.topic}\n"
                f"Literature context:\n{_format_paper_snippets(papers, max_papers=6)}\n\n"
                f"Synthesize {self.max_synthetic} concrete empirical observations / failure logs "
                "capturing anomalous regimes, edge cases, or scaling bottlenecks."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _SyntheticObservationsOutput,
                role="cheap",
                state=state,
                step_name="synthesize_observations",
            )
            for idx, item in enumerate(out.observations[: self.max_synthetic]):
                obs_id = f"syn_obs_{len(state.knowledge.paper_pool.observations) + 1}_{idx + 1}"
                state.knowledge.paper_pool.observations.append(
                    EmpiricalObservation(
                        obs_id=obs_id,
                        input_context=item.input_context,
                        observed_behavior=item.observed_behavior,
                        metric_or_error=item.metric_or_error,
                    )
                )
        return state
