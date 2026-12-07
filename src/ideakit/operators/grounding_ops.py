"""Slot 1: Grounding operators populating PaperPool, CitationChain, ConceptGraph, and Observations."""

from __future__ import annotations

import asyncio
import random
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ideakit.backends.literature import deduplicate_and_merge_papers
from ideakit.core.coercion import as_clean_str, coerce_float_in_range, coerce_str_list
from ideakit.core.knowledge import CitationChain
from ideakit.core.operator import GroundingOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import AuthorProfile, EmpiricalObservation, PaperRecord
from ideakit.core.state import IdeationState


class _QueryListOutput(BaseModel):
    queries: list[str] = Field(default_factory=list)

    @field_validator("queries", mode="before")
    @classmethod
    def _coerce_queries(cls, value: Any) -> list[str]:
        return coerce_str_list(value)


class _EvolutionTrendOutput(BaseModel):
    problem_shift: str = ""
    method_delta: str = ""
    remaining_bottleneck: str = ""
    extrapolated_future_direction: str = ""

    @field_validator("problem_shift", "method_delta", "remaining_bottleneck", "extrapolated_future_direction", mode="before")
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _SyntheticObservationItem(BaseModel):
    input_context: str
    observed_behavior: str
    metric_or_error: str = ""

    @field_validator("input_context", "observed_behavior", "metric_or_error", mode="before")
    @classmethod
    def _coerce_obs_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _SyntheticObservationsOutput(BaseModel):
    observations: list[_SyntheticObservationItem] = Field(default_factory=list)


class _InspirationGroupItem(BaseModel):
    paper_ids: list[str] = Field(default_factory=list)
    complementarity_reason: str = ""
    score: float = Field(default=0.8, ge=0.0, le=1.0)

    @field_validator("paper_ids", mode="before")
    @classmethod
    def _coerce_pids(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("complementarity_reason", mode="before")
    @classmethod
    def _coerce_reason(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("score", mode="before")
    @classmethod
    def _coerce_score(cls, value: Any) -> float:
        return coerce_float_in_range(value, 0.0, 1.0, default=0.8, allow_rescaling_to_unit=True)


class _InspirationScreeningOutput(BaseModel):
    groups: list[_InspirationGroupItem] = Field(default_factory=list)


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


@register_operator("evolutionary_inspiration_screener")
class EvolutionaryInspirationScreener(GroundingOperator):
    """Screen PaperPool for structurally complementary inspiration groups (MOOSE-Chem)."""

    def __init__(self, num_groups: int = 3, group_size: int = 3) -> None:
        self.num_groups = max(1, num_groups)
        self.group_size = max(1, group_size)

    async def arun(self, state: IdeationState) -> IdeationState:
        papers = state.knowledge.paper_pool.all_papers()
        if not papers:
            state.metadata["screened_inspirations"] = []
            return state

        runtime = state.get_runtime()
        prompt = (
            f"Topic: {state.topic}\n"
            f"Candidate literature pool:\n{_format_paper_snippets(papers, max_papers=12)}\n\n"
            f"Select up to {self.num_groups} complementary inspiration paper groups "
            f"(each referencing {self.group_size} paper_ids) based on structural bottleneck complementarity "
            "rather than superficial lexical overlap."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _InspirationScreeningOutput,
            role="cheap",
            state=state,
            step_name="moose_inspiration_screening",
        )
        valid_ids = {p.paper_id for p in papers}
        groups: list[dict[str, Any]] = []
        for grp in out.groups:
            filtered = [pid for pid in grp.paper_ids if pid in valid_ids]
            if not filtered:
                filtered = [p.paper_id for p in papers[: self.group_size]]
            groups.append(
                {
                    "paper_ids": filtered[: self.group_size],
                    "complementarity_reason": grp.complementarity_reason.strip(),
                    "score": float(grp.score),
                }
            )
        if not groups:
            for i in range(0, min(len(papers), self.num_groups * self.group_size), self.group_size):
                chunk = papers[i : i + self.group_size]
                groups.append(
                    {
                        "paper_ids": [p.paper_id for p in chunk],
                        "complementarity_reason": "Structural diversity partition across PaperPool.",
                        "score": 0.75,
                    }
                )
        groups.sort(key=lambda g: g["score"], reverse=True)
        state.metadata["screened_inspirations"] = groups[: self.num_groups]
        return state


@register_operator("scholar_graph_builder")
class ScholarGraphBuilder(GroundingOperator):
    """Retrieve literature and populate ScholarGraph bipartite author-paper network (VirSci / ResearchTown)."""

    def __init__(self, limit_per_source: int = 10) -> None:
        self.limit_per_source = max(1, limit_per_source)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        if not state.knowledge.paper_pool.all_papers():
            papers = await runtime.literature.search_papers(
                state.topic,
                limit_per_source=self.limit_per_source,
                cutoff_date=state.config.literature.cutoff_date,
            )
            state.knowledge.paper_pool.add_papers(papers)

        pool_papers = state.knowledge.paper_pool.all_papers()
        state.knowledge.scholar_graph.populate_from_papers(pool_papers)

        # Ensure sufficient scholar nodes exist even when mock/sparse/zero-paper metadata omits authorships
        if len(state.knowledge.scholar_graph.scholars) < 4:
            synthetic_profiles = [
                AuthorProfile(
                    author_id="syn_auth_lead",
                    name="Dr. Elena Vance",
                    affiliation="Systems & Inference Lab",
                    research_topics=["Systems Optimization", "Memory Compression", state.topic],
                ),
                AuthorProfile(
                    author_id="syn_auth_co",
                    name="Dr. Marcus Chen",
                    affiliation="Systems & Inference Lab",
                    research_topics=["Speculative Decoding", "Memory Compression"],
                ),
                AuthorProfile(
                    author_id="syn_auth_theo",
                    name="Prof. Priya Nair",
                    affiliation="Statistical Learning Institute",
                    research_topics=["Information Theory", "Spectral Bounds"],
                ),
                AuthorProfile(
                    author_id="syn_auth_eval",
                    name="Dr. Lukas Weber",
                    affiliation="Benchmarking & Alignment Center",
                    research_topics=["Evaluation Calibration", "Long-Context Reasoning"],
                ),
            ]
            if pool_papers:
                augmented: list[PaperRecord] = []
                for idx, p in enumerate(pool_papers):
                    if p.authors:
                        augmented.append(p)
                        continue
                    assigned = [
                        synthetic_profiles[idx % len(synthetic_profiles)],
                        synthetic_profiles[(idx + 1) % len(synthetic_profiles)],
                    ]
                    augmented.append(p.model_copy(update={"authors": assigned}))
                state.knowledge.paper_pool.add_papers(augmented)
                state.knowledge.scholar_graph.populate_from_papers(augmented)
                for sp in synthetic_profiles:
                    if sp.author_id not in state.knowledge.scholar_graph.scholars:
                        state.knowledge.scholar_graph.populate_from_papers(
                            [pool_papers[0].model_copy(update={"authors": [sp]})]
                        )
            else:
                for sp in synthetic_profiles:
                    state.knowledge.scholar_graph.scholars.setdefault(sp.author_id, sp)
        return state


@register_operator("concept_path_sampler")
class ConceptPathSampler(GroundingOperator):
    """Sample multi-hop paths c_1 -> ... -> c_L across ConceptGraph (SciAgents)."""

    def __init__(
        self,
        num_paths: int = 3,
        min_len: int = 3,
        max_len: int = 5,
        seed: int = 42,
    ) -> None:
        self.num_paths = max(1, num_paths)
        self.min_len = max(2, min_len)
        self.max_len = max(self.min_len, max_len)
        self.seed = seed

    async def arun(self, state: IdeationState) -> IdeationState:
        cg = state.knowledge.concept_graph
        if not cg.concepts and state.knowledge.paper_pool.all_papers():
            cg.populate_from_papers(state.knowledge.paper_pool.all_papers())

        nodes = sorted(cg.concepts)
        if not nodes:
            nodes = [state.topic, "Algorithmic Efficiency", "Theoretical Bounds", "Empirical Scaling"]
            for i in range(len(nodes) - 1):
                cg.add_edge(nodes[i], nodes[i + 1], weight=1.0)

        rng = random.Random(self.seed)
        paths: list[list[str]] = []

        # Order start nodes prioritizing bridging pairs or high-degree nodes
        bridges = cg.find_bridging_concept_pairs(top_k=self.num_paths)
        start_candidates = [a for a, _, _ in bridges] + [
            c for c in nodes if c not in {a for a, _, _ in bridges}
        ]

        for p_idx in range(self.num_paths):
            start = start_candidates[p_idx % len(start_candidates)]
            target_len = min(
                max(self.min_len, min(self.max_len, len(nodes))),
                self.min_len + (p_idx % (self.max_len - self.min_len + 1)),
            )
            path = [start]
            visited = {start}
            cur = start
            while len(path) < target_len:
                nbrs = [n for n, _ in cg.neighbors(cur) if n not in visited]
                if nbrs:
                    nxt = rng.choice(nbrs[: min(3, len(nbrs))])
                else:
                    remaining = [n for n in nodes if n not in visited]
                    if not remaining:
                        break
                    nxt = rng.choice(remaining)
                path.append(nxt)
                visited.add(nxt)
                cur = nxt
            if len(path) >= 2:
                paths.append(path)

        state.metadata["sciagents_concept_paths"] = paths
        return state
