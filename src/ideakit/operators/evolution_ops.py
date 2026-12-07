"""Slot 4: Evolution operators for expansion, mutation, targeted repair, reflection, and finalization."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ideakit.core.coercion import (
    as_clean_str,
    coerce_bool,
    coerce_compute_tier,
    coerce_str_list,
)
from ideakit.core.operator import EvolutionOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import CSResearchProposal, IdeaCard, IdeaSeed
from ideakit.core.state import BudgetExceededError, IdeationState


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _card_rank_key(card: IdeaCard) -> tuple[float, float, float, float, float, float, float, float]:
    s = card.scores
    return (
        float(s.get("swiss_points", 0.0)),
        float(s.get("elo_rating", 0.0)),
        float(s.get("ucb_score", 0.0)),
        float(s.get("mcts_value", 0.0)),
        float(s.get("rigor_score", 0.0)),
        float(s.get("validator_mean", 0.0)),
        float(s.get("novelty_score", 0.0)),
        float(s.get("pattern_audit_score", 0.0)),
    )


def _composite_rank_score(card: IdeaCard) -> float:
    s = card.scores
    for key in (
        "swiss_points",
        "elo_rating",
        "ucb_score",
        "mcts_value",
        "rigor_score",
        "validator_mean",
        "novelty_score",
        "beam_score",
    ):
        if key in s:
            return float(s[key])
    return float(s.get("pattern_audit_score", 0.0))


class _CardExpansionOutput(BaseModel):
    title: str
    research_question: str
    motivation_and_gap: str
    core_method: str
    experiment_outline: str

    @field_validator("title", "research_question", "motivation_and_gap", "core_method", "experiment_outline", mode="before")
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _ProposalExpansionOutput(BaseModel):
    title: str
    research_question: str
    sota_bottleneck_analysis: str
    formal_method_design: str
    datasets_and_metrics: list[str] = Field(default_factory=list)
    strong_baselines: list[str] = Field(default_factory=list)
    ablation_matrix: list[str] = Field(default_factory=list)
    mvp_pilot_experiment: str
    compute_tier: Literal[
        "consumer_1x24g",
        "lab_2_4x48g",
        "academic_4_8x80g",
        "cluster_multi_node",
    ] = "academic_4_8x80g"
    risk_factors_and_limitations: list[str] = Field(default_factory=list)

    @field_validator(
        "title",
        "research_question",
        "sota_bottleneck_analysis",
        "formal_method_design",
        "mvp_pilot_experiment",
        mode="before",
    )
    @classmethod
    def _coerce_prop_strs(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("compute_tier", mode="before")
    @classmethod
    def _coerce_tier(cls, value: Any) -> str:
        return coerce_compute_tier(value)

    @field_validator(
        "datasets_and_metrics",
        "strong_baselines",
        "ablation_matrix",
        "risk_factors_and_limitations",
        mode="before",
    )
    @classmethod
    def _coerce_lists(cls, value: Any) -> list[str]:
        return coerce_str_list(value)


class _CardRefinementOutput(BaseModel):
    title: str = ""
    research_question: str = ""
    motivation_and_gap: str = ""
    core_method: str = ""
    experiment_outline: str = ""
    protected_novel_core: str = ""
    review_summary: str = ""

    @field_validator(
        "title",
        "research_question",
        "motivation_and_gap",
        "core_method",
        "experiment_outline",
        "protected_novel_core",
        "review_summary",
        mode="before",
    )
    @classmethod
    def _coerce_ref_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _NovaExpansionOutput(BaseModel):
    refined_seeds: list[dict[str, Any]] = Field(default_factory=list)
    new_seeds: list[dict[str, Any]] = Field(default_factory=list)


class _ReflectionOutput(BaseModel):
    refined_title: str = ""
    refined_method: str = ""
    refined_experiment: str = ""
    reflection_note: str = ""
    discard: bool = False

    @field_validator("refined_title", "refined_method", "refined_experiment", "reflection_note", mode="before")
    @classmethod
    def _coerce_refl_strs(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("discard", mode="before")
    @classmethod
    def _coerce_discard(cls, value: Any) -> bool:
        return coerce_bool(value, default=False)


class _CounterexampleCardsOutput(BaseModel):
    cards: list[_CardExpansionOutput] = Field(default_factory=list)


@register_operator("seed_to_card_expander")
class SeedToCardExpander(EvolutionOperator):
    """Expand unexpanded IdeaSeeds into canonical 5-field IdeaCards."""

    def __init__(self, max_seeds: int | None = None) -> None:
        self.max_seeds = max_seeds

    async def arun(self, state: IdeationState) -> IdeationState:
        existing_seed_ids = {c.seed_id for c in state.cards if c.seed_id}
        pending = [s for s in state.seeds if s.seed_id not in existing_seed_ids]
        if self.max_seeds is not None:
            pending = pending[: self.max_seeds]
        if not pending:
            return state

        runtime = state.get_runtime()

        async def _expand_one(idx: int, seed: IdeaSeed) -> IdeaCard:
            prompt = (
                f"Topic: {state.topic}\n"
                f"Expand this IdeaSeed into a rigorous 5-field IdeaCard:\n"
                f"Title: {seed.title}\n"
                f"Bottleneck: {seed.bottleneck}\n"
                f"Core Insight (MUST preserve verbatim essence): {seed.core_insight}\n"
                f"Inspiration Paper IDs: {seed.inspiration_paper_ids}"
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CardExpansionOutput,
                role="default",
                state=state,
                step_name=f"seed_to_card_{idx}",
            )
            scores: dict[str, float] = {}
            if seed.prior_probability is not None:
                scores["prior_probability"] = float(seed.prior_probability)
            return IdeaCard(
                card_id=_uid("card"),
                seed_id=seed.seed_id,
                title=(out.title or seed.title).strip(),
                research_question=out.research_question.strip(),
                motivation_and_gap=(out.motivation_and_gap or seed.bottleneck).strip(),
                core_method=(out.core_method or seed.core_insight).strip(),
                experiment_outline=out.experiment_outline.strip(),
                protected_novel_core=seed.core_insight.strip(),
                inspiration_paper_ids=list(seed.inspiration_paper_ids),
                scores=scores,
            )

        new_cards = await asyncio.gather(*(_expand_one(idx, s) for idx, s in enumerate(pending)))
        state.cards.extend(new_cards)
        return state


def _deterministic_proposal_from_card(card: IdeaCard, pool_ids: list[str]) -> CSResearchProposal:
    """Zero-LLM deterministic fallback converting an IdeaCard into a valid CSResearchProposal."""
    grounding_ids = list(dict.fromkeys([*card.inspiration_paper_ids, *pool_ids]))
    core_method = (card.core_method or card.protected_novel_core or card.title).strip()
    experiment = (card.experiment_outline or "Run controlled pilot validation against strong baselines.").strip()
    return CSResearchProposal(
        proposal_id=_uid("prop"),
        card_id=card.card_id,
        title=card.title.strip(),
        research_question=(card.research_question or f"How to address {card.title}?").strip(),
        sota_bottleneck_analysis=(card.motivation_and_gap or "Identified gap in prior literature.").strip(),
        formal_method_design=core_method,
        datasets_and_metrics=["Standard domain benchmark (Accuracy / F1 / Efficiency)"],
        strong_baselines=["Strongest published baseline in PaperPool"],
        ablation_matrix=["Full method vs. w/o core mechanism"],
        mvp_pilot_experiment=experiment,
        compute_tier="academic_4_8x80g",
        risk_factors_and_limitations=["Synthesized via deterministic budget-cap fallback."],
        grounding_paper_ids=grounding_ids,
        final_rank_score=_composite_rank_score(card),
        evaluation_report={
            "scores": dict(card.scores),
            "critiques": list(card.critique_history),
            "budget_fallback": True,
        },
    )


@register_operator("card_to_proposal_finalizer")
class CardToProposalFinalizer(EvolutionOperator):
    """Promote top-ranked IdeaCards into executable Tier-3 CSResearchProposals."""

    def __init__(self, top_k: int | None = None) -> None:
        self.top_k = top_k

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        k = max(1, self.top_k if self.top_k is not None else state.num_ideas)
        ranked_cards = sorted(state.cards, key=_card_rank_key, reverse=True)[:k]
        pool_ids = [p.paper_id for p in state.knowledge.paper_pool.all_papers()[:6]]

        if state.metadata.get("stopped_by_budget"):
            state.proposals = [_deterministic_proposal_from_card(c, pool_ids) for c in ranked_cards]
            return state

        runtime = state.get_runtime()

        async def _finalize_one(idx: int, card: IdeaCard) -> CSResearchProposal:
            prompt = (
                f"Topic: {state.topic}\n"
                f"Promote this winning IdeaCard into a top-venue CSResearchProposal:\n"
                f"Title: {card.title}\n"
                f"Research Question: {card.research_question}\n"
                f"Motivation & Gap: {card.motivation_and_gap}\n"
                f"Core Method: {card.core_method}\n"
                f"Protected Novel Core: {card.protected_novel_core}\n"
                f"Experiment Outline: {card.experiment_outline}\n"
                f"Critique History: {card.critique_history[-3:]}\n\n"
                "Provide formal_method_design, datasets_and_metrics, strong_baselines, "
                "ablation_matrix, a falsifiable mvp_pilot_experiment, compute_tier, and risk_factors_and_limitations."
            )
            try:
                out = await runtime.llm.agenerate_structured(
                    [{"role": "user", "content": prompt}],
                    _ProposalExpansionOutput,
                    role="default",
                    state=state,
                    step_name=f"finalize_proposal_{idx}",
                )
            except BudgetExceededError:
                state.metadata["stopped_by_budget"] = True
                return _deterministic_proposal_from_card(card, pool_ids)

            grounding_ids = list(dict.fromkeys([*card.inspiration_paper_ids, *pool_ids]))
            return CSResearchProposal(
                proposal_id=_uid("prop"),
                card_id=card.card_id,
                title=(out.title or card.title).strip(),
                research_question=(out.research_question or card.research_question).strip(),
                sota_bottleneck_analysis=(out.sota_bottleneck_analysis or card.motivation_and_gap).strip(),
                formal_method_design=(out.formal_method_design or card.core_method).strip(),
                datasets_and_metrics=list(out.datasets_and_metrics),
                strong_baselines=list(out.strong_baselines),
                ablation_matrix=list(out.ablation_matrix),
                mvp_pilot_experiment=(out.mvp_pilot_experiment or card.experiment_outline).strip(),
                compute_tier=out.compute_tier,
                risk_factors_and_limitations=list(out.risk_factors_and_limitations),
                grounding_paper_ids=grounding_ids,
                final_rank_score=_composite_rank_score(card),
                evaluation_report={"scores": dict(card.scores), "critiques": list(card.critique_history)},
            )

        state.proposals = list(
            await asyncio.gather(*(_finalize_one(idx, c) for idx, c in enumerate(ranked_cards)))
        )
        return state


@register_operator("experiment_review_refiner")
class ExperimentReviewRefiner(EvolutionOperator):
    """Audit and strengthen experimental design, baselines, and metrics (CoI-Agent ReviewAgent)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()

        async def _refine(idx: int, card: IdeaCard) -> None:
            original_core = card.protected_novel_core
            prompt = (
                f"Topic: {state.topic}\n"
                f"Review and strengthen the experimental protocol of this IdeaCard:\n"
                f"Title: {card.title}\n"
                f"Core Method: {card.core_method}\n"
                f"Current Experiment Outline: {card.experiment_outline}\n\n"
                "Fix baseline omissions, metric mismatches, and ablation gaps while preserving the core mechanism."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CardRefinementOutput,
                role="default",
                state=state,
                step_name=f"exp_review_refine_{idx}",
            )
            if out.experiment_outline.strip():
                card.experiment_outline = out.experiment_outline.strip()
            if out.core_method.strip():
                card.core_method = out.core_method.strip()
            if original_core:
                card.protected_novel_core = original_core
            if out.review_summary.strip():
                card.critique_history.append(f"[ExperimentReview] {out.review_summary.strip()}")

        await asyncio.gather(*(_refine(idx, c) for idx, c in enumerate(state.cards)))
        return state


@register_operator("novelty_differential_mutator")
class NoveltyDifferentialMutator(EvolutionOperator):
    """Differentially mutate colliding or low-novelty IdeaCards away from prior art (SciMON)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        targets = [
            c
            for c in state.cards
            if c.scores.get("collision_flag", 0.0) == 1.0 or c.scores.get("novelty_score", 10.0) < 7.0
        ]
        if not targets:
            return state
        runtime = state.get_runtime()

        async def _mutate(idx: int, card: IdeaCard) -> None:
            prompt = (
                f"Topic: {state.topic}\n"
                f"This IdeaCard collided with prior art and requires differential novelty mutation:\n"
                f"Title: {card.title}\n"
                f"Core Method: {card.core_method}\n"
                f"Prior-Art Collision Notes: {card.critique_history[-3:]}\n\n"
                "Propose a sharply differentiated mechanism (`core_method`, `protected_novel_core`, "
                "`title`, `experiment_outline`) that resolves the overlap."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CardRefinementOutput,
                role="default",
                state=state,
                step_name=f"novelty_mutate_{idx}",
            )
            if out.title.strip():
                card.title = out.title.strip()
            if out.core_method.strip():
                card.core_method = out.core_method.strip()
            if out.experiment_outline.strip():
                card.experiment_outline = out.experiment_outline.strip()
            new_core = (out.protected_novel_core or out.core_method).strip()
            if new_core:
                card.protected_novel_core = new_core
            card.scores["mutation_step"] = card.scores.get("mutation_step", 0.0) + 1.0
            card.scores["collision_flag"] = 0.0
            card.critique_history.append(
                f"[DifferentialMutation step={int(card.scores['mutation_step'])}] {out.review_summary or card.title}"
            )

        await asyncio.gather(*(_mutate(idx, c) for idx, c in enumerate(targets)))
        return state


@register_operator("nova_iterative_expander")
class NovaIterativeExpander(EvolutionOperator):
    """Absorb newly retrieved literature to decompose/refine seeds and spawn new gap-covering seeds (NOVA)."""

    def __init__(self, spawn_new_seeds: int = 2) -> None:
        self.spawn_new_seeds = max(1, spawn_new_seeds)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        papers = state.knowledge.paper_pool.all_papers()
        paper_ctx = "\n".join(f"- [{p.paper_id}] {p.title}: {(p.abstract or '')[:160]}" for p in papers[-8:])
        seed_ctx = "\n".join(
            f"- [{s.seed_id}] {s.title}: {s.core_insight}" for s in state.seeds[:6]
        )
        prompt = (
            f"Topic: {state.topic}\n"
            f"Recent literature pool:\n{paper_ctx}\n\n"
            f"Current seeds:\n{seed_ctx}\n\n"
            f"Decompose/deepen existing seeds into `refined_seeds` (list of {{seed_id, title, bottleneck, core_insight}}) "
            f"and spawn {self.spawn_new_seeds} `new_seeds` (list of {{title, bottleneck, core_insight}}) covering remaining gaps."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _NovaExpansionOutput,
            role="default",
            state=state,
            step_name="nova_iterative_expand",
        )
        seed_by_id = {s.seed_id: s for s in state.seeds}
        for item in out.refined_seeds:
            if not isinstance(item, dict):
                continue
            sid = as_clean_str(item.get("seed_id"))
            if sid in seed_by_id:
                s = seed_by_id[sid]
                new_title = as_clean_str(item.get("title"))
                new_bneck = as_clean_str(item.get("bottleneck"))
                new_ins = as_clean_str(item.get("core_insight"))
                if new_title:
                    s.title = new_title
                if new_bneck:
                    s.bottleneck = new_bneck
                if new_ins:
                    s.core_insight = new_ins

        for item in out.new_seeds[: self.spawn_new_seeds]:
            if not isinstance(item, dict):
                continue
            title = as_clean_str(item.get("title"))
            if title:
                state.seeds.append(
                    IdeaSeed(
                        seed_id=_uid("nova_seed"),
                        title=title,
                        bottleneck=as_clean_str(item.get("bottleneck"), "Identified literature gap"),
                        core_insight=as_clean_str(item.get("core_insight"), title),
                        lineage_id="nova_spawn",
                    )
                )
        return state


@register_operator("low_score_targeted_refiner")
class LowScoreTargetedRefiner(EvolutionOperator):
    """Target cards below `target_score` on 5-criteria validation and repair weak axes (ResearchAgent)."""

    def __init__(self, target_score: float = 4.0) -> None:
        self.target_score = target_score

    def _needs_repair(self, card: IdeaCard) -> bool:
        if card.scores.get("validator_mean", 5.0) < self.target_score:
            return True
        return any(
            card.scores.get(dim, 5.0) < self.target_score
            for dim in ("clarity", "relevance", "originality", "feasibility", "significance")
        )

    async def arun(self, state: IdeationState) -> IdeationState:
        targets = [c for c in state.cards if self._needs_repair(c)]
        if not targets:
            return state
        runtime = state.get_runtime()

        async def _repair(idx: int, card: IdeaCard) -> None:
            original_core = card.protected_novel_core
            prompt = (
                f"Topic: {state.topic}\n"
                f"Repair weak dimensions of this IdeaCard based on review scores {card.scores}:\n"
                f"Title: {card.title}\n"
                f"Research Question: {card.research_question}\n"
                f"Motivation & Gap: {card.motivation_and_gap}\n"
                f"Core Method: {card.core_method}\n"
                f"Experiment Outline: {card.experiment_outline}\n"
                f"Feedback: {card.critique_history[-3:]}\n\n"
                "Improve clarity, feasibility, and experimental grounding while keeping the core novelty intact."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CardRefinementOutput,
                role="default",
                state=state,
                step_name=f"low_score_repair_{idx}",
            )
            if out.research_question.strip():
                card.research_question = out.research_question.strip()
            if out.motivation_and_gap.strip():
                card.motivation_and_gap = out.motivation_and_gap.strip()
            if out.core_method.strip():
                card.core_method = out.core_method.strip()
            if out.experiment_outline.strip():
                card.experiment_outline = out.experiment_outline.strip()
            if original_core:
                card.protected_novel_core = original_core
            card.critique_history.append(f"[TargetedRepair] {out.review_summary or 'Refined weak dimensions.'}")

        await asyncio.gather(*(_repair(idx, c) for idx, c in enumerate(targets)))
        return state


@register_operator("tool_assisted_novelty_reflector")
class ToolAssistedNoveltyReflector(EvolutionOperator):
    """Multi-round self-reflection pruning unredeemable duplicates to rejected_history (AI-Scientist-v2)."""

    def __init__(self, max_reflections: int = 2) -> None:
        self.max_reflections = max(1, max_reflections)

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()

        async def _reflect_card(idx: int, card: IdeaCard) -> tuple[IdeaCard, bool]:
            should_discard = False
            for r in range(self.max_reflections):
                prompt = (
                    f"Topic: {state.topic}\n"
                    f"Reflection round {r + 1}/{self.max_reflections} for IdeaCard:\n"
                    f"Title: {card.title}\n"
                    f"Core Method: {card.core_method}\n"
                    f"Experiment Outline: {card.experiment_outline}\n"
                    f"Prior Critiques: {card.critique_history[-2:]}\n\n"
                    "Refine verifiability and novelty; set discard=true ONLY if unredeemably duplicate."
                )
                out = await runtime.llm.agenerate_structured(
                    [{"role": "user", "content": prompt}],
                    _ReflectionOutput,
                    role="default",
                    state=state,
                    step_name=f"reflect_{idx}_r{r}",
                )
                if out.refined_title.strip():
                    card.title = out.refined_title.strip()
                if out.refined_method.strip():
                    card.core_method = out.refined_method.strip()
                if out.refined_experiment.strip():
                    card.experiment_outline = out.refined_experiment.strip()
                if out.reflection_note.strip():
                    card.critique_history.append(f"[Reflection r={r + 1}] {out.reflection_note.strip()}")
                if out.discard:
                    should_discard = True
                    break
            return card, should_discard

        reflected = await asyncio.gather(*(_reflect_card(idx, c) for idx, c in enumerate(state.cards)))
        kept: list[IdeaCard] = []
        discarded: list[IdeaCard] = []
        for card, discard_flag in reflected:
            if discard_flag:
                discarded.append(card)
            else:
                kept.append(card)

        # Keep at least 1 candidate so downstream stages always have material
        if not kept and discarded:
            kept.append(discarded.pop(0))

        for d in discarded:
            rej = f"REFLECTION_DISCARD:{d.title}"
            if rej not in state.rejected_history:
                state.rejected_history.append(rej)
        state.cards = kept
        return state


@register_operator("synergistic_hypothesis_refiner")
class SynergisticHypothesisRefiner(EvolutionOperator):
    """Synthesize new IdeaCards specifically explaining unexplained empirical counterexamples (HypoRefine)."""

    def __init__(self, num_counterexample_cards: int = 2) -> None:
        self.num_counterexample_cards = max(1, num_counterexample_cards)

    async def arun(self, state: IdeationState) -> IdeationState:
        unexplained = state.metadata.get("unexplained_observations", [])
        if not unexplained:
            unexplained = [o.model_dump() for o in state.knowledge.paper_pool.observations[:3]]
        if not unexplained:
            return state

        runtime = state.get_runtime()
        papers = state.knowledge.paper_pool.all_papers()
        paper_ctx = "\n".join(f"- [{p.paper_id}] {p.title}" for p in papers[:6])
        prompt = (
            f"Topic: {state.topic}\n"
            f"Unexplained counterexample observations:\n{unexplained}\n\n"
            f"Available literature mechanisms:\n{paper_ctx}\n\n"
            f"Generate {self.num_counterexample_cards} synergistic IdeaCards that explicitly explain "
            "and reconcile these counterexample regimes."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _CounterexampleCardsOutput,
            role="default",
            state=state,
            step_name="hyporefine_synergistic_refine",
        )
        for item in out.cards[: self.num_counterexample_cards]:
            if not item.title.strip():
                continue
            state.cards.append(
                IdeaCard(
                    card_id=_uid("card_hypo"),
                    title=item.title.strip(),
                    research_question=item.research_question.strip(),
                    motivation_and_gap=item.motivation_and_gap.strip(),
                    core_method=item.core_method.strip(),
                    experiment_outline=item.experiment_outline.strip(),
                    protected_novel_core=item.core_method.strip(),
                    critique_history=["[SynergisticRefine] Targeted unexplained counterexamples."],
                )
            )
        return state


@register_operator("protected_core_refiner")
class ProtectedCoreRefiner(EvolutionOperator):
    """Refine feasibility and experiments from critiques while strictly preserving `protected_novel_core`."""

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()

        async def _refine_one(idx: int, card: IdeaCard) -> None:
            invariant_core = (card.protected_novel_core or card.core_method).strip()
            prompt = (
                f"Topic: {state.topic}\n"
                f"Refine this IdeaCard to address all critiques while STRICTLY preserving its Protected Novel Core:\n"
                f"Title: {card.title}\n"
                f"Protected Novel Core (DO NOT DILUTE OR ERASE): {invariant_core}\n"
                f"Motivation & Gap: {card.motivation_and_gap}\n"
                f"Core Method: {card.core_method}\n"
                f"Experiment Outline: {card.experiment_outline}\n"
                f"Critiques to resolve: {card.critique_history[-4:]}"
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CardRefinementOutput,
                role="default",
                state=state,
                step_name=f"protected_core_refine_{idx}",
            )
            if out.motivation_and_gap.strip():
                card.motivation_and_gap = out.motivation_and_gap.strip()
            if out.core_method.strip():
                card.core_method = out.core_method.strip()
            if out.experiment_outline.strip():
                card.experiment_outline = out.experiment_outline.strip()
            # Hard invariant: never allow refinement to erase or overwrite protected_novel_core
            card.protected_novel_core = invariant_core
            card.critique_history.append(
                f"[ProtectedCoreRefiner] {out.review_summary or 'Feasibility repaired with core preserved.'}"
            )

        await asyncio.gather(*(_refine_one(idx, c) for idx, c in enumerate(state.cards)))
        return state
