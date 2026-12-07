"""Slot 3: Critique operators for prior-art collision checks, 5-criteria review, audits, and UCB."""

from __future__ import annotations

import asyncio
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator

from ideakit.backends.embeddings import l2_normalize
from ideakit.backends.literature import deduplicate_and_merge_papers
from ideakit.core.coercion import as_clean_str, coerce_bool, coerce_float_in_range, coerce_str_list
from ideakit.core.operator import CritiqueOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import IdeaCard, PaperRecord
from ideakit.core.state import IdeationState
from ideakit.operators.proposer_ops import ML_IDEATION_PATTERNS


class _CollisionJudgmentOutput(BaseModel):
    novelty_score: float = Field(default=7.0, ge=1.0, le=10.0)
    is_collision: bool = False
    overlap_explanation: str = ""

    @field_validator("novelty_score", mode="before")
    @classmethod
    def _coerce_nov(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 10.0, default=7.0)

    @field_validator("is_collision", mode="before")
    @classmethod
    def _coerce_col(cls, value: Any) -> bool:
        return coerce_bool(value, default=False)

    @field_validator("overlap_explanation", mode="before")
    @classmethod
    def _coerce_expl(cls, value: Any) -> str:
        return as_clean_str(value)


class _FiveCriteriaOutput(BaseModel):
    clarity: float = Field(default=4.0, ge=1.0, le=5.0)
    relevance: float = Field(default=4.0, ge=1.0, le=5.0)
    originality: float = Field(default=4.0, ge=1.0, le=5.0)
    feasibility: float = Field(default=4.0, ge=1.0, le=5.0)
    significance: float = Field(default=4.0, ge=1.0, le=5.0)
    feedback: str = ""

    @field_validator("clarity", "relevance", "originality", "feasibility", "significance", mode="before")
    @classmethod
    def _coerce_dim(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 5.0, default=4.0)

    @field_validator("feedback", mode="before")
    @classmethod
    def _coerce_fb(cls, value: Any) -> str:
        return as_clean_str(value)


class _PatternAuditOutput(BaseModel):
    pattern_audit_score: float = Field(default=7.0, ge=1.0, le=10.0)
    flaw_findings: list[str] = Field(default_factory=list)
    remediation: str = ""

    @field_validator("pattern_audit_score", mode="before")
    @classmethod
    def _coerce_score(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 10.0, default=7.0)

    @field_validator("flaw_findings", mode="before")
    @classmethod
    def _coerce_flaws(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("remediation", mode="before")
    @classmethod
    def _coerce_rem(cls, value: Any) -> str:
        return as_clean_str(value)


class _ObsVerdictItem(BaseModel):
    obs_id: str
    explained: bool = True

    @field_validator("obs_id", mode="before")
    @classmethod
    def _coerce_id(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("explained", mode="before")
    @classmethod
    def _coerce_exp(cls, value: Any) -> bool:
        return coerce_bool(value, default=True)


class _CounterexampleEvalOutput(BaseModel):
    verdicts: list[_ObsVerdictItem] = Field(default_factory=list)
    notes: str = ""


@register_operator("nearest_prior_art_collision_checker")
class NearestPriorArtCollisionChecker(CritiqueOperator):
    """Run secondary retrieval per card, compute max cosine similarity, and audit overlap (SciMON/IdeaSpark)."""

    def __init__(
        self,
        queries_per_card: int = 2,
        collision_sim_threshold: float = 0.85,
    ) -> None:
        self.queries_per_card = max(1, queries_per_card)
        self.collision_sim_threshold = collision_sim_threshold

    def _build_card_queries(self, card: IdeaCard) -> list[str]:
        q1 = card.title.strip()
        method_words = " ".join(card.core_method.strip().split()[:10])
        q2 = f"{q1} {method_words}".strip()
        queries = [q for q in (q1, q2) if q]
        return list(dict.fromkeys(queries))[: self.queries_per_card]

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()
        cutoff = state.config.literature.cutoff_date

        all_queries: list[str] = []
        for card in state.cards:
            all_queries.extend(self._build_card_queries(card))
        unique_queries = list(dict.fromkeys(all_queries))

        if unique_queries:
            batches = await asyncio.gather(
                *(
                    runtime.literature.search_papers(
                        q,
                        limit_per_source=4,
                        cutoff_date=cutoff,
                    )
                    for q in unique_queries
                )
            )
            new_papers = deduplicate_and_merge_papers([p for b in batches for p in b])
            state.knowledge.paper_pool.add_papers(new_papers)

        pool_papers: list[PaperRecord] = state.knowledge.paper_pool.all_papers()
        card_texts = [f"{c.title}\n{c.core_method}" for c in state.cards]
        card_embs = l2_normalize(await runtime.embeddings.aembed(card_texts, state=state))

        if pool_papers:
            paper_texts = [f"{p.title}\n{p.abstract}" for p in pool_papers]
            paper_embs = l2_normalize(await runtime.embeddings.aembed(paper_texts, state=state))
            sim_matrix = np.clip(
                card_embs.astype(np.float64) @ paper_embs.astype(np.float64).T,
                -1.0,
                1.0,
            )
        else:
            sim_matrix = np.zeros((len(state.cards), 0), dtype=np.float64)

        async def _judge_card(idx: int, card: IdeaCard) -> None:
            if sim_matrix.shape[1] > 0:
                row_sims = sim_matrix[idx]
                top_indices = np.argsort(-row_sims)[:3]
                max_sim = float(row_sims[int(top_indices[0])])
                nearest_papers = [
                    (pool_papers[int(pi)], float(row_sims[int(pi)])) for pi in top_indices
                ]
            else:
                max_sim = 0.0
                nearest_papers = []

            nearest_desc = "\n".join(
                f"- [{p.paper_id}] (sim={s:.3f}) {p.title}: {(p.abstract or '')[:180]}"
                for p, s in nearest_papers
            ) or "(no prior papers in pool)"

            prompt = (
                f"Evaluate novelty collision risk for candidate idea:\n"
                f"Title: {card.title}\n"
                f"Core Method: {card.core_method}\n"
                f"Protected Core: {card.protected_novel_core}\n\n"
                f"Nearest retrieved prior art (max cosine sim = {max_sim:.3f}):\n{nearest_desc}\n\n"
                "Assign novelty_score (1.0=exact duplicate, 10.0=highly original), is_collision (bool), "
                "and concise overlap_explanation."
            )
            judgment = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CollisionJudgmentOutput,
                role="critic",
                state=state,
                step_name=f"collision_check_{idx}",
            )
            novelty = max(1.0, min(10.0, float(judgment.novelty_score)))
            collided = (
                bool(judgment.is_collision)
                or max_sim >= self.collision_sim_threshold
                or novelty < 5.0
            )
            card.scores["max_prior_sim"] = round(max_sim, 4)
            card.scores["novelty_score"] = novelty
            card.scores["collision_flag"] = 1.0 if collided else 0.0

            if collided or judgment.overlap_explanation.strip():
                top_title = nearest_papers[0][0].title if nearest_papers else "none"
                msg = (
                    f"[PriorArtCollision sim={max_sim:.3f}, novelty={novelty:.1f}, "
                    f"nearest='{top_title}'] {judgment.overlap_explanation.strip()}"
                )
                card.critique_history.append(msg)
            if collided and novelty <= 4.0:
                rej = f"COLLISION:{card.title}"
                if rej not in state.rejected_history:
                    state.rejected_history.append(rej)

        await asyncio.gather(*(_judge_card(idx, c) for idx, c in enumerate(state.cards)))
        return state


@register_operator("parallel_five_criteria_validators")
class ParallelFiveCriteriaValidators(CritiqueOperator):
    """Score each IdeaCard concurrently along ResearchAgent's 5 criteria (1-5 scale)."""

    def __init__(self, pass_threshold: float = 3.8) -> None:
        self.pass_threshold = pass_threshold

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()

        async def _validate_card(idx: int, card: IdeaCard) -> None:
            prompt = (
                f"Review this research IdeaCard on ResearchAgent's 5 criteria (1.0 to 5.0):\n"
                f"Title: {card.title}\n"
                f"Research Question: {card.research_question}\n"
                f"Motivation & Gap: {card.motivation_and_gap}\n"
                f"Core Method: {card.core_method}\n"
                f"Experiment Outline: {card.experiment_outline}\n\n"
                "Score clarity, relevance, originality, feasibility, significance (1..5) and give actionable feedback."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _FiveCriteriaOutput,
                role="critic",
                state=state,
                step_name=f"five_criteria_val_{idx}",
            )
            dims = {
                "clarity": max(1.0, min(5.0, float(out.clarity))),
                "relevance": max(1.0, min(5.0, float(out.relevance))),
                "originality": max(1.0, min(5.0, float(out.originality))),
                "feasibility": max(1.0, min(5.0, float(out.feasibility))),
                "significance": max(1.0, min(5.0, float(out.significance))),
            }
            for k, v in dims.items():
                card.scores[k] = v
            mean_score = sum(dims.values()) / 5.0
            card.scores["validator_mean"] = round(mean_score, 4)

            weak = [k for k, v in dims.items() if v < self.pass_threshold]
            if weak or out.feedback.strip():
                card.critique_history.append(
                    f"[5Criteria mean={mean_score:.2f}, weak={weak}] {out.feedback.strip()}"
                )

        await asyncio.gather(*(_validate_card(idx, c) for idx, c in enumerate(state.cards)))
        return state


@register_operator("pattern_failure_mode_auditor")
class PatternFailureModeAuditor(CritiqueOperator):
    """Audit each IdeaCard against pattern-specific fatal reviewer flaws (IdeaSpark)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()
        pattern_by_id = {p["pattern_id"]: p for p in ML_IDEATION_PATTERNS}
        card_pattern_map: dict[str, str] = state.metadata.get("card_pattern_map", {})

        async def _audit_card(idx: int, card: IdeaCard) -> None:
            pid = card_pattern_map.get(card.card_id, "")
            pattern = pattern_by_id.get(pid)
            flaws = (
                pattern["fatal_reviewer_flaws"]
                if pattern is not None
                else [
                    "Gains stem from extra parameters/compute rather than algorithmic insight.",
                    "Baselines or ablations are too weak to isolate the claimed mechanism.",
                ]
            )
            prompt = (
                f"Audit this IdeaCard ruthlessly against known fatal reviewer flaws for its pattern ({pid or 'general'}):\n"
                f"Fatal flaws checklist: {flaws}\n"
                f"Title: {card.title}\n"
                f"Core Method: {card.core_method}\n"
                f"Experiment Outline: {card.experiment_outline}\n\n"
                "Return pattern_audit_score (1-10), flaw_findings, and concrete remediation."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _PatternAuditOutput,
                role="critic",
                state=state,
                step_name=f"pattern_audit_{idx}",
            )
            score = max(1.0, min(10.0, float(out.pattern_audit_score)))
            card.scores["pattern_audit_score"] = score
            card.critique_history.append(
                f"[PatternAudit {pid or 'general'} score={score:.1f}] "
                f"Findings={out.flaw_findings}; Fix={out.remediation.strip()}"
            )

        await asyncio.gather(*(_audit_card(idx, c) for idx, c in enumerate(state.cards)))
        return state


@register_operator("counterexample_evaluator_ucb")
class CounterexampleEvaluatorUCB(CritiqueOperator):
    """Evaluate hypotheses against empirical observations with exact UCB scoring (HypoRefine)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        observations = state.knowledge.paper_pool.observations
        runtime = state.get_runtime()

        prev_total_steps = int(state.metadata.get("ucb_total_steps", 0))
        new_total_steps = prev_total_steps + len(state.cards)
        state.metadata["ucb_total_steps"] = new_total_steps

        if not observations:
            for card in state.cards:
                visits = int(card.scores.get("ucb_visits", 0)) + 1
                acc = float(card.scores.get("empirical_acc", 0.5))
                ucb = acc + self.alpha * math.sqrt(math.log(new_total_steps + 1) / visits)
                card.scores["ucb_visits"] = float(visits)
                card.scores["empirical_acc"] = acc
                card.scores["ucb_score"] = ucb
            return state

        obs_block = "\n".join(
            f"- [{obs.obs_id}] context={obs.input_context} | observed={obs.observed_behavior} | metric={obs.metric_or_error}"
            for obs in observations
        )

        async def _eval_card(idx: int, card: IdeaCard) -> tuple[IdeaCard, set[str]]:
            prompt = (
                f"Evaluate whether the following hypothesis card explains each empirical observation.\n"
                f"Card Title: {card.title}\n"
                f"Core Method: {card.core_method}\n"
                f"Protected Core: {card.protected_novel_core}\n\n"
                f"Empirical Observations:\n{obs_block}\n\n"
                "Return one verdict `{obs_id, explained}` per observation."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CounterexampleEvalOutput,
                role="critic",
                state=state,
                step_name=f"ucb_eval_{idx}",
            )
            verdict_map = {v.obs_id: bool(v.explained) for v in out.verdicts}
            explained_count = sum(1 for obs in observations if verdict_map.get(obs.obs_id, False))
            batch_acc = explained_count / len(observations)

            prev_visits = int(card.scores.get("ucb_visits", 0))
            prev_acc = float(card.scores.get("empirical_acc", 0.0))
            visits = prev_visits + 1
            empirical_acc = (
                batch_acc
                if prev_visits == 0
                else (prev_acc * prev_visits + batch_acc) / float(visits)
            )
            ucb_score = empirical_acc + self.alpha * math.sqrt(math.log(new_total_steps + 1) / float(visits))

            card.scores["empirical_acc"] = empirical_acc
            card.scores["ucb_visits"] = float(visits)
            card.scores["ucb_score"] = ucb_score

            unexplained_ids = {obs.obs_id for obs in observations if not verdict_map.get(obs.obs_id, False)}
            if unexplained_ids:
                card.critique_history.append(
                    f"[UCB acc={empirical_acc:.2f}, visits={visits}, ucb={ucb_score:.3f}] "
                    f"Unexplained observations: {sorted(unexplained_ids)}"
                )
            return card, unexplained_ids

        eval_results = await asyncio.gather(*(_eval_card(idx, c) for idx, c in enumerate(state.cards)))
        best_card, best_unexplained = max(
            eval_results,
            key=lambda pair: (pair[0].scores.get("empirical_acc", 0.0), pair[0].scores.get("ucb_score", 0.0)),
        )
        _ = best_card
        unexplained_payload = [
            obs.model_dump() for obs in observations if obs.obs_id in best_unexplained
        ]
        state.metadata["unexplained_observations"] = unexplained_payload
        return state
