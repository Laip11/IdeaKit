"""Multi-perspective evidence-grounded InnoEval reviewer and TreeReview/POPPER falsification auditor."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ideakit.core.coercion import (
    as_clean_str,
    coerce_float_in_range,
    coerce_question_status,
    coerce_str_list,
)
from ideakit.core.config import IdeaKitConfig
from ideakit.core.schema import CSResearchProposal, IdeaCard
from ideakit.core.state import IdeationState, RuntimeResources
from ideakit.eval.normalizer import CanonicalCardNormalizer, StyleAuditMetrics


class InnoEvalReport(BaseModel):
    """Structured multi-perspective review report aligned with ICML 2026 InnoEval."""

    item_id: str
    title: str
    novelty: float = Field(ge=1.0, le=10.0)
    soundness: float = Field(ge=1.0, le=10.0)
    feasibility: float = Field(ge=1.0, le=10.0)
    significance: float = Field(ge=1.0, le=10.0)
    clarity: float = Field(ge=1.0, le=10.0)
    overall_score: float = Field(ge=1.0, le=10.0)
    evidence_paper_ids: list[str] = Field(default_factory=list)
    evidence_github_repos: list[str] = Field(default_factory=list)
    panel_summaries: dict[str, str] = Field(default_factory=dict)
    style_audit: StyleAuditMetrics | None = None


class AuditQuestionNode(BaseModel):
    """Node in TreeReview + POPPER dynamic recursive falsification question tree."""

    node_id: str
    question: str
    depth: int
    status: Literal["verified", "doubtful", "falsified"]
    evidence_or_probe: str = ""
    children: list[AuditQuestionNode] = Field(default_factory=list)


class TreePopperReport(BaseModel):
    """Structured falsification and execution-gap audit report (TreeReview + POPPER)."""

    item_id: str
    title: str
    question_tree: list[AuditQuestionNode] = Field(default_factory=list)
    falsification_risk_score: float = Field(ge=0.0, le=10.0)
    execution_readiness_score: float = Field(ge=0.0, le=10.0)
    fatal_premise_flaws: list[str] = Field(default_factory=list)
    mvp_audit_verdict: str = ""


class _SingleJudgeOutput(BaseModel):
    score: float = Field(default=7.0, ge=1.0, le=10.0)
    summary: str = ""

    @field_validator("score", mode="before")
    @classmethod
    def _coerce_score(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 10.0, default=7.0)

    @field_validator("summary", mode="before")
    @classmethod
    def _coerce_summary(cls, value: Any) -> str:
        return as_clean_str(value)


class _AreaChairOutput(BaseModel):
    significance: float = Field(default=7.0, ge=1.0, le=10.0)
    clarity: float = Field(default=7.0, ge=1.0, le=10.0)
    summary: str = ""

    @field_validator("significance", "clarity", mode="before")
    @classmethod
    def _coerce_dims(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 10.0, default=7.0)

    @field_validator("summary", mode="before")
    @classmethod
    def _coerce_summary(cls, value: Any) -> str:
        return as_clean_str(value)


class _QuestionSpec(BaseModel):
    question: str
    status: Literal["verified", "doubtful", "falsified"] = "doubtful"
    evidence_or_probe: str = ""

    @field_validator("question", "evidence_or_probe", mode="before")
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, value: Any) -> str:
        return coerce_question_status(value)


class _QuestionTreeLayerOutput(BaseModel):
    questions: list[_QuestionSpec] = Field(default_factory=list)


class _PopperExecutionAuditOutput(BaseModel):
    falsification_risk_score: float = Field(default=4.0, ge=0.0, le=10.0)
    execution_readiness_score: float = Field(default=7.5, ge=0.0, le=10.0)
    fatal_premise_flaws: list[str] = Field(default_factory=list)
    mvp_audit_verdict: str = ""

    @field_validator("falsification_risk_score", mode="before")
    @classmethod
    def _coerce_risk(cls, value: Any) -> float:
        return coerce_float_in_range(value, 0.0, 10.0, default=4.0)

    @field_validator("execution_readiness_score", mode="before")
    @classmethod
    def _coerce_ready(cls, value: Any) -> float:
        return coerce_float_in_range(value, 0.0, 10.0, default=7.5)

    @field_validator("fatal_premise_flaws", mode="before")
    @classmethod
    def _coerce_flaws(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("mvp_audit_verdict", mode="before")
    @classmethod
    def _coerce_verdict(cls, value: Any) -> str:
        return as_clean_str(value)


def _resolve_eval_state(
    *,
    topic: str,
    config: IdeaKitConfig | None,
    runtime: RuntimeResources | None,
    state: IdeationState | None,
) -> tuple[IdeationState, bool]:
    if state is not None:
        if runtime is not None:
            state.bind_runtime(runtime)
        return state, False
    resolved_cfg = config or IdeaKitConfig()
    eval_state = IdeationState(topic=topic or "AI/CS research evaluation", config=resolved_cfg)
    owns_runtime = runtime is None
    if runtime is not None:
        eval_state.bind_runtime(runtime)
    return eval_state, owns_runtime


class InnoEvalReviewer:
    """Heterogeneous external-evidence-grounded 4-judge reviewer (ICML 2026 InnoEval)."""

    def __init__(
        self,
        normalizer: CanonicalCardNormalizer | None = None,
        *,
        limit_per_source: int = 4,
    ) -> None:
        self.normalizer = normalizer or CanonicalCardNormalizer()
        self.limit_per_source = max(1, limit_per_source)

    async def areview(
        self,
        item: CSResearchProposal | IdeaCard,
        *,
        topic: str = "",
        config: IdeaKitConfig | None = None,
        runtime: RuntimeResources | None = None,
        state: IdeationState | None = None,
    ) -> InnoEvalReport:
        eval_state, owns_runtime = _resolve_eval_state(
            topic=topic,
            config=config,
            runtime=runtime,
            state=state,
        )
        try:
            rt = eval_state.get_runtime()
            bundle = self.normalizer.normalize(item)
            card = bundle.card
            item_id = item.proposal_id if isinstance(item, CSResearchProposal) else item.card_id
            cutoff = eval_state.config.literature.cutoff_date

            # Step 1: Heterogeneous external evidence grounding (Papers + GitHub repos)
            method_words = " ".join(card.core_method.split()[:10])
            query = f"{card.title} {method_words}".strip()
            lit_sources = [
                s
                for s in eval_state.config.literature.sources
                if s in ("openalex", "semantic_scholar", "arxiv")
            ]
            papers_task = rt.literature.search_papers(
                query,
                limit_per_source=self.limit_per_source,
                sources=lit_sources or ["openalex", "arxiv"],
                cutoff_date=cutoff,
            )
            repos_task = rt.literature.search_github(
                card.title,
                limit=self.limit_per_source,
                cutoff_date=cutoff,
            )
            papers, repos = await asyncio.gather(papers_task, repos_task)

            paper_evidence = "\n".join(
                f"- [{p.paper_id}] ({p.year or '?'}) {p.title}: {(p.abstract or '')[:160]}"
                for p in papers[:8]
            ) or "(no matching prior papers)"
            repo_evidence = "\n".join(
                f"- [{r.full_name}] ({r.language or 'unknown'}) {r.description[:120]}"
                for r in repos[:5]
            ) or "(no matching repositories)"

            card_ctx = (
                f"Title: {card.title}\n"
                f"Research Question: {card.research_question}\n"
                f"Motivation & Gap: {card.motivation_and_gap}\n"
                f"Core Method: {card.core_method}\n"
                f"Experiment Outline: {card.experiment_outline}"
            )

            # Step 2: 4-judge complementary committee concurrently via role="critic"
            novelty_prompt = (
                f"[LiteratureNoveltyJudge]\n{card_ctx}\n\n"
                f"External Papers:\n{paper_evidence}\n"
                f"External GitHub Repos:\n{repo_evidence}\n\n"
                "Score novelty (1-10) against external evidence and summarize overlap risks."
            )
            soundness_prompt = (
                f"[MethodologySoundnessJudge]\n{card_ctx}\n\n"
                "Score theoretical & algorithmic soundness (1-10) and summarize consistency gaps."
            )
            feasibility_prompt = (
                f"[EmpiricalFeasibilityJudge]\n{card_ctx}\n\n"
                f"Reference Repos:\n{repo_evidence}\n\n"
                "Score baseline, ablation, and compute feasibility (1-10) and summarize execution risks."
            )
            chair_prompt = (
                f"[ImpactAreaChair]\n{card_ctx}\n\n"
                f"External Literature Context:\n{paper_evidence}\n\n"
                "Score scientific significance (1-10) and clarity (1-10), plus an overall calibration summary."
            )

            nov_out, snd_out, fea_out, chair_out = await asyncio.gather(
                rt.llm.agenerate_structured(
                    [{"role": "user", "content": novelty_prompt}],
                    _SingleJudgeOutput,
                    role="critic",
                    state=eval_state,
                    step_name="innoeval_novelty_judge",
                ),
                rt.llm.agenerate_structured(
                    [{"role": "user", "content": soundness_prompt}],
                    _SingleJudgeOutput,
                    role="critic",
                    state=eval_state,
                    step_name="innoeval_soundness_judge",
                ),
                rt.llm.agenerate_structured(
                    [{"role": "user", "content": feasibility_prompt}],
                    _SingleJudgeOutput,
                    role="critic",
                    state=eval_state,
                    step_name="innoeval_feasibility_judge",
                ),
                rt.llm.agenerate_structured(
                    [{"role": "user", "content": chair_prompt}],
                    _AreaChairOutput,
                    role="critic",
                    state=eval_state,
                    step_name="innoeval_area_chair",
                ),
            )

            novelty = max(1.0, min(10.0, float(nov_out.score)))
            soundness = max(1.0, min(10.0, float(snd_out.score)))
            feasibility = max(1.0, min(10.0, float(fea_out.score)))
            significance = max(1.0, min(10.0, float(chair_out.significance)))
            clarity = max(1.0, min(10.0, float(chair_out.clarity)))
            overall = round(
                0.25 * novelty
                + 0.25 * soundness
                + 0.20 * feasibility
                + 0.20 * significance
                + 0.10 * clarity,
                4,
            )

            return InnoEvalReport(
                item_id=item_id,
                title=item.title,
                novelty=novelty,
                soundness=soundness,
                feasibility=feasibility,
                significance=significance,
                clarity=clarity,
                overall_score=overall,
                evidence_paper_ids=[p.paper_id for p in papers],
                evidence_github_repos=[r.full_name for r in repos],
                panel_summaries={
                    "literature_novelty": nov_out.summary.strip(),
                    "methodology_soundness": snd_out.summary.strip(),
                    "empirical_feasibility": fea_out.summary.strip(),
                    "impact_area_chair": chair_out.summary.strip(),
                },
                style_audit=bundle.audit,
            )
        finally:
            if owns_runtime and eval_state.has_runtime():
                await eval_state.get_runtime().aclose()


class TreePopperAuditor:
    """Dynamic question-tree + POPPER falsification & MVP execution-gap auditor."""

    def __init__(
        self,
        max_depth: int = 2,
        max_branches: int = 3,
        normalizer: CanonicalCardNormalizer | None = None,
    ) -> None:
        self.max_depth = max(1, max_depth)
        self.max_branches = max(1, max_branches)
        self.normalizer = normalizer or CanonicalCardNormalizer()

    async def _expand_question_node(
        self,
        rt: RuntimeResources,
        eval_state: IdeationState,
        card_ctx: str,
        parent_node: AuditQuestionNode,
    ) -> None:
        if parent_node.status != "doubtful" or parent_node.depth >= self.max_depth:
            return
        child_depth = parent_node.depth + 1
        prompt = (
            f"Proposal Summary:\n{card_ctx}\n\n"
            f"Parent doubtful question (depth={parent_node.depth}): {parent_node.question}\n"
            f"Generate up to {self.max_branches} concrete, verifiable leaf sub-questions "
            "probing assumptions, confounders, or execution feasibility, each with status "
            "('verified', 'doubtful', or 'falsified') and `evidence_or_probe`."
        )
        out = await rt.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _QuestionTreeLayerOutput,
            role="critic",
            state=eval_state,
            step_name=f"treepopper_drill_{parent_node.node_id}",
        )
        for idx, spec in enumerate(out.questions[: self.max_branches]):
            child = AuditQuestionNode(
                node_id=f"{parent_node.node_id}_{idx + 1}",
                question=spec.question.strip(),
                depth=child_depth,
                status=spec.status,
                evidence_or_probe=spec.evidence_or_probe.strip(),
            )
            parent_node.children.append(child)
        if parent_node.children and child_depth < self.max_depth:
            await asyncio.gather(
                *(
                    self._expand_question_node(rt, eval_state, card_ctx, child)
                    for child in parent_node.children
                )
            )

    async def aaudit(
        self,
        item: CSResearchProposal | IdeaCard,
        *,
        topic: str = "",
        config: IdeaKitConfig | None = None,
        runtime: RuntimeResources | None = None,
        state: IdeationState | None = None,
    ) -> TreePopperReport:
        eval_state, owns_runtime = _resolve_eval_state(
            topic=topic,
            config=config,
            runtime=runtime,
            state=state,
        )
        try:
            rt = eval_state.get_runtime()
            bundle = self.normalizer.normalize(item)
            card = bundle.card
            item_id = item.proposal_id if isinstance(item, CSResearchProposal) else item.card_id
            compute_tier = item.compute_tier if isinstance(item, CSResearchProposal) else "academic_4_8x80g"
            mvp_text = item.mvp_pilot_experiment if isinstance(item, CSResearchProposal) else card.experiment_outline

            card_ctx = (
                f"Title: {card.title}\n"
                f"RQ: {card.research_question}\n"
                f"Gap: {card.motivation_and_gap}\n"
                f"Method: {card.core_method}\n"
                f"Experiment/MVP: {mvp_text}\n"
                f"Claimed Compute Tier: {compute_tier}"
            )

            root_prompt = (
                f"[TreeReview Root Question Generation]\n{card_ctx}\n\n"
                f"Generate up to {self.max_branches} high-level critical questions auditing "
                "core effectiveness, novelty, and baseline fairness. Assign status ('verified', 'doubtful', 'falsified')."
            )
            root_out = await rt.llm.agenerate_structured(
                [{"role": "user", "content": root_prompt}],
                _QuestionTreeLayerOutput,
                role="critic",
                state=eval_state,
                step_name="treepopper_root_questions",
            )
            roots = [
                AuditQuestionNode(
                    node_id=f"q{idx + 1}",
                    question=spec.question.strip(),
                    depth=1,
                    status=spec.status,
                    evidence_or_probe=spec.evidence_or_probe.strip(),
                )
                for idx, spec in enumerate(root_out.questions[: self.max_branches])
            ]
            if roots and self.max_depth > 1:
                await asyncio.gather(
                    *(self._expand_question_node(rt, eval_state, card_ctx, node) for node in roots)
                )

            def _flatten_nodes(nodes: list[AuditQuestionNode]) -> list[str]:
                lines: list[str] = []
                for n in nodes:
                    lines.append(f"- [d={n.depth} status={n.status}] {n.question} ({n.evidence_or_probe})")
                    lines.extend(_flatten_nodes(n.children))
                return lines

            tree_summary = "\n".join(_flatten_nodes(roots))
            popper_prompt = (
                f"[POPPER Sequential Falsification & Ideation-Execution Gap Audit]\n{card_ctx}\n\n"
                f"Question Tree Findings:\n{tree_summary}\n\n"
                "Check for uncontrolled confounders, missing trivial strong baselines, and whether "
                f"`{mvp_text}` can actually falsify the core hypothesis under `{compute_tier}`.\n"
                "Return falsification_risk_score (0-10, higher=riskier), execution_readiness_score (0-10), "
                "fatal_premise_flaws, and mvp_audit_verdict."
            )
            popper_out = await rt.llm.agenerate_structured(
                [{"role": "user", "content": popper_prompt}],
                _PopperExecutionAuditOutput,
                role="critic",
                state=eval_state,
                step_name="treepopper_final_audit",
            )

            return TreePopperReport(
                item_id=item_id,
                title=item.title,
                question_tree=roots,
                falsification_risk_score=max(0.0, min(10.0, float(popper_out.falsification_risk_score))),
                execution_readiness_score=max(0.0, min(10.0, float(popper_out.execution_readiness_score))),
                fatal_premise_flaws=[f.strip() for f in popper_out.fatal_premise_flaws if f and f.strip()],
                mvp_audit_verdict=popper_out.mvp_audit_verdict.strip(),
            )
        finally:
            if owns_runtime and eval_state.has_runtime():
                await eval_state.get_runtime().aclose()
