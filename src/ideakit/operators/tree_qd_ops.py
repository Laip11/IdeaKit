"""Tree search and Quality-Diversity operators for MOOSE-Chem2, IRIS, FlowPIE, and IDEAgent."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ideakit.core.coercion import as_clean_str, coerce_compute_tier, coerce_float_in_range
from ideakit.core.engines import (
    load_qd_archive,
    load_search_tree,
    save_qd_archive,
    save_search_tree,
)
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import IdeaCard
from ideakit.core.state import IdeationState

_BEAM_LEVEL_PROMPTS = {
    1: ("Conceptual Direction", "propose abstract conceptual directions and theoretical breakthroughs"),
    2: ("Architectural Module", "specify concrete architectural modules and component interactions"),
    3: ("Algorithmic & Mathematical Detail", "formalize objectives, equations, complexity bounds, and algorithms"),
    4: ("Verification Protocol", "complete falsifiable MVP experiments, strong baselines, and ablations"),
}


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class _BeamBranchItem(BaseModel):
    title: str
    research_question: str = ""
    motivation_and_gap: str = ""
    core_method: str
    experiment_outline: str = ""
    protected_novel_core: str = ""

    @field_validator(
        "title",
        "research_question",
        "motivation_and_gap",
        "core_method",
        "experiment_outline",
        "protected_novel_core",
        mode="before",
    )
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _BeamExpansionOutput(BaseModel):
    branches: list[_BeamBranchItem] = Field(default_factory=list)


class _BeamScoreOutput(BaseModel):
    score: float = Field(default=0.75, ge=0.0, le=1.0)
    rationale: str = ""

    @field_validator("score", mode="before")
    @classmethod
    def _coerce_score(cls, value: Any) -> float:
        return coerce_float_in_range(value, 0.0, 1.0, default=0.75, allow_rescaling_to_unit=True)

    @field_validator("rationale", mode="before")
    @classmethod
    def _coerce_rat(cls, value: Any) -> str:
        return as_clean_str(value)


class _MCTSNodeCardOutput(BaseModel):
    title: str
    research_question: str
    motivation_and_gap: str
    core_method: str
    experiment_outline: str
    protected_novel_core: str = ""
    sub_question: str = ""

    @field_validator(
        "title",
        "research_question",
        "motivation_and_gap",
        "core_method",
        "experiment_outline",
        "protected_novel_core",
        "sub_question",
        mode="before",
    )
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _MCTSRewardOutput(BaseModel):
    reward: float = Field(default=0.75, ge=0.0, le=1.0)
    novelty: float = Field(default=0.75, ge=0.0, le=1.0)
    feasibility: float = Field(default=0.75, ge=0.0, le=1.0)
    rigor: float = Field(default=0.75, ge=0.0, le=1.0)
    critique: str = ""

    @field_validator("reward", "novelty", "feasibility", "rigor", mode="before")
    @classmethod
    def _coerce_unit_scores(cls, value: Any) -> float:
        return coerce_float_in_range(value, 0.0, 1.0, default=0.75, allow_rescaling_to_unit=True)

    @field_validator("critique", mode="before")
    @classmethod
    def _coerce_crit(cls, value: Any) -> str:
        return as_clean_str(value)


class _FlowQueryOutput(BaseModel):
    query: str
    target_weakness: str = ""

    @field_validator("query", "target_weakness", mode="before")
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _QDCandidateOutput(BaseModel):
    title: str
    research_question: str
    motivation_and_gap: str
    core_method: str
    experiment_outline: str
    protected_novel_core: str = ""
    lineage_note: str = ""

    @field_validator(
        "title",
        "research_question",
        "motivation_and_gap",
        "core_method",
        "experiment_outline",
        "protected_novel_core",
        "lineage_note",
        mode="before",
    )
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _QDBatchOutput(BaseModel):
    candidates: list[_QDCandidateOutput] = Field(default_factory=list)


class _QDNicheEvalOutput(BaseModel):
    rigor_score: float = Field(default=0.75, ge=0.0, le=1.0)
    paradigm: str = "architectural"
    compute_tier: str = "academic_4_8x80g"
    critique: str = ""

    @field_validator("rigor_score", mode="before")
    @classmethod
    def _coerce_rigor(cls, value: Any) -> float:
        return coerce_float_in_range(value, 0.0, 1.0, default=0.75, allow_rescaling_to_unit=True)

    @field_validator("compute_tier", mode="before")
    @classmethod
    def _coerce_tier(cls, value: Any) -> str:
        return coerce_compute_tier(value)

    @field_validator("paradigm", "critique", mode="before")
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


@register_operator("hierarchical_beam_expander")
class HierarchicalBeamExpander(BaseOperator):
    """Expand active beam frontier across 4 coarse-to-fine abstraction levels (MOOSE-Chem2)."""

    def __init__(self, branches_per_node: int = 2) -> None:
        self.branches_per_node = max(1, branches_per_node)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        tree = load_search_tree(state)
        level = int(state.metadata.get("beam_level", 1))
        level_name, level_goal = _BEAM_LEVEL_PROMPTS.get(
            level,
            ("Refinement", "refine the candidate research proposal"),
        )
        inspirations = state.metadata.get("screened_inspirations", [])
        papers = state.knowledge.paper_pool.all_papers()
        paper_ctx = "\n".join(f"- [{p.paper_id}] {p.title}: {(p.abstract or '')[:140]}" for p in papers[:6])

        frontier_ids = [nid for nid in tree.active_frontier if nid in tree.nodes] or [tree.root_id]
        newly_expanded: list[str] = []

        async def _expand_parent(parent_id: str) -> list[tuple[str, _BeamBranchItem]]:
            parent_node = tree.nodes[parent_id]
            parent_ctx = (
                f"Parent Card: {parent_node.card.title} | Method: {parent_node.card.core_method}"
                if parent_node.card is not None
                else f"Root Topic: {state.topic}"
            )
            prompt = (
                f"Topic: {state.topic}\n"
                f"Beam Level {level}/4 ({level_name}): {level_goal}.\n"
                f"{parent_ctx}\n"
                f"Screened inspirations: {inspirations}\n"
                f"Literature:\n{paper_ctx}\n\n"
                f"Produce {self.branches_per_node} distinct candidate branches in `branches`."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _BeamExpansionOutput,
                role="default",
                state=state,
                step_name=f"moose_beam_l{level}_{parent_id}",
            )
            branches = out.branches[: self.branches_per_node]
            if not branches:
                branches = [
                    _BeamBranchItem(
                        title=parent_node.card.title if parent_node.card else f"{state.topic} ({level_name})",
                        core_method=(
                            parent_node.card.core_method
                            if parent_node.card
                            else f"Refined {level_name} formulation for {state.topic}."
                        ),
                    )
                ]
            return [(parent_id, item) for item in branches]

        expanded_groups = await asyncio.gather(*(_expand_parent(pid) for pid in frontier_ids))
        for group in expanded_groups:
            for parent_id, item in group:
                parent_node = tree.nodes[parent_id]
                parent_card = parent_node.card
                nid = _uid(f"beam_l{level}")
                core = (
                    item.protected_novel_core
                    or (parent_card.protected_novel_core if parent_card else "")
                    or item.core_method
                ).strip()
                card = IdeaCard(
                    card_id=_uid("card_moose"),
                    title=(item.title or (parent_card.title if parent_card else state.topic)).strip(),
                    research_question=(
                        item.research_question
                        or (parent_card.research_question if parent_card else f"How to solve {state.topic}?")
                    ).strip(),
                    motivation_and_gap=(
                        item.motivation_and_gap
                        or (parent_card.motivation_and_gap if parent_card else "Identified bottleneck.")
                    ).strip(),
                    core_method=item.core_method.strip(),
                    experiment_outline=(
                        item.experiment_outline
                        or (parent_card.experiment_outline if parent_card else "Pilot benchmark comparison.")
                    ).strip(),
                    protected_novel_core=core,
                    inspiration_paper_ids=list(parent_card.inspiration_paper_ids if parent_card else []),
                )
                tree.add_child(
                    parent_id,
                    nid,
                    action=f"level_{level}_{level_name.lower().replace(' ', '_')}",
                    card=card,
                )
                newly_expanded.append(nid)

        state.metadata["last_expanded_node_ids"] = newly_expanded
        save_search_tree(state, tree)
        return state


@register_operator("hierarchical_beam_evaluator")
class HierarchicalBeamEvaluator(BaseOperator):
    """Score newly generated hierarchical beam nodes for top-B pruning (MOOSE-Chem2)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        expanded_ids: list[str] = state.metadata.get("last_expanded_node_ids", [])
        if not expanded_ids:
            return state
        runtime = state.get_runtime()
        tree = load_search_tree(state)
        level = int(state.metadata.get("beam_level", 1))

        async def _score_node(nid: str) -> tuple[str, float, str]:
            node = tree.nodes[nid]
            card = node.card
            assert card is not None
            prompt = (
                f"Evaluate Beam Level {level} candidate:\n"
                f"Title: {card.title}\nMethod: {card.core_method}\nExperiment: {card.experiment_outline}\n"
                "Return quality score in [0.0, 1.0] and brief rationale."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _BeamScoreOutput,
                role="critic",
                state=state,
                step_name=f"moose_eval_l{level}_{nid}",
            )
            return nid, float(out.score), out.rationale

        scored = await asyncio.gather(
            *(_score_node(nid) for nid in expanded_ids if nid in tree.nodes and tree.nodes[nid].card)
        )
        for nid, score, rationale in scored:
            node = tree.nodes[nid]
            node.visits = 1
            node.total_value = score
            if node.card is not None:
                node.card.scores["beam_score"] = score
                if rationale.strip():
                    node.card.critique_history.append(f"[Beam L{level} score={score:.2f}] {rationale.strip()}")
        save_search_tree(state, tree)
        return state


@register_operator("mcts_multi_action_expander")
class MCTSMultiActionExpander(BaseOperator):
    """Expand selected UCT node using 4 discrete actions including QA retrieval synthesis (IRIS)."""

    def __init__(
        self,
        actions: tuple[str, ...] = (
            "expand_mechanism",
            "retrieve_qa_synthesis",
            "critique_and_fix",
            "cross_pollinate",
        ),
    ) -> None:
        self.actions = actions

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        tree = load_search_tree(state)
        parent_id = str(state.metadata.get("selected_tree_node_id") or tree.root_id)
        if parent_id not in tree.nodes:
            parent_id = tree.root_id
        parent_node = tree.nodes[parent_id]

        used_actions = {
            tree.nodes[cid].action for cid in parent_node.children_ids if cid in tree.nodes
        }
        step = int(state.metadata.get("tree_step", 0))
        untried = [a for a in self.actions if a not in used_actions]
        if step == 1 and "retrieve_qa_synthesis" in untried:
            action = "retrieve_qa_synthesis"
        else:
            action = untried[0] if untried else self.actions[step % len(self.actions)]

        parent_card = parent_node.card
        extra_evidence = ""
        if action == "retrieve_qa_synthesis":
            sub_q = (
                f"{state.topic} {parent_card.title}" if parent_card else f"{state.topic} bottleneck mechanism"
            )
            retrieved = await runtime.literature.search_papers(
                sub_q,
                limit_per_source=4,
                cutoff_date=state.config.literature.cutoff_date,
            )
            state.knowledge.paper_pool.add_papers(retrieved)
            extra_evidence = "\n".join(
                f"- [{p.paper_id}] {p.title}: {(p.abstract or '')[:140]}" for p in retrieved[:4]
            )
            qa_log = list(state.metadata.setdefault("iris_qa_queries", []))
            qa_log.append(sub_q)
            state.metadata["iris_qa_queries"] = qa_log
        elif action == "cross_pollinate":
            peers = [
                n.card
                for n in tree.nodes.values()
                if n.node_id != parent_id and n.card is not None
            ]
            if peers:
                extra_evidence = f"Peer branch to cross-pollinate: {peers[0].title} — {peers[0].core_method}"

        papers = state.knowledge.paper_pool.all_papers()
        pool_ctx = "\n".join(f"- [{p.paper_id}] {p.title}" for p in papers[:6])
        parent_desc = (
            f"Parent Card: {parent_card.title}\nMethod: {parent_card.core_method}\nExp: {parent_card.experiment_outline}"
            if parent_card is not None
            else f"Root Topic: {state.topic}"
        )
        prompt = (
            f"Topic: {state.topic}\n"
            f"MCTS Action: `{action}`\n"
            f"{parent_desc}\n"
            f"Literature pool:\n{pool_ctx}\n"
            f"Action-specific context:\n{extra_evidence}\n\n"
            "Synthesize an improved child IdeaCard executing this action."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _MCTSNodeCardOutput,
            role="default",
            state=state,
            step_name=f"iris_mcts_{action}_s{step}",
        )
        child_id = _uid(f"mcts_s{step}")
        core = (
            out.protected_novel_core
            or (parent_card.protected_novel_core if parent_card else "")
            or out.core_method
        ).strip()
        child_card = IdeaCard(
            card_id=_uid("card_iris"),
            title=out.title.strip(),
            research_question=out.research_question.strip(),
            motivation_and_gap=out.motivation_and_gap.strip(),
            core_method=out.core_method.strip(),
            experiment_outline=out.experiment_outline.strip(),
            protected_novel_core=core,
            inspiration_paper_ids=[p.paper_id for p in papers[:3]],
            critique_history=[f"[IRIS action={action}] {out.sub_question or 'Expanded node.'}"],
        )
        # Child visits MUST start at 0; only backpropagate() increments visits!
        tree.add_child(parent_id, child_id, action=action, card=child_card)
        state.metadata["last_expanded_node_ids"] = [child_id]
        save_search_tree(state, tree)
        return state


@register_operator("mcts_critic_evaluator")
class MCTSCriticEvaluator(BaseOperator):
    """Evaluate expanded MCTS child nodes with critic reward in [0, 1] (IRIS)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        expanded_ids: list[str] = state.metadata.get("last_expanded_node_ids", [])
        if not expanded_ids:
            return state
        runtime = state.get_runtime()
        tree = load_search_tree(state)
        rewards: dict[str, float] = {}

        async def _eval_one(nid: str) -> tuple[str, _MCTSRewardOutput]:
            node = tree.nodes[nid]
            card = node.card
            assert card is not None
            prompt = (
                f"Evaluate MCTS node `{nid}` (action={node.action}):\n"
                f"Title: {card.title}\nMethod: {card.core_method}\nExperiment: {card.experiment_outline}\n"
                "Return scalar reward and sub-scores (novelty, feasibility, rigor) in [0, 1]."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _MCTSRewardOutput,
                role="critic",
                state=state,
                step_name=f"iris_eval_{nid}",
            )
            return nid, out

        results = await asyncio.gather(
            *(_eval_one(nid) for nid in expanded_ids if nid in tree.nodes and tree.nodes[nid].card)
        )
        for nid, out in results:
            node = tree.nodes[nid]
            reward = max(0.0, min(1.0, float(out.reward)))
            node.sub_scores = {
                "novelty": float(out.novelty),
                "feasibility": float(out.feasibility),
                "rigor": float(out.rigor),
            }
            if node.card is not None and out.critique.strip():
                node.card.critique_history.append(f"[MCTS reward={reward:.2f}] {out.critique.strip()}")
            rewards[nid] = reward

        state.metadata["last_evaluated_rewards"] = rewards
        save_search_tree(state, tree)
        return state


@register_operator("flow_guided_mcts_expander")
class FlowGuidedMCTSExpander(BaseOperator):
    """Flow-guided reverse literature query + population crossover/mutation (FlowPIE)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        tree = load_search_tree(state)
        step = int(state.metadata.get("tree_step", 0))
        parent_id = str(state.metadata.get("selected_tree_node_id") or tree.root_id)
        if parent_id not in tree.nodes:
            parent_id = tree.root_id
        parent_node = tree.nodes[parent_id]
        parent_card = parent_node.card

        # Compute information-gain flow weights from sub_scores deficits (1 - score)
        subs = parent_node.sub_scores or {"novelty": 0.5, "feasibility": 0.5, "rigor": 0.5}
        flow_weights = {k: max(0.05, 1.0 - float(v)) for k, v in subs.items()}
        weakest_axis = max(flow_weights, key=lambda k: flow_weights[k])

        query_prompt = (
            f"Topic: {state.topic}\n"
            f"Target weakness axis (highest info-gain flow): {weakest_axis} (weights={flow_weights})\n"
            f"Current node: {parent_card.title if parent_card else state.topic}\n"
            "Formulate a targeted literature search query to retrieve evidence addressing this weakness."
        )
        q_out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": query_prompt}],
            _FlowQueryOutput,
            role="cheap",
            state=state,
            step_name=f"flowpie_reverse_query_s{step}",
        )
        dyn_query = q_out.query.strip() or f"{state.topic} {weakest_axis}"
        dyn_log = list(state.metadata.setdefault("flowpie_dynamic_queries", []))
        dyn_log.append(dyn_query)
        state.metadata["flowpie_dynamic_queries"] = dyn_log

        evidence = await runtime.literature.search_papers(
            dyn_query,
            limit_per_source=4,
            cutoff_date=state.config.literature.cutoff_date,
        )
        state.knowledge.paper_pool.add_papers(evidence)
        ev_text = "\n".join(f"- [{p.paper_id}] {p.title}: {(p.abstract or '')[:140]}" for p in evidence[:4])

        expand_prompt = (
            f"Topic: {state.topic}\n"
            f"Flow-guided improvement targeting `{weakest_axis}`.\n"
            f"Parent: {parent_card.title if parent_card else state.topic}\n"
            f"Newly retrieved targeted evidence:\n{ev_text}\n\n"
            "Synthesize a stronger child IdeaCard resolving the weakness."
        )
        c_out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": expand_prompt}],
            _MCTSNodeCardOutput,
            role="default",
            state=state,
            step_name=f"flowpie_expand_s{step}",
        )
        child_id = _uid(f"flow_s{step}")
        core = (
            c_out.protected_novel_core
            or (parent_card.protected_novel_core if parent_card else "")
            or c_out.core_method
        ).strip()
        child_card = IdeaCard(
            card_id=_uid("card_flow"),
            title=c_out.title.strip(),
            research_question=c_out.research_question.strip(),
            motivation_and_gap=c_out.motivation_and_gap.strip(),
            core_method=c_out.core_method.strip(),
            experiment_outline=c_out.experiment_outline.strip(),
            protected_novel_core=core,
            inspiration_paper_ids=[p.paper_id for p in evidence[:3]],
            critique_history=[f"[FlowPIE target={weakest_axis}, query='{dyn_query}']"],
        )
        tree.add_child(parent_id, child_id, action=f"flow_{weakest_axis}", card=child_card)
        expanded_ids = [child_id]

        # Population crossover + mutation at crossover_every intervals
        if state.metadata.get("trigger_crossover"):
            frontier = [
                n
                for n in tree.nodes.values()
                if n.node_id != tree.root_id and n.card is not None
            ]
            frontier.sort(key=lambda n: n.mean_value, reverse=True)
            if len(frontier) >= 2:
                a_node, b_node = frontier[0], frontier[1]
                assert a_node.card is not None and b_node.card is not None
                xo_prompt = (
                    f"Topic: {state.topic}\n"
                    f"Frontier Crossover between two elite branches:\n"
                    f"[A] {a_node.card.title}: {a_node.card.core_method}\n"
                    f"[B] {b_node.card.title}: {b_node.card.core_method}\n\n"
                    "Cross-breed their complementary strengths and mutate away shared bottlenecks."
                )
                xo_out = await runtime.llm.agenerate_structured(
                    [{"role": "user", "content": xo_prompt}],
                    _MCTSNodeCardOutput,
                    role="default",
                    state=state,
                    step_name=f"flowpie_crossover_s{step}",
                )
                xo_id = _uid(f"flow_xo_s{step}")
                xo_card = IdeaCard(
                    card_id=_uid("card_flow_xo"),
                    title=xo_out.title.strip(),
                    research_question=xo_out.research_question.strip(),
                    motivation_and_gap=xo_out.motivation_and_gap.strip(),
                    core_method=xo_out.core_method.strip(),
                    experiment_outline=xo_out.experiment_outline.strip(),
                    protected_novel_core=(xo_out.protected_novel_core or xo_out.core_method).strip(),
                    critique_history=[f"[FlowPIE Crossover of {a_node.node_id} x {b_node.node_id}]"],
                )
                tree.add_child(a_node.node_id, xo_id, action="flow_crossover", card=xo_card)
                expanded_ids.append(xo_id)

        state.metadata["last_expanded_node_ids"] = expanded_ids
        save_search_tree(state, tree)
        return state


@register_operator("flow_guided_population_evaluator")
class FlowGuidedPopulationEvaluator(BaseOperator):
    """Evaluate FlowPIE nodes across novelty, feasibility, and rigor axes."""

    async def arun(self, state: IdeationState) -> IdeationState:
        expanded_ids: list[str] = state.metadata.get("last_expanded_node_ids", [])
        if not expanded_ids:
            return state
        runtime = state.get_runtime()
        tree = load_search_tree(state)
        rewards: dict[str, float] = {}

        async def _eval_one(nid: str) -> tuple[str, _MCTSRewardOutput]:
            node = tree.nodes[nid]
            card = node.card
            assert card is not None
            prompt = (
                f"Evaluate FlowPIE node `{nid}` (action={node.action}):\n"
                f"Title: {card.title}\nMethod: {card.core_method}\nExperiment: {card.experiment_outline}\n"
                "Score novelty, feasibility, rigor in [0, 1] and overall reward."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _MCTSRewardOutput,
                role="critic",
                state=state,
                step_name=f"flowpie_eval_{nid}",
            )
            return nid, out

        results = await asyncio.gather(
            *(_eval_one(nid) for nid in expanded_ids if nid in tree.nodes and tree.nodes[nid].card)
        )
        for nid, out in results:
            node = tree.nodes[nid]
            sub = {
                "novelty": max(0.0, min(1.0, float(out.novelty))),
                "feasibility": max(0.0, min(1.0, float(out.feasibility))),
                "rigor": max(0.0, min(1.0, float(out.rigor))),
            }
            node.sub_scores = sub
            reward = sum(sub.values()) / 3.0
            rewards[nid] = reward
            if node.card is not None:
                node.card.scores["novelty_score"] = round(sub["novelty"] * 10.0, 2)
                node.card.scores["rigor_score"] = sub["rigor"]

        state.metadata["last_evaluated_rewards"] = rewards
        save_search_tree(state, tree)
        return state


@register_operator("qd_lineage_mutator_expander")
class QDLineageMutatorExpander(BaseOperator):
    """Lineage-aware Quality-Diversity mutator preserving protected_novel_core (IDEAgent)."""

    def __init__(self, batch_size: int = 2) -> None:
        self.batch_size = max(1, batch_size)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        archive = load_qd_archive(state)
        step = int(state.metadata.get("tree_step", 0))
        pending: list[dict[str, Any]] = []

        if step == 0 and state.cards and not archive.cells:
            for c in state.cards:
                if not c.protected_novel_core:
                    c.protected_novel_core = c.core_method
                pending.append(c.model_dump())

        parents = archive.elite_cards() or list(state.cards)
        parent_ctx = "\n".join(
            f"- [{c.card_id}] {c.title} | core={c.protected_novel_core or c.core_method[:120]}"
            for c in parents[:4]
        ) or "(no parents yet)"
        rejected = state.rejected_history[-8:]

        prompt = (
            f"Topic: {state.topic}\n"
            f"QD Generation {step + 1}\n"
            f"Existing archive elites:\n{parent_ctx}\n"
            f"Persistent rejected/failed lineage history (DO NOT REPEAT): {rejected}\n\n"
            f"Mutate/synthesize {self.batch_size} diverse candidate IdeaCards exploring distinct niches "
            "(varying paradigm and compute tier) while preserving each candidate's `protected_novel_core`."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _QDBatchOutput,
            role="default",
            state=state,
            step_name=f"ideagent_qd_mutate_s{step}",
        )
        for idx, item in enumerate(out.candidates[: self.batch_size]):
            if not item.title.strip():
                continue
            parent_ref = parents[idx % len(parents)] if parents else None
            lineage_id = (
                parent_ref.seed_id or parent_ref.card_id if parent_ref is not None else f"qd_lin_{step}_{idx}"
            )
            core = (item.protected_novel_core or item.core_method).strip()
            card = IdeaCard(
                card_id=_uid("card_qd"),
                seed_id=lineage_id,
                title=item.title.strip(),
                research_question=item.research_question.strip(),
                motivation_and_gap=item.motivation_and_gap.strip(),
                core_method=item.core_method.strip(),
                experiment_outline=item.experiment_outline.strip(),
                protected_novel_core=core,
                critique_history=[f"[QD Lineage={lineage_id} gen={step}] {item.lineage_note}".strip()],
            )
            pending.append(card.model_dump())

        state.metadata["qd_pending_cards"] = pending
        return state


@register_operator("qd_niche_evaluator")
class QDNicheEvaluator(BaseOperator):
    """Classify QD behavioral niche descriptors, evaluate rigor, and update QDArchive (IDEAgent)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        raw_pending: list[dict[str, Any]] = state.metadata.pop("qd_pending_cards", [])
        if not raw_pending:
            return state
        runtime = state.get_runtime()
        archive = load_qd_archive(state)
        step = int(state.metadata.get("tree_step", 0))
        candidates = [IdeaCard.model_validate(item) for item in raw_pending]

        async def _eval_one(idx: int, card: IdeaCard) -> tuple[IdeaCard, _QDNicheEvalOutput]:
            prompt = (
                f"Evaluate candidate IdeaCard for Quality-Diversity MAP-Elites archive:\n"
                f"Title: {card.title}\nCore Method: {card.core_method}\nExperiment: {card.experiment_outline}\n"
                "Return rigor_score in [0, 1], behavioral paradigm "
                "(e.g. 'architectural', 'optimization', 'theoretical', 'systems', 'data_centric'), "
                "and compute_tier ('consumer_1x24g', 'lab_2_4x48g', 'academic_4_8x80g')."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _QDNicheEvalOutput,
                role="critic",
                state=state,
                step_name=f"ideagent_niche_eval_s{step}_{idx}",
            )
            return card, out

        evaluated = await asyncio.gather(*(_eval_one(idx, c) for idx, c in enumerate(candidates)))
        for card, out in evaluated:
            invariant_core = card.protected_novel_core
            if out.critique.strip():
                card.critique_history.append(f"[QD NicheEval rigor={out.rigor_score:.2f}] {out.critique.strip()}")
            card.protected_novel_core = invariant_core
            accepted, replaced_or_rejected = archive.try_insert(
                card,
                paradigm=out.paradigm,
                compute_tier=out.compute_tier,
                quality_score=float(out.rigor_score),
                lineage_id=card.seed_id or card.card_id,
                generation=step,
            )
            if replaced_or_rejected:
                tag = "QD_REPLACED" if accepted else "QD_REJECTED"
                entry = f"{tag}:{replaced_or_rejected}"
                if entry not in state.rejected_history:
                    state.rejected_history.append(entry)

        save_qd_archive(state, archive)
        return state
