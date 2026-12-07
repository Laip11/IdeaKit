"""Community & Knowledge-Graph multi-agent operators for VirSci, ResearchTown, SciMuse, and SciAgents."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ideakit.core.coercion import as_clean_str, coerce_float_in_range, coerce_optional_float
from ideakit.core.operator import BaseOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import AuthorProfile, IdeaCard
from ideakit.core.state import IdeationState
from ideakit.operators.proposer_ops import VerbalizedSamplingMixin


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _topic_jaccard(a: AuthorProfile, b: AuthorProfile) -> float:
    sa = {t.strip().lower() for t in a.research_topics if t.strip()}
    sb = {t.strip().lower() for t in b.research_topics if t.strip()}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


class _CardListOutput(BaseModel):
    cards: list[dict[str, Any]] = Field(default_factory=list)


class _DiscussionTurnOutput(BaseModel):
    synthesis: str
    proposed_title: str = ""
    core_mechanism: str = ""
    experiment_plan: str = ""

    @field_validator("synthesis", "proposed_title", "core_mechanism", "experiment_plan", mode="before")
    @classmethod
    def _coerce_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _PeerReviewOutput(BaseModel):
    review_score: float = Field(default=7.5, ge=1.0, le=10.0)
    critique: str
    revised_method: str = ""
    revised_experiment: str = ""

    @field_validator("review_score", mode="before")
    @classmethod
    def _coerce_score(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 10.0, default=7.5)

    @field_validator("critique", "revised_method", "revised_experiment", mode="before")
    @classmethod
    def _coerce_rev_strs(cls, value: Any) -> str:
        return as_clean_str(value)


class _FSMOutput(BaseModel):
    summary: str
    cards: list[dict[str, Any]] = Field(default_factory=list)
    review_score: float = Field(default=7.5, ge=1.0, le=10.0)

    @field_validator("review_score", mode="before")
    @classmethod
    def _coerce_fsm_score(cls, value: Any) -> float:
        return coerce_float_in_range(value, 1.0, 10.0, default=7.5)

    @field_validator("summary", mode="before")
    @classmethod
    def _coerce_fsm_sum(cls, value: Any) -> str:
        return as_clean_str(value)


class _SwarmRoleOutput(BaseModel):
    role_summary: str
    title: str = ""
    research_question: str = ""
    motivation_and_gap: str = ""
    core_method: str = ""
    experiment_outline: str = ""
    protected_novel_core: str = ""

    @field_validator(
        "role_summary",
        "title",
        "research_question",
        "motivation_and_gap",
        "core_method",
        "experiment_outline",
        "protected_novel_core",
        mode="before",
    )
    @classmethod
    def _coerce_swarm_strs(cls, value: Any) -> str:
        return as_clean_str(value)


@register_operator("balanced_scholar_team_assembler")
class BalancedScholarTeamAssembler(BaseOperator):
    """Assemble a virtual research team balancing coauthor familiarity and cross-domain diversity (VirSci)."""

    def __init__(self, team_size: int = 3) -> None:
        self.team_size = max(2, team_size)

    async def arun(self, state: IdeationState) -> IdeationState:
        sg = state.knowledge.scholar_graph
        if not sg.scholars and state.knowledge.paper_pool.all_papers():
            sg.populate_from_papers(state.knowledge.paper_pool.all_papers())

        scholar_ids = list(sg.scholars.keys())
        if not scholar_ids:
            state.metadata["virsci_teams"] = {"lead": "", "team_ids": [], "external_reviewer_ids": []}
            return state

        # Pick Lead with highest paper/topic coverage
        lead_id = max(
            scholar_ids,
            key=lambda sid: (
                len(sg.papers_by_scholar(sid)),
                len(sg.scholars[sid].research_topics),
                sid,
            ),
        )
        lead_profile = sg.scholars[lead_id]
        team_ids = [lead_id]

        coauthors = [cid for cid in sg.coauthors(lead_id) if cid in sg.scholars and cid != lead_id]
        if coauthors and len(team_ids) < self.team_size:
            team_ids.append(coauthors[0])

        # Fill remaining slots with distant non-coauthor specialists (lowest topic Jaccard overlap)
        non_coauthors = [
            sid
            for sid in scholar_ids
            if sid not in team_ids and sid not in coauthors
        ]
        non_coauthors.sort(key=lambda sid: (_topic_jaccard(lead_profile, sg.scholars[sid]), sid))
        for sid in non_coauthors:
            if len(team_ids) >= self.team_size:
                break
            team_ids.append(sid)

        # Fallback if pool is very small
        for sid in scholar_ids:
            if len(team_ids) >= self.team_size:
                break
            if sid not in team_ids:
                team_ids.append(sid)

        external_ids = [sid for sid in scholar_ids if sid not in team_ids]
        state.metadata["virsci_teams"] = {
            "lead": lead_id,
            "team_ids": team_ids,
            "external_reviewer_ids": external_ids,
        }
        return state


@register_operator("intra_team_discussion_operator")
class IntraTeamDiscussionOperator(BaseOperator):
    """Run multi-turn intra-team scholar discussion to synthesize team IdeaCards (VirSci)."""

    def __init__(self, turns: int = 2) -> None:
        self.turns = max(1, turns)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        sg = state.knowledge.scholar_graph
        teams = state.metadata.get("virsci_teams", {})
        team_ids: list[str] = teams.get("team_ids") or list(sg.scholars.keys())[:3]

        member_desc = "\n".join(
            f"- {sg.scholars[sid].name} ({sg.scholars[sid].affiliation}): "
            f"topics={sg.scholars[sid].research_topics[:4]}, papers={sg.scholars[sid].representative_titles[:2]}"
            for sid in team_ids
            if sid in sg.scholars
        ) or "(virtual research team)"

        discussion_log: list[dict[str, str]] = []
        prior_transcript = ""
        last_out: _DiscussionTurnOutput | None = None

        for turn in range(self.turns):
            prompt = (
                f"Topic: {state.topic}\n"
                f"VirSci Intra-Team Discussion Turn {turn + 1}/{self.turns}\n"
                f"Team members:\n{member_desc}\n"
                f"Prior discussion:\n{prior_transcript or '(opening turn)'}\n\n"
                "Synthesize team perspectives into a concrete proposed_title, core_mechanism, and experiment_plan."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _DiscussionTurnOutput,
                role="default",
                state=state,
                step_name=f"virsci_intra_turn_{turn + 1}",
            )
            last_out = out
            discussion_log.append(
                {
                    "turn": str(turn + 1),
                    "synthesis": out.synthesis.strip(),
                    "proposed_title": out.proposed_title.strip(),
                }
            )
            prior_transcript += f"\nTurn {turn + 1}: {out.synthesis} | {out.core_mechanism}"

        # Also generate a complementary batch of cards so num_ideas can be satisfied
        batch_prompt = (
            f"Topic: {state.topic}\n"
            f"Team discussion outcome:\n{prior_transcript}\n\n"
            f"Produce {max(state.num_ideas, 2)} structured IdeaCards (title, research_question, "
            "motivation_and_gap, core_method, experiment_outline, protected_novel_core)."
        )
        batch = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": batch_prompt}],
            _CardListOutput,
            role="default",
            state=state,
            step_name="virsci_intra_cards",
        )
        raw_batch_cards = [item for item in batch.cards if isinstance(item, dict)][: max(state.num_ideas, 2)]
        if not raw_batch_cards:
            raw_batch_cards = [
                {
                    "title": (last_out.proposed_title if last_out else "") or f"VirSci Synthesis: {state.topic}",
                    "core_method": (last_out.core_mechanism if last_out else "") or f"Collaborative mechanism for {state.topic}",
                    "experiment_outline": (last_out.experiment_plan if last_out else "") or "Controlled benchmark validation.",
                }
            ]
        for item in raw_batch_cards:
            title = as_clean_str(item.get("title")) or (last_out.proposed_title if last_out else state.topic) or state.topic
            method = as_clean_str(item.get("core_method")) or (last_out.core_mechanism if last_out else title) or title
            state.cards.append(
                IdeaCard(
                    card_id=_uid("card_virsci"),
                    title=title,
                    research_question=as_clean_str(item.get("research_question"), f"How to advance {state.topic}?"),
                    motivation_and_gap=as_clean_str(item.get("motivation_and_gap"), "Cross-disciplinary gap."),
                    core_method=method,
                    experiment_outline=(
                        as_clean_str(item.get("experiment_outline"))
                        or (last_out.experiment_plan if last_out else "Benchmark vs baselines.")
                        or "Benchmark vs baselines."
                    ),
                    protected_novel_core=as_clean_str(item.get("protected_novel_core"), method),
                    critique_history=["[VirSci IntraTeam] Synthesized via balanced scholar discussion."],
                )
            )
        state.metadata["virsci_intra_discussion"] = discussion_log
        return state


@register_operator("inter_team_peer_review_operator")
class InterTeamPeerReviewOperator(BaseOperator):
    """Conduct external blind inter-team peer review and revision (VirSci)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        runtime = state.get_runtime()
        sg = state.knowledge.scholar_graph
        teams = state.metadata.get("virsci_teams", {})
        ext_ids: list[str] = teams.get("external_reviewer_ids") or []
        ext_desc = ", ".join(
            f"{sg.scholars[sid].name} ({', '.join(sg.scholars[sid].research_topics[:2])})"
            for sid in ext_ids
            if sid in sg.scholars
        ) or "Independent External Scholar Panel"

        async def _review_card(idx: int, card: IdeaCard) -> dict[str, Any]:
            invariant_core = card.protected_novel_core
            prompt = (
                f"External Reviewer Panel: {ext_desc}\n"
                f"Blind-review this team's IdeaCard for {state.topic}:\n"
                f"Title: {card.title}\nMethod: {card.core_method}\nExperiment: {card.experiment_outline}\n"
                "Provide review_score (1-10), critique, and revised_method / revised_experiment."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _PeerReviewOutput,
                role="critic",
                state=state,
                step_name=f"virsci_inter_review_{idx}",
            )
            if out.revised_method.strip():
                card.core_method = out.revised_method.strip()
            if out.revised_experiment.strip():
                card.experiment_outline = out.revised_experiment.strip()
            if invariant_core:
                card.protected_novel_core = invariant_core
            card.scores["inter_review_score"] = float(out.review_score)
            card.scores["validator_mean"] = round(float(out.review_score) / 2.0, 2)
            card.critique_history.append(f"[VirSci InterTeam score={out.review_score:.1f}] {out.critique.strip()}")
            return {
                "card_id": card.card_id,
                "reviewer_panel": ext_desc,
                "score": float(out.review_score),
                "critique": out.critique.strip(),
            }

        reviews = await asyncio.gather(*(_review_card(idx, c) for idx, c in enumerate(state.cards)))
        state.metadata["virsci_inter_review"] = list(reviews)
        return state


@register_operator("bipartite_textgnn_aggregator")
class BipartiteTextGNNAggregator(BaseOperator):
    """Execute AGG-global text message passing on Scholar-Paper bipartite graph (ResearchTown)."""

    async def arun(self, state: IdeationState) -> IdeationState:
        sg = state.knowledge.scholar_graph
        pool = state.knowledge.paper_pool
        if not sg.scholars and pool.all_papers():
            sg.populate_from_papers(pool.all_papers())

        scholar_ids = list(sg.scholars.keys())[:4]
        global_concepts = sorted(
            {c for p in pool.all_papers() for c in p.concepts if c.strip()}
        )[:10]

        messages: list[dict[str, Any]] = []
        for sid in scholar_ids:
            profile = sg.scholars[sid]
            one_hop_pids = sg.papers_by_scholar(sid)
            one_hop_titles = [
                pool.get(pid).title for pid in one_hop_pids if pool.get(pid) is not None
            ]
            two_hop_sids = sg.coauthors(sid)
            two_hop_papers: list[str] = []
            for co_id in two_hop_sids:
                for pid in sg.papers_by_scholar(co_id):
                    p = pool.get(pid)
                    if p is not None and p.title not in two_hop_papers:
                        two_hop_papers.append(p.title)

            messages.append(
                {
                    "scholar_id": sid,
                    "scholar_name": profile.name,
                    "one_hop_papers": one_hop_titles[:4],
                    "two_hop_coauthors": [
                        sg.scholars[cid].name for cid in two_hop_sids if cid in sg.scholars
                    ],
                    "two_hop_papers": two_hop_papers[:4],
                    "global_concepts": global_concepts,
                }
            )

        state.metadata["textgnn_aggregated_messages"] = messages
        return state


@register_operator("research_town_fsm_operator")
class ResearchTownFSMOperator(BaseOperator):
    """Drive the 4-state Brainstorm -> Discuss -> Review -> Rebuttal seminar FSM (ResearchTown)."""

    FSM_STATES = ("Brainstorm", "Discuss", "Review", "Rebuttal")

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        agg_messages = state.metadata.get("textgnn_aggregated_messages", [])
        fsm_log: list[dict[str, Any]] = []

        # State 1: Brainstorm
        brainstorm_prompt = (
            f"Topic: {state.topic}\n"
            f"[FSM State: Brainstorm]\n"
            f"AGG-global Bipartite TextGNN Neighborhood Messages:\n{agg_messages}\n\n"
            f"Draft {max(state.num_ideas, 2)} initial IdeaCards (title, research_question, "
            "motivation_and_gap, core_method, experiment_outline, protected_novel_core)."
        )
        b_out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": brainstorm_prompt}],
            _FSMOutput,
            role="default",
            state=state,
            step_name="rtown_fsm_brainstorm",
        )
        raw_b_cards = [item for item in b_out.cards if isinstance(item, dict)][: max(state.num_ideas, 2)]
        if not raw_b_cards:
            raw_b_cards = [{"title": f"ResearchTown Seminar: {state.topic}", "core_method": b_out.summary or state.topic}]
        for item in raw_b_cards:
            title = as_clean_str(item.get("title"), state.topic)
            method = as_clean_str(item.get("core_method"), title)
            state.cards.append(
                IdeaCard(
                    card_id=_uid("card_rtown"),
                    title=title,
                    research_question=as_clean_str(item.get("research_question"), f"RQ on {title}"),
                    motivation_and_gap=as_clean_str(item.get("motivation_and_gap"), "Neighborhood gap."),
                    core_method=method,
                    experiment_outline=as_clean_str(item.get("experiment_outline"), "Standard evaluation."),
                    protected_novel_core=as_clean_str(item.get("protected_novel_core"), method),
                )
            )
        fsm_log.append(
            {
                "state": "Brainstorm",
                "summary": b_out.summary or "Drafted initial cards from TextGNN messages.",
                "num_cards": len(state.cards),
            }
        )

        # State 2: Discuss
        cards_snapshot = [
            {"card_id": c.card_id, "title": c.title, "core_method": c.core_method}
            for c in state.cards
        ]
        discuss_prompt = (
            f"Topic: {state.topic}\n"
            f"[FSM State: Discuss]\n"
            f"Scholars refine complementary ideas together:\n{cards_snapshot}\n"
            "Return refined `cards` and discussion `summary`."
        )
        d_out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": discuss_prompt}],
            _FSMOutput,
            role="default",
            state=state,
            step_name="rtown_fsm_discuss",
        )
        for idx, item in enumerate(d_out.cards):
            if idx < len(state.cards) and isinstance(item, dict):
                cm = as_clean_str(item.get("core_method"))
                eo = as_clean_str(item.get("experiment_outline"))
                if cm:
                    state.cards[idx].core_method = cm
                if eo:
                    state.cards[idx].experiment_outline = eo
        fsm_log.append(
            {
                "state": "Discuss",
                "summary": d_out.summary or "Cross-scholar discussion refined methods.",
                "num_cards": len(state.cards),
            }
        )

        # State 3: Review
        review_prompt = (
            f"Topic: {state.topic}\n"
            f"[FSM State: Review]\n"
            f"Independent reviewer scholars evaluate:\n"
            + "\n".join(f"- {c.title}: {c.core_method} | Exp: {c.experiment_outline}" for c in state.cards)
            + "\nReturn sharp review objections in `summary` and `review_score` (1-10)."
        )
        r_out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": review_prompt}],
            _FSMOutput,
            role="critic",
            state=state,
            step_name="rtown_fsm_review",
        )
        for c in state.cards:
            c.scores["review_score"] = float(r_out.review_score)
            c.scores["validator_mean"] = round(float(r_out.review_score) / 2.0, 2)
            c.critique_history.append(f"[ResearchTown Review score={r_out.review_score:.1f}] {r_out.summary}")
        fsm_log.append(
            {
                "state": "Review",
                "summary": r_out.summary or "Raised reviewer questions.",
                "num_cards": len(state.cards),
            }
        )

        # State 4: Rebuttal
        rebuttal_prompt = (
            f"Topic: {state.topic}\n"
            f"[FSM State: Rebuttal]\n"
            f"Reviewer objections: {r_out.summary}\n"
            f"Current cards: {[c.title for c in state.cards]}\n"
            "Address reviewer concerns in revised `cards` and `summary`."
        )
        reb_out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": rebuttal_prompt}],
            _FSMOutput,
            role="default",
            state=state,
            step_name="rtown_fsm_rebuttal",
        )
        for idx, c in enumerate(state.cards):
            invariant_core = c.protected_novel_core
            if idx < len(reb_out.cards) and isinstance(reb_out.cards[idx], dict):
                item = reb_out.cards[idx]
                cm = as_clean_str(item.get("core_method"))
                eo = as_clean_str(item.get("experiment_outline"))
                if cm:
                    c.core_method = cm
                if eo:
                    c.experiment_outline = eo
            if invariant_core:
                c.protected_novel_core = invariant_core
            c.critique_history.append(f"[ResearchTown Rebuttal] {reb_out.summary}")
        fsm_log.append(
            {
                "state": "Rebuttal",
                "summary": reb_out.summary or "Completed author rebuttal and revision.",
                "num_cards": len(state.cards),
            }
        )

        state.metadata["research_town_fsm_log"] = fsm_log
        return state


@register_operator("concept_bridge_proposer")
class ConceptBridgeProposer(BaseOperator, VerbalizedSamplingMixin):
    """Mine high-potential cross-cluster ConceptGraph pairs and synthesize bridging IdeaCards (SciMuse)."""

    def __init__(self, num_pairs: int = 4) -> None:
        self.num_pairs = max(2, num_pairs)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        cg = state.knowledge.concept_graph
        if not cg.concepts and state.knowledge.paper_pool.all_papers():
            cg.populate_from_papers(state.knowledge.paper_pool.all_papers())

        bridges = cg.find_bridging_concept_pairs(top_k=self.num_pairs)
        if not bridges and len(cg.concepts) >= 2:
            nodes = sorted(cg.concepts)
            bridges = [
                (nodes[i], nodes[(i + 1) % len(nodes)], 0.1)
                for i in range(min(self.num_pairs, len(nodes) - 1))
            ]
        if not bridges:
            bridges = [(state.topic, "Information-Theoretic Sketching", 0.5)]

        pair_records = [{"concept_a": a, "concept_b": b, "bridge_score": round(float(s), 4)} for a, b, s in bridges]
        state.metadata["scimuse_concept_pairs"] = pair_records

        vs_note = (
            " Assign positive `prior_probability` per synthesized card."
            if state.use_verbalized_sampling
            else ""
        )
        prompt = (
            f"Topic: {state.topic}\n"
            f"Cross-cluster high-potential bridging concept pairs:\n{pair_records}\n\n"
            f"Synthesize {len(pair_records)} surprising, high-interestingness cross-disciplinary IdeaCards "
            f"(title, research_question, motivation_and_gap, core_method, experiment_outline, protected_novel_core).{vs_note}"
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _CardListOutput,
            role="default",
            state=state,
            step_name="scimuse_bridge_propose",
        )
        raw_cards = [item for item in out.cards if isinstance(item, dict)][: max(len(pair_records), state.num_ideas)]
        if not raw_cards:
            raw_cards = [
                {
                    "title": f"Bridge: {pair['concept_a']} x {pair['concept_b']}",
                    "core_method": f"Couple {pair['concept_a']} and {pair['concept_b']} for {state.topic}.",
                }
                for pair in pair_records[: max(2, state.num_ideas)]
            ]
        if state.use_verbalized_sampling and raw_cards:
            probs = self._normalize_probabilities(
                [coerce_optional_float(item.get("prior_probability"), low=0.0) for item in raw_cards]
            )
        else:
            probs = []

        for idx, item in enumerate(raw_cards):
            fallback_pair = pair_records[idx % len(pair_records)]
            fallback_title = f"Bridge: {fallback_pair['concept_a']} x {fallback_pair['concept_b']}"
            title = as_clean_str(item.get("title"), fallback_title)
            method = as_clean_str(item.get("core_method"), title)
            scores: dict[str, float] = {}
            if state.use_verbalized_sampling and idx < len(probs):
                scores["prior_probability"] = float(probs[idx])
            state.cards.append(
                IdeaCard(
                    card_id=_uid("card_muse"),
                    title=title,
                    research_question=as_clean_str(
                        item.get("research_question"),
                        f"How does bridging these concepts advance {state.topic}?",
                    ),
                    motivation_and_gap=as_clean_str(
                        item.get("motivation_and_gap"),
                        "Unexplored cross-cluster synergy.",
                    ),
                    core_method=method,
                    experiment_outline=as_clean_str(
                        item.get("experiment_outline"),
                        "Cross-domain ablation study.",
                    ),
                    protected_novel_core=as_clean_str(item.get("protected_novel_core"), method),
                    scores=scores,
                )
            )
        return state


@register_operator("ontologist_swarm_operator")
class OntologistSwarmOperator(BaseOperator):
    """Execute 5-role Ontologist -> Scientist_1 -> Scientist_2 -> Critic -> Planner swarm (SciAgents)."""

    ROLES = ("Ontologist", "Scientist_1", "Scientist_2", "Critic", "Planner")

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        paths: list[list[str]] = state.metadata.get("sciagents_concept_paths", [])
        if not paths:
            paths = [[state.topic, "Structural Invariants", "Adaptive Algorithms", "Empirical Verification"]]
            state.metadata["sciagents_concept_paths"] = paths

        role_trace: list[dict[str, Any]] = []

        async def _run_path(path_idx: int, path: list[str]) -> IdeaCard:
            path_str = " -> ".join(path)
            transcript: list[str] = []
            card_fields: dict[str, str] = {
                "title": f"SciAgents Path-{path_idx + 1}: {path[0]} to {path[-1]}",
                "research_question": f"How can {path_str} solve {state.topic}?",
                "motivation_and_gap": f"Isolated subfields along {path_str} lack unified formal coupling.",
                "core_method": f"Couple {path_str} in a unified architecture.",
                "experiment_outline": "Controlled ablation across path components.",
                "protected_novel_core": "",
            }

            role_instructions = {
                "Ontologist": "Define formal ontological mappings and structural analogies across every concept in the path.",
                "Scientist_1": "Derive a concrete algorithmic architecture and draft an IdeaCard along this ontological path.",
                "Scientist_2": "Flesh out mathematical equations, complexity bounds, and rigorous experimental protocols.",
                "Critic": "Challenge theoretical premises, degenerate edge cases, and experimental confounders ruthlessly.",
                "Planner": "Incorporate Critic feedback, resolve flaws, and finalize the IdeaCard blueprint.",
            }
            role_routing = {
                "Ontologist": "cheap",
                "Scientist_1": "default",
                "Scientist_2": "default",
                "Critic": "critic",
                "Planner": "default",
            }

            for role_name in self.ROLES:
                prompt = (
                    f"Topic: {state.topic}\n"
                    f"Concept Path #{path_idx + 1}: {path_str}\n"
                    f"Active Swarm Role: {role_name}\n"
                    f"Instruction: {role_instructions[role_name]}\n"
                    f"Prior swarm transcript:\n" + ("\n".join(transcript) if transcript else "(start)") + "\n\n"
                    "Return `role_summary` and updated card fields (`title`, `research_question`, "
                    "`motivation_and_gap`, `core_method`, `experiment_outline`, `protected_novel_core`)."
                )
                out = await runtime.llm.agenerate_structured(
                    [{"role": "user", "content": prompt}],
                    _SwarmRoleOutput,
                    role=role_routing[role_name],  # type: ignore[arg-type]
                    state=state,
                    step_name=f"sciagents_p{path_idx}_{role_name.lower()}",
                )
                transcript.append(f"[{role_name}] {out.role_summary.strip()}")
                role_trace.append(
                    {
                        "path_idx": path_idx,
                        "role": role_name,
                        "summary": out.role_summary.strip(),
                    }
                )
                for field in (
                    "title",
                    "research_question",
                    "motivation_and_gap",
                    "core_method",
                    "experiment_outline",
                    "protected_novel_core",
                ):
                    val = getattr(out, field, "").strip()
                    if val:
                        card_fields[field] = val

            core = (card_fields["protected_novel_core"] or card_fields["core_method"]).strip()
            return IdeaCard(
                card_id=_uid("card_sciagents"),
                title=card_fields["title"],
                research_question=card_fields["research_question"],
                motivation_and_gap=card_fields["motivation_and_gap"],
                core_method=card_fields["core_method"],
                experiment_outline=card_fields["experiment_outline"],
                protected_novel_core=core,
                scores={"swarm_roles_completed": float(len(self.ROLES))},
                critique_history=transcript,
            )

        cards = await asyncio.gather(*(_run_path(idx, p) for idx, p in enumerate(paths)))
        state.cards.extend(cards)
        state.metadata["sciagents_role_trace"] = role_trace
        return state
