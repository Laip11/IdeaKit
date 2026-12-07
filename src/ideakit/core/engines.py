"""Four standard execution engines driving all 17 verified open-source methods + 2 baselines."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from ideakit.core.operator import BaseOperator, SequentialOperator
from ideakit.core.schema import IdeaCard
from ideakit.core.state import BudgetExceededError, IdeationState


class SearchTreeNode(BaseModel):
    """Explicit node in SearchTree supporting hierarchical beam search and MCTS."""

    node_id: str
    parent_id: str | None = None
    depth: int = 0
    action: str = "root"
    card: IdeaCard | None = None
    visits: int = 0
    total_value: float = 0.0
    sub_scores: dict[str, float] = Field(default_factory=dict)
    children_ids: list[str] = Field(default_factory=list)
    lineage_id: str = ""
    niche_key: str = ""
    pruned: bool = False

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0


class SearchTree(BaseModel):
    """Serializable search tree storing beam frontiers, MCTS statistics, and pruning history."""

    root_id: str = "root"
    nodes: dict[str, SearchTreeNode] = Field(default_factory=dict)
    active_frontier: list[str] = Field(default_factory=list)
    beam_history: list[dict[str, Any]] = Field(default_factory=list)

    def init_root(self, card: IdeaCard | None = None) -> SearchTreeNode:
        if self.root_id in self.nodes:
            return self.nodes[self.root_id]
        root = SearchTreeNode(
            node_id=self.root_id,
            parent_id=None,
            depth=0,
            action="root",
            card=card,
            visits=1,
            total_value=0.0,
        )
        self.nodes[self.root_id] = root
        self.active_frontier = [self.root_id]
        return root

    def add_child(
        self,
        parent_id: str,
        node_id: str,
        *,
        action: str,
        card: IdeaCard | None = None,
        lineage_id: str = "",
        niche_key: str = "",
    ) -> SearchTreeNode:
        parent = self.nodes[parent_id]
        child = SearchTreeNode(
            node_id=node_id,
            parent_id=parent_id,
            depth=parent.depth + 1,
            action=action,
            card=card,
            visits=0,
            total_value=0.0,
            lineage_id=lineage_id or (card.seed_id if card else ""),
            niche_key=niche_key,
        )
        self.nodes[node_id] = child
        if node_id not in parent.children_ids:
            parent.children_ids.append(node_id)
        return child

    def uct_score(self, node_id: str, c_uct: float = 1.414) -> float:
        node = self.nodes[node_id]
        if node.visits <= 0:
            return float("inf")
        parent_visits = (
            self.nodes[node.parent_id].visits if node.parent_id and node.parent_id in self.nodes else 1
        )
        return node.mean_value + c_uct * math.sqrt(math.log(max(1, parent_visits)) / float(node.visits))

    def select_uct(
        self,
        c_uct: float = 1.414,
        max_depth: int = 4,
        max_children: int = 4,
    ) -> SearchTreeNode:
        cur = self.nodes[self.root_id]
        while cur.children_ids and cur.depth < max_depth:
            active_children = [
                cid for cid in cur.children_ids if cid in self.nodes and not self.nodes[cid].pruned
            ]
            if not active_children:
                break
            if len(active_children) < max_children and cur.depth == 0:
                return cur
            if cur.depth > 0 and len(active_children) < max_children and cur.visits <= 1:
                return cur
            best_cid = max(active_children, key=lambda cid: self.uct_score(cid, c_uct=c_uct))
            cur = self.nodes[best_cid]
        return cur

    def backpropagate(self, node_id: str, reward: float) -> list[str]:
        path: list[str] = []
        cur_id: str | None = node_id
        while cur_id is not None and cur_id in self.nodes:
            node = self.nodes[cur_id]
            node.visits += 1
            node.total_value += float(reward)
            path.append(cur_id)
            cur_id = node.parent_id
        return path

    def export_top_cards(self, top_k: int) -> list[IdeaCard]:
        candidates = [
            node
            for node in self.nodes.values()
            if node.node_id != self.root_id and node.card is not None and not node.pruned
        ]
        if not candidates:
            candidates = [
                node
                for node in self.nodes.values()
                if node.node_id != self.root_id and node.card is not None
            ]
        candidates.sort(
            key=lambda n: (n.mean_value, n.visits, n.depth),
            reverse=True,
        )
        exported: list[IdeaCard] = []
        seen_ids: set[str] = set()
        for node in candidates:
            assert node.card is not None
            if node.card.card_id in seen_ids:
                continue
            seen_ids.add(node.card.card_id)
            card_copy = node.card.model_copy(deep=True)
            card_copy.scores["mcts_value"] = round(node.mean_value, 4)
            card_copy.scores["mcts_visits"] = float(node.visits)
            card_copy.scores["tree_depth"] = float(node.depth)
            exported.append(card_copy)
            if len(exported) >= max(1, top_k):
                break
        return exported


class QDNicheEntry(BaseModel):
    """One MAP-Elites cell occupant in QDArchive."""

    niche_key: str
    paradigm: str
    compute_tier: str
    card_id: str
    quality_score: float
    lineage_id: str = ""
    generation: int = 0


class QDArchive(BaseModel):
    """Quality-Diversity niche archive + persistent lineage memory (IDEAgent)."""

    cells: dict[str, QDNicheEntry] = Field(default_factory=dict)
    cards_by_id: dict[str, IdeaCard] = Field(default_factory=dict)
    lineage_log: list[dict[str, Any]] = Field(default_factory=list)

    def try_insert(
        self,
        card: IdeaCard,
        *,
        paradigm: str,
        compute_tier: str,
        quality_score: float,
        lineage_id: str = "",
        generation: int = 0,
    ) -> tuple[bool, str | None]:
        niche_key = f"{paradigm.strip().lower()}::{compute_tier.strip().lower()}"
        existing = self.cells.get(niche_key)
        if existing is None or quality_score > existing.quality_score:
            replaced_title: str | None = None
            if existing is not None and existing.card_id in self.cards_by_id:
                replaced_title = self.cards_by_id[existing.card_id].title
            self.cells[niche_key] = QDNicheEntry(
                niche_key=niche_key,
                paradigm=paradigm,
                compute_tier=compute_tier,
                card_id=card.card_id,
                quality_score=float(quality_score),
                lineage_id=lineage_id or card.seed_id,
                generation=generation,
            )
            stored = card.model_copy(deep=True)
            stored.scores["rigor_score"] = float(quality_score)
            self.cards_by_id[card.card_id] = stored
            self.lineage_log.append(
                {
                    "niche_key": niche_key,
                    "card_id": card.card_id,
                    "title": card.title,
                    "lineage_id": lineage_id or card.seed_id,
                    "quality_score": float(quality_score),
                    "generation": generation,
                    "accepted": True,
                }
            )
            return True, replaced_title

        self.lineage_log.append(
            {
                "niche_key": niche_key,
                "card_id": card.card_id,
                "title": card.title,
                "lineage_id": lineage_id or card.seed_id,
                "quality_score": float(quality_score),
                "generation": generation,
                "accepted": False,
            }
        )
        return False, card.title

    def elite_cards(self) -> list[IdeaCard]:
        ordered_entries = sorted(
            self.cells.values(),
            key=lambda e: (-e.quality_score, e.niche_key),
        )
        return [
            self.cards_by_id[e.card_id].model_copy(deep=True)
            for e in ordered_entries
            if e.card_id in self.cards_by_id
        ]


def load_search_tree(state: IdeationState) -> SearchTree:
    raw = state.metadata.get("search_tree")
    if isinstance(raw, dict):
        tree = SearchTree.model_validate(raw)
        if tree.root_id not in tree.nodes:
            tree.init_root()
        return tree
    tree = SearchTree()
    tree.init_root()
    return tree


def save_search_tree(state: IdeationState, tree: SearchTree) -> None:
    state.metadata["search_tree"] = tree.model_dump()


def load_qd_archive(state: IdeationState) -> QDArchive:
    raw = state.metadata.get("qd_archive")
    if isinstance(raw, dict):
        return QDArchive.model_validate(raw)
    return QDArchive()


def save_qd_archive(state: IdeationState, archive: QDArchive) -> None:
    state.metadata["qd_archive"] = archive.model_dump()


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
            current.emit_progress(f"{self.name}:iter_{iteration + 1}")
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
    """Engine 3: Hierarchical beam tree, co-evolving MCTS, and Quality-Diversity lineage search."""

    def __init__(
        self,
        mode: Literal["hierarchical_beam", "uct_mcts", "flow_guided_mcts", "quality_diversity"],
        expander: BaseOperator | None = None,
        evaluator: BaseOperator | None = None,
        selector: BaseOperator | None = None,
        max_steps: int = 8,
        graceful_on_budget_limit: bool = True,
        name: str = "tree_qd_engine",
        *,
        beam_width: int = 3,
        c_uct: float = 1.414,
        max_depth: int = 4,
        crossover_every: int = 2,
        stop_condition: Callable[[IdeationState, int], bool] | None = None,
    ) -> None:
        self.mode = mode
        self.expander = expander
        self.evaluator = evaluator
        self.selector = selector
        self.max_steps = max(1, max_steps)
        self.graceful_on_budget_limit = graceful_on_budget_limit
        self.name = name
        self.beam_width = max(1, beam_width)
        self.c_uct = float(c_uct)
        self.max_depth = max(1, max_depth)
        self.crossover_every = max(1, crossover_every)
        self.stop_condition = stop_condition

    async def _run_hierarchical_beam(self, state: IdeationState) -> IdeationState:
        tree = load_search_tree(state)
        save_search_tree(state, tree)
        total_levels = min(self.max_steps, 4)

        try:
            for level in range(1, total_levels + 1):
                state.metadata["tree_step"] = level - 1
                state.metadata["beam_level"] = level
                state.emit_progress(f"{self.name}:beam_l{level}")
                if self.stop_condition is not None and self.stop_condition(state, level - 1):
                    break
                if self.expander is not None:
                    state = await self.expander.arun(state)
                if self.evaluator is not None:
                    state = await self.evaluator.arun(state)

                tree = load_search_tree(state)
                level_nodes = [
                    node
                    for node in tree.nodes.values()
                    if node.depth == level and not node.pruned
                ]
                if level_nodes:
                    level_nodes.sort(key=lambda n: (n.mean_value, n.total_value), reverse=True)
                    kept = level_nodes[: self.beam_width]
                    kept_ids = [n.node_id for n in kept]
                    kept_set = set(kept_ids)
                    for n in level_nodes:
                        if n.node_id not in kept_set:
                            n.pruned = True
                    tree.active_frontier = kept_ids
                    tree.beam_history.append(
                        {
                            "level": level,
                            "generated": len(level_nodes),
                            "kept": len(kept_ids),
                            "kept_ids": kept_ids,
                        }
                    )
                    save_search_tree(state, tree)
        except BudgetExceededError:
            if not self.graceful_on_budget_limit:
                raise
            state.metadata["stopped_by_budget"] = True

        tree = load_search_tree(state)
        exported = tree.export_top_cards(max(state.num_ideas * 2, self.beam_width))
        if exported:
            state.cards = exported
        return state

    async def _run_mcts(self, state: IdeationState) -> IdeationState:
        tree = load_search_tree(state)
        save_search_tree(state, tree)

        try:
            for step in range(self.max_steps):
                state.metadata["tree_step"] = step
                state.emit_progress(f"{self.name}:mcts_s{step + 1}")
                if self.stop_condition is not None and self.stop_condition(state, step):
                    break

                tree = load_search_tree(state)
                selected = tree.select_uct(c_uct=self.c_uct, max_depth=self.max_depth)
                state.metadata["selected_tree_node_id"] = selected.node_id
                state.metadata["trigger_crossover"] = (
                    self.mode == "flow_guided_mcts"
                    and step > 0
                    and (step % self.crossover_every == 0)
                )
                state.metadata["last_expanded_node_ids"] = []
                state.metadata["last_evaluated_rewards"] = {}

                if self.expander is not None:
                    state = await self.expander.arun(state)
                if self.evaluator is not None:
                    state = await self.evaluator.arun(state)

                tree = load_search_tree(state)
                rewards: dict[str, float] = state.metadata.get("last_evaluated_rewards", {})
                expanded_ids: list[str] = state.metadata.get("last_expanded_node_ids", [])
                for nid in expanded_ids:
                    if nid in tree.nodes:
                        reward = float(rewards.get(nid, 0.5))
                        tree.backpropagate(nid, reward)
                save_search_tree(state, tree)
        except BudgetExceededError:
            if not self.graceful_on_budget_limit:
                raise
            state.metadata["stopped_by_budget"] = True

        tree = load_search_tree(state)
        exported = tree.export_top_cards(max(state.num_ideas * 2, 4))
        if exported:
            state.cards = exported
        return state

    async def _run_quality_diversity(self, state: IdeationState) -> IdeationState:
        archive = load_qd_archive(state)
        save_qd_archive(state, archive)

        try:
            for step in range(self.max_steps):
                state.metadata["tree_step"] = step
                state.emit_progress(f"{self.name}:qd_s{step + 1}")
                if self.stop_condition is not None and self.stop_condition(state, step):
                    break
                if self.expander is not None:
                    state = await self.expander.arun(state)
                if self.evaluator is not None:
                    state = await self.evaluator.arun(state)
        except BudgetExceededError:
            if not self.graceful_on_budget_limit:
                raise
            state.metadata["stopped_by_budget"] = True

        archive = load_qd_archive(state)
        elites = archive.elite_cards()
        if elites:
            state.cards = elites
        return state

    async def arun(self, state: IdeationState) -> IdeationState:
        state.metadata["tree_qd_mode"] = self.mode
        state.metadata["tree_config"] = {
            "beam_width": self.beam_width,
            "c_uct": self.c_uct,
            "max_depth": self.max_depth,
            "crossover_every": self.crossover_every,
        }

        if self.mode == "hierarchical_beam":
            state = await self._run_hierarchical_beam(state)
        elif self.mode in ("uct_mcts", "flow_guided_mcts"):
            state = await self._run_mcts(state)
        else:
            state = await self._run_quality_diversity(state)

        if self.selector is not None:
            try:
                state = await self.selector.arun(state)
            except BudgetExceededError:
                if not self.graceful_on_budget_limit:
                    raise
                state.metadata["stopped_by_budget"] = True
        return state


class CommunityEngine(BaseOperator):
    """Engine 4: Multi-agent scholar team & knowledge-graph message-passing engine."""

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
        trace: list[str] = list(state.metadata.setdefault("community_trace", []))
        for op in self.steps:
            try:
                state.emit_progress(op.name)
                state = await op.arun(state)
                trace.append(op.name)
                state.metadata["community_trace"] = trace
            except BudgetExceededError:
                if not self.graceful_on_budget_limit:
                    raise
                state.metadata["stopped_by_budget"] = True
                break
        return state
