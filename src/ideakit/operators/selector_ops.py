"""Slot 5: Selector operators for cosine deduplication, clustering, Swiss tournament, and QD union."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, field_validator

from ideakit.backends.embeddings import (
    cluster_and_select_representatives,
    compute_yield_mis,
    greedy_cosine_deduplicate,
)
from ideakit.core.coercion import as_clean_str, coerce_winner
from ideakit.core.operator import SelectorOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import IdeaCard
from ideakit.core.state import IdeationState


class _PairwiseJudgmentOutput(BaseModel):
    winner: Literal["A", "B", "TIE"] = "A"
    rationale: str = ""

    @field_validator("winner", mode="before")
    @classmethod
    def _coerce_win(cls, value: Any) -> str:
        return coerce_winner(value)

    @field_validator("rationale", mode="before")
    @classmethod
    def _coerce_rat(cls, value: Any) -> str:
        return as_clean_str(value)


def _card_composite_score(card: IdeaCard) -> float:
    s = card.scores
    if "swiss_points" in s:
        return float(s["swiss_points"])
    if "ucb_score" in s:
        return float(s["ucb_score"])
    if "validator_mean" in s:
        return float(s["validator_mean"])
    if "novelty_score" in s:
        return float(s["novelty_score"])
    if "pattern_audit_score" in s:
        return float(s["pattern_audit_score"])
    return float(s.get("prior_probability", 0.0))


def _find_swiss_pairing(
    ordered_ids: list[str],
    played_pairs: set[frozenset[str]],
) -> list[tuple[str, str]] | None:
    """Find a near-rank non-repeating matching over `ordered_ids`, or None if impossible."""
    if not ordered_ids:
        return []
    first = ordered_ids[0]
    rest = ordered_ids[1:]
    for idx, partner in enumerate(rest):
        if frozenset((first, partner)) in played_pairs:
            continue
        remaining = rest[:idx] + rest[idx + 1 :]
        sub = _find_swiss_pairing(remaining, played_pairs)
        if sub is not None:
            return [(first, partner), *sub]
    return None


@register_operator("cosine_deduplicator")
class CosineDeduplicator(SelectorOperator):
    """Greedy cosine deduplication aligned with Stanford AI-Researcher's 0.80 threshold."""

    def __init__(
        self,
        threshold: float = 0.80,
        target: Literal["auto", "seeds", "cards"] = "auto",
    ) -> None:
        self.threshold = threshold
        self.target = target

    async def arun(self, state: IdeationState) -> IdeationState:
        mode = self.target
        if mode == "auto":
            mode = "cards" if state.cards else "seeds"

        runtime = state.get_runtime()

        if mode == "cards":
            if len(state.cards) <= 1:
                return state
            texts = [f"{c.title}\n{c.core_method}" for c in state.cards]
            embs = await runtime.embeddings.aembed(texts, state=state)
            kept, kept_indices = greedy_cosine_deduplicate(
                state.cards, embs, threshold=self.threshold
            )
            kept_set = set(kept_indices)
            for idx, card in enumerate(state.cards):
                if idx not in kept_set:
                    rej = f"COSINE_DUP:{card.title}"
                    if rej not in state.rejected_history:
                        state.rejected_history.append(rej)
            state.cards = kept
            return state

        if len(state.seeds) <= 1:
            return state
        texts = [f"{s.title}\n{s.bottleneck}\n{s.core_insight}" for s in state.seeds]
        embs = await runtime.embeddings.aembed(texts, state=state)
        kept_seeds, kept_indices = greedy_cosine_deduplicate(
            state.seeds, embs, threshold=self.threshold
        )
        kept_set = set(kept_indices)
        for idx, seed in enumerate(state.seeds):
            if idx not in kept_set:
                rej = f"COSINE_DUP:{seed.title}"
                if rej not in state.rejected_history:
                    state.rejected_history.append(rej)
        state.seeds = kept_seeds
        return state


@register_operator("cluster_representative_selector")
class ClusterRepresentativeSelector(SelectorOperator):
    """Cluster IdeaCards semantically and keep top-scoring representative per cluster (NOVA)."""

    def __init__(self, k: int | None = None) -> None:
        self.k = k

    async def arun(self, state: IdeationState) -> IdeationState:
        if len(state.cards) <= 1:
            return state
        target_k = (
            min(len(state.cards), max(1, self.k))
            if self.k is not None
            else min(len(state.cards), max(state.num_ideas * 2, 4))
        )
        if target_k >= len(state.cards):
            return state

        runtime = state.get_runtime()
        texts = [f"{c.title}\n{c.core_method}" for c in state.cards]
        embs = await runtime.embeddings.aembed(texts, state=state)
        scores = [_card_composite_score(c) for c in state.cards]
        state.cards = cluster_and_select_representatives(
            state.cards,
            embs,
            k=target_k,
            scores=scores,
        )
        return state


@register_operator("swiss_tournament_ranker")
class SwissTournamentRanker(SelectorOperator):
    """R-round Swiss tournament with no-rematch pairing and optional position-swapped double-blind judging."""

    def __init__(self, rounds: int = 5, swap_positions: bool = True) -> None:
        self.rounds = max(1, rounds)
        self.swap_positions = swap_positions

    async def _judge_pair(
        self,
        state: IdeationState,
        card_a: IdeaCard,
        card_b: IdeaCard,
        round_idx: int,
        match_idx: int,
    ) -> tuple[float, float]:
        runtime = state.get_runtime()

        def _format_card(label: str, c: IdeaCard) -> str:
            return (
                f"[{label}] {c.title}\n"
                f"RQ: {c.research_question}\n"
                f"Gap: {c.motivation_and_gap}\n"
                f"Method: {c.core_method}\n"
                f"Experiment: {c.experiment_outline}"
            )

        async def _single_compare(first: IdeaCard, second: IdeaCard, tag: str) -> str:
            prompt = (
                f"Topic: {state.topic}\n"
                "Compare Candidate A and Candidate B on novelty, soundness, and experimental rigor.\n\n"
                f"{_format_card('Candidate A', first)}\n\n"
                f"{_format_card('Candidate B', second)}\n\n"
                "Return winner ('A', 'B', or 'TIE') and concise rationale."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _PairwiseJudgmentOutput,
                role="critic",
                state=state,
                step_name=f"swiss_r{round_idx}_m{match_idx}_{tag}",
            )
            return out.winner

        if self.swap_positions:
            w_ab, w_ba = await asyncio.gather(
                _single_compare(card_a, card_b, "ab"),
                _single_compare(card_b, card_a, "ba"),
            )
            score_a = 0.0
            score_b = 0.0
            # Forward: A is card_a, B is card_b
            if w_ab == "A":
                score_a += 0.5
            elif w_ab == "B":
                score_b += 0.5
            else:
                score_a += 0.25
                score_b += 0.25
            # Swapped: A is card_b, B is card_a
            if w_ba == "A":
                score_b += 0.5
            elif w_ba == "B":
                score_a += 0.5
            else:
                score_a += 0.25
                score_b += 0.25
            return score_a, score_b

        w = await _single_compare(card_a, card_b, "ab")
        if w == "A":
            return 1.0, 0.0
        if w == "B":
            return 0.0, 1.0
        return 0.5, 0.5

    async def arun(self, state: IdeationState) -> IdeationState:
        cards = state.cards
        if not cards:
            return state
        if len(cards) == 1:
            cards[0].scores["swiss_points"] = 1.0
            state.metadata["swiss_played_pairs"] = []
            return state

        card_by_id = {c.card_id: c for c in cards}
        orig_rank = {c.card_id: idx for idx, c in enumerate(cards)}
        points: dict[str, float] = {c.card_id: 0.0 for c in cards}
        played_pairs: set[frozenset[str]] = set()
        played_pair_records: list[tuple[str, str]] = []
        had_bye: set[str] = set()

        for round_idx in range(self.rounds):
            ordered = sorted(
                [c.card_id for c in cards],
                key=lambda cid: (-points[cid], orig_rank[cid]),
            )

            bye_id: str | None = None
            active_ids = list(ordered)
            if len(active_ids) % 2 == 1:
                candidates_for_bye = [cid for cid in reversed(active_ids) if cid not in had_bye]
                bye_id = candidates_for_bye[0] if candidates_for_bye else active_ids[-1]
                active_ids.remove(bye_id)

            pairings = _find_swiss_pairing(active_ids, played_pairs)
            if pairings is None or not pairings:
                break

            if bye_id is not None:
                had_bye.add(bye_id)
                points[bye_id] += 0.5

            for a_id, b_id in pairings:
                played_pairs.add(frozenset((a_id, b_id)))
                played_pair_records.append((a_id, b_id))

            match_outcomes = await asyncio.gather(
                *(
                    self._judge_pair(
                        state,
                        card_by_id[a_id],
                        card_by_id[b_id],
                        round_idx,
                        match_idx,
                    )
                    for match_idx, (a_id, b_id) in enumerate(pairings)
                )
            )
            for (a_id, b_id), (pts_a, pts_b) in zip(pairings, match_outcomes):
                points[a_id] += pts_a
                points[b_id] += pts_b

        for c in cards:
            c.scores["swiss_points"] = points[c.card_id]

        state.cards = sorted(
            cards,
            key=lambda c: (-c.scores.get("swiss_points", 0.0), orig_rank[c.card_id]),
        )
        state.metadata["swiss_played_pairs"] = played_pair_records
        return state


@register_operator("literature_data_union_selector")
class LiteratureDataUnionSelector(SelectorOperator):
    """Select a deduplicated union of top literature-novelty and top empirical-UCB cards (HypoRefine)."""

    def __init__(self, top_k: int | None = None) -> None:
        self.top_k = top_k

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            return state
        k = max(1, self.top_k if self.top_k is not None else state.num_ideas)
        lit_quota = (k + 1) // 2
        data_quota = max(1, k - lit_quota)

        by_lit = sorted(
            state.cards,
            key=lambda c: (
                float(c.scores.get("novelty_score", 0.0)),
                float(c.scores.get("validator_mean", 0.0)),
                float(c.scores.get("swiss_points", 0.0)),
            ),
            reverse=True,
        )
        by_data = sorted(
            state.cards,
            key=lambda c: (
                float(c.scores.get("ucb_score", 0.0)),
                float(c.scores.get("empirical_acc", 0.0)),
            ),
            reverse=True,
        )

        selected: list[IdeaCard] = []
        seen_ids: set[str] = set()

        for c in by_lit[:lit_quota]:
            if c.card_id not in seen_ids:
                seen_ids.add(c.card_id)
                selected.append(c)

        added_data = 0
        for c in by_data:
            if added_data >= data_quota:
                break
            if c.card_id not in seen_ids:
                seen_ids.add(c.card_id)
                selected.append(c)
                added_data += 1

        for c in by_data + by_lit:
            if len(selected) >= k:
                break
            if c.card_id not in seen_ids:
                seen_ids.add(c.card_id)
                selected.append(c)

        state.cards = selected[:k]
        return state


@register_operator("yield_mis_selector")
class YieldMISSelector(SelectorOperator):
    """Select max quality-filtered semantically independent subset via MIS Yield (IDEAgent)."""

    def __init__(
        self,
        quality_threshold: float = 0.5,
        sim_threshold: float = 0.75,
        top_k: int | None = None,
    ) -> None:
        self.quality_threshold = quality_threshold
        self.sim_threshold = sim_threshold
        self.top_k = top_k

    async def arun(self, state: IdeationState) -> IdeationState:
        if not state.cards:
            state.metadata["yield_mis_size"] = 0
            return state

        runtime = state.get_runtime()
        texts = [f"{c.title}\n{c.core_method}" for c in state.cards]
        embs = await runtime.embeddings.aembed(texts, state=state)

        def _quality(c: IdeaCard) -> float:
            s = c.scores
            if "rigor_score" in s:
                return float(s["rigor_score"])
            if "validator_mean" in s:
                return float(s["validator_mean"]) / 5.0
            if "novelty_score" in s:
                return float(s["novelty_score"]) / 10.0
            if "mcts_value" in s:
                return float(s["mcts_value"])
            return 0.7

        scores = [_quality(c) for c in state.cards]
        yield_count, selected_indices = compute_yield_mis(
            scores,
            embs,
            quality_threshold=self.quality_threshold,
            sim_threshold=self.sim_threshold,
        )
        state.metadata["yield_mis_size"] = yield_count
        limit = max(1, self.top_k if self.top_k is not None else state.num_ideas)

        if yield_count > 0:
            chosen = [state.cards[i] for i in selected_indices]
            chosen.sort(key=_card_composite_score, reverse=True)
            state.cards = chosen[: max(limit, len(chosen))] if self.top_k is None else chosen[:limit]
            return state

        # Safeguard #3: non-empty fallback when high threshold filters out all candidates
        order = sorted(range(len(state.cards)), key=lambda i: (-scores[i], i))
        ordered_cards = [state.cards[i] for i in order]
        ordered_embs = embs[order]
        deduped, _ = greedy_cosine_deduplicate(ordered_cards, ordered_embs, threshold=self.sim_threshold)
        state.cards = (deduped or ordered_cards)[:limit]
        return state


@register_operator("pairwise_elo_ranker")
class PairwiseEloRanker(SelectorOperator):
    """Rank IdeaCards via pairwise interestingness comparisons and K=32 Logistic Elo updates (SciMuse)."""

    def __init__(
        self,
        rounds: int = 3,
        k_factor: float = 32.0,
        initial_rating: float = 1000.0,
        swap_positions: bool = True,
    ) -> None:
        self.rounds = max(1, rounds)
        self.k_factor = float(k_factor)
        self.initial_rating = float(initial_rating)
        self.swap_positions = swap_positions

    async def arun(self, state: IdeationState) -> IdeationState:
        cards = state.cards
        if not cards:
            return state
        if len(cards) == 1:
            cards[0].scores["elo_rating"] = self.initial_rating
            return state

        runtime = state.get_runtime()
        ratings: dict[str, float] = {
            c.card_id: float(c.scores.get("elo_rating", self.initial_rating))
            for c in cards
        }
        card_by_id = {c.card_id: c for c in cards}
        played_pairs: set[frozenset[str]] = set()
        elo_history: list[dict[str, float | str]] = []
        had_bye: set[str] = set()

        async def _compare_once(first: IdeaCard, second: IdeaCard, tag: str) -> str:
            prompt = (
                f"Topic: {state.topic}\n"
                "Judge which cross-disciplinary research card has higher scientific interestingness and surprise.\n"
                f"[A] {first.title}: {first.core_method}\n"
                f"[B] {second.title}: {second.core_method}\n"
                "Return winner ('A', 'B', or 'TIE')."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _PairwiseJudgmentOutput,
                role="critic",
                state=state,
                step_name=f"elo_compare_{tag}",
            )
            return out.winner

        for round_idx in range(self.rounds):
            ordered_ids = sorted(ratings.keys(), key=lambda cid: -ratings[cid])
            active_ids = list(ordered_ids)
            if len(active_ids) % 2 == 1:
                candidates_for_bye = [cid for cid in reversed(active_ids) if cid not in had_bye]
                bye_id = candidates_for_bye[0] if candidates_for_bye else active_ids[-1]
                had_bye.add(bye_id)
                active_ids.remove(bye_id)
            pairings = _find_swiss_pairing(active_ids, played_pairs)
            if not pairings:
                # Fallback round-robin slice if all pairs exhausted
                pairings = [
                    (active_ids[i], active_ids[i + 1])
                    for i in range(0, len(active_ids) - 1, 2)
                ]
            if not pairings:
                break

            for match_idx, (cid_a, cid_b) in enumerate(pairings):
                played_pairs.add(frozenset((cid_a, cid_b)))
                card_a, card_b = card_by_id[cid_a], card_by_id[cid_b]
                if self.swap_positions:
                    w_ab, w_ba = await asyncio.gather(
                        _compare_once(card_a, card_b, f"r{round_idx}_m{match_idx}_ab"),
                        _compare_once(card_b, card_a, f"r{round_idx}_m{match_idx}_ba"),
                    )
                    score_a = (0.5 if w_ab == "A" else (0.25 if w_ab == "TIE" else 0.0)) + (
                        0.5 if w_ba == "B" else (0.25 if w_ba == "TIE" else 0.0)
                    )
                else:
                    w = await _compare_once(card_a, card_b, f"r{round_idx}_m{match_idx}")
                    score_a = 1.0 if w == "A" else (0.5 if w == "TIE" else 0.0)
                score_b = 1.0 - score_a

                ra, rb = ratings[cid_a], ratings[cid_b]
                exp_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
                exp_b = 1.0 - exp_a
                ratings[cid_a] = ra + self.k_factor * (score_a - exp_a)
                ratings[cid_b] = rb + self.k_factor * (score_b - exp_b)
                elo_history.append(
                    {
                        "round": float(round_idx),
                        "a": cid_a,
                        "b": cid_b,
                        "score_a": score_a,
                        "elo_a": round(ratings[cid_a], 2),
                        "elo_b": round(ratings[cid_b], 2),
                    }
                )

        for c in cards:
            c.scores["elo_rating"] = round(ratings[c.card_id], 4)
        state.cards = sorted(cards, key=lambda c: -c.scores.get("elo_rating", self.initial_rating))
        state.metadata["scimuse_elo_history"] = elo_history
        return state
