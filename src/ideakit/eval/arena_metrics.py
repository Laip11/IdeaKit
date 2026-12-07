"""Double-blind symmetric Bradley-Terry Elo arena, set diversity metrics, and backtest configs."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from ideakit.backends.embeddings import (
    UnifiedEmbeddingClient,
    compute_vendi_score,
    compute_yield_mis,
    cosine_similarity_matrix,
)
from ideakit.core.coercion import as_clean_str, coerce_winner
from ideakit.core.config import IdeaKitConfig
from ideakit.core.schema import CSResearchProposal, IdeaCard
from ideakit.core.state import IdeationState, RuntimeResources
from ideakit.eval.normalizer import CanonicalCardNormalizer


class SetMetricsReport(BaseModel):
    """Set-level quality-diversity metrics (Vendi Score, MIS Yield, and Intra-Set Distinctness)."""

    vendi_score: float = 0.0
    yield_count: int = 0
    yield_indices: list[int] = Field(default_factory=list)
    intra_set_distinctness: float = 0.0
    num_items: int = 0


class ArenaLeaderboardEntry(BaseModel):
    """One method's aggregated standing in IdeationArena."""

    method: str
    elo_by_dimension: dict[str, float] = Field(default_factory=dict)
    overall_elo: float = 1000.0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    win_rate: float = 0.0
    set_metrics: SetMetricsReport | None = None


class ArenaLeaderboard(BaseModel):
    """Complete double-blind arena leaderboard, win-rate matrix, and set metrics."""

    topic: str
    dimensions: list[str] = Field(default_factory=list)
    entries: list[ArenaLeaderboardEntry] = Field(default_factory=list)
    win_rate_matrix: dict[str, dict[str, float]] = Field(default_factory=dict)
    total_matches: int = 0


class _MultiDimMatchJudgment(BaseModel):
    winners: dict[str, Literal["A", "B", "TIE"]] = Field(default_factory=dict)
    rationale: str = ""

    @field_validator("winners", mode="before")
    @classmethod
    def _coerce_winners(cls, value: Any) -> dict[str, Literal["A", "B", "TIE"]]:
        if not isinstance(value, dict):
            return {}
        return {as_clean_str(k): coerce_winner(v) for k, v in value.items() if as_clean_str(k)}

    @field_validator("rationale", mode="before")
    @classmethod
    def _coerce_rat(cls, value: Any) -> str:
        return as_clean_str(value)


def _extract_item_text_and_score(item: CSResearchProposal | IdeaCard) -> tuple[str, float]:
    if isinstance(item, IdeaCard):
        text = f"{item.title}\n{item.core_method}"
        s = item.scores
        score = float(
            s.get(
                "overall_score",
                s.get(
                    "swiss_points",
                    s.get("novelty_score", s.get("validator_mean", 7.0)),
                ),
            )
        )
        return text, score

    text = f"{item.title}\n{item.formal_method_design}"
    report = item.evaluation_report or {}
    if "overall_score" in report:
        score = float(report["overall_score"])
    elif item.final_rank_score is not None:
        score = float(item.final_rank_score)
    else:
        score = 7.0
    return text, score


async def compute_set_metrics(
    items: Sequence[CSResearchProposal | IdeaCard],
    *,
    embeddings_client: UnifiedEmbeddingClient,
    scores: Sequence[float] | None = None,
    quality_threshold: float = 6.5,
    sim_threshold: float = 0.75,
    state: IdeationState | None = None,
) -> SetMetricsReport:
    """Compute Vendi Score, MIS Yield, and Intra-Set Distinctness (IDI) for a set of ideas."""
    n = len(items)
    if n == 0:
        return SetMetricsReport()

    extracted = [_extract_item_text_and_score(it) for it in items]
    texts = [t for t, _ in extracted]
    resolved_scores = (
        [float(s) for s in scores] if scores is not None else [sc for _, sc in extracted]
    )

    embs = await embeddings_client.aembed(texts, state=state)
    vendi = compute_vendi_score(embs)
    yield_count, yield_indices = compute_yield_mis(
        resolved_scores,
        embs,
        quality_threshold=quality_threshold,
        sim_threshold=sim_threshold,
    )

    if n < 2:
        idi = 0.0
    else:
        sim = cosine_similarity_matrix(embs)
        triu_i, triu_j = np.triu_indices(n, k=1)
        pairwise_sims = sim[triu_i, triu_j]
        idi = float(np.mean(1.0 - pairwise_sims))

    return SetMetricsReport(
        vendi_score=round(float(vendi), 4),
        yield_count=int(yield_count),
        yield_indices=[int(i) for i in yield_indices],
        intra_set_distinctness=round(float(idi), 4),
        num_items=n,
    )


def fit_bradley_terry_elo(
    methods: Sequence[str],
    wins_matrix: np.ndarray,
    *,
    initial_elo: float = 1000.0,
    smoothing: float = 0.25,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> dict[str, float]:
    """Fit Bradley-Terry Elo ratings via pure-NumPy MM algorithm with prior smoothing."""
    m = len(methods)
    if m == 0:
        return {}
    if m == 1:
        return {methods[0]: float(initial_elo)}

    w = np.asarray(wins_matrix, dtype=np.float64).copy()
    np.fill_diagonal(w, 0.0)
    n_games = w + w.T

    # Symmetric Laplace-like prior off-diagonal prevents divergence on undefeated entries
    off_diag = np.ones((m, m), dtype=np.float64) - np.eye(m, dtype=np.float64)
    w_s = w + smoothing * off_diag
    n_s = n_games + 2.0 * smoothing * off_diag

    p = np.ones(m, dtype=np.float64)
    row_wins = np.sum(w_s, axis=1)

    for _ in range(max_iter):
        denom_mat = n_s / (p[:, None] + p[None, :] + 1e-15)
        np.fill_diagonal(denom_mat, 0.0)
        denom = np.sum(denom_mat, axis=1)
        new_p = np.where(denom > 0.0, row_wins / denom, 1.0)
        new_p = np.maximum(new_p, 1e-12)
        # Normalize geometric mean to 1.0 so mean(log10(p)) == 0 -> mean Elo == initial_elo
        geom_mean = float(np.exp(np.mean(np.log(new_p))))
        new_p = new_p / geom_mean
        if float(np.max(np.abs(new_p - p))) < tol:
            p = new_p
            break
        p = new_p

    elos = initial_elo + 400.0 * np.log10(p)
    return {method: round(float(elo), 2) for method, elo in zip(methods, elos)}


def build_backtest_config(
    cutoff_date: str,
    *,
    protocol: Literal["ideabench", "liveideabench"] = "ideabench",
    base_config: IdeaKitConfig | None = None,
) -> IdeaKitConfig:
    """Build a strict temporal-firewall IdeaKitConfig for IdeaBench or LiveIdeaBench."""
    cfg = (base_config or IdeaKitConfig()).model_copy(deep=True)
    lit_update: dict[str, Any] = {"cutoff_date": cutoff_date}
    if protocol == "liveideabench":
        lit_update["sources"] = ["openalex", "arxiv"]
    else:
        lit_update["sources"] = ["openalex", "semantic_scholar", "arxiv"]
    updated_lit = cfg.literature.model_copy(update=lit_update)
    return cfg.model_copy(update={"literature": updated_lit})


class IdeationArena:
    """Double-blind position-swapped Bradley-Terry Elo arena across ideation methods."""

    def __init__(
        self,
        swap_positions: bool = True,
        dimensions: tuple[str, ...] = (
            "overall",
            "novelty",
            "soundness",
            "feasibility",
            "significance",
        ),
        initial_elo: float = 1000.0,
        normalizer: CanonicalCardNormalizer | None = None,
    ) -> None:
        self.swap_positions = swap_positions
        self.dimensions = tuple(dimensions)
        self.initial_elo = float(initial_elo)
        self.normalizer = normalizer or CanonicalCardNormalizer()

    @staticmethod
    def _format_anon_card(label: str, card: IdeaCard) -> str:
        return (
            f"[{label}]\n"
            f"Title: {card.title}\n"
            f"Research Question: {card.research_question}\n"
            f"Motivation & Gap: {card.motivation_and_gap}\n"
            f"Core Method: {card.core_method}\n"
            f"Experiment Outline: {card.experiment_outline}"
        )

    async def _judge_orientation(
        self,
        rt: RuntimeResources,
        state: IdeationState,
        topic: str,
        card_a: IdeaCard,
        card_b: IdeaCard,
        tag: str,
    ) -> dict[str, Literal["A", "B", "TIE"]]:
        dims_str = ", ".join(self.dimensions)
        prompt = (
            f"Topic: {topic}\n"
            f"Compare two anonymized proposals across dimensions: {dims_str}.\n\n"
            f"{self._format_anon_card('Proposal A', card_a)}\n\n"
            f"{self._format_anon_card('Proposal B', card_b)}\n\n"
            f"Return `winners` mapping each dimension in [{dims_str}] to 'A', 'B', or 'TIE', and a brief `rationale`."
        )
        out = await rt.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _MultiDimMatchJudgment,
            role="critic",
            state=state,
            step_name=f"arena_judge_{tag}",
        )
        return {dim: out.winners.get(dim, "TIE") for dim in self.dimensions}

    async def arun(
        self,
        topic: str,
        *,
        submissions: dict[str, Sequence[CSResearchProposal | IdeaCard]] | None = None,
        methods: Sequence[str] | None = None,
        num_ideas: int = 2,
        config: IdeaKitConfig | None = None,
        runtime: RuntimeResources | None = None,
    ) -> ArenaLeaderboard:
        """Run normalized double-blind pairwise matches and fit Bradley-Terry Elo per dimension."""
        if (submissions is None) == (methods is None):
            raise ValueError("Provide exactly one of `submissions={...}` or `methods=[...]`.")

        resolved_cfg = config or IdeaKitConfig()
        owns_runtime = runtime is None
        eval_state = IdeationState(topic=topic, num_ideas=num_ideas, config=resolved_cfg)
        if runtime is not None:
            eval_state.bind_runtime(runtime)

        try:
            rt = eval_state.get_runtime()
            if submissions is not None:
                raw_subs: dict[str, list[CSResearchProposal | IdeaCard]] = {
                    k: list(v) for k, v in submissions.items()
                }
            else:
                from ideakit import agenerate

                assert methods is not None
                raw_subs = {}
                for m_name in methods:
                    res = await agenerate(
                        topic,
                        method=m_name,
                        config=resolved_cfg,
                        runtime=rt,
                        num_ideas=num_ideas,
                    )
                    raw_subs[m_name] = list(res.proposals) if res.proposals else list(res.cards)

            method_names = list(raw_subs.keys())
            normalized_cards: dict[str, list[IdeaCard]] = {}
            for m_name, items in raw_subs.items():
                bundles = self.normalizer.normalize_many(items, prefix="anon")
                normalized_cards[m_name] = [b.card for b in bundles]

            # Set metrics per method
            set_metrics_map: dict[str, SetMetricsReport] = {}
            for m_name, items in raw_subs.items():
                set_metrics_map[m_name] = await compute_set_metrics(
                    items,
                    embeddings_client=rt.embeddings,
                    state=eval_state,
                )

            m_count = len(method_names)
            idx_of = {name: i for i, name in enumerate(method_names)}
            wins_by_dim: dict[str, np.ndarray] = {
                dim: np.zeros((m_count, m_count), dtype=np.float64)
                for dim in self.dimensions
            }
            wdl: dict[str, dict[str, int]] = {
                name: {"wins": 0, "draws": 0, "losses": 0}
                for name in method_names
            }

            match_tasks: list[tuple[str, str, int, asyncio.Task[Any]]] = []

            async def _play_one(
                m_a: str,
                m_b: str,
                card_a: IdeaCard,
                card_b: IdeaCard,
                pair_idx: int,
            ) -> dict[str, float]:
                tag = f"{m_a}_vs_{m_b}_{pair_idx}"
                if self.swap_positions:
                    w_ab, w_ba = await asyncio.gather(
                        self._judge_orientation(rt, eval_state, topic, card_a, card_b, f"{tag}_ab"),
                        self._judge_orientation(rt, eval_state, topic, card_b, card_a, f"{tag}_ba"),
                    )
                    pts: dict[str, float] = {}
                    for dim in self.dimensions:
                        v1 = w_ab.get(dim, "TIE")
                        v2 = w_ba.get(dim, "TIE")
                        # Strict agreement rule: consistent win = 1.0/0.0; inconsistent or tie = 0.5
                        if v1 == "A" and v2 == "B":
                            pts[dim] = 1.0
                        elif v1 == "B" and v2 == "A":
                            pts[dim] = 0.0
                        else:
                            pts[dim] = 0.5
                    return pts

                w_single = await self._judge_orientation(rt, eval_state, topic, card_a, card_b, tag)
                return {
                    dim: (1.0 if w_single.get(dim) == "A" else (0.0 if w_single.get(dim) == "B" else 0.5))
                    for dim in self.dimensions
                }

            pair_counter = 0
            for i in range(m_count):
                for j in range(i + 1, m_count):
                    ma, mb = method_names[i], method_names[j]
                    cards_a = normalized_cards[ma]
                    cards_b = normalized_cards[mb]
                    n_pairs = min(len(cards_a), len(cards_b))
                    for k in range(n_pairs):
                        task = asyncio.create_task(
                            _play_one(ma, mb, cards_a[k], cards_b[k], pair_counter)
                        )
                        match_tasks.append((ma, mb, pair_counter, task))
                        pair_counter += 1

            total_matches = len(match_tasks)
            primary_dim = "overall" if "overall" in self.dimensions else self.dimensions[0]

            if match_tasks:
                outcomes = await asyncio.gather(*(t for _, _, _, t in match_tasks))
                for (ma, mb, _, _), dim_pts in zip(match_tasks, outcomes):
                    ia, ib = idx_of[ma], idx_of[mb]
                    for dim, score_a in dim_pts.items():
                        score_b = 1.0 - score_a
                        wins_by_dim[dim][ia, ib] += score_a
                        wins_by_dim[dim][ib, ia] += score_b

                    p_a = dim_pts[primary_dim]
                    if p_a > 0.75:
                        wdl[ma]["wins"] += 1
                        wdl[mb]["losses"] += 1
                    elif p_a < 0.25:
                        wdl[ma]["losses"] += 1
                        wdl[mb]["wins"] += 1
                    else:
                        wdl[ma]["draws"] += 1
                        wdl[mb]["draws"] += 1

            elo_by_dim_map: dict[str, dict[str, float]] = {
                dim: fit_bradley_terry_elo(
                    method_names,
                    wins_by_dim[dim],
                    initial_elo=self.initial_elo,
                )
                for dim in self.dimensions
            }

            # Win-rate matrix on primary dimension
            primary_w = wins_by_dim[primary_dim]
            primary_n = primary_w + primary_w.T
            win_rate_matrix: dict[str, dict[str, float]] = {}
            for ma in method_names:
                ia = idx_of[ma]
                win_rate_matrix[ma] = {}
                for mb in method_names:
                    ib = idx_of[mb]
                    games = float(primary_n[ia, ib])
                    win_rate_matrix[ma][mb] = round(float(primary_w[ia, ib] / games), 4) if games > 0 else 0.5

            entries: list[ArenaLeaderboardEntry] = []
            for m_name in method_names:
                stats = wdl[m_name]
                games_played = stats["wins"] + stats["draws"] + stats["losses"]
                wr = (
                    (stats["wins"] + 0.5 * stats["draws"]) / games_played
                    if games_played > 0
                    else 0.0
                )
                method_elos = {dim: elo_by_dim_map[dim][m_name] for dim in self.dimensions}
                entries.append(
                    ArenaLeaderboardEntry(
                        method=m_name,
                        elo_by_dimension=method_elos,
                        overall_elo=method_elos[primary_dim],
                        wins=stats["wins"],
                        draws=stats["draws"],
                        losses=stats["losses"],
                        win_rate=round(wr, 4),
                        set_metrics=set_metrics_map[m_name],
                    )
                )

            entries.sort(key=lambda e: (-e.overall_elo, -e.win_rate, e.method))
            return ArenaLeaderboard(
                topic=topic,
                dimensions=list(self.dimensions),
                entries=entries,
                win_rate_matrix=win_rate_matrix,
                total_matches=total_matches,
            )
        finally:
            if owns_runtime and eval_state.has_runtime():
                await eval_state.get_runtime().aclose()
