"""Slot 2: Divergent proposer operators and Verbalized Sampling anti-collapse mixin."""

from __future__ import annotations

import asyncio
import random
import uuid
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from ideakit.core.coercion import as_clean_str, coerce_optional_float, coerce_str_list
from ideakit.core.operator import ProposerOperator
from ideakit.core.registry import register_operator
from ideakit.core.schema import IdeaCard, IdeaSeed, PaperRecord
from ideakit.core.state import IdeationState

ML_IDEATION_PATTERNS: list[dict[str, Any]] = [
    {
        "pattern_id": "rep_collapse_geom_reg",
        "name": "Representation Collapse Geometric Regularization",
        "bottleneck_signature": "Embedding or hidden-state anisotropy and dimensional collapse under self-supervised or alignment training.",
        "mechanism_blueprint": "Introduce spectral / covariance / von Mises-Fisher isotropy regularization or hyperspherical uniformity constraints.",
        "fatal_reviewer_flaws": [
            "Regularizer merely mimics standard weight decay or batchnorm without ablation.",
            "Hyperparameter sensitivity destroys downstream accuracy when lambda varies.",
        ],
    },
    {
        "pattern_id": "train_infer_mismatch_align",
        "name": "Train-Inference Objective Misalignment",
        "bottleneck_signature": "Exposure bias, teacher-forcing mismatch, or surrogate loss divergence from test-time decoding metrics.",
        "mechanism_blueprint": "Bridge training and inference via rollout-aware objective, scheduled feedback, or sequence-level calibration.",
        "fatal_reviewer_flaws": [
            "Excessive training wall-clock overhead makes rollout training impractical.",
            "Gains vanish once inference temperature or beam size is tuned.",
        ],
    },
    {
        "pattern_id": "quadratic_sparse_lowrank",
        "name": "Quadratic Complexity Sparse/Low-Rank Approximation",
        "bottleneck_signature": "O(N^2) attention, kernel, or pairwise interaction bottleneck on long sequences or large graphs.",
        "mechanism_blueprint": "Factorize dense operators via adaptive block-sparsity, landmark Nystrom bases, or dynamic token routing.",
        "fatal_reviewer_flaws": [
            "Theoretical FLOPs drop but real wall-clock latency worsens due to uncoalesced memory access.",
            "Accuracy degrades sharply on needle-in-a-haystack long-context retrieval.",
        ],
    },
    {
        "pattern_id": "implicit_bias_explicit",
        "name": "Explicit Exploitation of Implicit Optimization Bias",
        "bottleneck_signature": "Uncontrolled sharpness, grokking delay, or feature-learning drift in overparameterized networks.",
        "mechanism_blueprint": "Characterize the implicit Hessian/margin bias theoretically and convert it into an explicit lightweight update rule.",
        "fatal_reviewer_flaws": [
            "Theoretical assumptions (e.g., linear NTK regime) fail to hold on real deep transformers.",
            "No empirical comparison against SAM or cosine warmup baselines.",
        ],
    },
    {
        "pattern_id": "bilevel_meta_adaptive",
        "name": "Bilevel / Meta-Feedback Adaptive Control",
        "bottleneck_signature": "Static hyperparameters, fixed data mixing ratios, or rigid step budgets across heterogeneous samples.",
        "mechanism_blueprint": "Formulate an online inner-outer feedback controller adjusting weights via validation gradient alignment or bandit rewards.",
        "fatal_reviewer_flaws": [
            "Hypergradient approximation noise causes oscillations and instability.",
            "Outer-loop compute cost exceeds simple grid search or curriculum heuristic.",
        ],
    },
    {
        "pattern_id": "failure_mode_divide_conquer",
        "name": "Fine-Grained Failure-Mode Divide-and-Conquer",
        "bottleneck_signature": "Aggregate metrics hide catastrophic errors on minority regimes, tail lengths, or compositional splits.",
        "mechanism_blueprint": "Cluster error syndromes into orthogonal failure regimes and route each regime to specialized lightweight heads.",
        "fatal_reviewer_flaws": [
            "Oracle regime classifier assumption leaks test labels or fails under domain shift.",
            "Gain comes solely from increased parameter count rather than specialization.",
        ],
    },
    {
        "pattern_id": "cross_granularity_bridge",
        "name": "Cross-Granularity Consistency Bridging",
        "bottleneck_signature": "Token-level local decisions conflict with sequence-, patch-, or trajectory-level global semantics.",
        "mechanism_blueprint": "Couple fine-grained and coarse-grained representations via bidirectional consistency or hierarchical residual pooling.",
        "fatal_reviewer_flaws": [
            "Multi-scale fusion adds complexity without isolating where single-scale representations fail.",
            "Fails to outperform simple multi-crop or ensemble baselines at equal compute.",
        ],
    },
    {
        "pattern_id": "test_time_dynamic_compute",
        "name": "Adaptive Test-Time Compute Allocation",
        "bottleneck_signature": "Uniform inference budget wastes FLOPs on easy inputs while under-thinking hard reasoning instances.",
        "mechanism_blueprint": "Estimate calibrated uncertainty/entropy mid-trajectory to dynamically trigger early exit or deeper verification.",
        "fatal_reviewer_flaws": [
            "Router confidence is uncalibrated out-of-distribution, causing premature exits.",
            "Latency variance breaks batched GPU serving throughput.",
        ],
    },
    {
        "pattern_id": "causal_confounder_disentangle",
        "name": "Causal Confounder Disentanglement",
        "bottleneck_signature": "Spurious shortcut correlations dominate empirical risk minimization under distribution shifts.",
        "mechanism_blueprint": "Identify invariant vs. environmental factors via interventional counterfactual augmentation or front-door adjustment.",
        "fatal_reviewer_flaws": [
            "Assumes clean environment partitions that are unavailable in real datasets.",
            "In-distribution accuracy drops substantially below ERM.",
        ],
    },
    {
        "pattern_id": "synthetic_hard_selfplay",
        "name": "Synthetic Hard-Case Self-Play Curriculum",
        "bottleneck_signature": "Static benchmarks saturate or lack targeted boundary cases exposing reasoning flaws.",
        "mechanism_blueprint": "Co-evolve a verifier-grounded generator and solver in an asymmetric curriculum targeting frontier failure boundaries.",
        "fatal_reviewer_flaws": [
            "Self-play collapses into repetitive or unverifiable synthetic hallucinations.",
            "Improvements do not transfer beyond synthetic tasks to held-out human benchmarks.",
        ],
    },
    {
        "pattern_id": "discrete_continuous_relax",
        "name": "Differentiable Discrete-Continuous Relaxation",
        "bottleneck_signature": "Non-differentiable routing, discrete structure selection, or quantized operations block end-to-end gradient flow.",
        "mechanism_blueprint": "Design low-variance Rao-Blackwellized / straight-through / Gumbel-Sinkhorn relaxations with annealing guarantees.",
        "fatal_reviewer_flaws": [
            "Discretization gap between soft training and hard inference erases training gains.",
            "Gradient estimator variance explodes with sequence or action cardinality.",
        ],
    },
    {
        "pattern_id": "variational_dual_bound",
        "name": "Variational / Dual Bound Tightening",
        "bottleneck_signature": "Loose ELBO, min-max duality gap, or high-bias surrogate bounds degrade probabilistic calibration.",
        "mechanism_blueprint": "Introduce tighter importance-weighted, f-divergence, or Fenchel-dual variational bounds with tractable estimators.",
        "fatal_reviewer_flaws": [
            "Tighter bound incurs prohibitive Monte Carlo sample variance or compute.",
            "Bound tightness does not correlate with downstream generation quality.",
        ],
    },
    {
        "pattern_id": "lossy_state_kv_compression",
        "name": "Salient-Aware Lossy State & KV Compression",
        "bottleneck_signature": "Memory bandwidth and KV-cache footprint bottleneck long-horizon autoregressive generation.",
        "mechanism_blueprint": "Evict or quantize low-saliency states using attention-sink preservation, query-aware sketching, or residual error feedback.",
        "fatal_reviewer_flaws": [
            "Eviction heuristic breaks multi-turn KV reuse or catastrophic forgetting of early instructions.",
            "Quantization bit-packing overhead negates memory bandwidth savings on small batch sizes.",
        ],
    },
    {
        "pattern_id": "cross_modal_struct_transfer",
        "name": "Cross-Modal / Graph-Isomorphic Structure Transfer",
        "bottleneck_signature": "Modality-specific architectures fail to exploit shared topological or relational priors across domains.",
        "mechanism_blueprint": "Align relational graph/spectral invariants across modalities via shared structural adapters or equivariant projections.",
        "fatal_reviewer_flaws": [
            "Cross-modal alignment destroys modality-specific fine details needed for high accuracy.",
            "Lacks strong unimodal pre-trained baselines.",
        ],
    },
    {
        "pattern_id": "metric_distortion_recal",
        "name": "Evaluation Metric Distortion Recalibration",
        "bottleneck_signature": "Proxy metrics (BLEU, perplexity, pass@1, length-biased Elo) reward superficial artifacts over true capability.",
        "mechanism_blueprint": "Construct debiased, perturbation-invariant or position/length-controlled evaluation & training reward signals.",
        "fatal_reviewer_flaws": [
            "Proposed metric lacks correlation study with human expert judgments.",
            "Recalibrated reward can still be gamed via verbosity or hedging.",
        ],
    },
]


class _SeedCandidate(BaseModel):
    title: str
    bottleneck: str
    core_insight: str
    inspiration_paper_ids: list[str] = Field(default_factory=list)
    prior_probability: float | None = None

    @field_validator("title", "bottleneck", "core_insight", mode="before")
    @classmethod
    def _coerce_seed_strs(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("inspiration_paper_ids", mode="before")
    @classmethod
    def _coerce_seed_pids(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("prior_probability", mode="before")
    @classmethod
    def _coerce_seed_prob(cls, value: Any) -> float | None:
        return coerce_optional_float(value, low=0.0)


class _SeedBatchOutput(BaseModel):
    seeds: list[_SeedCandidate] = Field(default_factory=list)


class _PatternSelectionOutput(BaseModel):
    selected_pattern_ids: list[str] = Field(default_factory=list)
    diagnosed_bottleneck: str = ""

    @field_validator("selected_pattern_ids", mode="before")
    @classmethod
    def _coerce_pat_ids(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("diagnosed_bottleneck", mode="before")
    @classmethod
    def _coerce_diag(cls, value: Any) -> str:
        return as_clean_str(value)


class _CardDraftOutput(BaseModel):
    title: str
    research_question: str
    motivation_and_gap: str
    core_method: str
    experiment_outline: str
    protected_novel_core: str = ""
    inspiration_paper_ids: list[str] = Field(default_factory=list)
    prior_probability: float | None = None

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
    def _coerce_card_strs(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("inspiration_paper_ids", mode="before")
    @classmethod
    def _coerce_card_pids(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("prior_probability", mode="before")
    @classmethod
    def _coerce_card_prob(cls, value: Any) -> float | None:
        return coerce_optional_float(value, low=0.0)


class _CardBatchOutput(BaseModel):
    cards: list[_CardDraftOutput] = Field(default_factory=list)


def _format_papers_brief(papers: list[PaperRecord], max_items: int = 8) -> str:
    if not papers:
        return "(no literature available)"
    return "\n".join(
        f"- [{p.paper_id}] ({p.year or '?'}) {p.title}: {(p.abstract or '')[:200]}"
        for p in papers[:max_items]
    )


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class VerbalizedSamplingMixin:
    """ICML'26 Verbalized Sampling: generate diverse candidates with normalized prior probabilities."""

    @staticmethod
    def _normalize_probabilities(raw_probs: list[float | None]) -> list[float]:
        n = len(raw_probs)
        if n == 0:
            return []
        cleaned = [float(p) if (p is not None and float(p) > 0.0) else (1.0 / n) for p in raw_probs]
        total = sum(cleaned)
        if total <= 1e-12:
            return [1.0 / n] * n
        return [p / total for p in cleaned]

    @classmethod
    def _sample_by_probability(
        cls,
        items: list[Any],
        raw_probs: list[float | None],
        target_k: int,
        seed: int = 42,
    ) -> tuple[list[Any], list[float]]:
        if not items:
            return [], []
        norm_probs = cls._normalize_probabilities(raw_probs)
        k = min(max(1, target_k), len(items))
        if k == len(items):
            return list(items), norm_probs
        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(len(items), size=k, replace=False, p=np.asarray(norm_probs, dtype=np.float64))
        selected = [items[int(i)] for i in chosen_idx]
        selected_probs = [norm_probs[int(i)] for i in chosen_idx]
        return selected, selected_probs

    @classmethod
    async def _propose_seeds(
        cls,
        state: IdeationState,
        prompt: str,
        target_count: int,
        *,
        step_name: str,
        role: Literal["default", "cheap", "critic"] = "default",
        lineage_prefix: str = "seed",
        sample_seed: int = 42,
    ) -> list[IdeaSeed]:
        runtime = state.get_runtime()
        if state.use_verbalized_sampling:
            oversample = max(target_count + 2, target_count * 2)
            vs_prompt = (
                f"{prompt}\n\n"
                f"[Verbalized Sampling Enabled]\n"
                f"Generate {oversample} diverse research idea candidates covering both high-confidence "
                "and non-trivial long-tail mechanisms. Assign each candidate a positive `prior_probability` "
                "representing your calibrated belief distribution across the candidate set."
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": vs_prompt}],
                _SeedBatchOutput,
                role=role,
                state=state,
                step_name=f"{step_name}_vs",
            )
            candidates = [c for c in out.seeds if c.title.strip()]
            if not candidates:
                candidates = [
                    _SeedCandidate(
                        title=f"Mechanism Hypothesis for {state.topic}",
                        bottleneck=f"Core bottleneck in {state.topic}",
                        core_insight=f"First-principles formulation addressing {state.topic}.",
                        prior_probability=1.0,
                    )
                ]
            sampled, probs = cls._sample_by_probability(
                candidates,
                [c.prior_probability for c in candidates],
                target_count,
                seed=sample_seed,
            )
            return [
                IdeaSeed(
                    seed_id=_uid(lineage_prefix),
                    title=c.title.strip(),
                    bottleneck=(c.bottleneck or f"Bottleneck in {state.topic}").strip(),
                    core_insight=(c.core_insight or c.title).strip(),
                    inspiration_paper_ids=list(c.inspiration_paper_ids),
                    prior_probability=float(prob),
                    lineage_id=lineage_prefix,
                )
                for c, prob in zip(sampled, probs)
                if c.title.strip()
            ]

        standard_prompt = (
            f"{prompt}\n\n"
            f"Generate {target_count} distinct, concrete research idea seeds with sharp bottlenecks "
            "and actionable core insights."
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": standard_prompt}],
            _SeedBatchOutput,
            role=role,
            state=state,
            step_name=step_name,
        )
        valid_seeds = [
            IdeaSeed(
                seed_id=_uid(lineage_prefix),
                title=c.title.strip(),
                bottleneck=(c.bottleneck or f"Bottleneck in {state.topic}").strip(),
                core_insight=(c.core_insight or c.title).strip(),
                inspiration_paper_ids=list(c.inspiration_paper_ids),
                lineage_id=lineage_prefix,
            )
            for c in out.seeds[:target_count]
            if c.title.strip()
        ]
        if not valid_seeds:
            valid_seeds.append(
                IdeaSeed(
                    seed_id=_uid(lineage_prefix),
                    title=f"Structured Mechanism for {state.topic}",
                    bottleneck=f"Core bottleneck in {state.topic}",
                    core_insight=f"Principled mechanism targeting {state.topic}.",
                    lineage_id=lineage_prefix,
                )
            )
        return valid_seeds


@register_operator("direct_proposer")
class DirectProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Standard baseline proposer supporting zero-shot, CoT, and RAG modes."""

    def __init__(
        self,
        mode: Literal["zero_shot", "cot", "rag"] = "rag",
        num_candidates: int | None = None,
    ) -> None:
        self.mode = mode
        self.num_candidates = num_candidates

    async def arun(self, state: IdeationState) -> IdeationState:
        target = self.num_candidates or max(state.num_ideas, 2)
        if self.mode == "zero_shot":
            prompt = f"Topic: {state.topic}\nPropose novel AI/CS research ideas directly."
        elif self.mode == "cot":
            prompt = (
                f"Topic: {state.topic}\n"
                "First diagnose fundamental algorithmic bottlenecks in current approaches step-by-step, "
                "then propose novel mechanistic breakthroughs."
            )
        else:
            papers = state.knowledge.paper_pool.all_papers()
            prompt = (
                f"Topic: {state.topic}\n"
                f"Grounded literature:\n{_format_papers_brief(papers)}\n\n"
                "Propose novel research ideas addressing documented gaps in these papers."
            )

        seeds = await self._propose_seeds(
            state,
            prompt,
            target,
            step_name=f"direct_propose_{self.mode}",
            lineage_prefix=f"direct_{self.mode}",
        )
        state.seeds.extend(seeds)
        return state


@register_operator("overgenerate_seed_proposer")
class OvergenerateSeedProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Overgenerate lightweight IdeaSeeds across shuffled PaperPool subsets (AI-Researcher)."""

    def __init__(
        self,
        overgen_factor: int = 4,
        subset_size: int = 6,
        seed: int = 42,
    ) -> None:
        self.overgen_factor = max(1, overgen_factor)
        self.subset_size = max(1, subset_size)
        self.seed = seed

    async def arun(self, state: IdeationState) -> IdeationState:
        target = max(state.num_ideas * self.overgen_factor, 8)
        papers = state.knowledge.paper_pool.all_papers()

        num_batches = max(2, min(4, (target + 3) // 4))
        per_batch = max(2, (target + num_batches - 1) // num_batches)

        async def _run_batch(batch_idx: int) -> list[IdeaSeed]:
            if papers:
                shuffled = list(papers)
                random.Random(self.seed + batch_idx).shuffle(shuffled)
                subset = shuffled[: self.subset_size]
                lit_context = _format_papers_brief(subset, max_items=self.subset_size)
            else:
                lit_context = "(empty literature pool)"

            prompt = (
                f"Topic: {state.topic}\n"
                f"Batch #{batch_idx + 1} inspiration literature subset:\n{lit_context}\n\n"
                "Synthesize non-obvious, non-overlapping research idea seeds inspired by tensions across these papers."
            )
            return await self._propose_seeds(
                state,
                prompt,
                per_batch,
                step_name=f"overgen_batch_{batch_idx}",
                lineage_prefix=f"overgen_b{batch_idx}",
                sample_seed=self.seed + batch_idx,
            )

        batches = await asyncio.gather(*(_run_batch(i) for i in range(num_batches)))
        combined = [s for batch in batches for s in batch][:target]
        state.seeds.extend(combined)
        return state


@register_operator("trend_extrapolation_proposer")
class TrendExtrapolationProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Extrapolate t_0 -> t_{+1} research ideas along chronological CitationChains (CoI-Agent)."""

    def __init__(self, num_candidates: int | None = None) -> None:
        self.num_candidates = num_candidates

    async def arun(self, state: IdeationState) -> IdeationState:
        target = self.num_candidates or max(state.num_ideas * 2, 4)
        chains = state.knowledge.citation_chains
        trends = state.metadata.get("coi_evolution_trends", [])

        chain_blocks: list[str] = []
        for chain in chains[:4]:
            links_txt = " -> ".join(f"[{lnk.year or '?'}] {lnk.title}" for lnk in chain.links)
            chain_blocks.append(
                f"Chain ({chain.anchor_paper_id}): {links_txt}\n"
                f"  Trend: {chain.synthesized_trend}\n"
                f"  Next step: {chain.extrapolated_future_direction}"
            )
        if not chain_blocks:
            chain_blocks.append(_format_papers_brief(state.knowledge.paper_pool.all_papers()))

        prompt = (
            f"Topic: {state.topic}\n"
            f"Evolutionary literature chains:\n" + "\n".join(chain_blocks) + "\n"
            f"Trend metadata: {trends}\n\n"
            "Extrapolate the next evolutionary step (t0 -> t+1) beyond the current frontier."
        )
        seeds = await self._propose_seeds(
            state,
            prompt,
            target,
            step_name="trend_extrapolation",
            lineage_prefix="coi_trend",
        )
        state.seeds.extend(seeds)
        return state


@register_operator("ml_conference_pattern_card_proposer")
class MLConferencePatternCardProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Match 15 top-venue ML ideation patterns to bottlenecks and draft protected-core IdeaCards (IdeaSpark)."""

    def __init__(self, top_k_patterns: int = 3) -> None:
        self.top_k_patterns = max(1, min(top_k_patterns, len(ML_IDEATION_PATTERNS)))

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        papers = state.knowledge.paper_pool.all_papers()
        pattern_catalog = "\n".join(
            f"- {p['pattern_id']}: {p['name']} — {p['bottleneck_signature']}"
            for p in ML_IDEATION_PATTERNS
        )

        match_prompt = (
            f"Topic: {state.topic}\n"
            f"Literature context:\n{_format_papers_brief(papers)}\n\n"
            f"Available 15 AI/CS conference innovation pattern cards:\n{pattern_catalog}\n\n"
            f"Diagnose the main bottleneck and select the top {self.top_k_patterns} pattern_id values."
        )
        sel = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": match_prompt}],
            _PatternSelectionOutput,
            role="cheap",
            state=state,
            step_name="ideaspark_pattern_match",
        )

        by_id = {p["pattern_id"]: p for p in ML_IDEATION_PATTERNS}
        chosen_ids = [pid for pid in sel.selected_pattern_ids if pid in by_id]
        for p in ML_IDEATION_PATTERNS:
            if len(chosen_ids) >= self.top_k_patterns:
                break
            if p["pattern_id"] not in chosen_ids:
                chosen_ids.append(p["pattern_id"])
        chosen_patterns = [by_id[pid] for pid in chosen_ids[: self.top_k_patterns]]

        card_pattern_map: dict[str, str] = dict(state.metadata.get("card_pattern_map", {}))

        async def _draft_for_pattern(pattern: dict[str, Any], idx: int) -> list[IdeaCard]:
            vs_note = (
                " Also assign a positive `prior_probability` across drafted cards."
                if state.use_verbalized_sampling
                else ""
            )
            prompt = (
                f"Topic: {state.topic}\n"
                f"Diagnosed bottleneck: {sel.diagnosed_bottleneck}\n"
                f"Selected Pattern Card [{pattern['pattern_id']}]: {pattern['name']}\n"
                f"Mechanism blueprint: {pattern['mechanism_blueprint']}\n"
                f"Known fatal flaws to preempt: {pattern['fatal_reviewer_flaws']}\n"
                f"Literature:\n{_format_papers_brief(papers, max_items=6)}\n\n"
                f"Draft 1-2 complete IdeaCards instantiating this pattern with a sharp `protected_novel_core`.{vs_note}"
            )
            out = await runtime.llm.agenerate_structured(
                [{"role": "user", "content": prompt}],
                _CardBatchOutput,
                role="default",
                state=state,
                step_name=f"ideaspark_draft_{idx}",
            )
            drafts = [d for d in out.cards if d.title.strip()]
            if not drafts:
                drafts = [
                    _CardDraftOutput(
                        title=f"{pattern['name']} for {state.topic}",
                        research_question=f"How can {pattern['name']} resolve bottlenecks in {state.topic}?",
                        motivation_and_gap=pattern["bottleneck_signature"],
                        core_method=pattern["mechanism_blueprint"],
                        experiment_outline="Controlled ablation study vs standard baselines.",
                        protected_novel_core=pattern["mechanism_blueprint"],
                    )
                ]

            if state.use_verbalized_sampling:
                norm_probs = self._normalize_probabilities([d.prior_probability for d in drafts])
            else:
                norm_probs = [None] * len(drafts)  # type: ignore[list-item]

            cards: list[IdeaCard] = []
            for d, prob in zip(drafts, norm_probs):
                cid = _uid("card_spark")
                core = (d.protected_novel_core or d.core_method).strip()
                scores: dict[str, float] = {}
                if state.use_verbalized_sampling and prob is not None:
                    scores["prior_probability"] = float(prob)
                cards.append(
                    IdeaCard(
                        card_id=cid,
                        title=d.title.strip(),
                        research_question=d.research_question.strip(),
                        motivation_and_gap=d.motivation_and_gap.strip(),
                        core_method=d.core_method.strip(),
                        experiment_outline=d.experiment_outline.strip(),
                        protected_novel_core=core,
                        inspiration_paper_ids=list(d.inspiration_paper_ids),
                        scores=scores,
                    )
                )
                card_pattern_map[cid] = pattern["pattern_id"]
            return cards

        nested = await asyncio.gather(
            *(_draft_for_pattern(pat, idx) for idx, pat in enumerate(chosen_patterns))
        )
        for cards in nested:
            state.cards.extend(cards)
        state.metadata["card_pattern_map"] = card_pattern_map
        return state


@register_operator("dual_path_brainstorm_proposer")
class DualPathBrainstormProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Dual-path proposer: lit-grounded gap deduction + paper-blind first-principles brainstorm (SciPIP)."""

    def __init__(self, num_per_path: int | None = None) -> None:
        self.num_per_path = num_per_path

    async def arun(self, state: IdeationState) -> IdeationState:
        per_path = self.num_per_path or max(state.num_ideas, 3)
        papers = state.knowledge.paper_pool.all_papers()
        neighborhood = state.metadata.get("entity_neighborhood", {})
        bridges = neighborhood.get("bridging_pairs", [])

        lit_prompt = (
            f"Topic: {state.topic}\n"
            f"Path A (Literature & Concept-Bridge Grounded):\n"
            f"Bridging concept pairs: {bridges}\n"
            f"Papers:\n{_format_papers_brief(papers)}\n\n"
            "Derive research idea seeds by resolving concrete limitations and bridging disconnected concepts."
        )
        blind_prompt = (
            f"Topic: {state.topic}\n"
            "Path B (Paper-Blind First-Principles Brainstorming):\n"
            "Without anchoring to existing incremental papers, reason from mathematical/systems first principles "
            "to invent bold alternative mechanisms."
        )

        path_a, path_b = await asyncio.gather(
            self._propose_seeds(
                state,
                lit_prompt,
                per_path,
                step_name="scipip_path_a_lit",
                lineage_prefix="scipip_lit",
                sample_seed=41,
            ),
            self._propose_seeds(
                state,
                blind_prompt,
                per_path,
                step_name="scipip_path_b_blind",
                lineage_prefix="scipip_blind",
                sample_seed=43,
            ),
        )
        # Interleave both paths so neither dominates order
        merged: list[IdeaSeed] = []
        for idx in range(max(len(path_a), len(path_b))):
            if idx < len(path_a):
                merged.append(path_a[idx])
            if idx < len(path_b):
                merged.append(path_b[idx])
        state.seeds.extend(merged)
        return state


@register_operator("problem_method_exp_proposer")
class ProblemMethodExpProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Structured Problem -> Method -> Experiment IdeaCard generator (ResearchAgent)."""

    def __init__(self, num_candidates: int | None = None) -> None:
        self.num_candidates = num_candidates

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        target = self.num_candidates or max(state.num_ideas + 1, 4)
        papers = state.knowledge.paper_pool.all_papers()
        neighborhood = state.metadata.get("entity_neighborhood", {})

        vs_note = (
            " Include positive `prior_probability` per card."
            if state.use_verbalized_sampling
            else ""
        )
        prompt = (
            f"Topic: {state.topic}\n"
            f"Entity neighborhood: {neighborhood}\n"
            f"Core literature:\n{_format_papers_brief(papers)}\n\n"
            f"Following the Problem -> Method -> Experiment pipeline, generate {target} complete IdeaCards "
            f"with an explicit `protected_novel_core`.{vs_note}"
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _CardBatchOutput,
            role="default",
            state=state,
            step_name="research_agent_pme",
        )
        drafts = [d for d in out.cards if d.title.strip()]
        if not drafts:
            drafts = [
                _CardDraftOutput(
                    title=f"Problem-Method-Exp Formulation for {state.topic}",
                    research_question=f"How to systematically address {state.topic}?",
                    motivation_and_gap=f"Prior approaches to {state.topic} lack unified rigor.",
                    core_method=f"Modular adaptive architecture tailored to {state.topic}.",
                    experiment_outline="Standard domain benchmark comparison with controlled ablations.",
                    protected_novel_core=f"Modular adaptive architecture tailored to {state.topic}.",
                )
            ]

        if state.use_verbalized_sampling:
            sampled, probs = self._sample_by_probability(
                drafts,
                [d.prior_probability for d in drafts],
                target,
            )
        else:
            sampled = drafts[:target]
            probs = []

        for idx, d in enumerate(sampled):
            scores: dict[str, float] = {}
            if state.use_verbalized_sampling and idx < len(probs):
                scores["prior_probability"] = float(probs[idx])
            state.cards.append(
                IdeaCard(
                    card_id=_uid("card_ra"),
                    title=d.title.strip(),
                    research_question=d.research_question.strip(),
                    motivation_and_gap=d.motivation_and_gap.strip(),
                    core_method=d.core_method.strip(),
                    experiment_outline=d.experiment_outline.strip(),
                    protected_novel_core=(d.protected_novel_core or d.core_method).strip(),
                    inspiration_paper_ids=list(d.inspiration_paper_ids),
                    scores=scores,
                )
            )
        return state


@register_operator("history_conditioned_proposer")
class HistoryConditionedProposer(ProposerOperator, VerbalizedSamplingMixin):
    """Generate new IdeaCards explicitly conditioned on existing & rejected idea archive (AI-Scientist-v2)."""

    def __init__(self, batch_size: int = 2) -> None:
        self.batch_size = max(1, batch_size)

    async def arun(self, state: IdeationState) -> IdeationState:
        runtime = state.get_runtime()
        papers = state.knowledge.paper_pool.all_papers()
        existing_summary = [f"- {c.title}: {c.protected_novel_core or c.core_method[:120]}" for c in state.cards]
        rejected = state.rejected_history[-10:]

        vs_note = (
            " Include positive `prior_probability` per card."
            if state.use_verbalized_sampling
            else ""
        )
        prompt = (
            f"Topic: {state.topic}\n"
            f"Literature:\n{_format_papers_brief(papers)}\n\n"
            f"Previously proposed ideas (DO NOT repeat):\n"
            + ("\n".join(existing_summary) if existing_summary else "(none)")
            + f"\nRejected / duplicate archive (AVOID):\n{rejected}\n\n"
            f"Propose {self.batch_size} genuinely distinct IdeaCards exploring uncovered regions.{vs_note}"
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _CardBatchOutput,
            role="default",
            state=state,
            step_name="history_conditioned_propose",
        )
        drafts = [d for d in out.cards if d.title.strip()]
        if not drafts:
            drafts = [
                _CardDraftOutput(
                    title=f"Archive-Conditioned Exploration on {state.topic}",
                    research_question=f"What unexplored mechanism improves {state.topic}?",
                    motivation_and_gap=f"Existing candidates leave a gap in {state.topic}.",
                    core_method=f"Distinct orthogonal formulation for {state.topic}.",
                    experiment_outline="Falsifiable pilot protocol against baseline.",
                    protected_novel_core=f"Distinct orthogonal formulation for {state.topic}.",
                )
            ]

        if state.use_verbalized_sampling:
            sampled, probs = self._sample_by_probability(
                drafts,
                [d.prior_probability for d in drafts],
                self.batch_size,
            )
        else:
            sampled = drafts[: self.batch_size]
            probs = []

        for idx, d in enumerate(sampled):
            scores: dict[str, float] = {}
            if state.use_verbalized_sampling and idx < len(probs):
                scores["prior_probability"] = float(probs[idx])
            state.cards.append(
                IdeaCard(
                    card_id=_uid("card_ais"),
                    title=d.title.strip(),
                    research_question=d.research_question.strip(),
                    motivation_and_gap=d.motivation_and_gap.strip(),
                    core_method=d.core_method.strip(),
                    experiment_outline=d.experiment_outline.strip(),
                    protected_novel_core=(d.protected_novel_core or d.core_method).strip(),
                    inspiration_paper_ids=list(d.inspiration_paper_ids),
                    scores=scores,
                )
            )
        return state
