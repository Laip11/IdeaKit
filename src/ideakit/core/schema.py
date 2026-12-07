"""Three-tier progressive proposal schemas and academic paper records."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ideakit.core.coercion import (
    as_clean_str,
    coerce_compute_tier,
    coerce_optional_float,
    coerce_score_dict,
    coerce_str_list,
)


class AuthorProfile(BaseModel):
    """Lightweight scholar representation mined dynamically from OpenAlex / Semantic Scholar."""

    author_id: str = ""
    name: str
    affiliation: str = ""
    research_topics: list[str] = Field(default_factory=list)
    representative_titles: list[str] = Field(default_factory=list)


class PaperRecord(BaseModel):
    """Unified literature metadata & structured content across OpenAlex, S2, and arXiv."""

    paper_id: str
    title: str
    abstract: str = ""
    year: int | None = None
    published_date: str | None = None
    venue: str = ""
    url: str = ""
    doi: str = ""
    arxiv_id: str = ""
    authors: list[AuthorProfile] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    referenced_ids: list[str] = Field(default_factory=list)
    citation_count: int | None = Field(
        default=None,
        description="Automatically masked to None when cutoff_date temporal firewall is active.",
    )
    section_excerpts: dict[str, str] = Field(
        default_factory=dict,
        description="Optional intro / method / limitation excerpts parsed from arXiv HTML / Ar5iv.",
    )


class EmpiricalObservation(BaseModel):
    """Optional empirical observation / failure log case for data-synergistic methods (e.g. HypoRefine)."""

    obs_id: str
    input_context: str
    observed_behavior: str
    metric_or_error: str = ""


class IdeaSeed(BaseModel):
    """Tier 1 (~150 tokens): Lightweight exploration seed for high-throughput divergent sampling & tree nodes."""

    seed_id: str
    title: str
    bottleneck: str = Field(..., description="Specific limitation or gap identified in prior work / data.")
    core_insight: str = Field(..., description="Key novel mechanism or conceptual leap in 1-3 sentences.")
    inspiration_paper_ids: list[str] = Field(default_factory=list)
    prior_probability: float | None = Field(
        default=None,
        description="Optional verbalized probability assigned during Verbalized Sampling.",
    )
    lineage_id: str = ""

    @field_validator("inspiration_paper_ids", mode="before")
    @classmethod
    def _coerce_seed_papers(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("prior_probability", mode="before")
    @classmethod
    def _coerce_seed_prob(cls, value: Any) -> float | None:
        return coerce_optional_float(value, low=0.0)


class IdeaCard(BaseModel):
    """Tier 2: Canonical 5-field anonymous card for iterative refinement and style-debiased evaluation."""

    card_id: str
    seed_id: str = ""
    title: str
    research_question: str
    motivation_and_gap: str
    core_method: str
    experiment_outline: str
    protected_novel_core: str = Field(
        default="",
        description="Invariant novel mechanism protected against homogenization during multi-agent refinement.",
    )
    inspiration_paper_ids: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    critique_history: list[str] = Field(default_factory=list)

    @field_validator("inspiration_paper_ids", "critique_history", mode="before")
    @classmethod
    def _coerce_card_lists(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("scores", mode="before")
    @classmethod
    def _coerce_card_scores(cls, value: Any) -> dict[str, float]:
        return coerce_score_dict(value)


class CSResearchProposal(BaseModel):
    """Tier 3: Complete executable AI/CS top-venue research blueprint delivered to the user."""

    proposal_id: str
    card_id: str = ""
    title: str
    research_question: str
    sota_bottleneck_analysis: str
    formal_method_design: str = Field(
        ...,
        description="Concrete algorithmic architecture, module interfaces, and mathematical formulation.",
    )
    datasets_and_metrics: list[str] = Field(default_factory=list)
    strong_baselines: list[str] = Field(default_factory=list)
    ablation_matrix: list[str] = Field(default_factory=list)
    mvp_pilot_experiment: str = Field(
        ...,
        description="Fast low-cost falsifiable pilot experiment to validate core assumption before full run.",
    )
    compute_tier: Literal[
        "consumer_1x24g",
        "lab_2_4x48g",
        "academic_4_8x80g",
        "cluster_multi_node",
    ] = "academic_4_8x80g"
    risk_factors_and_limitations: list[str] = Field(default_factory=list)
    grounding_paper_ids: list[str] = Field(default_factory=list)
    final_rank_score: float | None = None
    evaluation_report: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title", "research_question", "sota_bottleneck_analysis", "formal_method_design", "mvp_pilot_experiment", mode="before")
    @classmethod
    def _coerce_prop_strs(cls, value: Any) -> str:
        return as_clean_str(value)

    @field_validator("compute_tier", mode="before")
    @classmethod
    def _coerce_prop_tier(cls, value: Any) -> str:
        return coerce_compute_tier(value)

    @field_validator(
        "datasets_and_metrics",
        "strong_baselines",
        "ablation_matrix",
        "risk_factors_and_limitations",
        "grounding_paper_ids",
        mode="before",
    )
    @classmethod
    def _coerce_prop_lists(cls, value: Any) -> list[str]:
        return coerce_str_list(value)

    @field_validator("final_rank_score", mode="before")
    @classmethod
    def _coerce_prop_rank_score(cls, value: Any) -> float | None:
        return coerce_optional_float(value)


class IdeationResult(BaseModel):
    """Standardized return object of ideakit.generate() / agenerate()."""

    method: str
    topic: str
    proposals: list[CSResearchProposal] = Field(default_factory=list)
    cards: list[IdeaCard] = Field(default_factory=list)
    seeds: list[IdeaSeed] = Field(default_factory=list)
    budget_summary: dict[str, Any] = Field(default_factory=dict)
    reasoning_trace_count: int = 0
    reasoning_traces: list[Any] = Field(default_factory=list)
    run_metadata: dict[str, Any] = Field(default_factory=dict)
