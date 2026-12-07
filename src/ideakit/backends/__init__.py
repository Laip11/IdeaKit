"""Backends for LLM gateways, embeddings, SQLite caching, and academic literature retrieval."""

from __future__ import annotations

from ideakit.backends.cache import VALID_TABLES, CacheTable, SQLiteCache
from ideakit.backends.embeddings import (
    UnifiedEmbeddingClient,
    cluster_and_select_representatives,
    compute_vendi_score,
    compute_yield_mis,
    cosine_similarity_matrix,
    greedy_cosine_deduplicate,
    l2_normalize,
)
from ideakit.backends.literature import (
    GitHubRepoSummary,
    UnifiedLiteratureClient,
    apply_temporal_firewall,
    deduplicate_and_merge_papers,
    is_within_cutoff,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
    parse_ar5iv_sections,
    reconstruct_openalex_abstract,
)
from ideakit.backends.llm import (
    AsyncLLMGateway,
    LLMResponse,
    RoleName,
    extract_json_text,
    extract_reasoning_and_clean,
    parse_and_validate_json,
    repair_json_string,
)

__all__ = [
    "VALID_TABLES",
    "AsyncLLMGateway",
    "CacheTable",
    "GitHubRepoSummary",
    "LLMResponse",
    "RoleName",
    "SQLiteCache",
    "UnifiedEmbeddingClient",
    "UnifiedLiteratureClient",
    "apply_temporal_firewall",
    "cluster_and_select_representatives",
    "compute_vendi_score",
    "compute_yield_mis",
    "cosine_similarity_matrix",
    "deduplicate_and_merge_papers",
    "extract_json_text",
    "extract_reasoning_and_clean",
    "greedy_cosine_deduplicate",
    "is_within_cutoff",
    "l2_normalize",
    "normalize_arxiv_id",
    "normalize_doi",
    "normalize_title",
    "parse_and_validate_json",
    "parse_ar5iv_sections",
    "reconstruct_openalex_abstract",
    "repair_json_string",
]
