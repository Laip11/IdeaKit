"""Unified configuration contracts for Cloud APIs and local vLLM deployments."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

_ENV_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def resolve_env_placeholder(value: str) -> str:
    """Resolve '${ENV_VAR}' placeholders from environment variables when present."""
    match = _ENV_PATTERN.match(value.strip())
    if not match:
        return value
    return os.environ.get(match.group(1), "")


class EndpointConfig(BaseModel):
    """Unified LLM or Embedding endpoint configuration (first-class local vLLM + Cloud API)."""

    provider: Literal["vllm", "openai_compatible", "cloud", "local_ngram"] = Field(
        default="vllm",
        description="Endpoint provider type.",
    )
    model: str = Field(..., description="Model identifier, e.g. 'Qwen/Qwen3-32B' or 'deepseek-chat'.")
    base_url: str | None = Field(
        default="http://127.0.0.1:8000/v1",
        description="Base URL for OpenAI-compatible / vLLM server.",
    )
    api_key: str = Field(
        default="EMPTY",
        description="API key or '${ENV_VAR}' placeholder ('EMPTY' for local vLLM).",
    )
    max_concurrency: int = Field(default=32, ge=1, description="Async semaphore concurrency limit.")
    request_timeout: float = Field(default=300.0, ge=1.0, description="Per-request HTTP/API timeout in seconds.")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=64)
    structured_mode: Literal["auto", "json_schema", "vllm_guided_json", "prompt_and_repair"] = Field(
        default="auto",
        description=(
            "'auto' preserves <think> reasoning traces via prompt+repair when reasoning extraction is active, "
            "and uses native json_schema / guided decoding otherwise."
        ),
    )
    extract_reasoning_trace: bool = Field(
        default=True,
        description="Extract reasoning_content and <think>...</think> blocks into trajectory logs.",
    )

    def resolved_api_key(self) -> str:
        resolved = resolve_env_placeholder(self.api_key)
        return resolved or self.api_key


class RuntimeModelRouting(BaseModel):
    """Role-level model routing supporting single-model or hybrid cloud-edge orchestration."""

    default_llm: EndpointConfig = Field(
        default_factory=lambda: EndpointConfig(
            provider="vllm",
            model="Qwen/Qwen3-32B",
            base_url="http://127.0.0.1:8000/v1",
        )
    )
    cheap_llm: EndpointConfig | None = Field(
        default=None,
        description="Optional lightweight LLM for query rewriting & coarse screening; falls back to default_llm.",
    )
    critic_llm: EndpointConfig | None = Field(
        default=None,
        description="Optional high-reasoning LLM for critique, falsification & tournament judging; falls back to default_llm.",
    )
    embedding: EndpointConfig = Field(
        default_factory=lambda: EndpointConfig(
            provider="vllm",
            model="BAAI/bge-m3",
            base_url="http://127.0.0.1:8001/v1",
            max_concurrency=64,
        )
    )

    def get_llm(self, role: Literal["default", "cheap", "critic"] = "default") -> EndpointConfig:
        if role == "cheap" and self.cheap_llm is not None:
            return self.cheap_llm
        if role == "critic" and self.critic_llm is not None:
            return self.critic_llm
        return self.default_llm


class LiteratureConfig(BaseModel):
    """Configuration for zero-heavy-infra academic retrieval and strict temporal alignment."""

    sources: list[Literal["openalex", "semantic_scholar", "arxiv", "github"]] = Field(
        default_factory=lambda: ["openalex", "semantic_scholar", "arxiv"]
    )
    openalex_mailto: str = ""
    semantic_scholar_api_key_env: str = "S2_API_KEY"
    github_token_env: str = "GITHUB_TOKEN"
    cutoff_date: str | None = Field(
        default=None,
        description="Optional ISO date 'YYYY-MM-DD' enforcing strict temporal firewall for backtesting.",
    )
    cache_db_path: str = ".ideakit_cache/ideakit_cache.sqlite3"


class BudgetConfig(BaseModel):
    """Compute budget caps ensuring fair compute-matched comparisons across methods."""

    preset: Literal["fast", "standard", "thorough"] = "standard"
    max_llm_calls: int = Field(default=80, ge=1)
    max_total_tokens: int = Field(default=250_000, ge=1000)


class IdeaKitConfig(BaseModel):
    """Top-level toolkit configuration loadable from YAML."""

    routing: RuntimeModelRouting = Field(default_factory=RuntimeModelRouting)
    literature: LiteratureConfig = Field(default_factory=LiteratureConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> IdeaKitConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
