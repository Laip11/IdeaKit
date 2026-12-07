"""Shared runtime blackboard (IdeationState), reasoning trace archive, and budget ledger."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, PrivateAttr

from ideakit.core.config import IdeaKitConfig
from ideakit.core.knowledge import KnowledgeWorkspace
from ideakit.core.schema import CSResearchProposal, IdeaCard, IdeaSeed, IdeationResult

if TYPE_CHECKING:
    from ideakit.backends.cache import SQLiteCache
    from ideakit.backends.embeddings import UnifiedEmbeddingClient
    from ideakit.backends.literature import UnifiedLiteratureClient
    from ideakit.backends.llm import AsyncLLMGateway

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[str, "IdeationState"], Any]


@dataclass
class RuntimeResources:
    """Shared async runtime resources bound to IdeationState without blocking deep copies."""

    cache: SQLiteCache
    llm: AsyncLLMGateway
    embeddings: UnifiedEmbeddingClient
    literature: UnifiedLiteratureClient

    @classmethod
    def from_config(cls, config: IdeaKitConfig) -> RuntimeResources:
        from ideakit.backends.cache import SQLiteCache
        from ideakit.backends.embeddings import UnifiedEmbeddingClient
        from ideakit.backends.literature import UnifiedLiteratureClient
        from ideakit.backends.llm import AsyncLLMGateway

        cache = SQLiteCache(config.literature.cache_db_path)
        return cls(
            cache=cache,
            llm=AsyncLLMGateway(routing=config.routing, cache=cache),
            embeddings=UnifiedEmbeddingClient(endpoint=config.routing.embedding, cache=cache),
            literature=UnifiedLiteratureClient(config=config.literature, cache=cache),
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> RuntimeResources:
        return self

    async def aclose(self) -> None:
        await self.llm.aclose()
        await self.embeddings.aclose()
        await self.literature.aclose()
        self.cache.close()


class ReasoningTraceEntry(BaseModel):
    """Archived <think>...</think> or reasoning_content trace produced by reasoning-enhanced LLMs."""

    step_name: str
    model: str
    reasoning_text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BudgetExceededError(RuntimeError):
    """Raised when an ideation run exceeds configured LLM call or token limits."""


class BudgetLedger(BaseModel):
    """Tracks exact LLM calls and token usage for compute-fair comparisons."""

    llm_calls: int = 0
    embedding_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def record_llm_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        max_calls: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.llm_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        if max_calls is not None and self.llm_calls > max_calls:
            raise BudgetExceededError(f"Exceeded max_llm_calls budget ({self.llm_calls} > {max_calls}).")
        if max_tokens is not None and self.total_tokens > max_tokens:
            raise BudgetExceededError(f"Exceeded max_total_tokens budget ({self.total_tokens} > {max_tokens}).")


class IdeationState(BaseModel):
    """Unified mutable blackboard passed across all atomic operators and execution engines."""

    topic: str
    num_ideas: int = 4
    use_verbalized_sampling: bool = False
    config: IdeaKitConfig = Field(default_factory=IdeaKitConfig)
    knowledge: KnowledgeWorkspace = Field(default_factory=KnowledgeWorkspace)

    # Progressive 3-tier candidate pools
    seeds: list[IdeaSeed] = Field(default_factory=list)
    cards: list[IdeaCard] = Field(default_factory=list)
    proposals: list[CSResearchProposal] = Field(default_factory=list)

    # Persistent lineage / failed-hypothesis memory & execution scratchpad
    rejected_history: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Observability & compute fairness
    ledger: BudgetLedger = Field(default_factory=BudgetLedger)
    reasoning_traces: list[ReasoningTraceEntry] = Field(default_factory=list)

    # Non-serialized shared runtime handle (preserved across deep copies)
    _runtime: RuntimeResources | None = PrivateAttr(default=None)
    _on_step: ProgressCallback | None = PrivateAttr(default=None)

    def bind_runtime(self, runtime: RuntimeResources) -> IdeationState:
        self._runtime = runtime
        return self

    def bind_progress_callback(self, callback: ProgressCallback | None) -> IdeationState:
        self._on_step = callback
        return self

    def emit_progress(self, step_name: str) -> None:
        if self._on_step is None:
            return
        try:
            res = self._on_step(step_name, self)
            if inspect.iscoroutine(res):
                res.close()
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            logger.debug("Progress callback ignored error on step '%s': %s", step_name, exc)

    def has_runtime(self) -> bool:
        return self._runtime is not None

    def get_runtime(self) -> RuntimeResources:
        if self._runtime is None:
            self._runtime = RuntimeResources.from_config(self.config)
        return self._runtime

    def to_result(self, method_name: str, *, include_traces: bool = False) -> IdeationResult:
        return IdeationResult(
            method=method_name,
            topic=self.topic,
            proposals=self.proposals[: self.num_ideas],
            cards=self.cards,
            seeds=self.seeds,
            budget_summary=self.ledger.model_dump(),
            reasoning_trace_count=len(self.reasoning_traces),
            reasoning_traces=[t.model_dump() for t in self.reasoning_traces] if include_traces else [],
            run_metadata=dict(self.metadata) if include_traces else {},
        )
