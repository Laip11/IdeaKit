"""Unified async LLM gateway for local vLLM and Cloud OpenAI-Compatible APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar
from urllib.parse import urlparse

import httpx
import openai
from pydantic import BaseModel, ValidationError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from ideakit.backends.cache import SQLiteCache
from ideakit.core.config import EndpointConfig, RuntimeModelRouting
from ideakit.core.state import BudgetExceededError, IdeationState, ReasoningTraceEntry

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
RoleName = Literal["default", "cheap", "critic"]

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)
_TRANSIENT_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


class LLMResponse(BaseModel):
    """Normalized LLM completion output with separated reasoning trace and token usage."""

    content: str
    raw_content: str
    reasoning_text: str = ""
    model: str
    role: str = "default"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    cached: bool = False


def extract_reasoning_and_clean(
    text: str,
    reasoning_content: str | None = None,
) -> tuple[str, str]:
    """Extract `<think>...</think>` and `reasoning_content`, returning `(clean_text, reasoning_text)`."""
    reasoning_parts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        reasoning_parts.append(reasoning_content.strip())

    think_blocks = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(text) if m.group(1).strip()]
    cleaned = _THINK_BLOCK_RE.sub("", text)

    # Handle prefilled `<think>` templates where the model starts directly inside reasoning
    # and only emits the closing `</think>` tag.
    if "</think>" in cleaned.lower():
        split_match = re.search(r"</think>", cleaned, re.IGNORECASE)
        if split_match is not None:
            prefix = cleaned[: split_match.start()].strip()
            suffix = cleaned[split_match.end() :]
            if prefix:
                think_blocks.append(prefix)
            cleaned = suffix

    # Handle truncated unclosed `<think>` blocks where generation hit max_tokens before `</think>`.
    if "<think>" in cleaned.lower():
        open_match = re.search(r"<think>", cleaned, re.IGNORECASE)
        if open_match is not None:
            prefix = cleaned[: open_match.start()].strip()
            suffix = cleaned[open_match.end() :].strip()
            if suffix:
                think_blocks.append(suffix)
            cleaned = prefix

    for block in think_blocks:
        if block not in reasoning_parts:
            reasoning_parts.append(block)

    return cleaned.strip(), "\n\n".join(reasoning_parts).strip()


def extract_json_text(text: str) -> str:
    """Strip reasoning tags and Markdown fences, returning the best candidate JSON substring."""
    cleaned, _ = extract_reasoning_and_clean(text)
    if not cleaned:
        return ""

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match is not None:
        fenced = fence_match.group(1).strip()
        if fenced:
            cleaned = fenced
    else:
        open_fence = re.search(r"```(?:json|JSON)?\s*\n?", cleaned)
        if open_fence is not None:
            cleaned = cleaned[open_fence.end() :].strip()

    start = -1
    for i, ch in enumerate(cleaned):
        if ch in "{[":
            start = i
            break
    if start == -1:
        return cleaned.strip()

    in_string = False
    escaped = False
    depth = 0
    open_ch = cleaned[start]
    close_ch = "}" if open_ch == "{" else "]"

    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return cleaned[start : i + 1].strip()

    # Truncated JSON: return from first opening delimiter so repair_json_string can close it.
    return cleaned[start:].strip()


def repair_json_string(raw: str) -> str:
    """Deterministically repair common LLM JSON defects (comments, trailing commas, unclosed brackets)."""
    s = raw.lstrip("\ufeff").strip()
    if not s:
        return s

    out: list[str] = []
    stack: list[str] = []
    in_string = False
    escaped = False
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]
        if in_string:
            if escaped:
                if ch in '"\\/bfnrt':
                    out.append(ch)
                elif ch == "u":
                    hex_tail = s[i + 1 : i + 5]
                    if len(hex_tail) == 4 and all(c in "0123456789abcdefABCDEF" for c in hex_tail):
                        out.append(ch)
                    else:
                        out.append("\\u")
                else:
                    out.append("\\" + ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
            i += 1
            continue

        # Strip // line comments outside strings
        if ch == "/" and i + 1 < n and s[i + 1] == "/":
            nl = s.find("\n", i + 2)
            if nl == -1:
                break
            i = nl
            continue

        # Strip /* ... */ block comments outside strings
        if ch == "/" and i + 1 < n and s[i + 1] == "*":
            end_comment = s.find("*/", i + 2)
            if end_comment == -1:
                break
            i = end_comment + 2
            continue

        if ch == '"':
            out.append(ch)
            in_string = True
            i += 1
            continue

        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
            out.append(ch)
            i += 1
            continue

        if ch in "}]":
            # Drop trailing commas immediately before a closing delimiter
            j = len(out) - 1
            while j >= 0 and out[j] in " \t\r\n":
                j -= 1
            if j >= 0 and out[j] == ",":
                out.pop(j)
            if stack and stack[-1] == ch:
                stack.pop()
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    if in_string:
        if escaped:
            out.append("\\")
        out.append('"')

    # Strip trailing comma before auto-closing remaining brackets, and drop dangling object keys/colons.
    def _strip_trailing_comma(buf: list[str]) -> None:
        idx = len(buf) - 1
        while idx >= 0 and buf[idx] in " \t\r\n":
            idx -= 1
        if idx >= 0 and buf[idx] == ",":
            del buf[idx:]

    _strip_trailing_comma(out)

    if stack and stack[-1] == "}":
        tail = "".join(out)
        # Case 1: truncated right after a colon in an object entry (`{"a": 1, "b":`)
        dangling_colon = re.search(r'(?:,|(?<=\{))\s*"(?:[^"\\]|\\.)*"\s*:\s*$', tail)
        if dangling_colon is not None:
            out = list(tail[: dangling_colon.start()])
            if out and out[-1] not in "{":
                pass
        else:
            # Case 2: truncated after a key string inside an object without `:` (`{"a": 1, "b"`)
            dangling_key = re.search(r'(?:,|(?<=\{))\s*"(?:[^"\\]|\\.)*"\s*$', tail)
            if dangling_key is not None:
                out = list(tail[: dangling_key.start()])
        _strip_trailing_comma(out)

    while stack:
        out.append(stack.pop())

    return "".join(out)


def parse_and_validate_json(text: str, response_model: type[T]) -> T:
    """Parse an LLM string into a Pydantic model, applying extraction and deterministic JSON repair."""
    try:
        return response_model.model_validate_json(text)
    except (ValidationError, ValueError):
        pass

    candidate = extract_json_text(text)
    try:
        return response_model.model_validate_json(candidate)
    except (ValidationError, ValueError):
        pass

    repaired = repair_json_string(candidate)
    parsed = json.loads(repaired)
    return response_model.model_validate(parsed)


def _is_retryable_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, BudgetExceededError):
        return False
    if isinstance(
        exc,
        (
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
            openai.InternalServerError,
            httpx.TimeoutException,
            httpx.ConnectError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in _TRANSIENT_STATUS_CODES
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_STATUS_CODES
    return False


def _is_structured_fallback_error(exc: BaseException) -> bool:
    if isinstance(exc, BudgetExceededError):
        return False
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (400, 404, 415, 422, 501)
    return isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError, TypeError, ValueError))


def _is_local_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "0.0.0.0", "::1"}


def _build_async_openai_client(
    endpoint: EndpointConfig,
    timeout: float,
) -> tuple[openai.AsyncOpenAI, httpx.AsyncClient | None]:
    http_client: httpx.AsyncClient | None = None
    if _is_local_base_url(endpoint.base_url):
        http_client = httpx.AsyncClient(timeout=timeout, trust_env=False)
    try:
        client = openai.AsyncOpenAI(
            api_key=endpoint.resolved_api_key(),
            base_url=endpoint.base_url,
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )
        return client, http_client
    except ImportError:
        if http_client is not None:
            raise
        http_client = httpx.AsyncClient(timeout=timeout, trust_env=False)
        client = openai.AsyncOpenAI(
            api_key=endpoint.resolved_api_key(),
            base_url=endpoint.base_url,
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )
        return client, http_client


class AsyncLLMGateway:
    """Unified async LLM client supporting role routing, `<think>` extraction, caching, and repair."""

    def __init__(
        self,
        routing: RuntimeModelRouting | None = None,
        *,
        cache: SQLiteCache | None = None,
        clients: dict[str, Any] | None = None,
        client_factory: Callable[[EndpointConfig], Any] | None = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        retry_min_wait: float = 0.5,
        retry_max_wait: float = 16.0,
    ) -> None:
        self.routing = routing or RuntimeModelRouting()
        self.cache = cache
        self._injected_clients = dict(clients) if clients is not None else {}
        self._client_factory = client_factory
        self._owned_clients: dict[tuple[str, str | None, str], Any] = {}
        self._owned_http_clients: list[httpx.AsyncClient] = []
        self._semaphores: dict[tuple[str, str | None, str, int], asyncio.Semaphore] = {}
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_min_wait = retry_min_wait
        self.retry_max_wait = retry_max_wait

    def _get_endpoint(self, role: RoleName) -> EndpointConfig:
        return self.routing.get_llm(role)

    def _get_semaphore(self, role: RoleName, endpoint: EndpointConfig) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        key = (role, endpoint.base_url, endpoint.model, id(loop))
        sem = self._semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(endpoint.max_concurrency)
            self._semaphores[key] = sem
        return sem

    def _get_client(self, role: RoleName, endpoint: EndpointConfig) -> Any:
        if role in self._injected_clients:
            return self._injected_clients[role]
        cache_key = (role, endpoint.base_url, endpoint.model)
        client = self._owned_clients.get(cache_key)
        if client is None:
            if self._client_factory is not None:
                client = self._client_factory(endpoint)
            else:
                effective_timeout = max(self.timeout, float(getattr(endpoint, "request_timeout", self.timeout)))
                client, owned_hc = _build_async_openai_client(endpoint, effective_timeout)
                if owned_hc is not None:
                    self._owned_http_clients.append(owned_hc)
            self._owned_clients[cache_key] = client
        return client

    @staticmethod
    def _check_budget_before_call(state: IdeationState | None) -> None:
        if state is None:
            return
        budget = state.config.budget
        if state.ledger.llm_calls >= budget.max_llm_calls:
            raise BudgetExceededError(
                f"Reached max_llm_calls budget ({state.ledger.llm_calls} >= {budget.max_llm_calls})."
            )
        if state.ledger.total_tokens >= budget.max_total_tokens:
            raise BudgetExceededError(
                f"Reached max_total_tokens budget ({state.ledger.total_tokens} >= {budget.max_total_tokens})."
            )

    @staticmethod
    def _extract_usage_and_reasoning(response: Any) -> tuple[str, str | None, int, int, str]:
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ValueError("LLM response contained no choices.")
        choice = choices[0]
        finish_reason = str(getattr(choice, "finish_reason", "") or "")
        message = choice.message
        raw_content = getattr(message, "content", None) or ""
        reasoning_content = getattr(message, "reasoning_content", None)
        if not reasoning_content:
            model_extra = getattr(message, "model_extra", None)
            if isinstance(model_extra, dict):
                reasoning_content = model_extra.get("reasoning_content") or model_extra.get("reasoning")
        if not reasoning_content:
            reasoning_content = getattr(message, "reasoning", None)

        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return (
            str(raw_content),
            (str(reasoning_content) if reasoning_content else None),
            prompt_tokens,
            completion_tokens,
            finish_reason,
        )

    async def agenerate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        role: RoleName = "default",
        state: IdeationState | None = None,
        step_name: str = "llm_call",
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        use_cache: bool | None = None,
    ) -> LLMResponse:
        """Execute an async chat completion with routing, concurrency control, caching, and trace capture."""
        endpoint = self._get_endpoint(role)
        effective_temp = endpoint.temperature if temperature is None else float(temperature)
        effective_max_tokens = endpoint.max_tokens if max_tokens is None else int(max_tokens)
        msg_list = [dict(m) for m in messages]

        cache_allowed = (
            self.cache is not None
            and self.cache.is_available
            and (use_cache is True or (use_cache is None and effective_temp == 0.0))
        )
        cache_params = {
            "model": endpoint.model,
            "base_url": endpoint.base_url,
            "messages": msg_list,
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
            "response_format": response_format,
            "extra_body": extra_body,
        }
        if cache_allowed and self.cache is not None:
            cached_payload = self.cache.get("llm_cache", cache_params)
            if isinstance(cached_payload, dict) and "content" in cached_payload:
                cached_resp = LLMResponse.model_validate({**cached_payload, "cached": True})
                if endpoint.extract_reasoning_trace and cached_resp.reasoning_text and state is not None:
                    state.reasoning_traces.append(
                        ReasoningTraceEntry(
                            step_name=step_name,
                            model=endpoint.model,
                            reasoning_text=cached_resp.reasoning_text,
                            prompt_tokens=0,
                            completion_tokens=0,
                        )
                    )
                return cached_resp

        self._check_budget_before_call(state)
        client = self._get_client(role, endpoint)
        semaphore = self._get_semaphore(role, endpoint)

        request_kwargs: dict[str, Any] = {
            "model": endpoint.model,
            "messages": msg_list,
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
        }
        if response_format is not None:
            request_kwargs["response_format"] = response_format
        if extra_body is not None:
            request_kwargs["extra_body"] = extra_body

        async def _call_once() -> Any:
            async with semaphore:
                return await client.chat.completions.create(**request_kwargs)

        raw_response: Any = None
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=self.retry_min_wait, max=self.retry_max_wait),
            retry=retry_if_exception(_is_retryable_llm_error),
            reraise=True,
        ):
            with attempt:
                raw_response = await _call_once()

        raw_content, reasoning_content, prompt_tokens, completion_tokens, finish_reason = (
            self._extract_usage_and_reasoning(raw_response)
        )

        if endpoint.extract_reasoning_trace:
            clean_content, reasoning_text = extract_reasoning_and_clean(raw_content, reasoning_content)
        else:
            clean_content = raw_content.strip()
            reasoning_text = ""

        if state is not None:
            if endpoint.extract_reasoning_trace and reasoning_text:
                state.reasoning_traces.append(
                    ReasoningTraceEntry(
                        step_name=step_name,
                        model=endpoint.model,
                        reasoning_text=reasoning_text,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                )
            state.ledger.record_llm_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                max_calls=state.config.budget.max_llm_calls,
                max_tokens=state.config.budget.max_total_tokens,
            )
            state.emit_progress(step_name)

        result = LLMResponse(
            content=clean_content,
            raw_content=raw_content,
            reasoning_text=reasoning_text,
            model=endpoint.model,
            role=role,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            cached=False,
        )

        if cache_allowed and self.cache is not None:
            self.cache.set("llm_cache", cache_params, result.model_dump())

        return result

    async def agenerate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        role: RoleName = "default",
        state: IdeationState | None = None,
        step_name: str = "llm_call",
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool | None = None,
    ) -> str:
        """Convenience helper returning only the cleaned response text."""
        resp = await self.agenerate(
            messages,
            role=role,
            state=state,
            step_name=step_name,
            temperature=temperature,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
        return resp.content

    @staticmethod
    def _resolve_structured_strategy(
        endpoint: EndpointConfig,
    ) -> Literal["json_schema", "vllm_guided_json", "prompt_and_repair"]:
        if endpoint.structured_mode == "auto":
            if endpoint.extract_reasoning_trace:
                return "prompt_and_repair"
            return "vllm_guided_json" if endpoint.provider == "vllm" else "json_schema"
        return endpoint.structured_mode

    @staticmethod
    def _inject_schema_prompt(
        messages: Sequence[dict[str, str]],
        response_model: type[BaseModel],
    ) -> list[dict[str, str]]:
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        instruction = (
            "Return a single valid JSON object conforming strictly to the following JSON Schema. "
            "Do not add explanatory prose outside the JSON object.\n"
            f"JSON Schema:\n```json\n{schema_json}\n```"
        )
        updated = [dict(m) for m in messages]
        if updated and updated[-1].get("role") == "user":
            updated[-1]["content"] = f"{updated[-1]['content']}\n\n{instruction}"
        else:
            updated.append({"role": "user", "content": instruction})
        return updated

    async def agenerate_structured(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[T],
        *,
        role: RoleName = "default",
        state: IdeationState | None = None,
        step_name: str = "structured_llm_call",
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool | None = None,
        max_repair_retries: int = 2,
    ) -> T:
        """Generate and validate a Pydantic model with adaptive decoding and self-healing repair."""
        endpoint = self._get_endpoint(role)
        strategy = self._resolve_structured_strategy(endpoint)
        schema = response_model.model_json_schema()

        active_messages = list(messages)
        response_format: dict[str, Any] | None = None
        extra_body: dict[str, Any] | None = None

        if strategy == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": schema,
                    "strict": False,
                },
            }
        elif strategy == "vllm_guided_json":
            extra_body = {"guided_json": schema}
        else:
            active_messages = self._inject_schema_prompt(active_messages, response_model)

        try:
            resp = await self.agenerate(
                active_messages,
                role=role,
                state=state,
                step_name=step_name,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                extra_body=extra_body,
                use_cache=use_cache,
            )
        except Exception as exc:
            if strategy in ("json_schema", "vllm_guided_json") and _is_structured_fallback_error(exc):
                logger.warning(
                    "Structured strategy '%s' rejected by endpoint (%s); falling back to prompt_and_repair.",
                    strategy,
                    exc,
                )
                active_messages = self._inject_schema_prompt(messages, response_model)
                response_format = None
                extra_body = None
                resp = await self.agenerate(
                    active_messages,
                    role=role,
                    state=state,
                    step_name=f"{step_name}_fallback",
                    temperature=temperature,
                    max_tokens=max_tokens,
                    use_cache=use_cache,
                )
            else:
                raise

        last_error: Exception | None = None
        current_text = resp.content
        last_finish_reason = resp.finish_reason
        repair_history = list(active_messages)

        for attempt in range(max_repair_retries + 1):
            try:
                return parse_and_validate_json(current_text, response_model)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                if attempt >= max_repair_retries:
                    break
                repair_history.append({"role": "assistant", "content": current_text or "(truncated/empty)"})
                repair_history.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output failed JSON/Pydantic validation with the following error:\n"
                            f"{exc}\n\n"
                            "Please fix the JSON so it strictly satisfies the schema and return ONLY the valid JSON object."
                        ),
                    }
                )
                repair_extra_body: dict[str, Any] | None = None
                if (
                    endpoint.provider == "vllm"
                    and attempt == max_repair_retries - 1
                    and (last_finish_reason == "length" or not current_text.strip())
                ):
                    repair_extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

                repair_resp = await self.agenerate(
                    repair_history,
                    role=role,
                    state=state,
                    step_name=f"{step_name}_repair_{attempt + 1}",
                    temperature=0.0 if temperature is None else temperature,
                    max_tokens=max_tokens,
                    extra_body=repair_extra_body,
                    use_cache=False,
                )
                current_text = repair_resp.content
                last_finish_reason = repair_resp.finish_reason

        assert last_error is not None
        raise last_error

    async def aclose(self) -> None:
        """Close all internally created OpenAI async clients and owned httpx clients."""
        for client in self._owned_clients.values():
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
        self._owned_clients.clear()
        for hc in self._owned_http_clients:
            await hc.aclose()
        self._owned_http_clients.clear()
