"""Offline unit tests for Milestone 1 backends, geometry, temporal firewall, knowledge, and CLI."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import openai
import pytest
from pydantic import BaseModel, Field
from typer.testing import CliRunner

from ideakit.backends import (
    AsyncLLMGateway,
    SQLiteCache,
    UnifiedEmbeddingClient,
    UnifiedLiteratureClient,
    cluster_and_select_representatives,
    compute_vendi_score,
    compute_yield_mis,
    cosine_similarity_matrix,
    extract_reasoning_and_clean,
    greedy_cosine_deduplicate,
    reconstruct_openalex_abstract,
    repair_json_string,
)
from ideakit.cli import app, check_configured_endpoints
from ideakit.core.config import (
    BudgetConfig,
    EndpointConfig,
    IdeaKitConfig,
    LiteratureConfig,
    RuntimeModelRouting,
)
from ideakit.core.knowledge import (
    CitationChain,
    ConceptGraph,
    KnowledgeWorkspace,
    PaperPool,
    ScholarGraph,
)
from ideakit.core.schema import AuthorProfile, PaperRecord
from ideakit.core.state import BudgetExceededError, IdeationState

# ---------------------------------------------------------------------------
# Mock helpers for AsyncOpenAI & HTTPX
# ---------------------------------------------------------------------------


def _make_chat_response(
    content: str,
    *,
    reasoning_content: str | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, reasoning_content=reasoning_content)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class FakeCompletionsAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(kwargs, len(self.calls))
        if isinstance(result, Exception):
            raise result
        return result


class FakeOpenAIClient:
    def __init__(self, chat_handler: Any = None, embed_handler: Any = None) -> None:
        self.completions_api = FakeCompletionsAPI(chat_handler or (lambda kw, n: _make_chat_response("ok")))
        self.chat = SimpleNamespace(completions=self.completions_api)
        self.embed_calls: list[list[str]] = []
        self._embed_handler = embed_handler
        self.embeddings = SimpleNamespace(create=self._create_embeddings)

    async def _create_embeddings(self, *, model: str, input: list[str]) -> SimpleNamespace:
        self.embed_calls.append(list(input))
        if self._embed_handler is not None:
            vecs = self._embed_handler(input)
        else:
            vecs = [[float(idx + 1), 0.5, 0.25] for idx, _ in enumerate(input)]
        data = [SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vecs)]
        return SimpleNamespace(data=data)


class IdeaDraftForTest(BaseModel):
    title: str
    score: int = Field(ge=1, le=10)
    tags: list[str]


# ---------------------------------------------------------------------------
# 1. SQLiteCache tests
# ---------------------------------------------------------------------------


def test_sqlite_cache_wal_tables_ttl_and_degradation(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "cache.sqlite3"
    cache = SQLiteCache(db_file)
    assert cache.is_available
    assert db_file.exists()

    # Check WAL mode active
    conn = sqlite3.connect(str(db_file))
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"

    # Key normalization invariant to dict key order
    k1 = SQLiteCache.make_key({"b": 2, "a": 1})
    k2 = SQLiteCache.make_key({"a": 1, "b": 2})
    assert k1 == k2

    assert cache.set("llm_cache", {"prompt": "hi"}, {"content": "hello"})
    assert cache.set("embedding_cache", {"text": "vec"}, [0.1, 0.2])
    assert cache.set("literature_cache", {"q": "llm"}, [{"id": "W1"}])
    assert cache.get("llm_cache", {"prompt": "hi"}) == {"content": "hello"}
    assert cache.get("embedding_cache", {"text": "vec"}) == [0.1, 0.2]
    assert cache.get("literature_cache", {"q": "llm"}) == [{"id": "W1"}]
    assert cache.stats() == {"embedding_cache": 1, "literature_cache": 1, "llm_cache": 1}

    # TTL expiry
    assert cache.set("llm_cache", "short_lived", {"x": 1}, ttl=0.05)
    time.sleep(0.08)
    assert cache.get("llm_cache", "short_lived") is None
    cache.close()

    # Graceful degradation on corrupted SQLite file
    corrupt_path = tmp_path / "corrupt.sqlite3"
    corrupt_path.write_bytes(b"not a valid sqlite database header at all")
    degraded = SQLiteCache(corrupt_path)
    assert not degraded.is_available
    assert degraded.get("llm_cache", "x") is None
    assert degraded.set("llm_cache", "x", {"y": 1}) is False


# ---------------------------------------------------------------------------
# 2. AsyncLLMGateway tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_gateway_routing_think_extraction_and_cache(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "llm.sqlite3")
    routing = RuntimeModelRouting(
        default_llm=EndpointConfig(provider="vllm", model="Qwen/Qwen3-32B", temperature=0.0),
        cheap_llm=EndpointConfig(provider="openai_compatible", model="cheap-mini", temperature=0.0),
        critic_llm=EndpointConfig(provider="openai_compatible", model="deepseek-reasoner", temperature=0.0),
    )

    default_client = FakeOpenAIClient(
        lambda kw, n: _make_chat_response(
            "<think>Let me analyze step by step.</think>\nFinal clean answer.",
            prompt_tokens=30,
            completion_tokens=40,
        )
    )
    critic_client = FakeOpenAIClient(
        lambda kw, n: _make_chat_response(
            "Critic verdict: sound.",
            reasoning_content="Checked baseline assumptions carefully.",
            prompt_tokens=50,
            completion_tokens=25,
        )
    )
    cheap_client = FakeOpenAIClient(
        lambda kw, n: _make_chat_response(
            "Prefilled reasoning trace</think>Short query.",
            prompt_tokens=10,
            completion_tokens=10,
        )
    )

    gw = AsyncLLMGateway(
        routing=routing,
        cache=cache,
        clients={"default": default_client, "critic": critic_client, "cheap": cheap_client},
    )
    state = IdeationState(topic="KV cache compression")

    r_default = await gw.agenerate([{"role": "user", "content": "propose"}], role="default", state=state, step_name="draft")
    assert r_default.content == "Final clean answer."
    assert r_default.reasoning_text == "Let me analyze step by step."

    r_critic = await gw.agenerate([{"role": "user", "content": "critique"}], role="critic", state=state, step_name="review")
    assert r_critic.content == "Critic verdict: sound."
    assert r_critic.reasoning_text == "Checked baseline assumptions carefully."

    r_cheap = await gw.agenerate([{"role": "user", "content": "rewrite"}], role="cheap", state=state, step_name="query")
    assert r_cheap.content == "Short query."
    assert r_cheap.reasoning_text == "Prefilled reasoning trace"

    assert len(state.reasoning_traces) == 3
    assert state.ledger.llm_calls == 3
    assert state.ledger.prompt_tokens == 90
    assert state.ledger.completion_tokens == 75

    # Cache hit on temperature=0.0 does not hit API or increment llm_calls
    r_cached = await gw.agenerate([{"role": "user", "content": "propose"}], role="default", state=state, step_name="draft_again")
    assert r_cached.cached is True
    assert r_cached.content == "Final clean answer."
    assert len(default_client.completions_api.calls) == 1
    assert state.ledger.llm_calls == 3

    clean, trace = extract_reasoning_and_clean("<think>A</think>Body", reasoning_content="B")
    assert clean == "Body"
    assert "B" in trace and "A" in trace
    cache.close()


@pytest.mark.asyncio
async def test_llm_gateway_structured_repair_retry_guided_fallback_and_budget() -> None:
    # 1. Auto mode with extract_reasoning_trace=True uses prompt+repair, fixes broken JSON, and self-heals ValidationError
    def handler_repair(kw: dict[str, Any], call_no: int) -> Any:
        assert "response_format" not in kw
        assert "extra_body" not in kw
        if call_no == 1:
            # Has <think>, markdown fence, trailing comma, missing closing brace, AND invalid score=99
            return _make_chat_response(
                '<think>Drafting JSON...</think>\n```json\n{"title": "Sparse KV", "score": 99, "tags": ["llm",],\n```'
            )
        return _make_chat_response('{"title": "Sparse KV", "score": 8, "tags": ["llm", "kv"]}')

    c1 = FakeOpenAIClient(handler_repair)
    gw1 = AsyncLLMGateway(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="vllm", model="Qwen3-32B", extract_reasoning_trace=True, structured_mode="auto")
        ),
        clients={"default": c1},
    )
    state = IdeationState(topic="Sparse KV")
    parsed = await gw1.agenerate_structured([{"role": "user", "content": "Generate"}], IdeaDraftForTest, state=state)
    assert parsed.title == "Sparse KV"
    assert parsed.score == 8
    assert len(c1.completions_api.calls) == 2
    assert state.reasoning_traces[0].reasoning_text == "Drafting JSON..."

    # Deterministic repair check standalone
    repaired = repair_json_string('{"a": [1, 2,], // comment\n "b": "x"')
    assert json.loads(repaired) == {"a": [1, 2], "b": "x"}

    # 2. vllm_guided_json fallback on HTTP 400
    def handler_guided(kw: dict[str, Any], call_no: int) -> Any:
        if call_no == 1:
            assert "guided_json" in kw.get("extra_body", {})
            req = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
            resp = httpx.Response(400, request=req, json={"error": "guided_json unsupported"})
            raise openai.BadRequestError("guided_json unsupported", response=resp, body=None)
        return _make_chat_response('{"title": "Fallback OK", "score": 9, "tags": ["vllm"]}')

    c2 = FakeOpenAIClient(handler_guided)
    gw2 = AsyncLLMGateway(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(
                provider="vllm",
                model="Qwen3-32B",
                extract_reasoning_trace=False,
                structured_mode="vllm_guided_json",
            )
        ),
        clients={"default": c2},
    )
    res2 = await gw2.agenerate_structured([{"role": "user", "content": "Go"}], IdeaDraftForTest)
    assert res2.title == "Fallback OK"

    # 3. json_schema mode sends response_format
    def handler_schema(kw: dict[str, Any], call_no: int) -> Any:
        assert kw["response_format"]["type"] == "json_schema"
        return _make_chat_response('{"title": "Schema OK", "score": 7, "tags": ["api"]}')

    c3 = FakeOpenAIClient(handler_schema)
    gw3 = AsyncLLMGateway(
        routing=RuntimeModelRouting(
            default_llm=EndpointConfig(provider="cloud", model="gpt-4o", extract_reasoning_trace=False, structured_mode="json_schema")
        ),
        clients={"default": c3},
    )
    res3 = await gw3.agenerate_structured([{"role": "user", "content": "Go"}], IdeaDraftForTest)
    assert res3.score == 7

    # 4. Budget enforcement
    tight_state = IdeationState(
        topic="Budget test",
        config=IdeaKitConfig(budget=BudgetConfig(max_llm_calls=1, max_total_tokens=1000)),
    )
    c4 = FakeOpenAIClient(lambda kw, n: _make_chat_response("ok", prompt_tokens=10, completion_tokens=10))
    gw4 = AsyncLLMGateway(clients={"default": c4})
    await gw4.agenerate([{"role": "user", "content": "1"}], state=tight_state)
    with pytest.raises(BudgetExceededError):
        await gw4.agenerate([{"role": "user", "content": "2"}], state=tight_state)


# ---------------------------------------------------------------------------
# 3. UnifiedEmbeddingClient & Pure-NumPy Geometry tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embedding_client_batching_and_partial_cache(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "emb.sqlite3")
    fake_client = FakeOpenAIClient(
        embed_handler=lambda batch: [[float(len(t)), 1.0, 0.0] for t in batch]
    )
    emb_client = UnifiedEmbeddingClient(
        endpoint=EndpointConfig(provider="vllm", model="BAAI/bge-m3", max_concurrency=4),
        cache=cache,
        batch_size=2,
        normalize=True,
        client=fake_client,
    )
    state = IdeationState(topic="Embeddings")

    mat1 = await emb_client.aembed(["alpha", "beta", "gamma"], state=state)
    assert mat1.shape == (3, 3)
    assert mat1.dtype == np.float32
    assert np.allclose(np.linalg.norm(mat1, axis=1), 1.0, atol=1e-5)
    assert state.ledger.embedding_calls == 2  # batch_size=2 -> 2 batches for 3 texts

    # Second call: only "delta" is uncached
    fake_client.embed_calls.clear()
    mat2 = await emb_client.aembed(["alpha", "delta"], state=state)
    assert mat2.shape == (2, 3)
    assert fake_client.embed_calls == [["delta"]]
    assert state.ledger.embedding_calls == 3
    cache.close()


def test_numpy_geometry_dedup_vendi_yield_and_clustering() -> None:
    # 1. Identical vs Orthogonal Vendi Score
    identical = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32)
    assert np.isclose(compute_vendi_score(identical), 1.0, atol=1e-5)

    orthogonal = np.eye(4, dtype=np.float32)
    assert np.isclose(compute_vendi_score(orthogonal), 4.0, atol=1e-5)

    clustered = np.array(
        [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]],
        dtype=np.float32,
    )
    v_clustered = compute_vendi_score(clustered)
    assert 1.5 < v_clustered < 2.5

    # 2. Cosine similarity & greedy deduplicate (0.8 threshold)
    items = ["idea_0", "idea_1_dup_of_0", "idea_2_unique"]
    vecs = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.31],  # cos_sim ~ 0.95 >= 0.80 -> dropped
            [0.0, 1.0],    # cos_sim = 0.0 < 0.80 -> kept
        ],
        dtype=np.float32,
    )
    sim = cosine_similarity_matrix(vecs)
    assert sim.shape == (3, 3)
    kept, kept_idx = greedy_cosine_deduplicate(items, vecs, threshold=0.80)
    assert kept == ["idea_0", "idea_2_unique"]
    assert kept_idx == [0, 2]

    # 3. Yield MIS: Star graph where center (score 0.99) conflicts with 3 orthogonal leaves (score 0.80)
    # Optimal MIS must pick the 3 leaves (yield=3) rather than greedy-by-score center (yield=1)
    c_vec = np.array([1.0, 1.0, 1.0], dtype=np.float32) / np.sqrt(3.0)
    # Similarity between c_vec and each axis unit vector is 1/sqrt(3) ≈ 0.577 >= 0.50; leaves have sim=0.0
    star_vecs = np.array(
        [
            c_vec,
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],  # below quality threshold 0.70
        ],
        dtype=np.float32,
    )
    star_scores = [0.99, 0.80, 0.81, 0.82, 0.50]
    y_count, y_indices = compute_yield_mis(
        star_scores,
        star_vecs,
        quality_threshold=0.70,
        sim_threshold=0.50,
    )
    assert y_count == 3
    assert y_indices == [1, 2, 3]

    # 4. Clustering & representative selection
    cluster_items = ["A1", "A2", "B1", "B2"]
    cluster_vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.2, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.2, 0.98],
        ],
        dtype=np.float32,
    )
    reps_scored = cluster_and_select_representatives(
        cluster_items, cluster_vecs, k=2, scores=[0.4, 0.9, 0.85, 0.3]
    )
    assert set(reps_scored) == {"A2", "B1"}
    assert reps_scored == ["A2", "B1"]  # sorted by score desc

    reps_unscored = cluster_and_select_representatives(cluster_items, cluster_vecs, k=2)
    assert len(reps_unscored) == 2


# ---------------------------------------------------------------------------
# 4. UnifiedLiteratureClient & 4-fold Temporal Firewall tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_literature_multi_source_merge_and_temporal_firewall(tmp_path: Path) -> None:
    ar5iv_calls: list[str] = []

    def mock_http(request: httpx.Request) -> httpx.Response:
        url = str(request.url)

        if url.startswith("https://api.openalex.org/works"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W100",
                            "display_name": "SpeculativeKV: Fast Reasoning Inference",
                            "publication_year": 2024,
                            "publication_date": "2024-05-10",
                            "doi": "https://doi.org/10.1000/speckv",
                            "cited_by_count": 420,
                            "abstract_inverted_index": {
                                "We": [0],
                                "compress": [1],
                                "KV": [2],
                                "caches": [3],
                                "efficiently.": [4],
                            },
                            "primary_location": {
                                "landing_page_url": "https://example.org/w100",
                                "source": {"display_name": "NeurIPS"},
                            },
                            "authorships": [
                                {
                                    "author": {"id": "https://openalex.org/A1", "display_name": "Alice Zhang"},
                                    "institutions": [{"display_name": "MIT"}],
                                },
                                {
                                    "author": {"id": "https://openalex.org/A2", "display_name": "Bob Li"},
                                    "institutions": [{"display_name": "Stanford"}],
                                },
                            ],
                            "concepts": [{"display_name": "KV Cache"}, {"display_name": "Speculative Decoding"}],
                            "referenced_works": ["https://openalex.org/W050"],
                        },
                        {
                            "id": "https://openalex.org/W200",
                            "display_name": "Future Paper After Cutoff",
                            "publication_year": 2025,
                            "publication_date": "2025-02-01",
                            "cited_by_count": 999,
                            "abstract_inverted_index": {"Future": [0], "work.": [1]},
                        },
                    ]
                },
            )

        if url.startswith("https://api.semanticscholar.org/graph/v1/paper/search"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "paperId": "s2_100",
                            "title": "SpeculativeKV: Fast Reasoning Inference",
                            "abstract": "Detailed S2 abstract on KV cache compression.",
                            "year": 2024,
                            "publicationDate": "2024-05-10",
                            "venue": "NeurIPS",
                            "url": "https://semanticscholar.org/paper/s2_100",
                            "externalIds": {"DOI": "10.1000/SPECKV", "ArXiv": "2405.01234"},
                            "authors": [{"authorId": "s2a1", "name": "Alice Zhang"}],
                            "citationCount": 500,
                            "fieldsOfStudy": ["Computer Science", "Reasoning"],
                            "references": [{"paperId": "s2_001"}],
                        }
                    ]
                },
            )

        if url.startswith("https://export.arxiv.org/api/query"):
            xml_body = """<?xml version="1.0" encoding="UTF-8"?>
            <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
              <entry>
                <id>http://arxiv.org/abs/2405.01234v2</id>
                <published>2024-05-10T00:00:00Z</published>
                <updated>2024-08-01T00:00:00Z</updated>
                <title>SpeculativeKV: Fast Reasoning Inference</title>
                <summary>arXiv summary.</summary>
                <author><name>Alice Zhang</name></author>
                <category term="cs.CL"/>
              </entry>
              <entry>
                <id>http://arxiv.org/abs/2409.09999v2</id>
                <published>2024-09-01T00:00:00Z</published>
                <updated>2025-01-15T00:00:00Z</updated>
                <title>Revised Later Paper</title>
                <summary>Published before cutoff but revised after cutoff.</summary>
                <author><name>Carol Wang</name></author>
                <category term="cs.LG"/>
              </entry>
              <entry>
                <id>http://arxiv.org/abs/2501.00001v1</id>
                <published>2025-01-05T00:00:00Z</published>
                <updated>2025-01-05T00:00:00Z</updated>
                <title>2025 Paper</title>
                <summary>Post-cutoff.</summary>
                <author><name>Dave</name></author>
                <category term="cs.AI"/>
              </entry>
            </feed>"""
            return httpx.Response(200, text=xml_body)

        if url.startswith("https://ar5iv.labs.arxiv.org/html/"):
            ar5iv_calls.append(url)
            if "2405.01234" in url:
                return httpx.Response(
                    200,
                    html=(
                        "<html><body>"
                        "<h2>1 Introduction</h2><p>Memory bandwidth limits long CoT decoding.</p>"
                        "<h2>3 Method</h2><p>We select salient KV blocks via draft-model attention.</p>"
                        "<h2>6 Limitations</h2><p>Requires calibrated draft head.</p>"
                        "</body></html>"
                    ),
                )
            return httpx.Response(404)

        if url.startswith("https://api.github.com/search/repositories"):
            q_param = request.url.params.get("q", "")
            assert "created:<=2024-10-01" in q_param
            assert "pushed:<=2024-10-01" in q_param
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "full_name": "org/spec-kv",
                            "description": "Compliant repo",
                            "html_url": "https://github.com/org/spec-kv",
                            "language": "Python",
                            "topics": ["vllm", "kv-cache"],
                            "stargazers_count": 1200,
                            "created_at": "2024-06-01T00:00:00Z",
                            "pushed_at": "2024-09-15T00:00:00Z",
                        },
                        {
                            "full_name": "org/leaked-future",
                            "description": "Pushed after cutoff",
                            "html_url": "https://github.com/org/leaked-future",
                            "language": "Python",
                            "topics": [],
                            "stargazers_count": 9999,
                            "created_at": "2024-06-01T00:00:00Z",
                            "pushed_at": "2025-03-01T00:00:00Z",
                        },
                    ]
                },
            )

        return httpx.Response(404)

    transport = httpx.MockTransport(mock_http)
    http_client = httpx.AsyncClient(transport=transport)
    cache = SQLiteCache(tmp_path / "lit.sqlite3")
    lit = UnifiedLiteratureClient(
        config=LiteratureConfig(cutoff_date="2024-10-01"),
        cache=cache,
        http_client=http_client,
        fetch_ar5iv=True,
    )

    # Check OpenAlex abstract reconstruction directly
    assert (
        reconstruct_openalex_abstract({"Hello": [0], "world": [1], "again": [2]})
        == "Hello world again"
    )

    papers = await lit.search_papers("speculative kv cache", limit_per_source=5)
    titles = [p.title for p in papers]
    # Rule 1: post-cutoff papers removed
    assert "Future Paper After Cutoff" not in titles
    assert "2025 Paper" not in titles
    assert "SpeculativeKV: Fast Reasoning Inference" in titles
    assert "Revised Later Paper" in titles

    # Merged OpenAlex + S2 + arXiv into one record for SpeculativeKV
    assert len(papers) == 2
    spec_paper = next(p for p in papers if "SpeculativeKV" in p.title)
    # Rule 2: citation_count strictly masked to None
    assert all(p.citation_count is None for p in papers)
    assert "KV Cache" in spec_paper.concepts
    assert "Reasoning" in spec_paper.concepts
    assert "cs.CL" in spec_paper.concepts
    assert spec_paper.arxiv_id == "2405.01234"
    # Rule 3: Ar5iv fetched for 2405.01234 (updated 2024-08-01 <= 2024-10-01), BLOCKED for 2409.09999 (updated 2025-01-15)
    assert any("2405.01234" in u for u in ar5iv_calls)
    assert not any("2409.09999" in u for u in ar5iv_calls)
    assert "draft-model attention" in spec_paper.section_excerpts.get("method", "")
    revised_paper = next(p for p in papers if p.title == "Revised Later Paper")
    assert revised_paper.section_excerpts == {}

    # Rule 4: GitHub query qualifiers, post-filter, and star masking
    repos = await lit.search_github("speculative kv")
    assert len(repos) == 1
    assert repos[0].full_name == "org/spec-kv"
    assert repos[0].stars is None

    await http_client.aclose()
    cache.close()


@pytest.mark.asyncio
async def test_semantic_scholar_429_graceful_degradation() -> None:
    attempts = 0

    def mock_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "0"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_429))
    lit = UnifiedLiteratureClient(http_client=http_client, retry_base_delay=0.01)
    res = await lit.search_semantic_scholar("agents")
    assert res == []
    assert attempts == 3
    await http_client.aclose()


# ---------------------------------------------------------------------------
# 5. Four Knowledge Structures builder tests
# ---------------------------------------------------------------------------


def test_four_knowledge_structures_builders() -> None:
    p1 = PaperRecord(
        paper_id="W1",
        title="Token Pruning for Transformers",
        abstract="Early token pruning removes redundant keys.",
        year=2023,
        published_date="2023-03-01",
        authors=[
            AuthorProfile(author_id="A1", name="Alice", affiliation="MIT"),
            AuthorProfile(author_id="A2", name="Bob", affiliation="CMU"),
        ],
        concepts=["Token Pruning", "Transformers"],
    )
    p2 = PaperRecord(
        paper_id="W2",
        title="KV Eviction in Long Context",
        abstract="Heavy-hitter KV eviction builds on token pruning.",
        year=2024,
        published_date="2024-02-01",
        authors=[
            AuthorProfile(author_id="A1", name="Alice", affiliation="MIT"),
            AuthorProfile(author_id="A3", name="Carol", affiliation="Berkeley"),
        ],
        concepts=["Transformers", "KV Cache"],
        referenced_ids=["W1"],
    )
    p3 = PaperRecord(
        paper_id="W3",
        title="Speculative KV Compression",
        abstract="Combines speculative decoding with KV cache compression.",
        year=2025,
        published_date="2025-01-10",
        authors=[AuthorProfile(author_id="A4", name="Dave", affiliation="Oxford")],
        concepts=["KV Cache", "Speculative Decoding"],
        referenced_ids=["W2"],
    )
    papers = [p3, p1, p2]  # intentionally out of order

    # 1. PaperPool
    pool = PaperPool.from_papers(papers)
    assert len(pool.filter_by_year(min_year=2024)) == 2
    assert len(pool.filter_by_concept("kv cache")) == 2

    # 2. CitationChain
    chain = CitationChain.build_from_papers(papers, anchor_paper_id="W2")
    assert chain.anchor_paper_id == "W2"
    assert [lnk.paper_id for lnk in chain.links] == ["W1", "W2", "W3"]
    assert "W2" in chain.synthesized_trend or "KV Eviction" in chain.synthesized_trend

    # 3. ConceptGraph + bridging concept pairs
    cg = ConceptGraph.build_from_papers(papers)
    assert {"Token Pruning", "Transformers", "KV Cache", "Speculative Decoding"}.issubset(cg.concepts)
    assert dict(cg.neighbors("Transformers"))["Token Pruning"] == 1.0
    bridges = cg.find_bridging_concept_pairs(top_k=5)
    pair_sets = [{a, b} for a, b, _ in bridges]
    # "Token Pruning" and "KV Cache" don't co-occur directly but bridge via "Transformers"
    assert {"Token Pruning", "KV Cache"} in pair_sets

    # 4. ScholarGraph
    sg = ScholarGraph.build_from_papers(papers)
    assert set(sg.papers_by_scholar("A1")) == {"W1", "W2"}
    assert set(sg.coauthors("A1")) == {"A2", "A3"}

    # 5. Unified KnowledgeWorkspace
    ws = KnowledgeWorkspace().populate_from_papers(papers, anchor_paper_id="W2")
    assert len(ws.paper_pool.all_papers()) == 3
    assert len(ws.citation_chains) == 1
    assert len(ws.concept_graph.edges) >= 3
    assert len(ws.scholar_graph.scholars) == 4


# ---------------------------------------------------------------------------
# 6. CLI tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_endpoint_async_probe(tmp_path: Path) -> None:
    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_path.write_text(
        """
routing:
  default_llm:
    provider: "vllm"
    model: "Qwen/Qwen3-32B"
    base_url: "http://127.0.0.1:59991/v1"
  embedding:
    provider: "vllm"
    model: "BAAI/bge-m3"
    base_url: "http://127.0.0.1:59992/v1"
""",
        encoding="utf-8",
    )
    cfg = IdeaKitConfig.from_yaml(cfg_path)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if "59991" in str(request.url):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-32B"}]})
        return httpx.Response(200, json={"data": [{"id": "BAAI/bge-m3"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as mock_client:
        results = await check_configured_endpoints(cfg, http_client=mock_client)
    assert len(results) == 2
    assert all(r.ok and r.status == "OK" for r in results)


def test_cli_validate_and_check_endpoint(tmp_path: Path) -> None:
    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_path.write_text(
        """
routing:
  default_llm:
    provider: "vllm"
    model: "Qwen/Qwen3-32B"
    base_url: "http://127.0.0.1:59991/v1"
  embedding:
    provider: "vllm"
    model: "BAAI/bge-m3"
    base_url: "http://127.0.0.1:59992/v1"
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    res_validate = runner.invoke(app, ["validate-config", "-c", str(cfg_path)])
    assert res_validate.exit_code == 0
    assert "Config valid" in res_validate.output

    # Unreachable local vLLM via CLI should NOT crash and should display friendly hint
    res_check = runner.invoke(app, ["check-endpoint", "-c", str(cfg_path), "--timeout", "0.3"])
    assert res_check.exit_code == 0
    assert "UNREACHABLE" in res_check.output or "TIMEOUT" in res_check.output
    assert "vllm serve" in res_check.output
