"""Unified async embedding client and pure-NumPy vector geometry & diversity metrics."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import deque
from collections.abc import Sequence
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
import numpy as np
import openai
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from ideakit.backends.cache import SQLiteCache
from ideakit.core.config import EndpointConfig
from ideakit.core.state import IdeationState

T = TypeVar("T")

_TRANSIENT_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")


def _is_local_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    host = (urlparse(base_url.strip()).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "0.0.0.0", "::1"}


def _embed_local_ngram(texts: Sequence[str], dim: int = 512) -> np.ndarray:
    """Compute deterministic pure-NumPy feature-hashed word + char n-gram embeddings."""
    if not texts:
        return np.empty((0, dim), dtype=np.float32)

    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, raw in enumerate(texts):
        normalized = _WS_RE.sub(" ", raw.lower()).strip()
        if not normalized:
            continue
        features: list[str] = [f"w:{tok}" for tok in _WORD_TOKEN_RE.findall(normalized)]
        padded = f" {normalized} "
        for n in (3, 4, 5):
            if len(padded) >= n:
                features.extend(f"c{n}:{padded[i : i + n]}" for i in range(len(padded) - n + 1))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, byteorder="little", signed=False)
            bucket = h % dim
            sign = 1.0 if (h >> 63) == 0 else -1.0
            mat[row_idx, bucket] += sign
    return l2_normalize(mat)


def _is_retryable_embed_error(exc: BaseException) -> bool:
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
    return False


class UnifiedEmbeddingClient:
    """Async batched `/v1/embeddings` client for local vLLM (bge-m3) and cloud APIs."""

    def __init__(
        self,
        endpoint: EndpointConfig | None = None,
        *,
        cache: SQLiteCache | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        client: Any | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_min_wait: float = 0.5,
    ) -> None:
        self.endpoint = endpoint or EndpointConfig(
            provider="vllm",
            model="BAAI/bge-m3",
            base_url="http://127.0.0.1:8001/v1",
            max_concurrency=64,
        )
        self.cache = cache
        self.batch_size = max(1, batch_size)
        self.normalize = normalize
        self._external_client = client
        self._owned_client: Any | None = None
        self._owned_http_clients: list[httpx.AsyncClient] = []
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_min_wait = retry_min_wait
        self._semaphores: dict[int, asyncio.Semaphore] = {}

    def _get_client(self) -> Any:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            http_client: httpx.AsyncClient | None = None
            if _is_local_base_url(self.endpoint.base_url):
                http_client = httpx.AsyncClient(timeout=self.timeout, trust_env=False)
            try:
                self._owned_client = openai.AsyncOpenAI(
                    api_key=self.endpoint.resolved_api_key(),
                    base_url=self.endpoint.base_url,
                    timeout=self.timeout,
                    max_retries=0,
                    http_client=http_client,
                )
            except ImportError:
                if http_client is not None:
                    raise
                http_client = httpx.AsyncClient(timeout=self.timeout, trust_env=False)
                self._owned_client = openai.AsyncOpenAI(
                    api_key=self.endpoint.resolved_api_key(),
                    base_url=self.endpoint.base_url,
                    timeout=self.timeout,
                    max_retries=0,
                    http_client=http_client,
                )
            if http_client is not None:
                self._owned_http_clients.append(http_client)
        return self._owned_client

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        sem = self._semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(self.endpoint.max_concurrency)
            self._semaphores[loop_id] = sem
        return sem

    def _cache_key(self, text: str) -> dict[str, Any]:
        return {
            "model": self.endpoint.model,
            "base_url": self.endpoint.base_url,
            "text": text,
        }

    async def _embed_batch(
        self,
        batch_texts: list[str],
        state: IdeationState | None,
    ) -> list[list[float]]:
        client = self._get_client()
        sem = self._get_semaphore()

        async def _call_once() -> Any:
            async with sem:
                return await client.embeddings.create(
                    model=self.endpoint.model,
                    input=batch_texts,
                )

        response: Any = None
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=self.retry_min_wait, max=8.0),
            retry=retry_if_exception(_is_retryable_embed_error),
            reraise=True,
        ):
            with attempt:
                response = await _call_once()

        if state is not None:
            state.ledger.embedding_calls += 1

        data = sorted(response.data, key=lambda item: getattr(item, "index", 0))
        return [list(item.embedding) for item in data]

    async def aembed(
        self,
        texts: Sequence[str],
        *,
        state: IdeationState | None = None,
        normalize: bool | None = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Embed a sequence of texts asynchronously with SQLite cache deduplication."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        should_normalize = self.normalize if normalize is None else normalize
        cache_active = use_cache and self.cache is not None and self.cache.is_available

        vectors: list[list[float] | None] = [None] * len(texts)
        missing_text_to_indices: dict[str, list[int]] = {}

        for idx, text in enumerate(texts):
            cached_vec: Any = None
            if cache_active and self.cache is not None:
                cached_vec = self.cache.get("embedding_cache", self._cache_key(text))
            if isinstance(cached_vec, list) and cached_vec:
                vectors[idx] = [float(x) for x in cached_vec]
            else:
                missing_text_to_indices.setdefault(text, []).append(idx)

        if missing_text_to_indices:
            unique_missing = list(missing_text_to_indices.keys())
            if self.endpoint.provider == "local_ngram" and self._external_client is None:
                local_vecs = _embed_local_ngram(unique_missing)
                if state is not None:
                    state.ledger.embedding_calls += 1
                for text, vec_row in zip(unique_missing, local_vecs):
                    vec_list = vec_row.tolist()
                    if cache_active and self.cache is not None:
                        self.cache.set("embedding_cache", self._cache_key(text), vec_list)
                    for target_idx in missing_text_to_indices[text]:
                        vectors[target_idx] = vec_list
            else:
                chunks = [
                    unique_missing[i : i + self.batch_size]
                    for i in range(0, len(unique_missing), self.batch_size)
                ]
                batch_results = await asyncio.gather(*(self._embed_batch(chunk, state) for chunk in chunks))

                for chunk, chunk_vecs in zip(chunks, batch_results):
                    for text, vec in zip(chunk, chunk_vecs):
                        if cache_active and self.cache is not None:
                            self.cache.set("embedding_cache", self._cache_key(text), vec)
                        for target_idx in missing_text_to_indices[text]:
                            vectors[target_idx] = vec

        arr = np.asarray(vectors, dtype=np.float32)
        if should_normalize:
            arr = l2_normalize(arr)
        return arr

    async def aembed_one(
        self,
        text: str,
        *,
        state: IdeationState | None = None,
        normalize: bool | None = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Embed a single string and return a 1D float32 vector."""
        mat = await self.aembed([text], state=state, normalize=normalize, use_cache=use_cache)
        return mat[0]

    async def aclose(self) -> None:
        """Close internally owned OpenAI and httpx async clients."""
        if self._owned_client is not None:
            close_fn = getattr(self._owned_client, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
            self._owned_client = None
        for hc in self._owned_http_clients:
            await hc.aclose()
        self._owned_http_clients.clear()


# ---------------------------------------------------------------------------
# Pure-NumPy Geometry, Clustering, Vendi Score, and Yield MIS
# ---------------------------------------------------------------------------


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector or 2D `(N, D)` matrix without failing on zero-norm rows."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    out = arr / safe_norms
    zero_mask = norms[:, 0] <= 1e-12
    if np.any(zero_mask):
        out[zero_mask] = 0.0
    return out.astype(np.float32)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute the `(N, N)` cosine similarity matrix in pure NumPy."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normed = np.where(norms > 1e-12, arr / safe_norms, 0.0)
    sim = normed @ normed.T
    np.clip(sim, -1.0, 1.0, out=sim)
    return sim.astype(np.float32)


def greedy_cosine_deduplicate(
    items: list[T],
    embeddings: np.ndarray,
    threshold: float = 0.80,
) -> tuple[list[T], list[int]]:
    """Sequentially keep the first non-redundant items whose cosine similarity to kept items < threshold."""
    n = len(items)
    if n == 0:
        return [], []
    if embeddings.shape[0] != n:
        raise ValueError(
            f"Length mismatch: got {n} items but {embeddings.shape[0]} embedding rows."
        )

    sim = cosine_similarity_matrix(embeddings)
    kept_items: list[T] = []
    kept_indices: list[int] = []

    for idx in range(n):
        if not kept_indices:
            kept_items.append(items[idx])
            kept_indices.append(idx)
            continue
        max_sim = float(np.max(sim[idx, kept_indices]))
        if max_sim < threshold:
            kept_items.append(items[idx])
            kept_indices.append(idx)

    return kept_items, kept_indices


def cluster_and_select_representatives(
    items: list[T],
    embeddings: np.ndarray,
    k: int,
    scores: list[float] | None = None,
    *,
    seed: int = 42,
    max_iter: int = 50,
) -> list[T]:
    """Cluster items via pure-NumPy K-Means++ and pick the top-scoring or center representative per cluster."""
    n = len(items)
    if n == 0:
        return []
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if embeddings.shape[0] != n:
        raise ValueError(
            f"Length mismatch: got {n} items but {embeddings.shape[0]} embedding rows."
        )
    if scores is not None and len(scores) != n:
        raise ValueError(f"Length mismatch: got {n} items but {len(scores)} scores.")

    if k >= n:
        if scores is not None:
            order = sorted(range(n), key=lambda idx: (-scores[idx], idx))
            return [items[i] for i in order]
        return list(items)

    normed = l2_normalize(embeddings).astype(np.float64)
    rng = np.random.default_rng(seed)

    # K-Means++ initialization on cosine distance (1 - cos_sim)
    centroids = np.empty((k, normed.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centroids[0] = normed[first_idx]
    min_dist = np.clip(1.0 - (normed @ centroids[0]), 0.0, 2.0)

    for c_idx in range(1, k):
        dist_sq = min_dist**2
        total = float(np.sum(dist_sq))
        if total <= 1e-12:
            remaining = [i for i in range(n) if min_dist[i] > 0]
            next_idx = remaining[0] if remaining else (c_idx % n)
        else:
            probs = dist_sq / total
            next_idx = int(rng.choice(n, p=probs))
        centroids[c_idx] = normed[next_idx]
        d_new = np.clip(1.0 - (normed @ centroids[c_idx]), 0.0, 2.0)
        min_dist = np.minimum(min_dist, d_new)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        sims = normed @ centroids.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels

        for c_idx in range(k):
            members = np.where(labels == c_idx)[0]
            if members.size == 0:
                # Re-seed empty cluster to the point farthest from its current centroid
                assigned_sims = sims[np.arange(n), labels]
                farthest = int(np.argmin(assigned_sims))
                centroids[c_idx] = normed[farthest]
                labels[farthest] = c_idx
            else:
                mean_vec = np.mean(normed[members], axis=0)
                norm = float(np.linalg.norm(mean_vec))
                centroids[c_idx] = mean_vec / norm if norm > 1e-12 else normed[members[0]]

    selected_indices: list[int] = []
    for c_idx in range(k):
        members = np.where(labels == c_idx)[0]
        if members.size == 0:
            continue
        member_sims = normed[members] @ centroids[c_idx]
        if scores is not None:
            best_pos = max(
                range(len(members)),
                key=lambda pos: (scores[int(members[pos])], float(member_sims[pos]), -int(members[pos])),
            )
        else:
            best_pos = int(np.argmax(member_sims))
        selected_indices.append(int(members[best_pos]))

    if scores is not None:
        selected_indices.sort(key=lambda idx: (-scores[idx], idx))
    else:
        selected_indices.sort()

    return [items[i] for i in selected_indices]


def compute_vendi_score(embeddings: np.ndarray) -> float:
    """Compute the Vendi Score `exp(-sum(lambda_i * log(lambda_i)))` of the normalized cosine kernel."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
    n = arr.shape[0]
    if n == 1:
        return 1.0

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normed = np.where(norms > 1e-12, arr / safe_norms, 0.0)
    kernel = (normed @ normed.T) / float(n)
    kernel = 0.5 * (kernel + kernel.T)

    eigvals = np.linalg.eigvalsh(kernel)
    pos = eigvals[eigvals > 1e-12]
    if pos.size == 0:
        return 1.0
    pos = pos / np.sum(pos)
    entropy = -float(np.sum(pos * np.log(pos)))
    return float(np.exp(entropy))


def _solve_component_mis_exact(
    comp_indices: list[int],
    adj_local: list[int],
    scores_local: list[float],
) -> list[int]:
    m = len(comp_indices)
    best_count = 0
    best_score = float("-inf")
    best_mask = 0

    def _search(rem_mask: int, cur_mask: int, cur_count: int, cur_score: float) -> None:
        nonlocal best_count, best_score, best_mask

        # Forced inclusion of degree-0 vertices within rem_mask
        while rem_mask:
            forced = 0
            tmp = rem_mask
            while tmp:
                lsb = tmp & -tmp
                v = lsb.bit_length() - 1
                if (adj_local[v] & rem_mask) == 0:
                    forced |= lsb
                    cur_count += 1
                    cur_score += scores_local[v]
                tmp ^= lsb
            if forced:
                cur_mask |= forced
                rem_mask &= ~forced
            else:
                break

        if rem_mask == 0:
            if cur_count > best_count or (cur_count == best_count and cur_score > best_score):
                best_count = cur_count
                best_score = cur_score
                best_mask = cur_mask
            return

        upper_count = cur_count + rem_mask.bit_count()
        if upper_count < best_count:
            return
        if upper_count == best_count:
            rem_score = 0.0
            tmp = rem_mask
            while tmp:
                lsb = tmp & -tmp
                rem_score += scores_local[lsb.bit_length() - 1]
                tmp ^= lsb
            if cur_score + rem_score <= best_score:
                return

        # Branch on the vertex with maximum degree in rem_mask
        best_v = -1
        best_deg = -1
        tmp = rem_mask
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            deg = (adj_local[v] & rem_mask).bit_count()
            if deg > best_deg:
                best_deg = deg
                best_v = v
            tmp ^= lsb

        v_bit = 1 << best_v
        # Branch 1: include best_v (excludes best_v and all its neighbors)
        _search(
            rem_mask & ~(v_bit | adj_local[best_v]),
            cur_mask | v_bit,
            cur_count + 1,
            cur_score + scores_local[best_v],
        )
        # Branch 2: exclude best_v
        _search(
            rem_mask & ~v_bit,
            cur_mask,
            cur_count,
            cur_score,
        )

    _search((1 << m) - 1, 0, 0, 0.0)
    return [comp_indices[i] for i in range(m) if (best_mask >> i) & 1]


def _solve_component_mis_greedy(
    comp_indices: list[int],
    adj_local: list[int],
    scores_local: list[float],
) -> list[int]:
    m = len(comp_indices)

    def _min_degree_greedy() -> list[int]:
        rem = (1 << m) - 1
        chosen: list[int] = []
        while rem:
            best_v = -1
            best_key: tuple[int, float] | None = None
            tmp = rem
            while tmp:
                lsb = tmp & -tmp
                v = lsb.bit_length() - 1
                deg = (adj_local[v] & rem).bit_count()
                key = (deg, -scores_local[v])
                if best_key is None or key < best_key:
                    best_key = key
                    best_v = v
                tmp ^= lsb
            chosen.append(best_v)
            rem &= ~((1 << best_v) | adj_local[best_v])
        return chosen

    def _score_greedy() -> list[int]:
        order = sorted(range(m), key=lambda v: (-scores_local[v], comp_indices[v]))
        blocked = 0
        chosen: list[int] = []
        for v in order:
            bit = 1 << v
            if blocked & bit:
                continue
            chosen.append(v)
            blocked |= bit | adj_local[v]
        return chosen

    c1 = _min_degree_greedy()
    c2 = _score_greedy()
    best_local = max(
        [c1, c2],
        key=lambda cand: (len(cand), sum(scores_local[v] for v in cand)),
    )
    return [comp_indices[v] for v in best_local]


def compute_yield_mis(
    scores: list[float],
    embeddings: np.ndarray,
    quality_threshold: float,
    sim_threshold: float = 0.75,
) -> tuple[int, list[int]]:
    """Compute IDEAgent Yield: max subset passing `quality_threshold` with pairwise sim < `sim_threshold`."""
    n = len(scores)
    if n == 0:
        return 0, []
    if embeddings.shape[0] != n:
        raise ValueError(
            f"Length mismatch: got {n} scores but {embeddings.shape[0]} embedding rows."
        )

    eligible = [i for i, s in enumerate(scores) if s >= quality_threshold]
    if not eligible:
        return 0, []

    sub_emb = embeddings[eligible]
    sim = cosine_similarity_matrix(sub_emb)
    m = len(eligible)

    adj_masks = [0] * m
    for i in range(m):
        for j in range(i + 1, m):
            if float(sim[i, j]) >= sim_threshold:
                adj_masks[i] |= 1 << j
                adj_masks[j] |= 1 << i

    visited = [False] * m
    selected: list[int] = []

    for start in range(m):
        if visited[start]:
            continue
        if adj_masks[start] == 0:
            visited[start] = True
            selected.append(eligible[start])
            continue

        # Extract connected component via BFS
        comp_local: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp_local.append(u)
            nbrs = adj_masks[u]
            while nbrs:
                lsb = nbrs & -nbrs
                v = lsb.bit_length() - 1
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
                nbrs ^= lsb

        local_map = {u: idx for idx, u in enumerate(comp_local)}
        c_size = len(comp_local)
        comp_adj = [0] * c_size
        for idx_u, u in enumerate(comp_local):
            nbrs = adj_masks[u]
            mask = 0
            while nbrs:
                lsb = nbrs & -nbrs
                v = lsb.bit_length() - 1
                mask |= 1 << local_map[v]
                nbrs ^= lsb
            comp_adj[idx_u] = mask

        comp_orig = [eligible[u] for u in comp_local]
        comp_scores = [scores[orig] for orig in comp_orig]

        if c_size <= 40:
            chosen = _solve_component_mis_exact(comp_orig, comp_adj, comp_scores)
        else:
            chosen = _solve_component_mis_greedy(comp_orig, comp_adj, comp_scores)
        selected.extend(chosen)

    selected.sort()
    return len(selected), selected
