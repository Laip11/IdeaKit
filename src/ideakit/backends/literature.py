"""Multi-source async literature client with SQLite caching and strict temporal firewall."""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any

import httpx
from pydantic import BaseModel, Field

from ideakit.backends.cache import SQLiteCache
from ideakit.core.config import LiteratureConfig
from ideakit.core.schema import AuthorProfile, PaperRecord

logger = logging.getLogger(__name__)

_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


class GitHubRepoSummary(BaseModel):
    """Structured open-source repository evidence returned by GitHub search."""

    full_name: str
    description: str = ""
    url: str = ""
    language: str = ""
    topics: list[str] = Field(default_factory=list)
    stars: int | None = Field(
        default=None,
        description="Masked to None when cutoff_date temporal firewall is active.",
    )
    created_at: str | None = None
    pushed_at: str | None = None


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex `abstract_inverted_index`."""
    if not inverted_index:
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            local_max = max(positions)
            max_pos = max(max_pos, local_max)
    if max_pos < 0:
        return ""
    tokens: list[str] = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                tokens[pos] = word
    return _WHITESPACE_RE.sub(" ", " ".join(tok for tok in tokens if tok)).strip()


def normalize_doi(doi: str) -> str:
    """Normalize a DOI string to lowercase bare identifier."""
    s = doi.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^doi:", "", s, flags=re.IGNORECASE)
    return s.strip().lower()


def normalize_arxiv_id(arxiv_id: str) -> str:
    """Normalize an arXiv identifier by stripping URL prefixes and version suffixes (`v1`, `v2`)."""
    s = arxiv_id.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^arXiv:", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.pdf$", "", s, flags=re.IGNORECASE)
    s = _ARXIV_VERSION_RE.sub("", s)
    return s.strip().lower()


def normalize_title(title: str) -> str:
    """Normalize paper title for cross-source deduplication."""
    return _NON_ALNUM_RE.sub(" ", title.lower()).strip()


def _extract_date_prefix(date_str: str | None) -> str | None:
    if not date_str:
        return None
    s = date_str.strip()
    match = _ISO_DATE_RE.match(s)
    if match:
        return match.group(0)
    if re.match(r"^\d{4}-\d{2}$", s):
        return s
    if re.match(r"^\d{4}$", s):
        return s
    return None


def is_within_cutoff(
    published_date: str | None,
    year: int | None,
    cutoff_date: str | None,
) -> bool:
    """Return True if the record's publication timestamp does not exceed `cutoff_date` (YYYY-MM-DD)."""
    if not cutoff_date:
        return True
    cutoff = cutoff_date.strip()[:10]
    cutoff_year = int(cutoff[:4])

    prefix = _extract_date_prefix(published_date)
    if prefix is not None:
        if len(prefix) == 10:
            return prefix <= cutoff
        if len(prefix) == 7:
            return prefix <= cutoff[:7]
        if len(prefix) == 4:
            return int(prefix) <= cutoff_year

    if year is not None:
        return year <= cutoff_year
    return False


def apply_temporal_firewall(
    papers: list[PaperRecord],
    cutoff_date: str | None,
) -> list[PaperRecord]:
    """Enforce cutoff filtering and mask `citation_count` to None to prevent future leakage."""
    if not cutoff_date:
        return list(papers)
    filtered: list[PaperRecord] = []
    for paper in papers:
        if is_within_cutoff(paper.published_date, paper.year, cutoff_date):
            filtered.append(paper.model_copy(update={"citation_count": None}))
    return filtered


class _SectionHTMLParser(HTMLParser):
    """Lightweight stdlib HTML parser extracting Ar5iv sections by heading keywords."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_heading = False
        self._heading_buf: list[str] = []
        self._current_section: str | None = None
        self._skip_depth = 0
        self.sections: dict[str, list[str]] = {
            "introduction": [],
            "method": [],
            "limitations": [],
        }

    @staticmethod
    def _classify_heading(heading: str) -> str | None:
        h = heading.lower()
        if "introduction" in h:
            return "introduction"
        if any(kw in h for kw in ("method", "methodology", "approach", "framework", "architecture", "algorithm")):
            return "method"
        if any(kw in h for kw in ("limitation", "conclusion", "future work", "discussion", "broader impact")):
            return "limitations"
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "math", "annotation"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4"):
            self._in_heading = True
            self._heading_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "math", "annotation"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4") and self._in_heading:
            self._in_heading = False
            heading_text = _WHITESPACE_RE.sub(" ", "".join(self._heading_buf)).strip()
            self._current_section = self._classify_heading(heading_text)
        elif t in ("p", "div", "section", "li") and self._current_section is not None:
            self.sections[self._current_section].append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading:
            self._heading_buf.append(data)
        elif self._current_section is not None:
            self.sections[self._current_section].append(data)


def parse_ar5iv_sections(raw_html: str, max_chars: int = 1500) -> dict[str, str]:
    """Extract concise Introduction / Method / Limitations excerpts from Ar5iv HTML."""
    if not raw_html or not raw_html.strip():
        return {}
    parser = _SectionHTMLParser()
    try:
        parser.feed(raw_html)
        parser.close()
    except (AssertionError, TypeError, ValueError):
        return {}

    excerpts: dict[str, str] = {}
    for name, chunks in parser.sections.items():
        text = _WHITESPACE_RE.sub(" ", html.unescape("".join(chunks))).strip()
        if text:
            excerpts[name] = text[:max_chars].strip()
    return excerpts


def _merge_authors(existing: list[AuthorProfile], incoming: list[AuthorProfile]) -> list[AuthorProfile]:
    if not existing:
        return list(incoming)
    if not incoming:
        return list(existing)
    by_name: dict[str, AuthorProfile] = {}
    order: list[str] = []
    for author in existing + incoming:
        key = author.name.strip().lower()
        if not key:
            continue
        if key not in by_name:
            by_name[key] = author
            order.append(key)
        else:
            prev = by_name[key]
            merged_topics = list(dict.fromkeys([*prev.research_topics, *author.research_topics]))
            merged_titles = list(dict.fromkeys([*prev.representative_titles, *author.representative_titles]))
            by_name[key] = AuthorProfile(
                author_id=prev.author_id or author.author_id,
                name=prev.name if len(prev.name) >= len(author.name) else author.name,
                affiliation=prev.affiliation or author.affiliation,
                research_topics=merged_topics,
                representative_titles=merged_titles,
            )
    return [by_name[k] for k in order]


def _merge_two_records(base: PaperRecord, other: PaperRecord) -> PaperRecord:
    abstract = base.abstract if len(base.abstract) >= len(other.abstract) else other.abstract
    published_date = base.published_date or other.published_date
    if base.published_date and other.published_date and len(other.published_date) > len(base.published_date):
        published_date = other.published_date

    citation_count: int | None
    if base.citation_count is None:
        citation_count = other.citation_count
    elif other.citation_count is None:
        citation_count = base.citation_count
    else:
        citation_count = max(base.citation_count, other.citation_count)

    merged_excerpts = dict(base.section_excerpts)
    for k, v in other.section_excerpts.items():
        if k not in merged_excerpts or len(v) > len(merged_excerpts[k]):
            merged_excerpts[k] = v

    return PaperRecord(
        paper_id=base.paper_id,
        title=base.title if len(base.title) >= len(other.title) else other.title,
        abstract=abstract,
        year=base.year or other.year,
        published_date=published_date,
        venue=base.venue or other.venue,
        url=base.url or other.url,
        doi=base.doi or other.doi,
        arxiv_id=base.arxiv_id or other.arxiv_id,
        authors=_merge_authors(base.authors, other.authors),
        concepts=list(dict.fromkeys([*base.concepts, *other.concepts])),
        referenced_ids=list(dict.fromkeys([*base.referenced_ids, *other.referenced_ids])),
        citation_count=citation_count,
        section_excerpts=merged_excerpts,
    )


def deduplicate_and_merge_papers(papers: list[PaperRecord]) -> list[PaperRecord]:
    """Deduplicate papers across sources by DOI, arXiv ID, or normalized title and merge fields."""
    merged: list[PaperRecord] = []
    doi_idx: dict[str, int] = {}
    arxiv_idx: dict[str, int] = {}
    title_idx: dict[str, int] = {}

    for paper in papers:
        d_key = normalize_doi(paper.doi)
        a_key = normalize_arxiv_id(paper.arxiv_id)
        t_key = normalize_title(paper.title)

        match_pos: int | None = None
        if d_key and d_key in doi_idx:
            match_pos = doi_idx[d_key]
        elif a_key and a_key in arxiv_idx:
            match_pos = arxiv_idx[a_key]
        elif t_key and t_key in title_idx:
            match_pos = title_idx[t_key]

        if match_pos is None:
            pos = len(merged)
            merged.append(paper)
        else:
            pos = match_pos
            merged[pos] = _merge_two_records(merged[pos], paper)

        cur = merged[pos]
        for key, mapping in (
            (normalize_doi(cur.doi), doi_idx),
            (normalize_arxiv_id(cur.arxiv_id), arxiv_idx),
            (normalize_title(cur.title), title_idx),
        ):
            if key:
                mapping[key] = pos

    return merged


class UnifiedLiteratureClient:
    """Async multi-source academic & GitHub retrieval client with SQLite cache and cutoff firewall."""

    def __init__(
        self,
        config: LiteratureConfig | None = None,
        *,
        cache: SQLiteCache | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 20.0,
        fetch_ar5iv: bool = False,
        retry_base_delay: float = 0.5,
    ) -> None:
        self.config = config or LiteratureConfig()
        self.cache = cache
        self._external_http_client = http_client
        self._owned_http_client: httpx.AsyncClient | None = None
        self.timeout = timeout
        self.fetch_ar5iv = fetch_ar5iv
        self.retry_base_delay = retry_base_delay
        self._http_semaphores: dict[int, asyncio.Semaphore] = {}

    def _get_http_semaphore(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = self._http_semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(4)
            self._http_semaphores[loop_id] = sem
        return sem

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._external_http_client is not None:
            return self._external_http_client
        if self._owned_http_client is None:
            headers = {"User-Agent": "IdeaKit/1.0.0 (https://github.com/Laip11/IdeaKit)"}
            try:
                self._owned_http_client = httpx.AsyncClient(
                    timeout=self.timeout,
                    follow_redirects=True,
                    headers=headers,
                )
            except ImportError:
                logger.warning("Proxy dependency missing (e.g., socksio); falling back to trust_env=False.")
                self._owned_http_client = httpx.AsyncClient(
                    timeout=self.timeout,
                    follow_redirects=True,
                    headers=headers,
                    trust_env=False,
                )
        return self._owned_http_client

    def _resolve_cutoff(self, cutoff_date: str | None) -> str | None:
        return cutoff_date if cutoff_date is not None else self.config.cutoff_date

    def _cache_get(self, key_obj: dict[str, Any]) -> Any | None:
        if self.cache is not None and self.cache.is_available:
            return self.cache.get("literature_cache", key_obj)
        return None

    def _cache_set(self, key_obj: dict[str, Any], value: Any) -> None:
        if self.cache is not None and self.cache.is_available:
            self.cache.set("literature_cache", key_obj, value)

    async def search_openalex(
        self,
        query: str,
        *,
        limit: int = 10,
        cutoff_date: str | None = None,
    ) -> list[PaperRecord]:
        """Search OpenAlex works, reconstructing inverted-index abstracts and extracting concepts/refs."""
        effective_cutoff = self._resolve_cutoff(cutoff_date)
        cache_key = {
            "source": "openalex",
            "query": query,
            "limit": limit,
            "cutoff_date": effective_cutoff,
        }
        cached = self._cache_get(cache_key)
        if isinstance(cached, list):
            return apply_temporal_firewall(
                [PaperRecord.model_validate(item) for item in cached],
                effective_cutoff,
            )

        client = self._get_http_client()
        params: dict[str, Any] = {
            "search": query,
            "per-page": max(1, min(limit, 200)),
        }
        if self.config.openalex_mailto:
            params["mailto"] = self.config.openalex_mailto
        if effective_cutoff:
            params["filter"] = f"to_publication_date:{effective_cutoff}"

        payload: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                async with self._get_http_semaphore():
                    resp = await client.get("https://api.openalex.org/works", params=params)
                if resp.status_code == 429:
                    if attempt < 2:
                        retry_after = resp.headers.get("Retry-After")
                        delay = self.retry_base_delay * (2**attempt)
                        if retry_after and retry_after.isdigit():
                            delay = min(float(retry_after), self.retry_base_delay * 4)
                        await asyncio.sleep(delay)
                        continue
                    logger.warning("OpenAlex rate-limited (429) for query '%s'; degrading cleanly.", query)
                    return []
                resp.raise_for_status()
                payload = resp.json()
                break
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("OpenAlex search failed for query '%s': %s", query, exc)
                return []

        if payload is None:
            return []

        records: list[PaperRecord] = []
        for item in payload.get("results") or []:
            raw_id = str(item.get("id") or "")
            paper_id = raw_id.rsplit("/", 1)[-1] if raw_id else f"oa_{len(records)}"
            title = str(item.get("display_name") or item.get("title") or "").strip()
            if not title:
                continue

            abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            pub_date = item.get("publication_date")
            year = item.get("publication_year")
            doi = normalize_doi(str(item.get("doi") or ""))

            ids_obj = item.get("ids") or {}
            arxiv_raw = str(ids_obj.get("arxiv") or "")
            arxiv_id = normalize_arxiv_id(arxiv_raw)

            primary_loc = item.get("primary_location") or {}
            source_obj = primary_loc.get("source") or {}
            venue = str(source_obj.get("display_name") or "")
            url = str(primary_loc.get("landing_page_url") or raw_id or "")

            authors: list[AuthorProfile] = []
            for authorship in item.get("authorships") or []:
                author_obj = authorship.get("author") or {}
                name = str(author_obj.get("display_name") or "").strip()
                if not name:
                    continue
                author_raw_id = str(author_obj.get("id") or "")
                author_id = author_raw_id.rsplit("/", 1)[-1] if author_raw_id else ""
                institutions = authorship.get("institutions") or []
                affiliation = str(institutions[0].get("display_name") or "") if institutions else ""
                authors.append(
                    AuthorProfile(
                        author_id=author_id,
                        name=name,
                        affiliation=affiliation,
                    )
                )

            concepts = [
                str(c.get("display_name")).strip()
                for c in (item.get("concepts") or [])
                if c.get("display_name")
            ]
            referenced_ids = [
                str(ref).rsplit("/", 1)[-1]
                for ref in (item.get("referenced_works") or [])
                if ref
            ]
            raw_citations = item.get("cited_by_count")
            citation_count = int(raw_citations) if raw_citations is not None else None

            records.append(
                PaperRecord(
                    paper_id=paper_id,
                    title=title,
                    abstract=abstract,
                    year=int(year) if year is not None else None,
                    published_date=str(pub_date) if pub_date else None,
                    venue=venue,
                    url=url,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    authors=authors,
                    concepts=concepts,
                    referenced_ids=referenced_ids,
                    citation_count=citation_count,
                )
            )

        firewalled = apply_temporal_firewall(records, effective_cutoff)[:limit]
        self._cache_set(cache_key, [r.model_dump() for r in firewalled])
        return firewalled

    async def search_semantic_scholar(
        self,
        query: str,
        *,
        limit: int = 10,
        cutoff_date: str | None = None,
    ) -> list[PaperRecord]:
        """Search Semantic Scholar Graph API with optional API key and graceful 429 backoff."""
        effective_cutoff = self._resolve_cutoff(cutoff_date)
        cache_key = {
            "source": "semantic_scholar",
            "query": query,
            "limit": limit,
            "cutoff_date": effective_cutoff,
        }
        cached = self._cache_get(cache_key)
        if isinstance(cached, list):
            return apply_temporal_firewall(
                [PaperRecord.model_validate(item) for item in cached],
                effective_cutoff,
            )

        client = self._get_http_client()
        headers: dict[str, str] = {}
        api_key = os.environ.get(self.config.semantic_scholar_api_key_env, "").strip()
        if api_key:
            headers["x-api-key"] = api_key

        params: dict[str, Any] = {
            "query": query,
            "limit": max(1, min(limit, 100)),
            "fields": (
                "paperId,title,abstract,year,publicationDate,venue,url,"
                "externalIds,authors,citationCount,fieldsOfStudy,references"
            ),
        }
        if effective_cutoff:
            params["publicationDateOrYear"] = f":{effective_cutoff}"

        payload: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                async with self._get_http_semaphore():
                    resp = await client.get(
                        "https://api.semanticscholar.org/graph/v1/paper/search",
                        params=params,
                        headers=headers,
                    )
                if resp.status_code == 429:
                    if attempt < 2:
                        retry_after = resp.headers.get("Retry-After")
                        delay = self.retry_base_delay * (2**attempt)
                        if retry_after and retry_after.isdigit():
                            delay = min(float(retry_after), self.retry_base_delay * 4)
                        await asyncio.sleep(delay)
                        continue
                    logger.warning("Semantic Scholar rate-limited (429) for query '%s'; degrading cleanly.", query)
                    return []
                resp.raise_for_status()
                payload = resp.json()
                break
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("Semantic Scholar search failed for query '%s': %s", query, exc)
                return []

        if payload is None:
            return []

        records: list[PaperRecord] = []
        for item in payload.get("data") or []:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            ext_ids = item.get("externalIds") or {}
            doi = normalize_doi(str(ext_ids.get("DOI") or ""))
            arxiv_id = normalize_arxiv_id(str(ext_ids.get("ArXiv") or ""))

            authors = [
                AuthorProfile(
                    author_id=str(a.get("authorId") or ""),
                    name=str(a.get("name") or "").strip(),
                )
                for a in (item.get("authors") or [])
                if a.get("name")
            ]
            concepts = [str(f).strip() for f in (item.get("fieldsOfStudy") or []) if f]
            referenced_ids = [
                str(r.get("paperId"))
                for r in (item.get("references") or [])
                if isinstance(r, dict) and r.get("paperId")
            ]
            raw_citations = item.get("citationCount")
            citation_count = int(raw_citations) if raw_citations is not None else None
            year = item.get("year")

            records.append(
                PaperRecord(
                    paper_id=str(item.get("paperId") or f"s2_{len(records)}"),
                    title=title,
                    abstract=str(item.get("abstract") or "").strip(),
                    year=int(year) if year is not None else None,
                    published_date=item.get("publicationDate"),
                    venue=str(item.get("venue") or ""),
                    url=str(item.get("url") or ""),
                    doi=doi,
                    arxiv_id=arxiv_id,
                    authors=authors,
                    concepts=concepts,
                    referenced_ids=referenced_ids,
                    citation_count=citation_count,
                )
            )

        firewalled = apply_temporal_firewall(records, effective_cutoff)[:limit]
        self._cache_set(cache_key, [r.model_dump() for r in firewalled])
        return firewalled

    async def fetch_ar5iv_sections(self, arxiv_id: str) -> dict[str, str]:
        """Fetch Ar5iv HTML for an arXiv paper and extract key section excerpts; returns {} on error."""
        clean_id = normalize_arxiv_id(arxiv_id)
        if not clean_id:
            return {}
        client = self._get_http_client()
        url = f"https://ar5iv.labs.arxiv.org/html/{clean_id}"
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return {}
            return parse_ar5iv_sections(resp.text)
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            logger.debug("Ar5iv fetch failed for %s: %s", clean_id, exc)
            return {}

    async def search_arxiv(
        self,
        query: str,
        *,
        limit: int = 10,
        cutoff_date: str | None = None,
        include_ar5iv: bool | None = None,
    ) -> list[PaperRecord]:
        """Search arXiv Atom API with optional Ar5iv HTML section extraction guarded by `cutoff_date`."""
        effective_cutoff = self._resolve_cutoff(cutoff_date)
        should_fetch_ar5iv = self.fetch_ar5iv if include_ar5iv is None else include_ar5iv
        cache_key = {
            "source": "arxiv",
            "query": query,
            "limit": limit,
            "cutoff_date": effective_cutoff,
            "include_ar5iv": should_fetch_ar5iv,
        }
        cached = self._cache_get(cache_key)
        if isinstance(cached, list):
            return apply_temporal_firewall(
                [PaperRecord.model_validate(item) for item in cached],
                effective_cutoff,
            )

        client = self._get_http_client()
        max_fetch = min(100, max(limit * 5, 25)) if effective_cutoff else max(1, min(limit, 100))
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_fetch,
        }
        try:
            async with self._get_http_semaphore():
                resp = await client.get("https://export.arxiv.org/api/query", params=params)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except (httpx.HTTPError, ET.ParseError, ValueError, TypeError) as exc:
            logger.warning("arXiv search failed for query '%s': %s", query, exc)
            return []

        records: list[PaperRecord] = []
        ar5iv_tasks: list[tuple[int, str]] = []

        for entry in root.findall("atom:entry", _ATOM_NS):
            raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
            arxiv_id = normalize_arxiv_id(raw_id)
            title = _WHITESPACE_RE.sub(
                " ",
                (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or ""),
            ).strip()
            if not title:
                continue
            abstract = _WHITESPACE_RE.sub(
                " ",
                (entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or ""),
            ).strip()

            published_raw = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "").strip()
            updated_raw = (entry.findtext("atom:updated", default="", namespaces=_ATOM_NS) or "").strip()
            pub_date = _extract_date_prefix(published_raw)
            updated_date = _extract_date_prefix(updated_raw)
            year = int(pub_date[:4]) if pub_date and len(pub_date) >= 4 else None

            if effective_cutoff and not is_within_cutoff(pub_date, year, effective_cutoff):
                continue

            authors = [
                AuthorProfile(name=(a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").strip())
                for a in entry.findall("atom:author", _ATOM_NS)
                if (a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").strip()
            ]
            concepts = [
                str(cat.attrib.get("term") or "").strip()
                for cat in entry.findall("atom:category", _ATOM_NS)
                if cat.attrib.get("term")
            ]
            doi = normalize_doi(entry.findtext("arxiv:doi", default="", namespaces=_ATOM_NS) or "")

            rec = PaperRecord(
                paper_id=f"arxiv:{arxiv_id}" if arxiv_id else f"arxiv_{len(records)}",
                title=title,
                abstract=abstract,
                year=year,
                published_date=pub_date,
                venue="arXiv",
                url=raw_id,
                doi=doi,
                arxiv_id=arxiv_id,
                authors=authors,
                concepts=concepts,
                citation_count=None,
            )
            idx = len(records)
            records.append(rec)

            # Temporal Firewall Rule 3: block Ar5iv full-text if updated revision is after cutoff_date
            if should_fetch_ar5iv and arxiv_id:
                revision_safe = (
                    effective_cutoff is None
                    or (updated_date is not None and is_within_cutoff(updated_date, None, effective_cutoff))
                )
                if revision_safe:
                    ar5iv_tasks.append((idx, arxiv_id))

        if ar5iv_tasks:
            excerpts_list = await asyncio.gather(
                *(self.fetch_ar5iv_sections(aid) for _, aid in ar5iv_tasks)
            )
            for (idx, _), excerpts in zip(ar5iv_tasks, excerpts_list):
                if excerpts:
                    records[idx] = records[idx].model_copy(update={"section_excerpts": excerpts})

        firewalled = apply_temporal_firewall(records, effective_cutoff)[:limit]
        self._cache_set(cache_key, [r.model_dump() for r in firewalled])
        return firewalled

    async def search_github(
        self,
        query: str,
        *,
        limit: int = 10,
        cutoff_date: str | None = None,
    ) -> list[GitHubRepoSummary]:
        """Search GitHub repositories with optional token and `cutoff_date` created/pushed qualifiers."""
        effective_cutoff = self._resolve_cutoff(cutoff_date)
        cache_key = {
            "source": "github",
            "query": query,
            "limit": limit,
            "cutoff_date": effective_cutoff,
        }
        cached = self._cache_get(cache_key)
        if isinstance(cached, list):
            repos = [GitHubRepoSummary.model_validate(item) for item in cached]
            if effective_cutoff:
                repos = [r.model_copy(update={"stars": None}) for r in repos]
            return repos

        client = self._get_http_client()
        headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
        token = os.environ.get(self.config.github_token_env, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        effective_query = query.strip()
        if effective_cutoff:
            effective_query = (
                f"{effective_query} created:<={effective_cutoff} pushed:<={effective_cutoff}"
            ).strip()

        params = {
            "q": effective_query,
            "per_page": max(1, min(limit, 100)),
        }
        try:
            async with self._get_http_semaphore():
                resp = await client.get(
                    "https://api.github.com/search/repositories",
                    params=params,
                    headers=headers,
                )
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            logger.warning("GitHub search failed for query '%s': %s", query, exc)
            return []

        repos: list[GitHubRepoSummary] = []
        for item in payload.get("items") or []:
            created_at = _extract_date_prefix(item.get("created_at"))
            pushed_at = _extract_date_prefix(item.get("pushed_at"))
            if effective_cutoff:
                if not is_within_cutoff(created_at, None, effective_cutoff):
                    continue
                if pushed_at and not is_within_cutoff(pushed_at, None, effective_cutoff):
                    continue

            stars_val = item.get("stargazers_count")
            repos.append(
                GitHubRepoSummary(
                    full_name=str(item.get("full_name") or ""),
                    description=str(item.get("description") or ""),
                    url=str(item.get("html_url") or ""),
                    language=str(item.get("language") or ""),
                    topics=[str(t) for t in (item.get("topics") or []) if t],
                    stars=None if effective_cutoff else (int(stars_val) if stars_val is not None else None),
                    created_at=item.get("created_at"),
                    pushed_at=item.get("pushed_at"),
                )
            )

        repos = repos[:limit]
        self._cache_set(cache_key, [r.model_dump() for r in repos])
        return repos

    async def search_papers(
        self,
        query: str,
        *,
        limit_per_source: int = 10,
        sources: list[str] | None = None,
        cutoff_date: str | None = None,
        include_ar5iv: bool | None = None,
    ) -> list[PaperRecord]:
        """Concurrently search configured academic sources, deduplicate/merge, and enforce cutoff."""
        effective_cutoff = self._resolve_cutoff(cutoff_date)
        active_sources = sources if sources is not None else list(self.config.sources)

        tasks: list[Any] = []
        for src in active_sources:
            if src == "openalex":
                tasks.append(self.search_openalex(query, limit=limit_per_source, cutoff_date=effective_cutoff))
            elif src == "semantic_scholar":
                tasks.append(
                    self.search_semantic_scholar(query, limit=limit_per_source, cutoff_date=effective_cutoff)
                )
            elif src == "arxiv":
                tasks.append(
                    self.search_arxiv(
                        query,
                        limit=limit_per_source,
                        cutoff_date=effective_cutoff,
                        include_ar5iv=include_ar5iv,
                    )
                )

        if not tasks:
            return []

        per_source_results = await asyncio.gather(*tasks)
        all_papers: list[PaperRecord] = []
        for batch in per_source_results:
            all_papers.extend(batch)

        merged = deduplicate_and_merge_papers(all_papers)
        return apply_temporal_firewall(merged, effective_cutoff)

    async def aclose(self) -> None:
        """Close the internally managed httpx.AsyncClient, if any."""
        if self._owned_http_client is not None:
            await self._owned_http_client.aclose()
            self._owned_http_client = None
