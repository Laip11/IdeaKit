"""Four zero-heavy-infra in-memory knowledge structures unifying all 16 open-source methods."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

from pydantic import BaseModel, Field

from ideakit.core.schema import AuthorProfile, EmpiricalObservation, PaperRecord


class PaperPool(BaseModel):
    """Structure A: Flat literature & empirical observation pool (Stanford, AI-Scientist, MOOSE, NOVA, HypoRefine)."""

    papers: dict[str, PaperRecord] = Field(default_factory=dict)
    observations: list[EmpiricalObservation] = Field(default_factory=list)

    def add_papers(self, records: list[PaperRecord]) -> None:
        for r in records:
            self.papers[r.paper_id] = r

    def all_papers(self) -> list[PaperRecord]:
        return list(self.papers.values())

    @classmethod
    def from_papers(
        cls,
        records: list[PaperRecord],
        observations: list[EmpiricalObservation] | None = None,
    ) -> PaperPool:
        pool = cls(observations=list(observations or []))
        pool.add_papers(records)
        return pool

    def get(self, paper_id: str) -> PaperRecord | None:
        return self.papers.get(paper_id)

    def filter_by_year(
        self,
        min_year: int | None = None,
        max_year: int | None = None,
    ) -> list[PaperRecord]:
        result: list[PaperRecord] = []
        for paper in self.papers.values():
            if paper.year is None:
                continue
            if min_year is not None and paper.year < min_year:
                continue
            if max_year is not None and paper.year > max_year:
                continue
            result.append(paper)
        return result

    def filter_by_concept(self, concept: str) -> list[PaperRecord]:
        needle = concept.strip().lower()
        if not needle:
            return []
        return [
            p
            for p in self.papers.values()
            if any(needle in c.lower() for c in p.concepts)
        ]


class CitationChainLink(BaseModel):
    """One chronological step along an evolutionary literature chain."""

    paper_id: str
    title: str
    year: int | None = None
    problem_addressed: str = ""
    key_mechanism: str = ""
    remaining_gap: str = ""


class CitationChain(BaseModel):
    """Structure B: Bidirectional progressive literature chain (replaces CoI-Agent's Java GROBID dependency)."""

    anchor_paper_id: str = ""
    links: list[CitationChainLink] = Field(default_factory=list)
    synthesized_trend: str = ""
    extrapolated_future_direction: str = ""

    @classmethod
    def build_from_papers(
        cls,
        papers: list[PaperRecord],
        anchor_paper_id: str | None = None,
        max_links: int = 12,
    ) -> CitationChain:
        """Build a chronological citation/evolution chain skeleton from a list of papers."""
        if not papers:
            return cls(anchor_paper_id=anchor_paper_id or "")

        by_id: dict[str, PaperRecord] = {p.paper_id: p for p in papers}
        in_degree: dict[str, int] = defaultdict(int)
        for p in papers:
            for ref in p.referenced_ids:
                if ref in by_id and ref != p.paper_id:
                    in_degree[ref] += 1

        # Determine anchor paper: explicit, most-referenced inside pool, or latest paper
        resolved_anchor = anchor_paper_id if anchor_paper_id in by_id else ""
        if not resolved_anchor:
            resolved_anchor = max(
                papers,
                key=lambda p: (
                    in_degree.get(p.paper_id, 0),
                    len([r for r in p.referenced_ids if r in by_id]),
                    p.year or 0,
                ),
            ).paper_id

        # Prioritize papers linked to the anchor via citations, then fill chronologically
        anchor_paper = by_id[resolved_anchor]
        connected_ids: set[str] = {resolved_anchor}
        for ref in anchor_paper.referenced_ids:
            if ref in by_id:
                connected_ids.add(ref)
        for p in papers:
            if resolved_anchor in p.referenced_ids:
                connected_ids.add(p.paper_id)

        connected = [by_id[pid] for pid in connected_ids]
        others = [p for p in papers if p.paper_id not in connected_ids]

        def _chrono_key(p: PaperRecord) -> tuple[int, str, str]:
            return (p.year if p.year is not None else 9999, p.published_date or "", p.title.lower())

        connected.sort(key=_chrono_key)
        others.sort(key=_chrono_key)

        ordered = (connected + others)[: max(1, max_links)]
        ordered.sort(key=_chrono_key)

        links: list[CitationChainLink] = []
        for p in ordered:
            intro_or_abs = (p.section_excerpts.get("introduction") or p.abstract or "").strip()
            method_or_abs = (p.section_excerpts.get("method") or p.abstract or "").strip()
            limit_text = (p.section_excerpts.get("limitations") or "").strip()

            first_sentence = intro_or_abs.split(".")[0].strip() if intro_or_abs else p.title
            links.append(
                CitationChainLink(
                    paper_id=p.paper_id,
                    title=p.title,
                    year=p.year,
                    problem_addressed=first_sentence[:300],
                    key_mechanism=method_or_abs[:350],
                    remaining_gap=limit_text[:300],
                )
            )

        years = [lnk.year for lnk in links if lnk.year is not None]
        span = f"{min(years)}-{max(years)}" if years else "undated"
        trend = (
            f"Chronological chain of {len(links)} papers ({span}) anchored at '{by_id[resolved_anchor].title}': "
            + " -> ".join(f"{lnk.title} ({lnk.year or '?'})" for lnk in links)
        )
        return cls(
            anchor_paper_id=resolved_anchor,
            links=links,
            synthesized_trend=trend,
        )


class ConceptEdge(BaseModel):
    """Weighted co-occurrence or semantic bridge between two scientific concepts/entities."""

    source: str
    target: str
    weight: float = 1.0
    relation: str = "co_occurs_with"
    supporting_paper_ids: list[str] = Field(default_factory=list)


class ConceptGraph(BaseModel):
    """Structure C: On-demand concept & entity co-occurrence graph (ResearchAgent, SciMON, SciMuse, SciAgents, SciPIP)."""

    concepts: set[str] = Field(default_factory=set)
    edges: list[ConceptEdge] = Field(default_factory=list)

    def add_edge(
        self,
        source: str,
        target: str,
        weight: float = 1.0,
        relation: str = "co_occurs_with",
        paper_ids: list[str] | None = None,
    ) -> None:
        s, t = source.strip(), target.strip()
        if not s or not t or s == t:
            return
        self.concepts.add(s)
        self.concepts.add(t)
        self.edges.append(
            ConceptEdge(
                source=s,
                target=t,
                weight=weight,
                relation=relation,
                supporting_paper_ids=paper_ids or [],
            )
        )

    def populate_from_papers(
        self,
        papers: list[PaperRecord],
        *,
        min_cooccurrence: int = 1,
        max_concepts_per_paper: int = 12,
    ) -> ConceptGraph:
        """Populate concept nodes and co-occurrence edges from paper concept lists."""
        pair_counts: dict[tuple[str, str], float] = defaultdict(float)
        pair_papers: dict[tuple[str, str], list[str]] = defaultdict(list)

        for paper in papers:
            unique_concepts = list(
                dict.fromkeys(c.strip() for c in paper.concepts if c and c.strip())
            )[:max_concepts_per_paper]
            for c in unique_concepts:
                self.concepts.add(c)
            for a, b in combinations(sorted(unique_concepts), 2):
                pair = (a, b)
                pair_counts[pair] += 1.0
                if paper.paper_id not in pair_papers[pair]:
                    pair_papers[pair].append(paper.paper_id)

        existing_index: dict[tuple[str, str, str], int] = {
            (min(e.source, e.target), max(e.source, e.target), e.relation): idx
            for idx, e in enumerate(self.edges)
        }
        for (a, b), count in pair_counts.items():
            if count < min_cooccurrence:
                continue
            key = (a, b, "co_occurs_with")
            if key in existing_index:
                edge = self.edges[existing_index[key]]
                edge.weight += count
                edge.supporting_paper_ids = list(
                    dict.fromkeys([*edge.supporting_paper_ids, *pair_papers[(a, b)]])
                )
            else:
                self.add_edge(
                    a,
                    b,
                    weight=count,
                    relation="co_occurs_with",
                    paper_ids=pair_papers[(a, b)],
                )
        return self

    @classmethod
    def build_from_papers(
        cls,
        papers: list[PaperRecord],
        *,
        min_cooccurrence: int = 1,
        max_concepts_per_paper: int = 12,
    ) -> ConceptGraph:
        """Create and populate a ConceptGraph directly from papers."""
        return cls().populate_from_papers(
            papers,
            min_cooccurrence=min_cooccurrence,
            max_concepts_per_paper=max_concepts_per_paper,
        )

    def neighbors(self, concept: str) -> list[tuple[str, float]]:
        """Return neighboring concepts and aggregated edge weights sorted descending."""
        target = concept.strip()
        weights: dict[str, float] = defaultdict(float)
        for edge in self.edges:
            if edge.source == target:
                weights[edge.target] += edge.weight
            elif edge.target == target:
                weights[edge.source] += edge.weight
        return sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))

    def find_bridging_concept_pairs(
        self,
        top_k: int = 10,
        max_direct_weight: float = 0.0,
    ) -> list[tuple[str, str, float]]:
        """Identify cross-cluster / low-cooccurrence concept pairs linked via shared bridges."""
        if len(self.concepts) < 2:
            return []

        adj: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for edge in self.edges:
            adj[edge.source][edge.target] += edge.weight
            adj[edge.target][edge.source] += edge.weight

        deg: dict[str, float] = {
            c: sum(adj[c].values()) for c in self.concepts
        }
        nodes = sorted(self.concepts)
        candidates: list[tuple[str, str, float]] = []

        for i in range(len(nodes)):
            u = nodes[i]
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                direct_w = adj[u].get(v, 0.0)
                if direct_w > max_direct_weight:
                    continue
                common = set(adj[u].keys()) & set(adj[v].keys())
                if common:
                    bridge_raw = sum(min(adj[u][m], adj[v][m]) for m in common)
                    denom = math.sqrt(max(deg[u], 1.0) * max(deg[v], 1.0))
                    score = bridge_raw / denom
                    # Penalize pairs that already have weak direct co-occurrence vs zero direct co-occurrence
                    if direct_w > 0:
                        score /= 1.0 + direct_w
                    candidates.append((u, v, float(score)))
                elif deg[u] > 0 and deg[v] > 0:
                    # Disconnected cluster pair: offer low-priority cross-component bridge potential
                    score = 0.05 / math.sqrt(deg[u] * deg[v])
                    candidates.append((u, v, float(score)))

        if not candidates and len(nodes) >= 2:
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    candidates.append((nodes[i], nodes[j], 0.01))
                    if len(candidates) >= top_k:
                        break
                if len(candidates) >= top_k:
                    break

        candidates.sort(key=lambda item: (-item[2], item[0], item[1]))
        return candidates[:top_k]


class ScholarPaperEdge(BaseModel):
    """Bipartite link between a researcher node and a paper node."""

    author_id: str
    paper_id: str
    role: str = "author"


class ScholarGraph(BaseModel):
    """Structure D: Real-time scholar persona & bipartite community graph (VirSci & ResearchTown)."""

    scholars: dict[str, AuthorProfile] = Field(default_factory=dict)
    bipartite_edges: list[ScholarPaperEdge] = Field(default_factory=list)

    def populate_from_papers(self, papers: list[PaperRecord]) -> ScholarGraph:
        """Extract scholar profiles and scholar-paper bipartite links from papers."""
        existing_links = {(e.author_id, e.paper_id, e.role) for e in self.bipartite_edges}

        for paper in papers:
            for idx, author in enumerate(paper.authors):
                name = author.name.strip()
                if not name:
                    continue
                aid = author.author_id.strip() or f"name:{name.lower()}"
                role = "first_author" if idx == 0 else "author"

                if aid not in self.scholars:
                    self.scholars[aid] = AuthorProfile(
                        author_id=aid,
                        name=name,
                        affiliation=author.affiliation,
                        research_topics=list(dict.fromkeys([*author.research_topics, *paper.concepts])),
                        representative_titles=list(
                            dict.fromkeys([*author.representative_titles, paper.title])
                        ),
                    )
                else:
                    existing = self.scholars[aid]
                    if not existing.affiliation and author.affiliation:
                        existing.affiliation = author.affiliation
                    existing.research_topics = list(
                        dict.fromkeys([*existing.research_topics, *author.research_topics, *paper.concepts])
                    )
                    existing.representative_titles = list(
                        dict.fromkeys([*existing.representative_titles, *author.representative_titles, paper.title])
                    )

                link_key = (aid, paper.paper_id, role)
                if link_key not in existing_links:
                    existing_links.add(link_key)
                    self.bipartite_edges.append(
                        ScholarPaperEdge(author_id=aid, paper_id=paper.paper_id, role=role)
                    )
        return self

    @classmethod
    def build_from_papers(cls, papers: list[PaperRecord]) -> ScholarGraph:
        """Create and populate a ScholarGraph directly from papers."""
        return cls().populate_from_papers(papers)

    def papers_by_scholar(self, author_id: str) -> list[str]:
        return list(dict.fromkeys(e.paper_id for e in self.bipartite_edges if e.author_id == author_id))

    def scholars_of_paper(self, paper_id: str) -> list[str]:
        return list(dict.fromkeys(e.author_id for e in self.bipartite_edges if e.paper_id == paper_id))

    def coauthors(self, author_id: str) -> list[str]:
        authored = set(self.papers_by_scholar(author_id))
        coauthor_ids: list[str] = []
        for pid in authored:
            for sid in self.scholars_of_paper(pid):
                if sid != author_id and sid not in coauthor_ids:
                    coauthor_ids.append(sid)
        return coauthor_ids


class KnowledgeWorkspace(BaseModel):
    """Unified container holding all four on-demand knowledge representations."""

    paper_pool: PaperPool = Field(default_factory=PaperPool)
    citation_chains: list[CitationChain] = Field(default_factory=list)
    concept_graph: ConceptGraph = Field(default_factory=ConceptGraph)
    scholar_graph: ScholarGraph = Field(default_factory=ScholarGraph)

    def populate_from_papers(
        self,
        papers: list[PaperRecord],
        *,
        build_chain: bool = True,
        build_concepts: bool = True,
        build_scholars: bool = True,
        anchor_paper_id: str | None = None,
    ) -> KnowledgeWorkspace:
        """Populate PaperPool and requested derived knowledge structures in one call."""
        self.paper_pool.add_papers(papers)
        all_records = self.paper_pool.all_papers()
        if build_chain and all_records:
            self.citation_chains.append(
                CitationChain.build_from_papers(all_records, anchor_paper_id=anchor_paper_id)
            )
        if build_concepts:
            self.concept_graph.populate_from_papers(papers)
        if build_scholars:
            self.scholar_graph.populate_from_papers(papers)
        return self
