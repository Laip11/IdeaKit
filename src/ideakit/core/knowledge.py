"""Four zero-heavy-infra in-memory knowledge structures unifying all 16 open-source methods."""

from __future__ import annotations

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


class ScholarPaperEdge(BaseModel):
    """Bipartite link between a researcher node and a paper node."""

    author_id: str
    paper_id: str
    role: str = "author"


class ScholarGraph(BaseModel):
    """Structure D: Real-time scholar persona & bipartite community graph (VirSci & ResearchTown)."""

    scholars: dict[str, AuthorProfile] = Field(default_factory=dict)
    bipartite_edges: list[ScholarPaperEdge] = Field(default_factory=list)


class KnowledgeWorkspace(BaseModel):
    """Unified container holding all four on-demand knowledge representations."""

    paper_pool: PaperPool = Field(default_factory=PaperPool)
    citation_chains: list[CitationChain] = Field(default_factory=list)
    concept_graph: ConceptGraph = Field(default_factory=ConceptGraph)
    scholar_graph: ScholarGraph = Field(default_factory=ScholarGraph)
