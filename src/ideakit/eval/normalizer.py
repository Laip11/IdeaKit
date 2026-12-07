"""Canonical five-field card normalizer mitigating length and formatting bias in LLM judges."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel

from ideakit.core.schema import CSResearchProposal, IdeaCard
from ideakit.core.state import IdeationState

_MD_MARKER_RE = re.compile(r"(?:^|\s)(?:#{1,6}\s+|[-*•]\s+)|[*_`~]{1,3}", re.MULTILINE)
_METHOD_TAG_RE = re.compile(
    r"\[(?:method|stanford_ideator|chain_of_ideas|ideaspark|scipip|research_agent|scimon|nova|"
    r"ai_scientist_ideator|hyporefine|moose_hierarchical|iris_mcts|flowpie|ideagent_qd|virsci|"
    r"research_town|scimuse|sciagents|vanilla|bon_rag)[^\]]*\]",
    re.IGNORECASE,
)
_BOILERPLATE_RE = re.compile(
    r"\b(?:groundbreaking|revolutionary|unprecedented|game[- ]changing|paradigm[- ]shifting|"
    r"state[- ]of[- ]the[- ]art\s+breakthrough|world[- ]first|silver\s+bullet|dramatically\s+outperforms?)\b",
    re.IGNORECASE,
)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]+")
_WS_RE = re.compile(r"\s+")


class StyleAuditMetrics(BaseModel):
    """Diagnostics quantifying style stripping and length alignment."""

    original_words: int = 0
    normalized_words: int = 0
    compression_ratio: float = 1.0
    markdown_marker_density: float = 0.0
    stripped_boilerplate_count: int = 0


class NormalizedCardBundle(BaseModel):
    """Anonymized canonical IdeaCard paired with style-audit metrics."""

    card: IdeaCard
    audit: StyleAuditMetrics


class _RewrittenFieldsOutput(BaseModel):
    title: str
    research_question: str
    motivation_and_gap: str
    core_method: str
    experiment_outline: str


def _word_count(text: str) -> int:
    return len(text.split()) if text.strip() else 0


def _truncate_words(text: str, max_words: int) -> str:
    if max_words <= 0:
        return ""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def _clean_text(text: str) -> tuple[str, int, int]:
    """Strip Markdown markers, method tags, emojis, and hype boilerplate; return `(clean, md_hits, hype_hits)`."""
    if not text:
        return "", 0, 0
    md_hits = len(_MD_MARKER_RE.findall(text))
    cleaned = _MD_MARKER_RE.sub(" ", text)
    cleaned, tag_hits = _METHOD_TAG_RE.subn("", cleaned)
    cleaned, hype_hits = _BOILERPLATE_RE.subn("", cleaned)
    cleaned, emoji_hits = _EMOJI_RE.subn("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip(" ,;:-")
    return cleaned, md_hits, tag_hits + hype_hits + emoji_hits


class CanonicalCardNormalizer:
    """Normalize arbitrary IdeaCards or CSResearchProposals into anonymous equal-cap 5-field IdeaCards."""

    def __init__(
        self,
        max_words_per_field: int = 120,
        max_total_words: int = 480,
        use_llm_rewrite: bool = False,
    ) -> None:
        self.max_words_per_field = max(10, max_words_per_field)
        self.max_total_words = max(40, max_total_words)
        self.use_llm_rewrite = use_llm_rewrite

    @staticmethod
    def _extract_raw_fields(item: CSResearchProposal | IdeaCard) -> dict[str, str]:
        if isinstance(item, IdeaCard):
            return {
                "title": item.title,
                "research_question": item.research_question,
                "motivation_and_gap": item.motivation_and_gap,
                "core_method": item.core_method,
                "experiment_outline": item.experiment_outline,
            }

        exp_parts: list[str] = [item.mvp_pilot_experiment]
        if item.datasets_and_metrics:
            exp_parts.append(f"Datasets/Metrics: {', '.join(item.datasets_and_metrics)}")
        if item.strong_baselines:
            exp_parts.append(f"Baselines: {', '.join(item.strong_baselines)}")
        if item.ablation_matrix:
            exp_parts.append(f"Ablations: {', '.join(item.ablation_matrix)}")
        exp_parts.append(f"Compute tier: {item.compute_tier}")
        return {
            "title": item.title,
            "research_question": item.research_question,
            "motivation_and_gap": item.sota_bottleneck_analysis,
            "core_method": item.formal_method_design,
            "experiment_outline": "; ".join(p for p in exp_parts if p and p.strip()),
        }

    def _cap_fields(self, cleaned_fields: dict[str, str]) -> dict[str, str]:
        capped: dict[str, str] = {}
        for k, val in cleaned_fields.items():
            field_cap = min(self.max_words_per_field, 24) if k == "title" else self.max_words_per_field
            capped[k] = _truncate_words(val, field_cap)

        total = sum(_word_count(v) for v in capped.values())
        if total > self.max_total_words and total > 0:
            ratio = self.max_total_words / float(total)
            field_keys = list(capped.keys())
            for k in field_keys:
                wc = _word_count(capped[k])
                if wc > 0:
                    target_wc = max(4 if k != "title" else 3, int(wc * ratio))
                    capped[k] = _truncate_words(capped[k], target_wc)
            # Final strict trim pass if rounding exceeded max_total_words
            while sum(_word_count(v) for v in capped.values()) > self.max_total_words:
                longest_k = max(field_keys, key=lambda fk: _word_count(capped[fk]))
                cur_wc = _word_count(capped[longest_k])
                if cur_wc <= 1:
                    break
                capped[longest_k] = _truncate_words(capped[longest_k], cur_wc - 1)
        return capped

    def normalize(
        self,
        item: CSResearchProposal | IdeaCard,
        *,
        anonymous_id: str | None = None,
    ) -> NormalizedCardBundle:
        """Deterministically anonymize, strip style artifacts, and length-cap an IdeaCard or Proposal."""
        raw_fields = self._extract_raw_fields(item)
        original_words = sum(_word_count(v) for v in raw_fields.values())

        cleaned_fields: dict[str, str] = {}
        total_md_hits = 0
        total_bp_hits = 0
        for key, raw_val in raw_fields.items():
            cleaned, md_hits, bp_hits = _clean_text(raw_val)
            cleaned_fields[key] = cleaned
            total_md_hits += md_hits
            total_bp_hits += bp_hits

        final_fields = self._cap_fields(cleaned_fields)
        normalized_words = sum(_word_count(v) for v in final_fields.values())

        source_id = item.card_id if isinstance(item, IdeaCard) else item.proposal_id
        card_id = anonymous_id or f"anon_{source_id}"
        grounding_ids = (
            list(item.inspiration_paper_ids)
            if isinstance(item, IdeaCard)
            else list(item.grounding_paper_ids)
        )
        card = IdeaCard(
            card_id=card_id,
            title=final_fields["title"],
            research_question=final_fields["research_question"],
            motivation_and_gap=final_fields["motivation_and_gap"],
            core_method=final_fields["core_method"],
            experiment_outline=final_fields["experiment_outline"],
            inspiration_paper_ids=grounding_ids,
        )
        audit = StyleAuditMetrics(
            original_words=original_words,
            normalized_words=normalized_words,
            compression_ratio=round(normalized_words / max(1, original_words), 4),
            markdown_marker_density=round(total_md_hits / max(1, original_words), 4),
            stripped_boilerplate_count=total_bp_hits,
        )
        return NormalizedCardBundle(card=card, audit=audit)

    async def anormalize(
        self,
        item: CSResearchProposal | IdeaCard,
        *,
        state: IdeationState | None = None,
        anonymous_id: str | None = None,
    ) -> NormalizedCardBundle:
        """Normalize with optional LLM style-neutral rewrite when `use_llm_rewrite=True`."""
        bundle = self.normalize(item, anonymous_id=anonymous_id)
        if not self.use_llm_rewrite or state is None:
            return bundle

        runtime = state.get_runtime()
        c = bundle.card
        prompt = (
            "Rewrite the following 5-field research card into neutral, concise academic prose without "
            "promotional adjectives or Markdown formatting, keeping each field under "
            f"{self.max_words_per_field} words:\n"
            f"title: {c.title}\n"
            f"research_question: {c.research_question}\n"
            f"motivation_and_gap: {c.motivation_and_gap}\n"
            f"core_method: {c.core_method}\n"
            f"experiment_outline: {c.experiment_outline}"
        )
        out = await runtime.llm.agenerate_structured(
            [{"role": "user", "content": prompt}],
            _RewrittenFieldsOutput,
            role="cheap",
            state=state,
            step_name="eval_canonical_rewrite",
        )
        rewritten = IdeaCard(
            card_id=c.card_id,
            title=out.title or c.title,
            research_question=out.research_question or c.research_question,
            motivation_and_gap=out.motivation_and_gap or c.motivation_and_gap,
            core_method=out.core_method or c.core_method,
            experiment_outline=out.experiment_outline or c.experiment_outline,
            inspiration_paper_ids=list(c.inspiration_paper_ids),
        )
        capped = self._cap_fields(self._extract_raw_fields(rewritten))
        final_card = rewritten.model_copy(update=capped)
        norm_words = sum(_word_count(v) for v in capped.values())
        audit = bundle.audit.model_copy(
            update={
                "normalized_words": norm_words,
                "compression_ratio": round(norm_words / max(1, bundle.audit.original_words), 4),
            }
        )
        return NormalizedCardBundle(card=final_card, audit=audit)

    def normalize_many(
        self,
        items: Sequence[CSResearchProposal | IdeaCard],
        *,
        prefix: str = "anon",
    ) -> list[NormalizedCardBundle]:
        return [
            self.normalize(item, anonymous_id=f"{prefix}_{idx + 1}")
            for idx, item in enumerate(items)
        ]
