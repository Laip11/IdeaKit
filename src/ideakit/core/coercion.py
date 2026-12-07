"""Shared deterministic Pydantic coercion helpers for handling noisy LLM structured outputs."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

ComputeTier = Literal[
    "consumer_1x24g",
    "lab_2_4x48g",
    "academic_4_8x80g",
    "cluster_multi_node",
]
WinnerChoice = Literal["A", "B", "TIE"]
QuestionStatus = Literal["verified", "doubtful", "falsified"]

_VALID_COMPUTE_TIERS: frozenset[str] = frozenset(
    {"consumer_1x24g", "lab_2_4x48g", "academic_4_8x80g", "cluster_multi_node"}
)
_FRACTION_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*%")
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•]+|\d+[.)])\s+")


def as_clean_str(value: Any, default: str = "") -> str:
    """Safely convert arbitrary LLM JSON values (dict/list/number/None) into a trimmed string."""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [as_clean_str(item) for item in value]
        joined = "; ".join(p for p in parts if p)
        return joined or default
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value).strip() or default
    return str(value).strip() or default


def coerce_str_list(value: Any) -> list[str]:
    """Normalize None, scalar strings, bulleted blocks, or heterogeneous lists into `list[str]`."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if "\n" in stripped:
            lines = [
                _BULLET_PREFIX_RE.sub("", line.strip()).strip()
                for line in stripped.splitlines()
                if line.strip()
            ]
            return [line for line in lines if line]
        return [stripped]
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            cleaned = as_clean_str(item)
            if cleaned:
                out.append(cleaned)
        return out
    cleaned = as_clean_str(value)
    return [cleaned] if cleaned else []


def coerce_bool(value: Any, *, default: bool = False) -> bool:
    """Coerce booleans and common string/numeric truthy or falsy representations."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        if math.isnan(float(value)):
            return default
        return float(value) != 0.0
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "yes", "y", "1", "on", "pass", "passed", "duplicate", "collision"}:
            return True
        if norm in {"false", "no", "n", "0", "off", "none", "null", "clean"}:
            return False
    return default


def _parse_numeric_value(
    value: Any,
    *,
    high: float | None = None,
    allow_rescaling_to_unit: bool = False,
) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    frac = _FRACTION_RE.search(text)
    if frac:
        num = float(frac.group(1))
        den = float(frac.group(2))
        if den > 0.0:
            ratio = num / den
            if high is not None:
                if high <= 1.0:
                    return ratio
                if abs(den - high) <= 1e-6:
                    return num
                return ratio * high
            return ratio

    pct = _PERCENT_RE.search(text)
    if pct:
        pct_val = float(pct.group(1))
        if high is not None and high <= 1.0:
            return pct_val / 100.0
        if high is not None:
            return (pct_val / 100.0) * high
        return pct_val / 100.0

    num_match = _NUMBER_RE.search(text)
    if num_match:
        parsed = float(num_match.group(0))
        if allow_rescaling_to_unit and high is not None and high <= 1.0:
            if 1.0 < parsed <= 10.0:
                return parsed / 10.0
            if 10.0 < parsed <= 100.0:
                return parsed / 100.0
        return parsed

    return None


def coerce_float_in_range(
    value: Any,
    low: float,
    high: float,
    *,
    default: float,
    allow_rescaling_to_unit: bool = False,
) -> float:
    """Parse noisy numeric strings/fractions/percentages and normalize/clamp them into `[low, high]`."""
    parsed = _parse_numeric_value(
        value,
        high=high,
        allow_rescaling_to_unit=allow_rescaling_to_unit,
    )
    if parsed is None:
        return default

    if allow_rescaling_to_unit and high <= 1.0:
        if 1.0 < parsed <= 10.0:
            parsed = parsed / 10.0
        elif 10.0 < parsed <= 100.0:
            parsed = parsed / 100.0
    elif abs(high - 5.0) < 1e-6 and 5.0 < parsed <= 10.0:
        parsed = parsed / 2.0

    return max(low, min(high, float(parsed)))


def coerce_optional_float(
    value: Any,
    *,
    low: float | None = None,
    high: float | None = None,
) -> float | None:
    """Parse an optional float from numbers or strings, returning None if absent/unparseable."""
    if value is None or value == "":
        return None
    parsed = _parse_numeric_value(value, high=high, allow_rescaling_to_unit=(high is not None and high <= 1.0))
    if parsed is None:
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return float(parsed)


def coerce_score_dict(value: Any) -> dict[str, float]:
    """Coerce a dictionary of arbitrary score values into clean `dict[str, float]`."""
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, float] = {}
    for k, v in value.items():
        key = as_clean_str(k)
        if not key:
            continue
        parsed = _parse_numeric_value(v)
        if parsed is not None:
            cleaned[key] = float(parsed)
    return cleaned


def coerce_compute_tier(value: Any) -> ComputeTier:
    """Map arbitrary GPU / cluster hardware strings to the canonical 4 compute tiers."""
    raw = as_clean_str(value).lower()
    if raw in _VALID_COMPUTE_TIERS:
        return raw  # type: ignore[return-value]

    normalized = re.sub(r"[\s\-/]+", "_", raw)
    if normalized in _VALID_COMPUTE_TIERS:
        return normalized  # type: ignore[return-value]

    if any(
        tok in raw
        for tok in (
            "cluster",
            "multi_node",
            "multi-node",
            "multinode",
            "16x",
            "32x",
            "64x",
            "128x",
            "supercomputer",
            "tpu pod",
        )
    ):
        return "cluster_multi_node"
    if any(
        tok in raw
        for tok in (
            "consumer",
            "1x24",
            "24g",
            "24gb",
            "3090",
            "4090",
            "single gpu",
            "1 gpu",
            "1x",
            "low",
            "small",
            "edge",
            "laptop",
            "cpu",
        )
    ):
        return "consumer_1x24g"
    if any(
        tok in raw
        for tok in (
            "lab",
            "2x48",
            "4x48",
            "48g",
            "48gb",
            "a6000",
            "l40",
            "2x",
            "medium",
            "workstation",
        )
    ):
        return "lab_2_4x48g"
    return "academic_4_8x80g"


def coerce_winner(value: Any) -> WinnerChoice:
    """Normalize pairwise judge outputs such as `'Proposal A'`, `'Candidate B'`, or `'Draw'`."""
    raw = as_clean_str(value).upper()
    if not raw:
        return "TIE"
    if raw in {"A", "PROPOSAL A", "CANDIDATE A", "FIRST", "1", "OPTION A"}:
        return "A"
    if raw in {"B", "PROPOSAL B", "CANDIDATE B", "SECOND", "2", "OPTION B"}:
        return "B"
    if any(tok in raw for tok in ("TIE", "DRAW", "EQUAL", "BOTH", "NEITHER")):
        return "TIE"
    if re.search(r"\bA\b", raw) and not re.search(r"\bB\b", raw):
        return "A"
    if re.search(r"\bB\b", raw) and not re.search(r"\bA\b", raw):
        return "B"
    return "TIE"


def coerce_question_status(value: Any) -> QuestionStatus:
    """Normalize TreeReview/POPPER node verification labels."""
    raw = as_clean_str(value).lower()
    if any(tok in raw for tok in ("verified", "pass", "confirm", "valid", "supported", "true")):
        return "verified"
    if any(tok in raw for tok in ("falsified", "refut", "fail", "invalid", "false", "broken", "fatal")):
        return "falsified"
    return "doubtful"
