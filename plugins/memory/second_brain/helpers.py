"""Pure utility functions for the Second Brain memory provider.

Ported from Mercury's src/memory/user-memory.ts helper functions.
All functions are stateless and testable in isolation.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, FrozenSet, List, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_CONFIDENCE: float = 0.55
MERGE_OVERLAP_THRESHOLD: float = 0.74
ACTIVE_SCOPE_TYPES: FrozenSet[str] = frozenset(
    {"goal", "project", "decision", "episode"}
)
MEMORY_TYPES: FrozenSet[str] = frozenset(
    {"identity", "preference", "goal", "project", "habit", "decision",
     "constraint", "relationship", "episode", "reflection"}
)
PREFERRED_PROFILE_TYPES: List[str] = [
    "identity", "preference", "goal", "project", "constraint", "habit",
]
MAX_SUMMARY_LEN: int = 220
MIN_SUMMARY_LEN: int = 12

# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[^a-z0-9一-鿿]+")


def tokenize(text: str) -> List[str]:
    """Lowercase, split on non-alphanumeric, filter len >= 2. CJK grouped into bigrams."""
    import re as _re
    lower = text.lower()
    # Split into segments: Latin/alphanumeric runs vs CJK runs
    segments = _re.split(r'([a-z0-9]+)', lower)
    tokens: list[str] = []
    for seg in segments:
        if not seg:
            continue
        if seg[0].isascii():
            # Latin segment — split further on non-alnum
            for t in seg.split():
                if len(t) >= 2:
                    tokens.append(t)
        else:
            # CJK segment — extract individual CJK chars and form bigrams
            cjk_chars = [c for c in seg if '\u4e00' <= c <= '\u9fff']
            for i in range(len(cjk_chars)):
                if i + 1 < len(cjk_chars):
                    tokens.append(cjk_chars[i] + cjk_chars[i + 1])
                elif len(cjk_chars[i]) >= 2:
                    tokens.append(cjk_chars[i])
    return tokens


def normalize(text: str) -> str:
    """Join tokenized terms into a single normalized string."""
    return " ".join(tokenize(text))


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def overlap_score(a: str, b: str) -> float:
    """Jaccard-like overlap: shared terms / max(|a|, |b|)."""
    a_terms = set(a.split()) if a else set()
    b_terms = set(b.split()) if b else set()
    if not a_terms or not b_terms:
        return 0.0
    overlap = len(a_terms & b_terms)
    return overlap / max(len(a_terms), len(b_terms))


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def generate_id(prefix: str = "mem") -> str:
    """Generate a unique ID: prefix_timestampHex_randomHex6."""
    ts = hex(int(time.time() * 1000))[2:]
    rand = hex(int(time.time() * 1000000) % (16**6))[2:].zfill(6)
    return f"{prefix}_{ts}{rand}"


# ---------------------------------------------------------------------------
# Scope inference
# ---------------------------------------------------------------------------

def infer_scope(memory_type: str) -> str:
    """Active types -> 'active', everything else -> 'durable'."""
    if memory_type in ACTIVE_SCOPE_TYPES:
        return "active"
    return "durable"


# ---------------------------------------------------------------------------
# Summary selection
# ---------------------------------------------------------------------------

def pick_better_summary(existing: str, incoming: str) -> str:
    """Pick incoming if it's longer AND <= 220 chars, else existing."""
    if len(incoming) > len(existing) and len(incoming) <= MAX_SUMMARY_LEN:
        return incoming.strip()
    return existing.strip()


# ---------------------------------------------------------------------------
# Confidence & staleness
# ---------------------------------------------------------------------------

def effective_confidence(
    confidence: float,
    evidence_kind: str,
    scope: str,
    updated_at: int,
) -> float:
    """Compute time-decayed effective confidence."""
    now = int(time.time() * 1000)
    age_days = (now - updated_at) / (1000 * 60 * 60 * 24)
    conf = confidence

    if evidence_kind == "inferred":
        conf -= min(0.2, age_days / 365)
    elif evidence_kind == "manual":
        conf += 0.06
    elif evidence_kind == "direct":
        conf += 0.03

    if scope == "active":
        conf -= min(0.18, age_days / 120)

    return clamp(conf, 0.0, 1.0)


def is_row_stale(scope: str, evidence_kind: str, updated_at: int) -> bool:
    """Check if a memory row is stale based on scope and evidence kind."""
    now = int(time.time() * 1000)
    age_days = (now - updated_at) / (1000 * 60 * 60 * 24)

    if scope == "active":
        return age_days > 21
    if evidence_kind == "inferred":
        return age_days > 120
    return age_days > 365


# ---------------------------------------------------------------------------
# Health scoring
# ---------------------------------------------------------------------------

def memory_health_score(row: Any) -> float:
    """Compute a composite health score for a memory row."""
    ec = effective_confidence(
        row["confidence"],
        row["evidence_kind"],
        row["scope"],
        row["updated_at"],
    )
    score = (
        row["importance"] * 0.35
        + row["durability"] * 0.25
        + ec * 0.25
        + min(row["evidence_count"], 5) / 5 * 0.15
        + (0.08 if row["scope"] == "active" else 0.0)
        - (0.3 if row["superseded_by"] else 0.0)
        - (0.12 if is_row_stale(row["scope"], row["evidence_kind"], row["updated_at"]) else 0.0)
    )
    return score


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------

_POLARITY_PAIRS: List[tuple] = [
    ("prefers", "does not prefer"),
    ("likes", "does not like"),
    ("wants", "does not want"),
    ("is building", "is not building"),
    ("uses", "does not use"),
    ("enabled", "disabled"),
]

_NEGATION_RE = re.compile(r"\b(not|never|no longer|avoid|against|disabled)\b")


def has_conflict(a: str, b: str) -> bool:
    """Detect polarity conflicts or negation mismatches between two summaries."""
    left = a.lower()
    right = b.lower()
    if left == right:
        return False

    for positive, negative in _POLARITY_PAIRS:
        left_pos_right_neg = positive in left and negative in right
        left_neg_right_pos = negative in left and positive in right
        if left_pos_right_neg or left_neg_right_pos:
            stripped_left = left.replace(positive, "").replace(negative, "")
            stripped_right = right.replace(positive, "").replace(negative, "")
            return overlap_score(normalize(stripped_left), normalize(stripped_right)) >= 0.5

    left_has_negation = bool(_NEGATION_RE.search(left))
    right_has_negation = bool(_NEGATION_RE.search(right))
    if left_has_negation != right_has_negation:
        return overlap_score(normalize(left), normalize(right)) >= 0.7

    return False


# ---------------------------------------------------------------------------
# Candidate validation
# ---------------------------------------------------------------------------

def should_store_candidate(candidate: Dict[str, Any]) -> bool:
    """Check if a memory candidate meets minimum storage requirements."""
    summary = candidate.get("summary", "").strip()
    if len(summary) < MIN_SUMMARY_LEN or len(summary) > MAX_SUMMARY_LEN:
        return False
    confidence = candidate.get("confidence", 0)
    if confidence < MIN_CONFIDENCE:
        return False
    durability = candidate.get("durability", 0)
    importance = candidate.get("importance", 0)
    if durability < 0.4 and importance < 0.7:
        return False
    return True


# ---------------------------------------------------------------------------
# Merge target finding
# ---------------------------------------------------------------------------

def find_merge_target(rows: List[Any], candidate: Dict[str, Any]) -> Optional[Any]:
    """Find a row with same type, no conflict, and overlap >= 0.74."""
    normalized_candidate = normalize(candidate["summary"])
    for row in rows:
        if row["type"] != candidate["type"]:
            continue
        if has_conflict(row["summary"], candidate["summary"]):
            continue
        normalized_row = normalize(row["summary"])
        if normalized_row == normalized_candidate:
            return row
        if overlap_score(normalized_row, normalized_candidate) >= MERGE_OVERLAP_THRESHOLD:
            return row
    return None


# ---------------------------------------------------------------------------
# Profile / Active / Reflection builders
# ---------------------------------------------------------------------------

def build_profile_summary(records: List[Any]) -> str:
    """Build a profile summary from the top records by preferred type."""
    selected: List[str] = []
    for mem_type in PREFERRED_PROFILE_TYPES:
        matches = [r for r in records if r["type"] == mem_type]
        if not matches:
            continue
        match = max(matches, key=memory_health_score)
        if match["summary"] not in selected:
            selected.append(match["summary"])
        if len(selected) >= 4:
            break
    return " ".join(selected)[:420].strip()


def build_active_summary(records: List[Any]) -> str:
    """Build an active-state summary."""
    now = int(time.time() * 1000)
    cutoff_14d = now - 14 * 24 * 60 * 60 * 1000

    active_types = set(ACTIVE_SCOPE_TYPES)
    candidates = []
    for r in records:
        if r["superseded_by"]:
            continue
        if is_row_stale(r["scope"], r["evidence_kind"], r["updated_at"]):
            continue
        if r["updated_at"] < cutoff_14d:
            continue
        if r["type"] not in active_types:
            continue
        candidates.append(r)

    candidates.sort(key=lambda r: (-r["updated_at"], -memory_health_score(r)))
    summaries = [r["summary"] for r in candidates[:3]]
    return " ".join(summaries)[:360].strip()


def build_reflection_candidates(records: List[Any]) -> List[Dict[str, Any]]:
    """Generate reflection candidates from accumulated memories."""
    groups: Dict[str, List[Any]] = {}
    for r in records:
        groups.setdefault(r["type"], []).append(r)

    candidates: List[Dict[str, Any]] = []

    pref_group = groups.get("preference", [])
    if len(pref_group) >= 2:
        top = sorted(pref_group, key=memory_health_score, reverse=True)[:2]
        summaries = [r["summary"] for r in top]
        candidates.append({
            "type": "reflection",
            "summary": f"User consistently shows these preferences: {' '.join(summaries)}"[:220],
            "detail": "\n".join(summaries),
            "confidence": 0.86,
            "importance": 0.86,
            "durability": 0.9,
        })

    goal_project_group = groups.get("goal", []) + groups.get("project", [])
    if len(goal_project_group) >= 2:
        top = sorted(goal_project_group, key=memory_health_score, reverse=True)[:2]
        summaries = [r["summary"] for r in top]
        candidates.append({
            "type": "reflection",
            "summary": f"Current long-term direction: {' '.join(summaries)}"[:220],
            "detail": "\n".join(summaries),
            "confidence": 0.84,
            "importance": 0.9,
            "durability": 0.86,
        })

    habit_constraint_group = groups.get("habit", []) + groups.get("constraint", [])
    if len(habit_constraint_group) >= 2:
        top = sorted(habit_constraint_group, key=memory_health_score, reverse=True)[:2]
        summaries = [r["summary"] for r in top]
        candidates.append({
            "type": "reflection",
            "summary": f"Working style pattern: {' '.join(summaries)}"[:220],
            "detail": "\n".join(summaries),
            "confidence": 0.82,
            "importance": 0.8,
            "durability": 0.82,
        })

    return candidates
