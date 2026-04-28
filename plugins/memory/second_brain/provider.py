"""Second Brain Memory Provider for Hermes Agent.

Implements the MemoryProvider ABC using a local SQLite + FTS5 backend,
ported from Mercury's UserMemoryStore logic.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider

from .db import SecondBrainDB
from .helpers import (
    ACTIVE_SCOPE_TYPES,
    MAX_SUMMARY_LEN,
    MIN_SUMMARY_LEN,
    build_active_summary,
    build_profile_summary,
    build_reflection_candidates,
    clamp,
    effective_confidence,
    find_merge_target,
    generate_id,
    has_conflict,
    infer_scope,
    is_row_stale,
    memory_health_score,
    normalize,
    overlap_score,
    pick_better_summary,
    should_store_candidate,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

REMEMBER_SCHEMA = {
    "name": "second_brain_remember",
    "description": "Store memories about the user for long-term recall. Each memory should capture a single fact, preference, or observation. The model should extract and store relevant memories during or after conversations.",
    "parameters": {
        "type": "object",
        "properties": {
            "memories": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["identity", "preference", "goal", "project", "habit", "decision", "constraint", "relationship", "episode", "reflection"],
                            "description": "Memory type",
                        },
                        "summary": {
                            "type": "string",
                            "description": "Brief summary (12-220 chars)",
                        },
                        "detail": {
                            "type": "string",
                            "description": "Optional additional detail",
                        },
                        "confidence": {
                            "type": "number",
                            "description": "Confidence 0-1 (default 0.7)",
                        },
                        "importance": {
                            "type": "number",
                            "description": "Importance 0-1 (default 0.6)",
                        },
                        "durability": {
                            "type": "number",
                            "description": "Durability 0-1 (default 0.7)",
                        },
                        "evidence_kind": {
                            "type": "string",
                            "enum": ["inferred", "direct", "manual", "system"],
                            "description": "How this was learned (default inferred)",
                        },
                    },
                    "required": ["type", "summary"],
                },
                "description": "Array of memories to store",
            },
        },
        "required": ["memories"],
    },
}

SEARCH_MEMORY_SCHEMA = {
    "name": "second_brain_search",
    "description": "Search stored memories by keyword to recall relevant information about the user.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query",
            },
            "limit": {
                "type": "integer",
                "description": "Max results (default 10)",
                "default": 10,
            },
        },
        "required": ["query"],
    },
}

GET_MEMORY_STATS_SCHEMA = {
    "name": "second_brain_stats",
    "description": "Get statistics about stored memories including counts by type.",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}


def _now_ms() -> int:
    """Current time in milliseconds."""
    return int(time.time() * 1000)


class SecondBrainProvider(MemoryProvider):
    """Mercury-style Second Brain memory provider."""

    name = "second_brain"

    def __init__(self, max_records: int = 50, db_path: Optional[str] = None) -> None:
        self.max_records = max_records
        self._db_path = db_path
        self._db: Optional[SecondBrainDB] = None
        self._session_id: str = ""
        self._user_key: str = "user:owner"
        self._turn_count: int = 0
        self._last_consolidate_at: int = 0
        self._consolidate_throttle_ms: int = 5 * 60 * 1000

    # -- Core lifecycle -------------------------------------------------------

    def is_available(self) -> bool:
        """Always available (local SQLite)."""
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        """Initialize the provider for a session."""
        self._session_id = session_id
        hermes_home = kwargs.get("hermes_home", "")
        if hermes_home and not self._db_path:
            self._db_path = os.path.join(hermes_home, "second-brain", "second-brain.db")
        if not self._db_path:
            self._db_path = ":memory:"
        self._db = SecondBrainDB(self._db_path)
        self._db.init()

    def system_prompt_block(self) -> str:
        """Return a summary of memory status for the system prompt."""
        if not self._db:
            return ""
        summary = self._get_summary()
        parts = []
        if summary["total"] > 0:
            parts.append(f"User has {summary['total']} stored memories.")
            type_counts = summary.get("byType", {})
            if type_counts:
                type_str = ", ".join(f"{k}: {v}" for k, v in sorted(type_counts.items()))
                parts.append(f"Types: {type_str}")
        else:
            parts.append("No stored memories yet.")
        return " ".join(parts)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Return tool schemas for the three second brain tools."""
        return [REMEMBER_SCHEMA, SEARCH_MEMORY_SCHEMA, GET_MEMORY_STATS_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        """Dispatch tool calls to remember/search/stats."""
        if tool_name == "second_brain_remember":
            memories = args.get("memories", [])
            result = self.remember(memories)
            return json.dumps({"stored": len(result), "memories": [self._to_record(r) for r in result]})
        elif tool_name == "second_brain_search":
            query = args.get("query", "")
            limit = args.get("limit", 10)
            records = self.search(query, limit)
            return json.dumps({"results": len(records), "memories": records})
        elif tool_name == "second_brain_stats":
            summary = self._get_summary()
            return json.dumps(summary)
        raise NotImplementedError(f"Unknown tool: {tool_name}")

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant context for the upcoming turn."""
        if not self._db:
            return ""
        result = self.retrieve_relevant(query, max_records=5, max_chars=900)
        return result.get("context", "")

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """Periodic maintenance: prune every 10 turns, consolidate every 5 turns."""
        self._turn_count += 1
        if self._turn_count % 10 == 0:
            self.prune()
        if self._turn_count % 5 == 0:
            self.consolidate()

    def shutdown(self) -> None:
        """Close the database connection."""
        if self._db:
            self._db.close()
            self._db = None

    # -- Public API -----------------------------------------------------------

    def remember(self, candidates: List[Dict[str, Any]], source: str = "conversation") -> List[Dict[str, Any]]:
        """Store memory candidates, merging conflicts and enforcing limits."""
        if not self._db:
            return []
        if self._is_learning_paused():
            return []

        remembered: List[Dict[str, Any]] = []
        for candidate in candidates:
            if not should_store_candidate(candidate):
                continue

            terms = normalize(candidate["summary"]).split()
            terms = [t for t in terms if len(t) > 2]

            merge_target = self._db.find_merge_candidate(self._user_key, candidate["type"], terms)
            if merge_target and overlap_score(normalize(merge_target["summary"]), normalize(candidate["summary"])) >= 0.74:
                merged = self._merge_record(merge_target, candidate)
                if merged:
                    remembered.append(merged)
                continue

            conflict_target = self._db.find_conflict_candidate(self._user_key, candidate["type"], terms)
            if conflict_target:
                winner = self._resolve_conflict(conflict_target, candidate)
                if winner == "existing":
                    continue

            record = self._insert_record(candidate, source)
            if record:
                remembered.append(record)

        self._enforce_max_records()
        return remembered

    def search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search memories by query."""
        if not self._db:
            return []
        rows = self._db.search_relevant(self._user_key, query, limit)
        return [self._to_record(r) for r in rows]

    def retrieve_relevant(
        self, query: str, max_records: int = 5, max_chars: int = 900
    ) -> Dict[str, Any]:
        """Retrieve relevant memories with budget-aware selection."""
        if not self._db:
            return {"records": [], "context": ""}

        fts_results = self._db.search_relevant(self._user_key, query, max(max_records * 2, 10))
        ranked = self._score_and_rank(fts_results, query)

        selected: List[Dict[str, Any]] = []
        current_length = 0
        for row in ranked:
            line = f"- [{row['type']}] {row['summary']}"
            if len(selected) >= max_records:
                break
            if len(selected) > 0 and current_length + len(line) > max_chars:
                break
            selected.append(row)
            current_length += len(line) + 1

        if not selected:
            profile = self._get_profile().strip()
            active_summary = self._get_active_summary().strip()
            if not profile and not active_summary:
                return {"records": [], "context": ""}
            context_parts = []
            if active_summary:
                context_parts.append("User active state:\n- " + active_summary)
            if profile:
                context_parts.append("User profile summary:\n- " + profile)
            return {"records": [], "context": "\n\n".join(context_parts)}

        context_lines: List[str] = []
        active_summary = self._get_active_summary()
        if active_summary:
            context_lines.append("User active state:")
            context_lines.append(f"- {active_summary}")
            context_lines.append("")

        profile_summary = self._get_profile()
        if profile_summary:
            context_lines.append("User profile summary:")
            context_lines.append(f"- {profile_summary}")
            context_lines.append("")

        context_lines.append("Relevant user memory:")
        for row in selected:
            context_lines.append(f"- [{row['type']}] {row['summary']}")

        self._db.mark_used([r["id"] for r in selected], query)
        return {
            "records": [self._to_record(r) for r in selected],
            "context": "\n".join(context_lines),
        }

    def consolidate(self) -> Dict[str, Any]:
        """Throttled consolidation: build summaries and generate reflections."""
        now = _now_ms()
        if self._last_consolidate_at > 0 and now - self._last_consolidate_at < self._consolidate_throttle_ms:
            return {"profileUpdated": False, "reflectionCount": 0}
        self._last_consolidate_at = now

        if not self._db:
            return {"profileUpdated": False, "reflectionCount": 0}

        all_active = self._db.get_active(self._user_key)
        non_reflection = [r for r in all_active if r["type"] != "reflection"]

        profile_summary = build_profile_summary(non_reflection)
        active_summary = build_active_summary(non_reflection)

        old_profile = self._db.get_meta(f"{self._user_key}:profile_summary") or ""
        old_active = self._db.get_meta(f"{self._user_key}:active_summary") or ""
        profile_updated = profile_summary != old_profile or active_summary != old_active

        self._db.set_meta(f"{self._user_key}:profile_summary", profile_summary)
        self._db.set_meta(f"{self._user_key}:active_summary", active_summary)

        reflections = build_reflection_candidates(non_reflection)
        reflection_count = 0
        for reflection in reflections:
            same_type = self._db.get_by_type(self._user_key, "reflection")
            existing = find_merge_target(same_type, reflection)
            if existing:
                self._db.update({
                    "id": existing["id"],
                    "summary": reflection["summary"],
                    "detail": reflection.get("detail") or existing["detail"],
                    "confidence": clamp(max(existing["confidence"], reflection["confidence"]), 0, 1),
                    "importance": clamp(max(existing["importance"], reflection["importance"]), 0, 1),
                    "durability": clamp(max(existing["durability"], reflection["durability"]), 0, 1),
                    "updated_at": _now_ms(),
                    "last_seen_at": _now_ms(),
                })
            else:
                self._insert_reflection(reflection)
            reflection_count += 1

        return {"profileUpdated": profile_updated, "reflectionCount": reflection_count}

    def prune(self) -> Dict[str, Any]:
        """Prune stale memories: promote, prune, hard-delete dismissed."""
        if not self._db:
            return {"activePruned": 0, "durablePruned": 0, "promoted": 0}
        promoted = self._db.promote_to_durable(self._user_key)
        result = self._db.prune_stale(self._user_key)
        hard_deleted = self._db.hard_delete_dismissed(self._user_key)
        if hard_deleted > 0:
            logger.debug("Hard deleted %s dismissed memories", hard_deleted)
        return {
            "activePruned": result["active_pruned"],
            "durablePruned": result["durable_pruned"],
            "promoted": promoted,
        }

    def clear(self) -> int:
        """Clear all memories for the current user."""
        if not self._db:
            return 0
        return self._db.clear_by_type(self._user_key)

    # -- Internal methods -----------------------------------------------------

    def _get_summary(self) -> Dict[str, Any]:
        """Get a summary of memory state."""
        if not self._db:
            return {"total": 0, "byType": {}}
        by_type = self._db.count_by_type(self._user_key)
        return {
            "total": self._db.total_active(self._user_key),
            "byType": by_type,
            "learningPaused": self._is_learning_paused(),
            "profileSummary": self._db.get_meta(f"{self._user_key}:profile_summary") or None,
            "activeSummary": self._db.get_meta(f"{self._user_key}:active_summary") or None,
        }

    def _get_profile(self) -> str:
        if not self._db:
            return ""
        return self._db.get_meta(f"{self._user_key}:profile_summary") or ""

    def _get_active_summary(self) -> str:
        if not self._db:
            return ""
        return self._db.get_meta(f"{self._user_key}:active_summary") or ""

    def _is_learning_paused(self) -> bool:
        if not self._db:
            return False
        return self._db.get_meta(f"{self._user_key}:learning_paused") == "1"

    def _insert_record(self, candidate: Dict[str, Any], source: str) -> Optional[Dict[str, Any]]:
        """Insert a new memory record."""
        now = _now_ms()
        id_ = generate_id("mem")
        scope = infer_scope(candidate["type"])
        evidence_kind = candidate.get("evidence_kind") or ("inferred" if source == "conversation" else "system")
        row = {
            "id": id_,
            "user_key": self._user_key,
            "type": candidate["type"],
            "summary": candidate["summary"].strip(),
            "detail": (candidate.get("detail") or "").strip() or None,
            "scope": scope,
            "evidence_kind": evidence_kind,
            "source": source,
            "confidence": clamp(candidate.get("confidence", 0.7), 0, 1),
            "importance": clamp(candidate.get("importance", 0.6), 0, 1),
            "durability": clamp(candidate.get("durability", 0.7), 0, 1),
            "evidence_count": 1,
            "provenance": (candidate.get("detail") or "").strip() or None,
            "dismissed": 0,
            "superseded_by": None,
            "created_at": now,
            "updated_at": now,
            "last_seen_at": now,
            "last_used_at": None,
            "last_used_query": None,
        }
        self._db.insert(row)
        result = self._db.get_by_id(id_)
        return result

    def _insert_reflection(self, candidate: Dict[str, Any]) -> None:
        """Insert a reflection record."""
        now = _now_ms()
        id_ = generate_id("mem")
        row = {
            "id": id_,
            "user_key": self._user_key,
            "type": "reflection",
            "summary": candidate["summary"],
            "detail": candidate.get("detail"),
            "scope": "durable",
            "evidence_kind": "system",
            "source": "system",
            "confidence": candidate["confidence"],
            "importance": candidate["importance"],
            "durability": candidate["durability"],
            "evidence_count": 1,
            "provenance": None,
            "dismissed": 0,
            "superseded_by": None,
            "created_at": now,
            "updated_at": now,
            "last_seen_at": now,
            "last_used_at": None,
            "last_used_query": None,
        }
        self._db.insert(row)

    def _merge_record(
        self, existing: Dict[str, Any], candidate: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Merge a candidate into an existing record."""
        now = _now_ms()
        evidence_kind = candidate.get("evidence_kind") or existing["evidence_kind"]
        self._db.update({
            "id": existing["id"],
            "summary": pick_better_summary(existing["summary"], candidate["summary"]),
            "detail": candidate.get("detail") or existing["detail"],
            "provenance": candidate.get("detail") or existing["provenance"],
            "evidence_kind": evidence_kind,
            "confidence": clamp(max(existing["confidence"], candidate.get("confidence", 0)), 0, 1),
            "importance": clamp(max(existing["importance"], candidate.get("importance", 0)), 0, 1),
            "durability": clamp(max(existing["durability"], candidate.get("durability", 0)), 0, 1),
            "evidence_count": existing["evidence_count"] + 1,
            "updated_at": now,
            "last_seen_at": now,
        })
        row = self._db.get_by_id(existing["id"])
        return row

    def _resolve_conflict(
        self, existing: Dict[str, Any], candidate: Dict[str, Any]
    ) -> str:
        """Resolve a conflict between existing and candidate. Returns 'existing' or 'incoming'."""
        incoming_conf = candidate.get("confidence", 0)
        existing_conf = existing["confidence"]
        if incoming_conf > existing_conf:
            self._db.update({
                "id": existing["id"],
                "dismissed": 1,
                "superseded_by": "auto_resolved",
                "updated_at": _now_ms(),
            })
            return "incoming"
        if incoming_conf < existing_conf:
            return "existing"
        # Equal: newer wins
        self._db.update({
            "id": existing["id"],
            "dismissed": 1,
            "superseded_by": "auto_resolved",
            "updated_at": _now_ms(),
        })
        return "incoming"

    def _enforce_max_records(self) -> None:
        """Dismiss lowest-health records when over the max limit."""
        if not self._db:
            return
        total = self._db.total_active(self._user_key)
        if total <= self.max_records:
            return
        all_active = self._db.get_active(self._user_key)
        to_dismiss = sorted(all_active, key=memory_health_score, reverse=True)[self.max_records:]
        for row in to_dismiss:
            self._db.soft_delete(row["id"])
        if to_dismiss:
            logger.debug("Enforced max records: dismissed %d", len(to_dismiss))

    def _score_and_rank(
        self, rows: List[Dict[str, Any]], query: str
    ) -> List[Dict[str, Any]]:
        """Score and rank search results by relevance."""
        now = _now_ms()
        tokens = [t for t in query.lower().split() if len(t) > 0]
        scored = []
        for row in rows:
            score = 0.0
            score += row["confidence"] * 0.3
            score += row["importance"] * 0.25
            score += row["durability"] * 0.15
            age_days = (now - row["updated_at"]) / (1000 * 60 * 60 * 24)
            score += max(0, 0.2 - age_days * 0.005)
            lower = (row["summary"] + " " + (row["detail"] or "")).lower()
            match_count = sum(1 for t in tokens if t in lower)
            score += match_count / max(len(tokens), 1) * 0.1
            scored.append((row, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [row for row, _ in scored]

    @staticmethod
    def _to_record(row: Dict[str, Any]) -> Dict[str, Any]:
        """Convert snake_case DB columns to camelCase public API format."""
        return {
            "id": row["id"],
            "type": row["type"],
            "summary": row["summary"],
            "detail": row.get("detail"),
            "scope": row["scope"],
            "evidenceKind": row["evidence_kind"],
            "source": row["source"],
            "confidence": row["confidence"],
            "importance": row["importance"],
            "durability": row["durability"],
            "evidenceCount": row["evidence_count"],
            "provenance": row.get("provenance"),
            "dismissed": row["dismissed"] == 1,
            "supersededBy": row.get("superseded_by"),
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
            "lastSeenAt": row["last_seen_at"],
            "lastUsedAt": row.get("last_used_at"),
            "lastUsedQuery": row.get("last_used_query"),
        }
