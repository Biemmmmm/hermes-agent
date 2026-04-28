"""SQLite + FTS5 database layer for the Second Brain memory provider.

Uses stdlib sqlite3 (NOT aiosqlite). Uses sqlite3.Row for dict-like access.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Columns allowed in dynamic UPDATE (all except id, user_key, type, created_at)
_ALLOWED_UPDATE_FIELDS = [
    "summary", "detail", "scope", "evidence_kind", "source",
    "confidence", "importance", "durability", "evidence_count",
    "provenance", "dismissed", "superseded_by",
    "updated_at", "last_seen_at", "last_used_at", "last_used_query",
]


class SecondBrainDB:
    """SQLite-backed storage for second brain memories."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.db: Optional[sqlite3.Connection] = None

    def init(self) -> None:
        """Create tables, indexes, triggers, and set pragmas."""
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self.db = sqlite3.connect(self.db_path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = NORMAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
              id TEXT PRIMARY KEY,
              user_key TEXT NOT NULL,
              type TEXT NOT NULL,
              summary TEXT NOT NULL,
              detail TEXT,
              scope TEXT NOT NULL DEFAULT 'durable',
              evidence_kind TEXT NOT NULL DEFAULT 'inferred',
              source TEXT NOT NULL DEFAULT 'conversation',
              confidence REAL NOT NULL,
              importance REAL NOT NULL,
              durability REAL NOT NULL,
              evidence_count INTEGER NOT NULL DEFAULT 1,
              provenance TEXT,
              dismissed INTEGER NOT NULL DEFAULT 0,
              superseded_by TEXT,
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL,
              last_seen_at INTEGER NOT NULL,
              last_used_at INTEGER,
              last_used_query TEXT
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
              summary, detail, content=memories, content_rowid=rowid
            );

            CREATE TABLE IF NOT EXISTS second_brain_meta (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memories_user_type ON memories(user_key, type);
            CREATE INDEX IF NOT EXISTS idx_memories_user_dismissed ON memories(user_key, dismissed);
            CREATE INDEX IF NOT EXISTS idx_memories_user_updated ON memories(user_key, updated_at);
            CREATE INDEX IF NOT EXISTS idx_memories_user_scope ON memories(user_key, scope);
            CREATE INDEX IF NOT EXISTS idx_memories_user_evidence_kind ON memories(user_key, evidence_kind);

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
              INSERT INTO memories_fts(rowid, summary, detail) VALUES (new.rowid, new.summary, new.detail);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
              INSERT INTO memories_fts(memories_fts, rowid, summary, detail) VALUES('delete', old.rowid, old.summary, old.detail);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
              INSERT INTO memories_fts(memories_fts, rowid, summary, detail) VALUES('delete', old.rowid, old.summary, old.detail);
              INSERT INTO memories_fts(rowid, summary, detail) VALUES (new.rowid, new.summary, new.detail);
            END;
        """)
        self.db.execute("PRAGMA foreign_keys = ON")
        logger.info("Second brain database initialized at %s", self.db_path)

    def _ensure_db(self) -> sqlite3.Connection:
        if self.db is None:
            raise RuntimeError("Database not initialized. Call init() first.")
        return self.db

    def insert(self, row: Dict[str, Any]) -> None:
        """Insert a new memory row."""
        db = self._ensure_db()
        db.execute("""
            INSERT INTO memories (
              id, user_key, type, summary, detail, scope, evidence_kind, source,
              confidence, importance, durability, evidence_count, provenance,
              dismissed, superseded_by, created_at, updated_at,
              last_seen_at, last_used_at, last_used_query
            ) VALUES (
              :id, :user_key, :type, :summary, :detail, :scope, :evidence_kind, :source,
              :confidence, :importance, :durability, :evidence_count, :provenance,
              :dismissed, :superseded_by, :created_at, :updated_at,
              :last_seen_at, :last_used_at, :last_used_query
            )
        """, {
            "id": row["id"],
            "user_key": row["user_key"],
            "type": row["type"],
            "summary": row["summary"],
            "detail": row.get("detail"),
            "scope": row.get("scope", "durable"),
            "evidence_kind": row.get("evidence_kind", "inferred"),
            "source": row.get("source", "conversation"),
            "confidence": row["confidence"],
            "importance": row["importance"],
            "durability": row["durability"],
            "evidence_count": row.get("evidence_count", 1),
            "provenance": row.get("provenance"),
            "dismissed": row.get("dismissed", 0),
            "superseded_by": row.get("superseded_by"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_seen_at": row["last_seen_at"],
            "last_used_at": row.get("last_used_at"),
            "last_used_query": row.get("last_used_query"),
        })
        self.db.commit()

    def update(self, row: Dict[str, Any]) -> None:
        """Dynamically update non-None fields of a memory row."""
        db = self._ensure_db()
        fields = []
        values: Dict[str, Any] = {"id": row["id"]}
        for field in _ALLOWED_UPDATE_FIELDS:
            if field in row and row[field] is not None:
                fields.append(f"{field} = :{field}")
                values[field] = row[field]
        if not fields:
            return
        sql = f"UPDATE memories SET {', '.join(fields)} WHERE id = :id"
        db.execute(sql, values)
        self.db.commit()

    def get_active(self, user_key: str) -> List[Dict[str, Any]]:
        """Get all non-dismissed memories for a user, ordered by updated_at DESC."""
        db = self._ensure_db()
        rows = db.execute(
            "SELECT * FROM memories WHERE user_key = :user_key AND dismissed = 0 ORDER BY updated_at DESC",
            {"user_key": user_key},
        ).fetchall()
        return [dict(r) for r in rows]

    def get_by_id(self, id_: str) -> Optional[Dict[str, Any]]:
        """Get a single memory by ID."""
        db = self._ensure_db()
        row = db.execute("SELECT * FROM memories WHERE id = :id", {"id": id_}).fetchone()
        return dict(row) if row else None

    def get_by_type(self, user_key: str, type_: str) -> List[Dict[str, Any]]:
        """Get all non-dismissed memories of a specific type."""
        db = self._ensure_db()
        rows = db.execute(
            "SELECT * FROM memories WHERE user_key = :user_key AND type = :type AND dismissed = 0 ORDER BY updated_at DESC",
            {"user_key": user_key, "type": type_},
        ).fetchall()
        return [dict(r) for r in rows]

    def find_merge_candidate(
        self, user_key: str, type_: str, normalized_terms: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Find a merge candidate (same type, no negation mismatch)."""
        db = self._ensure_db()
        if not normalized_terms:
            return None

        top_3 = " ".join(normalized_terms[:3])
        like_clauses = ["summary LIKE :lk0"]
        params = {"user_key": user_key, "type": type_, "lk0": f"%{top_3}%"}
        for idx, t in enumerate(normalized_terms[:5]):
            like_clauses.append(f"summary LIKE :lk{idx+1}")
            params[f"lk{idx+1}"] = f"%{t}%"

        conditions = " OR ".join(like_clauses)
        sql = f"SELECT * FROM memories WHERE user_key = :user_key AND type = :type AND dismissed = 0 AND ({conditions}) LIMIT 5"
        rows = db.execute(sql, params).fetchall()

        for row in rows:
            if not self.row_has_negation_mismatch(row["summary"], normalized_terms):
                return dict(row)
        return None

    def find_conflict_candidate(
        self, user_key: str, type_: str, summary_terms: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Find a conflict candidate (negation mismatch with existing)."""
        if not summary_terms:
            return None

        db = self._ensure_db()
        like_clauses = []
        params = {"user_key": user_key, "type": type_}
        for idx, t in enumerate(summary_terms[:5]):
            like_clauses.append(f"summary LIKE :lk{idx}")
            params[f"lk{idx}"] = f"%{t}%"

        conditions = " OR ".join(like_clauses)
        sql = f"SELECT * FROM memories WHERE user_key = :user_key AND type = :type AND dismissed = 0 AND ({conditions}) LIMIT 5"
        rows = db.execute(sql, params).fetchall()

        for row in rows:
            if self.row_has_negation_mismatch(row["summary"], summary_terms):
                return dict(row)
        return None

    @staticmethod
    def row_has_negation_mismatch(existing_summary: str, incoming_terms: List[str]) -> bool:
        """Check for negation word asymmetry between existing and incoming."""
        negation_words = ["not", "never", "no longer", "avoid", "against", "disabled"]
        lower = existing_summary.lower()
        has_negation = any(w in lower for w in negation_words)
        incoming_lower = " ".join(incoming_terms).lower()
        incoming_has_negation = any(w in incoming_lower for w in negation_words)
        return has_negation != incoming_has_negation

    def search_relevant(self, user_key: str, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """FTS5 search with OR-joined tokens, fallback to LIKE."""
        db = self._ensure_db()
        tokens = [t.replace('"', '"') for t in query.split() if len(t) > 0]

        if not tokens:
            rows = db.execute(
                "SELECT * FROM memories WHERE user_key = :user_key AND dismissed = 0 ORDER BY updated_at DESC LIMIT :limit",
                {"user_key": user_key, "limit": limit},
            ).fetchall()
            return [dict(r) for r in rows]

        fts_query = " OR ".join(tokens)
        try:
            rows = db.execute("""
                SELECT m.* FROM memories m
                JOIN memories_fts fts ON m.rowid = fts.rowid
                WHERE memories_fts MATCH :fts_query AND m.user_key = :user_key AND m.dismissed = 0
                ORDER BY rank
                LIMIT :limit
            """, {"fts_query": fts_query, "user_key": user_key, "limit": limit}).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            # Fallback to LIKE
            like_clauses = " OR ".join(["(summary LIKE ? OR detail LIKE ?)"] * len(tokens))
            likes = []
            for t in tokens:
                likes.extend([f"%{t}%", f"%{t}%"])
            sql = f"""
                SELECT * FROM memories
                WHERE user_key = ? AND dismissed = 0 AND ({like_clauses})
                ORDER BY updated_at DESC LIMIT ?
            """
            rows = db.execute(sql, [user_key] + likes + [limit]).fetchall()
            return [dict(r) for r in rows]

    def soft_delete(self, id_: str) -> bool:
        """Mark a memory as dismissed."""
        db = self._ensure_db()
        now = int(time.time() * 1000)
        cursor = db.execute(
            "UPDATE memories SET dismissed = 1, updated_at = :updated_at WHERE id = :id",
            {"updated_at": now, "id": id_},
        )
        self.db.commit()
        return cursor.rowcount > 0

    def clear_by_type(self, user_key: str, type_: Optional[str] = None) -> int:
        """Soft-delete by type or all memories for a user."""
        db = self._ensure_db()
        now = int(time.time() * 1000)
        if type_:
            cursor = db.execute(
                "UPDATE memories SET dismissed = 1, updated_at = :updated_at WHERE user_key = :user_key AND type = :type AND dismissed = 0",
                {"updated_at": now, "user_key": user_key, "type": type_},
            )
        else:
            cursor = db.execute(
                "UPDATE memories SET dismissed = 1, updated_at = :updated_at WHERE user_key = :user_key AND dismissed = 0",
                {"updated_at": now, "user_key": user_key},
            )
        self.db.commit()
        return cursor.rowcount

    def hard_delete_dismissed(self, user_key: str) -> int:
        """Physically delete dismissed memories."""
        db = self._ensure_db()
        cursor = db.execute(
            "DELETE FROM memories WHERE user_key = :user_key AND dismissed = 1",
            {"user_key": user_key},
        )
        self.db.commit()
        return cursor.rowcount

    def promote_to_durable(self, user_key: str) -> int:
        """Promote active memories with enough evidence to durable scope."""
        db = self._ensure_db()
        now = int(time.time() * 1000)
        cursor = db.execute("""
            UPDATE memories SET scope = 'durable', updated_at = :updated_at
            WHERE user_key = :user_key AND scope = 'active' AND dismissed = 0
              AND evidence_count >= 3 AND evidence_kind IN ('direct', 'manual')
        """, {"updated_at": now, "user_key": user_key})
        self.db.commit()
        return cursor.rowcount

    def prune_stale(self, user_key: str) -> Dict[str, int]:
        """Prune stale memories: active inferred >21d, active direct >42d, durable inferred >120d."""
        db = self._ensure_db()
        now = int(time.time() * 1000)
        twenty_one_days = 21 * 24 * 60 * 60 * 1000
        forty_two_days = 42 * 24 * 60 * 60 * 1000
        one_hundred_twenty_days = 120 * 24 * 60 * 60 * 1000

        # Active inferred > 21 days
        cursor1 = db.execute("""
            UPDATE memories SET dismissed = 1, updated_at = :updated_at
            WHERE user_key = :user_key AND scope = 'active' AND evidence_kind = 'inferred' AND dismissed = 0
              AND last_seen_at < :cutoff AND last_seen_at > 0
        """, {"updated_at": now, "user_key": user_key, "cutoff": now - twenty_one_days})

        # Active direct > 42 days
        cursor2 = db.execute("""
            UPDATE memories SET dismissed = 1, updated_at = :updated_at
            WHERE user_key = :user_key AND scope = 'active' AND evidence_kind = 'direct' AND dismissed = 0
              AND last_seen_at < :cutoff AND last_seen_at > 0
        """, {"updated_at": now, "user_key": user_key, "cutoff": now - forty_two_days})

        active_pruned = cursor1.rowcount + cursor2.rowcount

        # Durable inferred > 120 days: decay confidence
        db.execute("""
            UPDATE memories SET confidence = MAX(0.15, confidence - 0.15), updated_at = :updated_at
            WHERE user_key = :user_key AND scope = 'durable' AND evidence_kind = 'inferred' AND dismissed = 0
              AND last_seen_at < :cutoff AND last_seen_at > 0
        """, {"updated_at": now, "user_key": user_key, "cutoff": now - one_hundred_twenty_days})

        # Hard delete durable with confidence < 0.3
        cursor3 = db.execute("""
            UPDATE memories SET dismissed = 1, updated_at = :updated_at
            WHERE user_key = :user_key AND scope = 'durable' AND dismissed = 0
              AND confidence < 0.3 AND last_seen_at < :cutoff AND last_seen_at > 0
        """, {"updated_at": now, "user_key": user_key, "cutoff": now - one_hundred_twenty_days})

        self.db.commit()
        return {"active_pruned": active_pruned, "durable_pruned": cursor3.rowcount}

    def set_meta(self, key: str, value: str) -> None:
        """Set a metadata key-value pair."""
        db = self._ensure_db()
        db.execute(
            "INSERT OR REPLACE INTO second_brain_meta (key, value) VALUES (:key, :value)",
            {"key": key, "value": value},
        )
        self.db.commit()

    def get_meta(self, key: str) -> Optional[str]:
        """Get a metadata value by key."""
        db = self._ensure_db()
        row = db.execute(
            "SELECT value FROM second_brain_meta WHERE key = :key",
            {"key": key},
        ).fetchone()
        return row["value"] if row else None

    def delete_meta(self, key: str) -> None:
        """Delete a metadata key."""
        db = self._ensure_db()
        db.execute("DELETE FROM second_brain_meta WHERE key = :key", {"key": key})
        self.db.commit()

    def count_by_type(self, user_key: str) -> Dict[str, int]:
        """Count non-dismissed memories grouped by type."""
        db = self._ensure_db()
        rows = db.execute(
            "SELECT type, COUNT(*) as count FROM memories WHERE user_key = :user_key AND dismissed = 0 GROUP BY type",
            {"user_key": user_key},
        ).fetchall()
        return {r["type"]: r["count"] for r in rows}

    def total_active(self, user_key: str) -> int:
        """Count total non-dismissed memories for a user."""
        db = self._ensure_db()
        row = db.execute(
            "SELECT COUNT(*) as count FROM memories WHERE user_key = :user_key AND dismissed = 0",
            {"user_key": user_key},
        ).fetchone()
        return row["count"] if row else 0

    def mark_used(self, ids: List[str], query: str) -> None:
        """Update last_used_at and last_used_query for given IDs."""
        db = self._ensure_db()
        now = int(time.time() * 1000)
        for id_ in ids:
            db.execute(
                "UPDATE memories SET last_used_at = :last_used_at, last_used_query = :last_used_query, updated_at = :updated_at WHERE id = :id",
                {"last_used_at": now, "last_used_query": query or None, "updated_at": now, "id": id_},
            )
        self.db.commit()

    def close(self) -> None:
        """Close the database connection."""
        if self.db:
            self.db.close()
            self.db = None
