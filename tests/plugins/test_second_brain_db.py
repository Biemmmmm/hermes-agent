"""White-box tests for plugins/memory/second_brain/db.py."""

import os
import time

import pytest

from plugins.memory.second_brain.db import SecondBrainDB


@pytest.fixture
def db(tmp_path):
    """Create a real file-based SQLite DB for testing."""
    db_path = str(tmp_path / "test.db")
    database = SecondBrainDB(db_path)
    database.init()
    yield database
    database.close()


@pytest.fixture
def now_ms():
    return int(time.time() * 1000)


def _make_row(now, **overrides):
    defaults = {
        "id": f"mem_test_{now}",
        "user_key": "user:test",
        "type": "preference",
        "summary": "User prefers dark mode for coding environments",
        "detail": "Consistently uses dark theme across all IDEs and terminals",
        "scope": "durable",
        "evidence_kind": "inferred",
        "source": "conversation",
        "confidence": 0.8,
        "importance": 0.7,
        "durability": 0.7,
        "evidence_count": 1,
        "provenance": "Consistently uses dark theme across all IDEs",
        "dismissed": 0,
        "superseded_by": None,
        "created_at": now,
        "updated_at": now,
        "last_seen_at": now,
        "last_used_at": None,
        "last_used_query": None,
    }
    defaults.update(overrides)
    return defaults


class TestInit:
    def test_init_creates_tables(self, db):
        tables = db._ensure_db().execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = {r["name"] for r in tables}
        assert "memories" in table_names
        assert "second_brain_meta" in table_names
        # FTS5 virtual table
        fts_tables = db._ensure_db().execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%fts%'"
        ).fetchall()
        fts_names = {r["name"] for r in fts_tables}
        assert len(fts_names) > 0


class TestInsertAndGetById:
    def test_round_trip(self, db, now_ms):
        row = _make_row(now_ms)
        db.insert(row)
        result = db.get_by_id(row["id"])
        assert result is not None
        assert result["summary"] == row["summary"]
        assert result["type"] == row["type"]
        assert result["confidence"] == pytest.approx(0.8)


class TestUpdatePartialFields:
    def test_update_only_confidence(self, db, now_ms):
        row = _make_row(now_ms)
        db.insert(row)
        db.update({"id": row["id"], "confidence": 0.95})
        result = db.get_by_id(row["id"])
        assert result["confidence"] == pytest.approx(0.95)
        assert result["importance"] == pytest.approx(0.7)  # unchanged


class TestGetActiveExcludesDismissed:
    def test_dismissed_not_returned(self, db, now_ms):
        row1 = _make_row(now_ms, id="mem_active_1")
        row2 = _make_row(now_ms, id="mem_dismissed_1", dismissed=1)
        db.insert(row1)
        db.insert(row2)
        active = db.get_active("user:test")
        ids = [r["id"] for r in active]
        assert "mem_active_1" in ids
        assert "mem_dismissed_1" not in ids


class TestGetByType:
    def test_filter_works(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_pref_1", type="preference"))
        db.insert(_make_row(now_ms, id="mem_goal_1", type="goal"))
        prefs = db.get_by_type("user:test", "preference")
        assert len(prefs) == 1
        assert prefs[0]["id"] == "mem_pref_1"


class TestSoftDelete:
    def test_sets_dismissed(self, db, now_ms):
        row = _make_row(now_ms, id="mem_del_1")
        db.insert(row)
        result = db.soft_delete("mem_del_1")
        assert result is True
        updated = db.get_by_id("mem_del_1")
        assert updated["dismissed"] == 1


class TestFindMergeCandidate:
    def test_similar_summary_found(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_merge_1", summary="User prefers dark mode for coding"))
        terms = ["user", "prefers", "dark", "mode", "coding"]
        result = db.find_merge_candidate("user:test", "preference", terms)
        assert result is not None
        assert result["id"] == "mem_merge_1"


class TestFindConflictCandidate:
    def test_negation_mismatch_found(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_neg_1", summary="User never uses tabs for indentation"))
        terms = ["user", "uses", "tabs", "indentation"]
        result = db.find_conflict_candidate("user:test", "preference", terms)
        assert result is not None
        assert result["id"] == "mem_neg_1"


class TestSearchRelevant:
    def test_fts_returns_results(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_fts_1", summary="User prefers Python programming language"))
        db.insert(_make_row(now_ms, id="mem_fts_2", summary="User works at a tech company"))
        results = db.search_relevant("user:test", "Python programming", limit=10)
        ids = [r["id"] for r in results]
        assert "mem_fts_1" in ids

    def test_empty_query_returns_recent(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_empty_1", summary="First memory"))
        db.insert(_make_row(now_ms + 1000, id="mem_empty_2", summary="Second memory"))
        results = db.search_relevant("user:test", "", limit=10)
        assert len(results) == 2

    def test_fts_fallback(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_fallback_1", summary="User prefers Python"))
        # Special chars that would break FTS syntax
        results = db.search_relevant("user:test", "Py*thon", limit=10)
        # Should not raise, may use LIKE fallback
        assert isinstance(results, list)


class TestPromoteToDurable:
    def test_correct_conditions(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_promote_1",
                           scope="active", evidence_kind="direct", evidence_count=5))
        db.insert(_make_row(now_ms, id="mem_nopromote_1",
                           scope="active", evidence_kind="inferred", evidence_count=1))
        promoted = db.promote_to_durable("user:test")
        assert promoted == 1
        row = db.get_by_id("mem_promote_1")
        assert row["scope"] == "durable"


class TestPruneStale:
    def test_active_inferred_dismissed(self, db, now_ms):
        old = now_ms - 22 * 24 * 60 * 60 * 1000
        db.insert(_make_row(old, id="mem_stale_1",
                           scope="active", evidence_kind="inferred", last_seen_at=old))
        result = db.prune_stale("user:test")
        assert result["active_pruned"] >= 1
        row = db.get_by_id("mem_stale_1")
        assert row["dismissed"] == 1

    def test_durable_decayed(self, db, now_ms):
        old = now_ms - 121 * 24 * 60 * 60 * 1000
        db.insert(_make_row(old, id="mem_dur_stale_1",
                           scope="durable", evidence_kind="inferred",
                           confidence=0.3, last_seen_at=old))
        result = db.prune_stale("user:test")
        assert result["durable_pruned"] >= 1


class TestMetaCRUD:
    def test_set_get_delete(self, db):
        db.set_meta("test_key", "test_value")
        assert db.get_meta("test_key") == "test_value"
        db.delete_meta("test_key")
        assert db.get_meta("test_key") is None

    def test_get_missing(self, db):
        assert db.get_meta("nonexistent") is None


class TestCountByType:
    def test_correct_counts(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_cnt_1", type="preference"))
        db.insert(_make_row(now_ms, id="mem_cnt_2", type="preference"))
        db.insert(_make_row(now_ms, id="mem_cnt_3", type="goal"))
        counts = db.count_by_type("user:test")
        assert counts["preference"] == 2
        assert counts["goal"] == 1


class TestTotalActive:
    def test_excludes_dismissed(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_tot_1"))
        db.insert(_make_row(now_ms, id="mem_tot_2", dismissed=1))
        assert db.total_active("user:test") == 1


class TestMarkUsed:
    def test_updates_last_used(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_used_1"))
        db.mark_used(["mem_used_1"], "test query")
        row = db.get_by_id("mem_used_1")
        assert row["last_used_at"] is not None
        assert row["last_used_query"] == "test query"


class TestHardDeleteDismissed:
    def test_physical_deletion(self, db, now_ms):
        db.insert(_make_row(now_ms, id="mem_hard_1", dismissed=1))
        db.insert(_make_row(now_ms, id="mem_hard_2"))
        deleted = db.hard_delete_dismissed("user:test")
        assert deleted == 1
        assert db.get_by_id("mem_hard_1") is None
        assert db.get_by_id("mem_hard_2") is not None
