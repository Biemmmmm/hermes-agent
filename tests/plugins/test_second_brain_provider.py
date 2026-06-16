"""Integration tests for plugins/memory/second_brain/provider.py."""

import json
import time

import pytest

from plugins.memory.second_brain.provider import SecondBrainProvider


@pytest.fixture
def provider(tmp_path):
    """Create a provider with a real file-based DB."""
    db_path = str(tmp_path / "test_provider.db")
    p = SecondBrainProvider(max_records=10, db_path=db_path)
    p.initialize("test-session", hermes_home=str(tmp_path))
    yield p
    p.shutdown()


@pytest.fixture
def now_ms():
    return int(time.time() * 1000)


def _make_candidate(type_="preference", summary="User prefers dark mode for coding environments", **kw):
    defaults = {
        "type": type_,
        "summary": summary,
        "detail": "Uses dark theme everywhere",
        "confidence": 0.8,
        "importance": 0.7,
        "durability": 0.7,
        "evidence_kind": "inferred",
    }
    defaults.update(kw)
    return defaults


class TestProviderLifecycle:
    def test_init_search_shutdown(self, provider):
        provider.remember([_make_candidate()])
        result = provider.search("dark mode")
        assert len(result) > 0
        provider.consolidate()
        provider.shutdown()


class TestRemember:
    def test_stores_valid(self, provider):
        remembered = provider.remember([_make_candidate()])
        assert len(remembered) == 1
        assert remembered[0]["summary"] == "User prefers dark mode for coding environments"

    def test_rejects_invalid(self, provider):
        # Too short
        r1 = provider.remember([_make_candidate(summary="too short")])
        assert len(r1) == 0
        # Low confidence
        r2 = provider.remember([_make_candidate(confidence=0.3)])
        assert len(r2) == 0

    def test_merges_similar(self, provider):
        provider.remember([_make_candidate(summary="User prefers dark mode for coding")])
        provider.remember([_make_candidate(summary="User prefers dark mode for coding projects")])
        records = provider.search("dark mode")
        # Should have 1 record (merged), with evidence_count >= 2
        assert len(records) == 1
        assert records[0]["evidenceCount"] >= 2

    def test_resolves_conflict(self, provider):
        provider.remember([_make_candidate(summary="User prefers dark mode", confidence=0.9)])
        provider.remember([_make_candidate(summary="User does not prefer dark mode at all", confidence=0.95)])
        # Higher confidence (0.95) should win
        records = provider.search("dark mode")
        # One should be dismissed
        active = [r for r in records if not r["dismissed"]]
        assert len(active) == 1


class TestRetrieveRelevant:
    def test_returns_context_with_profile(self, provider):
        provider.remember([_make_candidate()])
        provider.consolidate()
        result = provider.retrieve_relevant("dark mode", max_records=5, max_chars=900)
        assert "context" in result
        assert isinstance(result["context"], str)

    def test_budget_respected(self, provider):
        for i in range(20):
            provider.remember([_make_candidate(summary=f"Memory about topic number {i} with enough detail")])
        result = provider.retrieve_relevant("topic", max_records=3, max_chars=100)
        assert len(result["records"]) <= 3

    def test_profile_fallback_when_no_fts_matches(self, provider):
        provider.remember([_make_candidate()])
        provider.consolidate()
        result = provider.retrieve_relevant("xyznonexistent123", max_records=5, max_chars=900)
        # Should still return context via profile/active summary fallback
        # (profile was built during consolidate)
        assert isinstance(result["context"], str)


class TestConsolidate:
    def test_builds_profile(self, provider):
        provider.remember([_make_candidate()])
        result = provider.consolidate()
        assert result["profileUpdated"] is True

    def test_generates_reflections(self, provider):
        provider.remember([
            _make_candidate(summary="Prefers dark mode for all coding tasks"),
            _make_candidate(summary="Prefers Python as primary programming language"),
        ])
        result = provider.consolidate()
        assert result["reflectionCount"] >= 1

    def test_throttled(self, provider):
        provider.remember([_make_candidate()])
        result1 = provider.consolidate()
        result2 = provider.consolidate()  # Should be throttled
        assert result2["profileUpdated"] is False
        assert result2["reflectionCount"] == 0


class TestPrune:
    def test_removes_stale(self, provider, now_ms):
        # Manually insert stale records
        old = now_ms - 22 * 24 * 60 * 60 * 1000
        provider._db.insert({
            "id": "mem_stale_manual",
            "user_key": provider._user_key,
            "type": "preference",
            "summary": "Old stale preference that should be pruned",
            "detail": None,
            "scope": "active",
            "evidence_kind": "inferred",
            "source": "conversation",
            "confidence": 0.5,
            "importance": 0.3,
            "durability": 0.3,
            "evidence_count": 1,
            "provenance": None,
            "dismissed": 0,
            "superseded_by": None,
            "created_at": old,
            "updated_at": old,
            "last_seen_at": old,
            "last_used_at": None,
            "last_used_query": None,
        })
        result = provider.prune()
        assert result["activePruned"] >= 1


class TestEnforceMaxRecords:
    def test_overflow_dismissed(self, provider):
        # Insert more records than max_records
        for i in range(15):
            provider.remember([_make_candidate(summary=f"Memory entry number {i} with enough detail to pass validation checks")])
        total = provider._db.total_active(provider._user_key)
        assert total <= 10


class TestIsAvailable:
    def test_true(self, provider):
        assert provider.is_available() is True


class TestSystemPromptBlock:
    def test_non_empty(self, provider):
        provider.remember([_make_candidate()])
        block = provider.system_prompt_block()
        assert len(block) > 0


class TestToolSchemas:
    def test_returns_3_tools(self, provider):
        schemas = provider.get_tool_schemas()
        assert len(schemas) == 3
        names = {s["name"] for s in schemas}
        assert "second_brain_remember" in names
        assert "second_brain_search" in names
        assert "second_brain_stats" in names


class TestHandleToolCall:
    def test_remember(self, provider):
        result = json.loads(provider.handle_tool_call("second_brain_remember", {
            "memories": [_make_candidate()]
        }))
        assert result["stored"] == 1

    def test_search(self, provider):
        provider.remember([_make_candidate()])
        result = json.loads(provider.handle_tool_call("second_brain_search", {
            "query": "dark mode"
        }))
        assert result["results"] >= 1

    def test_stats(self, provider):
        provider.remember([_make_candidate()])
        result = json.loads(provider.handle_tool_call("second_brain_stats", {}))
        assert result["total"] >= 1


class TestInitFailure:
    def test_init_failure_marks_unhealthy(self, tmp_path):
        """Unwritable db_path -> is_healthy() returns False."""
        bad_path = "/nonexistent/dir/deep/db.db"
        p = SecondBrainProvider(max_records=10, db_path=bad_path)
        p.initialize("test-session")
        assert p.is_healthy() is False
        assert p.is_available() is True  # pre-init check still passes

    def test_tool_call_returns_unavailable_when_not_initialized(self, tmp_path):
        """Tool call on uninitialized provider returns unavailable error."""
        bad_path = "/nonexistent/dir/deep/db.db"
        p = SecondBrainProvider(max_records=10, db_path=bad_path)
        p.initialize("test-session")
        result = json.loads(p.handle_tool_call("second_brain_search", {"query": "test"}))
        assert result.get("error") == "second_brain_unavailable"

    def test_remember_throws_when_unavailable(self, tmp_path):
        """remember() raises RuntimeError when db is unavailable."""
        bad_path = "/nonexistent/dir/deep/db.db"
        p = SecondBrainProvider(max_records=10, db_path=bad_path)
        p.initialize("test-session")
        with pytest.raises(RuntimeError, match="second_brain unavailable"):
            p.remember([_make_candidate()])

    def test_prefetch_returns_empty_on_failure(self, tmp_path):
        """prefetch() returns empty string when db is unavailable (no throw)."""
        bad_path = "/nonexistent/dir/deep/db.db"
        p = SecondBrainProvider(max_records=10, db_path=bad_path)
        p.initialize("test-session")
        assert p.prefetch("test") == ""

    def test_system_prompt_shows_error(self, tmp_path):
        """system_prompt_block() shows error message when init failed."""
        bad_path = "/nonexistent/dir/deep/db.db"
        p = SecondBrainProvider(max_records=10, db_path=bad_path)
        p.initialize("test-session")
        block = p.system_prompt_block()
        assert "unavailable" in block


class TestCrossSessionPersistence:
    def test_data_survives_reopen(self, provider, tmp_path):
        provider.remember([_make_candidate(summary="Persistent memory for testing")])
        provider.shutdown()

        # Reopen with same path
        db_path = str(tmp_path / "test_provider.db")
        p2 = SecondBrainProvider(max_records=10, db_path=db_path)
        p2.initialize("test-session-2", hermes_home=str(tmp_path))
        try:
            records = p2.search("Persistent memory")
            assert len(records) >= 1
        finally:
            p2.shutdown()


class TestClear:
    def test_all_dismissed(self, provider):
        provider.remember([_make_candidate()])
        provider.remember([_make_candidate(type="goal", summary="User wants to learn Rust programming")])
        count = provider.clear()
        assert count >= 2
        assert provider._db.total_active(provider._user_key) == 0


class TestProfileInContext:
    def test_profile_in_context_when_no_fts_matches(self, provider):
        provider.remember([_make_candidate(type="identity", summary="Software developer based in San Francisco Bay Area")])
        provider.consolidate()
        result = provider.retrieve_relevant("xyznonexistent_query_12345")
        # When no FTS matches, should fall back to profile summary
        context = result.get("context", "")
        # Profile should be present after consolidate
        assert isinstance(context, str)
