# Second Brain Memory Provider — Implementation Plan

> **For Hermes:** Use Claude Code to implement this plan task-by-task on `feat/second-brain` branch.

**Goal:** Port Mercury Agent's Second Brain memory system into Hermes as a plugin memory provider, using Python + SQLite (stdlib `sqlite3`) + FTS5.

**Architecture:** A `SecondBrainProvider` (extends `MemoryProvider`) backed by a `SecondBrainDB` (SQLite wrapper). Implements the full lifecycle: extraction → storage → FTS5 recall → merge/conflict resolution → consolidation → pruning. Registered via the existing plugin memory system under `plugins/memory/second_brain/`.

**Tech Stack:** Python 3.11+, stdlib `sqlite3` (FTS5), Hermes `MemoryProvider` ABC.

**Source of Truth (Mercury reference):** `/tmp/mercury-test/node_modules/@cosmicstack/mercury-agent/dist/index.js` lines 658-1520. All design decisions below are extracted and adapted from this source.

---

## Task 1: Create branch + project skeleton

**Objective:** Create the feature branch and directory structure.

**Files:**
- Create: `plugins/memory/second_brain/__init__.py`
- Create: `plugins/memory/second_brain/db.py`
- Create: `plugins/memory/second_brain/provider.py`
- Create: `plugins/memory/second_brain/helpers.py`

**Step 1:** Create branch
```bash
cd /home/biem/code/public-project/hermes-agent
git checkout -b feat/second-brain
```

**Step 2:** Create directory structure
```bash
mkdir -p plugins/memory/second_brain
touch plugins/memory/second_brain/__init__.py plugins/memory/second_brain/db.py plugins/memory/second_brain/provider.py plugins/memory/second_brain/helpers.py
```

**Step 3:** Commit
```bash
git add plugins/memory/second_brain/
git commit -m "feat(second-brain): scaffold plugin directory"
```

---

## Task 2: Implement `helpers.py` — Pure utility functions

**Objective:** Implement the stateless helper functions ported from Mercury: tokenize, normalize, overlap_score, has_conflict, memory_health_score, effective_confidence, is_row_stale, generate_id, clamp, infer_scope, pick_better_summary, should_store_candidate.

**File:** `plugins/memory/second_brain/helpers.py`

**Memory Types (10 types):**
```
identity, preference, goal, project, habit, decision, constraint, relationship, episode, reflection
```

**Key Constants:**
- `MIN_CONFIDENCE = 0.55`
- `MERGE_OVERLAP_THRESHOLD = 0.74`
- `ACTIVE_SCOPE_TYPES = {"goal", "project", "decision", "episode"}`
- `PREFERRED_PROFILE_TYPES = ["identity", "preference", "goal", "project", "constraint", "habit"]`

**Functions to implement:**

```python
import math
import re
import time
import uuid

MIN_CONFIDENCE = 0.55
MERGE_OVERLAP_THRESHOLD = 0.74
ACTIVE_SCOPE_TYPES = frozenset({"goal", "project", "decision", "episode"})
MEMORY_TYPES = frozenset({
    "identity", "preference", "goal", "project", "habit",
    "decision", "constraint", "relationship", "episode", "reflection",
})
PREFERRED_PROFILE_TYPES = ["identity", "preference", "goal", "project", "constraint", "habit"]
MAX_SUMMARY_LEN = 220
MIN_SUMMARY_LEN = 12


def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))


def tokenize(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"[^a-z0-9\u4e00-\u9fff]+", text.lower()) if t.strip() and len(t.strip()) >= 2]


def normalize(text: str) -> str:
    return " ".join(tokenize(text))


def overlap_score(a: str, b: str) -> float:
    a_terms = set(a.split())
    b_terms = set(b.split())
    if not a_terms or not b_terms:
        return 0.0
    overlap = sum(1 for t in a_terms if t in b_terms)
    return overlap / max(len(a_terms), len(b_terms))


def generate_id(prefix: str = "mem") -> str:
    ts = int(time.time() * 1000)
    rand = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts:x}{rand}"


def infer_scope(memory_type: str) -> str:
    return "active" if memory_type in ACTIVE_SCOPE_TYPES else "durable"


def pick_better_summary(existing: str, incoming: str) -> str:
    if len(incoming) > len(existing) and len(incoming) <= MAX_SUMMARY_LEN:
        return incoming.strip()
    return existing.strip()


def effective_confidence(confidence: float, evidence_kind: str, scope: str, updated_at: int) -> float:
    age_days = (time.time() * 1000 - updated_at) / (1000 * 60 * 60 * 24)
    c = confidence
    if evidence_kind == "inferred":
        c -= min(0.2, age_days / 365)
    elif evidence_kind == "manual":
        c += 0.06
    elif evidence_kind == "direct":
        c += 0.03
    if scope == "active":
        c -= min(0.18, age_days / 120)
    return clamp(c, 0.0, 1.0)


def is_row_stale(scope: str, evidence_kind: str, updated_at: int) -> bool:
    age_days = (time.time() * 1000 - updated_at) / (1000 * 60 * 60 * 24)
    if scope == "active":
        return age_days > 21
    if evidence_kind == "inferred":
        return age_days > 120
    return age_days > 365


def memory_health_score(row: dict) -> float:
    """Compute a composite health score for ranking memories."""
    c = effective_confidence(
        row["confidence"], row["evidence_kind"],
        row["scope"], row["updated_at"]
    )
    score = (
        row["importance"] * 0.35
        + row["durability"] * 0.25
        + c * 0.25
        + min(row["evidence_count"], 5) / 5 * 0.15
        + (0.08 if row["scope"] == "active" else 0)
        - (0.3 if row.get("superseded_by") else 0)
        - (0.12 if is_row_stale(row["scope"], row["evidence_kind"], row["updated_at"]) else 0)
    )
    return score


def has_conflict(a: str, b: str) -> bool:
    """Check if two summaries express contradictory facts."""
    left, right = a.lower(), b.lower()
    if left == right:
        return False
    polarity_pairs = [
        ("prefers", "does not prefer"),
        ("likes", "does not like"),
        ("wants", "does not want"),
        ("is building", "is not building"),
        ("uses", "does not use"),
        ("enabled", "disabled"),
    ]
    for positive, negative in polarity_pairs:
        l_pos_r_neg = positive in left and negative in right
        l_neg_r_pos = negative in left and positive in right
        if l_pos_r_neg or l_neg_r_pos:
            clean_left = normalize(left.replace(positive, "").replace(negative, ""))
            clean_right = normalize(right.replace(positive, "").replace(negative, ""))
            return overlap_score(clean_left, clean_right) >= 0.5
    negation_words = ["not", "never", "no longer", "avoid", "against", "disabled"]
    left_has_neg = any(w in left for w in negation_words)
    right_has_neg = any(w in right for w in negation_words)
    if left_has_neg != right_has_neg:
        return overlap_score(normalize(left), normalize(right)) >= 0.7
    return False


def should_store_candidate(candidate: dict) -> bool:
    summary = candidate.get("summary", "").strip()
    if len(summary) < MIN_SUMMARY_LEN or len(summary) > MAX_SUMMARY_LEN:
        return False
    if candidate.get("confidence", 0) < MIN_CONFIDENCE:
        return False
    if candidate.get("durability", 0) < 0.4 and candidate.get("importance", 0) < 0.7:
        return False
    return True
```

**Test:** `pytest tests/plugins/test_second_brain_helpers.py -v`

---

## Task 3: Implement `db.py` — SQLite + FTS5 database layer

**Objective:** Implement `SecondBrainDB` class with full CRUD, FTS5 search, merge candidate finding, conflict detection, pruning, and metadata.

**File:** `plugins/memory/second_brain/db.py`

**Key details from Mercury:**

```python
class SecondBrainDB:
    """SQLite + FTS5 backed memory store, ported from Mercury Agent."""

    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")

    def init(self):
        """Create tables, indexes, FTS5, and triggers."""
        # memories table (20 columns) — exact schema from Mercury
        # memories_fts FTS5 virtual table
        # second_brain_meta key-value table
        # 5 indexes on (user_key, type/dismissed/updated_at/scope/evidence_kind)
        # 3 triggers: memories_ai, memories_ad, memories_au (sync FTS5)

    def insert(self, row: dict) -> None: ...
    def update(self, row: dict) -> None: ...  # dynamic field update
    def get_active(self, user_key: str) -> list[dict]: ...
    def get_by_id(self, memory_id: str) -> dict | None: ...
    def get_by_type(self, user_key: str, type: str) -> list[dict]: ...
    def find_merge_candidate(self, user_key: str, type: str, normalized_terms: list[str]) -> dict | None: ...
    def find_conflict_candidate(self, user_key: str, type: str, summary_terms: list[str]) -> dict | None: ...
    def search_relevant(self, user_key: str, query: str, limit: int = 10) -> list[dict]:
        """FTS5 MATCH query with fallback to LIKE."""
        # Build FTS query from tokens joined by OR
        # On FTS syntax error, fallback to LIKE clauses
    def soft_delete(self, memory_id: str) -> bool: ...
    def clear_by_type(self, user_key: str, type: str | None = None) -> int: ...
    def hard_delete_dismissed(self, user_key: str) -> int: ...
    def promote_to_durable(self, user_key: str) -> int:
        """Promote active memories with 3+ direct/manual evidence to durable."""
    def prune_stale(self, user_key: str) -> dict:
        """Prune stale active (21 days), decay inferred durables (120 days), hard delete ancient."""
        # Returns {"active_pruned": N, "durable_pruned": N}
    def set_meta(self, key: str, value: str) -> None: ...
    def get_meta(self, key: str) -> str | None: ...
    def delete_meta(self, key: str) -> None: ...
    def count_by_type(self, user_key: str) -> list[dict]: ...
    def total_active(self, user_key: str) -> int: ...
    def mark_used(self, ids: list[str], query: str) -> None: ...
    def close(self) -> None: ...
```

**memories table DDL (exact from Mercury):**
```sql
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
```

**Test:** `pytest tests/plugins/test_second_brain_db.py -v`

---

## Task 4: Implement `provider.py` — MemoryProvider integration

**Objective:** Implement `SecondBrainProvider` that extends `MemoryProvider` ABC, providing the full memory lifecycle.

**File:** `plugins/memory/second_brain/provider.py`

```python
class SecondBrainProvider(MemoryProvider):
    """Plugin memory provider backed by SecondBrainDB (SQLite + FTS5)."""

    name = "second_brain"
    
    def __init__(self, max_records: int = 50, db_path: str | None = None):
        self._max_records = max_records
        self._db_path = db_path
        self._db: SecondBrainDB | None = None
        self._user_key = "user:owner"
        self._learning_paused = False
        self._last_consolidate_at = 0
        self._consolidate_throttle_ms = 5 * 60 * 1000

    # MemoryProvider ABC methods:
    def is_available(self) -> bool: ...   # Always True (local SQLite)
    def initialize(self, session_id, **kwargs): ...
    def system_prompt_block(self) -> str: ...
    def prefetch(self, query, *, session_id="") -> str: ...
    def sync_turn(self, user_msg, assistant_response): ...
    def shutdown(self): ...

    # Core methods (ported from Mercury UserMemoryStore):
    def remember(self, candidates: list[dict], source: str = "conversation") -> list[dict]:
        """Store new memories with merge/conflict resolution."""
        # For each candidate:
        #   1. should_store_candidate filter
        #   2. find_merge_candidate → merge if overlap >= 0.74
        #   3. find_conflict_candidate → resolve if conflict
        #   4. Otherwise insert new record
        #   5. enforce_max_records

    def retrieve_relevant(self, query: str, max_records: int = 5, max_chars: int = 900) -> dict:
        """FTS5 search + score + rank + budget-aware selection."""
        # Returns {"records": [...], "context": "..."}

    def consolidate(self) -> dict:
        """Build profile/active summaries + generate reflections."""
        # Throttled to 5-minute intervals
        # Returns {"profile_updated": bool, "reflection_count": int}

    def prune(self) -> dict:
        """Run prune_stale + hard_delete_dismissed."""
        # Returns {"active_pruned": N, "durable_pruned": N, "promoted": N}

    def get_summary(self) -> dict:
        """Return total count, by-type counts, profile/active summaries."""
    
    def search(self, query: str, limit: int = 10) -> list[dict]: ...
    def get_by_type(self, type: str) -> list[dict]: ...
    def get_recent(self, limit: int = 10) -> list[dict]: ...
    def clear(self) -> int: ...

    # Internal:
    def _merge_record(self, existing: dict, candidate: dict) -> dict | None: ...
    def _resolve_conflict(self, existing: dict, candidate: dict) -> str: ...
    def _enforce_max_records(self) -> None: ...
    def _insert_record(self, candidate: dict, source: str) -> dict | None: ...
    def _to_record(self, row: sqlite3.Row) -> dict: ...
    def _score_and_rank(self, rows: list[dict], query: str) -> list[dict]: ...
    def _build_profile_summary(self, records: list[dict]) -> str: ...
    def _build_active_summary(self, records: list[dict]) -> str: ...
    def _build_reflection_candidates(self, records: list[dict]) -> list[dict]: ...
```

**Test:** `pytest tests/plugins/test_second_brain_provider.py -v`

---

## Task 5: Write white-box tests for helpers

**Objective:** Unit test every function in `helpers.py` with edge cases.

**File:** `tests/plugins/test_second_brain_helpers.py`

**Test cases:**
1. `test_tokenize` — English, Chinese, mixed, empty, special chars
2. `test_normalize` — same inputs, verify output is normalized
3. `test_overlap_score` — identical terms (1.0), no overlap (0.0), partial
4. `test_clamp` — in range, below min, above max
5. `test_has_conflict` — polarity pairs, negation mismatch, no conflict
6. `test_effective_confidence` — inferred decay, manual boost, active scope decay
7. `test_is_row_stale` — active > 21d, inferred > 120d, otherwise > 365d
8. `test_memory_health_score` — high importance, superseded penalty, stale penalty
9. `test_should_store_candidate` — too short, too long, low confidence, OK
10. `test_infer_scope` — active types vs durable types
11. `test_pick_better_summary` — incoming longer but within limit, otherwise existing
12. `test_generate_id` — format check, uniqueness

---

## Task 6: Write white-box tests for db.py

**Objective:** Unit test SecondBrainDB with real SQLite (in-memory or temp file).

**File:** `tests/plugins/test_second_brain_db.py`

**Test cases:**
1. `test_init_creates_tables` — verify all tables, indexes, triggers exist
2. `test_insert_and_get_by_id` — insert a memory, retrieve by id, verify all fields
3. `test_update_partial_fields` — update only confidence and importance, verify other fields unchanged
4. `test_get_active_returns_undismissed` — dismissed memories excluded
5. `test_get_by_type` — filter by type
6. `test_soft_delete` — set dismissed=1, no longer in get_active
7. `test_find_merge_candidate` — similar summary found
8. `test_find_conflict_candidate` — contradictory summary found (negation mismatch)
9. `test_search_relevant_fts` — FTS5 MATCH returns ranked results
10. `test_search_relevant_fallback` — FTS syntax error falls back to LIKE
11. `test_promote_to_durable` — active memories with 3+ direct evidence promoted
12. `test_prune_stale` — active >21d pruned, inferred >120d decayed
13. `test_meta_crud` — set/get/delete meta
14. `test_count_by_type` — correct counts per type
15. `test_total_active` — count excludes dismissed
16. `test_mark_used` — updates last_used_at and last_used_query
17. `test_hard_delete_dismissed` — physically removes dismissed rows

---

## Task 7: Write functional/effect tests for provider

**Objective:** Integration-style tests that verify the full memory lifecycle end-to-end.

**File:** `tests/plugins/test_second_brain_provider.py`

**Test cases:**
1. `test_lifecycle` — initialize → remember → retrieve → consolidate → prune → shutdown
2. `test_remember_stores_valid_candidates` — valid candidate stored, invalid rejected
3. `test_remember_merges_similar` — two similar memories merge into one with higher evidence
4. `test_remember_resolves_conflict` — conflicting memory: higher confidence wins
5. `test_retrieve_relevant_returns_context` — FTS5 search returns formatted context string
6. `test_retrieve_relevant_respects_budget` — max_records and max_chars limits enforced
7. `test_consolidate_builds_profile` — profile summary built from identity/preference/goal
8. `test_consolidate_generates_reflections` — 2+ preferences → reflection generated
9. `test_consolidate_throttled` — second call within 5 minutes is no-op
10. `test_prune_removes_stale` — stale active memories dismissed and hard-deleted
11. `test_enforce_max_records` — oldest/lowest-health memories dismissed when over limit
12. `test_is_available` — always True
13. `test_system_prompt_block` — returns non-empty status text
14. `test_prefetch_returns_context` — prefetch calls retrieve_relevant under the hood
15. `test_search_by_query` — search returns matching records
16. `test_clear` — all memories dismissed
17. `test_cross_session_persistence` — close DB, reopen, data still there (file-based DB)
18. `test_profile_summary_in_context` — retrieve_relevant includes profile when no FTS matches

---

## Task 8: Register plugin + run all tests

**Objective:** Register the provider in the plugin system and verify all tests pass.

**Files:**
- Modify: `plugins/memory/__init__.py` — add second_brain to discovery

**Step 1:** Register plugin
Add `second_brain` to the plugin memory discovery list.

**Step 2:** Run tests
```bash
cd /home/biem/code/public-project/hermes-agent
python -m pytest tests/plugins/test_second_brain_helpers.py tests/plugins/test_second_brain_db.py tests/plugins/test_second_brain_provider.py -v --tb=short
```

**Step 3:** Run existing test suite to check for regressions
```bash
python -m pytest tests/agent/test_memory_provider.py tests/agent/test_memory_user_id.py -v --tb=short
```

**Step 4:** Commit
```bash
git add -A
git commit -m "feat(second-brain): implement Mercury-style Second Brain memory provider"
```
