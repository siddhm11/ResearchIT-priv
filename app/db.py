"""
SQLite database layer.

Tables
──────
interactions        – every user action (save, not_interested, click, view)
paper_metadata      – arXiv API response cache (title, abstract, …)

Phase 4.5 instrumentation columns (interactions table):
  ranker_version    – identifies which pipeline version served the paper
  candidate_source  – granular origin: 'cluster_0', 'exploration', 'ewma', etc.
  cluster_id        – which interest cluster served this paper (NULL if N/A)
"""
import aiosqlite
import hashlib
import json
import uuid as _uuid
from app.config import DB_PATH

# ── DDL ───────────────────────────────────────────────────────────────────────

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS interactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          TEXT    NOT NULL,
    paper_id         TEXT    NOT NULL,
    event_type       TEXT    NOT NULL,   -- save | not_interested | click | view
    source           TEXT,               -- search | recommendation
    position         INTEGER,
    query_id         TEXT,
    ranker_version   TEXT,               -- Phase 4.5: pipeline version tag
    candidate_source TEXT,               -- Phase 4.5: 'cluster_0' | 'exploration' | 'ewma' | 'qdrant_recommend'
    cluster_id       INTEGER,            -- Phase 4.5: interest cluster index (NULL if N/A)
    timestamp        TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_ui_user_ts
    ON interactions(user_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_ui_user_paper
    ON interactions(user_id, paper_id);

-- Cache of paper metadata fetched from the arXiv API
CREATE TABLE IF NOT EXISTS paper_metadata (
    arxiv_id    TEXT PRIMARY KEY,
    title       TEXT,
    abstract    TEXT,
    authors     TEXT,   -- JSON array string
    category    TEXT,
    published   TEXT,
    cached_at   TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Phase 2a: EWMA user profile embeddings (long_term, short_term, negative)
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id           TEXT NOT NULL,
    profile_type      TEXT NOT NULL,  -- 'long_term' | 'short_term' | 'negative'
    vector            BLOB NOT NULL,  -- 4096 bytes (1024 × float32)
    interaction_count  INTEGER DEFAULT 0,
    updated_at        TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (user_id, profile_type)
);

-- Phase 2b: Ward clustering results (medoid paper IDs per interest cluster)
CREATE TABLE IF NOT EXISTS user_clusters (
    user_id         TEXT NOT NULL,
    cluster_idx     INTEGER NOT NULL,
    medoid_paper_id TEXT NOT NULL,
    importance      REAL NOT NULL,
    paper_ids       TEXT NOT NULL,  -- JSON array of arxiv_ids
    medoid_embedding_blob BLOB,    -- Phase 6.3: persisted medoid for zero-vector fallback
    computed_at     TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (user_id, cluster_idx)
);

-- Phase 5: Onboarding state and category selections
CREATE TABLE IF NOT EXISTS user_onboarding (
    user_id              TEXT PRIMARY KEY,
    selected_categories  TEXT,        -- JSON array of group keys: ["nlp", "cv", "ml"]
    onboarding_completed INTEGER DEFAULT 0,  -- 0 = in progress, 1 = done
    created_at           TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at           TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Phase 6.5 B3: Append-only cluster history (current-state still in user_clusters)
CREATE TABLE IF NOT EXISTS cluster_snapshots (
    user_id              TEXT NOT NULL,
    snapshot_id          TEXT NOT NULL,           -- UUID, one per recluster event
    cluster_idx          INTEGER NOT NULL,        -- stable index after Hungarian
    medoid_paper_id      TEXT NOT NULL,
    importance           REAL NOT NULL,
    paper_ids            TEXT NOT NULL,           -- JSON array
    medoid_embedding_blob BLOB,
    snapshot_date        TEXT NOT NULL DEFAULT (datetime('now')),
    paper_ids_hash       TEXT NOT NULL,           -- sha256(sorted(paper_ids))[:16]
    PRIMARY KEY (user_id, snapshot_id, cluster_idx)
);
CREATE INDEX IF NOT EXISTS idx_snap_user_date
    ON cluster_snapshots(user_id, snapshot_date DESC);
CREATE INDEX IF NOT EXISTS idx_snap_hash
    ON cluster_snapshots(paper_ids_hash);

-- What the feed has SHOWN a user, as opposed to what they acted on.
--
-- `seen` (saves + dismissals) only remembers papers the user touched, so a
-- reader who refreshes without clicking anything was served the identical page
-- forever: the cold-start feed is a deterministic citation sort, and nothing
-- recorded that its ten papers had already been on screen.
--
-- The primary key is (user_id, paper_id) rather than an event id: this is a
-- "has this been on screen" set, not an event log, so re-showing a paper
-- refreshes shown_at instead of appending a row. That bounds the table by
-- distinct papers shown rather than by refresh count.
--
-- Deliberately NOT replicated to Turso by app/turso_sync.py. It is high-volume
-- and low-value-per-row, and losing it on restart degrades to exactly today's
-- behaviour (some repeats) rather than to anything broken.
CREATE TABLE IF NOT EXISTS feed_impressions (
    user_id   TEXT NOT NULL,
    paper_id  TEXT NOT NULL,
    shown_at  TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (user_id, paper_id)
);
CREATE INDEX IF NOT EXISTS idx_impr_user_time
    ON feed_impressions(user_id, shown_at DESC);

-- The exposure LOG, as distinct from the suppression SET above.
--
-- feed_impressions answers "has this paper been on screen for this user", and
-- its (user_id, paper_id) key is right for that question. It cannot answer the
-- questions Phase 7 exists to ask, because a paper shown on five feeds is one
-- row there: you cannot count exposures, so click-through rate has a numerator
-- and no denominator, and the propensity work in §3.4b has nothing to pair
-- with.
--
-- So exposures are recorded separately and append-only, carrying the same
-- §3.11 fields the interaction log carries. The join key is query_id: one feed
-- request writes one query_id across all its rows on both sides, which is what
-- makes per-feed CTR, position-debiased engagement and IPS/SNIPS computable.
--
-- `tier` is stored explicitly rather than derived from candidate_source. The
-- source strings are a serving detail that has already changed twice; the tier
-- is the thing analysis groups by, and reconstructing it later from a string
-- vocabulary that has drifted is exactly the retrofit §3.11 warns about.
--
-- Also NOT replicated to Turso, for the same reason as feed_impressions and
-- more so: this is the highest-volume table in the system.
CREATE TABLE IF NOT EXISTS feed_exposures (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          TEXT    NOT NULL,
    paper_id         TEXT    NOT NULL,
    query_id         TEXT,
    position         INTEGER,
    tier             INTEGER,
    candidate_source TEXT,
    cluster_id       INTEGER,
    propensity       REAL,
    policy_id        TEXT,
    shown_at         TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_expo_query
    ON feed_exposures(query_id);
CREATE INDEX IF NOT EXISTS idx_expo_user_time
    ON feed_exposures(user_id, shown_at DESC);

-- Which curated collections a user follows. The collections themselves are
-- repo content (data/collections/*.json); this is the user-data half.
-- Generated plain-language explanations, content-addressed (doc 07 §A.4).
--
-- Keyed on a hash of (arxiv_id, abstract, prompt_version, actual model) rather than on
-- arxiv_id, so a backfilled full abstract is a different entry and cannot keep
-- serving an explanation generated from a 500-char stump. Shared across users,
-- not per-user: the explanation is a property of the paper.
--
-- `id` exists for replication (app/turso_sync.py): an AUTOINCREMENT integer is
-- an exact watermark, where a one-second timestamp skips rows when a batch
-- boundary falls inside a burst. INSERT OR REPLACE on cache_key deletes the old
-- row and inserts a new one with a higher id, so an update is pushed again.
CREATE TABLE IF NOT EXISTS paper_explanations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key   TEXT NOT NULL UNIQUE,
    arxiv_id    TEXT NOT NULL,
    explanation TEXT NOT NULL,
    model       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_explanations_paper ON paper_explanations(arxiv_id);

-- One row per paper whose arXiv HTML page has been read (app/paper_source_svc.py).
-- Replicated, so kept slim: at most 24 figures with captions cut to 300
-- characters, no paragraph text. `status` is ok | no_html | error.
CREATE TABLE IF NOT EXISTS paper_sources (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id        TEXT NOT NULL UNIQUE,
    status          TEXT NOT NULL,
    version         TEXT,
    licence         TEXT,
    licence_text    TEXT,
    figures_json    TEXT,
    n_figures       INTEGER DEFAULT 0,
    n_sections      INTEGER DEFAULT 0,
    n_paragraphs    INTEGER DEFAULT 0,
    code_repo       TEXT,
    code_stars      INTEGER,
    code_checked_at TEXT,
    parser_version  INTEGER,
    fetched_at      TEXT NOT NULL DEFAULT (datetime('now')),
    error           TEXT
);

-- The bulky half of a parsed page, local only: cheap to rebuild with one
-- fetch, and pruned to the most recently used papers.
CREATE TABLE IF NOT EXISTS paper_fulltext (
    arxiv_id      TEXT PRIMARY KEY,
    version       TEXT,
    title         TEXT,
    abstract      TEXT,
    sections_json TEXT,
    figures_json  TEXT,
    tables_json   TEXT,
    fetched_at    TEXT NOT NULL DEFAULT (datetime('now')),
    last_used_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS paper_paragraphs (
    arxiv_id        TEXT NOT NULL,
    anchor          TEXT NOT NULL,
    section_anchor  TEXT,
    ord             INTEGER NOT NULL,
    text            TEXT NOT NULL,
    refs_json       TEXT,
    PRIMARY KEY (arxiv_id, anchor)
);

-- Every model call the redesign makes (app/llm.py): what it was for, roughly
-- how much it read and wrote, and its estimated cost. Replicated, so the daily
-- budget guard still knows today's spend after a restart.
CREATE TABLE IF NOT EXISTS llm_calls (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    feature     TEXT NOT NULL,
    provider    TEXT,
    model       TEXT,
    chars_in    INTEGER,
    chars_out   INTEGER,
    usd_est     REAL,
    latency_ms  INTEGER,
    status      TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    tokens_in     INTEGER,
    tokens_out    INTEGER,
    model_rank    INTEGER,
    truncated     INTEGER DEFAULT 0,
    requests_left INTEGER,
    tokens_left   INTEGER,
    subject       TEXT       -- the paper (arXiv id) or, for search, the query; search
                             -- queries are cleared after 90 days (app/analytics.py)
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_time ON llm_calls(created_at);

-- Daily counts per AI feature of what isn't a model call: cache hits and
-- misses, outcomes (declined, busy), points and quotes dropped by the checks,
-- reader reports (app/ai_usage.py). One row per day, feature and metric,
-- rewritten whole (new id) on each flush so turso_sync pushes it. Replicated.
-- Searches and the AI overviews shown for them (app/analytics.py). Query text
-- and overviews are cleared after 90 days; no reader is stored. Replicated.
CREATE TABLE IF NOT EXISTS search_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    query       TEXT,
    query_id    TEXT,
    n_results   INTEGER,
    mode        TEXT,
    rewritten   TEXT,
    latency_ms  INTEGER,
    owner       INTEGER DEFAULT 0,
    encode_ms    INTEGER,        -- stage times (app/hybrid_search_svc.py); NULL for
    rerank_ms    INTEGER,        -- a search answered from the cache
    retrieval_ms INTEGER,
    rewrite_ms   INTEGER,
    meta_ms      INTEGER,
    gap_s        INTEGER         -- since the previous search; NULL = first since a restart
);
CREATE INDEX IF NOT EXISTS idx_search_log_time ON search_log(created_at);
CREATE TABLE IF NOT EXISTS search_overviews (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key   TEXT NOT NULL UNIQUE,
    query       TEXT,
    paper_ids   TEXT,
    overview    TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per reader (anonymous cookie) per UTC day: what they did. owner = 1
-- for a browser holding the preview token (app/analytics.py). Rewritten whole
-- on each flush so turso_sync pushes it. Replicated.
CREATE TABLE IF NOT EXISTS reader_days (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    day         TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    owner       INTEGER DEFAULT 0,
    pages       INTEGER DEFAULT 0,
    searches    INTEGER DEFAULT 0,
    feed_pages  INTEGER DEFAULT 0,
    opens       INTEGER DEFAULT 0,
    saves       INTEGER DEFAULT 0,
    passes      INTEGER DEFAULT 0,
    asks        INTEGER DEFAULT 0,
    UNIQUE (day, user_id)
);

CREATE TABLE IF NOT EXISTS ai_daily (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    day     TEXT NOT NULL,
    feature TEXT NOT NULL,
    metric  TEXT NOT NULL,
    n       INTEGER NOT NULL DEFAULT 0,
    UNIQUE (day, feature, metric)
);

-- The daily operations digest (app/ops_digest.py): errors per module, boots,
-- search and feed times, one number per UTC day per metric. Replicated.
CREATE TABLE IF NOT EXISTS ops_daily (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    day     TEXT NOT NULL,
    metric  TEXT NOT NULL,
    n       INTEGER,
    UNIQUE (day, metric)
);

-- Briefings ("Three things to know", "How it works", "Where you'd use this"),
-- one per paper version, parser, prompt and model (app/briefing_svc.py).
-- status: ok | insufficient | failed. Replicated: each costs a model call.
CREATE TABLE IF NOT EXISTS paper_briefings (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key      TEXT NOT NULL UNIQUE,
    arxiv_id       TEXT NOT NULL,
    status         TEXT NOT NULL,
    briefing_json  TEXT,
    provider       TEXT,
    model          TEXT,
    prompt_version TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_briefings_paper ON paper_briefings(arxiv_id);

-- Ask this paper (app/ask_svc.py). Answers to the suggested questions are
-- cached per paper version, parser, question, prompt and model (replicated);
-- free-form questions are not cached.
CREATE TABLE IF NOT EXISTS paper_answers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key      TEXT NOT NULL UNIQUE,
    arxiv_id       TEXT NOT NULL,
    question_key   TEXT NOT NULL,
    answer_json    TEXT NOT NULL,
    model          TEXT,
    prompt_version TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Questions per reader per UTC day, for ASK_DAILY_CAP. Local only.
CREATE TABLE IF NOT EXISTS ask_usage (
    user_id  TEXT NOT NULL,
    day      TEXT NOT NULL,
    n        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);

-- One row per question, counts only: never the question's text. Local only
-- and pruned after 30 days. Ask never writes to `interactions`, so it can't
-- touch reading profiles.
CREATE TABLE IF NOT EXISTS ask_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT,
    arxiv_id       TEXT NOT NULL,
    question_len   INTEGER,
    question_key   TEXT,
    passages       INTEGER,
    quotes_kept    INTEGER,
    quotes_dropped INTEGER,
    cites_kept     INTEGER,
    cites_dropped  INTEGER,
    kind           TEXT,
    latency_ms     INTEGER,
    model          TEXT,
    status         TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Feed controls a reader used (the wide feed's interest filter and text
-- preference). Local only: cards a filter hid were still served and logged as
-- exposures, and this records that the reader chose to hide them.
CREATE TABLE IF NOT EXISTS ui_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT,
    event       TEXT NOT NULL,
    value       TEXT,
    query_id    TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- "Report a problem" on generated text. Replicated; reviewed by hand.
CREATE TABLE IF NOT EXISTS content_reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id    TEXT NOT NULL,
    feature     TEXT NOT NULL,
    reason      TEXT,
    user_id     TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Full abstracts for papers whose sidecar copy stops at 500 characters,
-- fetched from the arXiv API the first time someone opens them
-- (app/abstract_svc.py). The 2.9 GB sidecar ships inside the image and can't
-- change without a republish, so the repair lives here and is replicated.
CREATE TABLE IF NOT EXISTS paper_abstracts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id    TEXT NOT NULL UNIQUE,
    abstract    TEXT NOT NULL,
    source      TEXT,
    fetched_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- An unfollow keeps the row with active = 0, so replication can carry it
-- (turso_sync pushes rows changed since its watermark; a deleted row is not one).
CREATE TABLE IF NOT EXISTS collection_follows (
    user_id     TEXT NOT NULL,
    slug        TEXT NOT NULL,
    followed_at TEXT NOT NULL DEFAULT (datetime('now')),
    active      INTEGER NOT NULL DEFAULT 1,
    updated_at  TEXT,
    PRIMARY KEY (user_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_follow_user
    ON collection_follows(user_id);

-- A private link that opens a reader's library in another browser
-- (app/routers/library.py). One live link per reader; making a new one sets
-- revoked = 1 on the old row, which keeps it so replication carries the change.
CREATE TABLE IF NOT EXISTS library_links (
    token       TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    revoked     INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now')),
    uses        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_library_links_user
    ON library_links(user_id);

-- Monthly trend reports (app/trend_reports.py): one row per month, the topics
-- as last computed in that month. A past month is never written again.
-- Replicated, so a deploy keeps the archive.
CREATE TABLE IF NOT EXISTS trend_snapshots (
    month       TEXT PRIMARY KEY,
    computed_at TEXT,
    payload     TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

-- The weekly digest (app/digest_svc.py, app/routers/digest.py): one row per
-- reader. `token` is the private address of their digest page and feed (never
-- the user id); `email` is set only when they ask for it by email, and is
-- `active` only after they click the confirmation link. Unsubscribing keeps
-- the row (status 'unsubscribed', email cleared) so replication carries it.
CREATE TABLE IF NOT EXISTS digest_subscriptions (
    token          TEXT PRIMARY KEY,
    user_id        TEXT NOT NULL UNIQUE,
    email          TEXT,
    status         TEXT NOT NULL DEFAULT 'link',   -- link | pending | active | unsubscribed
    confirm_token  TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now')),
    confirmed_at   TEXT,
    last_sent_at   TEXT,
    updated_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


# ── Phase 4.5: ALTER TABLE migration for existing DBs ─────────────────────────
# SQLite does not support IF NOT EXISTS for columns, so we try/except.
_MIGRATION_4_5 = [
    "ALTER TABLE interactions ADD COLUMN ranker_version TEXT",
    "ALTER TABLE interactions ADD COLUMN candidate_source TEXT",
    "ALTER TABLE interactions ADD COLUMN cluster_id INTEGER",
]

# ── Phase 6.3: Persist medoid embeddings for Bug B fallback ───────────────────
_MIGRATION_6_3 = [
    "ALTER TABLE user_clusters ADD COLUMN medoid_embedding_blob BLOB",
]

# ── Phase 6.5 B2: Propensity + policy_id for counterfactual evaluation ────────
_MIGRATION_6_5 = [
    "ALTER TABLE interactions ADD COLUMN propensity REAL",
    "ALTER TABLE interactions ADD COLUMN policy_id TEXT",
]


# ── Redesign: which layout an interaction happened in ("list" or "grid2") ────
# A two-column feed changes how position relates to attention, so evaluation
# must be able to tell the layouts apart. Replicated: see turso_sync's T8 notes.
_MIGRATION_REDESIGN = [
    "ALTER TABLE interactions ADD COLUMN layout TEXT",
]

# ── AI usage: tokens and Groq's rate-limit window per model call ───────────
# (app/ai_usage.py). Replicated; turso_sync adds the remote columns too.
_MIGRATION_AI_USAGE = [
    "ALTER TABLE llm_calls ADD COLUMN tokens_in INTEGER",
    "ALTER TABLE llm_calls ADD COLUMN tokens_out INTEGER",
    "ALTER TABLE llm_calls ADD COLUMN model_rank INTEGER",
    "ALTER TABLE llm_calls ADD COLUMN truncated INTEGER DEFAULT 0",
    "ALTER TABLE llm_calls ADD COLUMN requests_left INTEGER",
    "ALTER TABLE llm_calls ADD COLUMN tokens_left INTEGER",
    "ALTER TABLE llm_calls ADD COLUMN subject TEXT",
]

# ── Search stage times, so speed after a quiet spell or a restart can be
# compared over days (/healthz/runtime loses its timings on every restart).
# Replicated; turso_sync adds the remote columns too.
_MIGRATION_SEARCH_TIMES = [
    "ALTER TABLE search_log ADD COLUMN encode_ms INTEGER",
    "ALTER TABLE search_log ADD COLUMN rerank_ms INTEGER",
    "ALTER TABLE search_log ADD COLUMN retrieval_ms INTEGER",
    "ALTER TABLE search_log ADD COLUMN rewrite_ms INTEGER",
    "ALTER TABLE search_log ADD COLUMN meta_ms INTEGER",
    "ALTER TABLE search_log ADD COLUMN gap_s INTEGER",
    # 1 when the browser had already run the page's script (app/visitor_check.py).
    "ALTER TABLE search_log ADD COLUMN js INTEGER",
]

# ── Follows replicated (2026-11-13): soft unfollow + a change time ───────────
_MIGRATION_FOLLOWS = [
    "ALTER TABLE collection_follows ADD COLUMN active INTEGER NOT NULL DEFAULT 1",
    "ALTER TABLE collection_follows ADD COLUMN updated_at TEXT",
]

# ── People, not browsers (2026-11-30): a reader-day counts as a person only
# when the page's script reported in from a browser that is not automated
# (app/analytics.py record_beacon). Replicated; turso_sync adds the remote columns.
_MIGRATION_PEOPLE = [
    "ALTER TABLE reader_days ADD COLUMN human INTEGER DEFAULT 0",
    "ALTER TABLE reader_days ADD COLUMN automated INTEGER DEFAULT 0",
    "ALTER TABLE reader_days ADD COLUMN active_s INTEGER DEFAULT 0",
    "ALTER TABLE reader_days ADD COLUMN source TEXT",
    "ALTER TABLE reader_days ADD COLUMN landing TEXT",
]

LAYOUTS = ("list", "grid2", "rows")      # rows: the list feed (FEED_LIST)


def normalise_layout(value: str | None) -> str | None:
    return value if value in LAYOUTS else None


async def init_db() -> None:
    """Create tables if they don't exist. Called once at startup."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(_SCHEMA)
        # Phase 4.5: add instrumentation columns to existing DBs
        for stmt in _MIGRATION_4_5:
            try:
                await db.execute(stmt)
            except Exception:
                pass  # Column already exists — safe to ignore
        # Phase 6.3: add medoid embedding blob for Bug B fallback
        for stmt in _MIGRATION_6_3:
            try:
                await db.execute(stmt)
            except Exception:
                pass  # Column already exists — safe to ignore
        # Phase 6.5 B2: add propensity + policy_id for SNIPS evaluation
        for stmt in _MIGRATION_6_5:
            try:
                await db.execute(stmt)
            except Exception:
                pass  # Column already exists — safe to ignore
        for stmt in (_MIGRATION_REDESIGN + _MIGRATION_AI_USAGE + _MIGRATION_SEARCH_TIMES
                     + _MIGRATION_FOLLOWS + _MIGRATION_PEOPLE):
            try:
                await db.execute(stmt)
            except Exception:
                pass  # Column already exists — safe to ignore
        await db.execute("UPDATE collection_follows SET updated_at = followed_at "
                         "WHERE updated_at IS NULL")
        await db.commit()
        await _rebuild_explanations_with_id(db)


_EXPLANATIONS_REBUILD = """
BEGIN;
ALTER TABLE paper_explanations RENAME TO paper_explanations_old;
CREATE TABLE paper_explanations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key   TEXT NOT NULL UNIQUE,
    arxiv_id    TEXT NOT NULL,
    explanation TEXT NOT NULL,
    model       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
INSERT INTO paper_explanations (cache_key, arxiv_id, explanation, model, created_at)
    SELECT cache_key, arxiv_id, explanation, model, created_at
    FROM paper_explanations_old ORDER BY created_at;
DROP TABLE paper_explanations_old;
CREATE INDEX IF NOT EXISTS idx_explanations_paper ON paper_explanations(arxiv_id);
COMMIT;
"""


async def _rebuild_explanations_with_id(db) -> None:
    """Give a pre-redesign paper_explanations table its `id` column.

    SQLite can't add an AUTOINCREMENT primary key to an existing table, so the
    table is rebuilt in one transaction, keeping every row. Every column the
    old code reads survives, so a rollback to the previous release still works.
    """
    cur = await db.execute("PRAGMA table_info(paper_explanations)")
    columns = {row[1] for row in await cur.fetchall()}
    if "id" in columns:
        return
    await db.executescript(_EXPLANATIONS_REBUILD)


# ── Interaction helpers ───────────────────────────────────────────────────────

async def log_interaction(
    user_id: str,
    paper_id: str,
    event_type: str,
    source: str | None = None,
    position: int | None = None,
    query_id: str | None = None,
    ranker_version: str | None = None,
    candidate_source: str | None = None,
    cluster_id: int | None = None,
    propensity: float | None = None,
    policy_id: str | None = None,
    layout: str | None = None,
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT INTO interactions
               (user_id, paper_id, event_type, source, position, query_id,
                ranker_version, candidate_source, cluster_id,
                propensity, policy_id, layout)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, paper_id, event_type, source, position, query_id,
             ranker_version, candidate_source, cluster_id,
             propensity, policy_id, normalise_layout(layout)),
        )
        await db.commit()


async def get_user_interactions(
    user_id: str, event_types: list[str] | None = None, limit: int = 50
) -> list[dict]:
    """Return recent interactions for a user, optionally filtered by event type."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if event_types:
            placeholders = ",".join("?" * len(event_types))
            cur = await db.execute(
                f"""SELECT paper_id, event_type, timestamp
                    FROM interactions
                    WHERE user_id = ?
                      AND event_type IN ({placeholders})
                    ORDER BY timestamp DESC
                    LIMIT ?""",
                [user_id, *event_types, limit],
            )
        else:
            cur = await db.execute(
                """SELECT paper_id, event_type, timestamp
                   FROM interactions
                   WHERE user_id = ?
                   ORDER BY timestamp DESC
                   LIMIT ?""",
                (user_id, limit),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


# What each kind of engagement says about a reader's taste (doc 06, 2026-11-08).
# A save is a decision; asking about a paper means working through it; opening
# one means it caught their interest. Pass is not here: it says "not this
# paper", which the negative profile already handles, never "not this field".
TASTE_WEIGHTS = {"save": 1.0, "ask": 0.6, "click": 0.3, "view": 0.3}
TASTE_WINDOW_DAYS = 30      # opens and questions older than this no longer shape interests
TASTE_ENGAGED_LIMIT = 60    # the most recent opened or asked papers the clusterer reads


async def get_taste_history(user_id: str, save_limit: int = 200,
                            engaged_limit: int = TASTE_ENGAGED_LIMIT,
                            days: int = TASTE_WINDOW_DAYS) -> list[dict]:
    """Papers that shape a reader's interests, newest signal first.

    Each row is {paper_id, timestamp, weight}: every current save at 1.0, plus
    papers opened (0.3) or asked about (0.6) in the last `days`, a paper taking
    its strongest signal. A paper the reader has since passed on or un-saved is
    left out whatever else they did with it. Ordered by event id, the true
    event order (see get_save_history).
    """
    if not user_id:
        return []
    saves = await get_save_history(user_id, limit=save_limit)
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(
            """SELECT paper_id, event_type, MAX(id), MAX(timestamp) FROM interactions
                WHERE user_id = ? AND event_type IN ('click', 'view', 'ask')
                  AND timestamp >= datetime('now', ?)
                GROUP BY paper_id, event_type""",
            (user_id, f"-{int(days)} days"))
        engaged = await cur.fetchall()
        cur = await conn.execute(
            """SELECT i.paper_id FROM interactions i
                WHERE i.user_id = ? AND i.event_type IN ('unsave', 'not_interested')
                  AND i.id = (SELECT MAX(x.id) FROM interactions x
                               WHERE x.user_id = i.user_id AND x.paper_id = i.paper_id
                                 AND x.event_type IN ('save', 'unsave', 'not_interested'))""",
            (user_id,))
        declined = {r[0] for r in await cur.fetchall()}
        cur = await conn.execute(
            "SELECT paper_id, MAX(id) FROM interactions WHERE user_id = ? AND event_type = 'save' "
            "GROUP BY paper_id", (user_id,))
        save_ids = dict(await cur.fetchall())

    rows = {r["paper_id"]: {"paper_id": r["paper_id"], "timestamp": r["timestamp"],
                            "weight": TASTE_WEIGHTS["save"], "_id": save_ids.get(r["paper_id"], 0)}
            for r in saves}
    others: dict[str, dict] = {}
    for pid, kind, last_id, ts in engaged:
        if pid in rows or pid in declined:
            continue
        row = others.setdefault(pid, {"paper_id": pid, "timestamp": ts, "weight": 0.0, "_id": 0})
        row["weight"] = max(row["weight"], TASTE_WEIGHTS[kind])
        if last_id > row["_id"]:
            row["_id"], row["timestamp"] = last_id, ts
    recent = sorted(others.values(), key=lambda r: -r["_id"])[:engaged_limit]
    out = sorted([*rows.values(), *recent], key=lambda r: -r["_id"])
    for r in out:
        del r["_id"]
    return out


async def get_save_history(user_id: str, limit: int = 200) -> list[dict]:
    """Currently-saved papers, newest first, with the time each was saved.

    Two things this does that `get_user_interactions` does not, both of which
    the clusterer needs:

      * It resolves the paper's CURRENT state rather than returning every event.
        A paper saved, un-saved and saved again is one row; a paper saved and
        then dismissed is absent. `user_state` gets the same answer by replaying
        events into a deque, but it is capped at REC_POSITIVE_LIMIT and cannot
        be asked for more.

      * It orders by `id`, not `timestamp`. Timestamps are second-resolution, so
        several saves made in the same second tie -- and the clusterer weights
        by recency, which makes an arbitrary tiebreak an arbitrary weighting.
        The autoincrement id is the true event order.
    """
    if not user_id:
        return []
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """SELECT i.paper_id, i.timestamp
                 FROM interactions i
                WHERE i.user_id = ?
                  AND i.event_type = 'save'
                  AND i.id = (SELECT MAX(x.id) FROM interactions x
                               WHERE x.user_id = i.user_id
                                 AND x.paper_id = i.paper_id
                                 AND x.event_type IN ('save', 'unsave', 'not_interested'))
                ORDER BY i.id DESC
                LIMIT ?""",
            (user_id, int(limit)),
        )
        return [dict(r) for r in await cur.fetchall()]


async def get_current_feedback(user_id: str) -> list[dict]:
    """Latest explicit decision per paper, newest first; opens are not votes."""
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(
            """SELECT i.paper_id, i.event_type, i.timestamp FROM interactions i
               WHERE i.user_id = ? AND i.event_type IN ('save', 'not_interested')
                 AND i.id = (SELECT MAX(x.id) FROM interactions x
                             WHERE x.user_id = i.user_id AND x.paper_id = i.paper_id
                               AND x.event_type IN ('save', 'unsave', 'not_interested'))
               ORDER BY i.id DESC""", (user_id,))
        return [dict(row) for row in await cur.fetchall()]


async def get_paper_activity(user_id: str, paper_ids: list[str]) -> dict[str, dict]:
    """What a reader has done with each paper beyond saving it: opened it (a
    click or a direct visit) and asked about it. One local read, for the
    Library's "not opened" / "asked" marks."""
    if not paper_ids:
        return {}
    marks = ",".join("?" * len(paper_ids))
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(
            f"""SELECT paper_id,
                       MAX(event_type IN ('click', 'view')) AS opened,
                       MAX(event_type = 'ask') AS asked
                FROM interactions
                WHERE user_id = ? AND paper_id IN ({marks}) AND event_type IN ('click', 'view', 'ask')
                GROUP BY paper_id""", (user_id, *paper_ids))
        return {pid: {"opened": bool(o), "asked": bool(a)} for pid, o, a in await cur.fetchall()}


# ── Metadata cache helpers ────────────────────────────────────────────────────

async def get_cached_metadata(arxiv_id: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM paper_metadata WHERE arxiv_id = ?", (arxiv_id,)
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def cache_metadata(paper: dict) -> None:
    """Upsert paper metadata dict into cache. Expects 'arxiv_id' key."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT OR REPLACE INTO paper_metadata
               (arxiv_id, title, abstract, authors, category, published)
               VALUES (:arxiv_id, :title, :abstract, :authors, :category, :published)""",
            paper,
        )
        await db.commit()


async def get_cached_metadata_batch(arxiv_ids: list[str]) -> dict[str, dict]:
    """Return {arxiv_id: metadata_dict} for all IDs found in cache."""
    if not arxiv_ids:
        return {}
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        placeholders = ",".join("?" * len(arxiv_ids))
        cur = await db.execute(
            f"SELECT * FROM paper_metadata WHERE arxiv_id IN ({placeholders})",
            arxiv_ids,
        )
        rows = await cur.fetchall()
        return {r["arxiv_id"]: dict(r) for r in rows}


# ── User profile helpers (Phase 2a) ──────────────────────────────────────────

async def get_user_profile(user_id: str, profile_type: str) -> dict | None:
    """Return profile row as dict, or None if not found."""
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(
            "SELECT vector, interaction_count FROM user_profiles "
            "WHERE user_id = ? AND profile_type = ?",
            (user_id, profile_type),
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def upsert_user_profile(
    user_id: str,
    profile_type: str,
    vector: bytes,
    interaction_count: int,
) -> None:
    """Insert or update a user profile embedding."""
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            """INSERT INTO user_profiles
               (user_id, profile_type, vector, interaction_count, updated_at)
               VALUES (?, ?, ?, ?, datetime('now'))
               ON CONFLICT(user_id, profile_type) DO UPDATE SET
                 vector = excluded.vector,
                 interaction_count = excluded.interaction_count,
                 updated_at = excluded.updated_at""",
            (user_id, profile_type, vector, interaction_count),
        )
        await conn.commit()


# ── User cluster helpers (Phase 2b) ──────────────────────────────────────────

async def save_user_clusters(user_id: str, clusters: list[dict]) -> None:
    """Replace all clusters for a user with new ones."""
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "DELETE FROM user_clusters WHERE user_id = ?", (user_id,)
        )
        for c in clusters:
            await conn.execute(
                """INSERT INTO user_clusters
                   (user_id, cluster_idx, medoid_paper_id, importance, paper_ids,
                    medoid_embedding_blob)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, c["cluster_idx"], c["medoid_paper_id"],
                 c["importance"], c["paper_ids"],
                 c.get("medoid_embedding_blob")),
            )
        await conn.commit()


async def get_user_clusters(user_id: str) -> list[dict]:
    """Return clusters for a user, ordered by importance desc."""
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(
            """SELECT cluster_idx, medoid_paper_id, importance, paper_ids,
                      medoid_embedding_blob, computed_at
               FROM user_clusters
               WHERE user_id = ?
               ORDER BY importance DESC""",
            (user_id,),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


# ── Paper metadata cache ──────────────────────────────────────────────────────

async def cache_turso_metadata_batch(papers: list[dict]) -> None:
    """
    Write Turso paper dicts to the paper_metadata SQLite cache.

    Called after every Turso fetch; interest labels read it back
    (get_cached_metadata_batch) without a network call.
    Silently skips rows missing required fields.
    """
    if not papers:
        return
    async with aiosqlite.connect(DB_PATH) as conn:
        for paper in papers:
            if not paper.get("arxiv_id"):
                continue
            try:
                await conn.execute(
                    """INSERT OR REPLACE INTO paper_metadata
                       (arxiv_id, title, abstract, authors, category, published)
                       VALUES (:arxiv_id, :title, :abstract, :authors, :category, :published)""",
                    {
                        "arxiv_id": paper.get("arxiv_id", ""),
                        "title": paper.get("title", ""),
                        "abstract": paper.get("abstract", ""),
                        "authors": paper.get("authors", "[]"),
                        "category": paper.get("category", ""),
                        "published": paper.get("published", ""),
                    },
                )
            except Exception:
                pass
        await conn.commit()


# ── Phase 5: Onboarding helpers ───────────────────────────────────────────────

async def save_onboarding_categories(
    user_id: str, categories: list[str]
) -> None:
    """Save or update user's selected category groups."""
    import json
    cats_json = json.dumps(categories)
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            """INSERT INTO user_onboarding (user_id, selected_categories, updated_at)
               VALUES (?, ?, datetime('now'))
               ON CONFLICT(user_id) DO UPDATE SET
                   selected_categories = excluded.selected_categories,
                   updated_at = datetime('now')""",
            (user_id, cats_json),
        )
        await conn.commit()


async def get_onboarding_state(user_id: str) -> dict | None:
    """Fetch onboarding data for a user.  Returns None if no row exists."""
    import json
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(
            "SELECT * FROM user_onboarding WHERE user_id = ?",
            (user_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        d = dict(row)
        # Parse categories JSON
        try:
            d["selected_categories"] = json.loads(d["selected_categories"] or "[]")
        except (json.JSONDecodeError, TypeError):
            d["selected_categories"] = []
        return d


async def complete_onboarding(user_id: str) -> None:
    """Mark user's onboarding as complete (upsert)."""
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            """INSERT INTO user_onboarding (user_id, onboarding_completed, updated_at)
               VALUES (?, 1, datetime('now'))
               ON CONFLICT(user_id) DO UPDATE SET
                   onboarding_completed = 1,
                   updated_at = datetime('now')""",
            (user_id,),
        )
        await conn.commit()


async def get_user_category_filter(user_id: str) -> set[str]:
    """Return the flat set of arXiv category codes for a user's selected groups."""
    state = await get_onboarding_state(user_id)
    if state is None:
        return set()
    from app.config import expand_category_groups
    return expand_category_groups(state["selected_categories"])


async def get_user_category_groups(user_id: str) -> dict[str, set[str]]:
    """The reader's selected interests, each mapped to its arXiv codes.

    Same source as get_user_category_filter, without flattening: starter feeds
    balance per interest, and flattening loses which codes belong together.
    """
    state = await get_onboarding_state(user_id)
    if state is None:
        return {}
    from app.config import expand_category_groups
    return {key: codes for key in state["selected_categories"]
            if (codes := expand_category_groups([key]))}


# ── Phase 6.5 B3: Cluster snapshot versioning ─────────────────────────────────

async def save_cluster_snapshot(user_id: str, clusters: list[dict]) -> str:
    """Append a new snapshot of the user's clusters. Returns snapshot_id.

    This is purely additive history — current-state queries still hit
    user_clusters. Retrospective queries hit cluster_snapshots.

    Each cluster dict must have: cluster_idx, medoid_paper_id, importance,
    paper_ids (list[str] or JSON string), optionally medoid_embedding_blob.
    """
    snapshot_id = str(_uuid.uuid4())
    async with aiosqlite.connect(DB_PATH) as conn:
        for c in clusters:
            paper_ids = c["paper_ids"]
            if isinstance(paper_ids, str):
                paper_ids = json.loads(paper_ids)
            paper_ids_hash = hashlib.sha256(
                json.dumps(sorted(paper_ids)).encode()
            ).hexdigest()[:16]
            await conn.execute(
                """INSERT INTO cluster_snapshots
                   (user_id, snapshot_id, cluster_idx, medoid_paper_id,
                    importance, paper_ids, medoid_embedding_blob, paper_ids_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, snapshot_id, c["cluster_idx"], c["medoid_paper_id"],
                 c["importance"], json.dumps(paper_ids),
                 c.get("medoid_embedding_blob"), paper_ids_hash),
            )
        await conn.commit()
    return snapshot_id


async def prune_old_snapshots(retention_days: int = 30) -> int:
    """Delete cluster snapshots older than retention_days. Returns rows deleted."""
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(
            "DELETE FROM cluster_snapshots WHERE snapshot_date < datetime('now', ?)",
            (f"-{retention_days} days",),
        )
        await conn.commit()
        return cur.rowcount


# ── Feed impressions ─────────────────────────────────────────────────────────
#
# See the feed_impressions DDL for why this exists and why it is not replicated.

async def record_impressions(user_id: str, paper_ids: list[str]) -> int:
    """Mark papers as having been shown to this user. Returns rows written.

    Upserts shown_at so a re-shown paper moves to the back of the eviction
    queue rather than accumulating rows.
    """
    if not user_id or not paper_ids:
        return 0
    rows = [(user_id, str(pid)) for pid in paper_ids if pid]
    if not rows:
        return 0
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.executemany(
            "INSERT INTO feed_impressions (user_id, paper_id, shown_at) "
            "VALUES (?, ?, datetime('now')) "
            "ON CONFLICT(user_id, paper_id) DO UPDATE SET shown_at = datetime('now')",
            rows,
        )
        await conn.commit()
    return len(rows)


def _as_int(value) -> int | None:
    """Coerce a template-facing field to an int, or None.

    The serving layer uses "" for "no cluster" because that is what renders as
    nothing in a template. The log wants NULL. `cluster_id` also arrives as a
    str on the round trip through hx-vals, so this accepts both.
    """
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


async def record_exposures(rows: list[dict]) -> int:
    """Append one row per paper actually served. Returns rows written.

    Each dict is a served paper as `_build_page` produced it, so it already
    carries every §3.11 field. Nothing is derived here beyond type coercion --
    an exposure record that disagrees with what the reader saw is worse than no
    record at all.

    Append-only on purpose: see the feed_exposures DDL.
    """
    if not rows:
        return 0
    payload = [
        (
            str(r.get("user_id") or ""),
            str(r.get("paper_id") or ""),
            str(r.get("query_id") or "") or None,
            _as_int(r.get("position")),
            _as_int(r.get("tier")),
            str(r.get("candidate_source") or "") or None,
            _as_int(r.get("cluster_id")),
            float(r["propensity"]) if r.get("propensity") is not None else None,
            str(r.get("policy_id") or "") or None,
        )
        for r in rows
        if r.get("user_id") and r.get("paper_id")
    ]
    if not payload:
        return 0
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.executemany(
            "INSERT INTO feed_exposures "
            "(user_id, paper_id, query_id, position, tier, candidate_source, "
            " cluster_id, propensity, policy_id, shown_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
            payload,
        )
        await conn.commit()
    return len(payload)


async def prune_exposures(retention_days: int = 180) -> int:
    """Delete exposures older than retention_days. Returns rows deleted.

    Kept longer than feed_impressions (90 days): impressions only need to
    outlive their usefulness as a "do not repeat" memory, whereas an exposure
    is evaluation data and a longer window is a longer evaluation.
    """
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(
            "DELETE FROM feed_exposures WHERE shown_at < datetime('now', ?)",
            (f"-{int(retention_days)} days",),
        )
        await conn.commit()
        return cur.rowcount


async def count_feed_issues(user_id: str) -> int:
    """
    How many distinct days this user has been served a feed, counting today.

    Used for the masthead's issue number. Distinct DAYS rather than distinct
    requests on purpose: refreshing four times in an afternoon is one issue,
    not four, and a number that climbs every time you hit reload would be
    noise dressed up as a milestone.

    Best-effort — the masthead degrades to no number rather than failing the
    feed, which is why callers do not need to guard this.
    """
    if not user_id:
        return 1
    try:
        async with aiosqlite.connect(DB_PATH) as conn:
            cur = await conn.execute(
                "SELECT COUNT(DISTINCT date(shown_at)) FROM feed_impressions "
                "WHERE user_id = ?",
                (user_id,),
            )
            row = await cur.fetchone()
    except aiosqlite.Error:
        return 0
    prior = int(row[0]) if row and row[0] else 0
    # Today's impressions are written after the page renders, so on a user's
    # first-ever feed the table is still empty; count today explicitly.
    return prior if prior else 1


async def get_impressed_ids(user_id: str, within_days: int | None = None) -> set[str]:
    """Papers already shown to this user, optionally limited to a recent window.

    `within_days=None` means "everything on record", which is what the feed
    wants: a paper shown last week is still not news.
    """
    if not user_id:
        return set()
    sql = "SELECT paper_id FROM feed_impressions WHERE user_id = ?"
    args: list = [user_id]
    if within_days is not None:
        sql += " AND shown_at >= datetime('now', ?)"
        args.append(f"-{int(within_days)} days")
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(sql, args)
        return {r[0] for r in await cur.fetchall()}


async def get_recent_papers(
    user_id: str, *, opened: bool = True, limit: int = 50
) -> list[dict]:
    """Recent distinct opens or served feed papers; neither means 'read'.

    Click history lives in the replicated interactions table. Feed history is
    local impression memory and can disappear on a container replacement.
    """
    if not user_id:
        return []
    limit = max(1, min(int(limit), 200))
    if opened:
        sql = """SELECT paper_id, MAX(timestamp) AS last_seen
                 FROM interactions WHERE user_id = ? AND event_type IN ('click', 'view')
                 GROUP BY paper_id ORDER BY last_seen DESC, MAX(id) DESC LIMIT ?"""
    else:
        sql = """SELECT paper_id, shown_at AS last_seen FROM feed_impressions
                 WHERE user_id = ? ORDER BY shown_at DESC, rowid DESC LIMIT ?"""
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(sql, (user_id, limit))
        return [dict(row) for row in await cur.fetchall()]


async def prune_impressions(retention_days: int = 90) -> int:
    """Delete impressions older than retention_days. Returns rows deleted."""
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(
            "DELETE FROM feed_impressions WHERE shown_at < datetime('now', ?)",
            (f"-{retention_days} days",),
        )
        await conn.commit()
        return cur.rowcount


# ── Collection follows ───────────────────────────────────────────────────────
#
# Which curated collections a user follows. The collections themselves live in
# the repo (see app/collections_svc.py); this is the user-data half, so it is
# replicated by turso_sync.

async def follow_collection(user_id: str, slug: str) -> None:
    if not user_id or not slug:
        return
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "INSERT INTO collection_follows (user_id, slug, followed_at, active, updated_at) "
            "VALUES (?, ?, datetime('now'), 1, datetime('now')) "
            "ON CONFLICT(user_id, slug) DO UPDATE SET followed_at = datetime('now'), "
            "active = 1, updated_at = datetime('now')",
            (user_id, slug),
        )
        await conn.commit()


async def unfollow_collection(user_id: str, slug: str) -> None:
    if not user_id or not slug:
        return
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "UPDATE collection_follows SET active = 0, updated_at = datetime('now') "
            "WHERE user_id = ? AND slug = ? AND active = 1",
            (user_id, slug),
        )
        await conn.commit()


# ── Library links (app/routers/library.py) ───────────────────────────────────

async def get_library_link(user_id: str) -> str | None:
    """The reader's live link token, or None."""
    async with aiosqlite.connect(DB_PATH) as conn:
        row = await (await conn.execute(
            "SELECT token FROM library_links WHERE user_id = ? AND revoked = 0 "
            "ORDER BY created_at DESC LIMIT 1", (user_id,))).fetchone()
    return row[0] if row else None


async def create_library_link(user_id: str, token: str) -> None:
    """Make `token` the reader's only live link; earlier ones stop working."""
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "UPDATE library_links SET revoked = 1, updated_at = datetime('now') "
            "WHERE user_id = ? AND revoked = 0", (user_id,))
        await conn.execute("INSERT INTO library_links (token, user_id) VALUES (?, ?)", (token, user_id))
        await conn.commit()


async def revoke_library_link(user_id: str) -> None:
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "UPDATE library_links SET revoked = 1, updated_at = datetime('now') "
            "WHERE user_id = ? AND revoked = 0", (user_id,))
        await conn.commit()


async def resolve_library_link(token: str) -> str | None:
    """The user a live link opens, counting the use; None for an unknown or old link."""
    async with aiosqlite.connect(DB_PATH) as conn:
        row = await (await conn.execute(
            "SELECT user_id FROM library_links WHERE token = ? AND revoked = 0", (token,))).fetchone()
        if row:
            await conn.execute("UPDATE library_links SET uses = uses + 1 WHERE token = ?", (token,))
            await conn.commit()
    return row[0] if row else None


async def get_followed_slugs(user_id: str) -> set[str]:
    if not user_id:
        return set()
    async with aiosqlite.connect(DB_PATH) as conn:
        cur = await conn.execute(
            "SELECT slug FROM collection_follows WHERE user_id = ? AND active = 1", (user_id,))
        return {r[0] for r in await cur.fetchall()}


# ── Plain-language explanations ──────────────────────────────────────────────

async def get_explanation(cache_key: str) -> str | None:
    """A cached explanation, or None."""
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT explanation FROM paper_explanations WHERE cache_key = ?",
            (cache_key,))
        row = await cur.fetchone()
    return row[0] if row else None


async def save_explanation(cache_key: str, arxiv_id: str, explanation: str,
                           model: str = "") -> None:
    """Store an explanation. Shared across users — it describes the paper."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO paper_explanations "
            "(cache_key, arxiv_id, explanation, model) VALUES (?, ?, ?, ?)",
            (cache_key, arxiv_id, explanation, model))
        await db.commit()


# ── Weekly digest (app/digest_svc.py) ─────────────────────────────────────────

_DIGEST_COLS = ("token", "user_id", "email", "status", "confirm_token", "created_at",
                "confirmed_at", "last_sent_at", "updated_at")


async def get_digest_by_user(user_id: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        row = await (await conn.execute(
            "SELECT * FROM digest_subscriptions WHERE user_id = ?", (user_id,))).fetchone()
    return dict(row) if row else None


async def get_digest_by_token(token: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        row = await (await conn.execute(
            "SELECT * FROM digest_subscriptions WHERE token = ?", (token,))).fetchone()
    return dict(row) if row else None


async def get_digest_by_confirm(confirm_token: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        row = await (await conn.execute(
            "SELECT * FROM digest_subscriptions WHERE confirm_token = ?", (confirm_token,))).fetchone()
    return dict(row) if row else None


async def create_digest(user_id: str, token: str) -> dict:
    """The reader's digest row, made with `token` if they have none yet."""
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "INSERT OR IGNORE INTO digest_subscriptions (token, user_id) VALUES (?, ?)", (token, user_id))
        await conn.commit()
    return await get_digest_by_user(user_id)


async def update_digest(token: str, **fields) -> None:
    """Set columns of one digest row; updated_at moves so replication carries it."""
    cols = [c for c in fields if c in _DIGEST_COLS and c not in ("token", "user_id", "updated_at")]
    if not cols:
        return
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            f"UPDATE digest_subscriptions SET {', '.join(f'{c} = ?' for c in cols)}, "
            "updated_at = datetime('now') WHERE token = ?",
            [fields[c] for c in cols] + [token])
        await conn.commit()


async def digests_due(min_age_days: float = 6.5) -> list[dict]:
    """Active email subscriptions not sent to in the last `min_age_days`."""
    async with aiosqlite.connect(DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        rows = await (await conn.execute(
            "SELECT * FROM digest_subscriptions WHERE status = 'active' AND email IS NOT NULL "
            "AND (last_sent_at IS NULL OR last_sent_at <= datetime('now', ?))",
            (f"-{min_age_days * 24:.0f} hours",))).fetchall()
    return [dict(r) for r in rows]


async def last_visit_day(user_id: str, before: str) -> str | None:
    """The last day (YYYY-MM-DD) before `before` this reader used the site:
    from the daily reader counts, else their newest interaction."""
    async with aiosqlite.connect(DB_PATH) as conn:
        row = await (await conn.execute(
            "SELECT MAX(day) FROM reader_days WHERE user_id = ? AND day < ?", (user_id, before))).fetchone()
        if row and row[0]:
            return row[0]
        row = await (await conn.execute(
            "SELECT MAX(substr(timestamp, 1, 10)) FROM interactions WHERE user_id = ? "
            "AND substr(timestamp, 1, 10) < ?", (user_id, before))).fetchone()
    return row[0] if row and row[0] else None
