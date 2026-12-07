"""
Durable user data: local SQLite stays the working store, Turso is the backup.

Why not just move db.py onto Turso
-----------------------------------
Turso is ~968 ms per round trip from the Space (measured; the database is in
aws-ap-south-1 and the Space is not). A single page load makes 5-10 database
calls, so a direct port would turn every request into 5-10 seconds. Reads have
to stay local.

Why this is needed at all
--------------------------
DB_PATH is /tmp/interactions.db on an ephemeral filesystem. Every rebuild
destroys every save, EWMA profile, cluster and onboarding record. Users are
re-onboarded from scratch, and no interaction history can ever accumulate --
which is also why there is nothing to retrain the reranker on.

Design
------
    boot   restore local SQLite from Turso, but only when local is empty
    read   untouched -- app/db.py keeps its aiosqlite calls
    write  untouched -- picked up by the next sync
    sync   every TURSO_SYNC_INTERVAL seconds, push rows newer than a watermark

Incremental rather than write-through, deliberately: it needs no changes to the
six existing write paths and cannot coupling-break when their SQL changes. The
cost is a bounded loss window equal to the sync interval.

Only user data is replicated. paper_metadata is a cache
rebuildable from Turso and Qdrant, so copying them would waste quota.
"""
from __future__ import annotations

import asyncio
import base64
import time

import aiosqlite

from app import config
from app import http_client

SYNC_INTERVAL = int(__import__("os").getenv("TURSO_SYNC_INTERVAL", "60"))

# Tables this container must not push, because its restore did not complete
# and pushing would overwrite remote rows it never saw. See restore().
_no_push: set[str] = set()

# Text watermarks are one-second timestamps, so a row written in the same second
# as the last pushed one is not "newer" than the watermark. Those tables are read
# with `>=` and this remembers, per table, which rows (by content) were already
# pushed at the watermark second, so only new or changed rows go again. Process
# memory only: after a restart the boundary second is simply pushed once more.
# (Audit F11: reader B's profile, written in reader A's second, was never pushed.)
_boundary: dict[str, set[int]] = {}

# local table -> (remote table, watermark column, primary key columns)
#
# interactions is append-only with an AUTOINCREMENT id, so an integer watermark
# is exact. The other three are upserted in place, so they use a timestamp.
TABLES: dict[str, dict] = {
    "interactions": {
        "remote": "user_interactions",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "user_id", "paper_id", "event_type", "source", "position",
                 "query_id", "ranker_version", "candidate_source", "cluster_id",
                 "propensity", "policy_id", "timestamp", "layout"],
        "blobs": [],
    },
    "user_profiles": {
        "remote": "user_profiles",
        "watermark": "updated_at",
        "wm_kind": "text",
        "pk": ["user_id", "profile_type"],
        "cols": ["user_id", "profile_type", "vector", "interaction_count", "updated_at"],
        "blobs": ["vector"],
    },
    "user_clusters": {
        "remote": "user_clusters",
        "watermark": "computed_at",
        "wm_kind": "text",
        # save_user_clusters replaces a reader's whole set, so the push does
        # too: delete the reader's remote rows, then insert the current ones.
        # Upserting alone kept dropped clusters in Turso to come back on the
        # next restore, more of them now that new interests get fresh ids.
        "replace_by": "user_id",
        "pk": ["user_id", "cluster_idx"],
        "cols": ["user_id", "cluster_idx", "medoid_paper_id", "medoid_embedding_blob",
                 "importance", "paper_ids", "computed_at"],
        "blobs": ["medoid_embedding_blob"],
    },
    "user_onboarding": {
        "remote": "user_onboarding",
        "watermark": "updated_at",
        "wm_kind": "text",
        "pk": ["user_id"],
        "cols": ["user_id", "selected_categories", "onboarding_completed",
                 "created_at", "updated_at"],
        "blobs": [],
    },
    # Paper-level caches that cost money or outside requests to rebuild. Each
    # has an AUTOINCREMENT `id` as its watermark (a one-second timestamp skips
    # rows in a burst) and a UNIQUE natural key, so INSERT OR REPLACE here and
    # on the remote both resolve an update to one row. `paged` restores them in
    # chunks: one unpaged SELECT of a large table times out at boot.
    "paper_explanations": {
        "remote": "paper_explanations",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "cache_key", "arxiv_id", "explanation", "model", "created_at"],
        "blobs": [],
        "paged": True,
    },
    "paper_abstracts": {
        "remote": "paper_abstracts",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "arxiv_id", "abstract", "source", "fetched_at"],
        "blobs": [],
        "paged": True,
    },
    "paper_sources": {
        "remote": "paper_sources",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "arxiv_id", "status", "version", "licence", "licence_text", "figures_json",
                 "n_figures", "n_sections", "n_paragraphs", "code_repo", "code_stars",
                 "code_checked_at", "parser_version", "fetched_at", "error"],
        "blobs": [],
        "paged": True,
    },
    "llm_calls": {
        "remote": "llm_calls",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "feature", "provider", "model", "chars_in", "chars_out", "usd_est",
                 "latency_ms", "status", "created_at", "tokens_in", "tokens_out", "model_rank",
                 "truncated", "requests_left", "tokens_left", "subject"],
        "blobs": [],
        "paged": True,
    },
    "paper_briefings": {
        "remote": "paper_briefings",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "cache_key", "arxiv_id", "status", "briefing_json", "provider", "model",
                 "prompt_version", "created_at"],
        "blobs": [],
        "paged": True,
    },
    "paper_answers": {
        "remote": "paper_answers",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "cache_key", "arxiv_id", "question_key", "answer_json", "model",
                 "prompt_version", "created_at"],
        "blobs": [],
        "paged": True,
    },
    "content_reports": {
        "remote": "content_reports",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "arxiv_id", "feature", "reason", "user_id", "created_at"],
        "blobs": [],
        "paged": True,
    },
    # What the feed showed and which collections a reader follows (2026-11-13,
    # doc 06). These were local only, so every deploy forgot them: a returning
    # reader was shown last week's papers again, follows vanished, and the
    # exposure log any evaluation or engagement-scaled quota needs began again
    # at zero. At current traffic they are a few hundred rows a day.
    "feed_exposures": {
        "remote": "feed_exposures",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "user_id", "paper_id", "query_id", "position", "tier", "candidate_source",
                 "cluster_id", "propensity", "policy_id", "shown_at"],
        "blobs": [],
        "paged": True,
    },
    # Upserted on every re-show, so a re-shown paper is pushed again. Rows the
    # container deletes (pruning, recycling an exhausted pool) stay remote and
    # come back on restore; the 7-day window that reads them ignores old ones.
    "feed_impressions": {
        "remote": "feed_impressions",
        "watermark": "shown_at",
        "wm_kind": "text",
        "pk": ["user_id", "paper_id"],
        "cols": ["user_id", "paper_id", "shown_at"],
        "blobs": [],
    },
    "collection_follows": {
        "remote": "collection_follows",
        "watermark": "updated_at",
        "wm_kind": "text",
        "pk": ["user_id", "slug"],
        "cols": ["user_id", "slug", "followed_at", "active", "updated_at"],
        "blobs": [],
    },
    # Library links (app/routers/library.py): a reader's link must keep working
    # after a deploy, and a replaced link must stay dead. Uses are not pushed
    # on their own (updated_at only changes on create and revoke).
    "library_links": {
        "remote": "library_links",
        "watermark": "updated_at",
        "wm_kind": "text",
        "pk": ["token"],
        "cols": ["token", "user_id", "created_at", "revoked", "updated_at", "uses"],
        "blobs": [],
    },
    # The weekly digest (app/digest_svc.py): a reader's private digest link and
    # email subscription must survive a deploy, and an unsubscribe must stick.
    "digest_subscriptions": {
        "remote": "digest_subscriptions",
        "watermark": "updated_at",
        "wm_kind": "text",
        "pk": ["token"],
        "cols": ["token", "user_id", "email", "status", "confirm_token", "created_at",
                 "confirmed_at", "last_sent_at", "updated_at"],
        "blobs": [],
    },
    # Monthly trend reports (app/trend_reports.py): a past month's report must
    # survive a deploy, since its address is meant to be cited.
    "trend_snapshots": {
        "remote": "trend_snapshots",
        "watermark": "updated_at",
        "wm_kind": "text",
        "pk": ["month"],
        "cols": ["month", "computed_at", "payload", "updated_at"],
        "blobs": [],
    },
    "search_log": {
        "remote": "search_log",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "created_at", "query", "query_id", "n_results", "mode", "rewritten", "latency_ms", "owner",
                 "encode_ms", "rerank_ms", "retrieval_ms", "rewrite_ms", "meta_ms", "gap_s", "js"],
        "blobs": [],
        "paged": True,
    },
    "search_overviews": {
        "remote": "search_overviews",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "cache_key", "query", "paper_ids", "overview", "created_at"],
        "blobs": [],
        "paged": True,
    },
    "reader_days": {
        "remote": "reader_days",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "day", "user_id", "owner", "pages", "searches", "feed_pages", "opens", "saves",
                 "passes", "asks", "human", "automated", "active_s", "source", "landing"],
        "blobs": [],
        "paged": True,
    },
    "ops_daily": {
        "remote": "ops_daily",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "day", "metric", "n"],
        "blobs": [],
        "paged": True,
    },
    "ai_daily": {
        "remote": "ai_daily",
        "watermark": "id",
        "wm_kind": "int",
        "pk": ["id"],
        "cols": ["id", "day", "feature", "metric", "n"],
        "blobs": [],
        "paged": True,
    },
}

RESTORE_PAGE = 2000

REMOTE_DDL = [
    """CREATE TABLE IF NOT EXISTS user_interactions (
        id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, paper_id TEXT NOT NULL,
        event_type TEXT NOT NULL, source TEXT, position INTEGER, query_id TEXT,
        ranker_version TEXT, candidate_source TEXT, cluster_id INTEGER,
        propensity REAL, policy_id TEXT, timestamp TEXT, layout TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_ui_user ON user_interactions(user_id)",
    """CREATE TABLE IF NOT EXISTS user_profiles (
        user_id TEXT NOT NULL, profile_type TEXT NOT NULL, vector BLOB NOT NULL,
        interaction_count INTEGER DEFAULT 0, updated_at TEXT,
        PRIMARY KEY (user_id, profile_type))""",
    """CREATE TABLE IF NOT EXISTS user_clusters (
        user_id TEXT NOT NULL, cluster_idx INTEGER NOT NULL,
        medoid_paper_id TEXT NOT NULL, medoid_embedding_blob BLOB,
        importance REAL, paper_ids TEXT, computed_at TEXT,
        PRIMARY KEY (user_id, cluster_idx))""",
    """CREATE TABLE IF NOT EXISTS user_onboarding (
        user_id TEXT PRIMARY KEY, selected_categories TEXT,
        onboarding_completed INTEGER DEFAULT 0, created_at TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS paper_explanations (
        id INTEGER PRIMARY KEY, cache_key TEXT NOT NULL UNIQUE, arxiv_id TEXT NOT NULL,
        explanation TEXT NOT NULL, model TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS paper_sources (
        id INTEGER PRIMARY KEY, arxiv_id TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
        version TEXT, licence TEXT, licence_text TEXT, figures_json TEXT, n_figures INTEGER,
        n_sections INTEGER, n_paragraphs INTEGER, code_repo TEXT, code_stars INTEGER,
        code_checked_at TEXT, parser_version INTEGER, fetched_at TEXT, error TEXT)""",
    """CREATE TABLE IF NOT EXISTS llm_calls (
        id INTEGER PRIMARY KEY, feature TEXT NOT NULL, provider TEXT, model TEXT,
        chars_in INTEGER, chars_out INTEGER, usd_est REAL, latency_ms INTEGER,
        status TEXT NOT NULL, created_at TEXT, tokens_in INTEGER, tokens_out INTEGER,
        model_rank INTEGER, truncated INTEGER, requests_left INTEGER, tokens_left INTEGER, subject TEXT)""",
    """CREATE TABLE IF NOT EXISTS paper_briefings (
        id INTEGER PRIMARY KEY, cache_key TEXT NOT NULL UNIQUE, arxiv_id TEXT NOT NULL,
        status TEXT NOT NULL, briefing_json TEXT, provider TEXT, model TEXT,
        prompt_version TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS paper_answers (
        id INTEGER PRIMARY KEY, cache_key TEXT NOT NULL UNIQUE, arxiv_id TEXT NOT NULL,
        question_key TEXT NOT NULL, answer_json TEXT NOT NULL, model TEXT,
        prompt_version TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS content_reports (
        id INTEGER PRIMARY KEY, arxiv_id TEXT NOT NULL, feature TEXT NOT NULL,
        reason TEXT, user_id TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS feed_exposures (
        id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, paper_id TEXT NOT NULL, query_id TEXT,
        position INTEGER, tier INTEGER, candidate_source TEXT, cluster_id INTEGER, propensity REAL,
        policy_id TEXT, shown_at TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_fe_user ON feed_exposures(user_id)",
    """CREATE TABLE IF NOT EXISTS feed_impressions (
        user_id TEXT NOT NULL, paper_id TEXT NOT NULL, shown_at TEXT,
        PRIMARY KEY (user_id, paper_id))""",
    """CREATE TABLE IF NOT EXISTS collection_follows (
        user_id TEXT NOT NULL, slug TEXT NOT NULL, followed_at TEXT, active INTEGER,
        updated_at TEXT, PRIMARY KEY (user_id, slug))""",
    """CREATE TABLE IF NOT EXISTS library_links (
        token TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT, revoked INTEGER,
        updated_at TEXT, uses INTEGER)""",
    """CREATE TABLE IF NOT EXISTS digest_subscriptions (
        token TEXT PRIMARY KEY, user_id TEXT NOT NULL, email TEXT, status TEXT, confirm_token TEXT,
        created_at TEXT, confirmed_at TEXT, last_sent_at TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS trend_snapshots (
        month TEXT PRIMARY KEY, computed_at TEXT, payload TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS search_log (
        id INTEGER PRIMARY KEY, created_at TEXT, query TEXT, query_id TEXT, n_results INTEGER,
        mode TEXT, rewritten TEXT, latency_ms INTEGER, owner INTEGER, encode_ms INTEGER, rerank_ms INTEGER,
        retrieval_ms INTEGER, rewrite_ms INTEGER, meta_ms INTEGER, gap_s INTEGER)""",
    """CREATE TABLE IF NOT EXISTS search_overviews (
        id INTEGER PRIMARY KEY, cache_key TEXT NOT NULL UNIQUE, query TEXT, paper_ids TEXT,
        overview TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS reader_days (
        id INTEGER PRIMARY KEY, day TEXT NOT NULL, user_id TEXT NOT NULL, owner INTEGER, pages INTEGER,
        searches INTEGER, feed_pages INTEGER, opens INTEGER, saves INTEGER, passes INTEGER, asks INTEGER,
        UNIQUE (day, user_id))""",
    """CREATE TABLE IF NOT EXISTS ops_daily (
        id INTEGER PRIMARY KEY, day TEXT NOT NULL, metric TEXT NOT NULL, n INTEGER,
        UNIQUE (day, metric))""",
    """CREATE TABLE IF NOT EXISTS ai_daily (
        id INTEGER PRIMARY KEY, day TEXT NOT NULL, feature TEXT NOT NULL, metric TEXT NOT NULL,
        n INTEGER, UNIQUE (day, feature, metric))""",
    """CREATE TABLE IF NOT EXISTS paper_abstracts (
        id INTEGER PRIMARY KEY, arxiv_id TEXT NOT NULL UNIQUE, abstract TEXT NOT NULL,
        source TEXT, fetched_at TEXT)""",
]

_LOCAL_STATE_DDL = """CREATE TABLE IF NOT EXISTS sync_state (
    key TEXT PRIMARY KEY, value TEXT)"""

_task: asyncio.Task | None = None
_last: dict = {"ok": None, "at": None, "pushed": 0, "error": None}


def enabled() -> bool:
    """Whether user-data replication runs.

    TURSO_SYNC_DISABLED exists because reads and replication share one pair of
    credentials. A developer running a local server against real credentials --
    to exercise search or the feed, which need Turso metadata -- also silently
    gets replication, and the shutdown flush pushes whatever that session
    created into the production database. That has happened; nine synthetic
    saves reached production from a UI test.

    Setting this to 1 keeps turso_svc metadata reads working while making the
    session read-only with respect to user data.
    """
    if __import__("os").getenv("TURSO_SYNC_DISABLED", "").strip().lower() in (
            "1", "true", "yes"):
        return False
    return bool(config.TURSO_URL and config.TURSO_DB_TOKEN)


# ── Turso HTTP ───────────────────────────────────────────────────────────────

def _url() -> str:
    u = config.TURSO_URL.rstrip("/")
    if u.startswith("libsql://"):
        u = "https://" + u[len("libsql://"):]
    elif not u.startswith("https://"):
        u = "https://" + u.lstrip("http://")
    return u


def _cell(v):
    """Python value -> libSQL argument."""
    if v is None:
        return {"type": "null", "value": None}
    if isinstance(v, bool):
        return {"type": "integer", "value": str(int(v))}
    if isinstance(v, int):
        return {"type": "integer", "value": str(v)}
    if isinstance(v, float):
        return {"type": "float", "value": v}
    if isinstance(v, (bytes, bytearray, memoryview)):
        # Hrana keys blob payloads as "base64", not "value" — using "value"
        # here returns a bare 400 with no explanation.
        return {"type": "blob", "base64": base64.b64encode(bytes(v)).decode()}
    return {"type": "text", "value": str(v)}


def _b64decode(s: str) -> bytes:
    """Decode a Hrana blob payload.

    Turso returns base64 with the padding stripped, and occasionally the
    URL-safe alphabet, so a plain b64decode raises "Incorrect padding".
    """
    s = s or ""
    s += "=" * (-len(s) % 4)
    try:
        return base64.b64decode(s)
    except Exception:
        return base64.urlsafe_b64decode(s)


def _uncell(c):
    t = c.get("type")
    if t == "null":
        return None
    if t == "blob":
        return _b64decode(c.get("base64") or c.get("value") or "")
    v = c.get("value")
    if t == "integer":
        return int(v)
    if t == "float":
        return float(v)
    return v


async def _execute(stmts: list[dict], timeout: int = 60) -> list[list[list]]:
    """Run statements in one round trip. Returns rows per statement."""
    payload = {"requests": [{"type": "execute", "stmt": s} for s in stmts]
                           + [{"type": "close"}]}
    # Shared pooled client — see app/http_client.py. The replication loop runs
    # every 60s, so it was re-handshaking TLS on a timer for its whole lifetime.
    r = await http_client.get_client().post(
        f"{_url()}/v2/pipeline", json=payload, timeout=timeout,
        headers={"Authorization": f"Bearer {config.TURSO_DB_TOKEN}",
                 "Content-Type": "application/json"})
    if r.status_code >= 400:
        # Surface the body. Turso returns the actual reason there, and
        # raise_for_status() alone gives a bare status with no diagnosis.
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    out = []
    for res in data.get("results", []):
        if res.get("type") == "error":
            raise RuntimeError(str(res.get("error"))[:250])
        resp = res.get("response", {})
        if resp.get("type") != "execute":
            continue
        rows = resp.get("result", {}).get("rows", [])
        out.append([[_uncell(c) for c in row] for row in rows])
    return out


# ── Watermarks ───────────────────────────────────────────────────────────────

async def _get_wm(conn, table: str) -> str | None:
    cur = await conn.execute(
        "SELECT value FROM sync_state WHERE key = ?", (f"wm:{table}",))
    row = await cur.fetchone()
    return row[0] if row else None


async def _set_wm(conn, table: str, value) -> None:
    await conn.execute(
        "INSERT OR REPLACE INTO sync_state (key, value) VALUES (?, ?)",
        (f"wm:{table}", str(value)))


# ── Public API ───────────────────────────────────────────────────────────────

# Columns added to remote tables after they were first created. CREATE TABLE IF
# NOT EXISTS never adds a column to a table that already exists, so each is
# added here, once; a "duplicate column" error means it is already there, and
# any other error stops start-up of replication rather than pushing rows the
# remote can't take (trap T8 in docs/redesign/03-start-here-agent-handoff.md).
REMOTE_COLUMNS = [
    ("user_interactions", "layout", "TEXT"),
    ("llm_calls", "tokens_in", "INTEGER"),
    ("llm_calls", "tokens_out", "INTEGER"),
    ("llm_calls", "model_rank", "INTEGER"),
    ("llm_calls", "truncated", "INTEGER"),
    ("llm_calls", "requests_left", "INTEGER"),
    ("llm_calls", "tokens_left", "INTEGER"),
    ("llm_calls", "subject", "TEXT"),
    ("search_log", "encode_ms", "INTEGER"),
    ("search_log", "rerank_ms", "INTEGER"),
    ("search_log", "retrieval_ms", "INTEGER"),
    ("search_log", "rewrite_ms", "INTEGER"),
    ("search_log", "meta_ms", "INTEGER"),
    ("search_log", "gap_s", "INTEGER"),
    ("search_log", "js", "INTEGER"),
    ("reader_days", "human", "INTEGER"),
    ("reader_days", "automated", "INTEGER"),
    ("reader_days", "active_s", "INTEGER"),
    ("reader_days", "source", "TEXT"),
    ("reader_days", "landing", "TEXT"),
]


async def ensure_remote_schema() -> None:
    await _execute([{"sql": d} for d in REMOTE_DDL])
    for table, column, kind in REMOTE_COLUMNS:
        try:
            await _execute([{"sql": f"ALTER TABLE {table} ADD COLUMN {column} {kind}"}])
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise


async def _reserve_id_space(conn, local: str, spec: dict) -> bool:
    """Push the local AUTOINCREMENT counter above the remote MAX(id).

    Guards the one path that can destroy data that is already safe.

    DB_PATH is /tmp on Spaces, so a fresh container starts with an empty local
    DB and its AUTOINCREMENT restarts at 1. If `restore()` cannot pull the rows
    back — a Turso 5xx, a timeout on a large table — the table stays empty and
    its watermark stays None. The first save then gets id 1, `sync_once()` sees
    no watermark so it selects everything, and it pushes with INSERT OR REPLACE
    keyed on `id`. Remote row 1 is a real user's first save; it is overwritten
    by the new container's first save, and the sync reports success.

    Reproduced end to end: five rows of one user's history, restore fails, two
    new saves arrive, one sync tick, and the first two rows of the original
    history are gone.

    Reserving the id range makes the collision impossible rather than merely
    unlikely, and it costs one cheap aggregate — which can succeed even when
    the full-table SELECT that failed above would not. Returns False when even
    that is unavailable, and the caller then refuses to push the table at all.
    """
    try:
        res = await _execute([{"sql": f"SELECT MAX(id) FROM {spec['remote']}"}])
        remote_max = res[0][0][0] if res and res[0] and res[0][0] else None
    except Exception as e:
        print(f"[turso_sync] {local}: cannot read remote MAX(id) ({str(e)[:80]})")
        return False

    if remote_max is None:
        return True                     # remote is empty; nothing to collide with

    try:
        # sqlite_sequence only exists once an AUTOINCREMENT table has taken a
        # row, so both statements are guarded rather than assumed.
        await conn.execute(
            "INSERT INTO sqlite_sequence (name, seq) SELECT ?, ? "
            "WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = ?)",
            (local, int(remote_max), local))
        await conn.execute(
            "UPDATE sqlite_sequence SET seq = ? WHERE name = ? AND seq < ?",
            (int(remote_max), local, int(remote_max)))
        await conn.commit()
    except Exception as e:
        print(f"[turso_sync] {local}: could not reserve id space ({str(e)[:80]})")
        return False

    print(f"[turso_sync] {local}: local ids now start above {remote_max}")
    return True


async def _fetch_remote(spec: dict, cols: str) -> list[list]:
    """Every remote row of one table: one query, or pages of RESTORE_PAGE by id.

    Pages are gathered before anything is written, so a failure partway leaves
    the local table empty and the caller's failure handling applies unchanged.
    """
    if not spec.get("paged"):
        return (await _execute([{"sql": f"SELECT {cols} FROM {spec['remote']}"}]))[0]
    rows: list[list] = []
    last = 0
    while True:
        page = (await _execute([{
            "sql": (f"SELECT {cols} FROM {spec['remote']} WHERE id > ? "
                    f"ORDER BY id LIMIT {RESTORE_PAGE}"),
            "args": [_cell(last)],
        }]))[0]
        rows.extend(page)
        if len(page) < RESTORE_PAGE:
            return rows
        last = int(page[-1][spec["cols"].index("id")])


async def restore() -> dict:
    """Pull user data from Turso into the local DB.

    Only fills tables that are locally EMPTY. A container that already has data
    is never clobbered, so this is safe to run on every boot.
    """
    restored = {}
    _no_push.clear()
    async with aiosqlite.connect(config.DB_PATH) as conn:
        await conn.execute(_LOCAL_STATE_DDL)
        await conn.commit()
        for local, spec in TABLES.items():
            cur = await conn.execute(f"SELECT COUNT(*) FROM {local}")
            n = (await cur.fetchone())[0]
            if n:
                continue  # local already has data; leave it alone
            cols = ", ".join(spec["cols"])
            try:
                rows = await _fetch_remote(spec, cols)
            except Exception as e:
                print(f"[turso_sync] restore {local} failed: {str(e)[:120]}")
                # The rows are not here, so this container cannot know which
                # remote ids are taken. Reserve the id range if we can; refuse
                # to push if we cannot. Replicating this boot's writes is worth
                # less than not destroying every earlier boot's.
                if spec["wm_kind"] == "int":
                    if not await _reserve_id_space(conn, local, spec):
                        _no_push.add(local)
                else:
                    # Upserted tables key on (user_id, ...), so a fresh local
                    # row for a returning user would overwrite their restored
                    # profile with a cold one.
                    _no_push.add(local)
                continue
            if not rows:
                continue
            ph = ", ".join("?" * len(spec["cols"]))
            await conn.executemany(
                f"INSERT OR REPLACE INTO {local} ({cols}) VALUES ({ph})", rows)
            # Restored rows came FROM Turso, so advance the watermark past them
            # or the next sync would push them straight back.
            wm = spec["watermark"]
            cur = await conn.execute(f"SELECT MAX({wm}) FROM {local}")
            hi = (await cur.fetchone())[0]
            if hi is not None:
                await _set_wm(conn, local, hi)
            restored[local] = len(rows)
        await conn.commit()
    if restored:
        print(f"[turso_sync] restored from Turso: {restored}")
    return restored


async def sync_once() -> dict:
    """Push rows newer than the watermark. Returns {table: count}."""
    pushed = {}
    async with aiosqlite.connect(config.DB_PATH) as conn:
        await conn.execute(_LOCAL_STATE_DDL)
        await conn.commit()
        for local, spec in TABLES.items():
            if local in _no_push:
                # Restore failed and the id range could not be reserved, so we
                # cannot tell our rows from rows already on the server.
                continue
            wm_col, kind = spec["watermark"], spec["wm_kind"]
            wm_idx = spec["cols"].index(wm_col)
            wm = await _get_wm(conn, local)
            settled = _boundary.get(local, set()) if kind == "text" else set()
            if wm is None:
                where, args = "", ()
            else:
                where = f"WHERE {wm_col} {'>=' if kind == 'text' else '>'} ?"
                args = (int(wm),) if kind == "int" else (wm,)
            cols = ", ".join(spec["cols"])
            cur = await conn.execute(
                f"SELECT {cols} FROM {local} {where} ORDER BY {wm_col} "
                f"LIMIT {500 + len(settled)}", args)
            rows = [r for r in await cur.fetchall()
                    if not (r[wm_idx] == wm and hash(tuple(r)) in settled)]
            if not rows:
                continue

            ph = ", ".join("?" * len(spec["cols"]))
            insert = f"INSERT OR REPLACE INTO {spec['remote']} ({cols}) VALUES ({ph})"
            stmts = []
            key = spec.get("replace_by")
            if key:
                owners = sorted({r[spec["cols"].index(key)] for r in rows})
                marks = ", ".join("?" * len(owners))
                cur = await conn.execute(
                    f"SELECT {cols} FROM {local} WHERE {key} IN ({marks})", owners)
                current = await cur.fetchall()
                stmts += [{"sql": f"DELETE FROM {spec['remote']} WHERE {key} = ?",
                           "args": [_cell(o)]} for o in owners]
                stmts += [{"sql": insert, "args": [_cell(v) for v in row]} for row in current]
            else:
                stmts += [{"sql": insert, "args": [_cell(v) for v in row]} for row in rows]
            await _execute(stmts, timeout=120)

            new_wm = rows[-1][wm_idx]
            await _set_wm(conn, local, new_wm)
            if kind == "text":
                edge = {hash(tuple(r)) for r in rows if r[wm_idx] == new_wm}
                _boundary[local] = (settled | edge) if new_wm == wm else edge
            pushed[local] = len(rows)
        await conn.commit()
    return pushed


async def _loop() -> None:
    while True:
        try:
            await asyncio.sleep(SYNC_INTERVAL)
            pushed = await sync_once()
            _last.update(ok=True, at=time.time(),
                         pushed=sum(pushed.values()), error=None)
            if pushed:
                print(f"[turso_sync] pushed {pushed}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            _last.update(ok=False, at=time.time(), error=str(e)[:200])
            print(f"[turso_sync] sync failed (will retry): {str(e)[:150]}")


async def start() -> None:
    """Called from the app lifespan. Never raises — sync is best-effort."""
    global _task
    if not enabled():
        print("[turso_sync] TURSO not configured — user data stays ephemeral")
        return
    try:
        await ensure_remote_schema()
        await restore()
    except Exception as e:
        _last.update(ok=False, at=time.time(), error=f"startup: {str(e)[:190]}")
        print(f"[turso_sync] startup failed ({str(e)[:150]}) — continuing without sync")
        return
    _task = asyncio.create_task(_loop())
    print(f"[turso_sync] active, every {SYNC_INTERVAL}s")


async def stop() -> None:
    """Final flush on shutdown so the last interval is not lost."""
    global _task
    if _task:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
        _task = None
    if enabled():
        try:
            await sync_once()
        except Exception as e:
            print(f"[turso_sync] final flush failed: {str(e)[:120]}")


def status() -> dict:
    return {
        "enabled": enabled(),
        "running": _task is not None and not _task.done(),
        "interval_s": SYNC_INTERVAL,
        "last_ok": _last["ok"],
        "last_at": _last["at"],
        "last_pushed": _last["pushed"],
        "last_error": _last["error"],
        # Non-empty means this container is deliberately NOT replicating those
        # tables, because its restore did not complete and pushing would
        # overwrite remote rows it never saw. Writes are still safe locally,
        # but they are not backed up — worth alerting on.
        "not_replicating": sorted(_no_push),
    }
