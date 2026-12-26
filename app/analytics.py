"""
What readers do, for the owner's dashboards: a log of searches, the AI
overviews shown for them, and one row per reader per day. No prompt, answer or
reader is attached to a query.

search_log        one row per search: the query (whitespace collapsed, at most
                  200 characters), its query_id (the results' clicks and saves
                  carry it in interactions.query_id), the number of results,
                  the retrieval mode, the AI rewrite when it changed the query,
                  the time taken and each stage's (none for an answer from
                  the cache) with the seconds since the search before, and
                  owner = 1 when the searcher holds the preview token, and
                  js = 1 when the browser had already run the page's script
                  (app/visitor_check.py; NULL before 7 Dec 2026). Not stored
                  against the reader.
search_overviews  the AI overview shown for a query and its top papers. Also
                  the overview cache: the same query over the same papers is
                  answered from here for OVERVIEW_TTL_S instead of a new call.

reader_days       one row per reader (the anonymous cookie; there are no
                  accounts) per UTC day: pages, searches, feed pages, papers
                  opened, saves, passes and questions asked, and owner = 1 for
                  a browser holding the preview token, so the owner's own use
                  can be left out. Counted by observe(), called from the HTTP
                  middleware for every request, so no route has to remember.
                  Written only for a browser that ran the page's script (or
                  the owner's): an unconfirmed browser's counts wait in
                  memory up to HOLD_S for its first beacon, then are dropped
                  and only tallied (ops_daily `unconfirmed:*`).

Query text and overviews are kept RETENTION_DAYS (90): a daily housekeeping
run clears them here and in Turso, and the counts stay. All four tables are
replicated (app/turso_sync.py).
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import statistics
import time

import aiosqlite

from app import ai_usage, config, errors, runtime_stats

RETENTION_DAYS = 90
OVERVIEW_TTL_S = 7 * 24 * 3600
HOUSEKEEP_EVERY_S = 24 * 3600
OVERVIEW_PROMPT_VERSION = "o1"      # bump when the overview prompt changes

# Clear what people typed once it is RETENTION_DAYS old; run locally and in Turso.
_EXPIRE = [
    "UPDATE search_log SET query = NULL, rewritten = NULL "
    "WHERE query IS NOT NULL AND created_at < datetime('now', '-{d} day')",
    "DELETE FROM search_overviews WHERE created_at < datetime('now', '-{d} day')",
    "UPDATE llm_calls SET subject = NULL WHERE subject IS NOT NULL "
    "AND feature IN ('search_rewrite', 'search_paper', 'search_overview') AND created_at < datetime('now', '-{d} day')",
]


# ── searches ─────────────────────────────────────────────────────────────────

# search_log column -> the search_meta key it is stored from (app/hybrid_search_svc.py,
# app/routers/search.py).
STAGES = {"encode_ms": "encode_time_ms", "rerank_ms": "bge_rerank_time_ms", "retrieval_ms": "retrieval_time_ms",
          "rewrite_ms": "rewrite_call_ms", "meta_ms": "meta_time_ms", "gap_s": "gap_s"}
QUIET_S = 3600              # a search this long after the one before counts as after a quiet spell


async def log_search(query: str, query_id: str, n_results: int, mode: str, rewritten: str | None,
                     latency_ms: int, owner: bool, stages: dict | None = None,
                     js: bool | None = None) -> None:
    """One search, with its stage times when it ran (`stages`: its search_meta;
    None for an answer from the cache). Never raises: a search must not fail
    because it couldn't be counted."""
    q = ai_usage.query_subject(query)
    if not q:
        return
    r = ai_usage.query_subject(rewritten) if rewritten and rewritten.strip() != query.strip() else None
    times = [(stages or {}).get(key) for key in STAGES.values()]
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            await conn.execute(
                "INSERT INTO search_log (query, query_id, n_results, mode, rewritten, latency_ms, owner, "
                f"{', '.join(STAGES)}, js) VALUES ({', '.join('?' * (8 + len(STAGES)))})",
                (q, query_id, n_results, mode, r, latency_ms, 1 if owner else 0, *times,
                 None if js is None else (1 if js else 0)))
            await conn.commit()
    except Exception as e:
        errors.report("analytics", "logging a search failed", e)


# Searches a browser made before its page script first reported in (js = 0),
# by reader, for HOLD_S. The search page sends a shell and fetches the results
# on load, ~1.5 s before the beacon, so a person arriving on a /search?q= link
# always searches first; the beacon then marks them as a person's. Found in the
# code on 12 Dec 2026; no person had hit it yet (that week's hidden rows were
# browsers that never reported in).
_held_searches: dict[str, list[tuple[float, str]]] = {}
HELD_MAX = 5000


def hold_search(user_id: str | None, query_id: str) -> None:
    if not user_id or not query_id:
        return
    now = time.monotonic()
    if user_id not in _held_searches and len(_held_searches) >= HELD_MAX:
        stale = [k for k, v in _held_searches.items() if now - v[-1][0] > HOLD_S]
        for key in stale or [next(iter(_held_searches))]:
            _held_searches.pop(key, None)
    _held_searches.setdefault(user_id, []).append((now, query_id))


def has_held_searches(user_id: str | None) -> bool:
    return bool(user_id) and user_id in _held_searches


async def confirm_searches(user_id: str) -> int:
    """Mark this browser's held searches as a person's (search_log.js = 1), here
    and in Turso, which pushes only new rows. Returns how many. Never raises."""
    now = time.monotonic()
    ids = [qid for t, qid in _held_searches.pop(user_id, []) if now - t <= HOLD_S]
    if not ids:
        return 0
    sql = f"UPDATE search_log SET js = 1 WHERE js = 0 AND query_id IN ({', '.join('?' * len(ids))})"
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            await conn.execute(sql, ids)
            await conn.commit()
    except Exception as e:
        errors.report("analytics", "marking searches as a person's failed", e)
        return 0
    from app import turso_sync
    if turso_sync.enabled():
        try:
            await turso_sync._execute([{"sql": sql, "args": [turso_sync._cell(a) for a in ids]}], timeout=30)
        except Exception as e:
            errors.report("analytics", "marking searches as a person's in Turso failed", e)
    return len(ids)


def overview_key(query: str, arxiv_ids: list[str]) -> str:
    h = hashlib.sha256()
    for part in [(ai_usage.query_subject(query) or "").lower(), OVERVIEW_PROMPT_VERSION, *arxiv_ids[:5]]:
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()


async def cached_overview(query: str, arxiv_ids: list[str]) -> str | None:
    """The overview shown for this query over these papers in the last OVERVIEW_TTL_S, or None."""
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            cur = await conn.execute(
                "SELECT overview FROM search_overviews WHERE cache_key = ? AND overview IS NOT NULL "
                "AND created_at >= datetime('now', ?)",
                (overview_key(query, arxiv_ids), f"-{OVERVIEW_TTL_S} second"))
            row = await cur.fetchone()
        return row[0] if row else None
    except Exception as e:
        errors.report("analytics", "reading a cached overview failed", e)
        return None


async def save_overview(query: str, arxiv_ids: list[str], overview_html: str) -> None:
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            await conn.execute(
                "INSERT OR REPLACE INTO search_overviews (cache_key, query, paper_ids, overview) VALUES (?, ?, ?, ?)",
                (overview_key(query, arxiv_ids), ai_usage.query_subject(query), ",".join(arxiv_ids[:5]),
                 overview_html))
            await conn.commit()
    except Exception as e:
        errors.report("analytics", "saving an overview failed", e)


# ── housekeeping ─────────────────────────────────────────────────────────────

async def housekeep() -> None:
    """Clear query text and overviews older than RETENTION_DAYS, here and in Turso."""
    sql = [s.format(d=RETENTION_DAYS) for s in _EXPIRE]
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            for s in sql:
                await conn.execute(s)
            await conn.commit()
    except Exception as e:
        errors.report("analytics", "clearing old search text failed", e)
    from app import turso_sync
    if not turso_sync.enabled():
        return
    try:
        # turso_sync only pushes new rows; text cleared from old ones must be
        # cleared there too, or a restore would bring it back.
        await turso_sync._execute([{"sql": s} for s in sql], timeout=60)
    except Exception as e:
        errors.report("analytics", "clearing old search text in Turso failed", e)


# ── readers ──────────────────────────────────────────────────────────────────

READER_METRICS = ("pages", "searches", "feed_pages", "opens", "saves", "passes", "asks",
                  "human", "automated", "active_s")
# Set once per reader per day, by the first beacon of the day (record_beacon).
READER_FIRSTS = ("source", "landing")
FLUSH_S = 60
# An unconfirmed browser's counts wait this long for its first beacon (sent
# 1.5 s after a page shows), then are dropped. Long enough for a slow phone.
HOLD_S = 600
ACTIVE_CAP_S = 1800          # one page's reported time in view is capped at 30 minutes
SYNTHETIC_UA = "researchit-" # our own scripts (scripts/search_check.py): never readers
_PAPER_ACTION = re.compile(r"^/api/papers/[^/]+/(save|not-interested|ask)$")
_NOT_PAGES = ("/api/", "/static/", "/fig/", "/healthz", "/admin", "/favicon")
_readers: dict[tuple[str, str], dict] = {}


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _row(user_id: str) -> dict:
    row = _readers.get((_today(), user_id[:64]))
    if row is None:
        row = _readers[(_today(), user_id[:64])] = {"owner": False, "_ok": False, "_t": time.monotonic()}
    return row


def count_reader(user_id: str | None, metric: str, owner: bool = False, n: int = 1,
                 confirmed: bool = False) -> None:
    """Add to today's count for this reader. Never blocks, never raises.

    `confirmed`: the browser has run the page's script (app/visitor_check.py).
    An unconfirmed reader's counts are written only once it is."""
    if not user_id or metric not in READER_METRICS or n <= 0:
        return
    row = _row(user_id)
    row["owner"] = row["owner"] or bool(owner)
    row["_ok"] = row["_ok"] or bool(confirmed) or bool(owner)
    row[metric] = row.get(metric, 0) + n


def first_of_day(user_id: str, field: str, value: str | None) -> None:
    """Remember `value` for today unless this reader already has one."""
    if not user_id or field not in READER_FIRSTS or not value:
        return
    _row(user_id).setdefault(field, value[:40])


def is_synthetic(request) -> bool:
    """One of our own scripts (the nightly search check): its searches are
    real searches, but it is not a reader and must never count as one."""
    return (request.headers.get("user-agent") or "").lower().startswith(SYNTHETIC_UA)


# ── where people come from ───────────────────────────────────────────────────
# Referrer hosts, grouped. Only the group is stored, never the address.
_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # AI first: gemini.google.com is Gemini, not Google search.
    ("ai:chatgpt", ("chatgpt.com", "chat.openai.com")), ("ai:claude", ("claude.ai",)),
    ("ai:perplexity", ("perplexity.ai",)), ("ai:gemini", ("gemini.google.com",)),
    ("ai:copilot", ("copilot.microsoft.com",)),
    ("search:google", ("google.",)), ("search:bing", ("bing.com",)), ("search:duckduckgo", ("duckduckgo.com",)),
    ("search:other", ("yahoo.", "ecosia.org", "search.brave.com", "yandex.", "baidu.com", "qwant.com",
                      "startpage.com", "kagi.com")),
    ("social:hackernews", ("news.ycombinator.com",)), ("social:reddit", ("reddit.com",)),
    ("social:x", ("t.co", "x.com", "twitter.com")), ("social:linkedin", ("linkedin.com", "lnkd.in")),
    ("social:facebook", ("facebook.com", "fb.com")), ("social:bluesky", ("bsky.app",)),
    ("social:mastodon", ("mastodon.",)), ("social:discord", ("discord.com",)), ("social:slack", ("slack.com",)),
    ("social:whatsapp", ("whatsapp.com", "wa.me")), ("social:telegram", ("t.me", "telegram.org")),
    ("ref:huggingface", ("huggingface.co", "hf.co")), ("ref:github", ("github.com",)),
    ("ref:arxiv", ("arxiv.org", "alphaxiv.org")),
)


def traffic_source(referrer: str | None, utm_source: str | None, own_host: str) -> str:
    """Where a visit came from: search:<engine>, ai:<engine>, social:<site>,
    ref:<site>, other (any other site), internal (this site) or direct."""
    utm = (utm_source or "").strip().lower()
    if utm:
        for group, hosts in _SOURCES:
            name = group.split(":", 1)[1]
            if utm == name or any(h.strip(".") in utm for h in hosts):
                return group
        return "other"
    from urllib.parse import urlsplit
    host = (urlsplit((referrer or "").strip()).hostname or "").lower()
    if not host:
        return "direct"
    own = (own_host or "").split(":")[0].lower()
    if host == own or host.endswith("." + own):
        return "internal"
    for group, hosts in _SOURCES:
        for h in hosts:
            if (host == h.strip(".") or host.endswith("." + h.strip("."))) if not h.endswith(".") \
                    else (host.startswith(h) or ("." + h) in host):
                return group
    return "other"


def record_beacon(user_id: str | None, owner: bool, data: dict, own_host: str) -> str:
    """One report from a page's script (POST /api/v). Returns what it counted.

    kind "view": the page was in view for a moment, or touched. A browser that
    says it is automated (navigator.webdriver: Playwright, Puppeteer, Selenium)
    counts as `automated`, never `human`. The first view of the day sets the
    reader's source and landing page type.
    kind "leave": seconds the page was in view, added to active_s.
    """
    if not user_id:
        return "no-reader"
    kind = data.get("k")
    if kind == "view":
        # Either way the script ran, so the reader's held counts are written;
        # `automated` keeps a test browser out of the people counts.
        if data.get("wd"):
            count_reader(user_id, "automated", owner, confirmed=True)
            return "automated"
        count_reader(user_id, "human", owner, confirmed=True)
        from app import bots
        src = traffic_source(data.get("r"), data.get("u"), own_host)
        if src != "internal":
            first_of_day(user_id, "source", src)
        first_of_day(user_id, "landing", bots.page_type(str(data.get("p") or "/")[:200]))
        return "human"
    if kind == "leave":
        try:
            secs = int(float(data.get("s") or 0))
        except (TypeError, ValueError):
            return "bad"
        if 0 < secs:
            count_reader(user_id, "active_s", owner, min(secs, ACTIVE_CAP_S), confirmed=True)
            return "active"
    return "ignored"


def observe(request, status: int, content_type: str) -> None:
    """Count one finished request against its reader, by what the request was.

    Bots are counted apart, per class, name and page type, in ops_daily
    (`bot:<class>:<name>:<page>`, plus `bot_status:<class>:<code>` for errors),
    and never as readers. A person arriving from an AI answer adds
    `ai_ref:<engine>:<page>`. See app/bots.py and docs/AEO-PLAN.md.
    """
    from app import bots, ops_digest
    path = request.url.path
    found = bots.identify(request.headers.get("user-agent"))
    if found is not None:
        if not path.startswith(("/static/", "/fig/", "/favicon")):
            cls, name = found
            if status >= 400:
                ops_digest.count(f"bot_status:{cls}:{status}")
            else:
                ops_digest.count(f"bot:{cls}:{name}:{bots.page_type(path)}")
        return
    if status >= 400 or path.startswith(("/v1", "/mcp")):
        return                                   # agent calls are counted in app/agent_api.py
    if (request.method == "GET" and request.headers.get("HX-Request") != "true"
            and content_type.startswith("text/html")):
        engine = bots.ai_referral(request)
        if engine:
            ops_digest.count(f"ai_ref:{engine}:{bots.page_type(path)}")
    if is_synthetic(request):
        if not path.startswith(("/static/", "/fig/", "/favicon")):
            ops_digest.count("synthetic:requests")
        return
    from app import features, visitor_check
    path, method = request.url.path, request.method
    partial = request.headers.get("HX-Request") == "true"
    is_page = (method == "GET" and not partial and content_type.startswith("text/html")
               and not path.startswith(_NOT_PAGES))
    if is_page:
        visitor_check.note_page(request)
    user_id = request.cookies.get(config.COOKIE_NAME)
    if not user_id:
        return                                   # a first visit; the cookie is being set now
    owner = features.has_preview(request)
    ok = visitor_check.confirmed(request)
    if method == "GET":
        if path == "/search" and request.query_params.get("q", "").strip():
            state = getattr(request, "state", None)
            # Once per search: not again for cached results already counted, and
            # not for the page shell, whose own fetch runs (and counts) the search.
            if not getattr(state, "repeat_search", False) and not getattr(state, "search_shell", False):
                count_reader(user_id, "searches", owner, confirmed=ok)
        elif path == "/api/recommendations":
            count_reader(user_id, "feed_pages", owner, confirmed=ok)
        elif path.startswith("/p/") and not partial:
            count_reader(user_id, "opens", owner, confirmed=ok)
        if is_page:
            count_reader(user_id, "pages", owner, confirmed=ok)
    elif method == "POST":
        m = _PAPER_ACTION.match(path)
        if m:
            count_reader(user_id, {"save": "saves", "not-interested": "passes", "ask": "asks"}[m.group(1)], owner,
                         confirmed=ok)


async def flush_readers() -> None:
    """Write pending reader counts. On failure they are kept for the next flush."""
    if not _readers:
        return
    now = time.monotonic()
    items, dropped = [], {}
    for key, row in list(_readers.items()):
        if row.get("_ok") or row.get("owner"):
            items.append((key, _readers.pop(key)))
        elif now - row.get("_t", now) > HOLD_S:
            # Never ran the script: not a reader. Only the totals are kept.
            _readers.pop(key)
            dropped["browsers"] = dropped.get("browsers", 0) + 1
            for m in ("pages", "searches", "opens"):
                dropped[m] = dropped.get(m, 0) + row.get(m, 0)
    if dropped:
        from app import ops_digest
        for m, n in dropped.items():
            if n:
                ops_digest.count(f"unconfirmed:{m}", n)
    if not items:
        return
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            cols = READER_METRICS + READER_FIRSTS
            for (day, user_id), add in items:
                cur = await conn.execute(
                    f"SELECT owner, {', '.join(cols)} FROM reader_days WHERE day = ? AND user_id = ?",
                    (day, user_id))
                row = await cur.fetchone() or (0,) + (0,) * len(READER_METRICS) + (None,) * len(READER_FIRSTS)
                values = [(row[i + 1] or 0) + add.get(m, 0) for i, m in enumerate(READER_METRICS)]
                firsts = [row[1 + len(READER_METRICS) + i] or add.get(f) for i, f in enumerate(READER_FIRSTS)]
                # Whole-row replace, never UPDATE: a new id is what makes turso_sync push it.
                await conn.execute(
                    f"INSERT OR REPLACE INTO reader_days (day, user_id, owner, {', '.join(cols)}) "
                    f"VALUES (?, ?, ?, {', '.join('?' * len(cols))})",
                    (day, user_id, 1 if (row[0] or add["owner"]) else 0, *values, *firsts))
            await conn.commit()
    except Exception as e:
        for key, add in items:
            row = _readers.setdefault(key, {"owner": False, "_ok": True, "_t": now})
            row["owner"] = row["owner"] or add["owner"]
            row["_ok"] = True
            for m in READER_METRICS:
                if add.get(m):
                    row[m] = row.get(m, 0) + add[m]
            for f in READER_FIRSTS:
                if add.get(f):
                    row.setdefault(f, add[f])
        errors.report("analytics", "writing reader counts failed", e)


# ── running ──────────────────────────────────────────────────────────────────

_tasks: list[asyncio.Task] = []


async def _housekeeping_loop() -> None:
    while True:
        await housekeep()
        await asyncio.sleep(HOUSEKEEP_EVERY_S)


async def _flush_loop() -> None:
    while True:
        await asyncio.sleep(FLUSH_S)
        await flush_readers()


# The nightly search check (.github/workflows/search-check.yml) ran from 19 Nov
# 2026 before its searches were marked as the owner's (0ad408b, 24 Nov): 523
# rows, its 100 queries six times over, read as people searching. Relabelled at
# start, here and in Turso; a no-op once done. Only its own queries, only then.
NIGHTLY_QUERIES = "scripts/search_check_queries.json"
NIGHTLY_UNMARKED = ("2026-11-19", "2026-11-24 14:00")


async def relabel_nightly_check() -> int:
    """Mark the unmarked nightly-check searches as the owner's. Returns rows changed here."""
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), NIGHTLY_QUERIES)
    try:
        with open(path) as f:
            queries = sorted({ai_usage.query_subject(x["query"]) for x in json.load(f)} - {None, ""})
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"[analytics] nightly-check relabel skipped: {e}")
        return 0
    if not queries:
        return 0
    sql = (f"UPDATE search_log SET owner = 1 WHERE owner = 0 AND created_at >= ? AND created_at < ? "
           f"AND query IN ({', '.join('?' * len(queries))})")
    args = [*NIGHTLY_UNMARKED, *queries]
    changed = 0
    try:
        async with aiosqlite.connect(config.DB_PATH) as conn:
            cur = await conn.execute(sql, args)
            changed = cur.rowcount or 0
            await conn.commit()
    except Exception as e:
        errors.report("analytics", "relabelling the nightly check failed", e)
    from app import turso_sync
    if turso_sync.enabled():
        try:
            # turso_sync pushes only new rows; an old row changed here must be
            # changed there too, or the next restore would bring the label back.
            await turso_sync._execute([{"sql": sql, "args": [turso_sync._cell(a) for a in args]}],
                                      timeout=60)
        except Exception as e:
            errors.report("analytics", "relabelling the nightly check in Turso failed", e)
    if changed:
        print(f"[analytics] marked {changed} nightly-check searches as the owner's")
    return changed


async def start() -> None:
    if not _tasks:
        # After turso_sync.start() (app/main.py), so the restored rows are here.
        _tasks.append(asyncio.create_task(relabel_nightly_check(), name="analytics-relabel"))
        _tasks.append(asyncio.create_task(_housekeeping_loop(), name="analytics-housekeeping"))
        _tasks.append(asyncio.create_task(_flush_loop(), name="analytics-readers"))


async def stop() -> None:
    while _tasks:
        task = _tasks.pop()
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    await flush_readers()


# ── reports for the owner's dashboards ───────────────────────────────────────

def _days(n: int) -> list[str]:
    now = time.time()
    return [time.strftime("%Y-%m-%d", time.gmtime(now - 86400 * i)) for i in range(n - 1, -1, -1)]


async def _all(conn, sql: str, *args) -> list:
    return await (await conn.execute(sql, args)).fetchall()


# A reader's first day: the earliest of their first recorded action and their
# first counted day, so readers from before reader_days began aren't "new".
_FIRST_SEEN = """
    SELECT user_id, MIN(day) AS first_day FROM (
        SELECT user_id, substr(timestamp, 1, 10) AS day FROM interactions
        UNION ALL SELECT user_id, day FROM reader_days) GROUP BY user_id"""
_OWNERS = "SELECT DISTINCT user_id FROM reader_days WHERE owner = 1"
# Browsers that said they were automated and never reported in as a person.
_AUTOMATED = ("SELECT user_id FROM reader_days GROUP BY user_id "
              "HAVING MAX(COALESCE(automated, 0)) > 0 AND MAX(COALESCE(human, 0)) = 0")


async def readers_report(days: int = 30, include_owner: bool = False) -> dict:
    """Readers per day, what they did, and the long view from interactions.

    A reader is a browser whose page script reported in (human or automated),
    or the owner's: from 1 Dec 2026 a crawler that never runs it made up most
    of the raw rows (app/visitor_check.py). Days before the beacon existed
    (`verified_since`) are counted as they were, having nothing to check."""
    async with aiosqlite.connect(config.DB_PATH) as conn:
        verified_since = (await _all(conn, "SELECT MIN(day) FROM reader_days WHERE human > 0"))[0][0]
    if verified_since and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(verified_since)):
        verified_since = None                    # it goes into the SQL text below: a day or nothing
    ran = (f"(COALESCE(human, 0) > 0 OR COALESCE(automated, 0) > 0 OR owner = 1 OR day < '{verified_since}')"
           if verified_since else "1 = 1")          # no beacon yet: nothing to check against
    owner_rd = f"AND {ran}" if include_owner else f"AND owner = 0 AND {ran}"
    owner_ix = "" if include_owner else f"AND user_id NOT IN ({_OWNERS})"
    since = f"-{days - 1} day"
    async with aiosqlite.connect(config.DB_PATH) as conn:
        per_day = await _all(conn, f"""
            SELECT r.day, COUNT(*), SUM(f.first_day = r.day), SUM(r.pages), SUM(r.searches), SUM(r.feed_pages),
                   SUM(r.opens), SUM(r.saves), SUM(r.passes), SUM(r.asks)
            FROM reader_days r JOIN ({_FIRST_SEEN}) f ON f.user_id = r.user_id
            WHERE r.day >= date('now', ?) {owner_rd} GROUP BY r.day""", since)
        windows = {}
        for label, back in (("today", 0), ("week", 6), ("month", days - 1)):
            windows[label] = (await _all(conn, f"SELECT COUNT(DISTINCT user_id) FROM reader_days "
                                               f"WHERE day >= date('now', ?) {owner_rd}", f"-{back} day"))[0][0]
        did = (await _all(conn, f"""
            SELECT COUNT(*), SUM(s > 0), SUM(o > 0), SUM(sv > 0), SUM(a > 0), SUM(d > 1) FROM (
                SELECT user_id, SUM(searches) s, SUM(opens) o, SUM(saves) sv, SUM(asks) a, COUNT(*) d
                FROM reader_days WHERE day >= date('now', ?) {owner_rd} GROUP BY user_id)""", since))[0]
        tracked_since = (await _all(conn, "SELECT MIN(day) FROM reader_days"))[0][0]
        months = await _all(conn, f"""
            SELECT substr(timestamp, 1, 7), COUNT(DISTINCT user_id), COUNT(*), SUM(event_type = 'save')
            FROM interactions WHERE 1 = 1 {owner_ix} GROUP BY 1 ORDER BY 1""")
        depth = await _all(conn, f"""
            SELECT CASE WHEN d = 1 THEN '1 day' WHEN d <= 3 THEN '2-3 days' WHEN d <= 7 THEN '4-7 days'
                        ELSE '8+ days' END, COUNT(*) FROM (
                SELECT user_id, COUNT(DISTINCT substr(timestamp, 1, 10)) d FROM interactions
                WHERE 1 = 1 {owner_ix} GROUP BY user_id) GROUP BY 1""")
        sources = await _all(conn, f"""
            SELECT COALESCE(source, '?'), SUM(event_type = 'save'), SUM(event_type IN ('click', 'view')),
                   SUM(event_type = 'not_interested') FROM interactions WHERE 1 = 1 {owner_ix}
            GROUP BY 1 ORDER BY 2 DESC LIMIT 8""")
        first_action = (await _all(conn, f"SELECT MIN(timestamp), COUNT(DISTINCT user_id) FROM interactions "
                                         f"WHERE 1 = 1 {owner_ix}"))[0]
    by_day = {r[0]: r for r in per_day}
    rows = []
    for d in _days(days):
        r = by_day.get(d)
        rows.append({"day": d, "readers": r[1] if r else 0, "new": r[2] if r else 0,
                     "returning": (r[1] - r[2]) if r else 0,
                     **{k: (r[i] or 0) if r else 0 for i, k in enumerate(
                         ("pages", "searches", "feed_pages", "opens", "saves", "passes", "asks"), start=3)}})
    order = {"1 day": 0, "2-3 days": 1, "4-7 days": 2, "8+ days": 3}
    return {
        "include_owner": include_owner, "tracked_since": tracked_since, "windows": windows,
        "verified_since": verified_since,
        "did": {"readers": did[0] or 0, "searched": did[1] or 0, "opened": did[2] or 0, "saved": did[3] or 0,
                "asked": did[4] or 0, "came_back": did[5] or 0},
        "days": rows,
        "months": [{"month": m, "readers": r, "actions": a, "saves": s or 0} for m, r, a, s in months],
        "depth": sorted(({"bucket": b, "readers": n} for b, n in depth), key=lambda x: order.get(x["bucket"], 9)),
        "sources": [{"source": s, "saves": sv or 0, "opens": o or 0, "passes": p or 0} for s, sv, o, p in sources],
        "since": first_action[0], "all_readers": first_action[1] or 0,
    }


async def searches_report(days: int = 30, include_owner: bool = False,
                          include_unconfirmed: bool = False) -> dict:
    """Searches per day, what came of them, top and failing queries, and the latest.

    By default only searches from a browser that had run the page's script
    (search_log.js = 1, recorded from 7 Dec 2026): a crawler clicking the
    front page's example searches, or one of our own scripts, is not someone
    searching. `include_unconfirmed` shows every row, older ones included."""
    owner = "" if include_owner else "AND s.owner = 0"
    if not include_unconfirmed:
        owner += " AND (s.js = 1 OR s.owner = 1)" if include_owner else " AND s.js = 1"
    since = f"-{days - 1} day"
    # A search "worked" when one of its results was opened or saved: the
    # results carry the search's query_id into interactions.
    outcome = """(SELECT MAX(event_type IN ('click', 'view')) FROM interactions i WHERE i.query_id = s.query_id) AS opened,
                 (SELECT MAX(event_type = 'save') FROM interactions i WHERE i.query_id = s.query_id) AS saved"""
    async with aiosqlite.connect(config.DB_PATH) as conn:
        per_day = await _all(conn, f"""
            SELECT substr(s.created_at, 1, 10), COUNT(*), SUM(s.n_results = 0),
                   SUM(s.mode IN ('keyword', 'arxiv_keyword')), SUM(s.rewritten IS NOT NULL),
                   CAST(AVG(s.latency_ms) AS INTEGER)
            FROM search_log s WHERE s.created_at >= date('now', ?) {owner} GROUP BY 1""", since)
        totals = (await _all(conn, f"""
            SELECT COUNT(*), SUM(n_results = 0), SUM(opened > 0), SUM(saved > 0), SUM(rewritten IS NOT NULL)
            FROM (SELECT s.*, {outcome} FROM search_log s WHERE s.created_at >= date('now', ?) {owner})""",
                              since))[0]
        top = await _all(conn, f"""
            SELECT LOWER(s.query), COUNT(*), CAST(AVG(s.n_results) AS INTEGER), SUM(opened > 0), SUM(saved > 0)
            FROM (SELECT s.*, {outcome} FROM search_log s WHERE s.query IS NOT NULL
                  AND s.created_at >= date('now', ?) {owner}) s
            GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 25""", since)
        nothing = await _all(conn, f"""
            SELECT LOWER(s.query), COUNT(*), MAX(s.created_at) FROM search_log s WHERE s.query IS NOT NULL
            AND s.n_results = 0 AND s.created_at >= date('now', ?) {owner} GROUP BY 1 ORDER BY 3 DESC LIMIT 15""",
                             since)
        latest = await _all(conn, f"""
            SELECT s.created_at, s.query, s.n_results, s.mode, s.rewritten, s.latency_ms, s.owner, {outcome},
                   (SELECT o.overview FROM search_overviews o WHERE LOWER(o.query) = LOWER(s.query)
                    ORDER BY o.id DESC LIMIT 1), s.encode_ms, s.rerank_ms, s.gap_s
            FROM search_log s WHERE s.query IS NOT NULL {owner} ORDER BY s.id DESC LIMIT 40""")
        timed = await _all(conn, f"""
            SELECT s.latency_ms, s.encode_ms, s.rerank_ms, s.gap_s FROM search_log s
            WHERE s.encode_ms IS NOT NULL AND s.created_at >= date('now', ?) {owner}""", since)
    by_day = {r[0]: r for r in per_day}
    rows = [{"day": d, "searches": by_day[d][1] if d in by_day else 0,
             "no_results": by_day[d][2] or 0 if d in by_day else 0,
             "keyword_only": by_day[d][3] or 0 if d in by_day else 0,
             "rewritten": by_day[d][4] or 0 if d in by_day else 0,
             "avg_ms": by_day[d][5] if d in by_day else None} for d in _days(days)]
    n = totals[0] or 0
    # What the people-only view leaves out, so an empty page says why
    # (12 Dec 2026: 51 rows in 6 days, 50 of them the front page's examples).
    from app.routers.welcome import EXAMPLES
    examples = [e.lower() for e in EXAMPLES]
    async with aiosqlite.connect(config.DB_PATH) as conn:
        checked_since = (await _all(conn, "SELECT MIN(created_at) FROM search_log WHERE js IS NOT NULL"))[0][0]
        hidden = (await _all(conn, f"""
            SELECT COUNT(*), SUM(LOWER(s.query) IN ({', '.join('?' * len(examples))}))
            FROM search_log s WHERE s.created_at >= date('now', ?) AND s.owner = 0 AND s.js = 0""",
                             *examples, since))[0]
    return {
        "hidden": {"n": 0 if include_unconfirmed else hidden[0] or 0,
                   "examples": 0 if include_unconfirmed else hidden[1] or 0},
        "include_owner": include_owner, "include_unconfirmed": include_unconfirmed,
        "checked_since": (checked_since or "")[:10] or None, "days": rows,
        "totals": {"searches": n, "no_results": totals[1] or 0, "opened": totals[2] or 0, "saved": totals[3] or 0,
                   "rewritten": totals[4] or 0},
        "top": [{"query": q, "times": c, "avg_results": r, "opened": o or 0, "saved": s or 0}
                for q, c, r, o, s in top],
        "nothing": [{"query": q, "times": c, "last": t} for q, c, t in nothing],
        "latest": [{"at": a, "query": q, "results": r, "mode": m, "rewritten": rw, "ms": ms, "owner": bool(ow),
                    "opened": bool(op), "saved": bool(sv), "overview": ov, "encode_ms": en, "rerank_ms": rr,
                    "after": _after(en, gap)}
                   for a, q, r, m, rw, ms, ow, op, sv, ov, en, rr, gap in latest],
        "speed": _speed(timed),
        "retention_days": RETENTION_DAYS,
    }


# Cards a feed served (feed_exposures, replicated since 2026-11-13) joined to what
# the reader then did with the same paper under the same query_id. The tier and
# position are the serving policy's, so open and save rates by position are the
# raw numbers an IPS estimate would start from, not debiased ones.
_FEED_ACTED = """
    SELECT user_id, paper_id, query_id, MAX(event_type IN ('click', 'view')) AS opened,
           MAX(event_type = 'save') AS saved, MAX(event_type = 'not_interested') AS passed
    FROM interactions WHERE query_id IS NOT NULL AND timestamp >= date('now', ?)
    GROUP BY user_id, paper_id, query_id"""
_POSITIONS = (("1–3", 0, 2), ("4–10", 3, 9), ("11–20", 10, 19), ("21+", 20, 10**9))
_TIERS = {0: "Starter (no saves yet)", 1: "Interests", 2: "Long-term profile", 3: "Similar to a save"}


async def feed_report(days: int = 30, include_owner: bool = False) -> dict:
    """What the feed showed per day and what readers did with it."""
    owner = "" if include_owner else f"AND e.user_id NOT IN ({_OWNERS})"
    # Automated test browsers (app/routers/beacon.py) are never readers served.
    owner += f" AND e.user_id NOT IN ({_AUTOMATED})"
    since = f"-{days - 1} day"
    joined = f"""
        FROM feed_exposures e LEFT JOIN ({_FEED_ACTED}) a
          ON a.user_id = e.user_id AND a.paper_id = e.paper_id AND a.query_id = e.query_id
        WHERE e.shown_at >= date('now', ?) {owner}"""
    acted = "COUNT(*), SUM(a.opened), SUM(a.saved), SUM(a.passed), SUM(a.opened > a.saved)"
    async with aiosqlite.connect(config.DB_PATH) as conn:
        per_day = await _all(conn, f"""SELECT substr(e.shown_at, 1, 10), COUNT(DISTINCT e.user_id),
            COUNT(DISTINCT e.query_id), {acted} {joined} GROUP BY 1""", since, since)
        total = (await _all(conn, f"""SELECT COUNT(DISTINCT e.user_id), COUNT(DISTINCT e.query_id), {acted}
            {joined}""", since, since))[0]
        by_pos = await _all(conn, f"""SELECT CASE {" ".join(
            f"WHEN e.position BETWEEN {lo} AND {hi} THEN '{lab}'" for lab, lo, hi in _POSITIONS)}
            ELSE '?' END, {acted} {joined} GROUP BY 1""", since, since)
        by_tier = await _all(conn, f"""SELECT e.tier, {acted} {joined} GROUP BY 1 ORDER BY 1""", since, since)
        by_source = await _all(conn, f"""SELECT COALESCE(e.candidate_source, '?'), {acted} {joined}
            GROUP BY 1 ORDER BY 2 DESC LIMIT 10""", since, since)

    def row(r) -> dict:
        return {"shown": r[0] or 0, "opened": r[1] or 0, "saved": r[2] or 0, "passed": r[3] or 0,
                "opened_only": r[4] or 0}

    by_d = {r[0]: r for r in per_day}
    rows = []
    for d in _days(days):
        r = by_d.get(d)
        rows.append({"day": d, "readers": r[1] if r else 0, "feeds": r[2] if r else 0,
                     **(row(r[3:]) if r else row((0,) * 5))})
    pos = {r[0]: row(r[1:]) for r in by_pos}
    runtime = runtime_stats.timings()
    counters = runtime_stats.counters()
    return {
        "include_owner": include_owner, "days": rows,
        "totals": {"readers": total[0] or 0, "feeds": total[1] or 0, **row(total[2:])},
        "positions": [{"label": lab, **pos.get(lab, row((0,) * 5))} for lab, _, _ in _POSITIONS],
        "tiers": [{"label": _TIERS.get(r[0], f"Tier {r[0]}"), **row(r[1:])} for r in by_tier],
        "sources": [{"label": r[0], **row(r[1:])} for r in by_source],
        "speed": {k: runtime.get(kind, {}).get(key) for k, kind, key in (
            ("page", "feed_first_page", "request_ms"), ("build", "feed_tier1", "total_ms"),
            ("searches", "feed_tier1", "cluster_search_ms"))},
        "builds": runtime.get("feed_tier1", {}).get("n", 0),
        "shards": {name: {"time": runtime.get("shard:search_by_vector_with_scores", {}).get(f"{name}_ms"),
                          "late": counters.get(f"shard_late_{name}", 0)} for name in ("a", "b", "recent")},
    }


def _after(encode_ms: int | None, gap_s: int | None) -> str | None:
    """What came before a search that ran the models, when it may have found them cold."""
    if encode_ms is None:
        return None
    if gap_s is None:
        return "first after a restart"
    return f"after {gap_s / 3600:.1f} h quiet" if gap_s >= QUIET_S else None


def _speed(rows: list) -> list[dict]:
    """Median and 95th percentile of the whole search, the encode and the
    cross-encoder: all searches that ran the models, those after a quiet spell,
    and the first after each restart. The last two are where models that left
    RAM would show (app/keep_warm.py)."""
    groups = [("All searches", rows),
              ("After an hour or more without a search", [r for r in rows if r[3] is not None and r[3] >= QUIET_S]),
              ("First after a restart", [r for r in rows if r[3] is None])]
    out = []
    for label, group in groups:
        row: dict = {"label": label, "searches": len(group)}
        for i, stage in ((0, "total"), (1, "encode"), (2, "rerank")):
            xs = [r[i] for r in group if r[i] is not None]
            # A true median: the quiet groups hold a handful of searches, where
            # the upper middle value runtime_stats uses would overstate it.
            row[stage] = {"p50": round(statistics.median(xs)), "p95": runtime_stats.pct(xs, 0.95)} if xs else None
        out.append(row)
    return out


async def ai_history(limit: int = 60) -> dict:
    """Every AI call grouped by the paper or search it was for, with what was written."""
    async with aiosqlite.connect(config.DB_PATH) as conn:
        papers = await _all(conn, f"""
            SELECT subject, COUNT(*), SUM(feature = 'explain'), SUM(feature = 'briefing'), SUM(feature = 'ask'),
                   SUM(status != 'ok'), COALESCE(SUM(tokens_in), 0) + COALESCE(SUM(tokens_out), 0), MAX(created_at)
            FROM llm_calls WHERE subject IS NOT NULL AND feature IN ('explain', 'briefing', 'ask')
            GROUP BY subject ORDER BY MAX(id) DESC LIMIT {int(limit)}""")
        ids = [p[0] for p in papers]
        marks = ",".join("?" * len(ids)) or "''"
        explanations = dict(await _all(conn, f"""
            SELECT arxiv_id, explanation FROM paper_explanations WHERE id IN (
                SELECT MAX(id) FROM paper_explanations WHERE arxiv_id IN ({marks}) AND instr(cache_key, ':') = 0
                GROUP BY arxiv_id)""", *ids))
        briefings = dict(await _all(conn, f"""
            SELECT arxiv_id, status FROM paper_briefings WHERE id IN (
                SELECT MAX(id) FROM paper_briefings WHERE arxiv_id IN ({marks}) GROUP BY arxiv_id)""", *ids))
        written = dict(await _all(conn, f"""
            SELECT arxiv_id, COUNT(*) FROM paper_briefings WHERE arxiv_id IN ({marks}) GROUP BY arxiv_id""", *ids))
        titles = dict(await _all(conn, f"SELECT arxiv_id, title FROM paper_metadata WHERE arxiv_id IN ({marks})",
                                 *ids))
        queries = await _all(conn, f"""
            SELECT subject, SUM(feature = 'search_rewrite'), SUM(feature = 'search_overview'), SUM(status != 'ok'),
                   COALESCE(SUM(tokens_in), 0) + COALESCE(SUM(tokens_out), 0), MAX(created_at)
            FROM llm_calls WHERE subject IS NOT NULL AND feature IN ('search_rewrite', 'search_overview')
            GROUP BY subject ORDER BY MAX(id) DESC LIMIT {int(limit)}""")
        rewrites = dict(await _all(conn, """
            SELECT LOWER(query), rewritten FROM search_log WHERE rewritten IS NOT NULL AND id IN (
                SELECT MAX(id) FROM search_log WHERE rewritten IS NOT NULL GROUP BY LOWER(query))"""))
        overviews = dict(await _all(conn, """
            SELECT LOWER(query), overview FROM search_overviews WHERE overview IS NOT NULL AND id IN (
                SELECT MAX(id) FROM search_overviews GROUP BY LOWER(query))"""))
    missing = [i for i in ids if i not in titles]
    if missing:
        try:
            from app import local_meta
            found = await asyncio.to_thread(local_meta.fetch_rows, missing)
            titles.update({r["arxiv_id"]: r.get("title") or "" for r in found or []})
        except Exception:
            pass
    return {
        "papers": [{"arxiv_id": a, "title": titles.get(a) or "", "calls": n, "explain": e or 0, "briefing": b or 0,
                    "ask": k or 0, "failed": f or 0, "tokens": t, "last": last,
                    "plain": explanations.get(a), "briefing_status": briefings.get(a),
                    "briefings_written": written.get(a, 0)}
                   for a, n, e, b, k, f, t, last in papers],
        "queries": [{"query": q, "rewrites": r or 0, "overviews": o or 0, "failed": f or 0, "tokens": t, "last": last,
                     "rewritten": rewrites.get(q.lower()), "overview": overviews.get(q.lower())}
                    for q, r, o, f, t, last in queries],
        "retention_days": RETENTION_DAYS,
    }


# ── people (verified by the page's beacon) ────────────────────────────────────

ENGAGED_S = 30     # in view this long, or a search, save, question or second page, is an engaged visit
# A reader-day that is a person: the beacon came, from a browser that never said it was automated.
_PERSON = "COALESCE(r.human, 0) > 0 AND COALESCE(r.automated, 0) = 0"
# r.human counts the pages that reported in, including a newcomer's first page,
# which the server-side page count misses (the cookie is only being set then).
_ENGAGED = (f"(r.active_s >= {ENGAGED_S} OR r.searches > 0 OR r.saves > 0 OR r.asks > 0 "
            "OR r.human >= 2 OR r.pages >= 2 OR r.opens >= 2)")
FEATURE_CLICKS = {"digest": ("digest", "digest_email", "since_last_visit"), "daily": ("daily_page",)}


async def people_report(days: int = 30, include_owner: bool = False) -> dict:
    """People (not browsers), what they did, where they came from, and the new
    surfaces, with a reconciliation of everything left out. Pure reads."""
    from app import ops_digest
    owner = "" if include_owner else "AND r.owner = 0"
    since = f"-{days - 1} day"
    people_ids = f"SELECT DISTINCT r.user_id FROM reader_days r WHERE {_PERSON} {owner} AND r.day >= date('now', ?)"
    async with aiosqlite.connect(config.DB_PATH) as conn:
        verified_since = (await _all(conn, "SELECT MIN(day) FROM reader_days WHERE human > 0"))[0][0]
        windows = {}
        for label, back in (("today", 0), ("week", 6), ("month", days - 1)):
            windows[label] = (await _all(conn, f"SELECT COUNT(DISTINCT r.user_id) FROM reader_days r "
                                               f"WHERE {_PERSON} {owner} AND r.day >= date('now', ?)",
                                         f"-{back} day"))[0][0]
        totals = (await _all(conn, f"""
            SELECT COUNT(*), SUM(engaged), SUM(d > 1), SUM(s > 0), SUM(o > 0), SUM(sv > 0), SUM(a > 0), SUM(act)
            FROM (SELECT r.user_id, MAX({_ENGAGED}) engaged, SUM(r.searches) s, SUM(r.opens) o,
                         SUM(r.saves) sv, SUM(r.asks) a, SUM(r.active_s) act
                  FROM reader_days r WHERE {_PERSON} {owner} AND r.day >= date('now', ?) GROUP BY r.user_id) p
            JOIN (SELECT user_id, COUNT(DISTINCT day) d FROM reader_days WHERE day >= date('now', ?)
                  GROUP BY user_id) v ON v.user_id = p.user_id""",
                                 since, since))[0]
        # A browser is new on the first day it was ever seen, verified or not: the
        # cookie is one browser, so a person who visited before counting began
        # (2026-11-30) is returning, not new. Crawlers never get a cookie.
        first_person = "SELECT user_id, MIN(day) first_day FROM reader_days GROUP BY user_id"
        per_day = await _all(conn, f"""
            SELECT r.day, COUNT(*), SUM(f.first_day = r.day), SUM({_ENGAGED}), SUM(r.active_s),
                   SUM(r.searches), SUM(r.opens), SUM(r.saves)
            FROM reader_days r JOIN ({first_person}) f ON f.user_id = r.user_id
            WHERE {_PERSON} {owner} AND r.day >= date('now', ?) GROUP BY r.day""", since)
        sources = await _all(conn, f"""
            SELECT COALESCE(r.source, 'unknown'), COUNT(DISTINCT r.user_id),
                   COUNT(DISTINCT CASE WHEN {_ENGAGED} THEN r.user_id END)
            FROM reader_days r WHERE {_PERSON} {owner} AND r.day >= date('now', ?) GROUP BY 1 ORDER BY 2 DESC""",
                             since)
        landings = await _all(conn, f"""
            SELECT COALESCE(r.landing, 'unknown'), COUNT(DISTINCT r.user_id)
            FROM reader_days r WHERE {_PERSON} {owner} AND r.day >= date('now', ?) GROUP BY 1 ORDER BY 2 DESC""",
                              since)
        # Everything a raw count would have called a reader, and why it isn't one here.
        # Everything a raw count would have called a reader, and why it isn't one
        # here: each browser falls in exactly one row, so the rows add up. A person
        # (as counted above) first, then yours, then a test tool, else unverified.
        # COALESCE: rows restored from Turso before these columns existed are NULL.
        recon = (await _all(conn, """
            SELECT COUNT(*), SUM(kind = 'owner'), SUM(kind = 'automated'), SUM(kind = 'person'),
                   SUM(kind = 'unverified')
            FROM (SELECT CASE
                    WHEN MAX(owner = 0 AND COALESCE(human, 0) > 0 AND COALESCE(automated, 0) = 0) THEN 'person'
                    WHEN MAX(owner) = 1 THEN 'owner'
                    WHEN MAX(COALESCE(automated, 0)) > 0 THEN 'automated'
                    ELSE 'unverified' END kind
                  FROM reader_days WHERE day >= date('now', ?) GROUP BY user_id)""", since))[0]
        features = {}
        for key, policy in (("digest", "digest_v1"), ("daily", "daily_page_v1")):
            shown = (await _all(conn, f"""
                SELECT COUNT(DISTINCT user_id) FROM feed_exposures WHERE policy_id = ?
                AND substr(shown_at, 1, 10) >= date('now', ?) AND user_id IN ({people_ids})""",
                                policy, since, since))[0][0]
            marks = ",".join("?" * len(FEATURE_CLICKS[key]))
            clicks = (await _all(conn, f"""
                SELECT COUNT(*), COUNT(DISTINCT user_id) FROM interactions WHERE event_type = 'click'
                AND source IN ({marks}) AND substr(timestamp, 1, 10) >= date('now', ?)
                AND user_id IN ({people_ids})""", *FEATURE_CLICKS[key], since, since))[0]
            features[key] = {"people_shown": shown or 0, "clicks": clicks[0] or 0, "people_clicked": clicks[1] or 0}
        try:
            subs = dict(await _all(conn, "SELECT status, COUNT(*) FROM digest_subscriptions GROUP BY status"))
        except aiosqlite.OperationalError:
            subs = {}
    ops = await ops_digest.last_days(days)
    bot_fetches = sum(n for m in ops.values() for k, n in m.items() if k.startswith("bot:"))
    synthetic = sum(n for m in ops.values() for k, n in m.items() if k == "synthetic:requests")
    rss = sum(n for m in ops.values() for k, n in m.items() if k == "digest_rss")
    cards: dict[str, int] = {}
    for m in ops.values():
        for k, n in m.items():
            parts = k.split(":")
            if parts[0] == "bot" and len(parts) == 4 and parts[3] == "share_card":
                cards[parts[2]] = cards.get(parts[2], 0) + n
    by_day = {r[0]: r for r in per_day}
    rows = []
    for d in _days(days):
        r = by_day.get(d)
        rows.append({"day": d, "people": r[1] if r else 0, "new": (r[2] or 0) if r else 0,
                     "returning": (r[1] - (r[2] or 0)) if r else 0, "engaged": (r[3] or 0) if r else 0,
                     "minutes": round((r[4] or 0) / 60) if r else 0, "searches": (r[5] or 0) if r else 0,
                     "opens": (r[6] or 0) if r else 0, "saves": (r[7] or 0) if r else 0})
    people = totals[0] or 0
    return {
        "verified_since": verified_since, "windows": windows, "engaged_s": ENGAGED_S,
        "totals": {"people": people, "engaged": totals[1] or 0, "came_back": totals[2] or 0,
                   "searched": totals[3] or 0, "opened": totals[4] or 0, "saved": totals[5] or 0,
                   "asked": totals[6] or 0,
                   "minutes_each": round((totals[7] or 0) / 60 / people, 1) if people else 0},
        "days": rows,
        "sources": [{"source": s, "people": p, "engaged": e} for s, p, e in sources],
        "landings": [{"page": pg, "people": p} for pg, p in landings],
        "recon": {"browsers": recon[0] or 0, "owner": recon[1] or 0, "automated": recon[2] or 0,
                  "people": recon[3] or 0, "unverified": recon[4] or 0,
                  "bot_fetches": bot_fetches, "synthetic": synthetic},
        "features": {**features, "digest_links": sum(subs.values()), "email_active": subs.get("active", 0),
                     "email_pending": subs.get("pending", 0), "rss_fetches": rss,
                     "share_cards": sorted(cards.items(), key=lambda kv: -kv[1])},
    }
