"""
app/analytics.py: the search log, the AI overviews shown for searches (also
their cache), and the 90-day clearing of what people typed.
"""
import asyncio
from unittest.mock import patch

import aiosqlite
import pytest
from fastapi.testclient import TestClient

from app import analytics, config, hybrid_search_svc, turso_svc, visitor_check


async def rows(sql, *args):
    async with aiosqlite.connect(config.DB_PATH) as conn:
        return await (await conn.execute(sql, args)).fetchall()


async def execute(sql, *args):
    async with aiosqlite.connect(config.DB_PATH) as conn:
        await conn.execute(sql, args)
        await conn.commit()


# ── the search log ───────────────────────────────────────────────────────────

async def test_a_search_is_logged_collapsed_without_a_reader():
    await analytics.log_search("  drone \n navigation ", "q-1", 10, "hybrid", "UAV vision-language navigation", 812, False)
    await analytics.log_search("transformers", "q-2", 0, "keyword", "transformers", 90, True)
    await analytics.log_search("   ", "q-3", 0, "hybrid", None, 5, False)            # nothing typed: not logged
    assert await rows("SELECT query, query_id, n_results, mode, rewritten, latency_ms, owner FROM search_log") == [
        ("drone navigation", "q-1", 10, "hybrid", "UAV vision-language navigation", 812, 0),
        ("transformers", "q-2", 0, "keyword", None, 90, 1)]               # a rewrite that changed nothing isn't kept
    cols = [r[1] for r in await rows("PRAGMA table_info(search_log)")]
    assert "user_id" not in cols



async def test_a_search_keeps_its_stage_times_unless_it_came_from_the_cache():
    meta = {"encode_time_ms": 506, "bge_rerank_time_ms": 1367, "retrieval_time_ms": 1852, "rewrite_call_ms": 526,
            "meta_time_ms": 14, "gap_s": 31680, "total_ms": 3266}
    await analytics.log_search("graph neural networks", "q-1", 10, "hybrid", None, 3300, False, meta)
    await analytics.log_search("graph neural networks", "q-2", 10, "hybrid", None, 3, False, None)   # the cache
    assert await rows("SELECT encode_ms, rerank_ms, retrieval_ms, rewrite_ms, meta_ms, gap_s FROM search_log "
                      "ORDER BY id") == [(506, 1367, 1852, 526, 14, 31680), (None,) * 6]


async def test_speed_sets_searches_after_a_quiet_spell_and_a_restart_apart():
    for gap, total, encode, rerank in [(30, 1500, 140, 600), (40, 1700, 150, 700),
                                       (11880, 9151, 3839, 4345), (None, 2400, 300, 800)]:
        await analytics.log_search("q", "q", 10, "hybrid", None, total, False,
                                   {"encode_time_ms": encode, "bge_rerank_time_ms": rerank, "gap_s": gap})
    await analytics.log_search("q", "q", 10, "hybrid", None, 2, False, None)      # cached: no stage times
    report = await analytics.searches_report(include_owner=True, include_unconfirmed=True)
    every, quiet, restart = report["speed"]
    assert (every["searches"], quiet["searches"], restart["searches"]) == (4, 1, 1)
    assert quiet["encode"] == {"p50": 3839, "p95": 3839} and quiet["total"]["p50"] == 9151
    assert restart["rerank"] == {"p50": 800, "p95": 800}
    assert [s["after"] for s in report["latest"]] == [None, "first after a restart", "after 3.3 h quiet", None, None]


def test_the_stage_times_replicate_and_are_added_remotely():
    from app import turso_sync
    new = list(analytics.STAGES)
    cols = turso_sync.TABLES["search_log"]["cols"]
    assert cols[cols.index(new[0]):cols.index(new[0]) + len(new)] == new
    ddl = next(d for d in turso_sync.REMOTE_DDL if "TABLE IF NOT EXISTS search_log" in d)
    assert all(c in ddl for c in new)
    assert {("search_log", c) for c in new} <= {(t, c) for t, c, _ in turso_sync.REMOTE_COLUMNS}

def test_the_search_route_logs_each_search_with_its_results_query_id():
    from app.main import app

    async def fake_search(q, limit=20, return_meta=False, kind="reader", use_rewrite=True):
        return ["2609.00001", "2609.00002"], {"retrieval_mode": "keyword", "rewritten_query": None,
                                              "total_time_ms": 40}

    async def meta(ids):
        return {i: {"arxiv_id": i, "title": "T", "abstract": "A.", "authors": "[]"} for i in ids}

    with patch.object(hybrid_search_svc, "search", side_effect=fake_search), \
            patch.object(turso_svc, "fetch_metadata_batch", side_effect=meta), TestClient(app) as c:
        html = c.get("/search?q=drone+navigation", headers={"HX-Request": "true"}).text
    (query, qid, n, mode), = asyncio.run(rows("SELECT query, query_id, n_results, mode FROM search_log"))
    assert (query, n, mode) == ("drone navigation", 2, "keyword") and f"qid={qid}" in html


# ── overviews and their cache ────────────────────────────────────────────────

def overview_client(monkeypatch, calls):
    from app import groq_svc

    async def fake_summary(q, papers):
        calls.append(q)
        return f"<strong>{q}</strong> overview"

    async def meta(ids):
        return {i: {"arxiv_id": i, "title": "T", "abstract": "A."} for i in ids}

    monkeypatch.setattr(groq_svc, "generate_search_summary", fake_summary)
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", meta)
    # An overview is written only for a search this server ran (doc 06, 2026-12-05).
    from app import search_cache
    search_cache.put("drone navigation", [{"arxiv_id": i} for i in ("2609.00001", "2609.00002", "2609.00009")],
                     {"retrieval_mode": "hybrid"})
    search_cache.put("drones", [{"arxiv_id": "2609.00001"}], {"retrieval_mode": "hybrid"})
    from app.main import app
    return TestClient(app)


def test_the_same_search_over_the_same_papers_reuses_its_overview(monkeypatch):
    calls = []
    with overview_client(monkeypatch, calls) as c:
        a = c.get("/api/search/summary?q=drone+navigation&ids=2609.00001,2609.00002").text
        b = c.get("/api/search/summary?q=Drone   Navigation&ids=2609.00001,2609.00002").text
        c.get("/api/search/summary?q=drone+navigation&ids=2609.00009,2609.00002")      # other papers: new call
    assert calls == ["drone navigation", "drone navigation"] and "overview" in a and a == b
    assert asyncio.run(rows("SELECT query, paper_ids FROM search_overviews ORDER BY id")) == [
        ("drone navigation", "2609.00001,2609.00002"), ("drone navigation", "2609.00009,2609.00002")]


def test_a_week_old_overview_is_written_again(monkeypatch):
    calls = []
    with overview_client(monkeypatch, calls) as c:
        c.get("/api/search/summary?q=drones&ids=2609.00001")
        asyncio.run(execute("UPDATE search_overviews SET created_at = datetime('now', '-8 day')"))
        c.get("/api/search/summary?q=drones&ids=2609.00001")
    assert calls == ["drones", "drones"]


# ── clearing what people typed ───────────────────────────────────────────────

async def test_after_90_days_query_text_goes_and_the_counts_stay(monkeypatch):
    monkeypatch.setattr(analytics, "_tasks", [])
    for age, q in ((100, "old query"), (10, "new query")):
        await execute("INSERT INTO search_log (created_at, query, rewritten, n_results) VALUES "
                      f"(datetime('now', '-{age} day'), ?, 'rewritten', 3)", q)
        await execute("INSERT INTO search_overviews (cache_key, query, overview, created_at) VALUES "
                      f"(?, ?, 'o', datetime('now', '-{age} day'))", q, q)
        await execute("INSERT INTO llm_calls (feature, status, subject, created_at) VALUES "
                      f"('search_overview', 'ok', ?, datetime('now', '-{age} day'))", q)
        await execute("INSERT INTO llm_calls (feature, status, subject, created_at) VALUES "
                      f"('explain', 'ok', '2609.00001', datetime('now', '-{age} day'))")
    await analytics.housekeep()
    assert await rows("SELECT query, rewritten, n_results FROM search_log ORDER BY created_at") == [
        (None, None, 3), ("new query", "rewritten", 3)]
    assert await rows("SELECT query FROM search_overviews") == [("new query",)]
    assert await rows("SELECT feature, subject FROM llm_calls ORDER BY created_at, feature") == [
        ("explain", "2609.00001"), ("search_overview", None),           # papers keep their id
        ("explain", "2609.00001"), ("search_overview", "new query")]


async def test_the_clearing_runs_in_turso_too(monkeypatch):
    from app import turso_sync
    sent = []

    async def fake(stmts, timeout=60):
        sent.extend(s["sql"] for s in stmts)
        return [[] for _ in stmts]

    monkeypatch.setattr(turso_sync, "enabled", lambda: True)
    monkeypatch.setattr(turso_sync, "_execute", fake)
    await analytics.housekeep()
    assert len(sent) == 3 and all("-90 day" in s for s in sent)


def test_search_tables_replicate():
    from app import turso_sync
    assert "query" in turso_sync.TABLES["search_log"]["cols"]
    assert "overview" in turso_sync.TABLES["search_overviews"]["cols"]
    assert any("search_overviews" in d and "cache_key TEXT NOT NULL UNIQUE" in d for d in turso_sync.REMOTE_DDL)


# ── readers ──────────────────────────────────────────────────────────────────

from types import SimpleNamespace


BROWSER = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"


def req(method, path, cookie="reader-1", query=None, hx=False, preview=False):
    from app import features
    cookies = {config.COOKIE_NAME: cookie} if cookie else {}
    if preview:
        cookies[features.PREVIEW_COOKIE] = features._cookie_value()
    return SimpleNamespace(method=method, url=SimpleNamespace(path=path), cookies=cookies,
                           query_params=query or {},
                           headers={"user-agent": BROWSER, **({"HX-Request": "true"} if hx else {})})


@pytest.fixture
def readers(monkeypatch):
    monkeypatch.setattr(analytics, "_readers", {})
    monkeypatch.setattr(config, "PREVIEW_TOKEN", "owner-token")
    return analytics._readers


def counts(store, user="reader-1"):
    return {k: v for k, v in next(v for (d, u), v in store.items() if u == user).items() if k != "owner" and not k.startswith("_")}


def test_each_kind_of_request_counts_as_what_it_was(readers):
    html, frag = "text/html; charset=utf-8", "text/html"
    analytics.observe(req("GET", "/"), 200, html)
    analytics.observe(req("GET", "/search", query={"q": "drones"}), 200, html)
    analytics.observe(req("GET", "/search", query={"q": "more"}, hx=True), 200, frag)        # results swapped in
    analytics.observe(req("GET", "/api/recommendations"), 200, frag)
    analytics.observe(req("GET", "/p/2609.31507"), 200, html)
    analytics.observe(req("POST", "/api/papers/2609.31507/save"), 200, frag)
    analytics.observe(req("POST", "/api/papers/2609.31507/not-interested"), 200, frag)
    analytics.observe(req("POST", "/api/papers/2609.31507/ask"), 200, frag)
    assert counts(readers) == {"pages": 3, "searches": 2, "feed_pages": 1, "opens": 1, "saves": 1, "passes": 1,
                               "asks": 1}


@pytest.mark.parametrize("request_, status, ctype", [
    (req("GET", "/", cookie=None), 200, "text/html"),                 # first visit: no reader yet
    (req("GET", "/p/2609.31507"), 404, "text/html"),                  # failed requests don't count
    (req("GET", "/static/styles.css"), 200, "text/css"),
    (req("GET", "/fig/2609.31507/0-aaaaaaaa.webp"), 200, "image/webp"),
    (req("GET", "/healthz/ai"), 200, "application/json"),
    (req("GET", "/admin/ai"), 200, "text/html"),
    (req("GET", "/search", query={"q": "  "}), 200, "application/json"),
])
def test_what_does_not_count(readers, request_, status, ctype):
    analytics.observe(request_, status, ctype)
    assert readers == {}


def test_the_owners_browser_is_marked(readers):
    analytics.observe(req("GET", "/", preview=True), 200, "text/html")
    assert next(iter(readers.values()))["owner"] is True


async def test_counts_add_up_in_one_row_per_reader_and_day(readers):
    analytics.count_reader("reader-1", "searches", n=2, confirmed=True)
    analytics.count_reader("reader-2", "saves", confirmed=True)
    await analytics.flush_readers()
    analytics.count_reader("reader-1", "searches", confirmed=True)
    analytics.count_reader("reader-1", "opens", owner=True)
    await analytics.flush_readers()
    assert await rows("SELECT user_id, owner, searches, opens, saves FROM reader_days ORDER BY user_id") == [
        ("reader-1", 1, 3, 1, 0), ("reader-2", 0, 0, 0, 1)]


async def test_reader_counts_survive_a_failed_write(readers, monkeypatch):
    analytics.count_reader("reader-1", "asks", confirmed=True)
    monkeypatch.setattr(config, "DB_PATH", "/nonexistent/dir/x.db")
    await analytics.flush_readers()
    assert analytics._readers[(analytics._today(), "reader-1")]["asks"] == 1


def test_real_requests_are_counted_through_the_middleware(readers):
    from app.main import app
    with TestClient(app) as c:
        c.cookies.set(config.COOKIE_NAME, "reader-9")
        c.cookies.set(visitor_check.COOKIE, "1")         # its script has run before
        c.get("/collections")
    # Shutting the app down writes the counts.
    assert asyncio.run(rows("SELECT pages, owner FROM reader_days WHERE user_id = 'reader-9'")) == [(1, 0)]
