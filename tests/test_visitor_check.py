"""Visitors whose browsers never run the page's script (app/visitor_check.py).

From 1 Dec 2026 a crawler posing as a browser opened every paper once, which
queued arXiv fetches, wrote history and reader rows, and filled the
dashboards. These pin what changed: the page is the same for everyone, the
reader-only work waits for the beacon, and the dashboards count browsers that
ran the script.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest

from app import abstract_svc, analytics, config, db, ops_digest, paper_source_svc, qdrant_svc, turso_svc, visitor_check
from app.main import app

BROWSER = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
           "Chrome/131.0 Safari/537.36")
PID = "2005.11401"


def client(cookie: str | None = "reader-1", confirmed: bool = False, ip: str = "203.0.113.7"):
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                          headers={"user-agent": BROWSER, "x-forwarded-for": ip}, follow_redirects=False)
    if cookie:
        c.cookies.set(config.COOKIE_NAME, cookie, domain="test.local")
    if confirmed:
        c.cookies.set(visitor_check.COOKIE, "1", domain="test.local")
    return c


async def rows(sql, *args):
    async with aiosqlite.connect(config.DB_PATH) as conn:
        return await (await conn.execute(sql, args)).fetchall()


@pytest.fixture(autouse=True)
async def world(monkeypatch):
    await db.init_db()
    visitor_check.reset()
    monkeypatch.setattr(analytics, "_readers", {})

    async def meta(ids):
        return {a: {"arxiv_id": a, "title": "Retrieval-Augmented Generation", "abstract": "An abstract about RAG.",
                    "authors": '["Patrick Lewis"]', "category": "cs.CL", "published": "2020-05-22"} for a in ids}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", meta)
    monkeypatch.setattr(qdrant_svc, "get_paper_vectors", AsyncMock(return_value={}))
    queued: list = []
    monkeypatch.setattr(abstract_svc, "is_truncated", lambda a: True)
    monkeypatch.setattr(abstract_svc, "request", lambda a: queued.append(("abstract", a)))
    monkeypatch.setattr(paper_source_svc, "schedule", lambda a: queued.append(("source", a)))
    yield queued
    visitor_check.reset()


# ── the paper page ───────────────────────────────────────────────────────────

async def test_an_unconfirmed_visitor_gets_the_same_page_but_no_reader_work(world):
    async with client() as c:
        plain = await c.get(f"/p/{PID}")
    async with client(confirmed=True) as c:
        reader = await c.get(f"/p/{PID}")
    assert plain.status_code == reader.status_code == 200
    assert "Retrieval-Augmented Generation" in plain.text
    # The page is the same either way: no cloaking (docs/AEO-PLAN.md).
    assert plain.text.count("Retrieval-Augmented Generation") == reader.text.count("Retrieval-Augmented Generation")
    # Only the confirmed reader queued arXiv work and got a history row.
    assert world == [("abstract", PID), ("source", PID)]
    assert await rows("SELECT user_id, event_type FROM interactions") == [("reader-1", "view")]


async def test_a_ranked_click_is_still_logged_before_confirmation(world):
    async with client() as c:
        await c.get(f"/p/{PID}?qid=q1&pos=2&sf=search")
    assert await rows("SELECT event_type, query_id FROM interactions") == [("click", "q1")]
    assert world == []


# ── the beacon ───────────────────────────────────────────────────────────────

async def _beacon(c, path=f"/p/{PID}", wd=0):
    body = json.dumps({"k": "view", "p": path, "r": "", "wd": wd})
    return await c.post("/api/v", content=body, headers={"content-type": "application/json"})


async def _settle():
    import asyncio
    from app.routers import events
    for _ in range(50):
        if not events._pending:
            return
        await asyncio.sleep(0.01)


async def test_the_first_beacon_confirms_and_catches_up_the_paper_page(world):
    async with client() as c:
        await c.get(f"/p/{PID}")
        r = await _beacon(c)
        await _settle()
    assert r.status_code == 204
    assert f"{visitor_check.COOKIE}=1" in r.headers.get("set-cookie", "")
    assert world == [("abstract", PID), ("source", PID)]
    assert await rows("SELECT user_id, paper_id, event_type FROM interactions") == [("reader-1", PID, "view")]


async def test_a_confirmed_browser_is_not_caught_up_twice(world):
    async with client(confirmed=True) as c:
        await c.get(f"/p/{PID}")
        r = await _beacon(c)
        await _settle()
    assert "set-cookie" not in r.headers
    assert world == [("abstract", PID), ("source", PID)]
    assert len(await rows("SELECT * FROM interactions")) == 1


async def test_the_catch_up_does_not_add_a_view_to_a_logged_click(world):
    async with client() as c:
        await c.get(f"/p/{PID}?qid=q1&pos=0&sf=search")
        await _beacon(c)
        await _settle()
    assert await rows("SELECT event_type FROM interactions") == [("click",)]


async def test_an_automated_browser_or_another_page_is_not_caught_up(world):
    async with client() as c:
        r = await _beacon(c, wd=1)                             # navigator.webdriver
        await _beacon(c, path="/trending")
        await _beacon(c, path="/p/not-an-id")
        await _settle()
    assert "set-cookie" not in r.headers
    assert world == [] and await rows("SELECT * FROM interactions") == []


# ── reader rows wait for the script ──────────────────────────────────────────

def _req(confirmed: bool, user="silent"):
    cookies = {config.COOKIE_NAME: user, **({visitor_check.COOKIE: "1"} if confirmed else {})}
    return SimpleNamespace(method="GET", url=SimpleNamespace(path=f"/p/{PID}"), cookies=cookies,
                           query_params={}, client=None,
                           headers={"user-agent": BROWSER, "x-forwarded-for": "198.51.100.4"})


async def test_an_unconfirmed_reader_row_is_held_then_dropped(monkeypatch):
    monkeypatch.setattr(ops_digest, "_counts", {})
    analytics.observe(_req(False), 200, "text/html")
    await analytics.flush_readers()
    assert await rows("SELECT * FROM reader_days") == []          # held, not written
    assert len(analytics._readers) == 1
    monkeypatch.setattr(analytics, "HOLD_S", -1)                  # time is up
    await analytics.flush_readers()
    assert analytics._readers == {} and await rows("SELECT * FROM reader_days") == []
    day = analytics._today()
    assert ops_digest._counts[(day, "unconfirmed:browsers")] == 1
    assert ops_digest._counts[(day, "unconfirmed:pages")] == 1
    assert ops_digest._counts[(day, "unconfirmed:opens")] == 1


async def test_a_held_row_is_written_once_the_beacon_arrives():
    analytics.observe(_req(False, "person"), 200, "text/html")
    analytics.record_beacon("person", False, {"k": "view", "p": f"/p/{PID}", "r": ""}, "test")
    await analytics.flush_readers()
    assert await rows("SELECT user_id, pages, opens, human FROM reader_days") == [("person", 1, 1, 1)]


async def test_a_confirmed_reader_row_is_written_at_once():
    analytics.observe(_req(True, "known"), 200, "text/html")
    await analytics.flush_readers()
    assert await rows("SELECT user_id, pages FROM reader_days") == [("known", 1)]


# ── who never runs the script ────────────────────────────────────────────────

@pytest.mark.parametrize("address, want", [
    ("203.0.113.77", "203.0.113.0/24"), ("2001:db8:abcd:12::1", "2001:db8:abcd::/48"),
    ("not an ip", "unknown"), (None, "unknown"), ("", "unknown")])
def test_network_is_cut_to_a_prefix(address, want):
    assert visitor_check.network(address) == want


async def test_the_report_names_groups_that_never_run_the_script(world):
    async with client(ip="192.0.2.10") as c:
        for i in range(25):
            await c.get(f"/p/2005.{11401 + i:05d}")
    async with client(cookie="person", ip="198.51.100.9") as c:
        for i in range(25):
            await c.get(f"/p/{PID}")
            await _beacon(c)
    await _settle()
    rep = visitor_check.report()
    assert rep["pages"] == 50 and rep["beacons"] == 25
    assert [r["key"] for r in rep["net"]["silent"]] == ["192.0.2.0/24"]
    assert rep["ua"]["silent"] == []                     # same browser name, half of it reported in


def test_the_tallies_stay_bounded(monkeypatch):
    monkeypatch.setattr(visitor_check, "MAX_GROUPS", 4)
    for i in range(10):
        visitor_check.note_page(SimpleNamespace(headers={"user-agent": f"ua-{i}", "x-forwarded-for": f"10.0.{i}.1"},
                                                client=None))
    assert len(visitor_check._groups) <= 4


# ── searches and the nightly check ───────────────────────────────────────────

async def test_searches_record_whether_the_browser_ran_the_script():
    await analytics.log_search("lora fine-tuning", "q1", 10, "hybrid", None, 500, False, js=False)
    await analytics.log_search("drone navigation", "q2", 10, "hybrid", None, 500, False, js=True)
    rep = await analytics.searches_report()
    assert [t["query"] for t in rep["top"]] == ["drone navigation"]
    assert rep["totals"]["searches"] == 1
    every = await analytics.searches_report(include_unconfirmed=True)
    assert every["totals"]["searches"] == 2


async def test_the_old_nightly_check_rows_become_the_owners(monkeypatch):
    from app import turso_sync
    monkeypatch.setattr(turso_sync, "enabled", lambda: False)
    nightly = json.load(open("scripts/search_check_queries.json"))[0]["query"]
    ins = "INSERT INTO search_log (query, query_id, owner, created_at) VALUES (?, ?, 0, ?)"
    async with aiosqlite.connect(config.DB_PATH) as conn:
        await conn.executemany(ins, [(nightly, "a", "2026-11-20 03:41:00"),        # the check, unmarked
                                     ("jepa", "b", "2026-11-20 05:00:00"),         # a person, same days
                                     (nightly, "c", "2026-12-01 03:41:00")])       # after: left alone
        await conn.commit()
    assert await analytics.relabel_nightly_check() == 1
    assert await rows("SELECT query_id, owner FROM search_log ORDER BY query_id") == [("a", 1), ("b", 0), ("c", 0)]
    assert await analytics.relabel_nightly_check() == 0                          # a no-op once done
