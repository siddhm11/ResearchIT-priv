"""
Search never spends a model call on anything but a person's search (doc 06,
2026-12-05; CLAUDE.md §3.11).

  - A crawler or script on /search gets a search a person already ran, from
    memory, or the page shell: no retrieval, no cookie, no reader state, no
    search_log row, no overview.
  - /api/search/summary writes a new overview only for a search this server
    just ran and showed; a cached overview is still served.
  - /api/onboarding/seed-search answers bots with nothing.
  - A person's search is unchanged: results, cookie, log row and overview.
"""
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest

from app import config, db, groq_svc, hybrid_search_svc, search_cache, turso_svc
from app import arxiv_svc
from app.main import app

GPTBOT = "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)"
SCRIPT = "python-requests/2.32.3"
SAFARI = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 "
          "(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1")
IDS = ["1706.03762", "1810.04805"]
Q = "transformer attention"


def client(ua):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                             headers={"user-agent": ua}, follow_redirects=False)


@pytest.fixture(autouse=True)
async def world(monkeypatch):
    await db.init_db()
    search_cache.clear()
    meta = {a: {"arxiv_id": a, "title": f"Paper {a}", "abstract": "An abstract.", "authors": "[]",
                "category": "cs.CL", "published": "2018-01-01", "year": 2018} for a in IDS}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", AsyncMock(return_value=meta))
    monkeypatch.setattr(arxiv_svc, "fetch_metadata_batch", AsyncMock(return_value={}))
    monkeypatch.setattr(arxiv_svc, "search", AsyncMock(return_value=[]))
    searched = AsyncMock(return_value=(list(IDS), {"retrieval_mode": "hybrid", "ce_top": 0.9}))
    monkeypatch.setattr(hybrid_search_svc, "search", searched)
    written = AsyncMock(return_value="<p>Both papers are about attention.</p>")
    monkeypatch.setattr(groq_svc, "generate_search_summary", written)
    yield searched, written
    search_cache.clear()


async def logged():
    async with aiosqlite.connect(config.DB_PATH) as conn:
        return (await (await conn.execute("SELECT COUNT(*) FROM search_log")).fetchone())[0]


def summary_url(ids=IDS, q=Q):
    return f"/api/search/summary?q={q.replace(' ', '+')}&ids={','.join(ids)}"


async def test_a_persons_search_is_unchanged(world):
    searched, written = world
    async with client(SAFARI) as c:
        r = await c.get("/search", params={"q": Q}, headers={"HX-Request": "true"})
        assert r.status_code == 200 and "Paper 1706.03762" in r.text
        assert "set-cookie" in r.headers and 'id="ai-summary-container"' in r.text
        s = await c.get(summary_url())
    assert searched.await_count == 1 and await logged() == 1
    assert "Both papers are about attention." in s.text and written.await_count == 1


@pytest.mark.parametrize("ua", [GPTBOT, SCRIPT])
async def test_a_bot_never_starts_a_search(world, ua):
    searched, written = world
    async with client(ua) as c:
        page = await c.get("/search", params={"q": Q})
        part = await c.get("/search", params={"q": Q}, headers={"HX-Request": "true"})
    assert page.status_code == 200 and "set-cookie" not in page.headers
    assert part.status_code == 200 and part.text == "" and "set-cookie" not in part.headers
    assert searched.await_count == 0 and await logged() == 0


async def test_a_bot_sees_a_search_a_person_ran_but_no_overview_and_leaves_no_trace(world):
    searched, written = world
    async with client(SAFARI) as c:
        await c.get("/search", params={"q": Q}, headers={"HX-Request": "true"})
    async with client(GPTBOT) as c:
        r = await c.get("/search", params={"q": Q}, headers={"HX-Request": "true"})
        s = await c.get(summary_url())
    assert "Paper 1706.03762" in r.text and "set-cookie" not in r.headers
    assert 'id="ai-summary-container"' not in r.text and "qid=" not in r.text
    assert s.text == "" and written.await_count == 0
    assert searched.await_count == 1 and await logged() == 1          # only the person's search


async def test_an_overview_is_written_only_for_a_search_that_ran_here(world):
    searched, written = world
    async with client(SAFARI) as c:
        cold = await c.get(summary_url())                              # nobody searched this
        await c.get("/search", params={"q": Q}, headers={"HX-Request": "true"})
        other = await c.get(summary_url(ids=["2005.11401"]))           # ids it did not show
        shown = await c.get(summary_url())
    assert cold.text == "" and other.text == ""
    assert "Both papers are about attention." in shown.text and written.await_count == 1


async def test_a_saved_overview_is_still_served_without_the_search_in_memory(world):
    from app import analytics
    searched, written = world
    await analytics.save_overview(Q, IDS, "<p>Kept from before.</p>")
    async with client(SAFARI) as c:
        r = await c.get(summary_url())
    assert "Kept from before." in r.text and written.await_count == 0


async def test_onboarding_search_answers_bots_with_nothing(world):
    searched, written = world
    async with client(SCRIPT) as c:
        r = await c.get("/api/onboarding/seed-search", params={"q": "graph neural networks"})
    assert r.status_code == 200 and r.text == "" and "set-cookie" not in r.headers
    assert searched.await_count == 0
