"""
The search page before a search, and its starters kept ready (doc 06, 2026-12-13).

/search without a query offers a field to start from, the week's papers and
reading lists. The week's papers are a ranked surface (§3.11): fields on every
link, one exposure row each, none for a crawler. The sixteen suggested searches
are run in the background once a day, through the same code as a reader's
search, so they open from memory.
"""
import re
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest

from app import (arxiv_svc, compute_pool, config, db, embed_svc, hybrid_search_svc, search_cache,
                 search_start, trending_shelf as ts, turso_svc)
from app.main import app
from app.routers import welcome

WEEK = [f"2612.{i:05d}" for i in range(7)]
GPTBOT = "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)"


def client(cookie: str | None = None, **headers):
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers)
    if cookie:
        c.cookies.set("arxiv_user_id", cookie, domain="test.local")
    return c


@pytest.fixture(autouse=True)
def world(monkeypatch):
    """A week of papers, and a search that answers without any network."""
    papers = {a: {"arxiv_id": a, "title": f"Paper {a}", "upvotes": 100 - i, "categories": ["cs.LG"],
                  "published_at": "2026-12-10T00:00:00+00:00", "listed_on": "2026-12-11"}
              for i, a in enumerate(WEEK)}
    monkeypatch.setattr(ts, "_state", {**ts._state, "code": {}, "vectors": {}, "papers": papers})

    async def meta(ids):
        return {a: {"arxiv_id": a, "title": "Found " + a, "abstract": "About it.", "authors": "[]",
                    "category": "cs.LG", "published": "2024-01-01"} for a in ids}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", meta)
    monkeypatch.setattr(arxiv_svc, "fetch_metadata_batch", AsyncMock(return_value={}))
    monkeypatch.setattr(arxiv_svc, "search", AsyncMock(return_value=[]))
    searched = AsyncMock(side_effect=lambda *a, **k: (["1706.03762"], {"retrieval_mode": "hybrid", "ce_top": .9}))
    monkeypatch.setattr(hybrid_search_svc, "search", searched)
    monkeypatch.setattr(search_start, "_attempted", {})
    monkeypatch.setattr(search_start, "_state", {**search_start._state, "runs": 0, "failed": 0})
    return searched


async def exposures() -> list:
    async with aiosqlite.connect(config.DB_PATH) as conn:
        return await (await conn.execute(
            "SELECT user_id, paper_id, position, policy_id, propensity FROM feed_exposures ORDER BY position")).fetchall()


# ── The page ─────────────────────────────────────────────────────────────────

async def test_an_empty_search_offers_places_to_start(world):
    async with client("reader-1") as c:
        r = await c.get("/search")
    page = r.text
    assert r.status_code == 200 and world.await_count == 0
    for _key, name, searches in search_start.FIELDS:
        assert f"<h3>{name}</h3>" in page
        for q in searches:
            assert f'href="/search?q={q.replace(" ", "%20")}"' in page
    assert page.count('class="cat-art"') == 8 and page.count("<path") > 20    # every drawing exists
    assert 'action="/search"' in page and 'id="search-results"' not in page
    assert 'href="/digest"' in page and 'href="/collections/rag-retrieval"' in page


async def test_the_weeks_papers_carry_their_ranking_fields_and_are_logged():
    async with client("reader-1") as c:
        page = (await c.get("/search")).text
    links = re.findall(r'class="ss-t" href="(/p/[^"]+)"', page)
    assert [re.match(r"/p/([\d.]+)", u).group(1) for u in links] == WEEK[:4]
    assert all(s in links[0] for s in ("sf=search_start", "pos=0", "prop=1.0", "pol=search_start_v1", "qid="))
    rows = await exposures()
    assert [r[1] for r in rows] == WEEK[:4] and [r[2] for r in rows] == [0, 1, 2, 3]
    assert {(r[0], r[3], r[4]) for r in rows} == {("reader-1", "search_start_v1", 1.0)}


async def test_a_paper_already_saved_or_passed_is_left_out():
    await db.log_interaction(user_id="reader-1", paper_id=WEEK[0], event_type="save", source="test")
    await db.log_interaction(user_id="reader-1", paper_id=WEEK[2], event_type="not_interested", source="test")
    async with client("reader-1") as c:
        page = (await c.get("/search")).text
    assert re.findall(r'class="ss-t" href="/p/([\d.]+)', page) == [WEEK[1], WEEK[3], WEEK[4], WEEK[5]]


async def test_a_first_visit_gets_the_id_its_exposures_are_logged_under():
    async with client() as c:
        r = await c.get("/search")
    uid = re.search(r"arxiv_user_id=([^;]+)", r.headers["set-cookie"]).group(1)
    assert {row[0] for row in await exposures()} == {uid}


async def test_a_crawler_gets_the_page_and_leaves_no_trace(world):
    async with client(**{"user-agent": GPTBOT}) as c:
        r = await c.get("/search")
    assert r.status_code == 200 and "Start from a field" in r.text and WEEK[0] in r.text
    assert "set-cookie" not in r.headers and await exposures() == [] and world.await_count == 0


async def test_the_page_stands_without_papers_or_lists(monkeypatch):
    from app import collections_svc
    monkeypatch.setattr(ts, "_state", {**ts._state, "papers": {}})
    monkeypatch.setattr(collections_svc, "load_all", lambda: [])
    async with client("reader-1") as c:
        r = await c.get("/search")
    assert r.status_code == 200 and "Start from a field" in r.text
    assert "This week" not in r.text and "ss-lists-h" not in r.text


async def test_an_empty_box_on_a_results_page_opens_the_start_page(world):
    async with client("reader-1") as c:
        r = await c.get("/search", params={"q": "  "}, headers={"HX-Request": "true"})
        # htmx restoring the page from history wants the whole page, not a redirect.
        back = await c.get("/search", headers={"HX-Request": "true", "HX-History-Restore-Request": "true"})
    assert r.headers["HX-Redirect"] == "/search" and world.await_count == 0
    assert "Start from a field" in back.text


def test_the_front_pages_examples_are_kept_ready_too():
    assert set(welcome.EXAMPLES) <= set(search_start.STARTERS)
    assert len(set(search_start.STARTERS)) == 16


# ── Starters kept ready ──────────────────────────────────────────────────────

@pytest.fixture
def clock(monkeypatch):
    t = {"now": 100_000.0}
    monkeypatch.setattr(search_cache, "_now", lambda: t["now"])
    monkeypatch.setattr(search_start, "_now", lambda: t["now"])
    return t


@pytest.fixture
def quiet(monkeypatch):
    """Models loaded and nobody searching."""
    idle = {"s": 60.0}
    monkeypatch.setattr(embed_svc, "_model", object())
    monkeypatch.setattr(compute_pool, "idle_s", lambda: idle["s"])
    return idle


async def test_each_starter_runs_once_and_then_opens_from_memory(world, clock, quiet):
    ran = [await search_start.run_next() for _ in range(20)]
    assert ran == list(search_start.STARTERS) + [None] * 4
    assert search_start.status()["ready"] == 16 and world.await_count == 16
    clock["now"] += 20 * 3600
    async with client("reader-1") as c:
        r = await c.get("/search", params={"q": "LoRA fine-tuning"})
    assert "Found 1706.03762" in r.text and world.await_count == 16


async def test_starters_are_renewed_before_they_run_out(world, clock, quiet):
    while await search_start.run_next():
        pass
    clock["now"] += search_start.KEEP_S - search_start.REFRESH_BELOW_S - 1
    assert search_start.due() is None
    clock["now"] += 2
    assert search_start.due() == search_start.STARTERS[0]
    assert search_start.status()["ready"] == 16         # the old answer serves until the new one is in


async def test_readers_come_first(world, clock, quiet):
    quiet["s"] = 3.0
    assert await search_start.run_next() is None and world.await_count == 0


async def test_nothing_runs_until_the_models_are_loaded(world, clock, quiet, monkeypatch):
    monkeypatch.setattr(embed_svc, "_model", None)
    assert await search_start.run_next() is None and world.await_count == 0


async def test_a_search_missing_an_arm_is_not_kept_for_a_day(world, clock, quiet):
    first = search_start.STARTERS[0]
    world.side_effect = lambda *a, **k: (["1706.03762"], {"retrieval_mode": "semantic"})
    assert await search_start.run_next() == first
    assert search_cache.remaining(first) == 0 and search_start.status()["failed"] == 1
    assert search_start.due() == search_start.STARTERS[1]       # on to the next, not round again
    clock["now"] += search_start.RETRY_S
    assert search_start.due() == first


async def test_our_own_runs_are_not_timed_as_readers_searches(world, clock, quiet):
    """16 runs a day would otherwise be most of the speed numbers on /healthz/runtime."""
    first = search_start.STARTERS[0]
    await search_start.run_next()
    assert world.await_args.kwargs["kind"] == "starter"
    search_cache.clear()
    async with client("reader-1") as c:
        await c.get("/search", params={"q": first}, headers={"HX-Request": "true"})
    assert world.await_count == 2 and world.await_args.kwargs["kind"] == "reader"


async def test_the_switch_turns_the_loop_off(monkeypatch):
    monkeypatch.setenv("SEARCH_STARTERS_WARM", "0")
    await search_start.start()
    assert search_start._task is None
    monkeypatch.setenv("SEARCH_STARTERS_WARM", "1")
    await search_start.start()
    assert search_start._task is not None
    await search_start.stop()
    assert search_start._task is None and search_start.status()["loop"] == "off"


def test_running_a_starter_again_the_next_day_is_a_new_search(clock):
    entry = search_cache.put("q", [{"arxiv_id": "1"}], {"retrieval_mode": "hybrid"}, ttl=86_400)
    search_cache.remember("u", "q", entry, "qid-1")
    clock["now"] += config.SEARCH_CACHE_TTL_S - 1
    assert search_cache.repeat_query_id("u", "q", entry) == "qid-1"
    search_cache.remember("u", "q", entry, "qid-1")     # coming back doesn't stretch it
    clock["now"] += 2
    assert search_cache.get("q") is not None and search_cache.repeat_query_id("u", "q", entry) is None


def test_starters_are_not_the_entries_a_busy_day_drops(clock):
    search_cache.put("starter", [{"arxiv_id": "1"}], {"retrieval_mode": "hybrid"}, ttl=86_400)
    for i in range(search_cache.MAX_ENTRIES + 50):
        search_cache.put(f"q{i}", [{"arxiv_id": "1"}], {"retrieval_mode": "hybrid"})
        assert search_cache.remaining("starter") > 0
