"""
Figure read-ahead (app/figure_prewarm.py): the papers a reader is about to be
shown are read first, papers already read (or known to have no HTML) are not
queued, the warm-up's thumbnail fetches count against its daily budget, the
feed queues a pool's unserved ranks once per pool and never for a crawler, and
/day pages show every saved figure. No network: every read is faked.
"""
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app import arxiv_html, config, figure_prewarm, paper_source_svc
from app.paper_source_svc import Source

UA = {"user-agent": "Mozilla/5.0 (Macintosh) Chrome/131 Safari/537.36"}
BOT = {"user-agent": "Googlebot/2.1"}
NOW = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
LONG_AGO = "2000-01-01 00:00:00"


def ids(*ns):
    return [f"2609.{n:05d}" for n in ns]


@pytest.fixture
def queue(monkeypatch):
    monkeypatch.setattr(figure_prewarm, "_ahead", figure_prewarm.deque())
    monkeypatch.setattr(figure_prewarm, "_queue", figure_prewarm.deque())
    monkeypatch.setattr(figure_prewarm, "_queued", set())
    monkeypatch.setattr(figure_prewarm, "_day", {"date": "", "read": 0, "shown_done": 0, "thumbs": 0})
    monkeypatch.setattr(figure_prewarm, "_wake", None)
    monkeypatch.setenv("FIGURE_PREWARM", "on")
    return figure_prewarm


def order(q):
    """The order the drain reads them in: the front lane, then the back."""
    return list(q._ahead) + list(q._queue)


# ── the front lane ───────────────────────────────────────────────────────────

def test_ahead_goes_before_papers_already_queued_and_keeps_its_order(queue):
    queue.enqueue(ids(1, 2))
    assert queue.enqueue_ahead(ids(3, 4, 3, 5)) == 3
    assert order(queue) == ids(3, 4, 5, 1, 2)
    assert queue._queued == set(ids(1, 2, 3, 4, 5))


def test_ahead_moves_a_queued_paper_forward_without_duplicating_it(queue):
    queue.enqueue(ids(1, 2, 3))
    queue.enqueue_ahead(ids(9))
    queue.enqueue_ahead(ids(3, 9))
    assert order(queue) == ids(3, 9, 1, 2)
    queue.enqueue(ids(3, 9))                       # already queued: no second copy
    assert order(queue) == ids(3, 9, 1, 2)


def test_ahead_skips_bad_ids_and_does_nothing_with_the_switch_off(queue, monkeypatch):
    assert queue.enqueue_ahead(["../etc", "", "2609.00001"]) == 1
    monkeypatch.setenv("FIGURE_PREWARM", "off")
    assert queue.enqueue_ahead(ids(2)) == 0
    assert order(queue) == ids(1)


def test_queue_max_drops_papers_already_shown_before_papers_about_to_be(queue, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE_MAX", 4)
    monkeypatch.setattr(queue, "AHEAD_MAX", 3)
    queue.enqueue(ids(1, 2, 3))
    queue.enqueue_ahead(ids(10, 11))
    assert order(queue) == ids(10, 11, 2, 3)       # oldest shown paper dropped
    queue.enqueue_ahead(ids(12, 13))
    # The front lane keeps AHEAD_MAX, dropping its oldest; the back fills the rest.
    assert order(queue) == ids(12, 13, 10, 3)
    queue.enqueue(ids(4))                          # the back lane always has room
    assert order(queue) == ids(12, 13, 10, 4)
    assert queue._queued == set(order(queue))
    assert queue.status()["queued"] == 4 and queue.status()["queued_ahead"] == 3


async def test_the_drain_reads_the_front_lane_first(queue, monkeypatch, tmp_path):
    import asyncio
    read = []

    async def fake_warm(arxiv_id):
        read.append(arxiv_id)
        return "done"

    monkeypatch.setattr(queue, "warm", fake_warm)
    monkeypatch.setattr(queue, "_loop", lambda: asyncio.sleep(3600))
    monkeypatch.setattr(queue, "LOCK_PATH", tmp_path / "prewarm.lock")
    queue.enqueue(ids(1, 2))
    queue.enqueue_ahead(ids(7, 8))
    await queue.start()
    try:
        for _ in range(200):
            if len(read) == 4:
                break
            await asyncio.sleep(0.01)
    finally:
        await queue.stop()
    assert read == ids(7, 8, 1, 2)


# ── skipping papers already read or known to have no HTML ────────────────────

@pytest.fixture
def saved(monkeypatch):
    rows = {
        "2609.00001": Source("2609.00001", "ok", parser_version=arxiv_html.PARSER_VERSION, fetched_at=NOW),
        "2609.00002": Source("2609.00002", "no_html", fetched_at=NOW),            # inside the retry window
        "2609.00003": Source("2609.00003", "no_html", fetched_at=LONG_AGO),       # due for a retry
        "2609.00004": Source("2609.00004", "pending", fetched_at=NOW),            # only a code link
        "2609.00005": Source("2609.00005", "ok", parser_version=0, fetched_at=NOW),  # older parser
    }

    async def fake_get_many(arxiv_ids):
        return {a: rows[a] for a in arxiv_ids if a in rows}

    monkeypatch.setattr(paper_source_svc, "get_many", fake_get_many)
    return rows


async def test_unread_leaves_out_papers_read_or_known_to_have_no_html(saved):
    got = await figure_prewarm.unread(ids(1, 2, 3, 4, 5, 6))
    assert got == ids(3, 4, 5, 6)


async def test_queue_ahead_and_queue_shown_skip_what_needs_no_request(queue, saved):
    assert await queue.queue_ahead(ids(1, 2, 3, 6)) == 2
    assert await queue.queue_shown(ids(1, 2, 4)) == 1
    assert order(queue) == ids(3, 6, 4)


async def test_a_failed_check_queues_everything(queue, monkeypatch):
    async def broken(arxiv_ids):
        raise OSError("disk")

    monkeypatch.setattr(paper_source_svc, "get_many", broken)
    assert await queue.queue_ahead(ids(1, 2)) == 2


# ── thumbnails count against the daily budget ────────────────────────────────

@pytest.fixture
def figure_source(monkeypatch, tmp_path):
    """A read paper with one showable figure whose thumbnail is not made yet."""
    from app.routers import figures
    fetched = []

    async def fake_thumbnail(arxiv_id, n, h8, ext="webp", paced=False):
        fetched.append(arxiv_id)
        return None, b"img"

    async def fake_pace(background=False):
        return True

    monkeypatch.setattr(figures, "figure_url", lambda source, n: f"/fig/{source.arxiv_id}/0-abcdef12.webp")
    monkeypatch.setattr(figures, "_cache_path", lambda aid, name: tmp_path / aid / name)
    monkeypatch.setattr(figures, "_failed_recently", lambda path: False)
    monkeypatch.setattr(figures, "thumbnail", fake_thumbnail)
    monkeypatch.setattr(paper_source_svc, "pace", fake_pace)
    source = SimpleNamespace(arxiv_id="2609.00001", figures=[{"src": "x.png"}])
    return source, fetched


async def test_a_thumbnail_fetch_spends_one_from_the_daily_budget(queue, figure_source, monkeypatch):
    source, fetched = figure_source
    monkeypatch.setattr(queue, "DAILY_MAX", 1)
    assert await queue._thumbnail(source) is True
    assert fetched == ["2609.00001"]
    st = queue.status()
    assert st["read_today"] == 1 and st["thumbnails_today"] == 1
    # Budget spent: the next thumbnail is not fetched.
    assert await queue._thumbnail(source) is False
    assert fetched == ["2609.00001"]


async def test_a_thumbnail_already_made_costs_nothing(queue, figure_source, tmp_path):
    source, fetched = figure_source
    made = tmp_path / "2609.00001" / "0-abcdef12.webp"
    made.parent.mkdir(parents=True)
    made.write_bytes(b"img")
    assert await queue._thumbnail(source) is True
    assert fetched == [] and queue.status()["read_today"] == 0


# ── the feed queues its pool's next ranks ────────────────────────────────────

def _feed_client(monkeypatch, ranked):
    from app.main import app
    from app.routers import recommendations as recs
    calls = {"ahead": [], "shown": []}

    async def fake_ahead(arxiv_ids):
        calls["ahead"].append(list(arxiv_ids))
        return len(arxiv_ids)

    async def fake_shown(arxiv_ids):
        calls["shown"].append(list(arxiv_ids))
        return len(arxiv_ids)

    async def fake_build_feed(user_id, state, query_id, **kw):
        return {"user_id": user_id, "query_id": query_id, "ranked": list(ranked), "explore": [],
                "tags": {}, "emitted": set(), "position": 0}

    async def fake_build_page(entry, seen_ids):
        page = [a for a in entry["ranked"] if a not in entry["emitted"]][:10]
        entry["emitted"].update(page)
        rest = any(a not in entry["emitted"] for a in entry["ranked"])
        return [{"arxiv_id": a, "title": "T", "abstract": "A."} for a in page], rest

    monkeypatch.setattr(figure_prewarm, "queue_ahead", fake_ahead)
    monkeypatch.setattr(figure_prewarm, "queue_shown", fake_shown)
    stack = [patch.object(recs, "_build_feed", side_effect=fake_build_feed),
             patch.object(recs, "_build_page", side_effect=fake_build_page)]
    return app, stack, calls


def test_the_feed_queues_the_unserved_ranks_once_per_pool(monkeypatch):
    ranked = ids(*range(1, 61))
    app, stack, calls = _feed_client(monkeypatch, ranked)
    with stack[0], stack[1], TestClient(app) as c:
        c.cookies.set(config.COOKIE_NAME, "reader-1")
        first = c.get("/api/recommendations", headers=UA)
        assert first.status_code == 200
        assert calls["ahead"] == [ranked[10:10 + figure_prewarm.READ_AHEAD]]
        assert calls["shown"] == [ranked[:10]]
        # A later page of the same pool queues what it showed, nothing ahead.
        from app.routers import recommendations as recs
        qid = next(q for q, e in reversed(recs._FEED_CACHE.items()) if e.get("user_id") == "reader-1")
        assert c.get(f"/api/recommendations?page=2&query_id={qid}", headers=UA).status_code == 200
        assert len(calls["ahead"]) == 1
        assert calls["shown"][-1] == ranked[10:20]


def test_the_feed_queues_nothing_for_a_crawler(monkeypatch):
    app, stack, calls = _feed_client(monkeypatch, ids(*range(1, 61)))
    with stack[0], stack[1], TestClient(app) as c:
        assert c.get("/api/recommendations", headers=BOT).status_code == 200
    assert calls == {"ahead": [], "shown": []}


def test_unserved_skips_what_was_served_or_seen():
    from app.routers.recommendations import _unserved
    entry = {"ranked": ids(1, 2, 3, 4, 5), "emitted": set(ids(1, 2))}
    assert _unserved(entry, set(ids(4)), 10) == ids(3, 5)
    assert _unserved(entry, set(), 1) == ids(3)
    assert _unserved({"ranked": ids(1)}, set(), 5) == ids(1)


# ── /day pages ───────────────────────────────────────────────────────────────

@pytest.fixture
def day_lists(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from app import trending_shelf, trending_topics
    today = datetime.now(timezone.utc).date()
    old, recent = (today - timedelta(days=30)).isoformat(), (today - timedelta(days=1)).isoformat()

    def paper(n, upvotes):
        return {"arxiv_id": f"2611.{n:05d}", "title": f"Paper {n}", "summary": "", "upvotes": upvotes,
                "github": "", "stars": 0}

    monkeypatch.setenv(trending_topics.SWITCH, "on")
    monkeypatch.setenv("FIGURES", "on")
    monkeypatch.setitem(trending_topics._state, "days", {
        old: [paper(i, 10 - i) for i in range(1, 6)],
        recent: [paper(i, 20 - i) for i in range(11, 13)]})
    monkeypatch.setitem(trending_shelf._state, "papers", {})
    monkeypatch.setitem(trending_shelf._state, "code", {})
    return old, recent


def _with_saved_figures(monkeypatch, have):
    """Every paper in `have` has a saved, showable figure; the rest have none."""
    from app import card_data

    async def fake_get_many(arxiv_ids):
        return {a: SimpleNamespace(arxiv_id=a) for a in arxiv_ids if a in have}

    monkeypatch.setattr(paper_source_svc, "get_many", fake_get_many)
    monkeypatch.setattr(card_data, "first_figure",
                        lambda p, src: {"url": f"/fig/{src.arxiv_id}/0-abcdef12.webp", "w": 10, "h": 10,
                                        "label": "", "caption": "", "credit": ""} if src else None)


def test_a_day_page_shows_every_saved_figure_and_queues_an_old_days_rest(day_lists, monkeypatch):
    from app.main import app
    old, _ = day_lists
    have = {"2611.00001", "2611.00004", "2611.00005"}       # ranks 1, 4 and 5
    _with_saved_figures(monkeypatch, have)
    shown = []

    async def fake_shown(arxiv_ids):
        shown.append(list(arxiv_ids))
        return len(arxiv_ids)

    monkeypatch.setattr(figure_prewarm, "queue_shown", fake_shown)
    with TestClient(app) as c:
        page = c.get(f"/day/{old}", headers=UA)
        assert page.status_code == 200
        for aid in have:                                     # past the top three too
            assert f"/fig/{aid}/0-abcdef12.webp" in page.text
        assert page.text.count('class="day-fig"') == 3
        assert shown == [["2611.00002", "2611.00003"]]
        c.get(f"/day/{old}", headers=BOT)
        assert len(shown) == 1                               # never for a crawler


def test_a_recent_day_is_left_to_the_shelf(day_lists, monkeypatch):
    from app.main import app
    _, recent = day_lists
    _with_saved_figures(monkeypatch, set())
    shown = []

    async def fake_shown(arxiv_ids):
        shown.append(list(arxiv_ids))
        return len(arxiv_ids)

    monkeypatch.setattr(figure_prewarm, "queue_shown", fake_shown)
    with TestClient(app) as c:
        assert c.get(f"/day/{recent}", headers=UA).status_code == 200
    assert shown == []


def test_older_than_shelf_boundary():
    from datetime import datetime, timedelta, timezone
    from app import trending_shelf
    from app.routers.daily import _older_than_shelf
    today = datetime.now(timezone.utc).date()
    assert not _older_than_shelf(today.isoformat())
    assert not _older_than_shelf((today - timedelta(days=trending_shelf.DAYS - 1)).isoformat())
    assert _older_than_shelf((today - timedelta(days=trending_shelf.DAYS)).isoformat())
