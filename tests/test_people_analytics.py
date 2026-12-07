"""
People, not browsers (2026-11-30). /admin/readers counted 45 "readers" in 30
days of which 18 were the owner's test browsers and one the nightly search
check. A reader-day now counts as a person only when the page's beacon
(POST /api/v) came from a browser that did not declare itself automated;
the first beacon of the day records where they came from (a group, never an
address) and the page type they landed on.
"""
import asyncio

import aiosqlite
import pytest
from fastapi.testclient import TestClient

from app import analytics

HOST = "siddhm11-researchit.hf.space"
UA = {"user-agent": "Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/131 Safari/537.36"}


@pytest.mark.parametrize("ref,utm,want", [
    ("https://www.google.com/", None, "search:google"), ("https://www.google.co.in/", None, "search:google"),
    ("https://www.bing.com/search?q=x", None, "search:bing"), ("https://gemini.google.com/app", None, "ai:gemini"),
    ("https://chatgpt.com/", None, "ai:chatgpt"), ("https://t.co/abc", None, "social:x"),
    ("https://news.ycombinator.com/item?id=1", None, "social:hackernews"),
    ("https://huggingface.co/papers", None, "ref:huggingface"), ("https://example.org/a", None, "other"),
    (f"https://{HOST}/trending", None, "internal"), ("", None, "direct"), (None, None, "direct"),
    ("", "chatgpt.com", "ai:chatgpt"), ("", "newsletter", "other"),
])
def test_traffic_source_groups(ref, utm, want):
    assert analytics.traffic_source(ref, utm, HOST) == want


@pytest.fixture
def db(tmp_path, monkeypatch):
    import app.config as cfg
    import app.db as db_mod
    path = str(tmp_path / "t.db")
    monkeypatch.setattr(cfg, "DB_PATH", path)
    monkeypatch.setattr(db_mod, "DB_PATH", path)
    analytics._readers.clear()
    asyncio.run(db_mod.init_db())
    return path


def _row(path, user):
    async def go():
        async with aiosqlite.connect(path) as conn:
            return await (await conn.execute(
                "SELECT human, automated, active_s, source, landing, owner FROM reader_days WHERE user_id = ?",
                (user,))).fetchone()
    return asyncio.run(go())


def test_beacons_count_a_person_and_keep_the_first_source(db):
    analytics.record_beacon("u1", False, {"k": "view", "p": "/p/1706.03762", "r": "https://www.google.com/"}, HOST)
    analytics.record_beacon("u1", False, {"k": "view", "p": "/trending", "r": f"https://{HOST}/"}, HOST)
    analytics.record_beacon("u1", False, {"k": "leave", "s": 42}, HOST)
    analytics.record_beacon("u1", False, {"k": "leave", "s": 99999}, HOST)          # capped
    asyncio.run(analytics.flush_readers())
    # A later flush must not overwrite the day's first source.
    analytics.record_beacon("u1", False, {"k": "view", "p": "/", "r": "https://t.co/x"}, HOST)
    asyncio.run(analytics.flush_readers())
    assert _row(db, "u1") == (3, 0, 42 + analytics.ACTIVE_CAP_S, "search:google", "paper", 0)


def test_an_automated_browser_is_never_a_person(db):
    analytics.record_beacon("bot1", False, {"k": "view", "p": "/", "r": "", "wd": 1}, HOST)
    asyncio.run(analytics.flush_readers())
    human, automated, *_ = _row(db, "bot1")
    assert human == 0 and automated == 1


def test_people_report_counts_people_and_reconciles(db):
    for uid, data in [("person", {"k": "view", "p": "/", "r": "https://www.bing.com/"}),
                      ("tester", {"k": "view", "p": "/", "r": "", "wd": 1})]:
        analytics.record_beacon(uid, False, data, HOST)
    analytics.record_beacon("person", False, {"k": "leave", "s": 45}, HOST)
    # A browser that never reported in: held in memory, never written (it is
    # dropped after analytics.HOLD_S; app/visitor_check.py), so not in recon.
    analytics.count_reader("silent", "pages")
    analytics.record_beacon("me", True, {"k": "view", "p": "/", "r": ""}, HOST)   # the owner
    asyncio.run(analytics.flush_readers())
    rep = asyncio.run(analytics.people_report())
    assert rep["windows"] == {"today": 1, "week": 1, "month": 1}
    assert rep["totals"]["people"] == 1 and rep["totals"]["engaged"] == 1
    assert rep["sources"] == [{"source": "search:bing", "people": 1, "engaged": 1}]
    assert rep["landings"] == [{"page": "home", "people": 1}]
    assert rep["recon"] == {"browsers": 3, "owner": 1, "automated": 1, "people": 1, "unverified": 0,
                            "bot_fetches": 0, "synthetic": 0}
    assert rep["days"][-1]["people"] == 1 and rep["days"][-1]["new"] == 1
    assert asyncio.run(analytics.people_report(include_owner=True))["windows"]["today"] == 2


# ── the endpoint and the page script ────────────────────────────────────────
@pytest.fixture
def client(db):
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_the_beacon_endpoint(client, db):
    from app.config import COOKIE_NAME
    body = '{"k": "view", "p": "/", "r": "https://news.ycombinator.com/"}'
    client.cookies.set(COOKIE_NAME, "reader-a")
    assert client.post("/api/v", content=body, headers=UA).status_code == 204
    # Crawlers, our own scripts, no cookie and junk are ignored, still 204.
    assert client.post("/api/v", content=body, headers={"user-agent": "Googlebot/2.1"}).status_code == 204
    assert client.post("/api/v", content=body, headers={"user-agent": "researchit-search-check/1"}).status_code == 204
    assert client.post("/api/v", content="not json", headers=UA).status_code == 204
    assert client.post("/api/v", content="x" * 5000, headers=UA).status_code == 204
    client.cookies.clear()
    assert client.post("/api/v", content=body, headers=UA).status_code == 204
    asyncio.run(analytics.flush_readers())
    assert _row(db, "reader-a")[:4] == (1, 0, 0, "social:hackernews")


def test_our_search_check_is_not_a_reader(client, db):
    from app.config import COOKIE_NAME
    client.cookies.set(COOKIE_NAME, "checker")
    client.get("/trending", headers={"user-agent": "researchit-search-check/1"})
    asyncio.run(analytics.flush_readers())
    assert _row(db, "checker") is None


def test_every_page_loads_the_beacon_script():
    js = open("app/static/app.js").read()
    assert "navigator.webdriver" in js and "'/api/v'" in js and "sendBeacon" in js
    assert 'src="/static/app.js' in open("app/templates/base.html").read()


def test_the_new_columns_replicate():
    from app import turso_sync
    cols = turso_sync.TABLES["reader_days"]["cols"]
    assert {"human", "automated", "active_s", "source", "landing"} <= set(cols)
    remote = {(t, c) for t, c, _ in turso_sync.REMOTE_COLUMNS}
    assert ("reader_days", "human") in remote and ("reader_days", "landing") in remote


def test_left_out_rows_add_up_with_rows_restored_from_turso(db):
    """Rows restored from Turso before the people columns existed hold NULL
    there; they are browsers that never reported in, and every browser sits in
    exactly one row of the left-out table (live 2026-11-30 it said 53 browsers,
    10 yours, 0 of everything else)."""
    async def seed():
        async with aiosqlite.connect(db) as conn:
            await conn.execute("INSERT INTO reader_days (day, user_id, owner, pages, human, automated) "
                               "VALUES (date('now'), 'old', 0, 3, NULL, NULL)")
            await conn.commit()
    asyncio.run(seed())
    analytics.record_beacon("both", True, {"k": "view", "p": "/", "r": ""}, HOST)     # yours ...
    asyncio.run(analytics.flush_readers())
    async def yesterday():                                                          # ... and once without the cookie
        async with aiosqlite.connect(db) as conn:
            await conn.execute("INSERT INTO reader_days (day, user_id, owner, pages, human, automated) "
                               "VALUES (date('now', '-1 day'), 'both', 0, 1, 1, 0)")
            await conn.commit()
    asyncio.run(yesterday())
    analytics.record_beacon("me", True, {"k": "view", "p": "/", "r": ""}, HOST)
    asyncio.run(analytics.flush_readers())
    r = asyncio.run(analytics.people_report())["recon"]
    assert r["browsers"] == 3 and r["unverified"] == 1 and r["owner"] == 1 and r["people"] == 1
    assert r["browsers"] == r["owner"] + r["automated"] + r["people"] + r["unverified"]


def test_a_visitor_from_before_counting_began_is_returning(db):
    """Someone who visited last week (no beacon then) and reports in today is a
    returning person who came back, not a new one."""
    async def seed():
        async with aiosqlite.connect(db) as conn:
            await conn.execute("INSERT INTO reader_days (day, user_id, owner, pages, human, automated) "
                               "VALUES (date('now', '-6 day'), 'regular', 0, 2, 0, 0)")
            await conn.commit()
    asyncio.run(seed())
    analytics.record_beacon("regular", False, {"k": "view", "p": "/", "r": ""}, HOST)
    analytics.record_beacon("fresh", False, {"k": "view", "p": "/", "r": ""}, HOST)
    asyncio.run(analytics.flush_readers())
    rep = asyncio.run(analytics.people_report())
    assert rep["totals"]["people"] == 2 and rep["totals"]["came_back"] == 1
    assert rep["days"][-1]["new"] == 1 and rep["days"][-1]["returning"] == 1
