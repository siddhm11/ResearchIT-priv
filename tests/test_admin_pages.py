"""
The owner's readers, searches and AI history pages (app/routers/admin.py over
app/analytics.py). Owner only; the owner's own use is left out unless ?me=1;
model-written text is shown as text.
"""
import asyncio

import aiosqlite
import pytest
from fastapi.testclient import TestClient

from app import config

TOKEN = "?preview=owner-token"


@pytest.fixture(autouse=True)
def owner(monkeypatch):
    monkeypatch.setattr(config, "PREVIEW_TOKEN", "owner-token")


def run(*statements):
    async def go():
        async with aiosqlite.connect(config.DB_PATH) as conn:
            for sql, args in statements:
                await conn.execute(sql, args)
            await conn.commit()
    asyncio.run(go())


def get(path):
    from app.main import app
    with TestClient(app) as c:
        return c.get(path)


@pytest.mark.parametrize("path", ["/admin/readers", "/admin/searches", "/admin/ai/history"])
def test_every_page_is_owner_only(path):
    assert get(path).status_code == 404
    page = get(path + TOKEN)
    assert page.status_code == 200 and 'content="noindex"' in page.text and 'aria-current="page"' in page.text


# ── readers ──────────────────────────────────────────────────────────────────

def seed_readers():
    rd = "INSERT INTO reader_days (day, user_id, owner, pages, searches, opens, saves, asks) VALUES (date('now', ?), ?, ?, ?, ?, ?, ?, ?)"
    ix = "INSERT INTO interactions (user_id, paper_id, event_type, source, timestamp) VALUES (?, '2609.00001', ?, ?, ?)"
    run((rd, ("-0 day", "alice", 0, 3, 2, 1, 1, 1)),
        (rd, ("-3 day", "alice", 0, 1, 1, 0, 0, 0)),
        (rd, ("-0 day", "bob", 0, 1, 0, 0, 0, 0)),
        (rd, ("-0 day", "me", 1, 9, 9, 9, 9, 9)),
        (ix, ("alice", "save", "search", "2026-08-10 10:00:00")),
        (ix, ("carol", "save", "search", "2026-08-11 10:00:00")),
        (ix, ("me", "save", "recommendation", "2026-08-12 10:00:00")))


def test_readers_page_counts_readers_and_leaves_the_owner_out():
    seed_readers()
    html = get("/admin/readers" + TOKEN).text
    assert "Your own use is left out." in html
    assert '<span class="ai-kpi-label">Readers today</span><span class="ai-kpi-value">2</span>' in html
    assert "1 of 2 readers (50%)" in html                       # alice searched; bob didn't
    assert '<span class="ai-kpi-label">Came back another day (30 days)</span><span class="ai-kpi-value">50%</span>' in html
    assert "Aug 2026" in html and "recommendation" not in html  # the owner's save from the feed is left out
    with_me = get("/admin/readers?me=1&preview=owner-token").text
    assert '<span class="ai-kpi-label">Readers today</span><span class="ai-kpi-value">3</span>' in with_me
    assert "recommendation" in with_me


# ── searches ─────────────────────────────────────────────────────────────────

def seed_searches():
    s = ("INSERT INTO search_log (query, query_id, n_results, mode, rewritten, latency_ms, owner, js) "
         "VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
    ix = "INSERT INTO interactions (user_id, paper_id, event_type, source, query_id) VALUES ('r', '2609.00001', ?, 'search', ?)"
    run((s, ("drone navigation", "q1", 10, "hybrid", "UAV vision-language navigation", 900, 0, 1)),
        (s, ("Drone navigation", "q2", 10, "hybrid", None, 800, 0, 1)),
        (s, ("xqzzv", "q3", 0, "keyword", None, 300, 0, 1)),
        (s, ("owner test", "q4", 5, "hybrid", None, 100, 1, 1)),
        # A browser that never ran the page's script (app/visitor_check.py).
        (s, ("lora fine-tuning", "q5", 10, "hybrid", None, 700, 0, 0)),
        (ix, ("save", "q1")), (ix, ("click", "q2")),
        ("INSERT INTO search_overviews (cache_key, query, overview) VALUES ('k', 'drone navigation', ?)",
         ("<strong>Drones</strong> navigate <script>alert(1)</script>",)))


def test_searches_page_shows_volume_queries_and_what_came_of_them():
    seed_searches()
    html = get("/admin/searches" + TOKEN).text
    assert '<span class="ai-kpi-label">Searches</span><span class="ai-kpi-value">3</span>' in html
    assert '<span class="ai-kpi-label">Found nothing</span><span class="ai-kpi-value">33%</span>' in html
    assert '<span class="ai-kpi-label">Led to a save</span><span class="ai-kpi-value">33%</span>' in html
    assert "drone navigation" in html and "UAV vision-language navigation" in html and "xqzzv" in html
    assert "owner test" not in html                                     # the owner's search is left out
    assert "<script>alert(1)</script>" not in html and "<strong>Drones" not in html   # model text as text
    assert "Drones navigate" in html
    assert "lora fine-tuning" not in html and "Show every search" in html   # a crawler is not someone searching
    every = get("/admin/searches?all=1&preview=owner-token").text
    assert '<span class="ai-kpi-label">Searches</span><span class="ai-kpi-value">4</span>' in every
    assert "lora fine-tuning" in every



def test_searches_page_shows_speed_after_a_quiet_spell():
    s = ("INSERT INTO search_log (query, query_id, n_results, mode, latency_ms, owner, encode_ms, rerank_ms, gap_s, js) "
         "VALUES (?, ?, 10, 'hybrid', ?, 0, ?, ?, ?, 1)")
    run((s, ("warm search", "q1", 1500, 140, 600, 30)), (s, ("after the night", "q2", 9151, 3839, 4345, 11880)))
    html = get("/admin/searches" + TOKEN).text
    assert "After an hour or more without a search</th><td>1</td>" in html
    assert "3839 / 3839 ms" in html and "after 3.3 h quiet" in html
    assert "encode 140 ms · cross-encoder 600 ms" in html

# ── AI history ───────────────────────────────────────────────────────────────

def test_history_shows_each_paper_and_search_with_what_was_written():
    run(("INSERT INTO llm_calls (feature, status, subject, tokens_in, tokens_out) VALUES ('explain', 'ok', '2609.31507', 600, 180)", ()),
        ("INSERT INTO llm_calls (feature, status, subject, tokens_in, tokens_out) VALUES ('briefing', 'ok', '2609.31507', 3300, 400)", ()),
        ("INSERT INTO llm_calls (feature, status, subject) VALUES ('briefing', 'unavailable', '2609.31507')", ()),
        ("INSERT INTO llm_calls (feature, status, subject, tokens_in, tokens_out) VALUES ('search_rewrite', 'ok', 'drone navigation', 380, 12)", ()),
        ("INSERT INTO paper_metadata (arxiv_id, title) VALUES ('2609.31507', 'SatNav')", ()),
        ("INSERT INTO paper_explanations (cache_key, arxiv_id, explanation, model) VALUES ('c', '2609.31507', 'Plain <b>words</b>.', 'm')", ()),
        ("INSERT INTO paper_briefings (cache_key, arxiv_id, status) VALUES ('b', '2609.31507', 'ok')", ()),
        ("INSERT INTO search_log (query, rewritten) VALUES ('drone navigation', 'UAV vision-language navigation')", ()))
    html = get("/admin/ai/history" + TOKEN).text
    assert 'href="/p/2609.31507">SatNav</a>' in html and "Plain words." in html and "<b>words" not in html
    assert "2 calls · written" in html and "4,480" in html          # two briefing calls; tokens summed
    assert "drone navigation" in html and "UAV vision-language navigation" in html


# ── feed ─────────────────────────────────────────────────────────────────────

def seed_feed():
    ex = ("INSERT INTO feed_exposures (user_id, paper_id, query_id, position, tier, candidate_source, shown_at) "
          "VALUES (?, ?, ?, ?, ?, ?, datetime('now'))")
    ix = "INSERT INTO interactions (user_id, paper_id, event_type, source, query_id, timestamp) VALUES (?, ?, ?, 'recommendation', ?, datetime('now'))"
    run((ex, ("alice", "p1", "q1", 0, 1, "cluster")), (ex, ("alice", "p2", "q1", 1, 1, "cluster")),
        (ex, ("alice", "p3", "q1", 12, 1, "exploration")), (ex, ("bob", "p1", "q2", 0, 0, "starter")),
        (ex, ("me", "p9", "q3", 0, 1, "cluster")),
        (ix, ("alice", "p1", "click", "q1")), (ix, ("alice", "p1", "save", "q1")),
        (ix, ("alice", "p2", "not_interested", "q1")),
        (ix, ("alice", "p3", "save", "q-other")),          # another feed's save is not this card's
        ("INSERT INTO reader_days (day, user_id, owner) VALUES (date('now'), 'me', 1)", ()),
        (ix, ("me", "p9", "save", "q3")))


def test_feed_page_shows_cards_and_what_readers_did_with_them():
    seed_feed()
    page = get("/admin/feed" + TOKEN)
    assert page.status_code == 200 and get("/admin/feed").status_code == 404
    html = " ".join(page.text.split())
    assert '<span class="ai-kpi-label">Cards shown</span><span class="ai-kpi-value">4</span>' in html
    assert '<span class="ai-kpi-label">Saved</span><span class="ai-kpi-value">25.0%</span>' in html
    assert '<span class="ai-kpi-label">Passed</span><span class="ai-kpi-value">25.0%</span>' in html
    assert '<th scope="row">1–3</th><td>3</td><td>33.3%</td> <td>33.3%</td><td>33.3%</td>' in html
    assert "Starter (no saves yet)" in html and "Interests" in html
    with_me = get("/admin/feed?me=1&preview=owner-token").text
    assert '<span class="ai-kpi-label">Cards shown</span><span class="ai-kpi-value">5</span>' in with_me


# ── browsers that never run the page's script (app/visitor_check.py) ────────

def test_visibility_page_names_browsers_that_never_run_the_script():
    from types import SimpleNamespace
    from app import visitor_check
    visitor_check.reset()
    scraper = SimpleNamespace(headers={"user-agent": "Mozilla/5.0 Chrome/131", "x-forwarded-for": "192.0.2.44"},
                              client=None)
    for _ in range(30):
        visitor_check.note_page(scraper)
    try:
        html = get("/admin/visibility" + TOKEN).text
    finally:
        visitor_check.reset()
    assert "Browsers that never run the page" in html
    assert "192.0.2.0/24" in html and "Mozilla/5.0 Chrome/131" in html


# ── the visibility page with production-shaped counters (2026-12-11) ────────
# analytics.flush_readers writes an unconfirmed:* counter only when it is
# non-zero, and the crawler never searches, so production has browsers,
# pages and opens but no unconfirmed:searches. The page used to read all four
# and returned a 500 from 7 Dec (PR #122) until this fix.

OPS = "INSERT INTO ops_daily (day, metric, n) VALUES (date('now'), ?, ?)"


def test_visibility_page_renders_production_shaped_unconfirmed_counters():
    run((OPS, ("unconfirmed:browsers", 3679)), (OPS, ("unconfirmed:pages", 7656)),
        (OPS, ("unconfirmed:opens", 7637)))
    page = get("/admin/visibility" + TOKEN)
    assert page.status_code == 200
    assert "3,679 browsers, 7,656" in page.text and "7,637 papers opened, 0 searches" in page.text


def test_visibility_page_renders_with_one_unconfirmed_counter_only():
    run((OPS, ("unconfirmed:browsers", 2),))
    page = get("/admin/visibility" + TOKEN)
    assert page.status_code == 200 and "2 browsers, 0" in page.text


def test_visibility_page_is_owner_only_and_renders_empty():
    assert get("/admin/visibility").status_code == 404
    assert get("/admin/visibility" + TOKEN).status_code == 200


def test_commafy_treats_a_missing_value_as_blank_not_a_crash():
    from jinja2 import Environment
    from app.templates_env import _commafy
    env = Environment()
    env.filters["commafy"] = _commafy
    assert env.from_string("[{{ d.missing | commafy }}]").render(d={}) == "[]"
    assert env.from_string("[{{ 1204 | commafy }}]").render() == "[1,204]"


# ── an empty searches page says why (2026-12-12) ────────────────────────────
# Production 7-12 Dec: no person searched; the 51 rows left out were browsers
# that never ran the page's script, 50 of them the front page's example
# searches clicked in order (the examples are welcome.EXAMPLES). The page showed "No searches recorded yet" and a
# bare "None.", which read as broken.

SL = "INSERT INTO search_log (query, query_id, n_results, owner, js, created_at) VALUES (?, ?, 10, 0, ?, datetime('now'))"


def _page_text(path):
    import re
    html = get(path).text
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>", "", html, flags=re.S)))


def test_an_empty_searches_page_says_what_it_left_out_and_why():
    run((SL, ("LoRA fine-tuning", "a", 0)), (SL, ("retrieval augmented generation", "b", 0)), (SL, ("graph rag", "c", 0)))
    text = _page_text("/admin/searches" + TOKEN)
    assert "No searches by people in the last 30 days" in text
    assert "Left out: 3 searches from browsers that never ran the page's script, 2 of them the front page's example searches" in text
    assert "None." not in text and "No searches recorded yet" not in text


def test_a_persons_search_shows_and_the_left_out_line_stays():
    run((SL, ("LoRA fine-tuning", "a", 0)), (SL, ("graph neural networks for molecules", "d", 1)))
    text = _page_text("/admin/searches" + TOKEN)
    assert "graph neural networks for molecules" in text
    assert "No searches by people" not in text
    assert "Left out: 1 search from browsers that never ran the page's script, 1 of them the front page's example searches" in text
