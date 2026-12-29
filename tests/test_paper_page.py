"""
The paper page — the site's owned destination for a single paper.

Until this existed, no URL on the site was ABOUT a paper: every card sent its
title straight to arxiv.org. Three structural consequences, not cosmetic ones:
nothing was shareable (the Open Graph tags could only ever describe the feed),
there was nowhere to put comprehension features, and every card was an exit.
"""
import asyncio
import re
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app import turso_svc, qdrant_svc
from app.main import app

PAPER = {
    "arxiv_id": "1706.03762",
    "title": "Attention Is All You Need",
    "abstract": "The dominant sequence transduction models are based on "
                "complex recurrent or convolutional neural networks. " * 2,
    "authors": '["A. Vaswani", "N. Shazeer"]',
    "category": "cs.CL",
    "published": "2017-06-12",
    "year": 2017,
    "citation_count": 100000,
}


def _client_with(paper=PAPER, related=None):
    async def fake_meta(ids):
        out = {}
        for i in ids:
            if paper and i == paper["arxiv_id"]:
                out[i] = paper
            elif related and i in related:
                out[i] = related[i]
        return out

    async def fake_search(**kwargs):
        return list(related or {})

    return (
        patch.object(turso_svc, "fetch_metadata_batch", side_effect=fake_meta),
        patch.object(qdrant_svc, "search_by_vector", side_effect=fake_search),
    )


def test_paper_page_renders_the_paper():
    meta, search = _client_with()
    with meta, search, patch.object(qdrant_svc, "get_paper_vectors", return_value={}):
        with TestClient(app) as c:
            r = c.get("/p/1706.03762")
    assert r.status_code == 200
    assert "Attention Is All You Need" in r.text
    assert "A. Vaswani" in r.text


def test_the_link_preview_names_the_paper_not_the_site():
    """The whole reason this page exists: a shared link that says something."""
    meta, search = _client_with()
    with meta, search, patch.object(qdrant_svc, "get_paper_vectors", return_value={}):
        with TestClient(app) as c:
            r = c.get("/p/1706.03762")

    title = re.search(r'<meta property="og:title" content="([^"]*)"', r.text)
    assert title and "Attention Is All You Need" in title.group(1)

    otype = re.search(r'<meta property="og:type" content="([^"]*)"', r.text)
    assert otype and otype.group(1) == "article"

    desc = re.search(r'<meta property="og:description" content="([^"]*)"', r.text)
    assert desc and "sequence transduction" in desc.group(1)


def test_link_preview_description_is_cut_on_a_word_boundary():
    from app.routers.paper import _summary_for_card
    long_paper = {**PAPER, "abstract": "word " * 200}
    out = _summary_for_card(long_paper)
    assert len(out) <= 205
    assert not out.rstrip("…").endswith("wor"), "cut mid-word"


def test_unknown_paper_returns_an_html_404():
    async def empty(ids):
        return {}
    with patch.object(turso_svc, "fetch_metadata_batch", side_effect=empty), \
         patch.object(turso_svc, "fetch_metadata", return_value=None):
        from app import arxiv_svc
        with patch.object(arxiv_svc, "fetch_metadata_batch", side_effect=empty):
            with TestClient(app) as c:
                r = c.get("/p/9999.99999")
    assert r.status_code == 404
    assert "text/html" in r.headers.get("content-type", "")


RELATED = {
    "1810.04805": {**PAPER, "arxiv_id": "1810.04805", "title": "BERT"},
    "2005.14165": {**PAPER, "arxiv_id": "2005.14165", "title": "GPT-3"},
}
NEAR = "/api/papers/1706.03762/near"


def _vectors():
    return patch.object(qdrant_svc, "get_paper_vectors",
                        return_value={"1706.03762": np.zeros(1024, dtype=np.float32)})


@pytest.mark.parametrize("switch", ["off", "on"])
def test_nearest_papers_come_as_their_own_fragment(monkeypatch, switch):
    monkeypatch.setenv("PAPER_PAGE_V2", switch)
    meta, search = _client_with(related=RELATED)
    with meta, search, _vectors(), TestClient(app) as c:
        r = c.get(NEAR, headers={"HX-Request": "true"})
    assert r.status_code == 200
    assert "What sits near this" in r.text
    assert "BERT" in r.text and "GPT-3" in r.text
    assert "<html" not in r.text


@pytest.mark.parametrize("switch", ["off", "on"])
def test_the_page_never_waits_on_the_vector_store(monkeypatch, switch):
    """Crawlers open hundreds of thousands of paper pages a day; each one used to
    run two fan-outs on the pool readers' searches share (29 Dec 2026)."""
    monkeypatch.setenv("PAPER_PAGE_V2", switch)
    meta, _ = _client_with()
    with meta, patch.object(qdrant_svc, "get_paper_vectors") as vectors, \
            patch.object(qdrant_svc, "search_by_vector") as search, TestClient(app) as c:
        r = c.get("/p/1706.03762")
    assert r.status_code == 200
    assert f'hx-get="{NEAR}"' in r.text
    vectors.assert_not_called()
    search.assert_not_called()


def test_a_crawler_asking_for_the_fragment_costs_nothing():
    with patch.object(qdrant_svc, "get_paper_vectors") as vectors, TestClient(app) as c:
        r = c.get(NEAR, headers={"User-Agent": "GPTBot/1.3"})
    assert r.status_code == 200 and r.text == ""
    vectors.assert_not_called()


def test_a_dead_vector_store_costs_the_section_only():
    async def boom(*args, **kwargs):
        raise RuntimeError("qdrant down")
    with patch.object(qdrant_svc, "get_paper_vectors", side_effect=boom), TestClient(app) as c:
        r = c.get(NEAR)
    assert r.status_code == 200 and r.text == ""


async def test_only_a_few_lookups_run_at_once(monkeypatch):
    """Two at most, so a burst leaves io workers free for a reader's search."""
    from app.routers import paper as paper_router
    monkeypatch.setattr(paper_router, "_near_gate", asyncio.Semaphore(paper_router._NEAR_AT_ONCE))
    running = peak = 0

    async def slow(arxiv_id, seen):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return []
    monkeypatch.setattr(paper_router, "_related", slow)
    request = Request({"type": "http", "method": "GET", "path": NEAR, "query_string": b"",
                       "headers": [(b"user-agent", b"Mozilla/5.0 Chrome/159.0 Safari/537.36")]})
    await asyncio.gather(*(paper_router.near("1706.03762", request, user_id=None) for _ in range(8)))
    assert peak == paper_router._NEAR_AT_ONCE


def test_the_card_title_links_to_our_page():
    """Without this the destination is unreachable and the work is dead code."""
    import pathlib
    card = pathlib.Path("app/templates/partials/paper_card.html").read_text()
    assert 'href="/p/{{ paper.arxiv_id }}' in card, (
        "card title still exits straight to arxiv.org")
    assert 'class="card-title"' in card
    assert 'card-title"\n     href="https://arxiv.org' not in card
    # …and the arXiv id in the foot still offers the source directly.
    assert 'class="card-id" href="https://arxiv.org/abs/' in card


def test_paper_page_carries_no_fabricated_ranking_instrumentation():
    """CLAUDE.md §3.11: a save from here has no query_id or propensity.

    Inventing one would corrupt exactly the IPS/SNIPS analysis those fields
    exist for, so the page must leave them empty rather than fill them in.
    """
    meta, search = _client_with()
    with meta, search, patch.object(qdrant_svc, "get_paper_vectors", return_value={}):
        with TestClient(app) as c:
            r = c.get("/p/1706.03762")
    vals = re.findall(r"hx-vals='([^']*)'", r.text)
    assert vals, "no action buttons rendered"
    for v in vals:
        assert '"query_id": ""' in v or '"query_id":""' in v or "query_id" not in v


# ── Click-through ────────────────────────────────────────────────────────────
#
# app/db.py declared `click` as an event_type since the schema was written and
# nothing ever wrote one. The system knew which papers were saved and which
# were dismissed, but not which were OPENED — the difference between "scrolled
# past" and "read", and the densest engagement signal a feed produces.

def _open(path):
    import numpy as np
    meta, search = _client_with()
    with meta, search, patch.object(
            qdrant_svc, "get_paper_vectors", return_value={}):
        with TestClient(app) as c:
            c.cookies.set("arxiv_user_id", "click-user")
            return c.get(path)


def _clicks(user="click-user"):
    import sqlite3
    from app import config
    conn = sqlite3.connect(config.DB_PATH)
    return conn.execute(
        "SELECT paper_id, query_id, position, propensity, policy_id "
        "FROM interactions WHERE user_id = ? AND event_type = 'click'",
        (user,)).fetchall()


def test_a_click_from_the_feed_is_logged_with_its_provenance():
    r = _open("/p/1706.03762?qid=q-abc&pos=3&src=cluster_1&prop=0.25&pol=v9.1")
    assert r.status_code == 200

    rows = _clicks()
    assert rows, "no click event written"
    paper_id, query_id, position, propensity, policy_id = rows[-1]
    assert paper_id == "1706.03762"
    assert query_id == "q-abc", "click cannot be tied back to its feed request"
    assert position == 3
    assert propensity == pytest.approx(0.25)
    assert policy_id == "v9.1"


def test_a_bare_visit_writes_no_click():
    """A shared link, a bookmark or a crawler has no propensity and no policy.

    Recording one as though it did would corrupt the §3.11 contract rather
    than honour it.
    """
    before = len(_clicks("bare-user"))
    import numpy as np
    meta, search = _client_with()
    with meta, search, patch.object(qdrant_svc, "get_paper_vectors", return_value={}):
        with TestClient(app) as c:
            c.cookies.set("arxiv_user_id", "bare-user")
            c.get("/p/1706.03762")
    assert len(_clicks("bare-user")) == before


def test_the_card_link_carries_the_feed_provenance():
    """Without the query string on the link, nothing above can happen."""
    import pathlib
    card = pathlib.Path("app/templates/partials/paper_card.html").read_text()
    for key in ("qid=", "pos=", "src=", "prop=", "pol="):
        assert key in card, f"card title link drops {key}"


def test_paper_page_records_timings():
    """A redesign of this page is judged against these numbers."""
    from app import runtime_stats
    meta, search = _client_with()
    with meta, search:
        with TestClient(app) as c:
            assert c.get("/p/1706.03762").status_code == 200
            body = c.get("/healthz/runtime").json()
    row = runtime_stats.timings()["paper_page"]
    assert {"meta_ms", "total_ms"} <= set(row)
    assert "paper_page" in body["timings"]


def test_explain_counts_cache_hits_and_misses():
    from app import db, groq_svc, runtime_stats
    before = runtime_stats.counters()
    meta, search = _client_with()

    async def fake_explain(title, abstract, arxiv_id=None):
        return "A plain summary."

    with meta, search, patch.object(groq_svc, "explain_paper", side_effect=fake_explain):
        with TestClient(app, cookies={"rit_js": "1"}) as c:
            c.get("/api/papers/1706.03762/explain")
            c.get("/api/papers/1706.03762/explain")
    after = runtime_stats.counters()
    assert after.get("explain_cache_miss", 0) - before.get("explain_cache_miss", 0) == 1
    assert after.get("explain_cache_hit", 0) - before.get("explain_cache_hit", 0) == 1


@pytest.mark.parametrize("surface", ["search", "recommendation", "saved"])
def test_card_link_names_its_surface(surface):
    """The click log groups by surface, so the card must say which one it is on.

    The link used to read `_source`, a variable that only exists inside
    action_buttons.html. A `set` in an included template never flows back to
    the includer, so every rendered link ended `sf=` and paper.py stored every
    click -- search results included -- as a recommendation.
    """
    from app.templates_env import templates
    card = templates.env.get_template("partials/paper_card.html")
    html = card.render(paper={**PAPER, "query_id": "q1", "position": 2,
                              "candidate_source": "cluster_0"},
                       source=surface)
    href = re.search(r'class="card-title"\s+href="([^"]+)"', html).group(1)
    assert f"sf={surface}" in href.replace("&amp;", "&")


def test_position_zero_is_recorded_not_discarded():
    """Rank 0 is the top of the feed and the slot CTR analysis cares about most.

    `position or None` recorded it as NULL — indistinguishable from "no
    position at all" — so the most important rank was missing from the data
    entirely. A -1 sentinel distinguishes the two.
    """
    _open("/p/1706.03762?qid=q-zero&pos=0&src=cluster_0&prop=1.0&pol=v9.1")
    rows = [r for r in _clicks() if r[1] == "q-zero"]
    assert rows, "no click logged for the top card"
    assert rows[-1][2] == 0, f"position 0 was stored as {rows[-1][2]!r}"


def test_a_genuinely_absent_position_is_still_null():
    from app.routers.events import _position, _NO_POSITION
    assert _position(_NO_POSITION) is None
    assert _position(None) is None
    assert _position(0) == 0
    assert _position(7) == 7


# ── full abstracts on first open (app/abstract_svc.py) ───────────────────────

_STUMP = ("We study the problem of learning models " * 20)[:499] + "z"
_FULL = _STUMP + " and then finish the sentence, with results."


def _cut_paper_client(monkeypatch, switch):
    from app import abstract_svc, groq_svc
    monkeypatch.setenv("FULL_ABSTRACTS", switch)
    seen = {"explained_from": None, "fetches": 0}

    async def fake_fetch(ids):
        seen["fetches"] += 1
        return {i: _FULL for i in ids}

    async def fake_explain(title, abstract, arxiv_id=None):
        seen["explained_from"] = abstract
        return "Plain words."

    monkeypatch.setattr(abstract_svc, "_fetch", fake_fetch)
    monkeypatch.setattr(groq_svc, "explain_paper", fake_explain)
    meta, search = _client_with({**PAPER, "abstract": _STUMP})
    return meta, search, seen


def test_explain_waits_for_the_full_abstract(monkeypatch):
    meta, search, seen = _cut_paper_client(monkeypatch, "on")
    with meta, search:
        with TestClient(app, cookies={"rit_js": "1"}) as c:
            r = c.get("/api/papers/1706.03762/explain")
            page = c.get("/p/1706.03762")
    assert r.status_code == 200 and "Plain words." in r.text
    assert seen["explained_from"] == _FULL
    assert seen["fetches"] == 1
    assert "finish the sentence, with results." in page.text
    assert "stored truncated" not in page.text


def test_with_full_abstracts_off_nothing_changes(monkeypatch):
    meta, search, seen = _cut_paper_client(monkeypatch, "off")
    with meta, search:
        with TestClient(app, cookies={"rit_js": "1"}) as c:
            c.get("/api/papers/1706.03762/explain")
            page = c.get("/p/1706.03762")
    assert seen["explained_from"] == _STUMP
    assert seen["fetches"] == 0
    assert "stored truncated" in page.text


def test_opening_a_paper_schedules_its_arxiv_page_without_waiting(monkeypatch):
    from app import paper_source_svc
    scheduled = []
    monkeypatch.setattr(paper_source_svc, "schedule", scheduled.append)
    meta, search = _client_with()
    with meta, search:
        with TestClient(app) as c:
            # A browser whose script has run (app/visitor_check.py); one that
            # never has waits for its first beacon (tests/test_visitor_check.py).
            c.cookies.set("rit_js", "1")
            assert c.get("/p/1706.03762").status_code == 200
    assert scheduled == ["1706.03762"]


def test_healthz_sources_reports_the_paper_source_layer(monkeypatch):
    monkeypatch.setenv("PAPER_SOURCES", "shadow")
    with TestClient(app) as c:
        body = c.get("/healthz/sources").json()
    assert body["switch"] == "shadow"
    assert body["by_status"] == {} and body["breaker_open"] is False


# ── Old-style arXiv ids ──────────────────────────────────────────────────────
# 115,604 sidecar papers (everything before April 2007) have ids with a slash,
# such as hep-th/9901001. A plain {arxiv_id} path parameter cannot match a
# slash, so their cards linked to a 404 and their Save and Pass did nothing.

OLD = dict(PAPER, arxiv_id="hep-th/9901001", title="Old Style Paper")


def test_an_old_style_paper_has_a_page():
    meta, search = _client_with(paper=OLD)
    with meta, search, patch.object(qdrant_svc, "get_paper_vectors", return_value={}):
        with TestClient(app) as c:
            r = c.get("/p/hep-th/9901001")
    assert r.status_code == 200
    assert "Old Style Paper" in r.text


def test_an_old_style_paper_can_be_saved_and_unsaved():
    from app import db
    with TestClient(app) as c:
        c.cookies.set("arxiv_user_id", "old-style-saver")
        assert c.post("/api/papers/hep-th/9901001/save",
                      data={"source": "search", "position": 0}).status_code == 200
        import asyncio
        rows = asyncio.run(db.get_current_feedback("old-style-saver"))
        assert [r["paper_id"] for r in rows] == ["hep-th/9901001"]
        assert c.post("/api/papers/hep-th/9901001/unsave").status_code == 200
        assert c.post("/api/papers/math.AG/0301001/not-interested",
                      data={"source": "search", "position": 0}).status_code == 200
