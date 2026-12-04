"""
Layer 3: Search router integration tests — Phase 3 + 3.5.

Tests /search endpoint with mocked hybrid_search_svc.
Validates: ranking preservation, arXiv fallback, saved/dismissed state,
HTMX partials, and that empty queries don't trigger hybrid search.

Phase 3.5: Turso is now the primary metadata source, arXiv API is fallback.
All tests mock turso_svc.fetch_metadata_batch to avoid hitting the real DB.

No network, no model, no external services needed.
"""
import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient with temp DB and cleared caches."""
    import app.config as cfg
    import app.db as db_mod
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(cfg, "DB_PATH", db_path)
    monkeypatch.setattr(db_mod, "DB_PATH", db_path)

    # Clear caches
    import app.user_state as us
    us._cache.clear()
    from app.qdrant_svc import _client
    _client.cache_clear()

    from app.main import app
    import asyncio
    asyncio.run(db_mod.init_db())

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


# ── Hybrid search integration ────────────────────────────────────────────────

def test_search_hybrid_returns_papers(client, monkeypatch):
    """
    /search?q=... should use hybrid search and render paper cards.
    We mock hybrid_search_svc.search() to return known IDs and
    turso_svc.fetch_metadata_batch() to return metadata for those IDs.
    """
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso
    import app.arxiv_svc as arxiv

    monkeypatch.setattr(hs, "search", AsyncMock(return_value=(
        ["1706.03762", "2301.00001"], {}
    )))
    # Phase 3.5: Turso is the primary metadata source
    monkeypatch.setattr(turso, "fetch_metadata_batch", AsyncMock(return_value={
        "1706.03762": {
            "arxiv_id": "1706.03762",
            "title": "Attention Is All You Need",
            "abstract": "The dominant sequence transduction models...",
            "authors": '["Vaswani"]',
            "category": "cs.CL",
            "published": "2017-06-12",
            "year": 2017,
        },
        "2301.00001": {
            "arxiv_id": "2301.00001",
            "title": "Some Other Paper",
            "abstract": "A really cool paper.",
            "authors": '["Author"]',
            "category": "cs.AI",
            "published": "2023-01-01",
            "year": 2023,
        },
    }))
    # arXiv fallback returns empty (Turso found everything)
    monkeypatch.setattr(arxiv, "fetch_metadata_batch", AsyncMock(return_value={}))

    resp = client.get("/search?q=transformer+attention")
    assert resp.status_code == 200
    assert "Attention Is All You Need" in resp.text
    assert "Some Other Paper" in resp.text


def test_search_hybrid_preserves_ranking(client, monkeypatch):
    """
    The order of papers in the response should match the order
    returned by hybrid_search_svc.search() — i.e., paper A before paper B.
    """
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso
    import app.arxiv_svc as arxiv

    # Hybrid search returns A first, then B
    monkeypatch.setattr(hs, "search", AsyncMock(return_value=(
        ["2401.00001", "1706.03762"], {}
    )))
    # Phase 3.5: Turso is the primary metadata source
    monkeypatch.setattr(turso, "fetch_metadata_batch", AsyncMock(return_value={
        "2401.00001": {
            "arxiv_id": "2401.00001",
            "title": "First Paper Should Appear First",
            "abstract": "...", "authors": '["A"]',
            "category": "cs.AI", "published": "2024-01-01", "year": 2024,
        },
        "1706.03762": {
            "arxiv_id": "1706.03762",
            "title": "Second Paper Should Appear Second",
            "abstract": "...", "authors": '["B"]',
            "category": "cs.CL", "published": "2017-06-12", "year": 2017,
        },
    }))
    monkeypatch.setattr(arxiv, "fetch_metadata_batch", AsyncMock(return_value={}))

    resp = client.get("/search?q=test+query")
    # First paper should appear before second paper in HTML
    pos_first = resp.text.find("First Paper Should Appear First")
    pos_second = resp.text.find("Second Paper Should Appear Second")
    assert pos_first < pos_second, "Ranking order not preserved"


def test_search_fallback_to_arxiv_api(client, monkeypatch):
    """
    When hybrid_search_svc.search() returns empty list [],
    the router should fall back to arxiv_svc.search().
    """
    import app.hybrid_search_svc as hs
    import app.arxiv_svc as arxiv

    # Hybrid returns nothing
    monkeypatch.setattr(hs, "search", AsyncMock(return_value=([], {})))

    # arXiv fallback should be called
    arxiv_mock = AsyncMock(return_value=[{
        "arxiv_id": "fallback.00001",
        "title": "Fallback Paper From ArXiv API",
        "abstract": "This came from keyword search.",
        "authors": '["Fallback"]',
        "category": "cs.AI", "published": "2024-01-01", "year": 2024,
    }])
    monkeypatch.setattr(arxiv, "search", arxiv_mock)

    resp = client.get("/search?q=transformer")
    assert resp.status_code == 200
    assert "Fallback Paper From ArXiv API" in resp.text
    # Verify arXiv search was actually called
    arxiv_mock.assert_called_once()


def test_search_sets_saved_dismissed_flags(client, monkeypatch):
    """
    Papers returned by search should have correct saved/dismissed flags
    based on the user's state.
    """
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso
    import app.arxiv_svc as arxiv

    monkeypatch.setattr(hs, "search", AsyncMock(return_value=(
        ["1706.03762", "2301.00001"], {}
    )))
    # Phase 3.5: Turso is the primary metadata source
    monkeypatch.setattr(turso, "fetch_metadata_batch", AsyncMock(return_value={
        "1706.03762": {
            "arxiv_id": "1706.03762", "title": "Saved Paper",
            "abstract": "...", "authors": '["A"]',
            "category": "cs.CL", "published": "2017-06-12", "year": 2017,
        },
        "2301.00001": {
            "arxiv_id": "2301.00001", "title": "Normal Paper",
            "abstract": "...", "authors": '["B"]',
            "category": "cs.AI", "published": "2023-01-01", "year": 2023,
        },
    }))
    monkeypatch.setattr(arxiv, "fetch_metadata_batch", AsyncMock(return_value={}))

    # First: visit home to get cookie, then save a paper
    client.get("/")
    client.post("/api/papers/1706.03762/save", data={"source": "search"})

    # Now search — saved paper should be marked
    resp = client.get("/search?q=test")
    assert resp.status_code == 200
    # The response should contain both papers
    assert "Saved Paper" in resp.text
    assert "Normal Paper" in resp.text


def test_search_htmx_partial_with_hybrid(client, monkeypatch):
    """
    HTMX request should return partial HTML (no <html> tag),
    same as before the hybrid search swap.
    """
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso
    import app.arxiv_svc as arxiv

    monkeypatch.setattr(hs, "search", AsyncMock(return_value=(["1706.03762"], {})))
    # Phase 3.5: Turso is the primary metadata source
    monkeypatch.setattr(turso, "fetch_metadata_batch", AsyncMock(return_value={
        "1706.03762": {
            "arxiv_id": "1706.03762", "title": "HTMX Test Paper",
            "abstract": "...", "authors": '["A"]',
            "category": "cs.CL", "published": "2017-06-12", "year": 2017,
        },
    }))
    monkeypatch.setattr(arxiv, "fetch_metadata_batch", AsyncMock(return_value={}))

    resp = client.get(
        "/search?q=transformer",
        headers={"HX-Request": "true"},
    )
    assert resp.status_code == 200
    assert "<html" not in resp.text.lower()
    assert "HTMX Test Paper" in resp.text


def test_the_query_shows_in_the_box_and_the_tab_only(client, monkeypatch):
    """Reported 2026-10-23: the query ran as the page heading, in the box and in
    the result count. The page names it in the box alone, and the tab title. A
    search from the box swaps in only #search-results, so its answer carries the
    tab title and nothing else from outside the list."""
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso

    monkeypatch.setattr(hs, "search", AsyncMock(return_value=(["1706.03762"], {"total_time_ms": 7})))
    monkeypatch.setattr(turso, "fetch_metadata_batch", AsyncMock(return_value={
        "1706.03762": {
            "arxiv_id": "1706.03762", "title": "Attention Is All You Need",
            "abstract": "...", "authors": '["A"]',
            "category": "cs.CL", "published": "2017-06-12", "year": 2017,
        },
    }))
    q = "graph+%3Cneural%3E+nets"
    shown = "graph &lt;neural&gt; nets"
    page = client.get(f"/search?q={q}").text
    frag = client.get(f"/search?q={q}", headers={"HX-Request": "true"}).text

    assert '<h1 class="rail-title">Find papers</h1>' in page
    assert f"<title>{shown} — Search — ResearchIT</title>" in page
    assert f'id="search-q" value="{shown}"' in page
    assert page.split("<body", 1)[1].count(shown) == 1                  # the box
    assert "1 result</span>" in page

    assert f"<title>{shown} — Search — ResearchIT</title>" in frag
    assert frag.count(shown) == 1 and "<h1" not in frag
    # The one thing an answer updates outside the list is the rail's menus
    # (they count this search's results), and they never repeat the query.
    assert frag.count("hx-swap-oob") == 1 and 'id="search-rail"' in frag


def test_no_results_does_not_repeat_the_query(client, monkeypatch):
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso

    monkeypatch.setattr(hs, "search", AsyncMock(return_value=([], {})))
    monkeypatch.setattr(turso, "fetch_metadata_batch", AsyncMock(return_value={}))
    with patch("app.arxiv_svc.search", AsyncMock(return_value=[])):
        frag = client.get("/search?q=zzqx+unfindable", headers={"HX-Request": "true"}).text

    assert "No papers matched this search" in frag
    assert frag.count("zzqx unfindable") == 1                           # the tab title


def test_search_empty_query_no_hybrid_call(client, monkeypatch):
    """
    Empty query should NOT trigger hybrid search at all —
    just render the empty search page.
    """
    import app.hybrid_search_svc as hs

    search_mock = AsyncMock(return_value=([], {}))
    monkeypatch.setattr(hs, "search", search_mock)

    resp = client.get("/search?q=")
    assert resp.status_code == 200
    # Hybrid search should NOT have been called
    search_mock.assert_not_called()


# ── AI overview degradation ──────────────────────────────────────────────────

def test_search_summary_survives_groq_failure(client, monkeypatch):
    """A failing Groq call must degrade to no overview, never a 500.

    search_results.html fires this endpoint with hx-trigger="load", and app.js
    turns any non-2xx into an htmx:responseError toast. So an unguarded
    exception here puts "Something went wrong. Please try again." on top of a
    results page that rendered perfectly.
    """
    import app.turso_svc as turso
    import app.groq_svc as groq

    async def fake_meta(ids):
        return {
            "1706.03762": {
                "arxiv_id": "1706.03762",
                "title": "Attention Is All You Need",
                "abstract": "The original transformer paper.",
                "authors": "[]",
                "category": "cs.CL",
                "published": "2017-06-12",
                "year": 2017,
            }
        }

    async def boom(query, papers):
        raise RuntimeError("groq rate limit")

    monkeypatch.setattr(turso, "fetch_metadata_batch", fake_meta)
    monkeypatch.setattr(groq, "generate_search_summary", boom)

    resp = client.get("/api/search/summary?q=transformer&ids=1706.03762")
    assert resp.status_code == 200
    assert resp.text == ""


# ── arXiv ids and links go straight to the paper ─────────────────────────────
# The first thing a researcher tries in a new tool is their own paper. An id or
# an arxiv.org link went through hybrid search and found nothing useful.

@pytest.mark.parametrize("query, target", [
    ("2609.31507", "/p/2609.31507"),
    ("  2609.31507v2 ", "/p/2609.31507"),
    ("arXiv:1706.03762", "/p/1706.03762"),
    ("https://arxiv.org/abs/1706.03762v7", "/p/1706.03762"),
    ("arxiv.org/pdf/1706.03762.pdf", "/p/1706.03762"),
    ("https://www.arxiv.org/html/2501.01234v1", "/p/2501.01234"),
    ("https://huggingface.co/papers/2501.01234", "/p/2501.01234"),
    ("https://www.alphaxiv.org/abs/2501.01234", "/p/2501.01234"),
    ("hep-th/9901001", "/p/hep-th/9901001"),
    ("https://arxiv.org/abs/math.AG/0301001v1", "/p/math.AG/0301001"),
])
def test_an_arxiv_id_or_link_opens_the_paper(client, query, target):
    import app.hybrid_search_svc as hs
    with patch.object(hs, "search", AsyncMock(side_effect=AssertionError("searched"))):
        r = client.get("/search", params={"q": query}, follow_redirects=False)
        assert r.status_code == 303
        assert r.headers["location"] == target

        # The search box submits through htmx, which must navigate rather than
        # paste the paper page into the results list.
        r = client.get("/search", params={"q": query}, headers={"HX-Request": "true"},
                       follow_redirects=False)
        assert r.headers.get("HX-Redirect") == target


@pytest.mark.parametrize("query", [
    "attention is all you need", "papers from 2023.1234 onwards", "GPT-4 1706 tokens",
    "https://example.com/abs/1706.03762",
])
def test_ordinary_queries_still_search(client, query):
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso
    with patch.object(hs, "search", AsyncMock(return_value=([], {}))) as s, \
            patch.object(turso, "fetch_metadata_batch", AsyncMock(return_value={})):
        client.get("/search", params={"q": query}, follow_redirects=False)
    assert s.await_count == 1


# ── More results and year/area filters (audit F18) ───────────────────────────

def _corpus(n=30):
    """2301.x (2023, cs.LG) and 2501.x (2025, math.OC), alternating, best first."""
    ids = [f"{'23' if i % 2 else '25'}01.{i:05d}" for i in range(n)]
    meta = {a: {"arxiv_id": a, "title": f"Paper {a}", "abstract": "x", "authors": '["A"]',
                "category": "cs.LG" if a.startswith("23") else "math.OC",
                "arxiv_categories": "cs.LG stat.ML" if a.startswith("23") else "math.OC",
                "published": "2023-01-01"} for a in ids}
    return ids, meta


def _install(monkeypatch, ids, meta):
    import app.hybrid_search_svc as hs
    import app.turso_svc as turso
    search = AsyncMock(return_value=(ids[:10], {"total_time_ms": 5, "more_ids": ids[10:]}))
    monkeypatch.setattr(hs, "search", search)

    async def fetch(want):
        return {a: dict(meta[a]) for a in want if a in meta}
    monkeypatch.setattr(turso, "fetch_metadata_batch", fetch)
    return search


def _ids(html):
    import re
    return re.findall(r'id="paper-(\d{4}\.\d{5})"', html)


def test_more_results_continue_the_same_search(client, monkeypatch):
    ids, meta = _corpus()
    search = _install(monkeypatch, ids, meta)
    first = client.get("/search?q=optimisation+methods", headers={"HX-Request": "true"}).text
    assert _ids(first) == ids[:10] and "More results" in first
    second = client.get("/search?q=optimisation+methods&page=2", headers={"HX-Request": "true"}).text
    assert _ids(second) == ids[10:20]
    import html as _html
    assert '"position": 10,' in _html.unescape(second)         # rank across pages, for §3.11
    third = client.get("/search?q=optimisation+methods&page=3", headers={"HX-Request": "true"}).text
    assert _ids(third) == ids[20:30] and "More results" not in third
    assert search.await_count == 1                       # one search; later pages read what it kept


@pytest.fixture
def fixed_years(monkeypatch):
    """'Published' choices as in 2026, whatever today's date."""
    import app.routers.search as sr
    monkeypatch.setattr(sr, "years", lambda today=None: (2026, 2025, 2023, 2020))


def test_filters_narrow_the_kept_top_fifty(client, monkeypatch, fixed_years):
    ids, meta = _corpus()
    _install(monkeypatch, ids, meta)
    recent = client.get("/search?q=optimisation&since=2025", headers={"HX-Request": "true"}).text
    assert _ids(recent) and all(a.startswith("25") for a in _ids(recent))
    assert "15 of this search&#39;s 30 best matches" in recent or "15 of this search's 30 best matches" in recent
    cs = client.get("/search?q=optimisation&area=cs", headers={"HX-Request": "true"}).text
    assert _ids(cs) and all(a.startswith("23") for a in _ids(cs))
    none = client.get("/search?q=optimisation&since=2025&area=cs", headers={"HX-Request": "true"}).text
    assert _ids(none) == [] and "50 best matches fits" in none
    junk = client.get("/search?q=optimisation&since=1990&area=<x>", headers={"HX-Request": "true"}).text
    assert _ids(junk) == ids[:10]                        # unknown values are ignored


# ── Sort and filter menus ────────────────────────────────────────────────────

def _cited_corpus(n=30):
    ids, meta = _corpus(n)
    for i, a in enumerate(ids):
        meta[a]["citation_count"] = (i * 37) % 101      # not the search's order
    return ids, meta


def test_most_cited_reorders_only_the_kept_matches(client, monkeypatch, fixed_years):
    import html as _html
    ids, meta = _cited_corpus()
    search = _install(monkeypatch, ids, meta)
    want = sorted(ids, key=lambda a: -meta[a]["citation_count"])
    first = client.get("/search?q=optimisation&sort=cited", headers={"HX-Request": "true"}).text
    assert _ids(first) == want[:10]
    assert "most cited first" in first
    assert '"policy_id": "search_v2_sort_cited"' in _html.unescape(first)   # §3.11
    assert "ai-summary-container" not in first          # no new overview for a re-sorted list
    assert "sort=cited" in first and "Clear" in first   # More results keeps the order
    second = client.get("/search?q=optimisation&sort=cited&page=2", headers={"HX-Request": "true"}).text
    assert _ids(second) == want[10:20]
    assert search.await_count == 1


def test_relevance_view_is_unchanged(client, monkeypatch, fixed_years):
    import html as _html
    ids, meta = _cited_corpus()
    _install(monkeypatch, ids, meta)
    body = client.get("/search?q=optimisation", headers={"HX-Request": "true"}).text
    assert _ids(body) == ids[:10]
    assert '"policy_id": "search_v2_independent_lexical"' in _html.unescape(body)
    assert "ai-summary-container" in body and "Clear" not in body
    assert "30 results" in body                         # the kept matches, not the page size
    junk = client.get("/search?q=optimisation&sort=<x>", headers={"HX-Request": "true"}).text
    assert _ids(junk) == ids[:10]


def test_newest_first_and_combined_with_a_filter(client, monkeypatch, fixed_years):
    ids, meta = _cited_corpus()
    _install(monkeypatch, ids, meta)
    body = client.get("/search?q=optimisation&sort=newest&area=stat.ML", headers={"HX-Request": "true"}).text
    got = _ids(body)
    assert got and all(a.startswith("23") for a in got)          # stat.ML is on the 2023 papers
    assert got == sorted(got, reverse=True)
    assert "area=stat.ML" in body and "sort=newest" in body


def test_menus_count_what_each_choice_keeps(client, monkeypatch, fixed_years):
    ids, meta = _corpus()
    _install(monkeypatch, ids, meta)
    body = client.get("/search?q=optimisation", headers={"HX-Request": "true"}).text
    assert "2025 or later · 15" in body and "2023 or later · 30" in body
    assert "Machine learning · 15" in body and "Optimization · 15" in body
    # Counts for one menu follow the other menu's choice.
    cs = client.get("/search?q=optimisation&area=cs.LG", headers={"HX-Request": "true"}).text
    assert "2025 or later · 0" in cs and "2023 or later · 15" in cs
    # Nothing here is from before 2020: that choice is offered but disabled.
    assert '<option value="pre2020" disabled>Before 2020 · 0</option>' in body


def test_published_before_and_unknown_values():
    import app.routers.search as sr
    ys = sr.years()
    assert sr.parse_published(str(ys[1])) == (ys[1], 0)
    assert sr.parse_published(f"pre{ys[-1]}") == (0, ys[-1])
    assert sr.parse_published("1999") == (0, 0) and sr.parse_published("pre2001") == (0, 0)
    assert sr.parse_published("") == (0, 0)
    assert sr.years(2030) == (2030, 2029, 2027, 2024)
    old = {"arxiv_id": "1706.03762", "citation_count": 1}
    assert sr._keeps(old, 0, "", 2020) and not sr._keeps(old, 2020, "")
    assert not sr._keeps({"arxiv_id": "2501.00001"}, 0, "", 2020)


def test_sort_pool_is_stable_and_handles_missing_data():
    import app.routers.search as sr
    pool = [{"arxiv_id": "2301.00001", "citation_count": 5}, {"arxiv_id": "2501.00002"},
            {"arxiv_id": "math/0309136", "citation_count": 5}, {"arxiv_id": "2501.00010", "citation_count": None}]
    assert [p["arxiv_id"] for p in sr.sort_pool(pool, "cited")] == \
        ["2301.00001", "math/0309136", "2501.00002", "2501.00010"]
    assert [p["arxiv_id"] for p in sr.sort_pool(pool, "newest")] == \
        ["2501.00010", "2501.00002", "2301.00001", "math/0309136"]
    assert sr.sort_pool(pool, "relevance") is pool


def test_area_menu_lists_codes_the_results_have():
    import app.routers.search as sr
    pool = [{"arxiv_id": f"2401.{i:05d}", "arxiv_categories": c} for i, c in enumerate(
        ["cs.CV cs.LG", "cs.CV", "physics.flu-dyn", "physics.optics", "cs.LG", "bad;code"])]
    opts = sr.filter_options(pool, 0, 0, "")
    areas = {v: (label, n) for v, label, n in opts["areas"]}
    assert areas[""] == ("All areas", 6)
    assert areas["cs.CV"] == ("Computer vision", 2) and areas["cs.LG"] == ("Machine learning", 2)
    assert areas["physics.flu-dyn"][0] == "Physics (physics.flu-dyn)"   # same family name twice
    assert "bad;code" not in areas
    # An area from an old link stays listed.
    assert ("q-bio", "Quantitative biology", 0) in sr.filter_options(pool, 0, 0, "q-bio")["areas"]
