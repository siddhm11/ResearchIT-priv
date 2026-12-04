"""
The Library (/saved, doc 06 2026-12-04): saved papers grouped by the reader's
interests, each with its figure or a cover, its plain summary, when it was
saved and whether it was opened; search/sort/filters/views run in the page;
BibTeX export. No network in tests.
"""
import asyncio
import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app import db
from app.main import app
from app.routers import saved
from app.templates_env import ago, plaintex

APP_JS = open("app/static/app.js").read()

META = {
    "1706.03762": {"arxiv_id": "1706.03762", "title": "Attention Is All You Need", "category": "cs.CL",
                   "authors": '["Ashish Vaswani", "Noam Shazeer"]', "year": 2017,
                   "abstract": "The dominant sequence transduction models are complex."},
    "2511.02824": {"arxiv_id": "2511.02824", "title": "Kosmos: An AI Scientist for Autonomous Discovery",
                   "category": "cs.AI", "authors": '["Ludovico Mitchener"]', "year": 2025,
                   "abstract": "Data-driven scientific discovery requires iterative cycles."},
    "2506.13131": {"arxiv_id": "2506.13131", "title": "AlphaEvolve: A coding agent", "category": "cs.AI",
                   "authors": "Alexander Novikov; Bo Li", "year": 2025, "abstract": "In this white paper."},
}


def _setup(c, uid):
    c.cookies.set("arxiv_user_id", uid)
    for aid in META:
        c.post(f"/api/papers/{aid}/save", data={"source": "search"})


def _clusters(uid):
    async def go():
        await db.save_user_clusters(uid, [
            {"cluster_idx": 0, "medoid_paper_id": "2511.02824", "importance": 0.6,
             "paper_ids": json.dumps(["2511.02824", "2506.13131"])},
            {"cluster_idx": 1, "medoid_paper_id": "1706.03762", "importance": 0.4,
             "paper_ids": json.dumps(["1706.03762"])},
        ])
    asyncio.run(go())


def test_the_library_groups_saves_by_interest_with_status_and_covers():
    uid = "lib-grouped"
    with patch("app.turso_svc.fetch_metadata_batch", AsyncMock(return_value=dict(META))), TestClient(app) as c:
        _setup(c, uid)
        _clusters(uid)
        c.get("/p/1706.03762")                              # opens one paper
        html = c.get("/saved").text
    assert html.count('class="card lib-card') == 3
    assert html.count('data-lib-sec="i0"') == 1 and html.count('data-lib-sec="i1"') == 1
    # The more important interest comes first.
    assert html.index('data-lib-sec="i0"') < html.index('data-lib-sec="i1"')
    assert "Not opened" in html and "Saved today" in html
    # A paper with no saved figure gets a cover: its own name, set large.
    assert '<span class="lib-cover-name">Kosmos</span>' in html
    assert 'href="/saved.bib"' in html and 'data-lib-q' in html


def test_one_interest_means_one_list_without_headers():
    uid = "lib-flat"
    with patch("app.turso_svc.fetch_metadata_batch", AsyncMock(return_value=dict(META))), TestClient(app) as c:
        _setup(c, uid)
        html = c.get("/saved").text
    assert 'data-lib-sec="all"' in html and "lib-sec-h" not in html
    assert 'data-lib-group="' not in html                    # no interest buttons in the rail


def test_activity_marks_opened_and_asked():
    uid = "lib-activity"
    async def go():
        await db.log_interaction(user_id=uid, paper_id="1706.03762", event_type="view", source="direct")
        await db.log_interaction(user_id=uid, paper_id="2511.02824", event_type="ask", source="paper")
        return await db.get_paper_activity(uid, ["1706.03762", "2511.02824", "2506.13131"])
    act = asyncio.run(go())
    assert act["1706.03762"] == {"opened": True, "asked": False}
    assert act["2511.02824"]["asked"] is True
    assert "2506.13131" not in act


def test_bibtex_export():
    bib = saved.to_bibtex([META["1706.03762"], META["2506.13131"]])
    assert bib.count("@misc{") == 2
    assert "@misc{vaswani2017attention," in bib
    assert "author = {Ashish Vaswani and Noam Shazeer}" in bib
    assert "author = {Alexander Novikov and Bo Li}" in bib            # ';'-joined authors
    assert "eprint = {1706.03762}" in bib and "archivePrefix = {arXiv}" in bib
    with patch("app.turso_svc.fetch_metadata_batch", AsyncMock(return_value=dict(META))), TestClient(app) as c:
        _setup(c, "lib-bib")
        r = c.get("/saved.bib")
    assert r.status_code == 200 and r.text.count("@misc{") == 3
    assert "attachment" in r.headers["content-disposition"]


def test_card_text_drops_tex_and_dates_read_plainly():
    assert plaintex(r"$\phi$-Balancing for \textit{sparse} experts") == "phi-Balancing for sparse experts"
    assert plaintex(None) == ""
    assert ago("2000-01-01 00:00:00").endswith("years ago") and ago("") == ""


def test_the_page_script_counts_removals_and_remembers_the_view():
    assert "researchit:removed" in APP_JS and "[data-library]" in APP_JS
    assert "researchit.libraryView" in APP_JS
    lib = APP_JS[APP_JS.index("Library (/saved"):]
    assert "data-lib-empty" in lib                           # the last removal shows the empty state
