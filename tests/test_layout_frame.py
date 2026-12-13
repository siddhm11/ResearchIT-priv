"""
One frame on every page (doc 06, 2026-12-04). The top bar was wide only on the
feed and every other page was narrower, so the logo and links jumped between
pages and Search/Library sat in a narrow column. Feed, Search and Library now
share the feed's rail + two columns; Trending has the rail and one wide column.
"""
import re

from fastapi.testclient import TestClient

from app.main import app

CSS = open("app/static/styles.css").read()


def _tpl(path: str) -> str:
    return open(f"app/templates/{path}").read()


def test_the_top_bar_and_footer_are_one_width_everywhere():
    base = _tpl("base.html")
    assert '<header class="topbar">\n      <div class="wrap wrap--wide">' in base
    assert '<footer class="site-foot">\n      <div class="wrap wrap--wide">' in base
    assert ".page-wide .topbar .wrap" not in CSS
    assert re.search(r"^\.topbar \.wrap \{ max-width: var\(--wide\); \}", CSS, re.M)


def test_search_and_library_use_the_feed_frame():
    for page in ("search.html", "saved.html", "history.html", "collections.html",
                 "digest.html", "library_devices.html"):
        html = _tpl(page)
        # saved.html lays its cards out in CSS (data-grid2), the rest are packed.
        assert "wrap wrap--wide fx" in html and ("data-card-grid" in html or "data-grid2" in html), page
        assert '<aside class="rail"' in html and 'class="fx-main' in html, page
    assert "[data-card-grid]" in open("app/static/app.js").read()


def test_trending_pages_share_the_rail_and_one_wide_column():
    for page in ("trending.html", "lasting.html", "topic.html", "day.html",
                 "trend_reports.html", "trend_report.html"):
        html = _tpl(page)
        assert "wrap wrap--wide fx trend-frame" in html, page
        assert 'include "partials/trending_rail.html"' in html, page


def test_no_page_keeps_an_old_narrow_frame():
    import pathlib
    left = [p.name for p in pathlib.Path("app/templates").glob("*.html")
            if re.search(r'class="wrap wrap--(feed|trend)\b', p.read_text())
            and p.name not in ("index.html",)]     # index: the FEED_WIDE=off fallback
    assert left == []


def test_search_menus_live_in_the_rail(monkeypatch):
    monkeypatch.setenv("SEARCH_SHELL", "1")         # the page alone: no search is run
    with TestClient(app) as c:
        html = c.get("/search", params={"q": "navigation"}).text
    assert 'id="search-rail"' in html and '<h1 class="rail-title">Find papers</h1>' in html


def test_a_missing_reading_list_lists_the_real_ones():
    with TestClient(app) as c:
        r = c.get("/collections/no-such-list")
    assert r.status_code == 404
    assert "Everything available is listed below" in r.text and 'class="coll-card"' in r.text
