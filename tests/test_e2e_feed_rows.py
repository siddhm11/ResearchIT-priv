"""
Browser tests for the list feed (FEED_LIST), against the seeded test world.

Same world as tests/test_e2e_feed_v2.py (scripts/seed_e2e.py), on a server
started with FEED_LIST=on as well:

    E2E_ROWS_URL=http://127.0.0.1:7862 .venv/bin/python -m pytest tests/test_e2e_feed_rows.py -v

Its own variable, because the card tests need a server with the list off.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid

import pytest

playwright_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")

BASE_URL = os.getenv("E2E_ROWS_URL", "http://127.0.0.1:7862").rstrip("/")


def _up() -> bool:
    try:
        return urllib.request.urlopen(f"{BASE_URL}/static/styles.css", timeout=10).status == 200
    except (urllib.error.URLError, OSError):
        return False


pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(not _up(), reason=f"no seeded FEED_LIST server at {BASE_URL}"),
]


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def feed(browser, width=1440, height=900, areas=("cv", "ml", "nlp", "ai")):
    ctx = browser.new_context(viewport={"width": width, "height": height})
    ctx.add_cookies([{"name": "arxiv_user_id", "value": f"e2e-{uuid.uuid4()}", "url": BASE_URL}])
    page = ctx.new_page()
    page.errors = []
    page.on("console", lambda m: page.errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    if areas:
        assert ctx.request.post(f"{BASE_URL}/api/onboarding/categories", data=json.dumps({"categories": list(areas)}),
                                headers={"Content-Type": "application/json"}).ok
    assert ctx.request.post(f"{BASE_URL}/api/onboarding/complete", max_redirects=0).status == 303
    page.goto(BASE_URL + "/", wait_until="networkidle")
    page.wait_for_selector("[data-rows] .card.pr")
    return ctx, page


def rows(page):
    return page.evaluate("""() => [...document.querySelectorAll('[data-rows] .feed > .card')].filter(c => !c.hidden)
        .map(c => { const r = c.getBoundingClientRect(); return {id: c.dataset.arxivId, x: r.left, y: r.top + scrollY, w: r.width, h: r.height}; })""")


@pytest.mark.parametrize("width", [1440, 1180, 1000, 390, 320])
def test_rows_run_down_one_column_in_served_order(browser, width):
    ctx, page = feed(browser, width=width)
    got = rows(page)
    assert len(got) >= 4
    for before, after in zip(got, got[1:]):
        assert after["x"] == before["x"] and after["y"] >= before["y"] + before["h"] - 1
    served = page.eval_on_selector_all(".card-title", "els => els.map(e => +new URLSearchParams(e.href.split('?')[1]).get('pos'))")
    assert served == sorted(served)
    assert page.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0        # nothing sticks out
    assert page.errors == []
    ctx.close()


@pytest.mark.parametrize("width,gap", [(1440, 28), (820, 28), (390, 17.6)])
def test_papers_are_separate_cards_of_one_width_with_one_gap(browser, width, gap):
    """Trending may sit between two cards; every other pair is one clear gap apart,
    also when the filter has hidden the cards between them."""
    ctx, page = feed(browser, width=width)
    page.wait_for_timeout(500)
    sizes = """() => { const all = [...document.querySelectorAll('[data-rows] .feed > *')]
        .filter(e => e.getClientRects().length && getComputedStyle(e).position !== 'absolute').map(e => e.getBoundingClientRect());
        return {w: [...new Set(all.map(r => Math.round(r.width)))], gaps: all.slice(1).map((r, i) => r.top - all[i].bottom),
                top: all[0].top - document.querySelector('[data-rows] .feed').getBoundingClientRect().top}; }"""
    for step in ("all", "one interest"):
        got = page.evaluate(sizes)
        assert len(got["w"]) == 1 and abs(got["top"]) < 1, (step, got)
        assert all(abs(g - gap) < 1 for g in got["gaps"]), (step, got)
        page.locator("#rail-ints [data-filter]:not(.is-all)").first.click()
    ctx.close()


@pytest.mark.parametrize("width", [1440, 820])
def test_pictures_line_up_down_the_page_and_start_level_with_the_title(browser, width):
    ctx, page = feed(browser, width=width)
    page.wait_for_timeout(500)
    got = page.evaluate("""() => [...document.querySelectorAll('.card.pr')].filter(c => c.querySelector('.pr-fig:not([hidden])')).map(c => {
        const r = s => c.querySelector(s).getBoundingClientRect(), f = r('.pr-plate'), t = r('.pr-title'), w = r('.pr-why');
        return {x: Math.round(f.left), right: Math.round(f.right), level: f.top - t.top, why: w.height, over: w.right - f.left}; })""")
    assert len(got) >= 2
    assert len({(g["x"], g["right"]) for g in got}) == 1, got                             # one left edge, one right edge
    assert all(abs(g["level"]) <= 8 and g["why"] < 26 and g["over"] > 0 for g in got), got  # reason: one line, above both
    ctx.close()


def test_on_a_phone_the_links_share_the_title_line(browser):
    ctx, page = feed(browser, width=320)
    title, links, chips = (page.locator(s).bounding_box() for s in (".rail-title", ".rail-links", "#rail-ints"))
    assert title["x"] + title["width"] <= links["x"] and links["y"] + links["height"] <= chips["y"]
    assert links["y"] < title["y"] + title["height"]
    ctx.close()


def test_a_laptop_screen_holds_two_whole_papers_and_the_start_of_a_third(browser):
    """Figures big enough to read cost a row: the first list, with stamps, held four."""
    ctx, page = feed(browser)
    got = rows(page)
    assert sum(1 for r in got if r["y"] + r["h"] <= 900) >= 2 and sum(1 for r in got if r["y"] + 80 <= 900) >= 3
    ctx.close()


@pytest.mark.parametrize("width", [1440, 820, 390])
def test_a_row_reads_down_one_edge_and_its_sentence_is_never_cut(browser, width):
    ctx, page = feed(browser, width=width)
    fig_lefts = set()
    for r in page.evaluate("""() => [...document.querySelectorAll('.card.pr')].map(c => {
        const box = s => { const e = c.querySelector(s); return e && !e.closest('[hidden]') ? e.getBoundingClientRect() : null; };
        const line = c.querySelector('.pr-line'), parts = ['.pr-why', '.pr-title', '.pr-meta', '.pr-line', '.pr-foot'].map(box).filter(Boolean);
        return {lefts: [...new Set(parts.map(b => Math.round(b.left)))], tops: parts.map(b => b.top),
                cut: line ? line.scrollHeight - line.clientHeight : 0, fig: box('.pr-fig'), card: c.getBoundingClientRect(),
                foot: box('.pr-foot')}; })"""):
        assert len(r["lefts"]) == 1 and r["tops"] == sorted(r["tops"]) and r["cut"] <= 1
        if r["fig"]:
            assert r["fig"]["width"] >= 175 and r["fig"]["right"] <= r["card"]["right"]
            fig_lefts.add(round(r["fig"]["left"]))
        else:                                              # no empty column where a figure would be
            assert r["foot"]["right"] > r["card"]["right"] - 40
    assert len(fig_lefts) <= 1                             # figures start on one edge too
    ctx.close()


def test_the_abstract_opens_in_place_and_closes(browser):
    ctx, page = feed(browser)
    button = page.locator("[data-row-more]").first
    panel = page.locator("[id='" + button.get_attribute("aria-controls") + "']")
    assert not panel.is_visible()
    button.focus()
    page.keyboard.press("Enter")                                                         # by keyboard too
    assert panel.is_visible() and button.get_attribute("aria-expanded") == "true"
    assert "arXiv page" in panel.inner_text()
    button.click()
    assert not panel.is_visible()
    ctx.close()


def test_save_logs_the_rows_layout_and_the_button_stays_put(browser):
    ctx, page = feed(browser)
    card = page.locator(".card.pr").first
    left = lambda: card.locator(".pr-actions").evaluate("e => Math.round(e.getBoundingClientRect().left)")
    before = left()
    with page.expect_request("**/save") as req:
        card.locator(".btn-save").click()
    assert "layout=rows" in req.value.post_data
    card.locator(".btn-saved").wait_for()
    assert left() == before
    assert card.locator("[data-row-more]").is_visible()                                  # the swap left it alone
    ctx.close()


def test_pass_takes_the_row_away_and_undo_brings_it_back(browser):
    ctx, page = feed(browser)
    first = page.locator(".card.pr").first.get_attribute("data-arxiv-id")
    page.locator(".card.pr").first.locator("[data-dismiss]").click()
    page.wait_for_timeout(400)
    assert not page.locator(f"[id='paper-{first}']").is_visible()
    page.locator(".toast .undo").click()
    page.wait_for_timeout(300)
    assert page.locator(f"[id='paper-{first}']").is_visible()
    ctx.close()


def test_picking_an_interest_shows_only_its_papers(browser):
    ctx, page = feed(browser)
    total = len(rows(page))
    chip = page.locator("#rail-ints [data-filter]:not(.is-all)").first
    count = int(chip.locator(".n").inner_text())
    chip.click()
    assert len(rows(page)) == count <= total
    page.locator("#rail-ints .is-all").click()
    assert len(rows(page)) == total
    ctx.close()


def test_a_click_through_carries_the_rows_layout(browser):
    ctx, page = feed(browser)
    page.locator(".card-title").first.click()
    page.wait_for_url("**/p/**")
    assert "lay=rows" in page.url and "qid=" in page.url
    ctx.close()


@pytest.mark.parametrize("width", [1440, 390])
def test_a_first_visit_picks_fields_without_leaving(browser, width):
    ctx, page = feed(browser, width=width, areas=())
    go = page.locator(".pick-go")
    assert page.locator(".pick").is_visible() and not go.is_visible()
    page.locator(".pick-chip", has_text="Computer Vision").click()
    go.click()
    page.wait_for_selector(".pr-note")
    page.wait_for_selector(".card.pr")
    assert page.url.rstrip("/") == BASE_URL and not page.locator(".pick").count()
    assert "area you picked" in page.locator(".pr-why").first.inner_text()
    assert page.errors == []
    ctx.close()
