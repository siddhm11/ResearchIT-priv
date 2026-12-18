"""
The list feed (FEED_LIST): app/feed_rows.py, partials/paper_row.html and what
the routes serve with it on.

What must hold: the row carries the card's links and Save/Pass values exactly
(§3.11), dressing never changes order or ids, a reason is never claimed that is
not true, and with the switch off nothing changes.
"""
import json
import re
import xml.etree.ElementTree as ET
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config, db, feed_rows, svg_clean
from app.routers import figures, recommendations
from app.templates_env import templates

PAPER = {
    "arxiv_id": "2609.31507", "title": "SatNav: City-Scale Navigation",
    "abstract": "Urban UAV navigation needs memory. However, existing benchmarks are small. In this paper, we "
                "introduce SatNav, a benchmark of 118,494 navigation tasks built from satellite photos. Models do badly.",
    "authors": '["Jiajun Jiang", "Chunliang Hua"]', "year": 2026, "category": "cs.CV",
    "query_id": "q-1", "position": 4, "candidate_source": "cluster_1", "cluster_id": 1,
    "propensity": 0.25, "policy_id": "v11", "ranker_version": "v11",
    "cluster_label": "Drone navigation", "cluster_tone": 2,
    "because": {"id": "2407.00001", "title": "Drones that remember", "how": "saved"},
}


def render(card, paper):
    return templates.env.get_template(f"partials/{card}.html").render(paper=paper, source="recommendation")


def row(**changes):
    return render("paper_row", feed_rows.dress([{**PAPER, **changes}])[0])


# ── the sentence ─────────────────────────────────────────────────────────────

def test_the_line_is_the_sentence_that_says_what_the_paper_does():
    assert feed_rows.key_sentence(PAPER["title"], PAPER["abstract"]) == \
        "A benchmark of 118,494 navigation tasks built from satellite photos."


@pytest.mark.parametrize("abstract, line", [
    ("", ""),
    ("We prove that every such graph is 3-colourable, e.g. the Petersen graph.",
     "We prove that every such graph is 3-colourable, e.g. the Petersen graph."),
    # cut mid-sentence: the half sentence goes, and so does background alone
    ("Protein folding matters for many reasons. Here we sho", ""),
    ("We fold proteins with a new network of our own design. It is accur",
     "We fold proteins with a new network of our own design."),
    # no "we" anywhere: still the first full sentence about the topic
    ("A model for coherent scattering on helium is developed and applied to collisions.",
     "A model for coherent scattering on helium is developed and applied to collisions."),
])
def test_cut_and_plain_abstracts(abstract, line):
    got = feed_rows.key_sentence("Folding", abstract)
    assert got == line or (not line and not got)


def test_simple_latex_becomes_plain_characters():
    assert feed_rows.untex(r"a $\approx 10\%$ gain in $\Lambda$CDM at 248~keV") == "a ≈ 10% gain in ΛCDM at 248 keV"
    assert feed_rows.untex(r"the $248~\mathrm{keV}$ event") == "the 248 keV event"
    assert feed_rows.untex(r"it costs \$5") == "it costs $5"
    assert feed_rows.untex("plain  text") == "plain text"
    assert feed_rows.untex("") == ""


# ── the reason ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("how, words", [("saved", "because you saved"), ("asked", "because you asked about"),
                                        ("opened", "because you opened")])
def test_a_reason_says_what_the_reader_did(how, words):
    why = feed_rows.reason({**PAPER, "because": {"title": "T", "how": how}})
    assert (why["label"], why["text"], why["title"]) == ("Drone navigation", words, "T")


def test_an_exploration_pick_claims_no_interest_and_no_saved_paper():
    why = feed_rows.reason({**PAPER, "candidate_source": "exploration"})
    assert why["key"] == "explore" and not why["title"] and "saved" not in why["text"]
    assert "area you picked" in feed_rows.reason({**PAPER, "candidate_source": "exploration", "explore_area": True})["text"]


def test_a_starter_paper_names_its_own_area():
    starter = {"candidate_source": "trending_default_fallback", "arxiv_categories": "cs.RO cs.LG"}
    assert feed_rows.reason(starter)["label"] == "Robotics"
    assert feed_rows.reason({"candidate_source": "trending_default_fallback"})["label"] == "To start with"
    assert feed_rows.reason({"candidate_source": ""}) is None


def unit(*v):
    v = np.zeros(8, dtype=np.float32) + np.array([*v] + [0] * (8 - len(v)), dtype=np.float32)
    return v / np.linalg.norm(v)


def test_reasons_come_from_the_papers_own_interest_and_stay_silent_when_far():
    own_ids = ["a", "b", "c"]
    own = np.stack([unit(1), unit(0, 1), unit(0.9, 0.1)])
    got = recommendations._closest_own_papers(
        ["near", "far", "short", "novec"],
        {"near": unit(1, 0.2), "far": unit(0, 0, 1), "short": unit(0.9, 0.1)},
        {"near": 7, "far": 7, "short": -1, "novec": 7},
        {7: ["b", "a"]}, own_ids, own, [1.0, 1.0, 0.3],
        {"a": "Paper A", "b": "Paper B", "c": "Paper C"})
    assert got["near"] == {"id": "a", "title": "Paper A", "how": "saved"}       # not c: another interest's paper
    assert got["short"]["id"] == "c" and got["short"]["how"] == "opened"
    assert "far" not in got and "novec" not in got


def test_a_paper_without_a_title_is_never_the_reason():
    got = recommendations._closest_own_papers(["p"], {"p": unit(1)}, {"p": 0}, {0: ["a"]}, ["a"],
                                              np.stack([unit(1)]), [1.0], {})
    assert got == {}


# ── the row ──────────────────────────────────────────────────────────────────

def href(html):
    return re.search(r'class="card-title[^"]*"\s+href="([^"]+)"', html).group(1)


def save_vals(html):
    return json.loads(re.search(r"hx-vals='([^']+)'", html).group(1))


def test_links_and_save_values_match_the_card():
    assert href(render("paper_card_v2", PAPER)) == href(row())
    assert save_vals(render("paper_card_v2", PAPER)) == save_vals(row())


def test_the_hooks_app_js_relies_on_are_there():
    html = row()
    for hook in ('class="card pr', 'id="paper-2609.31507"', 'data-arxiv-id="2609.31507"', 'id="actions-2609.31507"',
                 'data-interest="Drone navigation"', 'aria-controls="more-2609.31507"', 'id="more-2609.31507"'):
        assert hook in html, hook


def test_titles_from_papers_are_escaped():
    html = row(title="<img src=x onerror=alert(1)>", because={"title": '"><script>x</script>', "how": "saved"})
    assert "<img src=x" not in html and "<script>" not in html


def test_dressing_keeps_order_ids_and_instrumentation():
    papers = [{**PAPER, "arxiv_id": f"2609.0000{i}", "position": i} for i in range(5)]
    out = feed_rows.dress(papers)
    for before, after in zip(papers, out):
        assert {k: after[k] for k in before} == before
    assert "row_line" not in papers[0]


# ── the routes ───────────────────────────────────────────────────────────────

STARTERS = [{**{k: PAPER[k] for k in ("title", "abstract", "authors", "year", "category")},
             "arxiv_id": f"2609.1000{i}", "arxiv_categories": "cs.RO"} for i in range(8)]


@pytest.fixture
def starters(monkeypatch):
    async def starter_papers(groups, limit=0):
        return [dict(p) for p in STARTERS]

    async def details(ids):
        return {p["arxiv_id"]: dict(p) for p in STARTERS if p["arxiv_id"] in ids}
    monkeypatch.setattr(recommendations.discovery_svc, "starter_papers", starter_papers)
    monkeypatch.setattr(recommendations.turso_svc, "fetch_metadata_batch", details)
    for name in ("FEED_WIDE", "FEED_LIST", "TRENDING_SHELF"):
        monkeypatch.setenv(name, "on")


def client():
    from app.main import app
    c = TestClient(app, headers={"user-agent": "Mozilla/5.0 (Macintosh) Chrome/143.0.0.0 Safari/537.36"})
    c.cookies.set(config.COOKIE_NAME, "row-reader")
    return c


def test_a_first_visit_gets_papers_and_fields_to_pick_not_notices(starters):
    with client() as c:
        html = c.get("/api/recommendations").text
    assert html.count('class="card pr') == 8 and 'hx-post="/api/feed/areas"' in html
    assert 'class="notice"' not in html and 'class="strength"' not in html
    assert "shelf-slot--first" not in html
    ids = re.findall(r'id="paper-([\d.]+)"', html)
    assert html.index("shelf-slot") > html.index(f'id="paper-{ids[3]}"')          # papers come first


def test_the_switch_off_leaves_the_cards(starters, monkeypatch):
    monkeypatch.setenv("FEED_LIST", "off")
    with client() as c:
        html = c.get("/api/recommendations").text
    assert 'class="card pr' not in html and "/api/feed/areas" not in html and "shelf-slot--first" in html


def test_the_list_needs_the_wide_frame(starters, monkeypatch):
    monkeypatch.setenv("FEED_WIDE", "off")
    with client() as c:
        assert 'class="card pr' not in c.get("/api/recommendations").text


async def test_picking_fields_saves_them_and_loads_a_feed(starters):
    with client() as c:
        r = c.post("/api/feed/areas", data={"areas": ["robotics", "cv"]})
        assert r.status_code == 200 and 'hx-get="/api/recommendations"' in r.text
        assert c.post("/api/feed/areas", data={"areas": ["not-a-field"]}).status_code == 422
        html = c.get("/api/recommendations").text
    assert (await db.get_onboarding_state("row-reader"))["selected_categories"] == ["robotics", "cv"]
    assert "/api/feed/areas" not in html and "from an area you picked" in html


async def test_a_crawler_picking_fields_writes_nothing(starters):
    with client() as c:
        c.headers["user-agent"] = "Googlebot/2.1"
        assert c.post("/api/feed/areas", data={"areas": ["cv"]}).status_code == 204
    assert await db.get_onboarding_state("row-reader") is None


async def test_rows_is_a_layout_the_log_keeps():
    assert db.normalise_layout("rows") == "rows" and db.normalise_layout("x") is None


def test_trending_is_one_row_of_the_same_cards(starters, monkeypatch):
    from app import trending_shelf as ts
    sizes = []

    async def shelf_for(user_id, exclude, labels=None, size=6, seen=frozenset(), fallback=False):
        sizes.append(size)
        return [{"arxiv_id": f"2612.0000{i}", "title": f"Paper {i}", "upvotes": 9, "facts": [f"#{i + 1} of 50 papers on 9 Dec"],
                 "listed_label": "9 Dec", "github": "", "stars": 0} for i in range(size)]
    monkeypatch.setattr(ts, "shelf_for", shelf_for)
    written = []

    async def record(rows):
        written.extend(rows)
    with client() as c, patch.object(db, "record_exposures", record):
        rows = c.get("/api/trending-shelf").text
        monkeypatch.setenv("FEED_LIST", "off")
        cards = c.get("/api/trending-shelf").text
    assert sizes == [3, 6]
    assert rows.count('class="shelf-card tc') == 3 and cards.count('class="shelf-card tc') == 6
    assert len(written) == 9 and {w["policy_id"] for w in written} == {"trending_shelf_v1"}


# ── the sentence a row shows ─────────────────────────────────────────────────

def test_a_stored_takeaway_wins_and_is_labelled():
    html = row(card_takeaway="Drones find the way without a map.")
    assert "Drones find the way without a map." in html and "AI summary" in html
    assert "AI summary" not in row()                    # the paper's own words carry no label


def test_the_plain_summary_fills_in_only_when_there_is_no_sentence():
    cut = {**PAPER, "abstract": "Background that was cut sho", "card_plain": "Researchers taught drones."}
    got = feed_rows.dress([cut, {**PAPER, "card_plain": "Researchers taught drones."}])
    assert (got[0]["row_line"], got[0]["row_ai"]) == ("Researchers taught drones.", True)
    assert got[1]["row_line"] != "Researchers taught drones." and not got[1]["row_ai"]


def test_a_sentence_does_not_repeat_the_name_in_the_title():
    said = "We introduce SigLIP 2, a family of vision-language encoders that build on the original."
    assert feed_rows._without_name(said, "SigLIP 2: Multilingual Encoders").startswith("a family of")
    assert feed_rows._without_name(said, "Multilingual Encoders") == said


@pytest.mark.parametrize("authors, shown", [
    ('["A", "B", "C", "D", "E"]', "A, B, C +2"), ("A, B, C", "A, B, C"), (["A"], "A"), ("[]", ""), (None, "")])
def test_people(authors, shown):
    assert feed_rows.people({"authors": authors}) == shown


async def test_a_page_queues_takeaways_for_the_next_papers_but_not_for_a_crawler(starters, monkeypatch):
    asked = []
    monkeypatch.setattr(recommendations, "_unserved", lambda entry, seen, n: ["2609.99999"])
    monkeypatch.setattr(recommendations.plain_prewarm, "queue_takeaways", asked.append)
    with client() as c:
        c.headers["user-agent"] = "Googlebot/2.1"
        c.get("/api/recommendations")
        assert asked == []
        c.headers["user-agent"] = "Mozilla/5.0 (Macintosh) Chrome/143.0.0.0 Safari/537.36"
        c.get("/api/recommendations")
    assert asked == [["2609.99999"]]


# ── figures with nothing left in them ────────────────────────────────────────

def drawing(text, box="0 0 480 399"):
    return ET.fromstring(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}"><text>{text}</text></svg>')


def test_a_few_labels_on_a_big_empty_box_is_a_blank_figure():
    assert svg_clean.almost_empty(drawing("(a) 2026-06-10 (b) (c) (d) 2026-06-17 (e)"))
    assert not svg_clean.almost_empty(drawing("word " * 200))                      # a prompt in a box
    assert not svg_clean.almost_empty(drawing("Encoder then Decoder then Loss", "0 0 200 60"))


async def test_a_blank_drawing_in_the_store_gives_way_to_the_next_figure(tmp_path, monkeypatch):
    path = tmp_path / "0-aaaaaaaa.svg"

    async def restore(arxiv_id, name, to):
        to.write_bytes(ET.tostring(drawing("(a) (b) (c) (d) 2026-06-10 2026")))
        return True
    monkeypatch.setattr(figures.figure_store, "restore", restore)
    assert not await figures._restore("2607.12118", path)
    assert not path.exists() and path.with_suffix(".fail").exists()
