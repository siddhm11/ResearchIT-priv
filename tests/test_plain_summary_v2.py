"""
"In plain terms" v2 (doc 06, 2026-12-04): two or three short sentences a child
could follow, and never a reply that talks about the abstract instead of the
paper ("The abstract is truncated before describing the results...").

The prompt version is in every explanation cache key, so bumping it retires
every v1 summary: cards show the abstract until a v2 summary is written, and
no reader path may fall back to a v1 row.
"""
import asyncio
from unittest.mock import patch

import aiosqlite
import pytest
from fastapi.testclient import TestClient

from app import abstract_svc, config, db, groq_svc, llm_router, turso_svc
from app.main import app

# The leak the 2026-12 audit found, word for word.
AUDIT_LEAK = ("The authors propose a new geometric view of attention. The abstract is truncated "
              "before describing the specific results, so the findings cannot be summarized.")

LEAKS = [
    AUDIT_LEAK,
    "INSUFFICIENT",
    "Insufficient information to summarise this paper.",
    "Scientists built a new model. The results are not stated, so it is unclear how well it works.",
    "Researchers studied sound in rooms, but the text is cut off before the findings.",
    "This work studies black holes; the provided abstract does not say what they found.",
    "Researchers tested a new drug. No results are given in this excerpt.",
    "What they found is not clear from the abstract.",
]

# Real v2 outputs from the 2026-12-04 measurement, plus subject matter that
# shares words with the guard. None of these may be dropped.
FINE = [
    "Researchers wanted to find new ways to build computer brains. They used shapes to explain how "
    "these systems pay attention to information. This helps invent fresh designs for future computer programs.",
    "Scientists asked if quantum measurements find a real value that exists before we look. They showed "
    "that if quantum rules are true, no such hidden value can exist.",
    "Mathematicians studied abstract algebra, the rules behind adding and multiplying. They proved a new pattern.",
    "The abstract shapes in this puzzle follow simple rules, and the researchers found which ones repeat.",
    "Doctors often cannot tell a harmless spot from a dangerous one. Researchers trained a program to help.",
    "A truncated series is a long sum cut short. The authors show when cutting it early is still accurate.",
    "Not getting enough sleep hurts memory. Scientists measured how much in mice.",
    "Some side effects were not reported before. Researchers checked hospital records to find them.",
]


# ── The prompt ───────────────────────────────────────────────────────────────

def test_prompt_version_is_v2():
    assert groq_svc._EXPLAIN_PROMPT_VERSION == "v2"


def test_prompt_asks_for_a_short_summary_a_child_can_follow():
    p = groq_svc._EXPLAIN_SYSTEM
    assert "12-year-old" in p
    assert "2 or 3 short sentences" in p and "45 words" in p
    assert "ONLY what the title and abstract support" in p
    flat = " ".join(p.split())
    assert "never the abstract or anything missing or cut off" in flat
    # Tightened 2026-12-04: a hand check found a flipped cause and effect and
    # "computer brains"; the prompt now pins relationships and the real subject.
    assert "Keep every relationship exactly as stated" in p
    assert 'Never "computer brains"' in p
    assert "reply exactly: INSUFFICIENT" in flat
    assert len(p) < 1800                     # ~380 tokens: every summary pays for it
    assert "exactly three sentences" not in p          # the v1 shape


def test_cache_key_differs_between_v1_and_v2(monkeypatch):
    v2 = groq_svc.explain_cache_key("2610.29526", "abstract")
    monkeypatch.setattr(groq_svc, "_EXPLAIN_PROMPT_VERSION", "v1")
    assert groq_svc.explain_cache_key("2610.29526", "abstract") != v2


# ── The leak guard ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", LEAKS)
def test_replies_about_the_input_are_leaks(text):
    assert groq_svc.leaks_pipeline(text)


@pytest.mark.parametrize("text", FINE)
def test_summaries_about_the_research_are_not_leaks(text):
    assert not groq_svc.leaks_pipeline(text)


def _direct(monkeypatch, reply: str):
    monkeypatch.setattr(config, "GROQ_FAILOVER_ENABLED", False)
    monkeypatch.setattr(groq_svc, "_get_client", lambda: object())

    async def fake_run_logged(feature, fn, *args, **kw):
        return groq_svc.Completion(reply, groq_svc.explain_model(), False)
    monkeypatch.setattr(groq_svc, "_run_logged", fake_run_logged)


ABSTRACT = "We propose a geometric approach to deriving attention mechanisms. " * 4


async def test_direct_path_drops_a_leaking_reply(monkeypatch):
    _direct(monkeypatch, AUDIT_LEAK)
    assert await groq_svc.explain_paper("Geometric knowledge spaces", ABSTRACT, "2610.29526") is None
    result = await groq_svc.explain_paper_result("Geometric knowledge spaces", ABSTRACT, "2610.29526")
    assert result.text is None


async def test_direct_path_keeps_a_good_reply_on_one_line(monkeypatch):
    _direct(monkeypatch, "Researchers wanted new designs.\nThey used shapes.\n")
    assert (await groq_svc.explain_paper("t", ABSTRACT, "x")) == "Researchers wanted new designs. They used shapes."


def _routed(monkeypatch, reply: str):
    monkeypatch.setattr(config, "GROQ_FAILOVER_ENABLED", True)
    monkeypatch.setattr(config, "GROQ_MODEL_ORDER_JSON", "")

    class FakeRouter:
        async def complete(self, task, messages, models, valid):
            return llm_router.Generation("success", reply, models[0])
    monkeypatch.setattr(llm_router, "get_router", lambda: FakeRouter())


async def test_failover_path_turns_a_leaking_reply_into_an_abstention(monkeypatch):
    await db.init_db()
    _routed(monkeypatch, AUDIT_LEAK)
    result = await groq_svc.explain_paper_result("Geometric knowledge spaces", ABSTRACT, "2610.29526")
    assert result.outcome == "abstained"
    assert result.text is None


async def test_failover_path_keeps_a_good_reply_on_one_line(monkeypatch):
    await db.init_db()
    _routed(monkeypatch, "Researchers wanted new designs.\nThey used shapes.")
    result = await groq_svc.explain_paper_result("t", ABSTRACT, "x2")
    assert result.outcome == "success"
    assert result.text == "Researchers wanted new designs. They used shapes."


PAPER = {"arxiv_id": "2610.29526", "title": "Geometric knowledge spaces, Attention pairing and Architectures",
         "abstract": ABSTRACT, "authors": '["Shang Zhu"]', "category": "cs.LG", "year": 2026}


async def _meta(ids):
    return {i: PAPER for i in ids if i == PAPER["arxiv_id"]}


@pytest.fixture
async def clean_explanations():
    await db.init_db()
    async with aiosqlite.connect(config.DB_PATH) as conn:
        await conn.execute("DELETE FROM paper_explanations")
        await conn.execute("DELETE FROM paper_abstracts WHERE arxiv_id = ?", (PAPER["arxiv_id"],))
        await conn.commit()


def test_a_leaking_reply_is_never_shown_or_cached(monkeypatch, clean_explanations):
    _routed(monkeypatch, AUDIT_LEAK)
    with patch.object(turso_svc, "fetch_metadata_batch", side_effect=_meta):
        with TestClient(app, cookies={"rit_js": "1"}) as c:
            r = c.get(f"/api/papers/{PAPER['arxiv_id']}/explain")
    assert r.status_code == 200
    assert r.text.strip() == ""

    async def rows():
        async with aiosqlite.connect(config.DB_PATH) as conn:
            return await (await conn.execute("SELECT COUNT(*) FROM paper_explanations")).fetchone()
    assert asyncio.run(rows())[0] == 0


# ── No reader path serves a v1 summary ──────────────────────────────────────

async def test_cached_explanation_ignores_a_v1_summary_of_the_same_paper(monkeypatch, clean_explanations):
    """The page's old fallback took 'this paper's newest row' by arxiv_id,
    which would have kept serving v1 text after the bump."""
    from app.routers.paper import cached_explanation
    monkeypatch.setattr(groq_svc, "_EXPLAIN_PROMPT_VERSION", "v1")
    await db.save_explanation(groq_svc.explain_cache_key(PAPER["arxiv_id"], "the full abstract " * 20),
                              PAPER["arxiv_id"], "Old hard words.", groq_svc.explain_model())
    monkeypatch.setattr(groq_svc, "_EXPLAIN_PROMPT_VERSION", "v2")
    assert await cached_explanation(PAPER) is None


async def test_cached_explanation_finds_a_summary_written_from_the_full_abstract(clean_explanations):
    """The case the old fallback existed for: the page holds a cut abstract,
    the summary was written from the full one saved by abstract_svc."""
    from app.routers.paper import cached_explanation
    cut = "x" * 495 + " the e"
    full = "x" * 495 + " the end of a much longer abstract."
    assert abstract_svc.is_truncated(cut)
    await abstract_svc.save(PAPER["arxiv_id"], full)
    await db.save_explanation(groq_svc.explain_cache_key(PAPER["arxiv_id"], full),
                              PAPER["arxiv_id"], "Plain words.", groq_svc.explain_model())
    assert await cached_explanation(dict(PAPER, abstract=cut)) == "Plain words."


async def test_feed_cards_show_no_v1_summary(monkeypatch, clean_explanations):
    from app import card_data
    monkeypatch.setattr(config, "GROQ_FAILOVER_ENABLED", False)
    monkeypatch.setattr(groq_svc, "_EXPLAIN_PROMPT_VERSION", "v1")
    await db.save_explanation(groq_svc.explain_cache_key(PAPER["arxiv_id"], PAPER["abstract"]),
                              PAPER["arxiv_id"], "Old hard words.", groq_svc.explain_model())
    monkeypatch.setattr(groq_svc, "_EXPLAIN_PROMPT_VERSION", "v2")
    (card,) = await card_data.enrich([PAPER])
    assert card["card_plain"] is None


def test_the_warm_up_stays_under_groqs_per_minute_limit():
    # ~1k tokens a line against 8,000 tokens a minute shared with searches:
    # 2 s apart, a rewrite of every cached line would trip the limit.
    from app import plain_prewarm
    assert plain_prewarm.SPACING_S >= 10
