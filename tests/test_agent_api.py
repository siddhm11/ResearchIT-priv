"""
The agent API (app/agent_api.py, /v1; doc 06, 2026-12-05): read-only tools for
AI agents. Never a Groq call, never a reader row or cookie, its own search
cache, a gate that gives way to readers, budgets per client with hosted
brokers sharing one. No network in tests.
"""
import json
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import numpy as np
import pytest

from app import (agent_api, compute_pool, config, db, groq_svc, hybrid_search_svc, qdrant_svc,
                 search_cache, turso_svc)
from app import arxiv_svc
from app.main import app

IDS = ["1706.03762", "1810.04805", "2005.11401"]


def client(ua="python-httpx/0.28 my-agent", headers=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("203.0.113.9", 1234)),
                             base_url="http://test", headers={"user-agent": ua, **(headers or {})})


@pytest.fixture(autouse=True)
async def world(monkeypatch):
    await db.init_db()
    agent_api.reset()
    search_cache.clear()
    meta = {a: {"arxiv_id": a, "title": f"Paper {a}", "abstract": "An abstract‮ with a bidi mark. " * 30,
                "authors": json.dumps([f"Author {i}" for i in range(9)]), "category": "cs.CL",
                "categories": ["cs.CL", "cs.LG"], "published": f"20{a[:2]}-01-01", "citation_count": 7}
            for a in IDS}

    async def fetch(ids):
        return {i: meta[i] for i in ids if i in meta}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", fetch)
    monkeypatch.setattr(arxiv_svc, "fetch_metadata_batch", AsyncMock(side_effect=AssertionError("no arXiv")))
    searched = AsyncMock(return_value=(IDS[:2], {"retrieval_mode": "hybrid", "ce_top": 0.8,
                                                 "more_ids": [IDS[2]]}))
    monkeypatch.setattr(hybrid_search_svc, "search", searched)
    monkeypatch.setattr(groq_svc, "rewrite", AsyncMock(side_effect=AssertionError("no Groq")))
    monkeypatch.setattr(groq_svc, "generate_search_summary", AsyncMock(side_effect=AssertionError("no Groq")))
    yield searched
    agent_api.reset()


async def count(table):
    async with aiosqlite.connect(config.DB_PATH) as conn:
        return (await (await conn.execute(f"SELECT COUNT(*) FROM {table}")).fetchone())[0]


async def test_search_runs_without_groq_and_leaves_no_reader_trace(world):
    async with client() as c:
        r = await c.get("/v1/search", params={"q": "attention models", "limit": 2})
    body = r.json()
    assert r.status_code == 200 and "set-cookie" not in r.headers
    assert [x["id"] for x in body["results"]] == IDS[:2] and body["results"][0]["rank"] == 1
    assert world.await_args.kwargs == {"limit": 25, "use_rewrite": False, "return_meta": True, "kind": "agent"}
    first = body["results"][0]
    assert first["url"].endswith("/p/1706.03762") and "qid" not in first["url"]
    assert "‮" not in first["snippet"] and len(first["snippet"]) <= 301
    assert first["authors"][-1] == "et al." and len(first["authors"]) == 7
    # Never written into the readers' cache, never logged as a search.
    assert search_cache.get("attention models") is None
    for table in ("interactions", "search_log", "feed_exposures"):
        assert await count(table) == 0


async def test_a_repeat_search_comes_from_the_agent_cache(world):
    async with client() as c:
        await c.get("/v1/search", params={"q": "attention models"})
        r = await c.get("/v1/search", params={"q": "Attention   Models"})
    assert world.await_count == 1 and r.json()["source"] == "agent_cache"


async def test_a_readers_cached_search_is_reused_for_free(world):
    search_cache.put("bert", [{"arxiv_id": IDS[1]}], {"retrieval_mode": "hybrid", "more_ids": [IDS[0]]})
    async with client() as c:
        r = await c.get("/v1/search", params={"q": "bert"})
    assert world.await_count == 0 and r.json()["source"] == "reader_cache"
    assert [x["id"] for x in r.json()["results"]] == [IDS[1], IDS[0]]


async def test_filters_narrow_the_kept_pool(world):
    async with client() as c:
        r = await c.get("/v1/search", params={"q": "attention", "since_year": 2019})
        bad = await c.get("/v1/search", params={"q": "attention", "category": "cs LG!"})
    assert [x["id"] for x in r.json()["results"]] == ["2005.11401"]
    assert bad.status_code == 422 and "arXiv code" in bad.json()["message"]


async def test_the_gate_gives_way_to_readers(world, monkeypatch):
    monkeypatch.setattr(compute_pool, "pending", lambda: 1)
    monkeypatch.setattr(agent_api, "GATE_WAIT_S", 0.3)
    async with client() as c:
        r = await c.get("/v1/search", params={"q": "something new"})
    assert r.status_code == 503 and r.json()["error"] == "busy" and r.headers["retry-after"] == "10"
    assert world.await_count == 0


async def test_budgets_per_address_and_a_shared_one_for_brokers(world, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(agent_api, "SEARCH_PER_MIN", 2)
    monkeypatch.setattr(agent_api, "BROKER_SEARCH_PER_MIN", 3)
    async with client() as c:
        codes = [(await c.get("/v1/search", params={"q": f"q {i}"})).status_code for i in range(3)]
        last = await c.get("/v1/search", params={"q": "q 9"})
        other = await c.get("/v1/papers/1706.03762")             # other tools keep working
    assert codes == [200, 200, 429] and int(last.headers["retry-after"]) > 0
    assert other.status_code == 200
    async with client(ua="Claude-User (claude-code/2.0; +https://support.anthropic.com/)") as c:
        codes = [(await c.get("/v1/search", params={"q": f"b {i}"})).status_code for i in range(4)]
    assert codes == [200, 200, 200, 429]


def test_callers_are_keyed_by_broker_or_address():
    assert agent_api.caller("160.79.105.4", "python-httpx", "mcp").key == "broker:claude"
    assert agent_api.caller("1.2.3.4", "ChatGPT-User/1.0", "v1").key == "broker:chatgpt"
    assert agent_api.caller("1.2.3.4", "x", "mcp", mcp_client="claude-ai").broker == "claude"
    six = agent_api.caller("2001:db8::1:2:3:4", "curl/8", "v1")
    assert six.key == "ip:2001:db8::" and six.client == "curl"
    assert agent_api.client_name("Weird Client!! v2") == "weirdclientv2"


async def test_fetch_gives_the_full_record_and_never_asks_arxiv(world):
    async with client() as c:
        r = await c.get("/v1/papers/https://arxiv.org/abs/1706.03762v7")
        missing = await c.get("/v1/papers/2501.99999")
        bad = await c.get("/v1/papers/not-an-id")
    p = r.json()
    assert r.status_code == 200 and p["id"] == "1706.03762" and len(p["text"]) > 300
    assert p["metadata"]["arxiv_url"] == "https://arxiv.org/abs/1706.03762" and p["metadata"]["citations"] == 7
    assert missing.status_code == 404 and "not in ResearchIT" in missing.json()["message"]
    assert bad.status_code == 422


async def test_similar_papers_by_the_papers_own_vector(world, monkeypatch):
    vecs = AsyncMock(return_value={"1706.03762": np.ones(4, dtype=np.float32)})
    monkeypatch.setattr(qdrant_svc, "get_paper_vectors", vecs)
    monkeypatch.setattr(qdrant_svc, "search_by_vector", AsyncMock(return_value=["1706.03762", "2005.11401"]))
    async with client() as c:
        r = await c.get("/v1/papers/1706.03762/similar", params={"limit": 5})
    assert [x["id"] for x in r.json()["results"]] == ["2005.11401"]
    assert vecs.await_args.kwargs == {"remember": False}          # the feed's vector cache stays the feed's


async def test_lists_and_an_unknown_list(world):
    async with client() as c:
        idx = await c.get("/v1/lists")
        nope = await c.get("/v1/lists/no-such-list")
    assert idx.status_code == 200 and isinstance(idx.json()["lists"], list)
    assert nope.status_code == 404 and "Known:" in nope.json()["message"]


async def test_switched_off_trends_say_so_rather_than_answer_empty(world, monkeypatch):
    monkeypatch.setenv("TRENDING_PAGE", "off")
    monkeypatch.setenv("HN_LASTING", "off")
    async with client() as c:
        t = await c.get("/v1/topics")
        h = await c.get("/v1/hn/lasting")
    assert t.status_code == 503 and t.json()["error"] == "unavailable"
    assert h.status_code == 503


async def test_the_off_switch_and_json_404s(world, monkeypatch):
    async with client() as c:
        assert (await c.get("/v1")).json()["endpoints"]["search"].endswith("category=")
        assert (await c.get("/v1/nope")).json() == {"detail": "Not Found"}
        monkeypatch.setenv("AGENT_API", "off")
        assert (await c.get("/v1")).status_code == 404
        assert (await c.get("/v1/search", params={"q": "attention"})).status_code == 404


async def test_llms_txt_and_the_pages_describe_the_agent_api(world):
    async with client(ua="Mozilla/5.0 (Macintosh) Safari/605.1.15") as c:
        llms = await c.get("/llms.txt")
        about = await c.get("/about")
        privacy = await c.get("/privacy")
    assert llms.status_code == 200 and llms.text.startswith("# ResearchIT\n\n> ")
    assert f"{config.PUBLIC_URL}/mcp" in llms.text and "/v1/search?q=" in llms.text
    assert f"{config.PUBLIC_URL}/mcp" in about.text and 'href="/llms.txt"' in about.text
    assert "never the search text" in privacy.text


def test_the_registry_entry_points_at_this_server():
    entry = json.load(open("server.json"))
    assert entry["name"] == "io.github.siddhm11/researchit" and len(entry["description"]) <= 100
    assert entry["remotes"] == [{"type": "streamable-http", "url": f"{config.PUBLIC_URL}/mcp"}]


# ── Fixes from the first review through Claude (6 Dec) ───────────────────────

async def test_published_is_the_first_version_month_and_updated_the_revision(world, monkeypatch):
    rev = {"arxiv_id": "1706.03762", "title": "Attention Is All You Need", "abstract": "x",
           "authors": json.dumps(["A"]), "category": "cs.CL", "arxiv_categories": "cs.CL cs.LG",
           "published": "2023-08-03", "year": 2017}

    async def fetch(ids):
        return {i: rev for i in ids if i == "1706.03762"}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", fetch)
    async with client() as c:
        p = (await c.get("/v1/papers/1706.03762")).json()
        recent = await c.get("/v1/search", params={"q": "attention", "since_year": 2020})
    assert p["metadata"]["published"] == "2017-06" and p["metadata"]["updated"] == "2023-08-03"
    assert p["metadata"]["categories"] == ["cs.CL", "cs.LG"]          # Turso's string, not an empty list
    assert recent.json()["results"] == []                              # a 2023 revision is not a 2023 paper


def test_stored_author_lists_keep_thirty_names_then_say_et_al():
    names = "; ".join(f"Author {i}" for i in range(40))
    eight = "; ".join(f"Author {i}" for i in range(8))
    many = json.loads(turso_svc._to_paper_dict({"arxiv_id": "1", "authors": names})["authors"])
    few = json.loads(turso_svc._to_paper_dict({"arxiv_id": "2", "authors": eight})["authors"])
    assert len(many) == 31 and many[-1] == "et al." and len(few) == 8


async def test_similar_papers_can_ask_for_older_work(world, monkeypatch):
    monkeypatch.setattr(qdrant_svc, "get_paper_vectors",
                        AsyncMock(return_value={"2005.11401": np.ones(4, dtype=np.float32)}))
    search = AsyncMock(return_value=[{"arxiv_id": "1810.04805", "score": 0.9},
                                     {"arxiv_id": "1706.03762", "score": 0.8}])
    monkeypatch.setattr(qdrant_svc, "search_by_vector_in_shards", search)
    monkeypatch.setattr(qdrant_svc, "search_by_vector", AsyncMock(side_effect=AssertionError("whole index")))
    async with client() as c:
        r = await c.get("/v1/papers/2005.11401/similar", params={"limit": 5, "before_year": 2018})
        bad = await c.get("/v1/papers/2005.11401/similar", params={"before_year": 1800})
    assert [x["id"] for x in r.json()["results"]] == ["1706.03762"]
    vec, pool, shards = search.await_args.args
    assert pool == agent_api.SIMILAR_POOL and shards == ["a", "b"] and "note" in r.json()
    assert bad.status_code == 422


def test_shards_are_chosen_by_the_years_they_hold():
    pick = qdrant_svc.shards_for_years
    assert pick(None, 2022) == ["a", "b"]          # b holds Nov-Dec 2021 and the pre-2007 ids
    assert pick(None, 2007) == ["b"] and pick(2010, 2015) == ["a"]
    assert pick(2023, None) == ["b", "recent"] and pick(2026, None) == ["recent"]
    assert pick(None, None) == ["a", "b", "recent"]


async def test_a_shard_search_keeps_every_shards_pool(monkeypatch):
    from types import SimpleNamespace as P
    monkeypatch.setattr(qdrant_svc, "_active_backends", lambda: ["a", "b", "recent"])
    seen = []

    def run(vec, limit, with_vectors=False, exclude=None, oversampling=None):
        b = qdrant_svc._BACKEND.get()
        seen.append(b)
        return [P(payload={"arxiv_id": f"{b}{i}"}, score=(0.9 if b == "b" else 0.5) - i / 1000) for i in range(limit)]
    monkeypatch.setattr(qdrant_svc, "_run_vector_search", run)
    out = await qdrant_svc.search_by_vector_in_shards([0.0], 3, ["a", "b"])
    assert sorted(seen) == ["a", "b"] and len(out) == 6           # a's lower scores survive the merge
    assert [o["arxiv_id"] for o in out][:3] == ["b0", "b1", "b2"]


async def test_hn_fields_have_names_and_a_short_key_never_matches_inside_one(world, monkeypatch):
    from app import hn_svc
    cards = [{"arxiv_id": "1002.2284", "title": "Markets", "field": "bio", "rank": 1},
             {"arxiv_id": "0704.0646", "title": "Universe", "field": "physics", "rank": 2}]
    monkeypatch.setenv("HN_LASTING", "on")
    monkeypatch.setattr(hn_svc, "lasting_cards", lambda: [dict(c) for c in cards])
    async with client() as c:
        all_ = (await c.get("/v1/hn/lasting")).json()
        econ = (await c.get("/v1/hn/lasting", params={"field": "economics"})).json()
        cs = (await c.get("/v1/hn/lasting", params={"field": "cs"})).json()
    assert all_["results"][0]["field"] == "Biology, economics & statistics"
    assert [r["id"] for r in econ["results"]] == ["1002.2284"] and cs["results"] == []


async def test_a_long_question_is_cut_at_a_word_not_refused(world):
    long_q = "Which paper first introduced " + "a deeply bidirectional transformer encoder " * 10
    async with client() as c:
        r = await c.get("/v1/search", params={"q": long_q})
        short = await c.get("/v1/search", params={"q": "x"})
    body = r.json()
    assert r.status_code == 200 and len(body["query"]) <= agent_api.QUERY_MAX_CHARS + 1
    assert "cut to its first" in body["note"] and short.status_code == 422


# ── arXivLabs panel (/v1/labs; integrations/arxivlabs/) ─────────────────────

async def test_labs_panel_gives_closest_and_older_work_with_cors_and_no_cookie(world, monkeypatch):
    vecs = AsyncMock(return_value={"2005.11401": np.ones(4, dtype=np.float32)})
    monkeypatch.setattr(qdrant_svc, "get_paper_vectors", vecs)
    monkeypatch.setattr(qdrant_svc, "search_by_vector", AsyncMock(return_value=["1810.04805", "1706.03762"]))
    monkeypatch.setattr(qdrant_svc, "search_by_vector_in_shards",
                        AsyncMock(return_value=[{"arxiv_id": "1706.03762", "score": 0.8}]))
    async with client(ua="Mozilla/5.0 Chrome/131", headers={"Origin": "https://arxiv.org"}) as c:
        r = await c.get("/v1/labs/2005.11401")
        again = await c.get("/v1/labs/2005.11401v2")
    d = r.json()
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
    assert "max-age=86400" in r.headers["cache-control"] and "set-cookie" not in r.headers
    assert [p["id"] for p in d["similar"]] == ["1810.04805", "1706.03762"]
    assert [p["id"] for p in d["older"]] == ["1706.03762"] and d["older_than"] == 2020
    first = d["similar"][0]
    assert first["url"].endswith("/p/1810.04805?utm_source=arxivlabs") and len(first["authors"]) == 3
    assert first["more_authors"] is True and first["year"] == 2018
    assert again.json() == d and vecs.await_count == 2              # the second answer came from the day cache
    from app import ops_digest
    assert any(k[1] == "agent:labs:labs:ok" for k in ops_digest._counts)


async def test_labs_panel_errors_are_readable_by_the_arxiv_page(world, monkeypatch):
    monkeypatch.setattr(qdrant_svc, "get_paper_vectors", AsyncMock(return_value={}))
    async with client(ua="Mozilla/5.0 Chrome/131") as c:
        missing = await c.get("/v1/labs/2512.99999")
        bad = await c.get("/v1/labs/not-an-id")
    assert missing.status_code == 404 and missing.headers["access-control-allow-origin"] == "*"
    assert "no-store" in missing.headers["cache-control"]
    assert bad.status_code == 422


def test_labs_visits_count_as_arxivlabs_not_arxiv():
    from app import analytics
    assert analytics.traffic_source("https://arxiv.org/abs/2005.11401", "arxivlabs", "x.hf.space") == "ref:arxivlabs"
    assert analytics.traffic_source("https://arxiv.org/abs/2005.11401", None, "x.hf.space") == "ref:arxiv"
