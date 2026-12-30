"""The free AI allowance is for people, and running out of it is not an outage
(doc 06, 2026-12-30). No network: every model call here is a fake."""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app import (abstract_svc, analytics, briefing_svc, config, db, features, groq_svc, ops_digest, paper_source_svc,
                 plain_prewarm, search_cache, turso_svc, visitor_check)
from app.llm_router import Generation
from app.main import app
from app.routers import search as search_router

BROWSER = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/131.0 Safari/537.36"
PID = "2005.11401"
ABSTRACT = "A whole abstract about retrieval. " * 5


def client(confirmed=False, ua=BROWSER):
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"user-agent": ua})
    c.cookies.set(config.COOKIE_NAME, "reader-1", domain="test.local")
    if confirmed:
        c.cookies.set(visitor_check.COOKIE, "1", domain="test.local")
    return c


@pytest.fixture
async def calls(monkeypatch):
    await db.init_db()
    made: list[str] = []

    async def meta(ids):
        return {a: {"arxiv_id": a, "title": "RAG", "abstract": ABSTRACT, "authors": "[]", "category": "cs.CL"} for a in ids}

    async def explain(title, abstract, arxiv_id=None):
        made.append("explain")
        return Generation("success", "In short, it looks things up.", "model-a")

    async def generate(arxiv_id, title, abstract):
        made.append("briefing")
        return "insufficient", {}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", meta)
    monkeypatch.setattr(abstract_svc, "is_truncated", lambda a: False)
    monkeypatch.setattr(groq_svc, "explain_paper_result", explain)
    monkeypatch.setattr(groq_svc, "explanation_models", lambda: ("model-a",))
    monkeypatch.setattr(briefing_svc, "get_or_generate", generate)
    monkeypatch.setattr(paper_source_svc, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(features, "active", lambda name: True)
    monkeypatch.setattr(features, "visible", lambda name, request: True)
    return made


@pytest.mark.parametrize("path", ["explain?v=2", "explain?v=1", "briefing"])
async def test_an_unknown_browser_waits_and_costs_no_call(calls, path):
    async with client() as c:
        first = await c.get(f"/api/papers/{PID}/{path}")
        second = await c.get(f"/api/papers/{PID}/{path}{'&' if '?' in path else '?'}again=1")
    assert "data-wait-reader" in first.text and "again=1" in first.text
    assert second.status_code == 200 and second.text == ""      # never a second slot: no loop
    assert calls == []


async def test_a_confirmed_reader_gets_it_written_and_then_everyone_reads_it(calls):
    async with client(confirmed=True) as c:
        assert "it looks things up" in (await c.get(f"/api/papers/{PID}/explain?v=2&again=1")).text
        await c.get(f"/api/papers/{PID}/briefing")
    assert calls == ["explain", "briefing"]
    async with client() as c:
        r = await c.get(f"/api/papers/{PID}/explain?v=2")
    assert "it looks things up" in r.text and "data-wait-reader" not in r.text
    assert calls == ["explain", "briefing"]


async def test_a_stored_briefing_is_shown_to_an_unknown_browser(calls, monkeypatch):
    monkeypatch.setattr(briefing_svc, "stored", AsyncMock(return_value=("insufficient", {})))
    async with client() as c:
        assert (await c.get(f"/api/papers/{PID}/briefing")).text == ""
    assert calls == []


async def test_the_nightly_check_never_rewrites_and_is_not_kept(monkeypatch):
    await db.init_db()
    monkeypatch.setattr(ops_digest, "count", lambda *a, **k: None)     # shared with other tests
    seen = []

    async def run(q, kind="reader", use_rewrite=True):
        seen.append(use_rewrite)
        return [], {}
    kept = []
    monkeypatch.setattr(search_router, "run_search", run)
    monkeypatch.setattr(search_cache, "put", lambda q, p, m: kept.append(q))
    monkeypatch.setattr(analytics, "log_search", AsyncMock())
    for ua in ("researchit-search-check/1", BROWSER):
        async with client(ua=ua) as c:
            r = await c.get("/search", params={"q": "allowance test"}, headers={"HX-Request": "true"})
            assert r.status_code == 200
    assert seen == [False, True] and kept == ["allowance test"]


# ── running out is not an outage ─────────────────────────────────────────────

@pytest.fixture
def chain(monkeypatch):
    monkeypatch.setattr(config, "GROQ_MODELS", ["a", "b"])
    monkeypatch.setattr(groq_svc, "_benched", {})
    monkeypatch.setattr(groq_svc, "_windows", {})
    served = ["a", "b"]
    monkeypatch.setattr(groq_svc, "_get_client", lambda: SimpleNamespace(models=SimpleNamespace(
        list=lambda timeout=None: SimpleNamespace(data=[SimpleNamespace(id=m) for m in served]))))
    return served


def test_a_used_up_allowance_is_ok_but_a_retired_chain_is_not(chain):
    for m in ("a", "b"):
        groq_svc._bench(m, 300, "rate limited")
    r = groq_svc.probe_models()
    assert (r["status"], r["rate_limited"], r["primary_available"], r["active"]) == ("ok", True, True, None)
    chain.clear()                                   # Groq stopped listing both
    r = groq_svc.probe_models()
    assert (r["status"], r["rate_limited"]) == ("error", False)


def test_background_work_leaves_half_for_readers(chain):
    assert groq_svc.room_for_background()           # not called yet: unknown is allowed
    now = time.time()
    groq_svc._windows["a"] = {"requests_limit": 100, "requests_left": 80, "at": now}
    assert groq_svc.room_for_background()
    groq_svc._windows["a"] = {"requests_limit": 100, "requests_left": 40, "at": now}
    assert not groq_svc.room_for_background()
    groq_svc._windows["a"]["at"] = now - 6 * 3600   # 25 have come back since
    assert groq_svc.room_for_background()
    for m in ("a", "b"):
        groq_svc._bench(m, 300, "rate limited")
    assert not groq_svc.room_for_background()


async def test_the_prewarm_stops_at_the_reserve(calls, monkeypatch):
    monkeypatch.setattr(plain_prewarm, "SPACING_S", 0)
    monkeypatch.setattr(plain_prewarm, "candidates", AsyncMock(return_value=[PID]))
    monkeypatch.setattr(groq_svc, "room_for_background", lambda: False)
    assert await plain_prewarm.run_once() == 0
    assert calls == []
