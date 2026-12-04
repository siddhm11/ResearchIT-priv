"""
Digest and reading lists show paper figures (2026-12-04). Both read only
figures already saved (card_data); nothing is fetched while the page renders.
"""
import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import card_data
from app.main import app
from app.routers import digest as digest_router


def test_the_digest_is_dressed_with_figures_and_interest_colours(monkeypatch):
    async def enrich(papers, request=None):
        return [{**p, "card_figure": {"url": f"/fig/{p['arxiv_id']}/0-abcdef12.webp", "w": 800, "h": 600}}
                for p in papers]
    monkeypatch.setattr(card_data, "enrich", enrich)
    digest = {"sections": [
        {"label": "Agents", "cluster_id": 3, "source": "digest_cluster_3",
         "papers": [{"arxiv_id": "2612.00001", "title": "A"}, {"arxiv_id": "2612.00002", "title": "B"}]},
        {"label": "Most upvoted", "cluster_id": None, "source": "digest_week",
         "papers": [{"arxiv_id": "2612.00003", "title": "C"}]}]}
    out = asyncio.run(digest_router._dress(digest, None))
    a, b = out["sections"]
    assert [p["arxiv_id"] for p in a["papers"]] == ["2612.00001", "2612.00002"]   # order kept
    assert a["papers"][0]["card_figure"]["url"].startswith("/fig/2612.00001/")
    assert a["tone"] >= 0 and b["tone"] == -1 and (a["key"], b["key"]) == ("s0", "s1")


def test_a_failed_dressing_keeps_the_plain_digest(monkeypatch):
    async def boom(papers, request=None):
        raise RuntimeError("store down")
    monkeypatch.setattr(card_data, "enrich", boom)
    digest = {"sections": [{"label": "X", "cluster_id": 1, "papers": [{"arxiv_id": "2612.00001"}]}]}
    assert asyncio.run(digest_router._dress(digest, None))["sections"][0]["papers"] == [{"arxiv_id": "2612.00001"}]


def test_reading_lists_show_a_strip_of_figures(monkeypatch):
    async def add_figures(rows, request=None):
        for i, r in enumerate(rows):
            r["card_figure"] = {"url": f"/fig/{r['arxiv_id']}/0-abcdef12.webp"} if i % 2 == 0 else None
    monkeypatch.setattr(card_data, "add_figures", add_figures)
    with TestClient(app) as c:
        html = c.get("/collections").text
    assert 'class="coll-covers n' in html and 'class="coll-cover"><img src="/fig/' in html
