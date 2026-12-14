"""
The search page before a search (doc 06, 2026-12-13).

/search without a query was a box and four example links over an empty page,
and the owner's words for it were "I don't know what to search". It is now
somewhere to start from:

    a field         eight fields with two searches each (FIELDS)
    this week       the most upvoted papers, as on /trending
    reading lists   four of the hand-picked lists

The starters were each run on the live site on 13 Dec 2026 and open on papers
about the thing named. The week's papers are a ranked surface, so they carry
query_id, position, propensity and policy_id and are written to the exposure
log (§3.11); a crawler gets the same page with no row and no cookie.

Starters kept ready (SEARCH_STARTERS_WARM, default on)
------------------------------------------------------
A search nobody ran in the last ten minutes took 7.4-11.2 s on the live site
(21 searches, 13 Dec 2026). That is a poor answer to a link we put on the page
ourselves, so a background loop runs each starter once a day, exactly as
/search would, and keeps its results in app/search_cache.py until the next
run. Results change only when papers arrive (daily), so a day old is current
enough. It gives way to readers: one search at a time, only once the models
have been idle for IDLE_S. Cost: 16 searches a day, at most one Groq rewrite
each. A crawler following a starter link is answered from memory.
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid

from app import bots, collections_svc, compute_pool, config, db, embed_svc, errors, search_cache, trending_shelf
from app.config import COOKIE_MAX_AGE, COOKIE_NAME
from app.templates_env import templates

SOURCE = "search_start"
POLICY = "search_start_v1"
N_WEEK = 4
# One per broad direction; the rest are a click away on /collections.
LISTS = ("agents-tools", "rag-retrieval", "diffusion-vision", "scaling-architecture")

# (drawing in partials/area_art.html, name, two searches)
FIELDS: tuple[tuple[str, str, tuple[str, str]], ...] = (
    ("nlp", "Language models", ("retrieval augmented generation", "LoRA fine-tuning")),
    ("cv", "Computer vision", ("3D gaussian splatting", "denoising diffusion models")),
    ("robotics", "Robotics", ("vision-language-action models", "robot learning from demonstrations survey")),
    ("ml", "Machine learning", ("graph neural networks survey", "deep reinforcement learning survey")),
    ("astro", "Astrophysics", ("early galaxies seen by James Webb", "gravitational waves from neutron star mergers")),
    ("quant_ph", "Quantum computing", ("quantum error correction with the surface code",
                                       "quantum advantage with random circuits")),
    ("math", "Mathematics", ("optimal transport introduction", "language models for theorem proving")),
    ("bio", "Biology", ("protein language models", "single-cell foundation models")),
)
STARTERS: tuple[str, ...] = tuple(q for _key, _name, searches in FIELDS for q in searches)


# ── The page ─────────────────────────────────────────────────────────────────

async def _week(user_id: str | None, reader: str | None) -> list[dict]:
    """The week's most upvoted papers this reader hasn't saved or passed on."""
    decided: set[str] = set()
    if reader and user_id:
        decided = {r["paper_id"] for r in await db.get_current_feedback(user_id)}
    papers = trending_shelf.week_top(N_WEEK, exclude=decided)
    query_id = str(uuid.uuid4())
    exposures = []
    for i, p in enumerate(papers):
        p.update(query_id=query_id, position=i, propensity=1.0, policy_id=POLICY, ranker_version=POLICY,
                 candidate_source=trending_shelf.CANDIDATE_SOURCE, cluster_id=None)
        exposures.append({"user_id": reader, "paper_id": p["arxiv_id"], "query_id": query_id, "position": i,
                          "tier": None, "candidate_source": p["candidate_source"], "cluster_id": None,
                          "propensity": 1.0, "policy_id": POLICY})
    if reader and exposures:
        try:
            await db.record_exposures(exposures)
        except Exception as e:  # pragma: no cover - analytics must not cost the page
            errors.report("search_start", "exposure write failed", e)
    return papers


async def _lists(request) -> tuple[list[dict], int]:
    """(the lists shown, each with one figure when one is ready; how many there are)."""
    from app.routers.collections import list_covers
    everything = collections_svc.load_all()
    chosen = [c for c in (collections_svc.get(slug) for slug in LISTS) if c] or everything[:len(LISTS)]
    covers = await list_covers(chosen, request)
    return [{**c, "cover": next(iter(covers[c["slug"]]), None),
             "line": c["blurb"].split(". ")[0].rstrip(".") + "." if c["blurb"] else ""}     # its first sentence
            for c in chosen], len(everything)


async def render(request, user_id: str | None):
    """The page. Every section but the fields is left out when it has nothing to show."""
    from app import card_data
    reader = None if bots.is_bot(request) else (user_id or str(uuid.uuid4()))
    papers = await _week(user_id, reader)
    await card_data.add_figures(papers, request)
    lists, n_lists = await _lists(request)
    resp = templates.TemplateResponse(request, "search_start.html", {
        "fields": FIELDS, "papers": papers, "source": SOURCE, "window": trending_shelf.window(),
        "lists": lists, "n_lists": n_lists})
    if reader:
        resp.set_cookie(COOKIE_NAME, reader, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


# ── Starters kept ready ──────────────────────────────────────────────────────

START_DELAY_S = 120.0       # after a restart, let the warm-ups and first readers through
TICK_S = 10.0
IDLE_S = 10.0               # no model work for this long before a starter runs
KEEP_S = 26 * 3600.0
REFRESH_BELOW_S = 2 * 3600.0    # run again with this much life left, so about every 24 h
RETRY_S = 3 * 3600.0        # a starter that failed or lost a retrieval arm waits this long

_attempted: dict[str, float] = {}
_state: dict = {"loop": "off", "runs": 0, "failed": 0, "last_at": None, "last_ms": None}
_task: asyncio.Task | None = None
_now = time.monotonic


def enabled() -> bool:
    return (os.getenv("SEARCH_STARTERS_WARM", "1").strip().lower() not in ("0", "off", "false", "no")
            and config.SEARCH_CACHE_TTL_S > 0)


def due() -> str | None:
    """The next starter to run: not held for long enough, and not tried lately."""
    for q in STARTERS:
        if search_cache.remaining(q) < REFRESH_BELOW_S and _now() - _attempted.get(q, -RETRY_S) >= RETRY_S:
            return q
    return None


async def run_next() -> str | None:
    """Run one due starter if the server is quiet. Returns the query it ran."""
    if embed_svc._model is None or compute_pool.idle_s() < IDLE_S:
        return None
    q = due()
    if q is None:
        return None
    from app.routers.search import run_search
    _attempted[q] = _now()
    papers, meta = await run_search(q, kind="starter")
    _state.update(last_at=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), last_ms=meta.get("total_time_ms"))
    if papers and meta.get("retrieval_mode") == "hybrid":
        search_cache.put(q, papers, meta, ttl=KEEP_S)
        _state["runs"] += 1
    else:
        # One retrieval arm was missing: not worth a day. What is held stays.
        _state["failed"] += 1
    return q


async def _loop() -> None:
    _state["loop"] = "running"
    await asyncio.sleep(START_DELAY_S)
    while True:
        try:
            await run_next()
        except Exception as e:                       # one bad starter never stops the loop
            _state["failed"] += 1
            errors.report("search_start", "keeping a starter search ready failed", e)
        await asyncio.sleep(TICK_S)


async def start() -> None:
    global _task
    if enabled() and _task is None:
        _task = asyncio.create_task(_loop(), name="search-starters")


async def stop() -> None:
    global _task
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
    _task = None
    _state["loop"] = "off"


def status() -> dict:
    return {**_state, "starters": len(STARTERS), "ready": sum(search_cache.remaining(q) > 0 for q in STARTERS)}
