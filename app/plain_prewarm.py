"""
"In plain terms" written ahead for the papers new readers see first (audit F21).

Cards show a plain-language line only when one is already stored (card_data
reads the cache, never generates), and one was written only when somebody
opened the paper. So a new reader's first feed, made of papers nobody had
opened yet, fell back to abstracts. Every INTERVAL_S this writes lines for:

    the first page of each area's starter list (what onboarding serves first)
    the week's trending papers, strongest first

Skips papers already explained under any configured model, uses the full
abstract when it can be had (as the paper page does), and stops at DAILY_MAX
lines a day (PLAIN_PREWARM_DAILY; 0 turns it off) and after three failed calls
in a row, so Groq's free daily quota stays for readers, and pauses
while half a model's daily requests are gone (groq_svc.room_for_background). Lines are stored with
db.save_explanation, content-addressed and replicated like the paper page's.

The same cap also pays for one-sentence takeaways (app/takeaways.py), the line
the list feed shows under a title: first for papers a reader is about to be
shown (queue_takeaways, called when the feed ranks a pool), then for the
starter lists above. Trending cards carry Hugging Face's summary instead.
"""
from __future__ import annotations

import asyncio
import os
import time
from collections import deque

from app import abstract_svc, ai_usage, db, features, groq_svc, takeaways, turso_svc

INTERVAL_S = int(os.getenv("PLAIN_PREWARM_INTERVAL_S", "21600"))
DAILY_MAX = int(os.getenv("PLAIN_PREWARM_DAILY", "150"))
FIRST_DELAY_S = int(os.getenv("PLAIN_PREWARM_FIRST_DELAY_S", "300"))
STARTER_FIRST_PAGE = 6
TRENDING_TOP = 40
# One line is ~1k tokens with a full abstract; Groq's free tier allows 8,000
# tokens a minute per model, shared with readers' searches. 12 s apart keeps
# the warm-up near 5k a minute (it used to hit the limit at 2 s).
SPACING_S = float(os.getenv("PLAIN_PREWARM_SPACING_S", "12"))

# Papers queued per ranked pool: the next two pages of ten.
READ_AHEAD = 20
QUEUE_MAX = 60

_task: asyncio.Task | None = None
_wake: asyncio.Event | None = None
_queue: deque[str] = deque(maxlen=QUEUE_MAX)       # full: the oldest drop out
_state: dict = {"day": "", "written": 0, "last_run": None, "last_written": 0, "status": "not started"}


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _left() -> int:
    if _state["day"] != _today():
        _state.update(day=_today(), written=0)
    return max(0, DAILY_MAX - _state["written"])


def queue_takeaways(arxiv_ids: list[str]) -> None:
    """Ask for takeaways of papers about to be shown. Never waits, never calls
    a model itself. The caller keeps crawlers out (CLAUDE.md §3.11)."""
    if DAILY_MAX <= 0 or features.mode("FEED_LIST") == "off":
        return
    for aid in arxiv_ids:
        if aid and aid not in _queue:
            _queue.append(aid)
    if _wake is not None and _queue:
        _wake.set()


async def starters() -> list[str]:
    """The first page of each area's starter list, area by area."""
    from app import discovery_svc
    from app.config import CATEGORY_GROUPS, expand_category_groups
    out: list[str] = []
    for key in CATEGORY_GROUPS:
        try:
            papers = await discovery_svc.starter_papers({key: expand_category_groups([key])}, limit=12)
        except Exception as e:          # one area's list costs only its own lines
            print(f"[plain_prewarm] starter list {key} unavailable: {e}")
            continue
        out += [p["arxiv_id"] for p in papers[:STARTER_FIRST_PAGE] if p.get("arxiv_id")]
    return list(dict.fromkeys(out))


async def candidates() -> list[str]:
    """Starter first pages, area by area, then trending papers by strength."""
    from app import trending_shelf
    out = await starters()
    trending = sorted(trending_shelf.trending_now().items(), key=lambda kv: -kv[1]["strength"])
    out += [aid for aid, _ in trending[:TRENDING_TOP]]
    return list(dict.fromkeys(out))


async def _explained(arxiv_id: str, abstract: str) -> bool:
    for model in groq_svc.explanation_models():
        if await db.get_explanation(groq_svc.explain_cache_key(arxiv_id, abstract, model=model)) is not None:
            return True
    return False


async def _full_abstract(arxiv_id: str, abstract: str) -> str:
    if abstract_svc.is_truncated(abstract):
        full = await abstract_svc.ensure(arxiv_id, timeout=4.0)
        if full and len(full) > len(abstract):
            return full
    return abstract


async def write_takeaways(ids: list[str]) -> int:
    """Takeaways for whichever of `ids` have none yet. Returns how many were written.
    A declined one still spent a call, so it counts against the day too."""
    ids = [a for a in ids if await takeaways.wanted(a)]
    meta = await turso_svc.fetch_metadata_batch(ids) if ids and _left() > 0 else {}
    written, failures = 0, 0
    for aid in ids:
        if _left() <= 0 or failures >= 3 or not groq_svc.room_for_background():
            break
        paper = meta.get(aid)
        if not paper or not paper.get("abstract"):
            continue
        abstract = await _full_abstract(aid, paper["abstract"])
        if abstract_svc.is_truncated(abstract):
            continue                        # half an abstract may lack the finding
        outcome = await takeaways.write_and_store(aid, paper.get("title") or "", abstract)
        failures = failures + 1 if outcome == "failed" else 0
        if outcome != "failed":
            _state["written"] += 1
        written += outcome == "written"
        await asyncio.sleep(SPACING_S)
    _state["takeaways"] = _state.get("takeaways", 0) + written
    return written


async def drain() -> int:
    """Write takeaways for everything queued."""
    written = 0
    while _queue and _left() > 0:
        ids = list(_queue)
        _queue.clear()
        written += await write_takeaways(ids)
    return written


async def run_once() -> int:
    """One pass. Returns lines written."""
    if _left() <= 0:
        _state["status"] = "daily cap reached"
        return 0
    ids = await candidates()
    meta = await turso_svc.fetch_metadata_batch(ids) if ids else {}
    written, failures = 0, 0
    for aid in ids:
        if _left() <= 0 or failures >= 3 or not groq_svc.room_for_background():
            break
        paper = meta.get(aid)
        if not paper or not paper.get("abstract"):
            continue
        abstract = await _full_abstract(aid, paper["abstract"])
        if await _explained(aid, abstract):
            continue
        generated = await groq_svc.explain_paper_result(paper.get("title") or "", abstract, aid)
        if generated.text and generated.model:
            key = groq_svc.explain_cache_key(aid, abstract, model=generated.model)
            await db.save_explanation(key, aid, generated.text, generated.model)
            written += 1
            failures = 0
            _state["written"] += 1
            ai_usage.count("explain", "prewarmed")
        else:
            failures += 1
        await asyncio.sleep(SPACING_S)
    _state.update(last_run=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), last_written=written,
                  status="stopped after failures" if failures >= 3 else "done")
    print(f"[plain_prewarm] wrote {written} plain-language lines ({_state['written']} today)")
    return written


async def _loop() -> None:
    """A full pass every INTERVAL_S; between passes, whatever the feed queues."""
    from app import errors
    global _wake
    _wake = asyncio.Event()
    await asyncio.sleep(FIRST_DELAY_S)
    next_pass = 0.0
    while True:
        _wake.clear()
        try:
            await drain()
            if time.monotonic() >= next_pass:
                next_pass = time.monotonic() + INTERVAL_S
                if features.mode("FEED_LIST") != "off":
                    await write_takeaways(await starters())
                await run_once()
        except Exception as e:
            errors.report("plain_prewarm", "pass failed", e)
        try:
            await asyncio.wait_for(_wake.wait(), timeout=max(1.0, next_pass - time.monotonic()))
        except asyncio.TimeoutError:
            pass


async def start() -> None:
    global _task
    if DAILY_MAX <= 0:
        _state["status"] = "off"
        return
    if _task is None:
        _state["status"] = "scheduled"
        _task = asyncio.create_task(_loop(), name="plain-prewarm")


async def stop() -> None:
    global _task
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
        _task = None


def stats() -> dict:
    return {**_state, "queued": len(_queue), "daily_max": DAILY_MAX, "left_today": _left()}
