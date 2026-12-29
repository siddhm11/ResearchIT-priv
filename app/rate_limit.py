"""
In-process per-client rate limiting for the expensive endpoints.

What this protects
------------------
Not CPU, primarily. The binding resource is the Groq free-tier quota: it is a
single shared bucket, /search and /api/search/summary both draw on it, and one
crawler can drain it in minutes. When it is gone, query rewriting and overviews
fail for every real user. Qdrant quotas have the same shape, and the
Space has 2 vCPU to absorb any of it.

So the limits below are deliberately generous -- they are sized to stop
automated traffic, not to shape human behaviour.

Why hand-rolled
---------------
CLAUDE.md rules out Redis at this scale and sanctions in-process state, and
run.py starts a single uvicorn worker with no `workers` argument, so one
process sees every request and these counters are complete rather than
approximate. Adding slowapi would also be a new dependency for ~60 lines.

Identifying the client is the risky part
----------------------------------------
A Space runs behind Hugging Face's proxy, so `request.client.host` is the
proxy, not the visitor. Keyed on that, every visitor in the world shares one
bucket and the limiter locks out the entire user base the moment it trips --
strictly worse than no limiter at all.

Two things contain that risk:

  1. Everything fails OPEN. No X-Forwarded-For, a malformed header, an
     unexpected exception -- the request is allowed. A limiter that cannot
     identify clients must do nothing, not guess.
  2. GET /healthz/client echoes exactly what the limiter derived, so the
     assumption is checkable against the deployed Space with one curl instead
     of being taken on trust.

Verify after deploying, before relying on this:

    curl https://siddhm11-researchit.hf.space/healthz/client

`client_key` should differ between two networks. If it is identical everywhere,
the proxy is not forwarding the client address; set RATE_LIMIT_ENABLED=0 until
that is understood.
"""
from __future__ import annotations

import time
from collections import deque

from app import config

# path prefix -> (max requests, window seconds)
#
# /search            BGE-M3 encode + Qdrant fanout + cross-encoder + Groq rewrite
# /api/search/summary  a Groq completion per call, the most quota-hungry path
# /api/recommendations K medoid queries + rerank; paginates, so it needs headroom
# /api/space/search  the 3D map's search: the same pipeline as /search, Groq
#                    rewrite included, and open while SPACE_SERVICE_TOKEN is unset
# /api/space         the map's cheap vector reads (locate, similarity, neighbours)
#
# The map calls /api/space from its own server and forwards no visitor address,
# so its readers share the limit of whichever address that server calls from.
# Hence /api/space/search matches /search and the cheap reads get four times
# that. These limits cap bursts from one address, not a day's Groq use; the
# token is what keeps strangers out. Rules are tried in order, so the specific
# path comes before its prefix.
#
# Everything else is unlimited, deliberately. /healthz/* must stay reachable or
# the keepalive workflow starts failing, and "/" is cheap and is what any
# platform-level probe would hit -- throttling it risks the Space's own health.
LIMITS: dict[str, tuple[int, int]] = {
    "/api/recommendations": (60, 60),
    "/api/search/summary": (20, 60),
    "/search": (30, 60),
    # Figures: generous for people scrolling, a wall for a scraper. A paper
    # page shows up to 24, and one campus NAT can be many readers. Serving a
    # cached figure is a file read; fetching from arXiv has its own pacer.
    "/fig": (600, 60),
    "/api/ui-event": (60, 60),
    "/api/space/search": (30, 60),
    # Library links (app/routers/library.py): a person opens or makes one now
    # and then; anything faster is someone guessing tokens.
    "/l": (20, 60),
    "/api/library-link": (10, 60),
    "/api/space": (120, 60),
    # The agent API: a flood guard only. Its real budgets live in
    # app/agent_api.py, per tool and per client, because hosted clients
    # (Claude.ai, ChatGPT) reach us from one shared address range.
    "/v1": (600, 60),
    "/mcp": (600, 60),
}

# Bound the memory. Each key holds at most `max requests` timestamps, so the
# worst case is roughly MAX_KEYS * 60 floats -- a few MB at this cap.
# Per-paper routes carry the paper id in the middle of the path
# (/api/papers/2609.31507/explain), which a prefix can't express: a rule for
# "/api/papers" would throttle Save and Pass too. These match the path's end,
# under /api/papers/, and each suffix gets one budget across all papers. Each
# one can spend model quota or an outside request, which is what they guard.
#
# Sized for a shared network: a university or office NAT puts many readers
# behind one address. The fragments that load with every paper page are mostly
# cache reads (their generation is paced and budgeted elsewhere), so they get
# room; Ask spends a model call on every free-form question.
PAPER_SUFFIX_LIMITS: dict[str, tuple[int, int]] = {
    "/explain": (60, 60),
    "/code": (60, 60),
    "/briefing": (60, 60),
    "/near": (60, 60),
    "/report": (10, 60),
    "/ask": (20, 60),
}

MAX_KEYS = 10_000

_hits: dict[tuple[str, str], deque[float]] = {}
_last_sweep = 0.0
_SWEEP_EVERY = 300.0


def client_key(request) -> str | None:
    """Best-effort stable identifier for the caller, or None if unknown.

    Returns the rightmost X-Forwarded-For entry: Hugging Face's proxy appends
    the address it saw and passes everything to its left through from the
    client. Measured 7 Nov 2026 via /healthz/client, a request sending
    `X-Forwarded-For: 1.2.3.4` and `X-Real-IP: 9.9.9.9` arrived with both
    intact and the real address appended to XFF only. Keying on the leftmost
    entry let one header buy a fresh bucket per request (audit F10), and
    X-Real-IP is ignored for the same reason.
    """
    try:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            last = xff.split(",")[-1].strip()
            if last:
                return last
        client = request.client
        return client.host if client and client.host else None
    except Exception:
        return None


def _rule_for(path: str) -> tuple[str, int, int] | None:
    if path.startswith("/api/papers/"):
        for suffix, (limit, window) in PAPER_SUFFIX_LIMITS.items():
            if path.endswith(suffix):
                return f"/api/papers/*{suffix}", limit, window
    for prefix, (limit, window) in LIMITS.items():
        if path == prefix or path.startswith(prefix + "/") or path.startswith(prefix + "?"):
            return prefix, limit, window
    return None


def _sweep(now: float) -> None:
    """Drop buckets nothing has touched recently, and hard-cap the dict."""
    global _last_sweep
    if now - _last_sweep < _SWEEP_EVERY:
        return
    _last_sweep = now
    stale = [k for k, dq in _hits.items() if not dq or now - dq[-1] > 3600]
    for k in stale:
        _hits.pop(k, None)
    if len(_hits) > MAX_KEYS:
        # Evict least-recently-active first.
        for k in sorted(_hits, key=lambda k: _hits[k][-1] if _hits[k] else 0.0)[
                :len(_hits) - MAX_KEYS]:
            _hits.pop(k, None)


def check(path: str, key: str | None) -> tuple[bool, int]:
    """Return (allowed, retry_after_seconds).

    Never raises: an unknown key or an unlimited path is always allowed.
    """
    if not config.RATE_LIMIT_ENABLED or key is None:
        return True, 0
    rule = _rule_for(path)
    if rule is None:
        return True, 0
    prefix, limit, window = rule

    now = time.monotonic()
    _sweep(now)

    dq = _hits.setdefault((prefix, key), deque())
    cutoff = now - window
    while dq and dq[0] < cutoff:
        dq.popleft()

    if len(dq) >= limit:
        # Oldest hit in the window governs when a slot frees up.
        return False, max(1, int(window - (now - dq[0])) + 1)

    dq.append(now)
    return True, 0


def stats() -> dict:
    """Snapshot for the health endpoint."""
    return {
        "enabled": config.RATE_LIMIT_ENABLED,
        "limits": {**{p: {"requests": l, "per_seconds": w} for p, (l, w) in LIMITS.items()},
                   **{f"/api/papers/*{s}": {"requests": l, "per_seconds": w}
                      for s, (l, w) in PAPER_SUFFIX_LIMITS.items()}},
        "tracked_keys": len(_hits),
    }


def reset() -> None:
    """Clear all buckets. Tests only."""
    _hits.clear()
    global _last_sweep
    _last_sweep = 0.0
