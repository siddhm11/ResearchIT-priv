"""
The agent API: ResearchIT as a read-only research tool for AI agents (doc 06,
2026-12-05). One set of async functions; `/v1` (app/routers/agent_v1.py) and
the MCP server at `/mcp` (app/mcp_server.py) are thin skins over them, so the
limits, the admission gate, the counters and the output rules exist once.

Rules, from CLAUDE.md §3.11 and the doc 06 entry:
  - Never a Groq call. Search runs with the rewriter off; nothing here writes
    or asks for an overview, summary or briefing. Agent-supplied text never
    reaches a model.
  - Local inference (BGE-M3, the cross-encoder) only for `search`, behind a
    gate that gives way to readers: one agent search at a time, and none
    while a reader's job is queued on the single inference worker.
  - No cookie, no reader state, no interactions, exposures or search_log rows.
    Use is counted in ops_daily only: tool, outcome, client name. No query
    text, no addresses.
  - Agents may READ the reader search cache (free, and better: those results
    had the rewrite) but never write to it; their own results live in a
    separate cache here.
  - Links carry no qid: a click from a chat is a plain paper view, never a
    ranked click with an invented propensity.
  - Paper text is third-party data. It is returned only in data fields, with
    control, zero-width and bidi characters removed.
  - No arXiv fallback and no fetch scheduling: an unknown id is an answer,
    not an outside request.
"""
from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import os
import re
import time
from collections import OrderedDict, deque

from app import config, features

SWITCH = "AGENT_API"


def enabled() -> bool:
    """On unless AGENT_API says otherwise: the switch is an off switch."""
    return features.mode(SWITCH) != "off" if os.getenv(SWITCH) is not None else True

# ── Limits ───────────────────────────────────────────────────────────────────
# Searches are the costly call (they share the readers' one inference worker);
# the other tools are memory or Qdrant reads. Hosted clients reach us from one
# shared range (Claude.ai: Anthropic's outbound 160.79.104.0/21 and 153.61.208.0/20, no end-user address
# forwarded), so they share one larger "broker" budget instead of one small
# per-address bucket for every user in the world. The gate below protects the
# CPU whatever a budget says.


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


SEARCH_PER_MIN = _env_int("AGENT_SEARCH_PER_MIN", 10)
SEARCH_PER_DAY = _env_int("AGENT_SEARCH_PER_DAY", 500)
# Measured on the Space 6 Dec 2026: agent searches run one at a time behind
# the gate, ~5.3 s each, so the server's ceiling is ~12 a minute whatever the
# budgets say (three back-to-back streams got 12.1/min, the rest 503 Busy).
# Saturated, readers' searches went 4.7 s -> 6.1 s median, p90 5.1 -> 7.7-9.1 s.
# 20 a minute for a broker is above that ceiling: the gate, not the budget, is
# what protects readers.
BROKER_SEARCH_PER_MIN = _env_int("AGENT_BROKER_SEARCH_PER_MIN", 20)
BROKER_SEARCH_PER_DAY = _env_int("AGENT_BROKER_SEARCH_PER_DAY", 5000)
CALLS_PER_MIN = _env_int("AGENT_CALLS_PER_MIN", 120)          # every other tool
BROKER_CALLS_PER_MIN = _env_int("AGENT_BROKER_CALLS_PER_MIN", 600)
MAX_PENDING = _env_int("AGENT_MAX_PENDING", 0)                # reader jobs tolerated in the pool
GATE_WAIT_S = float(os.getenv("AGENT_GATE_WAIT_S", "6"))      # wait this long for a free worker
SEARCH_TIMEOUT_S = float(os.getenv("AGENT_SEARCH_TIMEOUT_S", "20"))

BROKER_NETS = tuple(ipaddress.ip_network(n) for n in
                    os.getenv("AGENT_BROKER_CIDRS", "160.79.104.0/21,153.61.208.0/20").split(",") if n.strip())
# User agents and MCP clientInfo names of hosted brokers, lowercased.
_BROKER_NAMES = (("claude-user", "claude"), ("anthropic", "claude"), ("claude-ai", "claude"),
                 ("claudeai", "claude"), ("chatgpt-user", "chatgpt"), ("openai", "chatgpt"))

MAX_KEYS = 10_000
_minute: OrderedDict[tuple[str, str], deque] = OrderedDict()
_day: dict[tuple[str, str, str], int] = {}
_gate = asyncio.Semaphore(1)


class AgentError(Exception):
    """An answer the agent should read: what went wrong and what to do."""
    status = 400
    code = "bad_request"

    def __init__(self, message: str, retry_after: int = 0):
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after

    def as_json(self) -> dict:
        out = {"error": self.code, "message": self.message}
        if self.retry_after:
            out["retry_after"] = self.retry_after
        return out


class BadInput(AgentError):
    status, code = 422, "bad_input"


class NotFound(AgentError):
    status, code = 404, "not_found"


class Unavailable(AgentError):
    status, code = 503, "unavailable"


class RateLimited(AgentError):
    status, code = 429, "rate_limited"


class Busy(AgentError):
    status, code = 503, "busy"


class Caller:
    """Who is calling, for limits and counters. Never stored."""

    def __init__(self, key: str, broker: str | None, client: str, surface: str):
        self.key, self.broker, self.client, self.surface = key, broker, client, surface


# Directory crawlers, health checkers and scanners name themselves like this
# ("glimind-probe", "mcpbeat", "posthog-mcp-registry-probe"); after the MCP
# Registry listing they made nearly every connection. Such a name is kept as
# it is, never mapped to an app it happens to contain ("mcp4copilot-probe").
_BOTLIKE = re.compile(r"probe|bot|crawl|scan|check|verif|index|director|registry|catalog|census|survey|"
                      r"monitor|health|liveness|harness|collector|tracker|snapshot|sync|watch|beat|audit|"
                      r"grader|enrich|inventory|observ|radar|sentinel|stats|rank|test")
# Apps a person uses, as client_name labels them.
APPS = frozenset({"claude", "chatgpt", "cursor", "claude-code", "windsurf", "cline", "vscode", "goose",
                  "zed", "codex", "copilot", "gemini", "inspector", "continue", "librechat", "raycast"})


def client_kind(name: str) -> str:
    """'ours' (our own checks), 'app' (an app a person uses) or 'bot' (anything else)."""
    if name.startswith("researchit"):
        return "ours"
    return "app" if name in APPS else "bot"


def client_name(raw: str | None) -> str:
    """A clientInfo name or user agent, reduced to a short safe label."""
    low = (raw or "").lower()
    botlike = bool(_BOTLIKE.search(low)) and not low.startswith("researchit")
    if not botlike:
        for token, name in _BROKER_NAMES:
            if token in low:
                return name
        for token, name in (("visual studio code", "vscode"), ("claude-code", "claude-code"),
                            ("claude code", "claude-code"), ("cursor", "cursor"), ("windsurf", "windsurf"),
                            ("cline", "cline"), ("vscode", "vscode"), ("goose", "goose"), ("zed", "zed"),
                            ("codex", "codex"), ("copilot", "copilot"), ("gemini", "gemini"),
                            ("inspector", "inspector"), ("librechat", "librechat"), ("raycast", "raycast"),
                            ("smithery", "smithery"), ("langchain", "langchain"), ("llamaindex", "llamaindex"),
                            ("python", "python"), ("node", "node"), ("curl", "curl")):
            if token in low:
                return name
    label = re.sub(r"[^a-z0-9._-]", "", low.split("/")[0])[:32]
    return label or "other"


def caller(ip: str | None, user_agent: str | None, surface: str, mcp_client: str | None = None) -> Caller:
    """The limit key: a known broker's shared bucket, else the address (/64 for IPv6)."""
    ua = (user_agent or "").lower()
    named = client_name(mcp_client or user_agent)
    broker = None
    for token, name in _BROKER_NAMES:
        if token in ua or token in (mcp_client or "").lower():
            broker = name
            break
    addr = None
    try:
        addr = ipaddress.ip_address((ip or "").strip())
    except ValueError:
        pass
    if broker is None and addr is not None and any(addr in n for n in BROKER_NETS):
        broker = "claude"
    if broker:
        return Caller(f"broker:{broker}", broker, named, surface)
    if addr is None:
        key = "unknown"
    elif addr.version == 6:
        key = str(ipaddress.ip_network(f"{addr}/64", strict=False).network_address)
    else:
        key = str(addr)
    return Caller(f"ip:{key}", None, named, surface)


def _today() -> str:
    return datetime.date.today().isoformat()


def _take(bucket: str, who: Caller) -> None:
    """Spend one call from `who`'s budget for `bucket`, or raise RateLimited."""
    if not config.RATE_LIMIT_ENABLED:
        return
    search = bucket == "search"
    per_min = (BROKER_SEARCH_PER_MIN if who.broker else SEARCH_PER_MIN) if search else \
        (BROKER_CALLS_PER_MIN if who.broker else CALLS_PER_MIN)
    now = time.monotonic()
    k = (bucket, who.key)
    dq = _minute.get(k)
    if dq is None:
        dq = _minute[k] = deque()
    _minute.move_to_end(k)
    while len(_minute) > MAX_KEYS:
        _minute.popitem(last=False)
    while dq and dq[0] < now - 60:
        dq.popleft()
    if per_min and len(dq) >= per_min:
        raise RateLimited(f"Too many {bucket} calls: at most {per_min} a minute. Retry in "
                          f"{max(1, int(60 - (now - dq[0])) + 1)} s.",
                          retry_after=max(1, int(60 - (now - dq[0])) + 1))
    if search:
        per_day = BROKER_SEARCH_PER_DAY if who.broker else SEARCH_PER_DAY
        dk = (_today(), bucket, who.key)
        if len(_day) > MAX_KEYS:                                  # a new day, or address spraying
            for old in [x for x in _day if x[0] != dk[0]] or list(_day)[:len(_day) // 2]:
                _day.pop(old, None)
        if per_day and _day.get(dk, 0) >= per_day:
            raise RateLimited(f"Daily search limit reached ({per_day}). It resets at midnight UTC; "
                              "fetch, similar_papers and the other tools still work.", retry_after=3600)
        _day[dk] = _day.get(dk, 0) + 1
    dq.append(now)


def reset() -> None:
    """Forget every budget (tests)."""
    _minute.clear()
    _day.clear()
    _agent_cache.clear()
    _labs_cache.clear()


def _count(who: Caller, tool: str, outcome: str) -> None:
    from app import ops_digest
    ops_digest.count(f"agent:{who.surface}:{tool}:{outcome}")
    ops_digest.count(f"agent_client:{who.client}")


async def call(tool: str, who: Caller, fn, *args, **kw):
    """Run one tool: switch, budget, counters. Raises AgentError for the agent to read."""
    if not enabled():
        raise NotFound("The agent API is switched off.")
    try:
        _take("search" if tool == "search" else "call", who)
        out = await fn(*args, **kw)
    except AgentError as e:
        _count(who, tool, e.code)
        raise
    except Exception as e:                                       # never a traceback to an agent
        print(f"[agent_api] {tool} failed: {type(e).__name__}: {e}")
        _count(who, tool, "error")
        raise Unavailable("Something failed on our side. Try again in a minute.", retry_after=60) from e
    _count(who, tool, "ok")
    return out


# ── Output ───────────────────────────────────────────────────────────────────

_UNSAFE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁠-⁩﻿]")
SNIPPET_CHARS = 300


def clean(text, limit: int | None = None) -> str:
    """Third-party text, safe to put in a data field: no control, zero-width or
    bidi characters, whitespace collapsed, cut at a word when too long."""
    s = " ".join(_UNSAFE.sub("", str(text or "")).split())
    if limit and len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + "…"
    return s


def paper_url(arxiv_id: str) -> str:
    return f"{config.PUBLIC_URL}/p/{arxiv_id}"


def _authors(raw, n: int = 6) -> list[str]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            raw = [a.strip() for a in re.split(r";|, and | and ", raw) if a.strip()]
    names = [clean(a, 80) for a in (raw or []) if a]
    return names[:n] + (["et al."] if len(names) > n else [])


def _date(p: dict) -> str:
    """When the paper first appeared on arXiv, "YYYY-MM", read from its id.

    The stored `published` is arXiv's last-revision date (update_date), so
    "Attention Is All You Need" (1706.03762, v7 in 2023) read as 2023. The id
    is the first-version stamp; the stored date is only a fallback for an id
    that does not parse."""
    from app.local_meta import pub_year_month
    ym = pub_year_month(str(p.get("arxiv_id") or ""))
    if ym:
        return f"{ym[0]:04d}-{ym[1]:02d}"
    return str(p.get("published") or p.get("year") or "")[:10]


def _year(p: dict) -> int | None:
    y = _date(p)[:4]
    return int(y) if y.isdigit() else None


def _categories(p: dict) -> list[str]:
    """Every arXiv code a paper sits in, primary first. Turso rows carry them as
    one string under `arxiv_categories`; `categories` is never set there."""
    raw = p.get("arxiv_categories") or p.get("categories") or []
    cats = [c for c in re.split(r"[\s,]+", raw) if c] if isinstance(raw, str) else [str(c) for c in raw]
    prim = str(p.get("category") or "")
    return ([prim] if prim and prim not in cats else []) + cats


def brief(p: dict, rank: int | None = None) -> dict:
    """One paper in a list: enough to choose, small enough for many."""
    aid = str(p.get("arxiv_id") or "")
    out = {"id": aid, "title": clean(p.get("title"), 300), "url": paper_url(aid),
           "authors": _authors(p.get("authors")), "published": _date(p),
           "category": clean(p.get("category"), 40), "snippet": clean(p.get("abstract"), SNIPPET_CHARS)}
    if rank is not None:
        out["rank"] = rank
    return out


# ── Papers ───────────────────────────────────────────────────────────────────

_ID = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})$")


def paper_id(raw: str) -> str:
    """An arXiv id from an id, versioned id or arxiv.org / ResearchIT link."""
    s = (raw or "").strip()
    m = re.search(r"(?:arxiv\.org/(?:abs|pdf|html)/|/p/|arxiv:\s*)?"
                  r"(\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?(?:\.pdf)?/?$", s,
                  re.IGNORECASE)
    if not m or len(s) > 200:
        raise BadInput(f"'{clean(s, 60)}' is not an arXiv id. Pass an id like 1706.03762 or "
                       "hep-th/9711200, or an arxiv.org link; to find a paper by its title, use search.")
    return m.group(1)


async def _meta(ids: list[str]) -> dict[str, dict]:
    """Metadata from the local sidecar and Turso only, full abstracts overlaid."""
    from app import abstract_svc, turso_svc
    if not ids:
        return {}
    meta = await turso_svc.fetch_metadata_batch(ids)
    found = [meta[i] for i in ids if i in meta]
    return {p["arxiv_id"]: p for p in await abstract_svc.overlay(found)} if found else {}


# ── search ───────────────────────────────────────────────────────────────────

AGENT_CACHE_TTL_S = 600
AGENT_CACHE_MAX = 256
_agent_cache: OrderedDict[str, tuple[float, list[str], dict]] = OrderedDict()
_POOL = 50


async def _ranked_ids(query: str) -> tuple[list[str], dict, str]:
    """Ranked ids (best first, up to 50) for a query, and where they came from."""
    from app import compute_pool, hybrid_search_svc, search_cache
    reader = search_cache.get(query)
    if reader is not None:
        ids = [p.get("arxiv_id") for p in reader.papers] + list(reader.meta.get("more_ids") or [])
        return [i for i in ids if i][:_POOL], dict(reader.meta), "reader_cache"
    k = search_cache.key(query)
    hit = _agent_cache.get(k)
    if hit and hit[0] > time.monotonic():
        _agent_cache.move_to_end(k)
        return list(hit[1]), dict(hit[2]), "agent_cache"

    # Admission: one agent search at a time, and only when no reader job is
    # waiting on the inference worker. A short wait first, then "busy".
    deadline = time.monotonic() + GATE_WAIT_S
    while _gate.locked() or compute_pool.pending() > MAX_PENDING:
        if time.monotonic() >= deadline:
            raise Busy("Your request was fine: ResearchIT's search worker is busy with readers right now. "
                       "Retry this search in about 10 s. fetch and similar_papers do not need the search "
                       "worker and still work.", retry_after=10)
        await asyncio.sleep(0.25)
    async with _gate:
        try:
            ids, meta = await asyncio.wait_for(
                hybrid_search_svc.search(query, limit=25, use_rewrite=False, return_meta=True, kind="agent"),
                timeout=SEARCH_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise Busy("Your request was fine, but the search took too long (the server may be waking "
                       "up). Retry the same search in about 20 s.", retry_after=20) from None
    ids = [i for i in list(ids) + list(meta.get("more_ids") or []) if i][:_POOL]
    if ids:
        _agent_cache[k] = (time.monotonic() + AGENT_CACHE_TTL_S, ids, {"ce_top": meta.get("ce_top")})
        while len(_agent_cache) > AGENT_CACHE_MAX:
            _agent_cache.popitem(last=False)
    return ids, meta, "search"


def _matches(p: dict, since_year: int | None, category: str | None) -> bool:
    if since_year:
        y = _year(p)
        if y is None or y < since_year:
            return False
    if category:
        cats = _categories(p)
        if not any(c == category or c.startswith(category + ".") or c.split(".")[0] == category
                   for c in cats if c):
            return False
    return True


QUERY_MAX_CHARS = 300


async def search(query: str, limit: int = 10, since_year: int | None = None,
                 category: str | None = None) -> dict:
    """Papers for a topic or question, best first."""
    full = clean(query)
    # A long question is cut at a word, not refused: a 327-character LitSearch
    # question used to get a 422 (6 Dec quality comparison).
    q = clean(full, QUERY_MAX_CHARS)
    if len(q) < 2:
        raise BadInput("Pass a query of at least 2 characters, e.g. 'contrastive learning for "
                       "speech'. Keep acronyms as the user wrote them.")
    limit = max(1, min(int(limit or 10), 25))
    if since_year is not None and not (1990 <= int(since_year) <= datetime.date.today().year):
        raise BadInput("since_year must be a year between 1990 and this year.")
    if category is not None:
        category = category.strip()
        if not re.fullmatch(r"[a-z][a-z-]*(?:\.[A-Za-z][A-Za-z-]*)?", category):
            raise BadInput("category is an arXiv code like cs, cs.LG, stat.ML or quant-ph.")
    ids, meta, source = await _ranked_ids(q)
    narrowed = since_year is not None or bool(category)
    pool = ids if narrowed else ids[:limit]
    papers = await _meta(pool)
    rows = [papers[i] for i in pool if i in papers and _matches(papers[i], since_year, category)][:limit]
    ce_top = meta.get("ce_top")
    weak = ce_top is not None and ce_top < config.SEARCH_WEAK_MATCH
    return {
        "query": q,
        "results": [brief(p, rank=n + 1) for n, p in enumerate(rows)],
        "match": "weak" if weak else "ok",
        "note": ("None of these is a close match; the corpus is arXiv research papers. "
                 "Try naming a method, field or question." if weak else
                 "Use fetch for a paper's full abstract and details, similar_papers for work like one.")
                + (f" Your query was cut to its first {QUERY_MAX_CHARS} characters; shorter, specific "
                   "queries work best." if len(full) > len(q) else ""),
        "source": source,
    }


# ── fetch ────────────────────────────────────────────────────────────────────

async def fetch(id: str) -> dict:
    """One paper: full abstract, authors, dates, links, and Hacker News record if any."""
    from app import hn_svc
    aid = paper_id(id)
    p = (await _meta([aid])).get(aid)
    if p is None:
        raise NotFound(f"{aid} is not in ResearchIT's arXiv index (about 2 million papers; "
                       "the newest may take a day to arrive).")
    cats = _categories(p)
    meta = {"authors": _authors(p.get("authors"), n=30), "published": _date(p),
            "updated": str(p.get("published") or "")[:10] or None,
            "primary_category": p.get("category"), "categories": [clean(c, 40) for c in cats][:10],
            "citations": p.get("citation_count") if isinstance(p.get("citation_count"), int) else None,
            "arxiv_url": f"https://arxiv.org/abs/{aid}", "pdf_url": f"https://arxiv.org/pdf/{aid}"}
    block = hn_svc.paper_block(aid) if features.active(hn_svc.SWITCH_PAPER) else None
    if block:
        meta["hacker_news"] = {"people": block.get("people"), "threads": block.get("threads"),
                               "span": block.get("span"), "lasting": bool(block.get("lasting"))}
    return {"id": aid, "title": clean(p.get("title"), 400), "text": clean(p.get("abstract")),
            "url": paper_url(aid), "metadata": meta}


# ── similar_papers ───────────────────────────────────────────────────────────

SIMILAR_POOL = 200


def _year_arg(name: str, value) -> int | None:
    if value is None:
        return None
    if not 1990 <= int(value) <= datetime.date.today().year:
        raise BadInput(f"{name} must be a year between 1990 and this year.")
    return int(value)


async def similar_papers(id: str, limit: int = 10, since_year: int | None = None,
                         before_year: int | None = None) -> dict:
    """Papers closest in meaning to one paper, by its own embedding.

    Plain nearest neighbours, no date weighting. A busy field's recent papers
    crowd its classics out (for the RAG paper, the whole index's 500 nearest
    held one pre-2022 paper), so with `since_year` / `before_year` the
    neighbours come from the shards holding those years and
    are filtered by first-version year (200 from each shard)."""
    from app import qdrant_svc
    aid = paper_id(id)
    limit = max(1, min(int(limit or 10), 25))
    since_year, before_year = _year_arg("since_year", since_year), _year_arg("before_year", before_year)
    narrowed = since_year is not None or before_year is not None
    vec = (await qdrant_svc.get_paper_vectors([aid], remember=False)).get(aid)
    if vec is None:                                              # numpy array: never `not vec`
        raise NotFound(f"No embedding for {aid}: it may be too new or outside the index. "
                       "Try search with its title instead.")
    if narrowed:
        # Only the shards whose years fit, a deep pool from each, never cut to
        # the whole index's top N: that top N is all recent papers in a busy field.
        shards = qdrant_svc.shards_for_years(since_year, before_year)
        found = await qdrant_svc.search_by_vector_in_shards(vec.tolist(), SIMILAR_POOL, shards, exclude_ids={aid})
        ids = [h["arxiv_id"] for h in found if h["arxiv_id"] != aid]
    else:
        hits = await qdrant_svc.search_by_vector(query_vector=vec.tolist(), limit=limit + 1, exclude_ids={aid})
        ids = [h for h in hits if h != aid]
    if narrowed:
        def keep(i: str) -> bool:
            y = _year({"arxiv_id": i})
            return y is not None and (since_year is None or y >= since_year) \
                and (before_year is None or y < before_year)
        ids = [i for i in ids if keep(i)]
    ids = ids[:limit]
    papers = await _meta(ids)
    out = {"id": aid, "results": [brief(papers[i], rank=n + 1) for n, i in enumerate(ids) if i in papers]}
    if narrowed and len(out["results"]) < limit:
        out["note"] = f"Only {len(out['results'])} close papers fall in those years."
    return out


# ── arXivLabs panel ──────────────────────────────────────────────────────────
# What the "ResearchIT" toggle in arXiv's Related Papers tab shows on an
# abstract page (integrations/arxivlabs/): the closest papers, and the closest
# from before the paper's own year, so a reader can trace the older work behind
# it. Plain vector neighbours, no model call. A paper's neighbours change
# slowly, so one answer is kept a day; arXiv readers who switch the panel on
# then cost one pair of Qdrant lookups per paper per day.

LABS_LIMIT = 5
LABS_CACHE_TTL_S = 24 * 3600
LABS_CACHE_MAX = 5000
_labs_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()


def labs_link(url: str) -> str:
    """A link from the panel, marked so its visits count as arXivLabs, not arXiv."""
    return url + ("&" if "?" in url else "?") + "utm_source=arxivlabs"


def _labs_row(p: dict) -> dict:
    b = brief(p)
    return {"id": b["id"], "title": b["title"], "url": labs_link(b["url"]),
            "authors": b["authors"][:3], "more_authors": len(b["authors"]) > 3, "year": _year(p)}


async def labs(id: str) -> dict:
    aid = paper_id(id)
    hit = _labs_cache.get(aid)
    if hit and time.monotonic() - hit[0] < LABS_CACHE_TTL_S:
        _labs_cache.move_to_end(aid)
        return hit[1]
    year = _year({"arxiv_id": aid})
    closest = await similar_papers(aid, limit=LABS_LIMIT)
    older: dict = {"results": []}
    if year and year > 1991:
        try:
            older = await similar_papers(aid, limit=LABS_LIMIT, before_year=year)
        except NotFound:
            pass
    ids = [r["id"] for r in closest["results"] + older["results"]]
    papers = await _meta(ids)
    rows = lambda part: [_labs_row(papers[r["id"]]) for r in part["results"] if r["id"] in papers]
    out = {"id": aid, "similar": rows(closest), "older": rows(older), "older_than": year,
           "more_url": labs_link(f"{config.PUBLIC_URL}/p/{aid}"),
           "about_url": labs_link(f"{config.PUBLIC_URL}/about")}
    _labs_cache[aid] = (time.monotonic(), out)
    while len(_labs_cache) > LABS_CACHE_MAX:
        _labs_cache.popitem(last=False)
    return out


# ── topic_trends ─────────────────────────────────────────────────────────────

def _topic_row(t: dict, detail: bool = False) -> dict:
    from app import trending_topics as tt
    out = {"topic": t["name"], "slug": t.get("slug"), "trend": tt.label(t),
           "share_then": round(t["from_share"], 4), "share_now": round(t["to_share"], 4),
           "papers": t["papers"], "url": config.PUBLIC_URL + tt.path(t),
           "top_papers": [{"id": b["arxiv_id"], "title": clean(b["title"], 300), "url": paper_url(b["arxiv_id"])}
                          for b in (t.get("best") if detail else t.get("top")) or []][:10 if detail else 3]}
    if detail:
        out["weekly_share"] = [round(x, 4) for x in t.get("rolling") or []]
        out["related"] = [r["name"] for r in tt.related(t)]
        out["also_called"] = list(t.get("also") or [])[:5]
    return out


async def topic_trends(topic: str | None = None) -> dict:
    """Rising topics in recent research, or one topic's trend."""
    from app import trending_topics as tt
    cov = tt.coverage()
    if not features.active(tt.SWITCH) or not cov.get("papers"):
        raise Unavailable("Topic trends are not computed right now. Try again later.", retry_after=3600)
    basis = (f"Hugging Face Daily Papers listings, {cov['weeks']} weeks from {cov['first_week']}, "
             f"{cov['papers']} papers; 'rising' only when a permutation test with false-discovery "
             "control passes.")
    if not topic:
        return {"rising": [_topic_row(t) for t in tt.rising()[:15]],
                "cooling": [t["name"] for t in tt.cooling()[:10]],
                "steady": [{"topic": t["name"], "slug": t.get("slug"), "also_called": list(t.get("also") or [])[:3]}
                           for t in tt.steady()[:15]],
                "basis": basis, "computed_at": cov.get("computed_at")}
    want = clean(topic, 100).lower()
    named = [t for t in tt.rising() + tt.cooling() + tt.steady()]
    t = tt.by_slug(want) or next((x for x in named if x["name"].lower() == want), None) \
        or next((x for x in named if want in x["name"].lower()), None)
    if t is None:
        raise NotFound(f"No topic matches '{want}'. Call topic_trends with no topic to see the names.")
    return {**_topic_row(t, detail=True), "basis": basis, "computed_at": cov.get("computed_at")}


# ── hn_lasting ───────────────────────────────────────────────────────────────

async def hn_lasting(limit: int = 20, field: str | None = None) -> dict:
    """Papers Hacker News kept linking to over years, most lasting first."""
    from app import hn_svc
    if not features.active(hn_svc.SWITCH_LASTING):
        raise Unavailable("The Hacker News list is switched off right now.", retry_after=3600)
    cards = hn_svc.lasting_cards()
    if not cards:
        raise Unavailable("The Hacker News list is still loading. Try again in a few minutes.", retry_after=300)
    limit = max(1, min(int(limit or 20), 50))
    names = dict(hn_svc.FIELDS)                                 # "bio" -> "Biology, economics & statistics"
    if field:
        f = clean(field, 40).lower()
        # The key ("cs") exactly, or a word of the name ("economics"); a short
        # key never matches inside a name ("cs" is in "physics").
        cards = [c for c in cards if f == str(c.get("field") or "").lower()
                 or (len(f) >= 4 and f in names.get(c.get("field"), "").lower())
                 or f == names.get(c.get("field"), "").lower()]
    rows = [{"id": c["arxiv_id"], "title": clean(c.get("title"), 300), "url": paper_url(c["arxiv_id"]),
             "rank": c.get("rank"), "field": names.get(c.get("field"), c.get("field")),
             "hn_people": (c.get("hn") or {}).get("people"), "hn_threads": (c.get("hn") or {}).get("threads"),
             "hn_years": (c.get("hn") or {}).get("span"), "last_linked": c.get("last_label")}
            for c in cards[:limit]]
    return {"results": rows, "fields": [label for _key, label in hn_svc.FIELDS],
            "basis": "Papers linked in Hacker News comments and posts, ranked by how many people "
                     "linked them across how many years. Linked, not endorsed."}


# ── reading_list ─────────────────────────────────────────────────────────────

async def reading_list(slug: str | None = None, include_recent: bool = False) -> dict:
    """Curated reading lists, or one list's papers with the curator's notes."""
    from app import collections_svc
    lists = collections_svc.load_all()
    if not slug:
        return {"lists": [{"slug": c["slug"], "title": clean(c["title"], 200), "about": clean(c["blurb"], 400),
                           "papers": c["count"], "url": f"{config.PUBLIC_URL}/collections/{c['slug']}"}
                          for c in lists]}
    c = collections_svc.get(clean(slug, 80))
    if c is None:
        raise NotFound(f"No reading list '{clean(slug, 80)}'. Known: " + ", ".join(x["slug"] for x in lists))
    ids = [a["id"] for a in c["anchors"]]
    papers = await _meta(ids)
    out = {"slug": c["slug"], "title": clean(c["title"], 200), "about": clean(c["blurb"], 400),
           "url": f"{config.PUBLIC_URL}/collections/{c['slug']}",
           "papers": [{**brief(papers[a["id"]]), "note": clean(a["note"], 400)}
                      for a in c["anchors"] if a["id"] in papers]}
    if include_recent:
        recent = await collections_svc.extend(c["slug"], limit=10)
        more = await _meta(recent)
        out["recent_nearby"] = [brief(more[i]) for i in recent if i in more]
    return out
