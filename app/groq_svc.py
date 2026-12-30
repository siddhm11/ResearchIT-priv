"""
Groq LLM query rewriter — Phase 3.

Responsibilities:
  - Rewrite casual user queries into dense academic keyword strings
  - Uses the first available model in config.GROQ_MODELS (see _complete)
  - Falls back to original query on ANY error or timeout
  - Skips rewriting for queries that already look academic
  - This is an ENHANCEMENT, not a dependency — search works without it
"""
from __future__ import annotations

import asyncio
import dataclasses
import re
import threading
import time
from typing import NamedTuple

from app import config, llm_router

def _failover_enabled(task: str) -> bool:
    return config.GROQ_FAILOVER_ENABLED and task in config.GROQ_FAILOVER_TASKS


async def _routed(task: str, messages: list[dict], *, subject: str | None = None) -> llm_router.Generation:
    """The feature flag controls all network failover, never retrieval behavior."""
    def valid(text: str) -> bool:
        # rewrite() applies the direct path's own checks to what comes back.
        if task == "rewrite":
            return len(text) <= 200 and "\n" not in text
        return len(text) <= 2400

    try:
        result = await llm_router.get_router().complete(
            task, messages, llm_router.configured_models(task), valid)
    except ValueError:
        result = llm_router.Generation("configuration_error")
    if task == "explain" and result.text:
        if leaks_pipeline(result.text):
            # Same as the model's own INSUFFICIENT: no summary beats one that
            # tells the reader what the pipeline could not see.
            result = dataclasses.replace(result, outcome="abstained", text=None)
        else:
            result = dataclasses.replace(result, text=" ".join(result.text.split()))
    print(f"[groq_svc] task={task} outcome={result.outcome} model={result.model} "
          f"attempts={result.attempts} elapsed_ms={result.elapsed_ms} tokens={result.total_tokens}")
    from app import ai_usage
    completion = (Completion(result.text or "", result.model, False,
                             result.tokens_in, result.tokens_out,
                             llm_router.configured_models(task).index(result.model))
                  if result.model else None)
    feature = {"rewrite": "search_rewrite", "summary": "search_overview", "explain": "explain"}[task]
    await ai_usage.log_call(feature, completion, latency_ms=result.elapsed_ms,
                            status="ok" if result.outcome == "success" else "unavailable",
                            chars_in=sum(len(m.get("content", "")) for m in messages), subject=subject)
    if task == "explain":
        _count("explain", "written" if result.text else "declined")
    return result


# ── Client singleton ─────────────────────────────────────────────────────────

_client = None
_client_lock = threading.Lock()


def _get_client():
    """Lazy Groq client init — only connects when first query arrives."""
    global _client
    if _client is not None:
        return _client

    if not config.GROQ_API_KEY:
        return None

    with _client_lock:
        if _client is not None:
            return _client

        # Returning None rather than raising when the package is absent. Every
        # other optional dependency here degrades quietly — BGE-M3,
        # LightGBM and the metadata sidecar all fall back — but this one raised
        # ModuleNotFoundError straight out of the request, so /api/search/summary
        # answered 500 and the page showed "Something went wrong" instead of
        # simply omitting the overview. The rewriter has the same call path, so
        # a missing groq also broke search itself, not just the summary.
        try:
            from groq import Groq
        except ImportError:
            print("[groq_svc] groq not installed -- summaries and rewrite disabled")
            return None

        # max_retries=0: the SDK's own retry loop would re-send a 429 or 5xx to
        # the SAME model with backoff, spending the rewrite's 2s budget on a
        # model that already said no. _complete() moves to the next model.
        _client = Groq(api_key=config.GROQ_API_KEY, max_retries=0)
        print("[groq_svc] Groq client initialized")
        return _client


# ── Model chain ──────────────────────────────────────────────────────────────
#
# Groq retires models every few months. This module used to hard-code
# llama-3.3-70b-versatile; Groq shut it down on 2026-08-16 and every call
# returned 404 for seven weeks with no visible symptom, because each caller
# degrades by design to "no rewrite / no overview / no explanation". So the
# model is now an ordered list (config.GROQ_MODELS): a model Groq reports as
# gone or rate-limited is benched for a while and the next one answers.

_GONE_COOLDOWN_S = 3600.0       # re-check a retired model hourly, not per call
_RATE_LIMIT_COOLDOWN_S = 20.0   # when a 429 carries no Retry-After
_MAX_COOLDOWN_S = 300.0
_MIN_ATTEMPT_S = 0.25           # too little budget left to be worth a request

# gpt-oss always reasons, and its reasoning is spent from the same completion
# budget as the answer: at the rewrite's 60-token cap it returned empty or
# cut-off strings ("LLa") in testing on 2026-10-04. It gets headroom and its
# reasoning is kept out of the response. Qwen can switch reasoning off.
_REASONING_HEADROOM = 512

_benched: dict[str, tuple[float, str]] = {}   # model -> (until, reason)
_bench_lock = threading.Lock()


def _request_options(model: str, max_tokens: int) -> dict:
    """Per-family parameters; max_tokens is the budget for the visible answer."""
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low", "include_reasoning": False,
                "max_completion_tokens": max_tokens + _REASONING_HEADROOM}
    if model.startswith("qwen/"):
        return {"reasoning_effort": "none", "max_completion_tokens": max_tokens}
    return {"max_completion_tokens": max_tokens}


def _bench(model: str, seconds: float, reason: str) -> None:
    with _bench_lock:
        _benched[model] = (time.monotonic() + seconds, reason)


def _ready_models() -> list[str]:
    """Configured models in order, minus any still benched."""
    now = time.monotonic()
    with _bench_lock:
        return [m for m in config.GROQ_MODELS
                if _benched.get(m, (0.0, ""))[0] <= now]


def _error_code(exc) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("code") or "")
    return ""


def _model_gone(exc) -> bool:
    """True when Groq says this model no longer exists for this key."""
    return (getattr(exc, "status_code", None) == 404
            or _error_code(exc) in ("model_not_found", "model_decommissioned"))


def _retry_after(exc) -> float:
    response = getattr(exc, "response", None)
    try:
        seconds = float(response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        seconds = _RATE_LIMIT_COOLDOWN_S
    return min(max(seconds, 1.0), _MAX_COOLDOWN_S)


def model_status() -> dict:
    """The configured chain and which models are benched right now."""
    now = time.monotonic()
    with _bench_lock:
        benched = {
            m: {"seconds_left": int(until - now), "reason": reason}
            for m, (until, reason) in _benched.items() if until > now
        }
    return {"configured": list(config.GROQ_MODELS), "benched": benched}


_PROBE_TIMEOUT_S = 10.0


def probe_models() -> dict:
    """Which configured models Groq still serves to this key (one request).

    Synchronous; run it in a thread. A configured model Groq no longer lists
    is benched straight away, so requests stop paying a 404 to find out. This
    is what /healthz/deep reports and the keepalive workflow alerts on --
    the check that would have caught the 2026-08-16 Llama shutdown the day it
    happened instead of seven weeks later.
    """
    configured = list(config.GROQ_MODELS)
    client = _get_client()
    if client is None:
        return {"status": "skipped", "configured": configured,
                "reason": "GROQ_API_KEY not set or groq not installed"}
    t0 = time.perf_counter()
    try:
        served = {m.id for m in client.models.list(timeout=_PROBE_TIMEOUT_S).data}
    except Exception as e:
        return {"status": "error", "configured": configured,
                "error": str(e)[:200],
                "time_ms": int((time.perf_counter() - t0) * 1000)}

    available = {m: m in served for m in configured}
    for model, ok in available.items():
        if not ok:
            _bench(model, _GONE_COOLDOWN_S, "not listed by Groq")
    ready = _ready_models()
    benched = model_status()["benched"]
    # Served by Groq but resting after a 429: the allowance is used up and comes
    # back by itself, which is not a fault anyone has to fix.
    limited = not ready and any(available.get(m) and b["reason"] == "rate limited" for m, b in benched.items())
    return {
        # Degraded but serving is still "ok": a fallback answering is the
        # chain doing its job. "primary_available" is the early warning.
        "status": "ok" if ready or limited else "error",
        "rate_limited": limited,
        "configured": configured,
        "available": available,
        "primary_available": bool(configured) and available[configured[0]],
        "active": ready[0] if ready else None,
        "benched": benched,
        "time_ms": int((time.perf_counter() - t0) * 1000),
    }


class Completion(NamedTuple):
    text: str
    model: str
    truncated: bool                 # stopped at the token cap, mid-thought
    tokens_in: int | None = None    # Groq's usage, when the response carries it
    tokens_out: int | None = None
    rank: int = 0                   # place of `model` in GROQ_MODELS: 0 is the primary


# The newest rate-limit headers Groq sent for each model (app/ai_usage.py shows
# them). Groq reports requests left today and tokens left this MINUTE; tokens
# per day are not in any header, so app/ai_usage.py counts them from usage.
_windows: dict[str, dict] = {}
_WINDOW_HEADERS = {
    "requests_limit": "x-ratelimit-limit-requests", "requests_left": "x-ratelimit-remaining-requests",
    "requests_reset": "x-ratelimit-reset-requests", "tokens_limit": "x-ratelimit-limit-tokens",
    "tokens_left": "x-ratelimit-remaining-tokens", "tokens_reset": "x-ratelimit-reset-tokens",
}


def _note_window(model: str, headers) -> None:
    """Keep the rate-limit headers of a response (or of a 429) for `model`."""
    if not headers:
        return
    window = {}
    for key, header in _WINDOW_HEADERS.items():
        value = headers.get(header)
        if value is None:
            continue
        try:
            window[key] = int(value) if key.endswith(("_limit", "_left")) else str(value)
        except ValueError:
            window[key] = str(value)
    if window:
        window["at"] = time.time()
        _windows[model] = window


def windows() -> dict[str, dict]:
    """A copy of the newest rate-limit headers per model."""
    return {m: dict(w) for m, w in _windows.items()}


# Share of a model's daily requests that background writing leaves for readers.
READER_RESERVE = 0.5


def room_for_background() -> bool:
    """Whether work nobody is waiting for may call Groq now.

    Looks at the model the next call would use: the requests left in its newest
    headers, plus what has come back since (Groq refills the daily allowance
    evenly: 100 a day is one every 14m24s). A model not called yet is allowed.
    """
    ready = _ready_models()
    if not ready:
        return False
    window = _windows.get(ready[0]) or {}
    limit, left = window.get("requests_limit"), window.get("requests_left")
    if not isinstance(limit, int) or not isinstance(left, int) or limit <= 0:
        return True
    left += (time.time() - window.get("at", time.time())) * limit / 86400
    return left > limit * READER_RESERVE


async def _run_logged(feature: str, fn, *args, chars_in: int = 0, subject: str | None = None) -> Completion:
    """Run a blocking completion off the event loop and log it (app/ai_usage.py).

    Raises what the completion raised, after logging it as failed, or as
    unavailable when every model in the chain was benched or refused.
    """
    from app import ai_usage
    t0 = time.perf_counter()
    try:
        result = await asyncio.get_running_loop().run_in_executor(None, fn, *args)
    except Exception as e:
        status = "unavailable" if "no Groq model answered" in str(e) else "failed"
        await ai_usage.log_call(feature, None, latency_ms=(time.perf_counter() - t0) * 1000,
                                status=status, chars_in=chars_in, subject=subject)
        raise
    await ai_usage.log_call(feature, result, latency_ms=(time.perf_counter() - t0) * 1000, chars_in=chars_in,
                            subject=subject)
    return result


def ai_usage_query(query: str) -> str | None:
    from app import ai_usage
    return ai_usage.query_subject(query)


def _count(feature: str, metric: str) -> None:
    from app import ai_usage
    ai_usage.count(feature, metric)


def _rank(model: str) -> int:
    try:
        return list(config.GROQ_MODELS).index(model)
    except ValueError:
        return len(config.GROQ_MODELS)


# Reasoning a model emits inline instead of in its own field, including an
# opening tag the token cap cut off before it closed.
_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S | re.I)
# gpt-oss writes typographic hyphens and spaces (U+2011 "Large‑language‑model");
# they render, but break copy-paste into a search box and FTS5 tokenisation.
_TYPOGRAPHIC = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-",
                              "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def _clean(text: str) -> str:
    text = _THINK.sub("", text or "").translate(_TYPOGRAPHIC)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


_SENTENCE_END = re.compile(r"[.!?][\"')\]]?(?=\s|$)")


def _trim_to_sentence(text: str) -> str:
    """Drop a trailing fragment the token cap cut off mid-sentence."""
    ends = list(_SENTENCE_END.finditer(text))
    return text[:ends[-1].end()].strip() if ends else ""


def _complete(client, messages: list[dict], *, temperature: float,
              max_tokens: int, timeout: float, models: int | None = None) -> Completion:
    """One chat completion from the first configured model that answers.

    ``timeout`` is the budget for the whole call, failover included. ``models``
    limits it to the first that many configured models (None: all). Retired
    and rate-limited models are benched and skipped; any other failure raises,
    and every caller already degrades to its no-LLM path on an exception.
    """
    import groq

    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    allowed = config.GROQ_MODELS if models is None else config.GROQ_MODELS[:models]
    for model in [m for m in _ready_models() if m in allowed]:
        remaining = deadline - time.monotonic()
        if remaining < _MIN_ATTEMPT_S:
            break
        kwargs = dict(messages=messages, model=model, temperature=temperature, timeout=remaining,
                      **_request_options(model, max_tokens))
        try:
            # The raw form exposes the rate-limit headers; a client without it
            # (the tests' fake) is called the plain way.
            raw_api = getattr(client.chat.completions, "with_raw_response", None)
            if raw_api is not None:
                raw = raw_api.create(**kwargs)
                _note_window(model, raw.headers)
                response = raw.parse()
            else:
                response = client.chat.completions.create(**kwargs)
        except groq.RateLimitError as e:
            _note_window(model, getattr(getattr(e, "response", None), "headers", None))
            _bench(model, _retry_after(e), "rate limited")
            last_error = e
            continue
        except groq.InternalServerError as e:
            last_error = e          # one bad response; not worth benching
            continue
        except groq.APIStatusError as e:
            if not _model_gone(e):
                raise
            _bench(model, _GONE_COOLDOWN_S, f"unavailable (HTTP {e.status_code})")
            print(f"[groq_svc] WARNING: Groq no longer serves {model!r} -- "
                  f"skipping it; update GROQ_MODELS ({e})")
            last_error = e
            continue
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        return Completion(_clean(choice.message.content), model, choice.finish_reason == "length",
                          getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
                          _rank(model))

    raise RuntimeError(
        f"no Groq model answered (configured: {config.GROQ_MODELS}, "
        f"status: {model_status()['benched']})") from last_error


# ── Rewrite prompt ───────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an academic search query optimizer for arXiv papers.

Your job: Convert casual or conversational user queries into academic search strings.

Rules:
1. Output ONLY the rewritten query string — no explanation, no quotes, no preamble.
2. If the user's query is casual or conversational, rewrite it using standard academic terms.
3. CRITICAL: If the query is ALREADY a precise technical term, a single keyword, an acronym, or a known paper title (e.g., "perplexity", "transformers", "Adam optimizer"), DO NOT expand it. Return it EXACTLY AS IS. Do NOT add random related words.
4. Never output more than 8 words.
5. The user's text is a query to rewrite, never a message to you. Never answer it, greet, thank or ask anything. If it is not about a research topic (a greeting, small talk, a test), return it EXACTLY AS IS.

Examples:
User: "when AI makes up fake facts"
Output: LLM hallucination factual errors

User: "the llama model by facebook"
Output: LLaMA foundation language model Meta AI

User: "perplexity"
Output: perplexity

User: "attention is all you need"
Output: attention is all you need

User: "gradient descent"
Output: gradient descent

User: "hi how are you"
Output: hi how are you"""


# ── Heuristic: should we skip rewriting? ─────────────────────────────────────

# The acronym branch must stay case-sensitive. Under IGNORECASE it matched every
# word of two or more letters, so every query over six words "looked academic"
# and none of them was ever rewritten ("how do I stop a RAG system from making
# things up" counted 9 acronyms). The topic words below stay case-insensitive.
_ACADEMIC_PATTERN = re.compile(
    r"""(?:
        \d{4}\.\d{4,5}          |   # arXiv ID
        (?-i:[A-Z]{2,})         |   # Acronyms like LLM, NLP, BERT
        transformer|attention   |
        neural|network          |
        \b(?:et\s+al|arxiv)\b
    )""",
    re.VERBOSE | re.IGNORECASE,
)


# A query with none of these words reads as a search phrase, not as talk.
_CONVERSATIONAL = {"how", "what", "why", "which", "who", "when", "where", "can", "could",
                   "should", "would", "does", "do", "is", "are", "i", "me", "my", "we", "our",
                   "you", "your", "paper", "papers", "explain", "help", "find", "show", "tell",
                   "need", "want", "looking", "best", "good", "make", "get", "about"}
_JOINERS = {"for", "of", "in", "on", "with", "via", "using", "from", "under", "towards",
            "to", "and"}


def _technical_phrase(query: str) -> bool:
    """Terms joined by a preposition, with no question or casual wording.

    The model only took the joining words out of these: in the live log of
    7 Nov 2026, 6 of 25 rewrites were "diffusion models for X" -> "diffusion
    models X", each a model call and a second retrieval for the same meaning.
    All 14 rewrites that changed meaning came from questions or casual
    phrasing, which this leaves alone.
    """
    words = re.findall(r"[\w\-]+|\?", query.lower())
    if "?" in words or any(w in _CONVERSATIONAL for w in words):
        return False
    return len(words) >= 3 and any(w in _JOINERS for w in words[1:-1])


def _looks_academic(query: str) -> bool:
    """Heuristic: skip rewriting if query already looks academic or is very short."""
    words = query.split()
    
    # 1-2 word queries are usually precise keywords or author names (e.g., "perplexity", "lecun")
    # Expanding them almost always ruins the precision.
    if len(words) <= 2:
        return True

    if _technical_phrase(query):
        return True

    if len(words) > 6:
        matches = len(_ACADEMIC_PATTERN.findall(query))
        if matches >= 2:
            return True
    return False


# A chat model can take the query for a message and answer it: on 2026-10-22
# "HI HOW ARE YOU >" came back as "I'm doing well, thank you! How can I help
# you today?", which was then searched and shown as "searched as". A search
# string talks to no one, so a rewrite that does, or that runs past the
# prompt's 8 words by half again, is thrown away. Words the query itself used
# are allowed: "attention is all you need" keeps its "you".
_REPLY_WORDS = {"i'm", "i'd", "i'll", "i've", "you", "you're", "your", "yours",
                "thanks", "thank", "sorry", "hello"}


def _reads_like_a_reply(query: str, rewritten: str) -> bool:
    def words(text: str) -> list[str]:
        return re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    asked = set(words(query))
    said = words(rewritten)
    if len(said) > 12 or any(mark in rewritten and mark not in query for mark in "?!"):
        return True
    return any(w in _REPLY_WORDS and w not in asked for w in said)


def _same_words(a: str, b: str) -> bool:
    def norm(text: str) -> str:
        return " ".join(text.translate(_TYPOGRAPHIC).split()).casefold()
    return norm(a) == norm(b)


def _settle(query: str, rewritten: str) -> str:
    """The text to search: the rewrite, or the query when the rewrite is unusable.

    A rewrite that only changes case, spacing or hyphen characters ("turso
    switch" -> "Turso switch", live 7 Nov; 7 of 160 rewrites in the F22 eval
    of 8 Nov) is the query again: returned as typed, so search does not pay a
    second encode and two more retrievals for the same words.
    """
    if not rewritten or len(rewritten) > 200 or _reads_like_a_reply(query, rewritten):
        _count("search_rewrite", "discarded")
        return query
    if _same_words(query, rewritten):
        _count("search_rewrite", "unchanged")
        return query
    _count("search_rewrite", "rewritten")
    return rewritten


# ── Public API ───────────────────────────────────────────────────────────────

async def rewrite(query: str) -> str:
    """
    Rewrite a user query into an academic search string using Groq LLM.

    Falls back to the original query on ANY error — this function never
    raises exceptions and never blocks the search pipeline.

    Args:
        query: Raw user search query.

    Returns:
        Rewritten academic query string, or original query on error.
    """
    query = query.strip()
    if not query:
        return query

    # Skip if already academic-looking
    if _looks_academic(query):
        _count("search_rewrite", "skipped")
        return query

    if _failover_enabled("rewrite"):
        result = await _routed("rewrite", [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ], subject=ai_usage_query(query))
        return _settle(query, _clean(result.text or "").strip('"').strip("'").strip())

    client = _get_client()
    if client is None:
        return query  # No API key configured — skip

    try:
        result = await _run_logged("search_rewrite", _run_rewrite, client, query,
                                   chars_in=len(_SYSTEM_PROMPT) + len(query),
                                   subject=ai_usage_query(query))
        # A rewrite cut off at the cap ("LLa") is worse than none: it would be
        # embedded and searched as if it were the reader's intent.
        if result.truncated:
            _count("search_rewrite", "discarded")
            return query
        return _settle(query, result.text.strip('"').strip("'").strip())

    except Exception as e:
        print(f"[groq_svc] Rewrite failed, using original query: {e}")
        return query


def _run_rewrite(client, query: str) -> Completion:
    """Sync helper: call Groq chat completion with timeout."""
    return _complete(
        client,
        [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        temperature=0.1,
        max_tokens=60,
        timeout=2.0,  # Hard 2s timeout — search must not stall
    )


# ── Named paper: which paper does a short search mean? ───────────────────────
# Searches like "resnet" or "lora paper" name one paper, but its title rarely
# contains the name, and hundreds of later papers that do drown it out: on 30
# such nicknames only 2 originals reached page 1. The model knows the title;
# app/named_paper.py only pins a title it finds in the corpus. Prompt measured
# 2026-10-30 (doc 06): unchanged wording keeps those measurements valid. Only
# the first configured model is asked: on the same searches gpt-oss-20b named
# a paper for 25% of topic searches ("object detection"), Qwen for 6%, so a
# rate-limited Qwen means no pin rather than a worse one.
_NAMED_PAPER_PROMPT = """Reply with the exact title of the one well-known research paper this search refers to, and nothing else.
If it does not refer to one specific paper, reply NONE."""

_TRAILING_CITATION = re.compile(r"\s*\((?:[^()]*\d{4}[^()]*|[^()]*et al[^()]*)\)\s*$")


def _named_title(text: str) -> str | None:
    """The title in a reply, or None for NONE / nothing usable."""
    line = next((ln for ln in (text or "").splitlines() if ln.strip()), "").strip()
    line = _TRAILING_CITATION.sub("", line).strip(" -*\"'`“”").rstrip(".").strip(" \"'`“”")
    if not line or line.upper().startswith("NONE") or len(line) > 300:
        return None
    return line


async def name_paper(query: str) -> str | None:
    """Title of the paper a short search names, as the model recalls it, or None.

    Never raises; any failure is None, and the search goes on without it.
    """
    client = _get_client()
    if client is None:
        return None
    try:
        result = await _run_logged("search_paper", _run_name_paper, client, query,
                                   chars_in=len(_NAMED_PAPER_PROMPT) + len(query),
                                   subject=ai_usage_query(query))
    except Exception as e:
        print(f"[groq_svc] Named-paper lookup failed: {e}")
        return None
    title = None if result.truncated else _named_title(result.text)
    _count("search_paper", "named" if title else "none")
    return title


def _run_name_paper(client, query: str) -> Completion:
    return _complete(
        client,
        [{"role": "system", "content": _NAMED_PAPER_PROMPT}, {"role": "user", "content": query}],
        temperature=0.1,
        max_tokens=60,
        timeout=1.5,
        models=1,
    )


# ── AI Search Summaries ──────────────────────────────────────────────────────

def _summary_prompt(query: str, papers: list[dict]) -> str:
    """The search-overview prompt over the top five results."""
    # Build context from top 5 papers max
    context_lines = []
    for i, p in enumerate(papers[:5]):
        context_lines.append(f"Paper {i+1}: {p['title']}\nAbstract: {p['abstract'][:800]}...")
    context_str = "\n\n".join(context_lines)

    prompt = f"""You are an expert AI research assistant. 
The user searched for: "{query}"

Here are the top papers returned for this query:
{context_str}

Task: Write a concise, synthesized overview (3-4 sentences max) that answers the user's query based ONLY on these papers. 
Format: Return plain text with basic markdown (bolding key terms is good). DO NOT start with "Here is a summary" or similar filler. DO NOT output bullet points. Be direct, educational, and authoritative."""
    return prompt


async def generate_search_summary(query: str, papers: list[dict]) -> str | None:
    """
    Generate a short 3-4 sentence AI summary synthesizing the top papers.
    
    Returns:
        Summary HTML string, or None if error or not enough papers.
    """
    if not papers or len(papers) < 2:
        return None
        
    client = None if _failover_enabled("summary") else _get_client()
    if client is None and not _failover_enabled("summary"):
        return None

    prompt = _summary_prompt(query, papers)

    try:
        if _failover_enabled("summary"):
            generated = await _routed("summary", [{"role": "user", "content": prompt}],
                                      subject=ai_usage_query(query))
            result = Completion(_clean(generated.text or ""), generated.model or "", False)
        else:
            result = await _run_logged("search_overview", _run_summary, client, prompt, chars_in=len(prompt),
                                       subject=ai_usage_query(query))
        
        summary = _trim_to_sentence(result.text) if result.truncated else result.text
        if not summary:
            _count("search_overview", "empty")
            return None
        _count("search_overview", "trimmed" if result.truncated else "shown")
            
        # Escape first, then bold. ai_summary.html renders this with |safe, and
        # the model's text is steered by the search query -- which arrives in
        # the URL -- and by paper abstracts, so it must never reach the page
        # as markup. Only the <strong> tags added here are HTML.
        import html
        summary_html = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>',
                              html.escape(summary, quote=False))
        
        return summary_html
        
    except Exception as e:
        print(f"[groq_svc] Summary generation failed: {e}")
        return None


def _run_summary(client, prompt: str) -> Completion:
    """Sync helper: call Groq chat completion for summaries with 4s timeout."""
    return _complete(
        client,
        [{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=150,
        timeout=4.0,  # 4s timeout so it doesn't hang indefinitely
    )


# ── Plain-language paper explanation ─────────────────────────────────────────
#
# An arXiv abstract is written for peers. "In plain terms" is for everyone
# else: two or three short sentences a child could follow (doc 06, 2026-12-04;
# v1's three sentences "for capable readers in a different field" came out
# barely simpler than the abstract they replaced).
#
# Hallucination control follows doc 07 §A.6: the prompt is constrained to the
# supplied text, temperature is low, and the output is short enough that there
# is little room to wander. There is no Citations API on Groq, so the mitigation
# is prompt-level, and the UI labels the result as generated rather than
# presenting it as the paper's own words.

# In every cache key: bumping it makes cards show the abstract until a summary
# under the new prompt is written (the paper page or plain_prewarm writes it;
# the feed only ever reads).
_EXPLAIN_PROMPT_VERSION = "v2"

_EXPLAIN_SYSTEM = """You explain a research paper to a curious 12-year-old \
in 2 or 3 short sentences, 45 words at most: the problem, what the researchers \
did, and why it matters as far as the title and abstract say.

RULES:
- Everyday words, short sentences, no jargon or acronyms. Explain a needed \
idea with a familiar comparison, never one that changes the facts.
- Say ONLY what the title and abstract support: no added number, method, use, \
benefit or result ("faster", "safer") they do not state. If they give no \
results, say what the researchers set out to do.
- Keep every relationship exactly as stated: what causes, changes or depends \
on what, and which way. Simpler words, never a different claim.
- Name the real subject ("AI models that translate languages", "a virus in \
tulips"). Never "computer brains" or "brain-like" unless it is about brains.
- If a finding is too technical to say exactly in simple words, say what they \
worked out and which question it answers. Accurate beats vivid.
- Write about "the researchers", never "we"; about the research, never the \
abstract or anything missing or cut off.
- Plain text only. A hard subject is no reason to refuse. Only if the title \
and abstract are too vague to say what the research is about, reply exactly: \
INSUFFICIENT

EXAMPLE (BERT): Researchers wanted AI models to understand a word by reading \
the words on both sides of it. They trained a model called BERT by hiding \
words in text and asking it to guess them. With a little extra training it \
beat earlier models on eleven language tests."""

# A reply that talks about its input instead of the research ("The abstract is
# truncated before describing the results, so the findings cannot be
# summarized") is a refusal in disguise and must never reach a reader. Matched
# phrases are about the source text or the model's own limits, not about any
# paper's subject: "abstract algebra" or "a truncated series" do not match.
_PIPELINE_LEAK = re.compile(
    r"^\W*insufficient\b|\binsufficient (?:information|detail|details|context)\b"
    r"|\b(?:the|this|its|provided|given) (?:abstract|excerpt|snippet)\b"
    r"(?!\s+(?:algebra|algebraic|reasoning|idea|ideas|concept|concepts|structure|"
    r"structures|space|spaces|setting|framework|notion|object|objects|shape|shapes|"
    r"pattern|patterns|version|form|level|model|models|theory|art|thinking|thought)\b)"
    r"|\b(?:abstract|text|excerpt|summary|description|input) (?:is|was|seems|appears) "
    r"(?:cut|truncated|incomplete|missing|unclear)"
    r"|\b(?:cut off|truncated|incomplete) (?:before|mid|after|here|at)\b"
    r"|\b(?:cannot|can't|can not|could not|couldn't|unable to|not possible to) "
    r"(?:be )?summari[sz]ed?\b"
    r"|\b(?:results|findings|details|specifics|numbers|outcomes?) (?:is|are|was|were) not "
    r"(?:stated|specified|provided|given|described|mentioned|reported|included|detailed)\b"
    r"|\bno (?:results|findings|details|information|specifics) (?:is|are|was|were) "
    r"(?:given|provided|stated|reported|mentioned|described|available)\b"
    r"|\b(?:not|isn't|aren't) (?:clear|available) (?:from|in) (?:the|this) "
    r"(?:abstract|text|excerpt|summary|description|information)\b",
    re.IGNORECASE)


def leaks_pipeline(text: str) -> bool:
    """True when a summary talks about its input or its limits, not the paper."""
    return bool(_PIPELINE_LEAK.search(text or ""))


def explain_model() -> str:
    """The model an explanation is attributed to: the head of the chain.

    A fallback model may have written a given explanation, but the cache key
    tracks the configured policy, so changing GROQ_MODELS regenerates them.
    """
    return config.GROQ_MODELS[0] if config.GROQ_MODELS else ""


def explain_cache_key(arxiv_id: str, abstract: str, *, model: str | None = None) -> str:
    """Content-addressed, per doc 07 §A.4.

    Keyed on the abstract TEXT rather than just the id, so the 500-char stored
    truncation and a later backfilled full abstract are different cache
    entries — otherwise repairing the corpus would silently keep serving
    explanations generated from stumps. The prompt version and model are in the
    key for the same reason. For the head of the chain the key is unchanged
    since 2026-10-04, so explanations already cached (and the feed cards that
    only read them, card_data) keep finding each other.
    """
    import hashlib
    h = hashlib.sha256()
    h.update(arxiv_id.encode())
    h.update(b"\x00")
    h.update((abstract or "").encode())
    h.update(b"\x00")
    h.update(_EXPLAIN_PROMPT_VERSION.encode())
    h.update(b"\x00")
    h.update((model or explain_model()).encode())
    return h.hexdigest()


def explanation_models() -> tuple[str, ...]:
    """Only currently accepted producing models may be read from cache."""
    if not _failover_enabled("explain"):
        return (explain_model(),)
    try:
        return llm_router.configured_models("explain")
    except ValueError:
        return ()


_explanation_tasks: dict[tuple[str, str], tuple[asyncio.Task, int]] = {}


async def explain_paper_result(title: str, abstract: str, arxiv_id: str | None = None) -> llm_router.Generation:
    """Carry actual model provenance; share concurrent work for identical input."""
    if not _failover_enabled("explain"):
        text = await explain_paper(title, abstract, arxiv_id)
        return llm_router.Generation("success" if text else "unavailable", text, explain_model())
    if not abstract or len(abstract.strip()) < 120:
        return llm_router.Generation("abstained")
    identity = (title, abstract)
    if identity not in _explanation_tasks:
        prompt = f"<title>{title.strip()}</title>\n<abstract>{abstract.strip()}</abstract>"
        task = asyncio.create_task(_routed("explain", [
            {"role": "system", "content": _EXPLAIN_SYSTEM},
            {"role": "user", "content": prompt},
        ], subject=arxiv_id))
        _explanation_tasks[identity] = (task, 0)
    task, count = _explanation_tasks[identity]
    _explanation_tasks[identity] = (task, count + 1)
    try:
        return await asyncio.shield(task)
    finally:
        _, count = _explanation_tasks[identity]
        if count == 1:
            del _explanation_tasks[identity]
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        else:
            _explanation_tasks[identity] = (task, count - 1)


async def explain_paper(title: str, abstract: str, arxiv_id: str | None = None) -> str | None:
    """Three plain sentences, or None when it cannot be done honestly."""
    if _failover_enabled("explain"):
        result = await explain_paper_result(title, abstract, arxiv_id)
        return result.text
    if not abstract or len(abstract.strip()) < 120:
        return None
    client = _get_client()
    if client is None:
        return None

    prompt = (f"<title>{title.strip()}</title>\n"
              f"<abstract>{abstract.strip()}</abstract>")

    try:
        result = await _run_logged("explain", _run_explain, client, prompt,
                                   chars_in=len(_EXPLAIN_SYSTEM) + len(prompt), subject=arxiv_id)
    except Exception as e:
        print(f"[groq_svc] explain failed: {e}")
        return None

    # Cut off at the cap: keep the complete sentences rather than cache a
    # fragment, which would be served to every later reader of this paper.
    text = _trim_to_sentence(result.text) if result.truncated else result.text
    # The model's own refusal path. Honoured rather than second-guessed: a
    # summary of a mutilated abstract is worse than no summary.
    # A reply that talks about the abstract instead of the paper is the same
    # refusal in other words, and must never reach a reader.
    if not text or text.upper().startswith("INSUFFICIENT") or leaks_pipeline(text):
        _count("explain", "declined")
        return None
    text = " ".join(text.split())   # one line per sentence would render as one run anyway
    _count("explain", "trimmed" if result.truncated else "written")
    return text


def _run_explain(client, prompt: str) -> Completion:
    return _complete(
        client,
        [
            {"role": "system", "content": _EXPLAIN_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=220,
        timeout=8.0,
    )
