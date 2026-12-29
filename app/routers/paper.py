"""
Paper page — the site's owned destination for a single paper.

WHY THIS EXISTS
---------------
Until now no URL on this site was about a paper. Every card sent its title and
its arXiv id straight to arxiv.org, so the product had no page of its own to
share, to link to, or to return to. Three consequences, all of them structural
rather than cosmetic:

  * Nothing is shareable. The Open Graph tags added to base.html describe the
    feed, because the feed was the only thing there was to describe. A pasted
    link could never carry a paper's title.
  * There is nowhere to put comprehension. Plain-language explanation,
    difficulty, "read this first" — every one of them needs a surface, and a
    card in an infinite feed is not it.
  * There is no reason to come back. A link out to arxiv.org is the end of the
    session.

GET /p/{arxiv_id}
  Full metadata, the untruncated-where-possible abstract, save/dismiss and
  per-paper card tags. Related work, from the paper's own embedding, is its own
  fragment (GET /api/papers/{arxiv_id}/near), loaded after the page paints.
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from urllib.parse import parse_qs, urlencode, urlsplit

from fastapi import APIRouter, Cookie, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app import (abstract_svc, ai_usage, arxiv_svc, ask_svc, bots, briefing_svc, config, db, features, groq_svc,
                 hf_papers_svc, hn_svc, http_client, paper_source_svc, qdrant_svc, readability, runtime_stats,
                 turso_svc, user_state as us, visitor_check)
from app.routers import share
from app.routers.figures import figure_credit, figure_url
from app.config import COOKIE_NAME, COOKIE_MAX_AGE
from app.routers.events import _NO_POSITION, _position
from app.templates_env import templates

router = APIRouter()

# How many neighbours to show. Small on purpose: this is "what sits next to
# this paper", not a second feed, and each one costs a metadata row.
_RELATED_LIMIT = 6


def _cluster_of(candidate_source: str) -> int | None:
    """The interest cluster a candidate_source names, or None.

    Tier 1 tags every candidate with "cluster_<idx>"; every other source
    ("exploration", "ewma_longterm", "qdrant_recommend",
    "trending_category_fallback", "paper_page") genuinely has no cluster and
    must stay NULL rather than be coerced to 0 -- 0 is a real cluster index.
    """
    if not candidate_source or not candidate_source.startswith("cluster_"):
        return None
    try:
        return int(candidate_source[len("cluster_"):])
    except ValueError:
        return None


async def _fetch_one(arxiv_id: str) -> dict | None:
    """Metadata for a single paper: sidecar/Turso first, arXiv as fallback.

    A full abstract saved by abstract_svc replaces a 500-character stump. The
    overlay returns a copy, never the dict turso_svc caches for everyone.
    """
    meta = await turso_svc.fetch_metadata_batch([arxiv_id])
    paper = meta.get(arxiv_id)
    if paper:
        return (await abstract_svc.overlay([paper]))[0]
    try:
        fallback = await arxiv_svc.fetch_metadata_batch([arxiv_id])
    except Exception as e:
        print(f"[paper] arXiv fallback failed for {arxiv_id}: {e}")
        return None
    return fallback.get(arxiv_id)


# Lookups for "What sits near this" that may run at once. Each fans out to
# every Qdrant shard, so two hold at most six of the io pool's twelve workers
# and a reader's search always finds a free one.
_NEAR_AT_ONCE = 2
_near_gate = asyncio.Semaphore(_NEAR_AT_ONCE)


async def _related(arxiv_id: str, seen: set[str]) -> list[dict]:
    """Nearest neighbours of this paper, by its own embedding.

    Best-effort throughout: the page is worth serving without them, so a vector
    store that is down costs the section and nothing else.
    """
    try:
        vectors = await qdrant_svc.get_paper_vectors([arxiv_id])
        vec = vectors.get(arxiv_id)
        if vec is None:          # numpy array — `not vec` would raise
            return []
        hits = await qdrant_svc.search_by_vector(
            query_vector=vec.tolist(),
            limit=_RELATED_LIMIT + 1,
            exclude_ids=seen | {arxiv_id},
        )
    except Exception as e:
        print(f"[paper] related lookup failed for {arxiv_id}: {e}")
        return []

    ids = [h for h in hits if h != arxiv_id][:_RELATED_LIMIT]
    if not ids:
        return []
    meta = await turso_svc.fetch_metadata_batch(ids)
    return [meta[i] for i in ids if i in meta]


def _fetch_from_arxiv(arxiv_id: str, paper: dict) -> None:
    """Queue what a reader's view asks of arXiv. Never awaited.

    A cut abstract is queued for its full text, which the next view shows, and
    the arXiv HTML page (figures, sections, paragraphs) is read once in the
    background when PAPER_SOURCES is shadow or on. Not for crawlers: the
    sitemap and IndexNow invite a crawl of thousands of papers, and each would
    queue two arXiv fetches."""
    if abstract_svc.is_truncated(paper.get("abstract")):
        abstract_svc.request(arxiv_id)
    paper_source_svc.schedule(arxiv_id)


async def first_confirmed_view(user_id: str, path: str) -> None:
    """The beacon of a browser's first page that ran its script, on a paper page.

    The page itself held back (paper_page: `confirmed` was False), so its
    history row and arXiv fetches happen here instead. Best-effort."""
    if not path.startswith("/p/"):
        return
    arxiv_id = canonical_arxiv_id(path[3:].strip("/"))
    if not abstract_svc.valid_id(arxiv_id):
        return
    try:
        paper = await _fetch_one(arxiv_id)
        if paper is None:
            return
        _fetch_from_arxiv(arxiv_id, paper)
        # A page opened from a ranked list already logged its click; the
        # beacon carries no query string, so look rather than log twice.
        import aiosqlite
        async with aiosqlite.connect(config.DB_PATH) as conn:
            cur = await conn.execute(
                "SELECT 1 FROM interactions WHERE user_id = ? AND paper_id = ? "
                "AND timestamp >= datetime('now', '-10 minutes') LIMIT 1", (user_id, arxiv_id))
            if await cur.fetchone():
                return
        await db.log_interaction(user_id=user_id, paper_id=arxiv_id, event_type="view", source="paper_page")
    except Exception as e:
        print(f"[paper] first view for {arxiv_id} failed: {e}")


@router.get("/p/{arxiv_id:path}", response_class=HTMLResponse)
async def paper_page(
    arxiv_id: str,
    request: Request,
    qid: str = Query(default=""),
    pos: int = Query(default=_NO_POSITION),
    src: str = Query(default=""),
    sf: str = Query(default=""),
    prop: float = Query(default=0.0),
    pol: str = Query(default=""),
    lay: str = Query(default=""),
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    t_start = time.perf_counter()
    # Old and borrowed addresses fold into the one canonical /p/{id}: a
    # version suffix (/p/2005.11401v2) or an arXiv-style /p/abs/... . A 404
    # there sent crawlers and pasted links away empty (docs/AEO-PLAN.md).
    canonical_id = canonical_arxiv_id(arxiv_id)
    if canonical_id != arxiv_id:
        # The query string goes along: a ranked link's qid/pos/pol must still
        # reach the click log (§3.11), and ?preview= must still work.
        query = request.url.query
        return RedirectResponse(f"/p/{canonical_id}" + (f"?{query}" if query else ""), status_code=301)
    # A crawler, answer engine or link preview gets the same page a reader
    # does, but leaves no trace in reader data: no cookie, no user state, no
    # click or view row (CLAUDE.md §3.11; app/bots.py).
    bot = bots.is_bot(request)
    # Work that only matters to a reader (the arXiv fetches, the history row)
    # waits until this browser has run the page's script: a crawler that hides
    # what it is opened every paper on the site, once each (app/visitor_check.py).
    # A person's first page is caught up by the beacon (first_confirmed_view).
    confirmed = not bot and visitor_check.confirmed(request)
    returning_reader = user_id is not None and not bot
    if bot:
        user_id = None
    user_id = user_id or str(uuid.uuid4())
    state = us.UserState() if bot else await us.ensure_loaded(user_id)

    t_meta = time.perf_counter()
    paper = await _fetch_one(arxiv_id)
    meta_ms = (time.perf_counter() - t_meta) * 1000
    if paper is None:
        # Rendered through the normal layout by the 404 handler in main.py,
        # rather than as a bare JSON detail.
        return templates.TemplateResponse(
            request, "not_found.html", {}, status_code=404)

    # A cut abstract is queued for its full text, which the next view shows.
    # Off the request path: request() only schedules the fetch.
    # Not for crawlers: the sitemap and IndexNow invite a crawl of thousands of
    # papers, and each would queue two arXiv fetches.
    if confirmed:
        _fetch_from_arxiv(arxiv_id, paper)

    paper = {
        **paper,
        "saved": arxiv_id in state.positives,
        "dismissed": arxiv_id in state.negatives,
        # This page is not a ranked surface, so it carries no ranking
        # instrumentation. Leaving the §3.11 fields empty is deliberate: a
        # save from here genuinely has no query_id, propensity or policy, and
        # inventing one would corrupt the very analysis those fields exist for.
        "candidate_source": "paper_page",
    }

    # The click-through. app/db.py has declared `click` as an event_type since
    # the schema was written and nothing ever wrote one, so the system knew
    # which papers were saved and which were dismissed but not which were
    # OPENED — the difference between "scrolled past" and "read", and the
    # densest engagement signal a feed produces.
    #
    # Only logged when the visit carries a query_id, i.e. it came from a ranked
    # surface. A bare /p/{id} visit — a shared link, a bookmark, a crawler —
    # has no propensity and no policy, and recording it as though it did would
    # corrupt the §3.11 contract rather than honour it.
    if qid and not bot:
        try:
            await db.log_interaction(
                user_id=user_id,
                paper_id=arxiv_id,
                event_type="click",
                # The SURFACE, not the candidate source. This used to pass
                # `src`, which is the retrieval origin ("cluster_1"), so the
                # column that is supposed to hold search|recommendation|saved
                # filled up with cluster names instead: 2 rows said
                # "recommendation" where 21 belonged, and a click from a search
                # result -- which carries a query_id but no src -- was recorded
                # as a recommendation. Both made grouping by source wrong.
                source=sf or "recommendation",
                position=_position(pos),
                query_id=qid,
                ranker_version=pol or None,
                candidate_source=src or None,
                # Was hard-coded None while `src` literally spelled the cluster
                # out. Per-cluster CTR is the one measurement that can show
                # whether a minority interest earns its slots, and it was
                # unanswerable because this column was empty on every row.
                cluster_id=_cluster_of(src),
                propensity=prop if prop > 0 else None,
                policy_id=pol or None,
                layout=lay or None,
            )
        except Exception as e:   # a lost click must never cost the page
            print(f"[paper] click log failed for {arxiv_id}: {e}")
    elif returning_reader and confirmed:
        # A direct visit belongs in reading history, but has no ranked exposure
        # to attribute. A separate view event must not inflate feed CTR or
        # become a positive/negative profile update. Cookie-less requests
        # (crawlers, link previews) would only mint a one-row phantom user.
        try:
            await db.log_interaction(user_id=user_id, paper_id=arxiv_id,
                                     event_type="view", source="paper_page")
        except Exception as e:
            print(f"[paper] history log failed for {arxiv_id}: {e}")

    context = {
        "paper": paper,
        "reading": readability.assess(paper.get("abstract") or ""),
        "og_title": paper.get("title") or f"arXiv:{arxiv_id}",
        "og_description": _summary_for_card(paper),
        "og_type": "article",
        # The plain-language summary, when one is already written, goes in the
        # HTML itself: AI crawlers run no JavaScript, and robots.txt keeps
        # every crawler off /api/, so a summary fetched by htmx was invisible
        # to all of them (docs/AEO-PLAN.md, step 2). Never generated here.
        "explanation": await cached_explanation(paper),
        "jsonld": paper_jsonld(paper),
    }
    template = "paper.html"
    if features.visible("PAPER_PAGE_V2", request):
        template = "paper_v2.html"
        context.update(await _v2_context(paper, request, back=back_link(request, sf, qid)))
    # The share card names the paper and carries its figure when one is saved
    # (app/share_cards.py); it replaced the bare first figure (share_image).
    if paper_source_svc.ID_PATTERN.match(arxiv_id):
        context["og_image"] = share.card_url("p", arxiv_id)
    else:
        image = share_image(context.get("figures") or [])
        if image:
            context["og_image"] = image
    resp = templates.TemplateResponse(request, template, context)
    if not bot:
        resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    # Recorded so a redesign of this page can be compared against what it
    # replaced: /healthz/runtime reports p50/p95 of the last 200 visits.
    runtime_stats.record("paper_page", {
        "meta_ms": round(meta_ms, 1),
        "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
    })
    return resp


# Pages a paper can be opened from, by path, with the back link's label.
_BACK_PAGES = {"/": "Your feed", "/search": "Search results", "/saved": "Saved papers",
               "/history": "Recently opened", "/collections": "Collections"}
_BACK_PATH = re.compile(r"/collections/[a-z0-9-]{1,80}|/p/\d{4}\.\d{4,5}")


def share_image(figures: list[dict]) -> str | None:
    """The picture a shared link to this paper shows: its first raster figure.
    SVG figures are left out because link previews (Slack, X, WhatsApp) only
    draw raster images; without one the page keeps the site's own picture."""
    for f in figures:
        if f.get("url") and not f["url"].endswith(".svg"):
            return config.PUBLIC_URL + f["url"]
    return None


def back_link(request: Request, sf: str, qid: str) -> dict | None:
    """The paper page's link back: the page the reader came from.

    The browser sends the full same-origin address as Referer (the policy set in
    app/main.py), so a search keeps its query. Only known pages are linked, and a
    search keeps only its `q`. Without a usable Referer, the surface the click
    carried decides; a visit from outside (a shared link) gets no link.
    """
    ref = urlsplit(request.headers.get("referer") or "")
    if ref.hostname and ref.hostname == request.url.hostname:
        if ref.path == "/search":
            q = parse_qs(ref.query).get("q", [""])[0].strip()
            return {"label": "Search results" if q else "Search",
                    "href": "/search" + (f"?{urlencode({'q': q})}" if q else "")}
        if ref.path in _BACK_PAGES:
            return {"label": _BACK_PAGES[ref.path], "href": ref.path}
        if _BACK_PATH.fullmatch(ref.path):
            return {"label": "Collection" if ref.path.startswith("/collections/") else "Previous paper",
                    "href": ref.path}
    if sf == "search":
        return {"label": "Search", "href": "/search"}
    if qid:
        return {"label": "Your feed", "href": "/"}
    return None


async def _v2_context(paper: dict, request: Request, *, back: dict | None) -> dict:
    """What the redesigned page adds, from local reads only (never arXiv)."""
    arxiv_id = paper["arxiv_id"]
    source = None
    try:
        source = await paper_source_svc.get(arxiv_id)
    except Exception as e:                      # the page is worth serving without it
        print(f"[paper] saved source unavailable for {arxiv_id}: {e}")
    full = None
    if source is not None and source.ok:
        try:
            full = await paper_source_svc.fulltext(arxiv_id)
        except Exception as e:
            print(f"[paper] full text unavailable for {arxiv_id}: {e}")
    figures = []
    if source is not None and features.visible("FIGURES", request):
        # The replicated row cuts captions at 300 characters; the local full
        # text, when this container has it, holds them whole.
        full_captions = {f["anchor"]: f.get("caption") or "" for f in (full or {}).get("figures", [])}
        for n, f in enumerate(source.figures):
            url = figure_url(source, n)
            if not url:
                continue
            caption = full_captions.get(f.get("anchor")) or f.get("caption") or ""
            if caption == f.get("caption") and len(caption) >= paper_source_svc.REPLICATED_CAPTION:
                caption = caption.rstrip() + "…"
            figures.append({"n": n, "url": url, "label": f.get("label") or "",
                            "caption": caption, "w": f.get("w"), "h": f.get("h")})
    ask_visible = features.visible("ASK", request)
    briefing_visible = features.visible("BRIEFING", request)
    outline = [("sec-sum", "Summary")]
    if figures:
        outline.append(("sec-fig", "Key figure"))
    if briefing_visible:
        outline += [("sec-things", "Three things to know"), ("sec-how", "How it works"),
                    ("sec-use", "Where you'd use this")]
    if len(figures) > 1:
        outline.append(("sec-figs", "All figures"))
    # In memory (hn_svc loads it daily): no read on the request path.
    hn = hn_svc.paper_block(arxiv_id) if features.visible(hn_svc.SWITCH_PAPER, request) else None
    if hn:
        outline.append(("sec-hn", "On Hacker News"))
    # Fetched after paint; paper.js hides the link until the section arrives.
    outline.append(("sec-near", "What sits near this"))
    ask_ctx, ask_suggested = {}, []
    if ask_visible:
        secs = (full or {}).get("sections", [])
        ask_ctx = {
            "full": bool(source and source.ok and source.n_paragraphs),
            "sections": sum(1 for x in secs if x.get("kind") == "section"),
            "appendices": sum(1 for x in secs if x.get("kind") == "appendix"),
            "figures": source.n_figures if source else 0,
        }
        ask_suggested = list(ask_svc.SUGGESTED.items())
        for f in [f for f in (full or {}).get("figures", []) if f.get("label")][:2]:
            ask_suggested.append((f"fig:{f['anchor']}", f"Explain {f['label'].lower()}"))
    return {
        "ask_ctx": ask_ctx,
        "ask_suggested": ask_suggested,
        "paper_source": source,
        "figures": figures,
        "credit": figure_credit(paper, source) if source else "",
        "outline": outline,
        "back": back,
        "ask_visible": ask_visible,
        "briefing_visible": briefing_visible,
        "hn": hn,
        "lasting_visible": features.visible(hn_svc.SWITCH_LASTING, request),
    }


def _summary_for_card(paper: dict) -> str:
    """A one-line description for the link preview.

    Kept short and cut on a word boundary — a social card truncates anyway, and
    cutting mid-word is exactly the defect the abstract work just fixed on the
    card itself.
    """
    text = (paper.get("abstract") or "").strip().replace("\n", " ")
    if not text:
        authors = (paper.get("authors") or "").strip()
        return f"{authors} — on arXiv." if authors else "A paper on arXiv."
    if len(text) <= 200:
        return text
    return text[:200].rsplit(" ", 1)[0] + "…"


# A version suffix, or an arXiv path pasted after /p/ (abs/, pdf/, html/).
_VERSIONED = re.compile(r"^(?:(?:abs|pdf|html)/)?(.+?)(?:v\d+)?(?:\.pdf)?/?$")


# arXiv's pre-2007 ids may carry a subject class ("math.AG/0101001"); the id
# itself is "math/0101001".
_SUBJECT_CLASS = re.compile(r"^([a-z-]+)\.[A-Z]{2}/(\d{7})$")


def canonical_arxiv_id(arxiv_id: str) -> str:
    """The id the paper's one address uses: no version, no arXiv path prefix.

    "2005.11401v2" -> "2005.11401"; "abs/2005.11401" -> "2005.11401";
    "hep-th/9711200v1" -> "hep-th/9711200"; "math.AG/0101001" -> "math/0101001".
    Anything else is returned as is.
    """
    m = _VERSIONED.match(arxiv_id or "")
    out = m.group(1) if m else arxiv_id
    sc = _SUBJECT_CLASS.match(out)
    return f"{sc.group(1)}/{sc.group(2)}" if sc else out


def _may_generate(request: Request) -> bool:
    """Whether this visitor may start a new model call on a paper page.

    Groq's free tier is about 100 requests a day per model. Crawlers that pose
    as a browser fetch these fragments too, and spent the whole allowance before
    a reader arrived (doc 06, 2026-12-30). A person's browser reports in about
    1.5 s after the page shows (app/routers/beacon.py).
    """
    return visitor_check.confirmed(request) or features.has_preview(request)


def _wait_for_reader(request: Request, kind: str, arxiv_id: str, again: int, v: int = 1) -> HTMLResponse:
    """A slot that asks for the fragment once more when the script has reported
    in (static/app.js), or nothing when that second ask is still unconfirmed."""
    ai_usage.count(kind, "held" if not again else "held_again")
    if again:
        return HTMLResponse("")
    return templates.TemplateResponse(request, "partials/paper/wait_for_reader.html",
                                      {"kind": kind, "arxiv_id": arxiv_id, "v": v})


async def cached_explanation(paper: dict) -> str | None:
    """The plain-language summary already written for this paper, or None.

    Same key loop as explain(), reading only: a page render never calls a model.
    """
    abstract = paper.get("abstract") or ""
    if not abstract:
        return None
    try:
        models = groq_svc.explanation_models()
        # The page may hold a cut abstract while the summary was written from
        # the full one (explain() fetches and saves it): try that text's keys
        # too. Always through the cache key, never "this paper's newest row":
        # the key carries the prompt version, and a lookup by arxiv_id alone
        # kept serving summaries written under a retired prompt.
        abstracts = [abstract]
        if abstract_svc.is_truncated(abstract):
            full = (await abstract_svc.stored([paper["arxiv_id"]])).get(paper["arxiv_id"])
            if full and full != abstract:
                abstracts.append(full)
        for text_in in abstracts:
            for model in models:
                text = await db.get_explanation(groq_svc.explain_cache_key(paper["arxiv_id"], text_in, model=model))
                if text:
                    return text
    except Exception as e:                      # the page is worth serving without it
        print(f"[paper] explanation cache read failed: {e}")
    return None


def _author_names(paper: dict) -> list[str]:
    raw = paper.get("authors")
    if isinstance(raw, list):
        return [str(a) for a in raw if a]
    if not raw:
        return []
    import json
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(a) for a in parsed if a]
    except (TypeError, ValueError):
        pass
    return [a.strip() for a in str(raw).split(",") if a.strip()]


def paper_jsonld(paper: dict) -> dict:
    """schema.org ScholarlyArticle for the paper page (docs/AEO-PLAN.md).

    Says what the page is about and that its arXiv record is the same work.
    Rendered with |tojson, which escapes <, > and &, so no text can end the
    script element.
    """
    pid = paper["arxiv_id"]
    data = {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "headline": (paper.get("title") or f"arXiv:{pid}")[:300],
        "name": paper.get("title") or f"arXiv:{pid}",
        "url": f"{config.PUBLIC_URL}/p/{pid}",
        "sameAs": f"https://arxiv.org/abs/{pid}",
        "identifier": {"@type": "PropertyValue", "propertyID": "arXiv", "value": pid},
        "isAccessibleForFree": True,
    }
    authors = _author_names(paper)
    if authors:
        data["author"] = [{"@type": "Person", "name": n} for n in authors[:50]]
    published = paper.get("published") or ""
    if published[:4].isdigit():
        data["datePublished"] = published[:10]
    elif paper.get("year"):
        data["datePublished"] = str(paper["year"])
    if paper.get("abstract"):
        data["abstract"] = paper["abstract"]
    return data


@router.get("/api/papers/{arxiv_id:path}/explain", response_class=HTMLResponse)
async def explain(arxiv_id: str, request: Request, v: int = Query(default=1), again: int = Query(default=0)):
    """Plain-language explanation of one paper.

    Fetched by htmx AFTER the page paints rather than rendered inline. The
    generation is a network call to Groq with an 8s ceiling, and the paper page
    must not wait on it — a reader who wants the abstract should never pay for
    a summary they did not ask to wait for. On a cache hit this is one indexed
    SQLite read and returns immediately.

    Shared across users and content-addressed, so the corpus warms itself: the
    second reader of a paper pays nothing.

    A new one is written only for a browser whose script has reported in
    (_may_generate); anyone else gets the stored one, or a slot that asks again.
    """
    paper = await _fetch_one(arxiv_id)
    if paper is None:
        return HTMLResponse(content="")

    abstract = paper.get("abstract") or ""
    bot = bots.is_bot(request)
    if bot:
        # A crawler that renders pages (Googlebot) gets cached text or nothing:
        # never a model call, never an arXiv fetch.
        text = await cached_explanation(paper)
        if not text:
            return HTMLResponse(content="")
        partial = "partials/paper/explanation_body.html" if v == 2 else "partials/explanation.html"
        return templates.TemplateResponse(request, partial, {"explanation": text, "cached": True})
    if not _may_generate(request):
        text = await cached_explanation(paper)
        if text:
            partial = "partials/paper/explanation_body.html" if v == 2 else "partials/explanation.html"
            return templates.TemplateResponse(request, partial, {"explanation": text, "cached": True})
        return _wait_for_reader(request, "explain", arxiv_id, again, v)
    # Write the explanation from the whole abstract when it can be had within a
    # few seconds, rather than caching one written from a stump for everyone.
    if abstract_svc.is_truncated(abstract):
        full = await abstract_svc.ensure(arxiv_id, timeout=4.0)
        if full and len(full) > len(abstract):
            abstract = full
    title = paper.get("title") or ""

    cached = None
    try:
        for model in groq_svc.explanation_models():
            key = groq_svc.explain_cache_key(arxiv_id, abstract, model=model)
            cached = await db.get_explanation(key)
            if cached is not None:
                break
    except Exception as e:                      # cache is an optimisation
        print(f"[paper] explanation cache read failed: {e}")

    text = cached
    runtime_stats.count("explain_cache_hit" if cached is not None else "explain_cache_miss")
    ai_usage.count("explain", "cache_hit" if cached is not None else "cache_miss")
    if text is None:
        generated = await groq_svc.explain_paper_result(title, abstract, arxiv_id)
        text = generated.text
        if text and generated.model:
            try:
                key = groq_svc.explain_cache_key(arxiv_id, abstract, model=generated.model)
                await db.save_explanation(key, arxiv_id, text, generated.model)
            except Exception as e:
                print(f"[paper] explanation cache write failed: {e}")

    # Nothing rather than an apology. The section simply does not appear when
    # there is no honest summary to give — a truncated abstract, no API key, a
    # timeout. An empty slot is quieter than an error the reader cannot act on.
    if not text:
        return HTMLResponse(content="")

    # v=2 is the redesigned summary box, which supplies its own tab and label.
    partial = "partials/paper/explanation_body.html" if v == 2 else "partials/explanation.html"
    return templates.TemplateResponse(
        request, partial,
        {"explanation": text, "cached": cached is not None},
    )


# ── Code link (the redesigned page's Code chip) ─────────────────────────────

CODE_RECHECK_S = 7 * 24 * 3600


def _checked_recently(checked_at: str) -> bool:
    import calendar
    try:
        stamp = calendar.timegm(time.strptime(checked_at, "%Y-%m-%d %H:%M:%S"))
    except (TypeError, ValueError):
        return False
    return time.time() - stamp < CODE_RECHECK_S


@router.get("/api/papers/{arxiv_id:path}/code", response_class=HTMLResponse)
async def code_link(arxiv_id: str, request: Request):
    """The paper's GitHub repository as a chip, or nothing.

    Loaded after the page paints. Answers, "no repository" included, are saved
    in paper_sources and rechecked weekly. Only papers already in our metadata
    are looked up: no arXiv fallback, so an invented id costs nothing.
    """
    if not features.visible("PAPER_PAGE_V2", request) or not paper_source_svc.ID_PATTERN.match(arxiv_id):
        return HTMLResponse("")
    source = await paper_source_svc.get(arxiv_id)
    if source is not None and _checked_recently(source.code_checked_at):
        repo, stars = source.code_repo, source.code_stars
    else:
        known = await turso_svc.fetch_metadata_batch([arxiv_id])
        if arxiv_id not in known:
            return HTMLResponse("")
        found = await hf_papers_svc.fetch_paper_code(
            http_client.get_client(), arxiv_id, user_agent=config.OUTBOUND_USER_AGENT)
        if found is None:                       # lookup failed: show what we had, cache nothing
            repo, stars = (source.code_repo, source.code_stars) if source else ("", None)
        else:
            repo, stars = found
            try:
                await paper_source_svc.save_code_link(arxiv_id, repo, stars)
            except Exception as e:
                print(f"[paper] saving the code link of {arxiv_id} failed: {e}")
    return templates.TemplateResponse(request, "partials/paper/code_chip.html",
                                      {"repo": hf_papers_svc.github_repo(repo), "stars": stars})



# ── What sits near this ──────────────────────────────────────────────────────

@router.get("/api/papers/{arxiv_id:path}/near", response_class=HTMLResponse)
async def near(arxiv_id: str, request: Request,
               user_id: str | None = Cookie(default=None, alias=COOKIE_NAME)):
    """The closest papers by meaning, or nothing.

    Loaded after the page paints. It used to run inside the page itself: two
    Qdrant fan-outs per paper page, most of them for crawlers, which filled the
    io pool readers' searches wait on (29 Dec 2026: p50 13 s here, 5.7 s of
    waiting in search). A crawler runs no script, so it never asks for this.
    """
    if bots.is_bot(request):
        return HTMLResponse("")
    seen: set[str] = set()
    if user_id:
        await us.ensure_loaded(user_id)
        seen = us.all_seen(user_id)
    t0 = time.perf_counter()
    async with _near_gate:
        related = await _related(arxiv_id, seen)
    runtime_stats.record("paper_near", {"total_ms": round((time.perf_counter() - t0) * 1000, 1)})
    if not related:
        return HTMLResponse("")
    name = "near" if features.visible("PAPER_PAGE_V2", request) else "near_cards"
    return templates.TemplateResponse(request, f"partials/paper/{name}.html", {"related": related})


# ── Briefing (three things, how it works, where you'd use this) ──────────────

BRIEFING_WAIT_S = 12.0
_pending_work: set[asyncio.Task] = set()      # strong references (see events._spawn)


async def _known_paper(arxiv_id: str) -> dict | None:
    """Metadata from the sidecar or Turso only: no arXiv fallback, so an invented
    id can't spend a model call or an outside request."""
    if not paper_source_svc.ID_PATTERN.match(arxiv_id):
        return None
    meta = await turso_svc.fetch_metadata_batch([arxiv_id])
    paper = meta.get(arxiv_id)
    return (await abstract_svc.overlay([paper]))[0] if paper else None


@router.get("/api/papers/{arxiv_id:path}/briefing", response_class=HTMLResponse)
async def briefing(arxiv_id: str, request: Request, again: int = Query(default=0)):
    """The briefing fragment, or nothing.

    Generated once per paper version and cached. A reader waits at most
    BRIEFING_WAIT_S; past that the page shows nothing this time and the
    generation finishes in the background for the next visit. In shadow mode
    it generates and stores, and always answers empty. As with explain(), only
    a browser whose script has reported in starts a new one.
    """
    if not features.active("BRIEFING") or bots.is_bot(request):
        return HTMLResponse("")                 # bots never start a model call
    paper = await _known_paper(arxiv_id)
    if paper is None:
        return HTMLResponse("")
    if not _may_generate(request):
        hit = await briefing_svc.stored(arxiv_id)
        if hit is None:
            return _wait_for_reader(request, "briefing", arxiv_id, again)
        if hit[0] != "ok" or not features.visible("BRIEFING", request):
            return HTMLResponse("")
        return templates.TemplateResponse(request, "partials/paper/briefing.html", {
            "briefing": hit[1], "paper_source": await paper_source_svc.get(arxiv_id)})
    work = asyncio.ensure_future(briefing_svc.get_or_generate(
        arxiv_id, paper.get("title") or "", paper.get("abstract") or ""))
    _pending_work.add(work)
    work.add_done_callback(_pending_work.discard)
    try:
        status, result = await asyncio.wait_for(asyncio.shield(work), BRIEFING_WAIT_S)
    except asyncio.TimeoutError:
        return HTMLResponse("")                         # it finishes for the next visit
    if status != "ok" or not features.visible("BRIEFING", request):
        return HTMLResponse("")
    source = await paper_source_svc.get(arxiv_id)
    return templates.TemplateResponse(request, "partials/paper/briefing.html",
                                      {"briefing": result, "paper_source": source})


@router.post("/api/papers/{arxiv_id:path}/report", response_class=HTMLResponse)
async def report_problem(arxiv_id: str, request: Request, feature: str = Form(default=""),
                         reason: str = Form(default=""),
                         user_id: str | None = Cookie(default=None, alias=COOKIE_NAME)):
    """Record a reader's report on generated text; reviewed by hand."""
    if paper_source_svc.ID_PATTERN.match(arxiv_id) and feature in ("briefing", "ask", "explain"):
        try:
            await briefing_svc.report(arxiv_id, feature, reason, user_id)
        except Exception as e:
            print(f"[paper] saving a report failed: {e}")
    return HTMLResponse('<span class="report-done">Thanks — we\'ll look at it.</span>')



# ── Ask this paper ───────────────────────────────────────────────────────────

@router.post("/api/papers/{arxiv_id:path}/ask", response_class=HTMLResponse)
async def ask(arxiv_id: str, request: Request, q: str = Form(default=""), key: str = Form(default=""),
              user_id: str | None = Cookie(default=None, alias=COOKIE_NAME)):
    """One answer bubble for the chat log (app/ask_svc.py).

    Needs the reader's cookie, which the paper page sets: a cookie-less caller
    gets nothing. Suggested questions arrive by key and are cached per paper.
    """
    if not features.visible("ASK", request):
        return HTMLResponse("", status_code=404)
    if not user_id:
        return HTMLResponse("", status_code=400)
    context = {"arxiv_id": arxiv_id, "cap": ask_svc.DAILY_CAP, "paper_source": None}
    question = ask_svc.clean_question(q)
    if key not in ask_svc.SUGGESTED and not key.startswith("fig:") and \
            (not question or len(question) > ask_svc.MAX_QUESTION):
        context["answer"] = {"kind": "invalid",
                             "answer": f"Questions can be up to {ask_svc.MAX_QUESTION} characters."}
        return templates.TemplateResponse(request, "partials/paper/ask_answer.html", context, status_code=400)
    paper = await _known_paper(arxiv_id)
    if paper is None:
        return HTMLResponse("", status_code=404)
    # A suggested question's text is always the server's own, never the form's:
    # its answer is cached for every reader, so a crafted request must not be
    # able to store a different question under that key.
    suggested = None
    if key in ask_svc.SUGGESTED:
        suggested, question = key, ask_svc.SUGGESTED[key]
    elif key.startswith("fig:"):
        full = await paper_source_svc.fulltext(arxiv_id)
        label = next((f.get("label") for f in (full or {}).get("figures", [])
                      if f.get("anchor") == key[4:] and f.get("label")), None)
        if label:
            suggested, question = key, f"Explain {label.lower()}"
    if not question or len(question) > ask_svc.MAX_QUESTION:
        context["answer"] = {"kind": "invalid",
                             "answer": f"Questions can be up to {ask_svc.MAX_QUESTION} characters."}
        return templates.TemplateResponse(request, "partials/paper/ask_answer.html", context, status_code=400)
    # Asking about a paper is a taste signal (weight 0.6, db.TASTE_WEIGHTS). One
    # row per question, written before the answer so a failed answer still counts.
    try:
        await db.log_interaction(user_id=user_id, paper_id=arxiv_id,
                                 event_type="ask", source="paper_page")
    except Exception as e:   # a lost signal must never cost the answer
        print(f"[paper] ask log failed for {arxiv_id}: {e}")
    context["answer"] = await ask_svc.answer(arxiv_id, paper, question, user_id=user_id, suggested=suggested)
    context["paper_source"] = await paper_source_svc.get(arxiv_id)
    return templates.TemplateResponse(request, "partials/paper/ask_answer.html", context)



# ── Feed controls (wide feed) ────────────────────────────────────────────────

UI_EVENTS = {"filter_on", "filter_off", "cardtext"}


@router.post("/api/ui-event")
async def ui_event(request: Request, event: str = Form(default=""), value: str = Form(default=""),
                   query_id: str = Form(default=""),
                   user_id: str | None = Cookie(default=None, alias=COOKIE_NAME)):
    """Record a feed control the reader used; sent with navigator.sendBeacon."""
    if user_id and event in UI_EVENTS:
        try:
            import aiosqlite
            async with aiosqlite.connect(config.DB_PATH) as conn:
                await conn.execute("INSERT INTO ui_events (user_id, event, value, query_id) VALUES (?, ?, ?, ?)",
                                   (user_id, event, value[:80], query_id[:64] or None))
                await conn.commit()
        except Exception as e:
            print(f"[paper] ui event not saved: {e}")
    return HTMLResponse("", status_code=204)
