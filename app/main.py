"""
FastAPI application entry point.

Routes:
  GET  /          → home (recs + search bar) — redirects to /onboarding for new users
  GET  /onboarding → onboarding wizard (Phase 5)
  GET  /search    → search router
  POST /api/papers/{id}/save           → events router
  POST /api/papers/{id}/not-interested → events router
  GET  /api/recommendations            → recommendations router
"""
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request, Cookie
from fastapi.responses import (HTMLResponse, JSONResponse,
                               PlainTextResponse, Response)
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from app import db
from app.config import APP_TITLE, COOKIE_NAME, COOKIE_MAX_AGE
from app.templates_env import templates
from app.routers import (admin, search, events, recommendations, saved, onboarding,
                         health, collections, paper, figures, trending, library, seo, pages, reports, share, digest, daily, beacon)


@asynccontextmanager
async def _mcp_running():
    mcp = globals().get("_mcp")
    if mcp is None:
        yield
        return
    async with mcp.running():
        yield


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app import compute_pool
    compute_pool.configure_gil()
    await db.init_db()

    # Restore user data from Turso and start replicating.
    # DB_PATH is /tmp on HF Spaces, so without this every save, EWMA profile,
    # cluster and onboarding record is destroyed on each rebuild.
    try:
        from app import turso_sync
        await turso_sync.start()
    except Exception as e:
        print(f"[main] Turso sync unavailable ({e}) -- user data is ephemeral")
    # Phase 3: Warm up BGE-M3 at startup (graceful — app works without it)
    try:
        import asyncio
        from app import embed_svc
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, embed_svc.get_model)
        print("[main] BGE-M3 model loaded -- hybrid search ready")
    except Exception as e:
        print(f"[main] BGE-M3 not loaded ({e}) -- search will be keyword-only (FTS5)")
    
    # Eagerly warm up Cross-Encoder Reranker at startup (graceful fallback)
    try:
        import asyncio
        from app import reranker_bge_svc
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, reranker_bge_svc.get_reranker)
        print("[main] Cross-Encoder Reranker loaded -- high relevance search ready")
    except Exception as e:
        print(f"[main] Reranker not loaded ({e}) -- search will fall back to RRF rankings")

    # Phase 6.5 B3: Prune old cluster snapshots (>30 days)
    try:
        pruned = await db.prune_old_snapshots(retention_days=30)
        if pruned:
            print(f"[main] Pruned {pruned} old cluster snapshot rows")
    except Exception as e:
        print(f"[main] Snapshot pruning skipped: {e}")

    # Feed impressions grow with every page served and are only a "do not show
    # this again yet" set, so anything this old has no influence on the feed.
    try:
        pruned = await db.prune_impressions(retention_days=90)
        if pruned:
            print(f"[main] Pruned {pruned} old feed impression rows")
    except Exception as e:
        print(f"[main] Impression pruning skipped: {e}")

    # The exposure log is append-only and the highest-volume table here, so it
    # needs its own ceiling. Longer retention than impressions: an impression
    # stops mattering once it stops suppressing, an exposure is evaluation data.
    try:
        pruned = await db.prune_exposures(retention_days=180)
        if pruned:
            print(f"[main] Pruned {pruned} old feed exposure rows")
    except Exception as e:
        print(f"[main] Exposure pruning skipped: {e}")
    # After the models are in memory, so the read does not compete with loading
    # them from the same disk. Background thread; the app serves meanwhile.
    from app import local_meta
    if local_meta.start_warmup():
        print("[main] sidecar page-cache warm-up started")
    from app import discovery_svc
    discovery_svc.start_prewarm()
    from app import ai_usage, analytics, figure_prewarm, figure_store, hn_svc, keep_warm, trending_shelf, trending_topics
    await keep_warm.start()
    await figure_store.start()
    await figure_prewarm.start()
    await trending_shelf.start()
    await trending_topics.start()
    await hn_svc.start()
    await ai_usage.start()
    await analytics.start()
    from app import ops_digest, plain_prewarm
    await ops_digest.start()
    await plain_prewarm.start()
    from app import indexnow, search_start
    await indexnow.start()
    await search_start.start()
    try:
        # The MCP server's task group lives in the app's lifespan: a mounted
        # app's own lifespan would never run (app/mcp_server.py).
        async with _mcp_running():
            yield
    finally:
        from app import abstract_svc, figure_prewarm, figure_store, hn_svc, keep_warm, paper_source_svc, trending_shelf, trending_topics
        from app import llm_router
        # Each stop is guarded on its own: one raising used to skip every stop
        # after it and the Turso flush below, losing the last minute of saves
        # (audit F8). The flush stays last so it carries what these write.
        for name, stop in (
            ("keep_warm", keep_warm.stop),
            ("figure_prewarm", figure_prewarm.stop), ("figure_store", figure_store.stop), ("trending_shelf", trending_shelf.stop),
            ("trending_topics", trending_topics.stop), ("hn_svc", hn_svc.stop),
            ("ai_usage", ai_usage.stop), ("analytics", analytics.stop), ("ops_digest", ops_digest.stop),
            ("plain_prewarm", plain_prewarm.stop), ("indexnow", indexnow.stop), ("search_start", search_start.stop),
            ("abstract_svc", abstract_svc.stop), ("paper_source_svc", paper_source_svc.stop),
            ("llm_router", llm_router.aclose), ("starter_prewarm", discovery_svc.stop_prewarm),
        ):
            try:
                await stop()
            except Exception as e:
                print(f"[main] {name} stop failed: {e}")

    # Final flush so the last sync interval is not lost on shutdown.
    try:
        from app import turso_sync
        await turso_sync.stop()
    except Exception as e:
        print(f"[main] Turso final flush skipped: {e}")

    # Close the shared connection pool after the final flush, since that flush
    # goes through it.
    try:
        from app import http_client
        await http_client.aclose()
    except Exception as e:
        print(f"[main] HTTP pool close skipped: {e}")


app = FastAPI(title=APP_TITLE, lifespan=lifespan)


# ── Compression ──────────────────────────────────────────────────────────────
#
# 117KB of CSS+JS was served uncompressed on every load. Measured: styles.css
# 57.6KB -> 15.6KB (72%), htmx.min.js 48.1KB -> 15.7KB (67%), app.js 11.3KB ->
# 3.8KB (66%); 117KB -> 35KB overall, a 70% saving. Text/HTML responses benefit
# too, and the feed fragment is the largest thing this app returns.
#
# minimum_size skips the tiny htmx fragments, where the gzip header plus the
# CPU cost is not worth it — this box has 2 vCPUs.
app.add_middleware(GZipMiddleware, minimum_size=800)


# ── Response headers ─────────────────────────────────────────────────────────

# Filenames under /static are stable across deploys, so `immutable` would pin a
# stale stylesheet in every returning visitor's cache until they hard-reloaded.
# A one-hour max-age plus revalidation gets most of the benefit — the browser
# stops re-fetching 117KB on every navigation — without that trap. Going
# immutable needs a content hash in the URL first.
_STATIC_CACHE_CONTROL = "public, max-age=3600, must-revalidate"


@app.middleware("http")
async def _security_and_cache_headers(request: Request, call_next):
    """Baseline response headers.

    No CSP here. The templates use inline `onclick` handlers and an inline
    theme-restore script that has to run before first paint, so a meaningful
    policy needs either per-response hashes or a refactor of both — more than a
    header, and worth doing deliberately rather than as a side effect.
    """
    response = await call_next(request)

    # Stops a browser from second-guessing our Content-Type, which is how a
    # user-supplied string ends up executed as script.
    response.headers.setdefault("X-Content-Type-Options", "nosniff")

    # Every card links out to arxiv.org. Without this the full referring URL
    # goes with it — including the user's search query.
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

    if request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", _STATIC_CACHE_CONTROL)
    else:
        # One URL, two bodies: htmx asks /search?q=... for the results alone, a
        # browser asks it for the whole page. Without Vary, the Back button could
        # show the cached results fragment as the page (no header, no styles);
        # htmx fragments are not worth caching at all.
        vary = response.headers.get("Vary", "")
        if "hx-request" not in vary.lower():
            response.headers["Vary"] = f"{vary}, HX-Request" if vary else "HX-Request"
        if request.headers.get("HX-Request"):
            response.headers.setdefault("Cache-Control", "no-store")

    # ?preview=<token> turns on the owner's preview of switched features for
    # this browser; ?preview=off turns it off. See app/features.py.
    if "preview" in request.query_params:
        from app import features
        features.apply_preview_cookie(request, response)

    # What the reader did, for /admin/readers (app/analytics.py). In-memory
    # counts only; never slows or fails the request.
    try:
        from app import analytics
        analytics.observe(request, response.status_code, response.headers.get("content-type", ""))
    except Exception as e:  # pragma: no cover - defensive
        from app import errors
        errors.report("analytics", "counting a request failed", e)

    return response


@app.middleware("http")
async def _rate_limit(request: Request, call_next):
    """Throttle the quota-hungry endpoints; see app/rate_limit.py.

    Wrapped in try/except on purpose. This sits in front of every request, so a
    fault in the limiter would take down the whole app -- for a feature whose
    only job is to shed load. Any error here allows the request through.
    """
    try:
        from app import rate_limit
        allowed, retry_after = rate_limit.check(
            request.url.path, rate_limit.client_key(request))
        if not allowed:
            return PlainTextResponse(
                "Too many requests. Please slow down.",
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
    except Exception as e:  # pragma: no cover - defensive
        print(f"[main] rate limiter skipped ({e})")
    return await call_next(request)


class HeadAsGet:
    """Answer HEAD like GET, without the body.

    FastAPI routes declared with GET answer HEAD with 405, and link checkers,
    some crawlers and preview fetchers read that as a dead link
    (docs/AEO-PLAN.md). The app below sees a GET on a *copy* of the scope: the
    server's own scope keeps "HEAD", which is how uvicorn knows to send no body.
    The copy carries bots.HEAD_FLAG, so a HEAD never logs a click or an exposure.
    Added last, so it is the outermost middleware.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "HEAD":
            return await self.app(scope, receive, send)
        from app import bots

        async def send_headers_only(message):
            if message["type"] == "http.response.body":
                message = {**message, "body": b""}
            await send(message)

        await self.app({**scope, "method": "GET", bots.HEAD_FLAG: True}, receive, send_headers_only)


app.add_middleware(HeadAsGet)


# Serve static files (CSS, JS, images)
app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(search.router)
app.include_router(events.router)
app.include_router(recommendations.router)
app.include_router(trending.router)
app.include_router(reports.router)   # after trending: /trending/<yyyy-mm> must not shadow /trending/lasting
app.include_router(saved.router)
app.include_router(onboarding.router)
app.include_router(health.router)
app.include_router(collections.router)
app.include_router(paper.router)
app.include_router(figures.router)
app.include_router(admin.router)
app.include_router(library.router)
app.include_router(seo.router)
app.include_router(share.router)
app.include_router(digest.router)
app.include_router(daily.router)
app.include_router(beacon.router)
# The agent API (app/agent_api.py; switch AGENT_API). Guarded like `space`:
# a fault here must never stop the site.
try:
    from app.routers import agent_v1 as _agent_v1
    app.include_router(_agent_v1.router)
except Exception as _e:  # pragma: no cover - defensive
    print(f"[main] agent API unavailable ({_e})")
# The MCP server (app/mcp_server.py): its one route added as an exact path,
# never mounted (a mount redirects /mcp to an http:// /mcp/ behind the proxy).
_mcp = None
try:
    from app import mcp_server as _mcp
    # "/mcp/" answers too, rather than FastAPI redirecting it to an http://
    # address behind the proxy, which MCP clients refuse to follow.
    from starlette.routing import Route as _Route
    for _path in ("/mcp", "/mcp/"):
        app.router.routes.append(_Route(_path, endpoint=_mcp.Endpoint(), methods=["GET", "POST", "DELETE"]))
except Exception as _e:  # pragma: no cover - defensive
    _mcp = None
    print(f"[main] MCP server unavailable ({_e})")
app.include_router(pages.router)
# researchit-space (3D map client) JSON API. Guarded the same way as the Turso
# sync and BGE-M3 warmup above: this router is additive, and a fault inside it
# must never stop the main app from serving.
try:
    from app.routers import space as _space
    app.include_router(_space.router)
except Exception as _e:
    print(f"[main] space JSON API unavailable ({_e}) -- map client features disabled")


@app.get("/", response_class=HTMLResponse)
async def home(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    from app import bots
    if bots.is_bot(request):
        # Crawlers and answer engines get the front page with no cookie, no
        # reader state and no exposure rows (app/bots.py; CLAUDE.md §3.11).
        from app.routers import welcome
        return await welcome.render(request, None, started=False)
    user_id = user_id or str(uuid.uuid4())

    # A visitor without a finished onboarding gets the front page, not the
    # form (doc 06, 2026-11-17): search and the week's papers first, with
    # "Personalise your feed" one click away. Anyone who has made a decision
    # (saved, un-saved or passed, from the front page too) is marked onboarded
    # and gets the feed.
    onboarding_state = await db.get_onboarding_state(user_id)
    if onboarding_state is None or not onboarding_state["onboarding_completed"]:
        # Opens do not count: a direct /p/ visit logs a `view`, and treating
        # that as history sent shared-link visitors past onboarding for good.
        interactions = await db.get_user_interactions(
            user_id, event_types=["save", "unsave", "not_interested"], limit=1)
        if interactions:
            await db.complete_onboarding(user_id)
        else:
            from app.routers import welcome
            resp = await welcome.render(request, user_id, started=onboarding_state is not None)
            resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
            return resp

    from app import user_state as us
    state = await us.ensure_loaded(user_id)

    # The masthead is rendered HERE rather than inside the feed fragment.
    #
    # It began life in the fragment because only the fragment knew the issue
    # number and date. That cost the homepage its only <h1>: the fragment is
    # fetched by htmx after first paint, so the delivered HTML had no heading
    # at all — bad for screen readers, for crawlers, and for anyone whose feed
    # request fails or is slow. It also meant the page title did not appear
    # until the whole tier cascade had run, which can take seconds.
    #
    # Both facts the masthead needs are cheap and available here: the date is
    # local, and count_feed_issues() is one indexed SQLite count.
    issue_now = datetime.now(timezone.utc)
    resp = templates.TemplateResponse(
        request,
        "index.html",
        {
            "has_recs": state.has_enough_for_recs(),
            # The library, not the 20-item retrieval deque (audit F12).
            "save_count": sum(1 for r in await db.get_current_feedback(user_id)
                              if r["event_type"] == "save"),
            # The server's date is UTC, a day behind a reader in India until
            # 05:30 (audit F12). app.js rewrites each <time class="local-date">
            # in the reader's own time zone; this text is the no-script fallback.
            "issue_date": issue_now.strftime("%A %-d %B %Y"),
            "issue_iso": issue_now.isoformat(timespec="seconds"),
            "issue_number": await db.count_feed_issues(user_id),
        },
    )
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


# ── HTML 404 ─────────────────────────────────────────────────────────────────

@app.exception_handler(404)
async def _not_found(request: Request, exc):
    """Render a real page for a wrong URL.

    Content-negotiated by path rather than by Accept header: htmx sends
    `Accept: */*`, so keying on Accept would hand HTML to the JSON callers and
    defeat the point. Everything under /api/ and /healthz keeps the JSON shape
    its callers parse; every human-facing route gets the normal layout.
    """
    path = request.url.path
    if path.startswith(("/api/", "/healthz", "/v1", "/mcp")):
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    return templates.TemplateResponse(request, "not_found.html", {}, status_code=404)
