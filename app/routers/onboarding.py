"""
Onboarding router — Phase 5 Cold-Start.

GET  /onboarding                    → render wizard (redirect to / if done)
POST /api/onboarding/categories     → save selected category groups
POST /api/onboarding/describe       → suggest areas for a described interest (JSON)
GET  /api/onboarding/seed-search    → search for seed papers (HTMX partial)
POST /api/onboarding/complete       → mark done, redirect to /
POST /api/onboarding/skip           → mark done (no categories), redirect to /
POST /api/feed/areas                → fields ticked inside a first-visit feed
"""
import uuid
from fastapi import APIRouter, Request, Cookie, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from app import bots, db, discovery_svc
from app.config import AREA_COVERAGE_NOTES, COOKIE_NAME, COOKIE_MAX_AGE, CATEGORY_GROUPS
from app.templates_env import templates

# Reuse the hybrid search backend for seed paper discovery
from app import hybrid_search_svc, arxiv_svc, turso_svc

router = APIRouter()

# "Describe what you work on": the sentence is searched like any query, never
# stored, and the areas its top papers sit in are suggested for the reader to
# confirm. Doc 06 cites Sanner et al. 2023: language-based preferences are
# competitive with item-based ones near cold start, and newcomers often can't
# map their work onto arXiv's area names.
_DESCRIBE_MAX_CHARS = 300
_DESCRIBE_PAPERS = 20


def _description(value: object) -> str:
    return value.strip()[:_DESCRIBE_MAX_CHARS] if isinstance(value, str) else ""


def _validated_categories(value: object) -> list[str]:
    """One category contract for onboarding JSON and the preference form."""
    if (not isinstance(value, list) or len(value) > 8
            or any(not isinstance(c, str) or c not in CATEGORY_GROUPS for c in value)):
        raise HTTPException(422, "Choose up to 8 available areas.")
    return list(dict.fromkeys(value))


@router.get("/interests", response_class=HTMLResponse)
async def interests_page(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    user_id = user_id or str(uuid.uuid4())
    state = await db.get_onboarding_state(user_id)
    resp = templates.TemplateResponse(request, "interests.html", {
        "categories": CATEGORY_GROUPS,
        "selected": state["selected_categories"] if state else [],
    })
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.post("/interests")
async def update_interests(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    user_id = user_id or str(uuid.uuid4())
    form = await request.form()
    selected = form.getlist("categories")
    try:
        valid = _validated_categories(selected)
    except HTTPException as exc:
        resp = templates.TemplateResponse(request, "interests.html", {
            "categories": CATEGORY_GROUPS, "selected": selected, "error": exc.detail,
        }, status_code=422)
        resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
        return resp
    await db.save_onboarding_categories(user_id, valid)
    resp = RedirectResponse("/", status_code=303)
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding_page(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    user_id = user_id or str(uuid.uuid4())

    # If already completed, go home
    state = await db.get_onboarding_state(user_id)
    if state and state["onboarding_completed"]:
        resp = RedirectResponse("/", status_code=302)
        resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
        return resp

    # Load any previously selected categories (if they started but didn't finish)
    selected = state["selected_categories"] if state else []

    resp = templates.TemplateResponse(
        request,
        "onboarding.html",
        {
            "categories": CATEGORY_GROUPS,
            "coverage": AREA_COVERAGE_NOTES,
            "selected": selected,
        },
    )
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.post("/api/onboarding/categories", response_class=HTMLResponse)
async def save_categories(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Save selected categories and return the seed search step (HTMX partial)."""
    user_id = user_id or str(uuid.uuid4())

    # Parse JSON body from the HTMX request
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(422, "Expected selected areas.")
    categories = body.get("categories", [])

    # Validate: must be valid group keys
    valid = _validated_categories(categories)
    await db.save_onboarding_categories(user_id, valid)
    # A described interest opens step 2 on papers for that description.
    described = _description(body.get("describe"))

    # Return the seed search step partial
    from app import user_state as us
    state = await us.ensure_loaded(user_id)
    seed_count = len(state.positives)

    resp = templates.TemplateResponse(
        request,
        "partials/seed_search.html",
        {
            "seed_count": seed_count,
            "seed_target": 5,
            "suggestions": True,
            "query": described,
        },
    )
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.post("/api/onboarding/describe")
async def describe_work(request: Request):
    """Suggest areas for a reader's own description of their work.

    Searches the description with no LLM rewrite, so it reaches no model and
    is not stored, and answers the areas its top papers sit in, with how many
    papers matched and the best one's title, so the suggestion shows its
    evidence.
    """
    try:
        body = await request.json()
    except ValueError:
        body = None
    text = _description(body.get("text") if isinstance(body, dict) else None)
    if not text:
        raise HTTPException(422, "Describe what you work on.")
    papers: list[dict] = []
    try:
        ids = await hybrid_search_svc.search(text, limit=_DESCRIBE_PAPERS, use_rewrite=False)
        if ids:
            meta = await turso_svc.fetch_metadata_batch(ids)
            papers = [meta[aid] for aid in ids if aid in meta]
    except Exception as e:
        print(f"[onboarding] describe search failed: {e}")
    areas = discovery_svc.areas_for_papers(papers)
    return JSONResponse({
        "areas": [{"key": k, "name": CATEGORY_GROUPS[k]["name"]} for k in areas],
        "matched": len(papers),
        "example": papers[0].get("title", "") if papers and areas else "",
    })


@router.get("/api/onboarding/seed-search", response_class=HTMLResponse)
async def seed_search(
    request: Request,
    q: str = "",
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Search for papers to save as seed interests during onboarding."""
    # Onboarding is for people: a crawler or script gets an empty list, and
    # never a search (the rewriter is a Groq call) or a cookie (§3.11).
    from app import bots
    if bots.is_bot(request):
        return HTMLResponse("")
    user_id = user_id or str(uuid.uuid4())

    papers = []
    if q.strip():
        try:
            results = await hybrid_search_svc.search(q.strip(), limit=6)
            arxiv_ids = results  # search() returns list[str] directly
            if arxiv_ids:
                meta = await turso_svc.fetch_metadata_batch(arxiv_ids)
                missing = [aid for aid in arxiv_ids if aid not in meta]
                if missing:
                    try:
                        arxiv_meta = await arxiv_svc.fetch_metadata_batch(missing)
                        meta.update(arxiv_meta)
                    except Exception:
                        pass
                papers = [meta[aid] for aid in arxiv_ids if aid in meta]
        except Exception as e:
            print(f"[onboarding] seed search failed: {e}")
        if not papers:
            try:
                papers = await arxiv_svc.search(q.strip(), max_results=6)
            except Exception as e:
                print(f"[onboarding] keyword fallback failed: {e}")
    else:
        categories = await db.get_user_category_groups(user_id)
        if categories:
            try:
                papers = await discovery_svc.starter_papers(categories, limit=12)
            except Exception as e:
                print(f"[onboarding] starter suggestions unavailable: {e}")
    saved_ids = {r["paper_id"] for r in await db.get_current_feedback(user_id)
                 if r["event_type"] == "save"}
    papers = [{**p, "saved": p["arxiv_id"] in saved_ids} for p in papers]

    # HTMX request: return ONLY the results partial (swap target = #seed-results).
    # The full seed_search.html panel is rendered by save_categories() during the
    # step 1 → step 2 transition; subsequent searches must not re-render the whole
    # panel or it nests inside #seed-results and duplicates the wizard.
    resp = templates.TemplateResponse(
        request,
        "partials/seed_results.html",
        {"papers": papers, "query": q, "suggestions": not q.strip()},
    )
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.post("/api/onboarding/complete")
async def complete_onboarding(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Mark onboarding as complete and redirect to home."""
    user_id = user_id or str(uuid.uuid4())
    await db.complete_onboarding(user_id)
    resp = RedirectResponse("/", status_code=303)
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.post("/api/feed/areas", response_class=HTMLResponse)
async def pick_feed_areas(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Fields ticked inside a first-visit feed (partials/pick_fields.html): save
    them, then have the page load a feed for them. Nothing ticked just reloads."""
    if bots.is_bot(request):
        return HTMLResponse("", status_code=204)
    user_id = user_id or str(uuid.uuid4())
    valid = _validated_categories((await request.form()).getlist("areas"))
    if valid:
        await db.save_onboarding_categories(user_id, valid)
    resp = templates.TemplateResponse(request, "partials/feed_reload.html", {"count": 5})
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.post("/api/onboarding/skip")
async def skip_onboarding(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Skip onboarding entirely — mark as complete with no categories."""
    user_id = user_id or str(uuid.uuid4())
    await db.complete_onboarding(user_id)
    resp = RedirectResponse("/", status_code=303)
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp
