"""
Curated reading collections.

GET  /collections                     – index of every curated collection
GET  /collections/{slug}              – anchors, plus medoid-matched recent work
POST /api/collections/{slug}/follow   – seed the user's profile from the anchors
POST /api/collections/{slug}/unfollow

Why this exists
---------------
Cold start asks a new user to pick arXiv categories, but `cs.LG` is ~302k
papers -- far too coarse to retrieve against. A collection is a much sharper
signal, and following one replays its anchors through the ordinary save path,
which puts the user straight past the >=5-save threshold into Tier 1
multi-interest clustering. It skips the weakest part of the pipeline entirely.

Semantic Scholar's Research Feeds work the same way -- the feed is seeded from
a curated Library folder, with a stated minimum of "5 relevant papers... and 3
non-relevant". Every collection here carries at least 6 anchors, so one click
clears that budget.
"""
import uuid

from fastapi import APIRouter, Cookie, Request
from fastapi.responses import HTMLResponse

from app import arxiv_svc, bots, card_data, collections_svc, config, db, figure_prewarm, turso_svc, user_state as us
from app.routers import share
from app.config import COOKIE_NAME, COOKIE_MAX_AGE
from app.templates_env import templates

router = APIRouter()


async def _hydrate(arxiv_ids: list[str], state) -> dict[str, dict]:
    """arxiv_id -> metadata dict, with saved/dismissed flags for the card."""
    if not arxiv_ids:
        return {}
    meta = await turso_svc.fetch_metadata_batch(arxiv_ids)
    missing = [a for a in arxiv_ids if a not in meta]
    if missing:
        try:
            meta.update(await arxiv_svc.fetch_metadata_batch(missing))
        except Exception as e:
            print(f"[collections] arXiv fallback failed for {len(missing)}: {e}")
    try:
        await db.cache_turso_metadata_batch(list(meta.values()))
    except Exception as e:
        print(f"[collections] metadata cache write skipped: {e}")

    saved = set(state.positive_list) if state else set()
    for aid, m in meta.items():
        m["saved"] = aid in saved
        m["dismissed"] = False
    return meta


async def list_covers(cols: list[dict], request: Request) -> dict[str, list[dict]]:
    """slug -> the figures of its first papers that can be shown at once.

    From figures already saved (local reads). Lists are ~90 papers in all: a
    person opening a page with lists on it queues the ones still without a
    figure, so the covers fill in.
    """
    fig_rows = [{"arxiv_id": a["id"]} for c in cols for a in c["anchors"][:8]]
    await card_data.add_figures(fig_rows, request)
    from app.routers.figures import is_ready
    saved_figs = {r["arxiv_id"]: r["card_figure"] for r in fig_rows if r.get("card_figure")}
    # Only figures that can be served at once: a cover is decoration, and a
    # thumbnail a deploy wiped would come from arXiv one by one (blank tiles).
    figs = {aid: f for aid, f in saved_figs.items() if is_ready(f["url"])}
    if not bots.is_bot(request):
        await figure_prewarm.queue_shown([r["arxiv_id"] for r in fig_rows if r["arxiv_id"] not in saved_figs])
        # Read but not made here yet: make them in the background for next time.
        figure_prewarm.enqueue_ahead([aid for aid in saved_figs if aid not in figs])
    return {c["slug"]: [figs[a["id"]] for a in c["anchors"][:8] if a["id"] in figs] for c in cols}


@router.get("/collections", response_class=HTMLResponse)
async def collections_index(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    user_id = user_id or str(uuid.uuid4())
    cols = collections_svc.load_all()
    followed = await db.get_followed_slugs(user_id)

    # Preview the first three titles per collection, the same two-tier
    # index -> detail shape Hugging Face Collections uses. Titles only: this
    # page must stay one metadata round trip regardless of collection count.
    preview_ids = [a["id"] for c in cols for a in c["anchors"][:3]]
    meta = await turso_svc.fetch_metadata_batch(preview_ids) if preview_ids else {}

    covers = await list_covers(cols, request)

    view = []
    for c in cols:
        previews = [
            (meta.get(a["id"]) or {}).get("title", "").strip()
            for a in c["anchors"][:3]
        ]
        view.append({
            **c,
            "previews": [p for p in previews if p],
            "covers": covers[c["slug"]][:3],
            "following": c["slug"] in followed,
        })

    resp = templates.TemplateResponse(
        request, "collections.html", {
            "collections": view,
            "og_title": "Reading lists for AI research — ResearchIT",
            "og_description": (f"{len(view)} short reading lists on single topics in AI research, from "
                               "retrieval-augmented generation to world models; each paper has a note on why to read it."),
        },
    )
    if not bots.is_bot(request):
        resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


@router.get("/collections/{slug}", response_class=HTMLResponse)
async def collection_detail(
    slug: str,
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    bot = bots.is_bot(request)
    user_id = None if bot else user_id
    user_id = user_id or str(uuid.uuid4())
    col = collections_svc.get(slug)
    if col is None:
        # The page says "everything available is listed below", so list it
        # (titles and blurbs only: no metadata fetch for a wrong address).
        followed = set() if bot else await db.get_followed_slugs(user_id)
        listed = [{**c, "previews": [], "following": c["slug"] in followed}
                  for c in collections_svc.load_all()]
        resp = templates.TemplateResponse(
            request, "collections.html",
            {"collections": listed, "not_found": slug}, status_code=404,
        )
        if not bot:
            resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
        return resp

    # A crawler gets the same lists with no reader state (app/bots.py).
    state = us.UserState() if bot else await us.ensure_loaded(user_id)
    anchor_ids = [a["id"] for a in col["anchors"]]

    # The extension is best-effort. A vector-store hiccup should cost the
    # "recent work" section, never the curated list -- which is the part with
    # editorial value and the part that works with no network at all.
    try:
        extended_ids = await collections_svc.extend(slug, exclude=set() if bot else us.all_seen(user_id))
    except Exception as e:
        print(f"[collections] extend failed for {slug}: {e}")
        extended_ids = []

    meta = await _hydrate(anchor_ids + extended_ids, state)

    anchors = []
    for i, a in enumerate(col["anchors"]):
        m = meta.get(a["id"])
        if m:
            anchors.append({**m, "note": a["note"], "ordinal": i + 1})

    extended = [meta[a] for a in extended_ids if a in meta]
    # Each paper's saved figure and plain summary (local reads only).
    anchors = await card_data.enrich(anchors, request)
    extended = await card_data.enrich(extended, request)
    if not bot:
        await figure_prewarm.queue_shown([p["arxiv_id"] for p in anchors + extended if not p.get("card_figure")])
    followed = set() if bot else await db.get_followed_slugs(user_id)

    resp = templates.TemplateResponse(
        request, "collection_detail.html",
        {
            "collection": col,
            "anchors": anchors,
            "extended": extended,
            "following": slug in followed,
            "og_title": f"{col['title']}: a reading list — ResearchIT",
            "og_description": _describe(col, len(anchors)),
            "og_image": share.card_url("list", slug),
            "jsonld": _itemlist(col, anchors),
        },
    )
    if not bots.is_bot(request):
        resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


def _describe(col: dict, n: int) -> str:
    """The collection's meta description: its blurb, led by what it is."""
    blurb = " ".join((col.get("blurb") or "").split())
    lead = f"{n} papers to read on {col['title']}, in order, each with a note on why it matters."
    text = f"{lead} {blurb}".strip()
    return text if len(text) <= 300 else text[:297].rsplit(" ", 1)[0] + "…"


def _itemlist(col: dict, anchors: list[dict]) -> dict:
    """schema.org ItemList: the reading list in order (docs/AEO-PLAN.md)."""
    return {
        "@context": "https://schema.org",
        "@type": "ItemList",
        "name": f"{col['title']}: a reading list",
        "description": col.get("blurb") or "",
        "url": f"{config.PUBLIC_URL}/collections/{col['slug']}",
        "numberOfItems": len(anchors),
        "itemListElement": [
            {"@type": "ListItem", "position": a["ordinal"], "url": f"{config.PUBLIC_URL}/p/{a['arxiv_id']}",
             "name": a.get("title") or a["arxiv_id"], **({"description": a["note"]} if a.get("note") else {})}
            for a in anchors],
    }


@router.post("/api/collections/{slug}/follow", response_class=HTMLResponse)
async def follow(
    slug: str,
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Seed the user's profile from a collection's anchors.

    Each anchor goes through the ordinary save path, so the EWMA update, the
    interaction log and the clustering threshold all behave exactly as they do
    for a hand-saved paper. No separate code path means no separate bugs, and
    the profile a follow produces is indistinguishable from one built by hand.
    """
    user_id = user_id or str(uuid.uuid4())
    col = collections_svc.get(slug)
    if col is None:
        return _fragment(request, user_id, None, False, 0)

    ids = [a["id"] for a in col["anchors"]]
    state = await us.ensure_loaded(user_id)
    already = set(state.positive_list)
    seeded = 0
    vectorised = 0

    for pos, aid in enumerate(ids):
        if aid in already:
            continue
        try:
            if await _save_one(user_id, aid, pos, slug):
                vectorised += 1
            seeded += 1
        except Exception as e:
            # One unresolvable paper must not abandon the rest of the seed.
            print(f"[collections] seeding {aid} from {slug} failed: {e}")

    # Saving and profile-seeding are different things, and only the second one
    # makes the feed change. If the vector store cannot resolve the anchors the
    # follow still "works" -- papers land in the library -- while doing nothing
    # at all to recommendations. Say so loudly rather than let it pass.
    #
    # The usual cause is a partially configured vector store. A dev machine
    # with only the primary shard set resolves nothing after ~2021, so every
    # modern collection seeds zero vectors while looking fine.
    if seeded and vectorised < seeded:
        print(f"[collections] {slug}: seeded {seeded} saves but only {vectorised} "
              f"vectors -- profile is under-trained. Check shard configuration.")

    await db.follow_collection(user_id, slug)
    return _fragment(request, user_id, col, True, seeded)


@router.post("/api/collections/{slug}/unfollow", response_class=HTMLResponse)
async def unfollow(
    slug: str,
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Stop following.

    Deliberately does NOT unsave the anchors or rewind the profile: the EWMA is
    a lossy running average with no exact inverse, so "undoing" a follow would
    leave a permanent smudge rather than restoring the previous state. The
    papers stay in the library, where the user can remove them individually.
    """
    user_id = user_id or str(uuid.uuid4())
    await db.unfollow_collection(user_id, slug)
    return _fragment(request, user_id, collections_svc.get(slug), False, 0)


async def _save_one(user_id: str, arxiv_id: str, position: int, slug: str) -> bool:
    """Record one anchor exactly as events.py records a manual save.

    Returns True if the EWMA profile was actually updated -- i.e. the vector
    store resolved this paper. A save without a vector is a library entry that
    teaches the recommender nothing, and the caller needs to tell those apart.
    """
    import numpy as np
    from app import qdrant_svc
    from app.recommend import profiles

    await db.log_interaction(
        user_id=user_id,
        paper_id=arxiv_id,
        event_type="save",
        source="collection",
        position=position,
        query_id=f"collection:{slug}",
        ranker_version="collection_seed",
        candidate_source=f"collection:{slug}",
        cluster_id=None,
        # Deterministic by construction: following a collection shows exactly
        # these papers, so the propensity genuinely is 1.0 (CLAUDE.md 3.11).
        propensity=1.0,
        policy_id="collection_seed",
    )
    us.record_positive(user_id, arxiv_id)

    vectors = await qdrant_svc.get_paper_vectors([arxiv_id])
    vec = vectors.get(arxiv_id)
    if vec is None:             # numpy array: `not vec` would raise
        return False
    await profiles.update_on_save(user_id, np.asarray(vec, dtype=np.float32))
    return True


def _fragment(request: Request, user_id: str, col: dict | None,
              following: bool, seeded: int):
    resp = templates.TemplateResponse(
        request, "partials/follow_button.html",
        {"collection": col, "following": following, "seeded": seeded},
    )
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp
