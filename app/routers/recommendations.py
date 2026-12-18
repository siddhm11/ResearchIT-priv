"""
Recommendations router.

GET /api/recommendations
  – Called by HTMX on page load (hx-trigger="load")
  – Returns the recommendations partial HTML

Recommendation pipeline (cascading fallback):
  Phase 2b / 4.1: Multi-interest clustering → quota fusion     (≥5 saves)
  Phase 2a:       EWMA long-term vector → single vector search  (≥3 saves)
  Phase 1:        Qdrant BEST_SCORE Recommend API with raw IDs  (≥1 save)

Phase 4 changes vs Phase 2b:
  - RRF replaced with importance-weighted quota fusion (doc 06 §3.1)
  - Hungarian matching stabilises cluster IDs across reclusters (4.2)
"""
import asyncio
import random
import time
import uuid
import weakref
from collections import OrderedDict

import numpy as np
from fastapi import APIRouter, Request, Cookie
from fastapi.responses import HTMLResponse
from app import bots, card_data, config, db, discovery_svc, errors, feed_rows, features, figure_prewarm, plain_prewarm, qdrant_svc, arxiv_svc, runtime_stats, trending_shelf, turso_svc, user_state as us
from app.config import (
    COOKIE_NAME, COOKIE_MAX_AGE, REC_LIMIT, REC_MIN_POSITIVES, CLUSTER_POSITIVE_LIMIT,
    CATEGORY_GROUPS, DEFAULT_TRENDING_CATEGORIES,
)
from app.templates_env import templates
from app.recommend import profiles
from app.recommend.clustering import (
    compute_clusters,
    save_clusters_to_db,
    load_clusters_from_db,
    stabilize_cluster_ids,
    per_save_clusters,
    MIN_PAPERS_FOR_CLUSTERING,
    MIN_SAVES_FOR_INTERESTS,
)
from app.recommend.fusion import (
    allocate_quotas,
    enforce_quota_on_ranking,
    group_weights,
    merge_quota_results,
)
from app.recommend.labels import label_clusters, cluster_tone
from app.recommend.reranker import rerank_candidates
# Exploration is drawn per page in _build_page() from a pre-shuffled pool, so
# doc 06 §3.5's "two serendipitous papers per feed" holds for every page.
from app.recommend.diversity import mmr_rerank

router = APIRouter(prefix="/api")

# Phase 4.5: Pipeline version tag for instrumentation.  Bump this on any
# change to the ranking logic so A/B attribution is possible.
# v7 = paginated serving; ranking itself is unchanged.
# v8 = cold-start churn: Tier 0 drops already-shown papers and fills slots
#      epsilon-greedily, so it now logs real propensities instead of 1.0.
#      Tiers 1-3 are untouched; they record impressions but do not yet use them.
# v9 = quota is enforced on the SERVED order, not only on the candidate pool.
#      The merge interleaves clusters instead of concatenating them, and a new
#      stage re-derives the cross-cluster arrangement from importance after
#      rerank+MMR. Tier 1 orderings before and after this are not comparable.
# v9.1 = MMR runs WITHIN each cluster against its own budget instead of
#      globally, because a global MMR truncated minority interests out of
#      the pool before the quota stage could arrange them (doc 06, 2026-08-21).
# Bump whenever served orderings change, so logs can be split by policy.
# v11 (2026-10-16): rescaled lt/st similarities, recency 0.45, age from first
# publication (doc 06, 2026-10-09). Those shipped on 2026-10-16 19:27 UTC under
# the v10 label; rows logged between then and this deploy need a time split.
# v12 (2026-11-13): interests from saves, questions and opens, no category
# suppression (doc 06, 2026-11-08: shipped under the v11 label, so rows from
# 8 Nov to this deploy need a time split), and the feed's own Qdrant settings
# (seen papers filtered inside Qdrant, oversampling 2; doc 06, 2026-11-13).
_RANKER_VERSION = "v12_taste_feedq"

# Minimum EWMA interactions before switching from ID-based to vector-based recs
_MIN_EWMA_INTERACTIONS = 3

# Candidate oversampling factor per cluster (fetch more than quota to handle dedup)
_OVERSAMPLE = 3

# Short-term session context: fixed supplementary pool size
_ST_SUPPLEMENT = 20


def _feed_query() -> dict:
    """How the feed asks Qdrant: its own oversampling and a shard deadline
    (config.FEED_OVERSAMPLING; doc 06, 2026-11-13). Read per call, so a test
    can patch config."""
    return {"oversampling": config.FEED_OVERSAMPLING,
            "deadline_s": config.FEED_SHARD_DEADLINE_S or None}


# ── Paginated feed ───────────────────────────────────────────────────────────
#
# The feed used to terminate: REC_LIMIT (10) papers plus 2 exploration picks,
# then a dead end with a "show different recommendations" button. Dismissing
# shrank it further, so triaging drained the page toward empty.
#
# Rather than re-running the pipeline per page — it reclusters, re-retrieves
# and rescores, and its exploration step is random, so page 2 would both cost
# seconds and risk repeating page 1 — the first request ranks a deep pool once
# and caches the ORDER under its query_id. Later pages are then a metadata
# fetch and nothing else.
#
# Keying on query_id rather than user_id is deliberate: query_id already exists
# to group one feed's impressions for per-feed CTR (Phase 6.5 B1), so a feed
# and its cache entry share a lifetime, and two tabs get two independent feeds.

_PAGE_SIZE = REC_LIMIT          # ranked papers per page
_FEED_POOL = 60                 # how deep MMR ranks on the first request
_N_EXPLORE = 2                  # exploration picks PER PAGE (doc 06 §3.5)

# Tier 0 gets a shallower pool than the behavioural tiers. Trending is a
# LIKE '%code%' scan plus a temp B-tree sort over 1.6M rows — the single most
# expensive query in the system, and the one that lands on brand-new users.
# Asking it for 60 rows instead of 10 made it time out entirely against Turso
# without the local sidecar. Three pages is plenty before behavioural signal
# takes over, and the sidecar makes this an index range read in production.
_TRENDING_POOL = 30

# With the sidecar present the same query is an index range read rather than a
# LIKE scan over 1.6M rows, so it can afford a much deeper pool -- and depth is
# what buys refresh runway: at _PAGE_SIZE per refresh, a 30-paper pool is spent
# after three refreshes and starts recycling, while 200 lasts twenty.
# Falls back to the shallow limit exactly where the timeout risk is real.
_TRENDING_POOL_SIDECAR = 200


def _trending_pool_size() -> int:
    try:
        from app import local_meta
        return _TRENDING_POOL_SIDECAR if local_meta.is_available() else _TRENDING_POOL
    except Exception:  # pragma: no cover - defensive
        return _TRENDING_POOL


# ── Cold-start churn ─────────────────────────────────────────────────────────
#
# eps matches the value doc 06 already earmarks for new users (§4 lists
# "epsilon-greedy exploration (eps=0.25 new users, eps=0.05 established)" under
# Phase 9). Only the exposure-randomisation half is implemented here; there is
# no bandit and nothing learns from the outcome, because that genuinely does
# need users. What is borrowed early is the part that fixes a feed which never
# changed and logged degenerate propensities.
_COLD_START_EPSILON = 0.25

_FEED_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_FEED_CACHE_MAX = 200
_RECENT_DAYS = 7
# Weak references avoid retaining one lock forever for every visitor.
_FEED_LOCKS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _cache_put(query_id: str, entry: dict) -> None:
    _FEED_CACHE[query_id] = entry
    _FEED_CACHE.move_to_end(query_id)
    while len(_FEED_CACHE) > _FEED_CACHE_MAX:
        _FEED_CACHE.popitem(last=False)


def _cache_get(query_id: str) -> dict | None:
    entry = _FEED_CACHE.get(query_id)
    if entry is not None:
        _FEED_CACHE.move_to_end(query_id)
    return entry


def feed_cache_stats() -> dict:
    """For diagnostics parity with the other in-process caches."""
    return {"size": len(_FEED_CACHE), "max": _FEED_CACHE_MAX}


def _take(pool: list[str], entry: dict, seen: set[str], n: int) -> list[str]:
    """Pull the next n unserved ids from `pool`.

    Tracks what has already been emitted on the entry rather than slicing by
    page index, because `seen` grows while the user reads: a paper saved on
    page 1 disappears from the pool, and index arithmetic would then silently
    skip its neighbour.
    """
    out: list[str] = []
    emitted = entry["emitted"]
    for aid in pool:
        if len(out) >= n:
            break
        if aid in emitted or aid in seen:
            continue
        out.append(aid)
        emitted.add(aid)
    return out


def _unserved(entry: dict, seen: set[str], n: int) -> list[str]:
    """The next n ranked ids a later page of this pool would serve, in order."""
    emitted = entry.get("emitted") or set()
    out = [aid for aid in entry.get("ranked") or [] if aid not in emitted and aid not in seen]
    return out[:n]


async def _cold_start_order(
    user_id: str, pool: list[str],
) -> tuple[list[str], dict[str, float]]:
    """Put fresh candidates first with epsilon-greedy slot selection.

    Log conditional selection probabilities within the eligible pool. These
    are not marginal exposure probabilities for the complete retrieval and
    rendering pipeline, and alone do not establish valid offline IPS estimates.
    Exhaustion adds an oldest-first repeat block without deleting history.
    """
    if not pool:
        return [], {}

    try:
        impressed = await db.get_impressed_ids(user_id)
    except Exception as e:  # pragma: no cover - defensive
        print(f"[recs] impression lookup failed ({e}) -- serving unfiltered pool")
        impressed = set()

    fresh = [pid for pid in pool if pid not in impressed]

    # Keep fresh papers ahead of repeats and preserve history for the reader.
    # A separate oldest-first repeat block fills an exhausted pool; it does not
    # make previously seen items compete with unseen ones in the random draw.
    recycled: list[str] = []
    if len(fresh) < _PAGE_SIZE:
        try:
            recent = await db.get_recent_papers(user_id, opened=False, limit=200)
        except Exception:  # retain stable pool order if recency lookup fails
            recent = []
        recency = {row["paper_id"]: i for i, row in enumerate(recent)}
        recycled = sorted(
            [pid for pid in pool if pid in impressed],
            key=lambda pid: -recency.get(pid, len(recent)),
        )

    rng = random.Random()
    remaining = list(fresh)
    ordered: list[str] = []
    props: dict[str, float] = {}

    while remaining:
        n = len(remaining)
        if n == 1 or rng.random() >= _COLD_START_EPSILON:
            pick = 0                      # greedy: best remaining
        else:
            pick = rng.randrange(n)       # explore: uniform over the rest
        aid = remaining.pop(pick)
        ordered.append(aid)
        # P(this paper filled this slot) = (1-eps)·[it was best] + eps·(1/n).
        # Recorded once, at the slot it actually won.
        greedy_share = (1.0 - _COLD_START_EPSILON) if pick == 0 else 0.0
        props[aid] = round(greedy_share + _COLD_START_EPSILON / n, 6)

    # This block is deterministic, conditional on the recorded history.
    props.update({pid: 1.0 for pid in recycled})
    return ordered + recycled, props


@router.get("/recommendations", response_class=HTMLResponse)
async def get_recommendations(
    request: Request,
    page: int = 1,
    query_id: str | None = None,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    user_id = user_id or str(uuid.uuid4())
    lock = _FEED_LOCKS.setdefault(user_id, asyncio.Lock())
    async with lock:
        return await _serve_recommendations(request, page, query_id, user_id)


async def _serve_recommendations(
    request: Request, page: int, query_id: str | None, user_id: str,
):
    """
    Serve one page of the feed.

    page=1 (or an unknown query_id) runs the full pipeline, ranks a deep pool
    and caches the ordering. Later pages replay that ordering, so they cost a
    metadata fetch instead of a recluster + re-retrieve + rescore.
    """
    t_request = time.perf_counter()
    user_id = user_id or str(uuid.uuid4())
    state = await us.ensure_loaded(user_id)
    page = max(1, page)

    def _with_cookie(resp):
        resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
        return resp

    def _empty_resp():
        """Nothing to show — but say WHY, because the two reasons look identical
        from here and only one of them is the user's fault.

        Every Qdrant helper swallows failures into empty lists (`_fanout`
        appends `[]` per dead shard), so a total outage walks the entire tier
        cascade returning nothing and lands exactly where a brand-new user with
        no library lands. Verified: a user with 20 saves got "Save 1 paper and
        this feed starts building itself", which reads as though their library
        had been destroyed. It has not — saves live in SQLite and replicate to
        Turso, independent of the vector store.
        """
        if state.positive_list:
            # 503 so monitoring sees the outage; the header tells app.js to show
            # this message anyway, since htmx drops error responses by default
            # and the reader was left on a skeleton (audit F3).
            return _with_cookie(templates.TemplateResponse(
                request, "partials/feed_unavailable.html", {},
                status_code=503, headers={"X-Feed-State": "unavailable"},
            ))
        return _with_cookie(templates.TemplateResponse(
            request, "partials/empty_recs.html", {"min_saves": REC_MIN_POSITIVES},
        ))

    # Continue an existing feed only when the loader asks for a later page AND
    # we still hold its ordering. A cache miss (restart, eviction) falls through
    # to a fresh feed rather than erroring — the user sees new papers, which is
    # the correct failure mode for a feed.
    entry = _cache_get(query_id) if (query_id and page > 1) else None
    if entry is not None and entry.get("user_id") != user_id:
        entry = None

    built = entry is None
    if entry is None:
        query_id = str(uuid.uuid4())
        page = 1
        t_feed = time.perf_counter()
        entry = await _build_feed(user_id, state, query_id)
        runtime_stats.record("feed", {"build_ms": int((time.perf_counter() - t_feed) * 1000)})
        if entry is None:
            return _empty_resp()
        _cache_put(query_id, entry)

    t_page = time.perf_counter()
    seen = us.all_seen(user_id) | {
        row["paper_id"] for row in await db.get_current_feedback(user_id)
    }
    papers, has_more = await _build_page(entry, seen)
    page_ms = int((time.perf_counter() - t_page) * 1000)

    if not papers:
        return _empty_resp() if page == 1 else _with_cookie(
            templates.TemplateResponse(
                request, "partials/rec_page.html",
                {"papers": [], "has_more": False,
                 "next_page": page + 1, "query_id": query_id},
            ))

    # Page 1 brings the .feed wrapper; later pages are bare fragments that the
    # loader button swaps itself out for.
    template = "partials/recommendations.html" if page == 1 else "partials/rec_page.html"

    # Remember what actually reached the screen, so the next refresh advances
    # instead of repeating. Recorded here rather than in _build_feed because
    # only papers on a served page were really shown -- a ranked pool is not an
    # impression. Never fatal: a failure here costs churn, not correctness.
    t_log = time.perf_counter()
    try:
        await db.record_impressions(
            user_id, [p["arxiv_id"] for p in papers if p.get("arxiv_id")])
    except Exception as e:  # pragma: no cover - defensive
        print(f"[recs] impression write failed ({e})")

    # The exposure log — the denominator every Phase 7 metric needs.
    #
    # Separate from the impression write above because the two answer different
    # questions: impressions are the "already seen" SET that drives churn, and
    # collapse repeats by design; this is the append-only LOG that records each
    # serving event with the propensity and position it was served under.
    # Writing only the first would leave CTR with a numerator and no
    # denominator, which is the state this replaces.
    #
    # Deliberately AFTER the impression write and separately guarded: a failure
    # to record analytics must never cost the reader their feed, and must not
    # take the churn memory down with it either.
    try:
        tier = _serving_tier(entry)
        await db.record_exposures([
            {
                "user_id": user_id,
                "paper_id": p["arxiv_id"],
                "query_id": p.get("query_id") or entry["query_id"],
                "position": p.get("position"),
                "tier": tier,
                "candidate_source": p.get("candidate_source"),
                "cluster_id": p.get("cluster_id"),
                "propensity": p.get("propensity"),
                "policy_id": p.get("policy_id"),
            }
            for p in papers if p.get("arxiv_id")
        ])
    except Exception as e:  # pragma: no cover - defensive
        errors.report("recs", "exposure log write failed", e)
    log_ms = int((time.perf_counter() - t_log) * 1000)

    # The redesigned card's extras (figure, code link, cached plain summary,
    # full abstract) are added to copies here, after the page is built and
    # logged: display only, local reads only, order and ids untouched.
    t_cards = time.perf_counter()
    card_v2 = features.visible("FEED_CARD_V2", request)
    as_list = features.feed_list(request)
    if card_v2 or as_list:
        papers = await card_data.enrich(papers, request)
    if as_list:
        papers = feed_rows.dress(papers)
    cards_ms = int((time.perf_counter() - t_cards) * 1000)
    # Cards only show figures already saved; queue this page's papers so the
    # warm-up reads them (slowly, in the background) for next time. A crawler
    # spends none of the warm-up's daily budget (§3.11).
    if not bots.is_bot(request):
        await figure_prewarm.queue_shown([p["arxiv_id"] for p in papers if p.get("arxiv_id")])
        # A just-built pool: its next pages are what this reader sees next,
        # and the 7-day impression filter means a paper read only after it was
        # shown rarely comes back. Queue them ahead, once per pool.
        if built:
            await figure_prewarm.queue_ahead(_unserved(entry, seen, figure_prewarm.READ_AHEAD))
            if as_list:
                plain_prewarm.queue_takeaways(_unserved(entry, seen, plain_prewarm.READ_AHEAD))

    ctx = {
        "card_v2": card_v2,
        "as_list": as_list,
        "papers": papers,
        "has_more": has_more,
        "next_page": page + 1,
        "query_id": entry["query_id"],
        "trending": entry.get("trending", False),
        "broad_discovery": entry.get("broad_discovery", False),
        "revisiting": any(p.get("previously_shown") for p in papers),
    }
    # Only page 1 renders the header; later pages are bare card fragments, so
    # computing this for them would be wasted work and rendering it would
    # repeat the strip halfway down the feed.
    if page == 1:
        ctx["interests"] = _feed_interests(entry)
        ctx["strength"] = _profile_strength(entry, len(state.positive_list))
        if as_list and entry.get("broad_discovery"):
            ctx["areas"] = [(k, CATEGORY_GROUPS[k]["name"]) for k in _PICK_FIRST]
        # The trending shelf, on every tier: it matches saves and the areas the
        # reader picked, and falls back to the week's top (doc 06, 2026-10-25).
        # It loads after this page arrives, so it never adds to the feed's wait.
        # A reader whose saves are not grouped yet (fewer than 5, often straight
        # out of onboarding) sees it first: what is trending in the areas they
        # just picked, then the feed. Later it sits after the fourth card. It
        # is a separate block either way, so the feed's served order is the same.
        if features.visible(trending_shelf.SWITCH, request):
            # The list feed shows it as three lines after the fourth paper for
            # everyone: papers come first (doc 06, 2026-12-16).
            if not as_list and len(state.positive_list) < MIN_PAPERS_FOR_CLUSTERING:
                ctx["shelf_first"] = True
            else:
                ctx["shelf_after"] = trending_shelf.SHELF_AFTER_CARD

    resp = _with_cookie(templates.TemplateResponse(request, template, ctx))
    # What the reader waits for. A first page's request_ms includes the build
    # (build_ms under "feed"); a later page replays it, so this is all of it.
    runtime_stats.record("feed_first_page" if page == 1 else "feed_next_page", {
        "page_ms": page_ms, "log_ms": log_ms, "cards_ms": cards_ms,
        "request_ms": int((time.perf_counter() - t_request) * 1000)})
    return resp


# The fields a first-visit feed offers on the spot, broad ones first; "All
# fields" leads to the other twelve.
_PICK_FIRST = ("ml", "nlp", "cv", "robotics", "astro", "quant_ph", "math", "bio")


# ── Feed construction ────────────────────────────────────────────────────────

async def _build_feed(
    user_id: str, state, query_id: str, *, fresh_only: bool = True,
) -> dict | None:
    """
    Run the tier cascade once and return a cacheable feed entry, or None when
    there is nothing to show.

    entry = {
        ranked   ordered ids — the MMR-diversified feed
        explore  shuffled leftover candidates, drawn from for serendipity
        tags     {arxiv_id: instrumentation dict}
        emitted  ids already served on some page of this feed
        position running global rank, so `position` is continuous across pages
    }
    """
    base = {
        "user_id": user_id,
        "query_id": query_id,
        "emitted": set(),
        "position": 0,
        "trending": False,
    }
    try:
        impressed = await db.get_impressed_ids(user_id, within_days=_RECENT_DAYS)
    except Exception as e:
        errors.report("recommendations", "recent impression lookup failed", e)
        impressed = set()
    base["previously_shown"] = impressed
    # The hot deques are intentionally bounded for retrieval. They must not
    # bound the exclusion set: an older saved/dismissed paper is still decided.
    feedback = await db.get_current_feedback(user_id)
    decided = us.all_seen(user_id) | {row["paper_id"] for row in feedback}

    # ── Tier 0: category trending (cold start, Phase 5) ──────────────────
    if not state.has_enough_for_recs():
        # Grouped by interest, so the starter pool balances interests rather
        # than arXiv codes (see discovery_svc.starter_papers).
        category_filter = await db.get_user_category_groups(user_id)
        # No categories means the reader skipped onboarding. That used to fall
        # straight through to the empty state and stay there; a reader who told
        # us nothing still gets a feed, just a broader one. See
        # config.DEFAULT_TRENDING_CATEGORIES.
        source_tag = ("trending_category_fallback" if category_filter
                      else "trending_default_fallback")
        if not category_filter:
            category_filter = set(DEFAULT_TRENDING_CATEGORIES)
        if category_filter:
            trending = await discovery_svc.starter_papers(
                category_filter, limit=_trending_pool_size(),
            )
            if trending:
                excluded = decided
                ids = list(dict.fromkeys(
                    p["arxiv_id"] for p in trending
                    if p.get("arxiv_id") and p["arxiv_id"] not in excluded
                ))
                if ids:
                    ranked, props = await _cold_start_order(user_id, ids)
                    return {
                        **base,
                        "trending": True,
                        "broad_discovery": source_tag == "trending_default_fallback",
                        "ranked": ranked,
                        "explore": [],
                        "tags": {
                            aid: {
                                "ranker_version": _RANKER_VERSION,
                                # Distinguishes "your categories" from "we had
                                # nothing to go on" — two very different feeds
                                # that would otherwise be indistinguishable in
                                # the exposure log.
                                "candidate_source": source_tag,
                                "cluster_id": "",
                                "query_id": query_id,
                                "propensity": props.get(aid, 1.0),
                                "policy_id": _RANKER_VERSION,
                            } for aid in ranked
                        },
                    }
        return None

    seen = decided | (impressed if fresh_only else set())

    # ── Tier 1: multi-interest clustering + quota fusion (≥5 saves) ──────
    ranked, explore, tags, _rerank_ms, _timing = await _multi_interest_recommend(
        user_id, state, seen, _FEED_POOL, query_id=query_id,
    )
    if _timing:
        runtime_stats.record("feed_tier1", _timing)

    # ── Tier 2: EWMA single-vector search (≥3 saves) ─────────────────────
    if not ranked:
        ranked = await _ewma_recommend(user_id, seen, _FEED_POOL)
        explore, tags = [], {
            aid: {
                "ranker_version": _RANKER_VERSION,
                "candidate_source": "ewma_longterm",
                "cluster_id": "",
                "query_id": query_id,
                "propensity": 1.0,
                "policy_id": _RANKER_VERSION,
            } for aid in ranked
        }

    # ── Tier 3: Qdrant Recommend API (≥1 save) ───────────────────────────
    if not ranked:
        ranked = await qdrant_svc.recommend(
            positive_arxiv_ids=state.positive_list,
            negative_arxiv_ids=state.negative_list,
            seen_arxiv_ids=seen,
            limit=_FEED_POOL,
            **_feed_query(),
        )
        explore, tags = [], {
            aid: {
                "ranker_version": _RANKER_VERSION,
                "candidate_source": "qdrant_recommend",
                "cluster_id": "",
                "query_id": query_id,
                "propensity": 1.0,
                "policy_id": _RANKER_VERSION,
            } for aid in ranked
        }

    # Enforce exclusions even when a backend degrades or ignores its filter.
    ranked = list(dict.fromkeys(aid for aid in ranked if aid not in seen))
    explore = list(dict.fromkeys(aid for aid in explore if aid not in seen and aid not in ranked))
    if not ranked:
        if fresh_only and impressed:
            # One bounded retry: supply may be exhausted, or a service may be
            # down. A total outage still returns the existing unavailable state.
            return await _build_feed(user_id, state, query_id, fresh_only=False)
        return None

    # Shuffled once, then drawn from in order. Doc 06 §3.5 calls for
    # SERENDIPITOUS picks — taking the pool's head instead would just serve
    # "next best by score", which is not the same thing. Shuffling here rather
    # than sampling per page keeps picks non-repeating across pages for free.
    explore = list(explore)
    random.shuffle(explore)

    return {**base, "ranked": ranked, "explore": explore, "tags": tags}


# ── Feed self-description ────────────────────────────────────────────────────
#
# The pipeline's whole reason for existing is that a user with several distinct
# interests keeps all of them in the feed. Until now none of that reached the
# screen: quota fusion guaranteed minority interests their slots and then every
# paper rendered identically, so the guarantee was unobservable. These two
# helpers turn the serving state the pipeline already holds into something the
# feed header can say out loud.

# Which tier produced a feed, inferred from the tags it actually wrote rather
# than from re-checking thresholds — the cascade can fall through for reasons a
# save count does not capture (no vectors, empty retrieval), and claiming a tier
# the user is not on is worse than saying nothing.
_TIER_BY_SOURCE = {
    "trending_category_fallback": 0,
    "trending_default_fallback": 0,
    "qdrant_recommend": 3,
    "ewma_longterm": 2,
}

# What the user gets at each step up, keyed by the tier they are ON now. From one
# save the multi-interest feed runs (MIN_SAVES_FOR_INTERESTS = 1), so Tiers 2 and
# 3 serve only when it failed and have nothing to promise (doc 06, 2026-11-13).
_NEXT_UNLOCK = {
    0: (REC_MIN_POSITIVES, "papers matched to your library"),
}


def _serving_tier(entry: dict) -> int:
    """Tier that produced this feed: 0 trending, 3 similar-to, 2 EWMA, 1 clustered."""
    for tags in entry.get("tags", {}).values():
        return _TIER_BY_SOURCE.get(tags.get("candidate_source", ""), 1)
    return 1


def _profile_strength(entry: dict, save_count: int) -> dict | None:
    """
    Progress toward the next tier, or None once the full pipeline is running.

    The onboarding wizard already tells people that five saves is the real
    threshold, and then that number disappears the moment onboarding ends — so
    a user sitting on three saves gets the weaker tier with no idea why or that
    it changes. This carries the same message into the feed itself.
    """
    tier = _serving_tier(entry)
    unlock = _NEXT_UNLOCK.get(tier)
    if unlock is None:          # tier 1 — nothing left to unlock
        return None
    target, what = unlock
    if save_count >= target:    # threshold met but the tier did not engage
        return None
    return {
        "saves": save_count,
        "target": target,
        "remaining": target - save_count,
        "unlocks": what,
        "pct": min(100, round(save_count / target * 100)) if target else 0,
    }


def _feed_interests(entry: dict) -> list[dict]:
    """
    The distinct interests represented in this feed's ranked pool.

    Returned largest-first, which matches quota order: a cluster's share of the
    pool IS its importance weight after `allocate_quotas`. Empty for every tier
    but Tier 1, since no other tier has clusters to describe.
    """
    tags = entry.get("tags", {})
    ranked = entry.get("ranked", [])
    seen: dict[str, dict] = {}
    for aid in ranked:
        t = tags.get(aid) or {}
        label = t.get("cluster_label") or ""
        if not label:
            continue
        row = seen.setdefault(
            label, {"label": label, "tone": t.get("cluster_tone", 0), "count": 0},
        )
        row["count"] += 1
    return sorted(seen.values(), key=lambda r: -r["count"])


async def _build_page(entry: dict, seen: set[str]) -> tuple[list[dict], bool]:
    """Materialise the next page: _PAGE_SIZE ranked papers + _N_EXPLORE picks."""
    core = _take(entry["ranked"], entry, seen, _PAGE_SIZE)
    # Exploration rides along with ranked papers; it never carries a page on its
    # own. Without this guard the feed could report "that's everything" (has_more
    # is computed over `ranked`) and then still hand back an exploration-only
    # page to anyone who asked for the next one.
    explore = (
        _take(entry["explore"], entry, seen, _N_EXPLORE)
        if core and entry["explore"] else []
    )
    ids = core + explore
    if not ids:
        return [], False

    # Phase 3.5: Turso primary (sidecar-backed), arXiv API fallback.
    meta = await turso_svc.fetch_metadata_batch(ids)
    missing = [aid for aid in ids if aid not in meta]
    if missing:
        try:
            meta.update(await arxiv_svc.fetch_metadata_batch(missing))
        except Exception as e:
            print(f"[recommendations] arXiv fallback for {len(missing)} IDs failed: {e}")

    # Cache to SQLite so category-suppression JOINs work (Phase 4.3)
    await db.cache_turso_metadata_batch(list(meta.values()))

    explore_set = set(explore)
    # Phase 6.5 B2: probability this policy chose to show an exploration paper
    # on this page — the fraction of the pool drawn. Deterministic slots are 1.0.
    explore_propensity = (
        len(explore) / len(entry["explore"]) if entry["explore"] else 0.0
    )

    papers: list[dict] = []
    for aid in ids:
        if aid not in meta:
            continue
        tags = entry["tags"].get(aid, {})
        is_explore = aid in explore_set
        papers.append({
            **meta[aid],
            "saved": False,
            "dismissed": False,
            "previously_shown": aid in entry.get("previously_shown", set()),
            "ranker_version": tags.get("ranker_version", _RANKER_VERSION),
            # Serving as an exploration pick overrides the retrieval origin —
            # the same paper is only "exploration" by virtue of how it was shown.
            "candidate_source": "exploration" if is_explore
                                else tags.get("candidate_source", ""),
            "cluster_id": "" if is_explore else tags.get("cluster_id", ""),
            "query_id": entry["query_id"],
            "position": entry["position"],
            "propensity": explore_propensity if is_explore
                          else tags.get("propensity", 1.0),
            "policy_id": tags.get("policy_id", _RANKER_VERSION),
            # Presentation only. An exploration pick loses its cluster identity
            # for the same reason it loses candidate_source above: it is being
            # served as a deliberate step outside the user's interests, so
            # badging it with one would be a lie.
            "cluster_label": "" if is_explore else tags.get("cluster_label", ""),
            "cluster_tone": -1 if is_explore else tags.get("cluster_tone", -1),
            # The reader's own paper this one is closest to (the list feed's
            # "because you saved ..."). An exploration pick claims none.
            "because": None if is_explore else tags.get("because"),
            "explore_area": is_explore and bool(tags.get("explore_area")),
            # An exploration pick is chosen BECAUSE it is far from the profile,
            # so a "match" reading on it would be measuring the wrong thing.
            "match": 0.0 if is_explore else tags.get("match", 0.0),
        })
        entry["position"] += 1

    has_more = any(
        aid not in entry["emitted"] and aid not in seen
        for aid in entry["ranked"]
    )
    return papers, has_more
# ── Which of the reader's own papers a recommendation is closest to ─────────

# Below this the closest paper is not close enough to name as the reason. It is
# the trending shelf's lowest on-topic bar (trending_shelf.BAR_MIN).
_BECAUSE_MIN = 0.55


def _closest_own_papers(
    ids: list[str], embeddings: dict[str, np.ndarray], cluster_of: dict[str, int],
    members: dict[int, list[str]], own_ids: list[str], own_embs: np.ndarray,
    own_weights: list[float], titles: dict[str, str],
) -> dict[str, dict]:
    """{paper: {"id", "title", "how"}} for the papers that have an honest reason.

    A paper is matched within the interest it came from, so the reason agrees
    with the interest's name beside it; a short-term pick (-1) is matched
    against everything. `how` says what the reader did: saved, asked or opened.
    Display only, from vectors the build already holds: nothing here reaches
    the ranking, and a failure costs the reasons, not the feed.
    """
    try:
        own = own_embs / (np.linalg.norm(own_embs, axis=1, keepdims=True) + 1e-10)
        row = {pid: i for i, pid in enumerate(own_ids) if titles.get(pid)}
        out: dict[str, dict] = {}
        for aid in ids:
            vec = embeddings.get(aid)
            pool = [row[p] for p in (members.get(cluster_of.get(aid, -1)) or own_ids) if p in row]
            if vec is None or not pool:
                continue
            sims = own[pool] @ (vec / (np.linalg.norm(vec) + 1e-10))
            k = int(np.argmax(sims))
            if float(sims[k]) < _BECAUSE_MIN:
                continue
            pid, weight = own_ids[pool[k]], own_weights[pool[k]]
            out[aid] = {"id": pid, "title": titles[pid],
                        "how": "saved" if weight >= db.TASTE_WEIGHTS["save"]
                               else "asked" if weight >= db.TASTE_WEIGHTS["ask"] else "opened"}
        return out
    except Exception as e:  # pragma: no cover - reasons are decoration
        errors.report("recommendations", "matching reasons to the reader's papers failed", e)
        return {}


# ── Exploration from ticked interests the clusters do not cover ─────────────

_UNCOVERED_POOL = 30


async def _uncovered_interest_papers(
    user_id: str, medoid_ids: list[str], exclude: set[str],
) -> list[str]:
    """Starter papers from ticked interests no cluster medoid belongs to.

    Empty when every ticked interest is covered or none were ticked; the caller
    then keeps its default exploration pool.
    """
    groups = await db.get_user_category_groups(user_id)
    if not groups or not medoid_ids:
        return []
    meta = await turso_svc.fetch_metadata_batch(medoid_ids)
    covered_codes = {code for m in meta.values()
                     for code in (m.get("arxiv_categories") or "").split()}
    uncovered = {g: codes for g, codes in groups.items() if not codes & covered_codes}
    if not uncovered or len(meta) < len(set(medoid_ids)):
        # Unknown medoid categories would make every interest look uncovered.
        return []
    papers = await discovery_svc.starter_papers(uncovered, limit=_UNCOVERED_POOL)
    return [p["arxiv_id"] for p in papers
            if p.get("arxiv_id") and p["arxiv_id"] not in exclude]


# ── Tier 1: Multi-interest clustering + quota fusion ─────────────────────────

async def _multi_interest_recommend(
    user_id: str, state, seen: set[str], limit: int,
    *, query_id: str = "",
) -> tuple[list[str], list[str], dict[str, dict], int, dict]:
    """
    Full recommendation pipeline (Phase 2b + Phase 4 corrections), from
    MIN_SAVES_FOR_INTERESTS saves:
      1. Ward clustering → identify distinct interests (below
         MIN_PAPERS_FOR_CLUSTERING saves, one interest per save)
      2. Quota allocation → per-cluster slot budgets (replaces RRF)
      3. Parallel per-cluster ANN searches → retrieve candidates
      4. Hungarian matching → stabilise cluster IDs across reclusters
      5. Category suppression → remove strongly disliked topics
      6. Heuristic re-ranking → score candidates
      7. MMR diversity → select top-k with diversity
      8. Exploration injection → serendipitous papers

    Returns ([], {}, 0, {}) to trigger fallback to Tier 2.
    Phase 4.5: second element is {arxiv_id: {ranker_version, candidate_source, cluster_id}}.
    """
    if len(state.positive_list) < MIN_SAVES_FOR_INTERESTS:
        return [], [], {}, 0, {}

    try:
        # The clusterer reads its own, deeper history rather than the in-memory
        # deque. That deque is capped at REC_POSITIVE_LIMIT (20) because that is
        # a Qdrant request-shape limit, and inheriting it here meant clustering
        # a power user's last 20 saves and discarding the rest. It also carries
        # no timestamps, and importance is a recency weighting -- see
        # clustering.IMPORTANCE_HALF_LIFE_DAYS.
        #
        # Falls back to the deque if the history read fails or comes back short,
        # so a database hiccup degrades to the previous behaviour rather than
        # dropping the user to Tier 2.
        #
        # Interests are built from what the reader does, not only what they
        # save (doc 06, 2026-11-08): saves weigh 1.0, papers asked about 0.6,
        # papers opened 0.3. The tier still needs MIN_SAVES_FOR_INTERESTS saves.
        save_times: dict[str, str] = {}
        positives = state.positive_list
        taste = list(positives)
        taste_weights = {pid: 1.0 for pid in positives}
        try:
            history = await db.get_taste_history(
                user_id, save_limit=CLUSTER_POSITIVE_LIMIT)
            saved = [r["paper_id"] for r in history if r["weight"] >= db.TASTE_WEIGHTS["save"]]
            if len(saved) >= len(positives):
                positives = saved
                taste = [r["paper_id"] for r in history]
                save_times = {r["paper_id"]: r["timestamp"] for r in history}
                taste_weights = {r["paper_id"]: r["weight"] for r in history}
        except Exception as e:
            errors.report("recommendations",
                          "taste-history read failed, using in-memory deque", e)

        if len(positives) < MIN_SAVES_FOR_INTERESTS:
            return [], [], {}, 0, {}
        # A paper the reader opened or asked about shapes an interest and may be
        # its medoid; it is not served back to them as a recommendation.
        seen = seen | (set(taste) - set(positives))

        # Per-stage timing breakdown. Every network wait has its own key, so
        # /healthz/runtime accounts for the whole build (total_ms).
        timing = {}
        t0_total = time.time()

        # Fetch embeddings for all saved papers
        vectors = await qdrant_svc.get_paper_vectors(taste)
        timing["saved_vectors_ms"] = int((time.time() - t0_total) * 1000)
        if sum(pid in vectors for pid in positives) < MIN_SAVES_FOR_INTERESTS:
            return [], [], {}, 0, {}

        # Build aligned arrays (only papers we got vectors for)
        aligned_ids = [pid for pid in taste if pid in vectors]
        aligned_weights = [taste_weights.get(pid, 1.0) for pid in aligned_ids]
        aligned_embs = np.array(
            [vectors[pid] for pid in aligned_ids], dtype=np.float32
        )
        # Aligned with aligned_ids, so a paper whose vector is missing drops out
        # of both. Empty when the history read fell back, which compute_clusters
        # handles by using its position-based fallback.
        aligned_times = (
            [save_times[pid] for pid in aligned_ids]
            if save_times and all(pid in save_times for pid in aligned_ids)
            else None
        )

        # ── Step 1: Compute interest clusters ─────────────────────────────
        t0_cluster = time.time()
        # Too few saves to find structure: each save is its own interest, so
        # unrelated early saves are not averaged into one blurred vector.
        clusters = (compute_clusters(aligned_ids, aligned_embs, aligned_times, aligned_weights)
                    if len(aligned_ids) >= MIN_PAPERS_FOR_CLUSTERING
                    else per_save_clusters(aligned_ids, aligned_embs, aligned_times,
                                           aligned_weights))

        # ── Step 4.2: Stabilise cluster IDs with Hungarian matching ───────
        old_clusters_data = await load_clusters_from_db(user_id)
        if old_clusters_data:
            from app.recommend.clustering import InterestCluster
            old_clusters = []
            for row in old_clusters_data:
                # Bug B fix (Phase 6.3): prefer live vector, fall back to
                # persisted blob, skip cluster only as last resort.
                mpid = row["medoid_paper_id"]
                if mpid in vectors:
                    medoid_emb = np.array(vectors[mpid], dtype=np.float32)
                elif row.get("medoid_embedding_blob") is not None:
                    medoid_emb = np.frombuffer(
                        row["medoid_embedding_blob"], dtype=np.float32
                    ).copy()
                else:
                    # Unrecoverable — skip this stale cluster row.
                    # It will be rebuilt on the next Ward run.
                    print(
                        f"[recommendations] cluster {row['cluster_idx']}: "
                        f"medoid {mpid} unrecoverable — skipping"
                    )
                    continue

                old_clusters.append(InterestCluster(
                    cluster_idx=row["cluster_idx"],
                    medoid_paper_id=mpid,
                    medoid_embedding=medoid_emb,
                    paper_ids=[],
                    importance=row["importance"],
                ))
            if old_clusters:
                clusters = stabilize_cluster_ids(clusters, old_clusters)

        await save_clusters_to_db(user_id, clusters)
        timing["clustering_ms"] = int((time.time() - t0_cluster) * 1000)

        # Phase 6.5 B3: append snapshot for cluster history (non-blocking)
        try:
            import numpy as _np
            await db.save_cluster_snapshot(user_id, [
                {
                    "cluster_idx": c.cluster_idx,
                    "medoid_paper_id": c.medoid_paper_id,
                    "importance": c.importance,
                    "paper_ids": c.paper_ids,
                    "medoid_embedding_blob": c.medoid_embedding.astype(_np.float32).tobytes(),
                }
                for c in clusters
            ])
        except Exception as e:
            print(f"[recommendations] cluster snapshot save failed (non-fatal): {e}")

        # ── Step 2: Quota allocation ───────────────────────────────────────
        importances = [c.importance for c in clusters]
        quotas = allocate_quotas(importances, total_slots=100, min_slots=3)

        # ── Step 3: Parallel per-cluster ANN searches ─────────────────────
        t0_ann = time.time()
        st_vec = await profiles.load_profile(user_id, "short_term")

        # NOTE on latency: we previously tried passing with_vectors=True
        # to fold the candidate-vector fetch into the search call. That
        # made it *worse* on Qdrant Cloud free tier — search latency
        # ballooned from ~2s to ~40s because returning vectors triggers
        # a per-result disk read inside the search path. Keep the search
        # vector-free; vectors come from a separate cached retrieve.
        search_tasks = [
            qdrant_svc.search_by_vector_with_scores(
                query_vector=c.medoid_embedding.tolist(),
                limit=quota * _OVERSAMPLE,
                exclude_ids=seen,
                **_feed_query(),
            )
            for c, quota in zip(clusters, quotas)
        ]
        per_cluster_scored = await asyncio.gather(*search_tasks)
        timing["cluster_search_ms"] = int((time.time() - t0_ann) * 1000)

        paper_cluster_map: dict[str, int] = {}
        qdrant_score_map: dict[str, float] = {}
        for cluster, scored_results in zip(clusters, per_cluster_scored):
            for hit in scored_results:
                aid = hit["arxiv_id"]
                if aid not in paper_cluster_map:
                    paper_cluster_map[aid] = cluster.cluster_idx
                if aid not in qdrant_score_map or hit["score"] > qdrant_score_map[aid]:
                    qdrant_score_map[aid] = float(hit["score"])

        per_cluster_ids = [
            [h["arxiv_id"] for h in scored] for scored in per_cluster_scored
        ]
        candidate_ids = merge_quota_results(per_cluster_ids, quotas)

        # Supplement with short-term session context
        if st_vec is not None:
            # Built once and maintained, rather than rebuilt from the growing
            # candidate list on every hit as this used to do.
            candidate_set = set(candidate_ids)
            t0_st = time.time()
            st_scored = await qdrant_svc.search_by_vector_with_scores(
                query_vector=st_vec.tolist(),
                limit=_ST_SUPPLEMENT,
                exclude_ids=seen | candidate_set,
                **_feed_query(),
            )
            timing["st_search_ms"] = int((time.time() - t0_st) * 1000)
            for hit in st_scored:
                aid = hit["arxiv_id"]
                if aid not in candidate_set:
                    candidate_ids.append(aid)
                    candidate_set.add(aid)
                    paper_cluster_map[aid] = -1  # short-term supplement
                if aid not in qdrant_score_map:
                    qdrant_score_map[aid] = float(hit["score"])

        if not candidate_ids:
            return [], [], {}, 0, {}
        timing["ann_retrieval_ms"] = int((time.time() - t0_ann) * 1000)

        # ── Step 5: Fetch candidate vectors + metadata ────────────────────
        # get_paper_vectors is now LRU-cached by arxiv_id (qdrant_svc),
        # so warm cache makes this cheap; only fresh papers pay the
        # disk-read cost.
        #
        # The two fetches need nothing from each other (vectors from Qdrant,
        # details from the sidecar or Turso), so they run side by side and the
        # build waits for the slower one, not both. Measured 2026-10-23 against
        # the live services, 12 saves in 3 interests: 0.85 s and 0.2-0.47 s.
        t0_cand_meta = time.time()

        async def _timed(key: str, coro):
            t0 = time.time()
            try:
                return await coro
            finally:
                timing[key] = int((time.time() - t0) * 1000)

        # The reader's own papers too, where this container has not cached them
        # (every one, after a deploy): their titles are the reasons a card
        # gives, and they name the interests better than the candidates do.
        async def _own_details() -> dict[str, dict]:
            try:
                cached = await db.get_cached_metadata_batch(aligned_ids)
                missing = [pid for pid in aligned_ids if pid not in cached]
                return {**(await turso_svc.fetch_metadata_batch(missing) if missing else {}), **cached}
            except Exception as e:  # labels and reasons are decoration
                errors.report("recommendations", "details of the reader's papers unavailable", e)
                return {}

        cand_vectors, cand_meta, saved_meta = await asyncio.gather(
            _timed("cand_vectors_ms", qdrant_svc.get_paper_vectors(candidate_ids)),
            _timed("cand_details_ms", turso_svc.fetch_metadata_batch(candidate_ids)),
            _timed("own_details_ms", _own_details()),
        )
        cand_missing = [cid for cid in candidate_ids if cid not in cand_meta]
        if cand_missing:
            try:
                arxiv_cand_meta = await arxiv_svc.fetch_metadata_batch(cand_missing)
                cand_meta.update(arxiv_cand_meta)
            except Exception as e:
                print(f"[recommendations] arXiv fallback for {len(cand_missing)} IDs failed: {e}")

        # Cache fetched metadata to SQLite for category suppression
        await db.cache_turso_metadata_batch(list(cand_meta.values()))

        # Only process candidates with both vectors and metadata
        valid_ids = [cid for cid in candidate_ids if cid in cand_vectors and cid in cand_meta]
        if not valid_ids:
            return candidate_ids[:limit], [], {}, 0, {}
        timing["candidate_meta_ms"] = int((time.time() - t0_cand_meta) * 1000)

        valid_embs = np.array([cand_vectors[cid] for cid in valid_ids], dtype=np.float32)
        valid_meta = [cand_meta[cid] for cid in valid_ids]

        t0_features = time.time()
        lt_vec = await profiles.load_profile(user_id, "long_term")
        neg_vec = await profiles.load_profile(user_id, "negative")

        # ── Phase 6.1+: Prepare features 23-30 BEFORE rerank ─────────
        # Category suppression (moved from post-rerank to pre-rerank feature)
        # No category is suppressed. Three Passes in a category used to remove
        # it from the feed for 14 days, the reader's main field included; Pass
        # means "not this paper", which the negative profile handles (doc 06,
        # 2026-11-08). Feature 25 stays in the schema at zero, as in training.
        suppressed: set[str] = set()
        onboarding_categories = await db.get_user_category_filter(user_id)

        # User-level interaction counts (constant across all candidates)
        user_total_saves = len(state.positive_list)
        user_total_dismissals = len(state.negative_list)

        # qdrant_score_map was built above from real cosine scores
        # (Phase 6.5 A1 — replaces the old rank-based approximation)

        qdrant_scores = np.asarray(
            [qdrant_score_map.get(cid, 0.0) for cid in valid_ids],
            dtype=np.float32,
        )

        # Per-candidate cluster importance + medoid (Phase 6.2: per-candidate).
        #
        # Looked up by cluster_idx through a MAP, never by indexing `clusters`.
        # `paper_cluster_map` stores `cluster.cluster_idx`, which is NOT the
        # cluster's position in this list: `compute_clusters` assigns
        # cluster_idx from `enumerate(unique_labels)` and then re-sorts the list
        # by importance (clustering.py:200 vs :208), and `stabilize_cluster_ids`
        # reassigns the ids outright to keep them stable across reclusterings.
        # Indexing the list by cluster_idx therefore handed candidates ANOTHER
        # cluster's importance and medoid — measured as a mismatch on every
        # cluster of a 3-cluster user — which is exactly the per-candidate
        # cluster identity CLAUDE.md §3.10 makes non-negotiable, and it silently
        # corrupted LightGBM feature slots 23 and 24 for minority interests.
        cluster_by_idx = {c.cluster_idx: c for c in clusters}

        per_candidate_importance = np.asarray(
            [
                cluster_by_idx[paper_cluster_map[cid]].importance
                if paper_cluster_map.get(cid, -1) in cluster_by_idx
                else 0.0
                for cid in valid_ids
            ],
            dtype=np.float32,
        )

        per_candidate_medoids = np.stack(
            [
                np.asarray(
                    cluster_by_idx[paper_cluster_map[cid]].medoid_embedding,
                    dtype=np.float32,
                )
                if paper_cluster_map.get(cid, -1) in cluster_by_idx
                else np.zeros(1024, dtype=np.float32)
                for cid in valid_ids
            ],
            axis=0,
        )

        # Per-candidate suppression and onboarding flags
        is_suppressed_arr = np.asarray(
            [
                1.0 if cand_meta.get(cid, {}).get("category", "") in suppressed
                else 0.0
                for cid in valid_ids
            ],
            dtype=np.float32,
        )

        # Feature 26 compares against CATEGORY_GROUPS, which is expressed in
        # arXiv codes (cs.CL, cs.CV, ...).  It must therefore read the raw
        # `arxiv_categories` field, not `category` — the latter holds Turso's
        # friendly primary_topic label ("AI/ML"), so the old comparison against
        # a set of arXiv codes was never true and this feature was pinned to 0.
        # A paper is a match if ANY of its arXiv codes is in the user's set.
        onboarding_match_arr = np.asarray(
            [
                1.0 if (
                    onboarding_categories
                    and set(
                        (cand_meta.get(cid, {}).get("arxiv_categories") or "").split()
                    ) & onboarding_categories
                ) else 0.0
                for cid in valid_ids
            ],
            dtype=np.float32,
        )

        # ── Step 6: LightGBM re-ranking (37 features) ────────────────────
        t0_rerank = time.time()
        timing["features_ms"] = int((t0_rerank - t0_features) * 1000)
        reranked_ids, reranked_scores, reranked_embs = rerank_candidates(
            candidate_ids=valid_ids,
            candidate_embeddings=valid_embs,
            candidate_metadata=valid_meta,
            long_term_vec=lt_vec,
            short_term_vec=st_vec,
            negative_vec=neg_vec,
            # Phase 6 additions
            qdrant_scores=qdrant_scores,
            cluster_importance=per_candidate_importance,
            cluster_medoid=per_candidate_medoids,
            is_suppressed_category=is_suppressed_arr,
            onboarding_category_match=onboarding_match_arr,
            user_total_saves=user_total_saves,
            user_total_dismissals=user_total_dismissals,
        )
        t1_rerank = time.time()
        rerank_time_ms = int((t1_rerank - t0_rerank) * 1000)
        timing["rerank_ms"] = rerank_time_ms

        # ── Step 7: MMR diversity, WITHIN each interest ───────────────────
        #
        # Doc 06 §3.5 is explicit about the division of labour: "Quota (3.1)
        # handles cross-cluster diversity. MMR handles within-quota redundancy."
        # A single global MMR over the merged pool does not do that — it is
        # cluster-blind, and it TRUNCATES, which is what made it destructive.
        #
        # Measured on a live 2-interest user: the merge handed MMR a correct
        # 61/39 pool, MMR selected 39 from the dominant interest and exactly 1
        # from the other, and dumped the remaining 60 minority papers into the
        # exploration pool. Enforcing quota afterwards could not repair that —
        # by then there was only one minority paper left to arrange. Quota was
        # being honoured in the pool and then discarded one stage before it
        # reached the reader, which is the same defect as the concatenating
        # merge, one stage further down.
        #
        # Running MMR per cluster against that cluster's own slot budget keeps
        # both properties: redundancy is still suppressed among papers that
        # compete with each other, and no interest can be truncated away by a
        # neighbour that simply scores higher.
        t0_mmr = time.time()
        query_vec = lt_vec if lt_vec is not None else aligned_embs.mean(axis=0)

        importance_by_idx = {c.cluster_idx: c.importance for c in clusters}

        # Group the reranked candidates by the cluster that retrieved them,
        # preserving rerank order within each group.
        groups: "OrderedDict[int, list[int]]" = OrderedDict()
        for i, cid in enumerate(reranked_ids):
            groups.setdefault(paper_cluster_map.get(cid, -1), []).append(i)

        if len(groups) < 2:
            # Single interest (or none): the global form is already correct.
            mmr_selected = mmr_rerank(
                query_embedding=query_vec,
                candidate_embeddings=reranked_embs,
                candidate_ids=reranked_ids,
                scores=reranked_scores,
                lambda_param=0.6,
                top_k=limit,
            )
        else:
            # One scale for interests and the short-term supplement (-1): the
            # supplement keeps the share of the pool it holds, the interests
            # split the rest by importance (fusion.group_weights; audit F4).
            keys = list(groups)
            shares = group_weights({k: len(v) for k, v in groups.items()}, importance_by_idx)
            budgets = allocate_quotas([shares[k] for k in keys], total_slots=limit, min_slots=1)

            per_group: list[list[str]] = []
            for k, budget in zip(keys, budgets):
                idxs = groups[k]
                per_group.append(mmr_rerank(
                    query_embedding=query_vec,
                    candidate_embeddings=reranked_embs[idxs],
                    candidate_ids=[reranked_ids[i] for i in idxs],
                    scores=[reranked_scores[i] for i in idxs],
                    lambda_param=0.6,
                    top_k=min(budget, len(idxs)),
                ))

            # Interleave proportionally — the same stride schedule the
            # candidate merge uses, so a dominant interest still leads without
            # taking the whole head of the feed.
            mmr_selected = merge_quota_results(
                per_group, [len(g) for g in per_group])

        timing["mmr_ms"] = int((time.time() - t0_mmr) * 1000)

        # ── Step 7b: Quota on the SERVED order ────────────────────────────
        # Belt and braces after the per-cluster selection above: rounding in
        # the budget split, exhausted groups and the suppression filter can all
        # leave the interleave slightly off the entitlement. This re-derives the
        # cross-cluster arrangement from importance while leaving the ranker's
        # order within each cluster untouched. See fusion.enforce_quota_on_ranking.
        mmr_selected = enforce_quota_on_ranking(
            mmr_selected, paper_cluster_map, importance_by_idx,
        )

        # ── Step 8: Split into the ranked feed and the exploration pool ───
        # Exploration is NOT injected here any more. Doc 06 §3.5 specifies two
        # serendipitous papers per FEED, and with pagination a "feed" is one
        # page — so the injection happens per page in _build_page(), against
        # this pool. Injecting once over a 60-deep pool would have both diluted
        # the ratio and stranded every exploration pick on the last page.
        mmr_set = set(mmr_selected)
        explore_pool = [aid for aid in reranked_ids if aid not in mmr_set]

        # Bias the pool toward papers that are genuinely UNLIKE the profile.
        #
        # The card labels these "Something different" and doc 06 §3.5 asks for
        # SERENDIPITOUS picks, but the pool is by construction "everything the
        # ranker just rejected" — i.e. the next-best matches to the user's own
        # clusters. Sampling it uniformly served slightly-worse versions of what
        # the reader already sees, under a label claiming the opposite.
        #
        # Keeping the half furthest from the long-term profile costs nothing —
        # the embeddings and the profile are both already in hand — and makes
        # the label true relative to what is available. It is not true
        # serendipity: every candidate here was retrieved BY one of the user's
        # own medoids, so the pool has no papers from outside their
        # neighbourhoods at all. Getting those needs a retrieval this pipeline
        # does not currently make, which is a bigger change than this one.
        #
        # The far half rather than the single furthest paper, because the draw
        # must stay random: §3.11 needs a real per-paper selection probability,
        # and `explore_propensity` in _build_page() is computed over whatever
        # pool ends up here, so restricting it keeps that arithmetic correct.
        if lt_vec is not None and len(explore_pool) > 4:
            emb_by_id = {
                aid: reranked_embs[i] for i, aid in enumerate(reranked_ids)
            }
            lt_unit = lt_vec / (np.linalg.norm(lt_vec) + 1e-10)
            scored = sorted(
                explore_pool,
                key=lambda aid: float(
                    emb_by_id[aid] @ lt_unit
                    / (np.linalg.norm(emb_by_id[aid]) + 1e-10)
                ),
            )
            explore_pool = scored[: max(2, len(scored) // 2)]

        # Ticked interests with no cluster of their own supply the pool instead.
        # This is the retrieval the note above says is missing: papers from
        # outside every medoid's neighbourhood, chosen by the reader rather than
        # at random. Replayed on 2026-09-30, a reader with 7 saves who ticked
        # Computer Vision had its one vision save folded into an LLM-agents
        # cluster, so vision was never searched and "Something different" drew
        # a code-agent and a robotics paper. A ticked interest counts as
        # covered when any medoid lists one of its codes.
        uncovered: list[str] = []
        t0_explore = time.time()
        try:
            uncovered = await _uncovered_interest_papers(
                user_id, [c.medoid_paper_id for c in clusters],
                exclude=seen | set(mmr_selected))
        except Exception as e:  # exploration is optional; keep the far half
            errors.report("recommendations", "uncovered-interest exploration failed", e)
        timing["exploration_ms"] = int((time.time() - t0_explore) * 1000)
        if uncovered:
            explore_pool = uncovered

        # Phase 4.5 + 6.5: per-paper instrumentation, for the whole pool.
        # candidate_source here is the RETRIEVAL origin; papers served as an
        # exploration pick get that overridden at page-build time, since the
        # same paper is an exploration pick only by virtue of how it was served.
        # Name each cluster so the feed can show WHICH interest a paper came
        # from. Labelled from the user's own saved papers where possible —
        # those define the interest; the retrieved candidates only approximate
        # it. `saved_meta` was read beside the candidates' details above.
        # Clusters whose saves have none fall back to their candidates' metadata.
        cluster_labels: dict[int, str] = {}
        try:
            corpus: dict[int, list[dict]] = {}
            for c in clusters:
                rows = [saved_meta[pid] for pid in c.paper_ids if pid in saved_meta]
                if not rows:
                    rows = [
                        cand_meta[cid] for cid in valid_ids
                        if paper_cluster_map.get(cid) == c.cluster_idx
                    ][:12]
                if rows:
                    corpus[c.cluster_idx] = rows
            cluster_labels = label_clusters(corpus)
        except Exception as e:  # pragma: no cover - labels are decoration
            print(f"[recommendations] cluster labelling failed (non-fatal): {e}")

        because = _closest_own_papers(
            mmr_selected, dict(zip(reranked_ids, reranked_embs)), paper_cluster_map,
            {c.cluster_idx: c.paper_ids for c in clusters},
            aligned_ids, aligned_embs, aligned_weights,
            {pid: m.get("title") or "" for pid, m in saved_meta.items()})

        paper_tags: dict[str, dict] = {}
        for aid in mmr_selected + explore_pool:
            cluster_idx = paper_cluster_map.get(aid)
            if cluster_idx == -1:
                source = "short_term_supplement"
            elif aid in uncovered:
                source = "uncovered_interest"
            elif cluster_idx is not None:
                source = f"cluster_{cluster_idx}"
            else:
                source = "tier1_unknown"
            has_cluster = cluster_idx is not None and cluster_idx >= 0
            paper_tags[aid] = {
                "ranker_version": _RANKER_VERSION,
                "candidate_source": source,
                "cluster_id": str(cluster_idx) if has_cluster else "",
                "query_id": query_id,
                "propensity": 1.0,          # deterministic unless served as exploration
                "policy_id": _RANKER_VERSION,
                # Presentation only — never logged as an interaction field, so
                # it stays out of the §3.11 instrumentation contract.
                "cluster_label": cluster_labels.get(cluster_idx, "") if has_cluster else "",
                "cluster_tone": cluster_tone(cluster_idx) if has_cluster else -1,
                # Raw cosine against the cluster medoid that retrieved this
                # paper. The pipeline computed it, fed it to the reranker as
                # feature 0, and then discarded it at render time — so the one
                # number that answers "how close is this to what I read?" never
                # reached the reader. Tier 1 only: the other tiers retrieve by
                # id or return no scores, and a meter that appears on some
                # feeds and not others is worse than one that is clearly a
                # property of the clustered tier.
                "match": round(float(qdrant_score_map.get(aid, 0.0)), 4),
                "because": because.get(aid),
                "explore_area": aid in uncovered,
            }

        timing["total_ms"] = int((time.time() - t0_total) * 1000)
        return mmr_selected, explore_pool, paper_tags, rerank_time_ms, timing

    except Exception as e:
        # This handler covers a 473-line try spanning clustering, quota,
        # retrieval, metadata, reranking, MMR and labelling. Without a trace,
        # "multi-interest preprocessing failed" narrows the fault to
        # "somewhere in the feed" — and the user silently gets Tier 2 instead.
        # Degrading is the right behaviour; degrading SILENTLY was not.
        errors.report("recommendations", "Tier 1 failed, falling back to Tier 2", e)
        return [], [], {}, 0, {}


# ── Tier 2: EWMA single-vector search ────────────────────────────────────────

async def _ewma_recommend(
    user_id: str, seen: set[str], limit: int
) -> list[str]:
    """
    Use the long-term EWMA profile vector for vector search.

    Only activates after _MIN_EWMA_INTERACTIONS saves so the profile
    has had enough signal to be meaningful.  Returns [] to trigger fallback.
    """
    lt_count = await profiles.get_interaction_count(user_id, "long_term")
    if lt_count < _MIN_EWMA_INTERACTIONS:
        return []

    lt_vec = await profiles.load_profile(user_id, "long_term")
    if lt_vec is None:
        return []

    query_vec = lt_vec.tolist()
    return await qdrant_svc.search_by_vector(
        query_vector=query_vec,
        limit=limit,
        exclude_ids=seen,
        **_feed_query(),
    )
