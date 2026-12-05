"""
Turso (libSQL) metadata service — Phase 3.5.

Replaces arxiv_svc.fetch_metadata_batch() with direct Turso DB lookups.
Uses Turso's HTTP pipeline API — no additional Python dependencies needed
(just httpx, already installed).

The DB contains ~1.6M arXiv papers with metadata + citation counts from
Semantic Scholar, bulk-loaded from Kaggle.

Connection: TURSO_URL + TURSO_DB_TOKEN (env vars)
Table:      papers (arxiv_id UNIQUE INDEX)
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict

import httpx

from app import config
from app import errors
from app import http_client


# ── In-process metadata cache ────────────────────────────────────────────────
#
# Recommendations + search both fetch metadata for hundreds of arxiv_ids per
# request, often the same well-known papers across users. Each round-trip is
# 1-3s on a 1.6M-row libSQL DB. An in-process LRU absorbs the repeats.
#
# Trade-offs:
#   - Asyncio is single-threaded, no lock needed.
#   - Paper title/abstract/authors are effectively immutable for our use,
#     so we don't TTL-expire metadata. citation_count drifts but is only
#     used for display ranking; staleness is fine.
#   - 50K capacity at ~1KB per row -> ~50MB RAM ceiling.
#   - Copies in and out. Routes write per-reader fields (saved, query_id,
#     position) onto the papers they render; sharing the stored dicts leaked
#     one reader's saves and search attribution to the next (audit F1).

_METADATA_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_METADATA_CACHE_MAX = 50_000


def _cache_get(arxiv_id: str) -> dict | None:
    val = _METADATA_CACHE.get(arxiv_id)
    if val is None:
        return None
    # Mark as MRU
    _METADATA_CACHE.move_to_end(arxiv_id)
    return dict(val)


def _cache_put(arxiv_id: str, paper: dict) -> None:
    paper = dict(paper)
    if arxiv_id in _METADATA_CACHE:
        _METADATA_CACHE.move_to_end(arxiv_id)
        _METADATA_CACHE[arxiv_id] = paper
        return
    _METADATA_CACHE[arxiv_id] = paper
    if len(_METADATA_CACHE) > _METADATA_CACHE_MAX:
        # Evict LRU
        _METADATA_CACHE.popitem(last=False)


def metadata_cache_stats() -> dict:
    """For diagnostics: current cache size and max."""
    return {"size": len(_METADATA_CACHE), "max": _METADATA_CACHE_MAX}


# ── In-process trending cache ────────────────────────────────────────────────
#
# Trending is filter-by-LIKE on 1.6M rows -> ~15s cold. Onboarding has a
# small fixed set of category combinations, and citation counts barely
# change minute-to-minute. A short TTL converts the 15s wait into a
# one-time hit per category combo.
#
# Lists computed from the sidecar are kept for the life of the process
# instead ("lasting"): the sidecar only changes on a deploy, and at about one
# reader a day the hourly TTL meant nearly every first feed paid for them again
# (5.8 s of a 7.3 s feed on 7 Nov). discovery_svc.prewarm fills them at startup.

_TRENDING_CACHE: dict[tuple, tuple[float, list[dict], bool]] = {}
_TRENDING_TTL_SECONDS = 60 * 60  # 1 hour


def _starter_get(cache_key: tuple) -> list[dict] | None:
    """A cached starter list, as copies for the caller to annotate (see F1 above)."""
    cached = _TRENDING_CACHE.get(cache_key)
    if cached is None:
        return None
    stamp, papers, lasting = cached
    if not lasting and (time.time() - stamp) >= _TRENDING_TTL_SECONDS:
        return None
    return [dict(p) for p in papers]


def _starter_put(cache_key: tuple, papers: list[dict], *, lasting: bool = False) -> None:
    _TRENDING_CACHE[cache_key] = (time.time(), [dict(p) for p in papers], lasting)


# ── Public API ───────────────────────────────────────────────────────────────

async def fetch_metadata(arxiv_id: str) -> dict | None:
    """Fetch metadata for a single paper from Turso."""
    result = await fetch_metadata_batch([arxiv_id])
    return result.get(arxiv_id)


async def fetch_metadata_batch(arxiv_ids: list[str]) -> dict[str, dict]:
    """
    Fetch metadata for multiple papers from Turso DB.

    Returns {arxiv_id: paper_dict} for all IDs found.
    Paper dict has keys: arxiv_id, title, abstract, authors, category,
    published, year, citation_count, influential_citations.

    First checks the in-process LRU cache; only un-cached IDs hit the network.
    """
    if not arxiv_ids:
        return {}

    # Cache check — pull anything already-known up front.
    output: dict[str, dict] = {}
    misses: list[str] = []
    for aid in arxiv_ids:
        cached = _cache_get(aid)
        if cached is not None:
            output[aid] = cached
        else:
            misses.append(aid)

    if not misses:
        return output

    # Sidecar layer — a local SQLite mirror shipped in the image.  Sits between
    # the in-process cache and the network so every caller benefits without a
    # call-site change.  Anything it does not have falls through to Turso, so a
    # missing or partially-built sidecar only costs us the speedup.
    from app import local_meta
    if local_meta.is_available():
        # Off the event loop. local_meta is synchronous sqlite3 against a 2.7 GB
        # file, and a blocking call inside an async handler stalls EVERY other
        # in-flight request, including ones that never touch the sidecar.
        # Measured on a 300k-row stand-in, a 72 ms query held the loop for
        # 78 ms; off-loop that drops to scheduler granularity. The connection is
        # opened read-only with check_same_thread=False precisely so it can be
        # shared across threads (local_meta._probe).
        sidecar_rows = await asyncio.to_thread(local_meta.fetch_rows, misses)
        for row in sidecar_rows:
            paper = _to_paper_dict(row)
            if paper:
                output[paper["arxiv_id"]] = paper
                _cache_put(paper["arxiv_id"], paper)
        misses = [aid for aid in misses if aid not in output]
        if not misses:
            return output

    fetched = await _fetch_metadata_batch_uncached(misses)
    output.update(fetched)
    return output


async def _fetch_metadata_batch_uncached(arxiv_ids: list[str]) -> dict[str, dict]:
    """Network fetch for IDs we don't already have cached."""
    url = config.TURSO_URL
    token = config.TURSO_DB_TOKEN

    if not url or not token:
        print("[turso] TURSO_URL or TURSO_DB_TOKEN not configured, skipping")
        return {}

    # Build parameterised query with placeholders
    placeholders = ", ".join(["?" for _ in arxiv_ids])
    sql = f"SELECT arxiv_id, title, authors, categories, primary_topic, update_date, abstract_preview, citation_count, influential_citations FROM papers WHERE arxiv_id IN ({placeholders})"

    args = [{"type": "text", "value": aid} for aid in arxiv_ids]

    # Turso HTTP pipeline API
    pipeline_url = url.rstrip("/")
    # Convert to HTTP API URL format
    if pipeline_url.startswith("libsql://"):
        pipeline_url = "https://" + pipeline_url[len("libsql://"):]
    elif pipeline_url.startswith("http://"):
        pipeline_url = "https://" + pipeline_url[len("http://"):]
    elif not pipeline_url.startswith("https://"):
        pipeline_url = "https://" + pipeline_url

    payload = {
        "requests": [
            {
                "type": "execute",
                "stmt": {"sql": sql, "args": args},
            },
            {"type": "close"},
        ]
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()

    try:
        # Shared pooled client — see app/http_client.py. NOT `async with`:
        # that would close the pool for every other caller.
        resp = await http_client.get_client().post(
            f"{pipeline_url}/v2/pipeline",
            json=payload,
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
    except Exception as e:
        errors.report("turso", "metadata request failed", e)
        return {}

    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"[turso] Fetched metadata for {len(arxiv_ids)} IDs in {elapsed_ms:.0f}ms")

    try:
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return {}

        # First result is our execute response
        execute_result = results[0]
        if execute_result.get("type") == "error":
            print(f"[turso] Query error: {execute_result.get('error')}")
            return {}

        response = execute_result.get("response", {})
        result_data = response.get("result", {})
        cols = [c["name"] for c in result_data.get("cols", [])]
        rows = result_data.get("rows", [])

    except (KeyError, IndexError, TypeError) as e:
        print(f"[turso] Response parsing error: {e}")
        return {}

    # Convert rows to paper dicts matching the expected format
    output: dict[str, dict] = {}
    for row in rows:
        # Each row is a list of {"type": "text"|"integer"|"null", "value": ...}
        values = {}
        for i, col in enumerate(cols):
            cell = row[i]
            if cell.get("type") == "null":
                values[col] = None
            else:
                values[col] = cell.get("value", "")

        paper = _to_paper_dict(values)
        if paper:
            output[paper["arxiv_id"]] = paper
            _cache_put(paper["arxiv_id"], paper)

    return output


# Names kept per paper before "et al." (_to_paper_dict).
MAX_AUTHORS = 30


def _to_paper_dict(row: dict) -> dict | None:
    """
    Convert a Turso row into the paper dict format expected by templates.

    Template expects:
      arxiv_id, title, abstract, authors (JSON string), category, published, year
    Turso provides:
      arxiv_id, title, authors (comma-sep), categories, primary_topic,
      update_date, abstract_preview, citation_count, influential_citations
    """
    arxiv_id = row.get("arxiv_id")
    if not arxiv_id:
        return None

    # Convert authors from comma-separated to JSON array string
    authors_raw = row.get("authors") or ""
    if authors_raw.startswith("["):
        # Already JSON — leave as is
        authors_json = authors_raw
    else:
        # Stored rows join names with '; ', but arxiv_svc's fallback path
        # supplies comma-separated ones, so pick the separator per row.
        #
        # Splitting on ',' alone collapsed every stored paper into a single
        # blob "author", because a semicolon-joined string contains no commas
        # to split on — and where it did split, it split inside names
        # ("Smith, J."). Prefer ';' whenever the row uses it.
        sep = ";" if ";" in authors_raw else ","
        # Up to MAX_AUTHORS names, then "et al.": a paper page joins this whole
        # list, and it used to stop at five with no sign that more existed
        # ("Attention Is All You Need" has eight).
        names = [a.strip() for a in authors_raw.split(sep) if a.strip()]
        author_list = names[:MAX_AUTHORS] + (["et al."] if len(names) > MAX_AUTHORS else [])
        authors_json = json.dumps(author_list)

    # `category` is the primary arXiv code ("cs.CL"), taken as the first entry
    # of the space-separated categories list per arXiv's own convention.
    #
    # It used to be primary_topic, which stores coarse friendly labels
    # ("AI/ML", "Pure Mathematics", "Other Technical") — about 15 buckets for
    # 1.6M papers.  That broke three things at once:
    #
    #   1. Suppression (removed 2026-11-08) grouped by this field and
    #      operated at ~15-bucket granularity, so three dismissals inside
    #      "AI/ML" suppressed ~20% of the entire corpus.
    #   2. arxiv_svc's fallback sets this field to the real primary_category
    #      term, so the same column carried two different taxonomies depending
    #      on which source happened to serve the paper.
    #   3. The templates branch on `paper.category.startswith("cs.")` and render
    #      `category.split('.')[0]`, which silently never matched a friendly
    #      label.
    #
    # The friendly label is still available as `topic_label`.
    cats_raw = row.get("categories") or ""
    cat_codes = cats_raw.split()
    category = cat_codes[0] if cat_codes else (row.get("primary_topic") or "")

    # The year shown on a paper is when it was published, read from the arXiv
    # id; update_date is the last revision, so "Attention Is All You Need"
    # (1706.03762) showed 2023. update_date is the fallback for an id that
    # does not parse.
    from app.local_meta import pub_year_month
    update_date = row.get("update_date") or ""
    ym = pub_year_month(arxiv_id)
    year = ym[0] if ym else 0
    if not year and len(update_date) >= 4:
        try:
            year = int(update_date[:4])
        except ValueError:
            pass

    # Citation count (bonus data from Semantic Scholar)
    citation_count = 0
    try:
        citation_count = int(row.get("citation_count") or 0)
    except (ValueError, TypeError):
        pass

    influential = 0
    try:
        influential = int(row.get("influential_citations") or 0)
    except (ValueError, TypeError):
        pass

    return {
        "arxiv_id": arxiv_id,
        "title": (row.get("title") or "").replace("\n", " "),
        "abstract": (row.get("abstract_preview") or "").replace("\n", " "),
        "authors": authors_json,
        "category": category,
        # Full space-separated arXiv code list ("cs.CL cs.LG").  A paper can sit
        # in several categories; onboarding matching checks all of them, while
        # `category` above is just the primary one.
        "arxiv_categories": cats_raw,
        # Turso's coarse friendly label ("AI/ML").  Kept for display and
        # analytics only — never compare it against arXiv codes.
        "topic_label": row.get("primary_topic") or "",
        "published": update_date,
        "year": year,
        "citation_count": citation_count,
        "influential_citations": influential,
    }


# ── Phase 5: Trending papers for cold-start fallback ──────────────────────────

_WARNED: set[str] = set()


def _scan_fallback_allowed() -> bool:
    """The Turso fallback below reads every row of `papers` (~2M), and Turso's
    free plan allows 500M reads a month. Local servers run without the sidecar
    unless told otherwise, and each new reader's starter feed then scanned Turso:
    one of the reasons it blocked all reads on 2026-10-24. So the scan runs only
    on the Space (SPACE_ID is set there), where it means the sidecar failed to
    download, or when TURSO_SCAN_FALLBACK=on."""
    import os
    flag = os.getenv("TURSO_SCAN_FALLBACK", "").strip().lower()
    if flag in ("on", "1", "true", "yes"):
        return True
    if flag in ("off", "0", "false", "no"):
        return False
    return bool(os.getenv("SPACE_ID"))

async def fetch_trending_by_categories(
    categories: set[str], limit: int = 10
) -> list[dict]:
    """
    Fetch recently published, high-citation papers from Turso DB
    filtered by arXiv categories. Used as Tier 0 popularity fallback
    for onboarded users with zero saves.

    Cached in-process (1 hour TTL): citation counts barely change
    minute-to-minute, and onboarding has a small fixed set of category
    combinations, so the first cold-start hit pays the ~15s LIKE-scan
    cost once and subsequent users get an instant hit.

    Filter strategy:
      Turso's `primary_topic` column stores friendly labels like
      "AI/ML" / "Computer Vision" — NOT arxiv codes — and the mapping
      from arxiv code to friendly label is not 1:1 (e.g. Vaswani's
      cs.CL paper is labeled "AI/ML" while BERT's cs.CL paper is
      labeled "NLP/Computational Linguistics"). The `categories`
      column, however, contains the real space-separated arxiv codes
      ("cs.CL cs.LG"). So we filter via LIKE on `categories`.

      Performance: LIKE '%cs.XX%' with leading wildcard skips the index,
      but Turso's `citation_count > 0` filter + ORDER BY citation_count
      narrows the scan, and trending is not a hot path.
    """
    if not categories:
        return []

    cache_key = (tuple(sorted(categories)), limit)
    cached = _starter_get(cache_key)
    if cached is not None:
        return cached

    # Sidecar first.  This is the query that hurts most: on Turso it is a
    # LIKE '%code%' full scan plus a temp B-tree sort over 1.6M rows, and it
    # runs during onboarding, so the very first thing a new user does is wait
    # on it.  The TTL cache only helps the *second* user of a given category
    # combination, and with 20 groups there are far too many combinations for
    # that to hit often.  The sidecar indexes (code, citation_count DESC), so
    # this becomes an index range read.
    from app import local_meta
    if local_meta.is_available():
        # Off the event loop — see fetch_metadata_batch. This one matters more:
        # trending is the single most expensive query in the system and the one
        # that lands on brand-new users.
        rows = await asyncio.to_thread(
            local_meta.fetch_trending, set(categories),
            limit, config.TRENDING_RECENCY_MONTHS,
        )
        if rows:
            papers = [p for p in (_to_paper_dict(r) for r in rows) if p]
            for p in papers:
                _cache_put(p["arxiv_id"], p)
            _starter_put(cache_key, papers, lasting=True)
            return papers

    url = config.TURSO_URL
    token = config.TURSO_DB_TOKEN
    if not url or not token:
        return []
    if not _scan_fallback_allowed():
        if "scan" not in _WARNED:
            _WARNED.add("scan")
            print("[turso] no sidecar: the starter feed's Turso fallback is a ~2M-row scan, skipped "
                  "outside the Space. Set METADATA_SIDECAR_PATH, or TURSO_SCAN_FALLBACK=on to allow it.")
        return []

    cat_list = list(categories)
    # categories column is space-separated arxiv codes; arxiv codes
    # don't share substrings (no code is a substring of another), so
    # plain LIKE '%code%' is safe.
    like_clauses = " OR ".join(["categories LIKE ?" for _ in cat_list])

    # Recency window. This clause used to be missing entirely, which made the
    # fallback a pure all-time citation sort -- exactly what the comment on
    # TRENDING_RECENCY_MONTHS in config.py forbids ("the same canonical papers
    # to every user forever"). Measured before the fix: a brand-new cs.LG+cs.CL
    # user was served Attention Is All You Need, BERT, GPT-3, word2vec x2,
    # Bahdanau, RoBERTa, GRU, T5, Seq2Seq -- nothing newer than 2020, presented
    # as "trending".
    #
    # The sidecar path (local_meta.fetch_trending) already windowed correctly,
    # so in production this only bites when the sidecar is absent. The Dockerfile
    # treats a failed sidecar download as non-fatal and falls back here, so the
    # bug's trigger is a silent one: nothing errors, the feed just quietly
    # regresses to a museum.
    #
    # update_date is the last-revision date rather than the publication date the
    # sidecar derives from the arxiv id, so this is an approximation of the same
    # window. It is the only date column stored here, and approximating the
    # window beats not having one.
    months = max(1, int(config.TRENDING_RECENCY_MONTHS))
    base_cols = """SELECT arxiv_id, title, authors, categories, primary_topic,
                     update_date, abstract_preview, citation_count, influential_citations
              FROM papers"""
    sql = f"""{base_cols}
              WHERE ({like_clauses})
                AND citation_count > 0
                AND update_date >= date('now', ?)
              ORDER BY citation_count DESC, update_date DESC
              LIMIT ?"""

    args = [{"type": "text", "value": f"%{c}%"} for c in cat_list]
    args.append({"type": "text", "value": f"-{months} months"})
    args.append({"type": "integer", "value": str(limit)})

    # If the window returns too little, drop it rather than serve a short feed.
    # Categories are wildly uneven (~302k papers in cs.LG vs ~7.9k in q-bio.NC),
    # and the corpus is a periodic snapshot, so a thin category or a stale
    # ingest must degrade to "older but present" rather than to an empty feed --
    # the same widen-then-drop strategy local_meta.fetch_trending already uses.
    fallback_sql = f"""{base_cols}
              WHERE ({like_clauses})
                AND citation_count > 0
              ORDER BY citation_count DESC, update_date DESC
              LIMIT ?"""
    fallback_args = [{"type": "text", "value": f"%{c}%"} for c in cat_list]
    fallback_args.append({"type": "integer", "value": str(limit)})

    pipeline_url = url.rstrip("/")
    if pipeline_url.startswith("libsql://"):
        pipeline_url = "https://" + pipeline_url[len("libsql://"):]
    elif pipeline_url.startswith("http://"):
        pipeline_url = "https://" + pipeline_url[len("http://"):]
    elif not pipeline_url.startswith("https://"):
        pipeline_url = "https://" + pipeline_url

    # Both statements go in one pipeline. The unwindowed query is the fallback
    # for a thin category, and running it here costs one round trip instead of a
    # second 15-25s cold scan.
    payload = {
        "requests": [
            {"type": "execute", "stmt": {"sql": sql, "args": args}},
            {"type": "execute",
             "stmt": {"sql": fallback_sql, "args": fallback_args}},
            {"type": "close"},
        ]
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    # Use a longer timeout than metadata fetch — full table scan
    # for citation-sorted trending against 1.6M rows can spike to
    # 15-25s on the first cold hit. Once cached, warm reads are 0ms.
    try:
        resp = await http_client.get_client().post(
            f"{pipeline_url}/v2/pipeline",
            json=payload,
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        # Surface response body on HTTP errors — Turso's empty-string
        # exceptions were the symptom that hid this bug for months.
        body = ""
        try:
            body = e.response.text[:500]
        except Exception:
            pass
        print(f"[turso] trending HTTP error {e.response.status_code}: {body}")
        return []
    except Exception as e:
        print(f"[turso] trending request failed: {type(e).__name__}: {e!r}")
        return []

    try:
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return []

        def _rows_of(idx: int) -> tuple[list, list]:
            if idx >= len(results):
                return [], []
            res = results[idx]
            if res.get("type") == "error":
                print(f"[turso] trending query error: {res.get('error')}")
                return [], []
            rd = res.get("response", {}).get("result", {})
            return [c["name"] for c in rd.get("cols", [])], rd.get("rows", [])

        cols, rows = _rows_of(0)
        # Prefer the recency-windowed result; fall back only when the window
        # cannot fill the request, so a thin category still gets a full feed.
        if len(rows) < limit:
            fb_cols, fb_rows = _rows_of(1)
            if len(fb_rows) > len(rows):
                windowed = len(rows)
                cols, rows = fb_cols, fb_rows
                print(f"[turso] trending: recency window gave {windowed}/{limit}"
                      f" for {sorted(categories)} -- widened to all-time")
    except (KeyError, IndexError, TypeError) as e:
        print(f"[turso] trending parse error: {type(e).__name__}: {e!r}")
        return []

    papers = []
    for row in rows:
        values = {}
        for i, col in enumerate(cols):
            cell = row[i]
            if cell.get("type") == "null":
                values[col] = None
            else:
                values[col] = cell.get("value", "")
        paper = _to_paper_dict(values)
        if paper:
            papers.append(paper)

    print(f"[turso] trending: {len(papers)} papers in {len(categories)} categories")
    if papers:
        _starter_put(cache_key, papers)
        # Also seed metadata cache — these papers are likely to be
        # fetched again as part of recommendations / display.
        for p in papers:
            _cache_put(p["arxiv_id"], p)
    return papers


async def fetch_fresh_by_categories(categories: set[str], limit: int = 10) -> list[dict]:
    """
    Papers published in the corpus's last three months in `categories`, from
    the sidecar only (see local_meta.fetch_fresh). Turso has no index that
    makes this affordable, so without the sidecar the lane is simply empty.
    """
    if not categories:
        return []
    cache_key = ("fresh", tuple(sorted(categories)), limit)
    cached = _starter_get(cache_key)
    if cached is not None:
        return cached
    from app import local_meta
    if not local_meta.is_available():
        return []
    rows = await asyncio.to_thread(local_meta.fetch_fresh, set(categories), limit)
    papers = [p for p in (_to_paper_dict(r) for r in rows) if p]
    if papers:
        _starter_put(cache_key, papers, lasting=True)
        for p in papers:
            _cache_put(p["arxiv_id"], p)
    return papers


# ── Hugging Face Daily Papers history (scripts/daily_refresh.py writes it) ───

_HF_DAILY_SQL = (
    "SELECT h.arxiv_id, h.listed_on, h.title, h.keywords, h.summary, h.github_repo, "
    "u.upvotes, u.github_stars FROM hf_daily_papers h "
    "LEFT JOIN hf_upvote_history u ON u.arxiv_id = h.arxiv_id AND u.checked_on = "
    "(SELECT MAX(checked_on) FROM hf_upvote_history v WHERE v.arxiv_id = h.arxiv_id) "
    "WHERE h.listed_on >= ? ORDER BY h.listed_on")


async def fetch_hf_daily(since: str, timeout: float = 30) -> list[dict]:
    """Every paper the daily job recorded from Daily Papers lists dated `since`
    (YYYY-MM-DD) or later, with its newest upvote and star counts.

    Raises on failure: the caller keeps what it had rather than treating an
    outage as an empty history.
    """
    url, token = config.TURSO_URL, config.TURSO_DB_TOKEN
    if not url or not token:
        raise RuntimeError("TURSO_URL or TURSO_DB_TOKEN not configured")
    url = url.rstrip("/").replace("libsql://", "https://", 1).replace("http://", "https://", 1)
    resp = await http_client.get_client().post(
        f"{url}/v2/pipeline", timeout=timeout,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"requests": [{"type": "execute", "stmt": {"sql": _HF_DAILY_SQL,
                                                        "args": [{"type": "text", "value": since}]}},
                           {"type": "close"}]})
    resp.raise_for_status()
    res = resp.json()["results"][0]
    if res.get("type") == "error":
        raise RuntimeError(str(res.get("error"))[:200])
    result = res["response"]["result"]
    cols = [c["name"] for c in result["cols"]]
    out = []
    for row in result["rows"]:
        r = {c: (cell.get("value") if cell.get("type") != "null" else None) for c, cell in zip(cols, row)}
        try:
            keywords = json.loads(r["keywords"] or "[]")
        except ValueError:
            keywords = []
        out.append({"arxiv_id": r["arxiv_id"], "listed_on": r["listed_on"], "title": r["title"] or "",
                    "keywords": [k for k in keywords if isinstance(k, str)], "summary": r["summary"] or "",
                    "github": r["github_repo"] or "", "upvotes": int(r["upvotes"] or 0),
                    "stars": int(r["github_stars"] or 0)})
    return out


# ── Hacker News mentions (scripts/hn_harvest.py writes them; app/hn_svc.py reads) ──

async def query(sql: str, args: tuple = (), timeout: float = 30) -> list[dict]:
    """Rows of one read-only statement, as dicts keyed by column name.

    Raises on failure (not configured, HTTP error, an SQL error such as a
    missing table), so a caller can keep what it had instead of mistaking an
    outage for no data. Callers must bound what they read: page by rowid or
    look up by key, never scan a big table (Turso blocked every read on
    2026-10-24 after full scans used up the month's quota).
    """
    url, token = config.TURSO_URL, config.TURSO_DB_TOKEN
    if not url or not token:
        raise RuntimeError("TURSO_URL or TURSO_DB_TOKEN not configured")
    url = url.rstrip("/").replace("libsql://", "https://", 1).replace("http://", "https://", 1)
    stmt_args = [{"type": "integer", "value": str(a)} if isinstance(a, int) and not isinstance(a, bool)
                 else {"type": "text", "value": str(a)} for a in args]
    resp = await http_client.get_client().post(
        f"{url}/v2/pipeline", timeout=timeout,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"requests": [{"type": "execute", "stmt": {"sql": sql, "args": stmt_args}},
                           {"type": "close"}]})
    resp.raise_for_status()
    res = resp.json()["results"][0]
    if res.get("type") == "error":
        raise RuntimeError(str(res.get("error"))[:200])
    result = res["response"]["result"]
    cols = [c["name"] for c in result["cols"]]
    out = []
    for row in result["rows"]:
        r = {}
        for c, cell in zip(cols, row):
            kind = cell.get("type")
            v = cell.get("value")
            r[c] = None if kind == "null" else int(v) if kind == "integer" else v
        out.append(r)
    return out
