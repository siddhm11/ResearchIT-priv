"""
Saved papers router.

GET /saved
  – Shows all papers the user has currently saved (durable feedback history),
    grouped by the reader's interests, with each paper's figure and plain
    summary, when it was saved and whether it was opened (doc 06, 2026-12-04)
  – Metadata fetched via Turso DB (Phase 3.5), arXiv API fallback
GET /saved.bib
  – The same papers as BibTeX
"""
import json
import re
import unicodedata
import uuid
from typing import Literal
from fastapi import APIRouter, Request, Cookie
from fastapi.responses import HTMLResponse, Response
from app import arxiv_svc, card_data, db, errors, turso_svc
from app.recommend.labels import cluster_tone, label_clusters
from app.config import COOKIE_NAME, COOKIE_MAX_AGE
from app.templates_env import templates

router = APIRouter()


@router.get("/history", response_class=HTMLResponse)
async def reading_history(
    request: Request,
    view: Literal["opened", "discovered"] = "opened",
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    """Help a reader return to a paper without claiming it was read."""
    user_id = user_id or str(uuid.uuid4())
    rows = await db.get_recent_papers(user_id, opened=view == "opened", limit=50)
    ids = [r["paper_id"] for r in rows]
    meta = await db.get_cached_metadata_batch(ids) if ids else {}
    missing = [aid for aid in ids if aid not in meta]
    if missing:
        try:
            meta.update(await turso_svc.fetch_metadata_batch(missing))
        except Exception as e:
            print(f"[history] metadata unavailable: {e}")
    feedback = await db.get_current_feedback(user_id)
    saved_ids = {r["paper_id"] for r in feedback if r["event_type"] == "save"}
    dismissed_ids = {r["paper_id"] for r in feedback if r["event_type"] == "not_interested"}
    papers = [{
        **meta.get(row["paper_id"], {"title": "arXiv:" + row["paper_id"],
                                    "abstract": "Metadata is temporarily unavailable.",
                                    "authors": "[]", "category": "", "published": ""}),
        "arxiv_id": row["paper_id"], "last_seen": row["last_seen"],
        "saved": row["paper_id"] in saved_ids,
        "dismissed": row["paper_id"] in dismissed_ids,
    } for row in rows]
    resp = templates.TemplateResponse(request, "history.html", {"papers": papers, "view": view})
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


async def _saved(user_id: str) -> tuple[list[dict], dict[str, str]]:
    """The reader's saved papers (newest save first) with metadata, and when
    each was saved."""
    rows = [row for row in await db.get_current_feedback(user_id) if row["event_type"] == "save"]
    saved_at = {row["paper_id"]: row.get("timestamp") or "" for row in rows}
    saved_ids = list(saved_at)
    if not saved_ids:
        return [], saved_at
    # Phase 3.5: Turso primary, arXiv API fallback
    meta = await turso_svc.fetch_metadata_batch(saved_ids)
    missing = [aid for aid in saved_ids if aid not in meta]
    if missing:
        try:
            meta.update(await arxiv_svc.fetch_metadata_batch(missing))
        except Exception as e:
            print(f"[saved] arXiv fallback for {len(missing)} IDs failed: {e}")
    # Phase 4.3: Cache to SQLite so dismissal category JOINs work
    await db.cache_turso_metadata_batch(list(meta.values()))
    return [{**meta[aid], "saved": True, "dismissed": False} for aid in saved_ids if aid in meta], saved_at


async def _groups(user_id: str, papers: list[dict]) -> list[dict]:
    """Saved papers in the reader's interests, most important interest first.

    Interests are the clusters the feed already found (user_clusters), named
    the way the feed names them. Papers in no cluster go last under "Other
    saves". Fewer than two groups means no grouping: one list, no headers.
    """
    clusters = await db.get_user_clusters(user_id)
    home: dict[str, int] = {}
    for c in clusters:
        try:
            for pid in json.loads(c["paper_ids"] or "[]"):
                home.setdefault(pid, c["cluster_idx"])
        except (TypeError, ValueError):
            continue
    by_id = {p["arxiv_id"]: p for p in papers}
    corpus: dict[int, list[dict]] = {}
    for pid, idx in home.items():
        if pid in by_id:
            corpus.setdefault(idx, []).append(by_id[pid])
    try:
        labels = label_clusters(corpus)
    except Exception as e:                        # labels are decoration
        errors.report("saved", "labelling interests failed", e)
        labels = {}
    groups = [{"key": f"i{c['cluster_idx']}", "label": labels.get(c["cluster_idx"]) or "An interest",
               "tone": cluster_tone(c["cluster_idx"]), "papers": []}
              for c in clusters if c["cluster_idx"] in corpus]
    index = {g["key"]: g for g in groups}
    other = {"key": "other", "label": "Other saves", "tone": -1, "papers": []}
    for p in papers:                              # keeps newest-save-first order inside each group
        idx = home.get(p["arxiv_id"])
        g = index.get(f"i{idx}") if idx is not None and f"i{idx}" in index else other
        g["papers"].append(p)
    groups = [g for g in groups if g["papers"]] + ([other] if other["papers"] else [])
    return groups if len(groups) >= 2 else [{"key": "all", "label": "", "tone": -1, "papers": papers}]


@router.get("/saved", response_class=HTMLResponse)
async def saved_papers(
    request: Request,
    user_id: str | None = Cookie(default=None, alias=COOKIE_NAME),
):
    user_id = user_id or str(uuid.uuid4())
    papers, saved_at = await _saved(user_id)
    groups: list[dict] = []
    if papers:
        # Figures, plain summaries and full abstracts already saved locally;
        # never a model call or an arXiv request (app/card_data.py).
        papers = await card_data.enrich(papers, request)
        activity = await db.get_paper_activity(user_id, [p["arxiv_id"] for p in papers])
        for p in papers:
            act = activity.get(p["arxiv_id"], {})
            p["saved_at"] = saved_at.get(p["arxiv_id"], "")
            p["opened"] = act.get("opened", False)
            p["asked"] = act.get("asked", False)
        groups = await _groups(user_id, papers)

    # Arriving from a library link (app/routers/library.py).
    opened = request.query_params.get("opened")
    try:
        added = max(0, int(request.query_params.get("added", "0")))
    except ValueError:
        added = 0
    resp = templates.TemplateResponse(
        request,
        "saved.html",
        {
            "papers": papers,
            "groups": groups,
            "count": len(papers),
            "unopened": sum(1 for p in papers if not p.get("opened")),
            "opened": opened if opened in ("1", "here") else None,
            "added": added,
        },
    )
    resp.set_cookie(COOKIE_NAME, user_id, max_age=COOKIE_MAX_AGE, httponly=True)
    return resp


def _bib_escape(text: str) -> str:
    return re.sub(r"([{}])", r"\\\1", " ".join((text or "").split()))


def _bib_key(paper: dict, authors: list[str], year: str, used: set[str]) -> str:
    def ascii_word(s: str) -> str:
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
        return re.sub(r"[^A-Za-z0-9]", "", s)
    surname = ascii_word(authors[0].split()[-1]) if authors else "anon"
    words = [ascii_word(w) for w in (paper.get("title") or "").split()]
    first = next((w for w in words if len(w) > 3), words[0] if words else "paper")
    key = f"{surname.lower()}{year}{first.lower()}" or paper["arxiv_id"]
    base, n = key, 2
    while key in used:
        key, n = f"{base}{chr(96 + n)}", n + 1
    used.add(key)
    return key


def _authors(paper: dict) -> list[str]:
    raw = paper.get("authors") or ""
    try:
        parsed = json.loads(raw) if isinstance(raw, str) and raw.startswith("[") else None
    except ValueError:
        parsed = None
    if isinstance(parsed, list):
        return [str(a).strip() for a in parsed if str(a).strip()]
    if isinstance(raw, list):
        return [str(a).strip() for a in raw if str(a).strip()]
    return [a.strip() for a in str(raw).split(";" if ";" in str(raw) else ",") if a.strip()]


def to_bibtex(papers: list[dict]) -> str:
    """arXiv-style @misc entries, the form arXiv's own "Export BibTeX" gives."""
    used: set[str] = set()
    out = []
    for p in papers:
        authors = _authors(p)
        year = str(p.get("year") or (p.get("published") or "")[:4] or "")
        lines = [f"@misc{{{_bib_key(p, authors, year, used)},",
                 f"  title = {{{_bib_escape(p.get('title', ''))}}},"]
        if authors:
            lines.append(f"  author = {{{_bib_escape(' and '.join(authors))}}},")
        if year:
            lines.append(f"  year = {{{year}}},")
        lines += [f"  eprint = {{{p['arxiv_id']}}},", "  archivePrefix = {arXiv},"]
        if p.get("category"):
            lines.append(f"  primaryClass = {{{p['category']}}},")
        lines += [f"  url = {{https://arxiv.org/abs/{p['arxiv_id']}}}", "}"]
        out.append("\n".join(lines))
    return "\n\n".join(out) + ("\n" if out else "")


@router.get("/saved.bib")
async def saved_bibtex(user_id: str | None = Cookie(default=None, alias=COOKIE_NAME)):
    papers, _ = await _saved(user_id) if user_id else ([], {})
    return Response(to_bibtex(papers), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="researchit-library.bib"',
                             "Cache-Control": "no-store"})
