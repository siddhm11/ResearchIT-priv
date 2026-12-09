"""
/v1: the agent API as plain JSON (app/agent_api.py has the rules). Read-only,
no login, no cookie. FastAPI documents it at /docs and /openapi.json.
"""
from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from app import agent_api, rate_limit

router = APIRouter(prefix="/v1", tags=["agent API"])


def _who(request: Request) -> agent_api.Caller:
    return agent_api.caller(rate_limit.client_key(request), request.headers.get("user-agent"), "v1")


async def _answer(request: Request, tool: str, fn, *args, **kw) -> JSONResponse:
    try:
        out = await agent_api.call(tool, _who(request), fn, *args, **kw)
    except agent_api.AgentError as e:
        headers = {"Retry-After": str(e.retry_after)} if e.retry_after else {}
        return JSONResponse(e.as_json(), status_code=e.status, headers=headers)
    return JSONResponse(out, headers={"Cache-Control": "no-store"})


LABS_HEADERS = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET",
                "Vary": "Origin"}


@router.get("/labs/{arxiv_id:path}", summary="The arXivLabs panel: similar and older papers for one paper",
            include_in_schema=False)
async def labs(request: Request, arxiv_id: str):
    """Called by ResearchIT's script on arXiv abstract pages (integrations/arxivlabs/).
    Read-only, no cookie, cached a day here and in the browser."""
    who = agent_api.caller(rate_limit.client_key(request), request.headers.get("user-agent"), "labs",
                           mcp_client="arxiv-labs")
    try:
        out = await agent_api.call("labs", who, agent_api.labs, arxiv_id)
    except agent_api.AgentError as e:
        headers = {**LABS_HEADERS, "Cache-Control": "no-store"}
        if e.retry_after:
            headers["Retry-After"] = str(e.retry_after)
        return JSONResponse(e.as_json(), status_code=e.status, headers=headers)
    return JSONResponse(out, headers={**LABS_HEADERS, "Cache-Control": "public, max-age=86400"})


@router.get("", summary="What this API offers")
async def index():
    if not agent_api.enabled():
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    from app import config
    base = config.PUBLIC_URL
    return {
        "name": "ResearchIT agent API",
        "about": "Read-only search and discovery over about 2 million arXiv papers (titles, abstracts, "
                 "metadata; no PDFs). Free, no key. MCP clients can use " + base + "/mcp instead.",
        "endpoints": {
            "search": base + "/v1/search?q=...&limit=10&since_year=&category=",
            "fetch": base + "/v1/papers/{arxiv_id}",
            "similar_papers": base + "/v1/papers/{arxiv_id}/similar?limit=10&since_year=&before_year=",
            "topic_trends": base + "/v1/topics  and  /v1/topics/{topic}",
            "hn_lasting": base + "/v1/hn/lasting?limit=20&field=",
            "reading_list": base + "/v1/lists  and  /v1/lists/{slug}?include_recent=false",
        },
        "limits": {"searches_per_minute": agent_api.SEARCH_PER_MIN, "searches_per_day": agent_api.SEARCH_PER_DAY,
                   "other_calls_per_minute": agent_api.CALLS_PER_MIN},
        "docs": base + "/docs",
    }


@router.get("/search", summary="Papers for a topic or question, best first")
async def search(request: Request, q: str = Query("", description="What to look for, in the field's own terms (used as written, not rewritten); keep acronyms as written"),
                 limit: int = Query(10, ge=1, le=25), since_year: int | None = None,
                 category: str | None = Query(None, description="arXiv code: cs, cs.LG, stat.ML, quant-ph")):
    return await _answer(request, "search", agent_api.search, q, limit=limit, since_year=since_year,
                         category=category)


@router.get("/papers/{arxiv_id:path}/similar", summary="Papers closest in meaning to one paper")
async def similar(request: Request, arxiv_id: str, limit: int = Query(10, ge=1, le=25),
                  since_year: int | None = None,
                  before_year: int | None = Query(None, description="Older work only: first posted before")):
    return await _answer(request, "similar_papers", agent_api.similar_papers, arxiv_id, limit=limit,
                         since_year=since_year, before_year=before_year)


@router.get("/papers/{arxiv_id:path}", summary="One paper: full abstract, authors, dates, links")
async def paper(request: Request, arxiv_id: str):
    return await _answer(request, "fetch", agent_api.fetch, arxiv_id)


@router.get("/topics", summary="Rising, cooling and steady research topics")
async def topics(request: Request):
    return await _answer(request, "topic_trends", agent_api.topic_trends)


@router.get("/topics/{topic}", summary="One topic's trend and top papers")
async def topic(request: Request, topic: str):
    return await _answer(request, "topic_trends", agent_api.topic_trends, topic)


@router.get("/hn/lasting", summary="Papers Hacker News kept linking to for years")
async def hn_lasting(request: Request, limit: int = Query(20, ge=1, le=50), field: str | None = None):
    return await _answer(request, "hn_lasting", agent_api.hn_lasting, limit=limit, field=field)


@router.get("/lists", summary="Curated reading lists")
async def lists(request: Request):
    return await _answer(request, "reading_list", agent_api.reading_list)


@router.get("/lists/{slug}", summary="One reading list's papers with the curator's notes")
async def one_list(request: Request, slug: str, include_recent: bool = False):
    return await _answer(request, "reading_list", agent_api.reading_list, slug, include_recent=include_recent)
