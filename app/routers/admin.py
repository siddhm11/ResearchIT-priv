"""
Owner-only dashboards. Visible only to a browser holding the preview cookie, set
by visiting any page once with ?preview=<PREVIEW_TOKEN> (app/features.py), or
to the request carrying that token itself; everyone else gets a 404.

    GET /admin/ai          where the AI goes (app/ai_usage.py)
    GET /admin/readers     readers and what they do (app/analytics.py)
    GET /admin/searches    what people search for and what comes of it
    GET /admin/feed        what the feed showed, what readers did with it, how fast
    GET /admin/ai/history  every AI call, by the paper or search it was for
    GET /admin/visibility  crawlers, AI assistants and AI-answer referrals (app/visibility.py)

The owner's own use is left out of readers and searches unless ?me=1.
Counts and text only: no reader is shown against a query.
"""
from __future__ import annotations

import math
import time

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app import ai_usage, analytics, features, visibility
from app.templates_env import templates

router = APIRouter()


def _owner(request: Request) -> bool:
    return features.has_preview(request) or \
        features.preview_cookie_action(request.query_params.get("preview")) == "set"


def _nice(top: float) -> float:
    """A round scale top: a multiple of 4 for small counts (whole-number ticks),
    else the smallest 1, 2, 2.5 or 5 × 10^k at or above `top`."""
    if top <= 0:
        return 4
    if top <= 20:
        return max(4, 4 * math.ceil(top / 4))
    k = 10 ** (len(str(int(top))) - 1)
    for step in (1, 2, 2.5, 5, 10):
        if step * k >= top:
            return step * k
    return 10 * k


def _compact(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    if n >= 1000:
        return f"{n / 1000:.1f}K".replace(".0K", "K")
    return f"{n:g}"


def _day_label(day: str) -> str:
    return time.strftime("%d %b", time.strptime(day, "%Y-%m-%d")).lstrip("0")


def bars(points: list[dict], series: list[tuple[str, str]], unit: str = "") -> dict:
    """Stacked columns as percentages.

    points: [{"label": str, "values": {key: n}}], oldest first.
    series: [(key, label)], stacked bottom-up, coloured by slot in this order.
    About seven columns are labelled (every other one for two weeks, one in five
    for a month), counting back from the newest, so labels never collide.
    """
    totals = [sum(p["values"].get(k, 0) or 0 for k, _ in series) for p in points]
    top = _nice(max(totals, default=0))
    stride = max(1, math.ceil(len(points) / 7))
    columns = []
    for i, (p, total) in enumerate(zip(points, totals)):
        values = {k: p["values"].get(k, 0) or 0 for k, _ in series}
        columns.append({
            "label": p["label"], "show_label": (len(points) - 1 - i) % stride == 0,
            "height": round(100 * total / top, 2),
            "segments": [{"slot": j + 1, "n": values[k]} for j, (k, _) in enumerate(series) if values[k] > 0],
            "tip": {"title": p["label"], "total": total, "unit": unit,
                    "rows": [{"slot": j + 1, "label": lab, "n": values[k]}
                             for j, (k, lab) in reversed(list(enumerate(series))) if values[k]]},
        })
    legend = [{"slot": j + 1, "label": lab, "total": sum(p["values"].get(k, 0) or 0 for p in points)}
              for j, (k, lab) in enumerate(series)]
    ticks = [{"pct": 25 * k, "label": _compact(top * k / 4)} for k in range(5)]
    return {"columns": columns, "ticks": ticks, "legend": legend, "empty": not any(totals)}


def _me(request: Request) -> bool:
    return request.query_params.get("me") == "1"


@router.get("/admin/ai", response_class=HTMLResponse)
async def ai_dashboard(request: Request):
    if not _owner(request):
        return HTMLResponse("Not found", status_code=404)
    data = await ai_usage.dashboard()
    chart = bars([{"label": _day_label(d["day"]), "values": d["tokens"]} for d in data["history"]],
                 [(f, ai_usage.LABELS[f]) for f in ai_usage.FEATURES], unit="tokens")
    return templates.TemplateResponse(request, "admin_ai.html", {
        **data, "chart": chart, "labels": ai_usage.LABELS, "features_order": ai_usage.FEATURES, "active": "ai"})


@router.get("/admin/readers", response_class=HTMLResponse)
async def readers_dashboard(request: Request):
    if not _owner(request):
        return HTMLResponse("Not found", status_code=404)
    data = await analytics.readers_report(include_owner=_me(request))
    people = await analytics.people_report(include_owner=_me(request))
    people_daily = bars([{"label": _day_label(d["day"]), "values": {"new": d["new"], "returning": d["returning"]}}
                         for d in people["days"]], [("new", "New people"), ("returning", "Returning people")],
                        unit="people")
    daily = bars([{"label": _day_label(d["day"]), "values": {"new": d["new"], "returning": d["returning"]}}
                  for d in data["days"]], [("new", "New readers"), ("returning", "Returning readers")],
                 unit="readers")
    monthly = bars([{"label": time.strftime("%b %Y", time.strptime(m["month"], "%Y-%m")),
                     "values": {"r": m["readers"]}} for m in data["months"]],
                   [("r", "Readers who saved, passed or opened a paper")], unit="readers")
    return templates.TemplateResponse(request, "admin_readers.html", {
        **data, "daily": daily, "monthly": monthly, "active": "readers", "owner_toggle": data["include_owner"],
        "people": people, "people_daily": people_daily, "source_labels": SOURCE_LABELS})


# How each traffic group reads on the dashboard (app/analytics.py traffic_source).
SOURCE_LABELS = {"direct": "Direct (typed, bookmark, app, or no referrer)", "other": "Another website",
                 "unknown": "Not recorded"}


@router.get("/admin/searches", response_class=HTMLResponse)
async def searches_dashboard(request: Request):
    if not _owner(request):
        return HTMLResponse("Not found", status_code=404)
    data = await analytics.searches_report(include_owner=_me(request),
                                           include_unconfirmed=request.query_params.get("all") == "1")
    chart = bars([{"label": _day_label(d["day"]),
                   "values": {"found": d["searches"] - d["no_results"], "none": d["no_results"]}}
                  for d in data["days"]], [("found", "Found results"), ("none", "Found nothing")], unit="searches")
    return templates.TemplateResponse(request, "admin_searches.html", {
        **data, "chart": chart, "active": "searches", "owner_toggle": data["include_owner"]})


@router.get("/admin/feed", response_class=HTMLResponse)
async def feed_dashboard(request: Request):
    if not _owner(request):
        return HTMLResponse("Not found", status_code=404)
    data = await analytics.feed_report(include_owner=_me(request))
    from app import ops_digest
    ops = await ops_digest.last_days(7)
    data["ops"] = [{"day": day, "boots": m.get("boot", 0),
                    "errors": sum(n for k, n in m.items() if k.startswith("error:")),
                    "worst": max(((k[6:], n) for k, n in m.items() if k.startswith("error:")),
                                 key=lambda x: x[1], default=None),
                    "search_p95": m.get("search_p95_ms"), "feed_p95": m.get("feed_first_page_p95_ms")}
                   for day, m in sorted(ops.items(), reverse=True)]
    chart = bars([{"label": _day_label(d["day"]),
                   "values": {"saved": d["saved"], "opened": d["opened_only"], "passed": d["passed"]}} for d in data["days"]],
                 [("saved", "Saved"), ("passed", "Passed"), ("opened", "Opened, not saved")], unit="cards")
    return templates.TemplateResponse(request, "admin_feed.html", {
        **data, "chart": chart, "active": "feed", "owner_toggle": data["include_owner"]})


@router.get("/admin/ai/history", response_class=HTMLResponse)
async def ai_history_dashboard(request: Request):
    if not _owner(request):
        return HTMLResponse("Not found", status_code=404)
    data = await analytics.ai_history()
    return templates.TemplateResponse(request, "admin_history.html", {**data, "active": "history"})


def agent_usage(days: dict[str, dict[str, int]]) -> dict:
    """The agent API's use from ops_daily (app/agent_api.py, app/mcp_server.py):
    calls per tool and outcome; MCP connections split into apps a person uses,
    directory and scanner bots, and our own checks (agent_api.client_kind);
    which client made the MCP tool calls; and the connect -> list -> call funnel."""
    from collections import Counter
    from app.agent_api import client_kind
    week = sorted(days)[-7:]
    tools: dict[tuple[str, str], Counter] = {}
    clients, inits, callers, methods = Counter(), Counter(), Counter(), Counter()
    for day, metrics in days.items():
        for k, n in metrics.items():
            n = n or 0
            parts = k.split(":")
            if parts[0] == "agent" and len(parts) == 4:
                row = tools.setdefault((parts[1], parts[2]), Counter())
                row["month"] += n
                row["week"] += n if day in week else 0
                row["ok" if parts[3] == "ok" else "other"] += n
                if parts[3] != "ok":
                    row["why:" + parts[3]] += n
            elif parts[0] == "agent_client" and len(parts) == 2:
                clients[parts[1]] += n
            elif parts[0] == "mcp_init" and len(parts) == 2:
                inits[parts[1]] += n
            elif parts[0] == "mcp_tool_client" and len(parts) == 2:
                callers[parts[1]] += n
            elif parts[0] == "mcp_method" and len(parts) >= 2:
                methods[":".join(parts[1:])] += n
    rows = [{"surface": s, "tool": t, "week": c["week"], "month": c["month"], "ok": c["ok"],
             "failed": ", ".join(f"{k[4:]} {v}" for k, v in c.most_common() if k.startswith("why:"))}
            for (s, t), c in sorted(tools.items(), key=lambda x: -x[1]["month"])]
    kinds = {kind: Counter({k: v for k, v in inits.items() if client_kind(k) == kind})
             for kind in ("app", "bot", "ours")}
    ours = sum(n for name, n in clients.items() if name.startswith("researchit"))

    def first(prefix: str) -> str | None:
        """The first day in the window with a count under `prefix`: where a counter began."""
        hit = [d for d, m in days.items() if any(k.startswith(prefix) and v for k, v in m.items())]
        return _day_label(min(hit)) if hit else None
    return {"tools": rows, "clients": [{"name": k, "n": v} for k, v in clients.most_common(12)],
            "apps": [{"name": k, "n": v} for k, v in kinds["app"].most_common(12)],
            "bots": {"connections": sum(kinds["bot"].values()), "distinct": len(kinds["bot"]),
                     "top": [{"name": k, "n": v} for k, v in kinds["bot"].most_common(5)]},
            "tool_callers": [{"name": k, "n": v, "kind": client_kind(k)} for k, v in callers.most_common(12)],
            # Every connection figure from the one counter (mcp_init:*): the
            # method counters began later (10 Dec 2026), and mixing the two
            # said "7 connections ... 1,252 of the connections came from bots".
            "mcp": {"connections": sum(inits.values()), "connections_from": first("mcp_init:"),
                    "apps": sum(kinds["app"].values()), "ours": sum(kinds["ours"].values()),
                    "lists": methods.get("tools/list", 0), "lists_from": first("mcp_method:"),
                    "calls": sum(c["month"] for (s, _), c in tools.items() if s == "mcp")},
            "ours": ours}


@router.get("/admin/visibility", response_class=HTMLResponse)
async def visibility_dashboard(request: Request):
    if not _owner(request):
        return HTMLResponse("Not found", status_code=404)
    data = await visibility.report()
    from app import ops_digest, visitor_check
    # Every count present: analytics.flush_readers writes an unconfirmed:*
    # counter only when it is non-zero (the crawler never searches).
    unconfirmed = dict.fromkeys(("browsers", "pages", "opens", "searches"), 0)
    for metrics in (await ops_digest.last_days(7)).values():
        for k, n in metrics.items():
            if k.startswith("unconfirmed:"):
                unconfirmed[k[12:]] = unconfirmed.get(k[12:], 0) + (n or 0)
    data["silent"] = visitor_check.report()
    data["unconfirmed"] = unconfirmed
    data["agents"] = agent_usage(await ops_digest.last_days(28))
    chart = bars([{"label": _day_label(d["day"]), "values": d["values"]} for d in data["days"]],
                 [(k, label) for k, label in visibility.CLASSES], unit="fetches")
    return templates.TemplateResponse(request, "admin_visibility.html", {
        **data, "chart": chart, "class_labels": dict(visibility.CLASSES), "active": "visibility"})
