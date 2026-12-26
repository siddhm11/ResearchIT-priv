"""POST /api/v: the page's script reporting that a person is reading.

Counting from the server alone counted browsers, not people: headless test
browsers, scripts that send a browser's User-Agent and visits that left
before the page drew all became "readers" (2026-11-30: of 45 readers in 30
days, 18 were the owner's test browsers and one was the nightly search check).
A beacon arrives only when the page's JavaScript ran, the page was in view
or touched, and the browser did not declare itself automated
(navigator.webdriver, set by Playwright, Puppeteer and Selenium). Its "leave"
report adds the seconds the page was in view.

It stores counts on the reader's day row and, for the first view of the
day, where they came from (a group such as search:google, never an address)
and the type of page they landed on. Crawlers, our own scripts and requests
without a reader cookie are ignored. Always 204: a beacon has no reader to
answer.

The first "view" from a browser that is not automated also sets the cookie
that marks it as one whose script runs (app/visitor_check.py), and catches up
the work a paper page held back until then: its history row and arXiv fetches.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import Response

from app import analytics, bots, config, features, visitor_check

router = APIRouter()
MAX_BODY = 2048


@router.post("/api/v", include_in_schema=False)
async def beacon(request: Request) -> Response:
    done = Response(status_code=204, headers={"Cache-Control": "no-store"})
    if bots.is_bot(request) or analytics.is_synthetic(request):
        return done
    user_id = request.cookies.get(config.COOKIE_NAME)
    body = await request.body()
    if not user_id or len(body) > MAX_BODY:
        return done
    try:
        data = json.loads(body or b"{}")
    except (ValueError, UnicodeDecodeError):
        return done
    if not isinstance(data, dict):
        return done
    counted = analytics.record_beacon(user_id, features.has_preview(request), data,
                                      request.headers.get("host") or "")
    if counted in ("human", "automated"):
        visitor_check.note_beacon(request)
    if counted == "human" and analytics.has_held_searches(user_id):
        # Searches this browser made before its script reported in: a person's.
        # On any human beacon, not just the first: the front page's beacon can
        # set the cookie while a search from that page is still on its way.
        from app.routers import events
        events._spawn(analytics.confirm_searches(user_id))
    if counted == "human" and not visitor_check.confirmed(request):
        # The first page this browser's script ran on: from now on it is a
        # reader (app/visitor_check.py), and that page's held-back work runs.
        visitor_check.mark(done)
        from app.routers import events, paper
        events._spawn(paper.first_confirmed_view(user_id, str(data.get("p") or "")[:200]))
    return done
