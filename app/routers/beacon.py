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
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import Response

from app import analytics, bots, config, features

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
    if isinstance(data, dict):
        analytics.record_beacon(user_id, features.has_preview(request), data,
                                request.headers.get("host") or "")
    return done
