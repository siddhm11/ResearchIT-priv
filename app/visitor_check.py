"""Which visitors ran the page's script, and who the ones that never do are.

From 1 Dec 2026 a crawler that sends an ordinary browser's User-Agent and
keeps cookies opened every paper on the site, about two pages a minute around
the clock: 5,877 pages from 655 "readers" on 6 Dec, of which 51 ran any
JavaScript. It is not in app/bots.py, because it does not say what it is. Each
of its views queued arXiv fetches, wrote a reading-history row and a reader
row, and made the dashboards count it as hundreds of people.

A person's browser runs the page's script, which sends the reading beacon
(POST /api/v, app/routers/beacon.py). That response sets COOKIE, so a browser
is *confirmed* from its second request on. Work that only matters to a reader
waits for it: the arXiv fetches, the history row and the reader-day row. The
page itself is the same for everyone (docs/AEO-PLAN.md: no cloaking), and the
first page a person opens is caught up by the beacon (`first_confirmed`).

The cookie is a hint, not a lock: a scraper that sets it by hand gets what a
reader gets, which is no worse than before.

`note_page` / `note_beacon` tally pages and beacons per claimed browser and
per network, in memory only, for /admin/visibility: a group with many pages
and no beacons is a crawler in disguise, and its network says whose. Kept
DAYS days, capped at MAX_GROUPS keys; never written to the database, never
replicated. A network is the address cut to /24 (IPv4) or /48 (IPv6).
"""
from __future__ import annotations

import ipaddress
import time

COOKIE = "rit_js"
COOKIE_MAX_AGE = 60 * 60 * 24 * 365
DAYS = 7
MAX_GROUPS = 4000
UA_CHARS = 160

# (day, kind, key) -> [pages, beacons]; kind is "ua" or "net".
_groups: dict[tuple[str, str, str], list[int]] = {}


def confirmed(request) -> bool:
    """Whether this browser's script has reported in before (it carries COOKIE)."""
    try:
        return request.cookies.get(COOKIE) == "1"
    except Exception:
        return False


def mark(response) -> None:
    """Remember on the browser that its script ran. Set by the beacon only."""
    response.set_cookie(COOKIE, "1", max_age=COOKIE_MAX_AGE, httponly=True, samesite="lax")


def network(address: str | None) -> str:
    """The address cut to its network: /24 for IPv4, /48 for IPv6."""
    if not address:
        return "unknown"
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        return "unknown"
    prefix = 24 if ip.version == 4 else 48
    return str(ipaddress.ip_network(f"{ip}/{prefix}", strict=False))


def _day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _keys(request) -> list[tuple[str, str, str]]:
    from app import rate_limit
    day = _day()
    ua = (request.headers.get("user-agent") or "(none)").strip()[:UA_CHARS] or "(none)"
    return [(day, "ua", ua), (day, "net", network(rate_limit.client_key(request)))]


def _add(request, slot: int) -> None:
    try:
        keys = _keys(request)
    except Exception:
        return
    for key in keys:
        row = _groups.get(key)
        if row is None:
            if len(_groups) >= MAX_GROUPS:
                _prune()
                if len(_groups) >= MAX_GROUPS:
                    continue                      # full of today's groups; drop, never grow
            row = _groups[key] = [0, 0]
        row[slot] += 1


def _prune() -> None:
    cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - (DAYS - 1) * 86400))
    for key in [k for k in _groups if k[0] < cutoff]:
        del _groups[key]


def note_page(request) -> None:
    """A full page (not a fragment) served to a visitor who is not a known bot."""
    _add(request, 0)


def note_beacon(request) -> None:
    """A "view" beacon: this page's script ran."""
    _add(request, 1)


def report(top: int = 15) -> dict:
    """Per claimed browser and per network over the kept days, most pages first.

    `silent` groups are the ones whose pages almost never ran the script
    (beacons under 5% of pages, at least 20 pages): the crawler candidates.
    """
    _prune()
    out: dict[str, dict] = {}
    for kind in ("ua", "net"):
        sums: dict[str, list[int]] = {}
        for (day, k, key), (pages, beacons) in _groups.items():
            if k == kind:
                s = sums.setdefault(key, [0, 0])
                s[0] += pages
                s[1] += beacons
        rows = sorted(({"key": key, "pages": p, "beacons": b} for key, (p, b) in sums.items()),
                      key=lambda r: -r["pages"])
        out[kind] = {
            "all": rows[:top],
            "silent": [r for r in rows if r["pages"] >= 20 and r["beacons"] * 20 < r["pages"]][:top],
        }
    pages = sum(v[0] for k, v in _groups.items() if k[1] == "ua")
    beacons = sum(v[1] for k, v in _groups.items() if k[1] == "ua")
    days = sorted({k[0] for k in _groups})
    return {"pages": pages, "beacons": beacons, "since": days[0] if days else None,
            "ua": out["ua"], "net": out["net"]}


def reset() -> None:
    """For tests."""
    _groups.clear()
