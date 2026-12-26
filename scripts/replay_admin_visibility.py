"""Render /admin/visibility locally from production's counters, before a deploy.

Unit fixtures agree with the code by construction; production has counters
that were never written and counters that began on different days. This reads
the last 28 days of ops_daily from Turso (read-only), loads them into a
throwaway SQLite file and renders the page through the app: once as they are,
then once without each counter that is often missing (production's shape on
days nothing was counted). Every render must be a 200, show no
None/null/undefined/NaN, and have MCP connection figures that add up.

    set -a && source .env.local && set +a
    .venv/bin/python scripts/replay_admin_visibility.py [--show]

Exit 0: clean. Exit 1: the failing variants are printed. On 12 Dec 2026 it was
red on the code of 3ec51ef: a 500 without unconfirmed:searches (live 7-11 Dec)
and "MCP, 28 days: 7 connections ... 1,252 of the connections came from bots".
"""
from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAD = re.compile(r"\b(None(?! yet| so far)|null|undefined|NaN|nan)\b")
# Counters that are written only when non-zero or began after the window did.
OFTEN_MISSING = ("unconfirmed:", "mcp_method:", "mcp_init:", "mcp_tool_client:")
MCP_LINE = re.compile(r"MCP connections, 28 days(?: \(counted from [^)]+\))?: ([\d,]+)(?:: ([\d,]+) from [\d,]+ "
                      r"directory, scanner and unknown bots.*?, ([\d,]+) from apps a person uses, ([\d,]+) from our "
                      r"own checks)?\.")


def _n(s: str | None) -> int:
    return int(s.replace(",", "")) if s else 0


def problems(status: int, text: str) -> list[str]:
    out = [] if status == 200 else [f"HTTP {status}"]
    out += [f"shows {text[max(0, m.start() - 50):m.end() + 20]!r}" for m in BAD.finditer(text)][:3]
    m = MCP_LINE.search(text)
    if not m:
        out.append("no MCP connections line")
    elif m.group(2) is not None and _n(m.group(1)) != _n(m.group(2)) + _n(m.group(3)) + _n(m.group(4)):
        out.append(f"MCP figures do not add up: {m.group(0)[:160]!r}")
    return out


def main() -> int:
    sys.path.insert(0, ROOT)
    # Before any app import: app/db.py copies DB_PATH from the environment once,
    # at import, and the real one must never be touched.
    db_path = os.path.join(tempfile.mkdtemp(prefix="replay-"), "replay.db")
    os.environ["DB_PATH"] = db_path
    os.environ["TURSO_SYNC_DISABLED"] = "1"
    from app import config, db, ops_digest, turso_sync
    if config.DB_PATH != db_path or db.DB_PATH != db_path:
        print("[replay] FAIL: app modules were imported before DB_PATH was set")
        return 1

    rows = asyncio.run(turso_sync._execute([{"sql": (
        "SELECT day, metric, n FROM ops_daily WHERE day >= date('now', '-27 day') ORDER BY day, metric")}]))[0]
    print(f"[replay] {len(rows)} production counter rows, {rows[0][0] if rows else '-'}..{rows[-1][0] if rows else '-'}")
    config.PREVIEW_TOKEN = "replay-token"
    asyncio.run(db.init_db())

    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)

    def render(subset: list) -> tuple[int, str]:
        con = sqlite3.connect(db_path)
        con.execute("DELETE FROM ops_daily")
        con.executemany("INSERT OR REPLACE INTO ops_daily (day, metric, n) VALUES (?, ?, ?)", subset)
        con.commit()
        con.close()
        ops_digest._counts.clear()
        try:
            page = client.get("/admin/visibility?preview=replay-token")
        except Exception as e:                   # the template raised: the 500 a browser would get
            return 500, f"{type(e).__name__}: {e}"
        text = re.sub(r"<script.*?</script>|<style.*?</style>", "", page.text, flags=re.S)
        return page.status_code, re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))

    variants = [("as in production", rows)]
    for metric in sorted({m for _, m, _ in rows if m.startswith(OFTEN_MISSING)}):
        variants.append((f"without {metric}", [r for r in rows if r[1] != metric]))
    failed = 0
    for name, subset in variants:
        status, text = render(subset)
        found = problems(status, text)
        if name == variants[0][0] and "--show" in sys.argv:
            i = text.find("MCP connections")
            print(text[i:i + 700])
        if found:
            failed += 1
            print(f"[replay] FAIL {name}: {'; '.join(found)[:300]}")
    print(f"[replay] {'OK' if not failed else 'FAIL'}: {len(variants) - failed} of {len(variants)} renders clean")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
