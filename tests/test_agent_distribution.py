"""Getting ResearchIT's MCP server found and installed: the /connect page, the
server card (SEP-2127) and AI catalog, counting which app connected, and the
agents section of /admin/visibility.
"""
from __future__ import annotations

import base64
import json
import re
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from app import agent_api, config, ops_digest
from app.main import app

UA = {"user-agent": "Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/131 Safari/537.36"}


@pytest.fixture
def c(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_URL", "https://researchit.example")
    monkeypatch.setattr(ops_digest, "_counts", {})
    with TestClient(app) as client:
        yield client


# ── /connect ─────────────────────────────────────────────────────────────────

def test_connect_page_gives_each_app_a_working_setup(c):
    r = c.get("/connect", headers=UA)
    assert r.status_code == 200
    html = r.text
    mcp = "https://researchit.example/mcp"
    assert mcp in html
    assert f"claude mcp add --transport http researchit {mcp}" in html
    # Cursor's one-click link carries base64 JSON with the URL.
    link = re.search(r'href="(cursor://anysphere\.cursor-deeplink/mcp/install\?[^"]+)"', html).group(1)
    q = parse_qs(urlparse(link.replace("&amp;", "&")).query)
    assert q["name"] == ["researchit"]
    assert json.loads(base64.b64decode(q["config"][0])) == {"url": mcp}
    # VS Code's own mcp.json shape (servers / type http).
    assert "&#34;servers&#34;" in html or '"servers"' in html
    # Limits come from the code, never typed in.
    assert f"Up to {agent_api.SEARCH_PER_MIN} searches a minute" in html


def test_connect_page_is_linked_from_about_llms_and_the_sitemap(c):
    assert 'href="/connect"' in c.get("/about", headers=UA).text
    assert "https://researchit.example/connect" in c.get("/llms.txt").text
    assert "https://researchit.example/connect" in c.get("/sitemap.xml").text


# ── server card and AI catalog ───────────────────────────────────────────────

def test_server_card_follows_the_spec(c):
    r = c.get("/mcp/server-card")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/mcp-server-card+json")
    assert r.headers["access-control-allow-origin"] == "*"
    assert "max-age=3600" in r.headers["cache-control"]
    card = r.json()
    assert card["$schema"] == "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json"
    assert re.fullmatch(r"[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+", card["name"])
    assert 1 <= len(card["description"]) <= 100 and card["version"]
    assert card["remotes"] == [{"type": "streamable-http", "url": "https://researchit.example/mcp"}]
    assert "tools" not in card                                 # the spec leaves primitives to the server
    # Same name as the MCP Registry entry, so the two never disagree.
    assert card["name"] == json.load(open("server.json"))["name"]
    again = c.get("/mcp/server-card", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304


def test_server_card_answers_a_cors_preflight(c):
    r = c.options("/mcp/server-card")
    assert r.status_code == 204 and r.headers["access-control-allow-methods"] == "GET"


def test_the_mcp_endpoint_itself_still_answers(c):
    """The card's route sits beside /mcp, never in front of it."""
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
               headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
                        "MCP-Protocol-Version": "2025-11-25"})
    assert r.status_code == 200


def test_ai_catalog_points_at_the_card(c):
    r = c.get("/.well-known/ai-catalog.json")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/ai-catalog+json")
    entry = r.json()["entries"][0]
    assert entry["type"] == "application/mcp-server-card+json"
    assert entry["url"] == "https://researchit.example/mcp/server-card"


# ── which app connected ──────────────────────────────────────────────────────

def _init(c, name):
    return c.post("/mcp", headers={"Accept": "application/json, text/event-stream",
                                   "Content-Type": "application/json", "MCP-Protocol-Version": "2025-11-25"},
                  json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                                   "clientInfo": {"name": name, "version": "1"}}})


def test_the_handshake_counts_the_app_and_still_answers(c):
    assert _init(c, "cursor-vscode").status_code == 200
    assert _init(c, "claude-ai").status_code == 200
    counts = {k[1]: n for k, n in ops_digest._counts.items() if k[1].startswith("mcp_init:")}
    assert counts == {"mcp_init:cursor": 1, "mcp_init:claude": 1}


def test_only_the_handshake_is_counted():
    from app import mcp_server
    assert mcp_server.note_client(b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}') is None
    assert mcp_server.note_client(b"not json") is None
    assert mcp_server.note_client(b'{"method":"initialize","params":{"clientInfo":"x"}}') == "other"


# ── the owner's view ─────────────────────────────────────────────────────────

def test_agent_usage_sums_tools_apps_and_our_own_scripts():
    from app.routers.admin import agent_usage
    days = {"2026-12-06": {"agent:mcp:search:ok": 5, "agent:mcp:search:busy": 2, "mcp_init:claude": 3,
                           "agent_client:claude": 7, "agent_client:researchit-search-check": 40},
            "2026-12-07": {"agent:v1:fetch:ok": 1, "error:feed": 9}}
    u = agent_usage(days)
    search = next(r for r in u["tools"] if r["tool"] == "search")
    assert (search["month"], search["ok"], search["failed"]) == (7, 5, "busy 2")
    assert u["apps"] == [{"name": "claude", "n": 3}] and u["ours"] == 40


def test_visibility_page_shows_agent_use(c, monkeypatch):
    monkeypatch.setattr(config, "PREVIEW_TOKEN", "owner-token")
    ops_digest.count("agent:mcp:search:ok", 4)
    ops_digest.count("mcp_init:cursor", 2)
    html = c.get("/admin/visibility?preview=owner-token").text
    assert "AI agents using the tools" in html and "cursor" in html
