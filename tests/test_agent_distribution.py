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


# ── telling apps from bots, and the funnel (2026-12-11) ─────────────────────

@pytest.mark.parametrize("raw,name,kind", [
    ("claude-ai", "claude", "app"), ("Visual Studio Code", "vscode", "app"),
    ("cursor-vscode", "cursor", "app"), ("claude-code", "claude-code", "app"),
    ("codex-mcp-client", "codex", "app"), ("openai-mcp/1.0.0", "chatgpt", "app"),
    ("mcp4copilot-probe", "mcp4copilot-probe", "bot"), ("posthog-mcp-registry-probe", "posthog-mcp-registry-probe", "bot"),
    ("glama", "glama", "bot"), ("mcpbeat", "mcpbeat", "bot"),
    ("researchit-deploy-check", "researchit-deploy-check", "ours"),
])
def test_clients_are_named_and_sorted_into_apps_bots_and_ours(raw, name, kind):
    assert agent_api.client_name(raw) == name and agent_api.client_kind(name) == kind


def test_both_of_anthropics_outbound_ranges_share_the_claude_budget():
    assert agent_api.caller("160.79.104.20", "x", "mcp").broker == "claude"
    assert agent_api.caller("153.61.208.9", "x", "mcp").broker == "claude"
    assert agent_api.caller("8.8.8.8", "x", "mcp").broker is None


def test_a_bad_id_is_echoed_with_what_to_do_instead():
    with pytest.raises(agent_api.BadInput) as e:
        agent_api.paper_id("attention is all you need")
    assert "'attention is all you need' is not an arXiv id" in e.value.message and "use search" in e.value.message


MCP_H = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
         "MCP-Protocol-Version": "2025-11-25", "User-Agent": "node"}


def _rpc(c, method, params=None, headers=None):
    body = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        body["params"] = params
    return c.post("/mcp", headers={**MCP_H, **(headers or {})}, json=body)


def _counts(prefix):
    return {k[1]: n for k, n in ops_digest._counts.items() if k[1].startswith(prefix)}


def test_the_funnel_and_the_calling_app_are_counted(c):
    _init(c, "Visual Studio Code")
    _rpc(c, "tools/list")
    _rpc(c, "tools/call", {"name": "fetch", "arguments": {"id": "not an id"},
                           "_meta": {"io.modelcontextprotocol/clientInfo": {"name": "cursor-vscode"}}})
    _rpc(c, "tools/call", {"name": "fetch", "arguments": {"id": "still not"}})
    assert _counts("mcp_method:") == {"mcp_method:initialize": 1, "mcp_method:tools/list": 1,
                                      "mcp_method:tools/call": 2}
    assert _counts("mcp_init:") == {"mcp_init:vscode": 1}
    assert _counts("mcp_tool_client:") == {"mcp_tool_client:cursor": 1, "mcp_tool_client:node": 1}
    assert _counts("agent:mcp:fetch:") == {"agent:mcp:fetch:bad_input": 2}    # agent_api's own, not doubled


def test_calls_the_sdk_refuses_are_counted_as_bad_input(c):
    _rpc(c, "tools/call", {"name": "fetch", "arguments": {"arxiv_id": "1706.03762"}})   # wrong argument name
    _rpc(c, "tools/call", {"name": "summarise", "arguments": {}})
    assert _counts("agent:mcp:") == {"agent:mcp:fetch:bad_input": 1, "agent:mcp:unknown:bad_input": 1}


def test_a_refused_handshake_is_not_counted_as_a_connection(c):
    r = _init_with_host(c, "evil.example")
    assert r.status_code == 421
    assert _counts("mcp_init:") == {} and _counts("mcp_http:") == {"mcp_http:421": 1}


def _init_with_host(c, host):
    return c.post("/mcp", headers={**MCP_H, "Host": host},
                  json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                                   "clientInfo": {"name": "claude-ai", "version": "1"}}})


def test_agent_usage_separates_apps_bots_and_ours():
    from app.routers.admin import agent_usage
    u = agent_usage({"2026-12-10": {"mcp_init:claude": 2, "mcp_init:glimind-probe": 76, "mcp_init:mcpbeat": 82,
                                    "mcp_init:researchit-deploy-check": 1, "mcp_method:initialize": 161,
                                    "mcp_method:tools/list": 40, "mcp_method:tools/call": 9,
                                    "mcp_tool_client:claude": 3, "mcp_tool_client:kitscout-free-test": 6}})
    assert u["apps"] == [{"name": "claude", "n": 2}]
    assert u["bots"]["connections"] == 158 and u["bots"]["distinct"] == 2 and u["bots"]["top"][0]["name"] == "mcpbeat"
    assert (u["mcp"]["connections"], u["mcp"]["apps"], u["mcp"]["ours"], u["mcp"]["lists"]) == (161, 2, 1, 40)
    assert {r["name"]: r["kind"] for r in u["tool_callers"]} == {"claude": "app", "kitscout-free-test": "bot"}


# ── one counter per number (2026-12-12) ─────────────────────────────────────
# In production mcp_init:* began 7 Dec and mcp_method:* only with the 10 Dec
# deploy, so the page said "7 connections ... 1,252 of the connections came
# from bots". Every connection figure now comes from mcp_init:*, and a figure
# whose counter began inside the window says from when.

def test_agent_usage_counts_connections_from_one_counter_when_counters_began_on_different_days():
    from app.routers.admin import agent_usage
    u = agent_usage({
        "2026-12-08": {"mcp_init:glimind-probe": 200, "mcp_init:mcpbeat": 150, "agent:mcp:search:ok": 3},
        "2026-12-10": {"mcp_init:claude": 2, "mcp_init:mcpbeat": 20, "mcp_init:researchit-deploy-check": 1,
                       "mcp_method:initialize": 7, "mcp_method:tools/list": 4, "mcp_method:tools/call": 92,
                       "agent:mcp:search:ok": 61, "agent:mcp:search:busy": 4}})
    m = u["mcp"]
    assert m["connections"] == 373 == u["bots"]["connections"] + m["apps"] + m["ours"]
    assert (u["bots"]["connections"], m["apps"], m["ours"]) == (370, 2, 1)
    assert m["connections_from"] == "8 Dec" and (m["lists"], m["lists_from"]) == (4, "10 Dec")
    assert m["calls"] == 68


def test_visibility_page_never_says_more_bot_connections_than_connections(c, monkeypatch):
    import asyncio, re
    import aiosqlite
    from app import config
    monkeypatch.setattr(config, "PREVIEW_TOKEN", "owner-token")
    rows = [("-3 day", "mcp_init:glimind-probe", 200), ("-3 day", "mcp_init:mcpbeat", 150),
            ("-0 day", "mcp_init:claude", 2), ("-0 day", "mcp_init:mcpbeat", 20),
            ("-0 day", "mcp_method:initialize", 7), ("-0 day", "mcp_method:tools/list", 4)]

    async def seed():
        async with aiosqlite.connect(config.DB_PATH) as conn:
            for d, metric, n in rows:
                await conn.execute("INSERT INTO ops_daily (day, metric, n) VALUES (date('now', ?), ?, ?)", (d, metric, n))
            await conn.commit()
    asyncio.run(seed())
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c.get("/admin/visibility?preview=owner-token").text))
    m = re.search(r"MCP connections, 28 days \(counted from [^)]+\): ([\d,]+): ([\d,]+) from", text)
    assert m, text[text.find("MCP"):text.find("MCP") + 300]
    total, bots = (int(g.replace(",", "")) for g in m.groups())
    assert (total, bots) == (372, 370)
    assert "Tool lists: 4 (counted from" in text
