"""
The MCP server at /mcp (app/mcp_server.py; doc 06, 2026-12-05). Raw JSON-RPC
through TestClient, which runs the app's lifespan: the SDK's task group must
start there, or every request fails. No network.
"""
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app import agent_api, groq_svc, hybrid_search_svc, search_cache, turso_svc
from app.main import app
from app import mcp_server

H = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
     "User-Agent": "Claude-User"}
LEGACY = {**H, "MCP-Protocol-Version": "2025-11-25"}


@pytest.fixture
def c(monkeypatch):
    agent_api.reset()
    search_cache.clear()
    meta = {"1706.03762": {"arxiv_id": "1706.03762", "title": "Attention Is All You Need",
                           "abstract": "The dominant sequence transduction models.", "authors": "[]",
                           "category": "cs.CL", "published": "2017-06-12"}}

    async def fetch(ids):
        return {i: meta[i] for i in ids if i in meta}
    monkeypatch.setattr(turso_svc, "fetch_metadata_batch", fetch)
    monkeypatch.setattr(hybrid_search_svc, "search",
                        AsyncMock(return_value=(["1706.03762"], {"retrieval_mode": "hybrid", "ce_top": 0.9})))
    monkeypatch.setattr(groq_svc, "rewrite", AsyncMock(side_effect=AssertionError("no Groq")))
    with TestClient(app) as client:
        yield client
    agent_api.reset()


def rpc(c, method, params=None, id=1, headers=LEGACY, path="/mcp"):
    body = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        body["params"] = params
    return c.post(path, headers=headers, json=body, follow_redirects=False)


def test_the_legacy_handshake_answers_in_plain_json_without_a_session(c):
    r = rpc(c, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                              "clientInfo": {"name": "claude-ai", "version": "1"}}, headers=H)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    assert "mcp-session-id" not in r.headers
    assert "arXiv" in r.json()["result"]["instructions"]


def test_six_read_only_tools_each_with_a_title(c):
    tools = rpc(c, "tools/list").json()["result"]["tools"]
    assert [t["name"] for t in tools] == ["search", "fetch", "similar_papers", "topic_trends",
                                          "hn_lasting", "reading_list"]
    for t in tools:
        assert t["title"] and t["annotations"]["readOnlyHint"] is True
        assert t["annotations"]["destructiveHint"] is False and "outputSchema" in t
        assert "Example:" in t["description"]


def test_a_call_returns_the_same_json_as_data_and_as_text(c):
    r = rpc(c, "tools/call", {"name": "search", "arguments": {"query": "attention", "limit": 3}}).json()
    res = r["result"]
    assert res.get("isError") is not True
    assert res["structuredContent"]["results"][0]["id"] == "1706.03762"
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]     # Cursor reads only text


def test_a_mistake_comes_back_as_a_readable_tool_error(c):
    res = rpc(c, "tools/call", {"name": "fetch", "arguments": {"id": "not an id"}}).json()["result"]
    assert res["isError"] is True and "Pass an id like 1706.03762" in res["content"][0]["text"]


def test_wrong_host_is_refused_and_no_path_redirects(c):
    assert rpc(c, "tools/list", headers={**LEGACY, "Host": "evil.example"}).status_code == 421
    slash = rpc(c, "tools/list", path="/mcp/")
    assert slash.status_code == 200 and "location" not in slash.headers


def test_hosts_include_the_public_address_and_the_space():
    hosts = mcp_server.allowed_hosts()
    assert "siddhm11-researchit.hf.space" in hosts and "siddhm11-researchit.hf.space:*" in hosts
    assert "https://siddhm11-researchit.hf.space" in mcp_server.allowed_origins()


def test_mcp_calls_share_the_agent_budget(c, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(agent_api, "BROKER_SEARCH_PER_MIN", 1)
    first = rpc(c, "tools/call", {"name": "search", "arguments": {"query": "attention"}}).json()["result"]
    second = rpc(c, "tools/call", {"name": "search", "arguments": {"query": "transformers"}}).json()["result"]
    assert first.get("isError") is not True
    assert second["isError"] is True and "at most 1 a minute" in second["content"][0]["text"]


def test_the_off_switch_turns_tools_into_an_explanation(c, monkeypatch):
    monkeypatch.setenv("AGENT_API", "off")
    res = rpc(c, "tools/call", {"name": "fetch", "arguments": {"id": "1706.03762"}}).json()["result"]
    assert res["isError"] is True and "switched off" in res["content"][0]["text"]
