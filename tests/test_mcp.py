"""MCP server: key checked before MCP sees the request, and no tool takes a team argument."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

import app.mcp_server as mcp_server
from tests.conftest import RAW_KEYS


@pytest.fixture
def patched_runtime(monkeypatch, runtime):
    monkeypatch.setattr(mcp_server, "get_runtime", lambda: runtime)
    return runtime


async def _post(headers):
    transport = httpx.ASGITransport(app=mcp_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/mcp", json={}, headers=headers)


def test_mcp_request_without_key_is_401(patched_runtime):
    response = asyncio.run(_post({}))
    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}


def test_mcp_request_with_revoked_key_is_401(patched_runtime):
    response = asyncio.run(_post({"x-api-key": RAW_KEYS["revoked_key"]}))
    assert response.status_code == 401


def test_mcp_request_with_invalid_key_is_401(patched_runtime):
    response = asyncio.run(_post({"x-api-key": "made-up"}))
    assert response.status_code == 401


def test_no_mcp_tool_accepts_a_team_argument(patched_runtime):
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {tool.name for tool in tools}
    assert names == {"search_knowledge", "get_document_section", "list_sources"}
    for tool in tools:
        properties = tool.inputSchema.get("properties", {})
        assert "team" not in properties
        assert "ctx" not in properties  # request context is injected, not a caller argument


def test_tool_principal_comes_from_the_header(patched_runtime):
    request = SimpleNamespace(headers={"x-api-key": RAW_KEYS["finance_key"]})
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=request))
    principal = mcp_server._principal(ctx)
    assert principal.team == "finance"


def test_tool_without_header_is_refused(patched_runtime):
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))
    with pytest.raises(PermissionError):
        mcp_server._principal(ctx)
