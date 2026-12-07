"""MCP server exposing three read-only tools. The caller's team comes from the API key header.

Run with: uvicorn app.mcp_server:app --port 8001
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.auth import Principal
from app.runtime import Runtime, get_runtime

API_KEY_HEADER = "x-api-key"

mcp = FastMCP("secure-knowledge-assistant", stateless_http=True, json_response=True)


def _principal(ctx: Context) -> Principal:
    """Re-check the key on every tool call. The tool signatures never take a team."""
    request = ctx.request_context.request
    raw_key = request.headers.get(API_KEY_HEADER) if request is not None else None
    principal = get_runtime().keys.authenticate(raw_key)
    if principal is None:
        raise PermissionError("Unauthorized")
    return principal


@mcp.tool(name="search_knowledge")
def search_knowledge(query: str, ctx: Context, top_k: int = 5) -> dict[str, Any]:
    """Search the documents this API key may read. Returns cited snippets, or found=false."""
    return get_runtime().service.search_knowledge(_principal(ctx), query, top_k)


@mcp.tool(name="get_document_section")
def get_document_section(doc_id: str, section_id: str, ctx: Context) -> dict[str, Any]:
    """Fetch one section by document ID and section ID. Returns found=false if not visible."""
    return get_runtime().service.get_document_section(_principal(ctx), doc_id, section_id)


@mcp.tool(name="list_sources")
def list_sources(ctx: Context) -> dict[str, Any]:
    """List the latest version of each document this API key may read."""
    return get_runtime().service.list_sources(_principal(ctx))


class ApiKeyMiddleware:
    """Rejects every HTTP request without a valid key before it reaches MCP."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_key = None
        for name, value in scope.get("headers", []):
            if name.decode("latin-1").lower() == API_KEY_HEADER:
                raw_key = value.decode("latin-1")
                break

        runtime: Runtime = get_runtime()
        if runtime.keys.authenticate(raw_key) is None:
            runtime.audit.record(tool="mcp", outcome="unauthorized")
            response = JSONResponse({"detail": "Unauthorized"}, status_code=401)
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


app: ASGIApp = ApiKeyMiddleware(mcp.streamable_http_app())
