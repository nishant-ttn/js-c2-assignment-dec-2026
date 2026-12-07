"""FastAPI service: POST /ask for company apps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.auth import Principal
from app.retrieval.search import IndexNotReady
from app.runtime import Runtime, get_runtime

API_KEY_HEADER = "X-API-Key"

UI_FILE = Path(__file__).parent / "ui" / "index.html"
# The page may only talk to its own origin. It renders answers with textContent, never as HTML.
UI_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}

app = FastAPI(title="Secure Knowledge Assistant", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Citation(BaseModel):
    doc_id: str
    title: str
    section: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    found: bool


def require_principal(
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    runtime: Runtime = Depends(get_runtime),
) -> Principal:
    """Runs before body validation. Missing, invalid and revoked keys all get the same 401."""
    principal = runtime.keys.authenticate(x_api_key)
    if principal is None:
        runtime.audit.record(tool="ask", outcome="unauthorized")
        raise HTTPException(status_code=401, detail="Unauthorized")
    return principal


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """Static page; it holds no data. Every answer still goes through POST /ask with a key."""
    return FileResponse(UI_FILE, media_type="text/html", headers=UI_HEADERS)


@app.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    principal: Principal = Depends(require_principal),
    runtime: Runtime = Depends(get_runtime),
) -> dict[str, Any]:
    try:
        return runtime.service.ask(principal, body.question)
    except IndexNotReady as exc:
        raise HTTPException(status_code=503, detail="Knowledge index is not built") from exc


@app.get("/health")
def health(runtime: Runtime = Depends(get_runtime)) -> dict[str, Any]:
    ollama = runtime.llm.status()
    index_ready = runtime.settings.index_dir.exists()
    ready = bool(ollama["reachable"] and ollama["chat_model"] and ollama["embed_model"] and index_ready)
    return {
        "status": "ok" if ready else "degraded",
        "ollama": ollama,
        "index_ready": index_ready,
    }
