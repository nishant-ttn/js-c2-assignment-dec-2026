"""Core service layer. Every entry point (API, MCP tools, agent) goes through here.

The caller's team comes only from the authenticated Principal. No method accepts
a team argument.
"""

from __future__ import annotations

from typing import Any

from app.access import allowed_tags
from app.agent.graph import run_agent
from app.audit import AuditLog
from app.auth import Principal
from app.config import NOT_FOUND_MESSAGE, Settings
from app.llm import OllamaClient
from app.retrieval.search import Hit, Retriever

SNIPPET_CHARS = 300


def _not_found() -> dict[str, Any]:
    # One shape and one message for missing, restricted and irrelevant results.
    return {"found": False, "message": NOT_FOUND_MESSAGE}


class KnowledgeService:
    def __init__(
        self,
        settings: Settings,
        llm: OllamaClient,
        retriever: Retriever,
        audit: AuditLog,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._retriever = retriever
        self._audit = audit

    def _allowed(self, principal: Principal) -> frozenset[str]:
        allowed = allowed_tags(principal.team)
        if allowed is None:
            raise PermissionError("unknown team")
        return allowed

    def retrieve(self, principal: Principal, query: str) -> list[Hit]:
        return self._retriever.search(self._allowed(principal), query)

    def search_knowledge(self, principal: Principal, query: str, top_k: int = 5) -> dict[str, Any]:
        self._check_question(query)
        limit = max(1, min(top_k, self._settings.final_k))
        hits = self.retrieve(principal, query)[:limit]
        if not hits:
            self._audit.record(
                tool="search_knowledge", outcome="not_found", team=principal.team,
                key_id=principal.key_id, query=query,
            )
            return _not_found()

        results = [
            {
                "doc_id": hit.chunk.doc_id,
                "title": hit.chunk.title,
                "section": hit.chunk.section_title,
                "citation": hit.chunk.citation,
                "snippet": hit.chunk.text[:SNIPPET_CHARS],
                "score": round(hit.score, 4),
            }
            for hit in hits
        ]
        self._audit.record(
            tool="search_knowledge", outcome="ok", team=principal.team,
            key_id=principal.key_id, query=query, result_count=len(results),
        )
        return {"found": True, "results": results}

    def get_document_section(
        self, principal: Principal, doc_id: str, section_id: str
    ) -> dict[str, Any]:
        allowed = self._allowed(principal)
        # Always scan the same filtered list, so a restricted ID and a missing ID
        # take the same path and cost about the same time.
        matches = [
            c
            for c in self._retriever.chunks
            if c.is_latest and c.team in allowed and c.doc_id == doc_id and c.section_id == section_id
        ]
        if not matches:
            self._audit.record(
                tool="get_document_section", outcome="not_found", team=principal.team,
                key_id=principal.key_id, query=f"doc_id={doc_id} section_id={section_id}",
            )
            return _not_found()

        chunk = matches[0]
        self._audit.record(
            tool="get_document_section", outcome="ok", team=principal.team,
            key_id=principal.key_id, query=f"doc_id={doc_id} section_id={section_id}",
            result_count=1,
        )
        return {
            "found": True,
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "section": chunk.section_title,
            "citation": chunk.citation,
            "text": chunk.text,
        }

    def list_sources(self, principal: Principal) -> dict[str, Any]:
        allowed = self._allowed(principal)
        sources = [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "team": c.team,
                "date": c.date,
                "version": c.version,
            }
            for c in self._retriever.chunks
            if c.is_latest and c.team in allowed
        ]
        unique: dict[str, dict[str, str]] = {}
        for source in sources:
            unique.setdefault(source["doc_id"], source)
        result = sorted(unique.values(), key=lambda s: s["title"])
        self._audit.record(
            tool="list_sources", outcome="ok", team=principal.team,
            key_id=principal.key_id, result_count=len(result),
        )
        return {"sources": result}

    def ask(self, principal: Principal, question: str) -> dict[str, Any]:
        self._check_question(question)
        try:
            result = run_agent(
                self._llm,
                lambda query: self.retrieve(principal, query),
                question,
            )
        except Exception:
            self._audit.record(
                tool="ask", outcome="error", team=principal.team,
                key_id=principal.key_id, query=question,
            )
            raise

        self._audit.record(
            tool="ask", outcome="ok" if result["found"] else "not_found",
            team=principal.team, key_id=principal.key_id, query=question,
            result_count=len(result["citations"]),
        )
        return result

    def _check_question(self, text: str) -> None:
        if not text or not text.strip():
            raise ValueError("query cannot be empty")
        if len(text) > self._settings.max_question_chars:
            raise ValueError("query is too long")
