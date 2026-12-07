"""Thin client for the local Ollama server. The only module that calls a model."""

from __future__ import annotations

import json
from typing import Any, Literal

import httpx

from app.config import Settings

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
REQUEST_SEED = 42


class LLMError(RuntimeError):
    """A model call failed or returned unusable output."""


def _has_model(installed: list[str], model: str) -> bool:
    if model in installed:
        return True
    return ":" not in model and f"{model}:latest" in installed


class OllamaClient:
    def __init__(self, settings: Settings, timeout: float = 120.0) -> None:
        self._http = httpx.Client(base_url=settings.ollama_host, timeout=timeout)
        self.chat_model = settings.chat_model
        self.embed_model = settings.embed_model

    def embed(
        self, texts: list[str], kind: Literal["document", "query"]
    ) -> list[list[float]]:
        if not texts:
            return []
        prefix = DOCUMENT_PREFIX if kind == "document" else QUERY_PREFIX
        data = self._post(
            "/api/embed",
            {"model": self.embed_model, "input": [prefix + text for text in texts]},
        )
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise LLMError("embedding response had an unexpected shape")
        return vectors

    def chat_text(self, system: str, user: str) -> str:
        data = self._chat(system, user, json_mode=False)
        return str(data.get("message", {}).get("content", "")).strip()

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        data = self._chat(system, user, json_mode=True)
        content = str(data.get("message", {}).get("content", ""))
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError("model returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise LLMError("model returned JSON that is not an object")
        return parsed

    def status(self) -> dict[str, Any]:
        """Report whether Ollama is reachable and the configured models are installed."""
        try:
            response = self._http.get("/api/tags")
            response.raise_for_status()
            installed = [m.get("name", "") for m in response.json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return {"reachable": False, "chat_model": False, "embed_model": False}
        return {
            "reachable": True,
            "chat_model": _has_model(installed, self.chat_model),
            "embed_model": _has_model(installed, self.embed_model),
        }

    def _chat(self, system: str, user: str, json_mode: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0, "seed": REQUEST_SEED},
        }
        if json_mode:
            payload["format"] = "json"
        return self._post("/api/chat", payload)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(path, json=payload)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"Ollama request to {path} failed") from exc
        if not isinstance(data, dict):
            raise LLMError(f"Ollama response from {path} was not an object")
        return data
