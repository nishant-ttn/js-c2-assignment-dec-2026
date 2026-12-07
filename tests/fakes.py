"""Deterministic stand-in for the Ollama client. Used only by tests.

Embeddings are hashed bags of words, so retrieval behaves predictably without a model.
Every prompt is recorded so tests can prove restricted text never reached the model.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from app.agent.prompts import ANSWER_SYSTEM, GRADE_SYSTEM, RERANK_SYSTEM, ROUTE_SYSTEM
from app.retrieval.search import tokenize

DIMS = 128


def _vector(text: str) -> list[float]:
    vec = [0.0] * DIMS
    for token in tokenize(text):
        bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIMS
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.answer_citations: list[str] | None = None  # override for citation tests
        self.grade_relevant: bool | None = None  # override for rewrite tests
        self.rewrite_calls = 0

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        return [_vector(t) for t in texts]

    def status(self) -> dict[str, Any]:
        return {"reachable": True, "chat_model": True, "embed_model": True}

    def chat_text(self, system: str, user: str) -> str:
        self.prompts.append(user)
        self.rewrite_calls += 1
        return user

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        self.prompts.append(user)
        if system == ROUTE_SYSTEM:
            return {"answerable": True}
        if system == GRADE_SYSTEM:
            if self.grade_relevant is not None:
                return {"relevant": self.grade_relevant}
            return {"relevant": _question_overlaps_excerpts(user)}
        if system == RERANK_SYSTEM:
            return {"ranking": []}
        if system == ANSWER_SYSTEM:
            if "<excerpt" not in user:
                return {"answerable": False, "answer": "", "citations": []}
            citations = self.answer_citations or ["S1"]
            return {"answerable": True, "answer": "Answer from the excerpts.", "citations": citations}
        raise AssertionError("unexpected system prompt")

    def sent_text(self) -> str:
        return "\n".join(self.prompts)


def _question_overlaps_excerpts(user: str) -> bool:
    question, _, excerpts = user.partition("\n\n<excerpt")
    question_terms = set(tokenize(question.replace("Question:", "")))
    return bool(question_terms & set(tokenize(excerpts)))
