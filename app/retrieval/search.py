"""Hybrid retrieval: team-filtered vectors + BM25, fused, then reranked.

Access control is applied inside the vector query (`where`) and again on the
BM25 candidate set. Restricted chunks never reach the LLM.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from app.agent.prompts import RERANK_SYSTEM
from app.config import Settings
from app.ingest.chunker import Chunk
from app.ingest.indexer import chroma_dir, chunks_file, collection_name
from app.llm import LLMError, OllamaClient

RRF_K = 60
RERANK_EXCERPT_CHARS = 700
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it me my of on or our "
    "the to we what when where which who why will with you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


class IndexNotReady(RuntimeError):
    """The index has not been built yet."""


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


RECAP_CHAPTERS = ("frequently asked questions", "appendices")
STEM_LENGTH = 6


def is_recap(chunk: Chunk) -> bool:
    """FAQ and appendix chunks only repeat what the policy sections say."""
    citation = chunk.citation.lower()
    return any(name in citation for name in RECAP_CHAPTERS)


def _stem(token: str) -> str:
    # Cheap stemming without a dependency: long words keep their first 6 letters, so
    # "approve"/"approval" and "classified"/"classification" match. Numbers are untouched.
    return token[:STEM_LENGTH] if token.isalpha() else token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def bm25_scores(query: str, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    terms = set(tokenize(query))
    if not terms or not chunks:
        return {}

    docs = {c.chunk_id: tokenize(c.embed_text) for c in chunks}
    avg_len = sum(len(tokens) for tokens in docs.values()) / len(docs) or 1.0
    n_docs = len(docs)

    doc_freq = {term: 0 for term in terms}
    for tokens in docs.values():
        for term in terms & set(tokens):
            doc_freq[term] += 1

    scores: dict[str, float] = {}
    for chunk_id, tokens in docs.items():
        score = 0.0
        length_norm = k1 * (1 - b + b * len(tokens) / avg_len)
        for term in terms:
            tf = tokens.count(term)
            if tf == 0:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + length_norm)
        if score > 0:
            scores[chunk_id] = score
    return scores


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda cid: fused[cid], reverse=True)


def _parse_ranking(data: dict[str, Any], labels: list[str]) -> list[str]:
    raw = data.get("ranking", [])
    if not isinstance(raw, list):
        return []
    valid = set(labels)
    ordered: list[str] = []
    for item in raw:
        text = str(item).strip().upper()
        if text.isdigit():
            text = f"C{text}"
        if text in valid and text not in ordered:
            ordered.append(text)
    return ordered


def rerank(llm: OllamaClient, query: str, hits: list[Hit], keep: int) -> list[Hit]:
    """One listwise call: the model orders the candidates. Falls back to fused order."""
    if len(hits) <= 1:
        return hits[:keep]

    labels = [f"C{i}" for i in range(1, len(hits) + 1)]
    listing = "\n\n".join(
        f"[{label}] {hit.chunk.citation}\n{hit.chunk.text[:RERANK_EXCERPT_CHARS]}"
        for label, hit in zip(labels, hits, strict=True)
    )
    user = f"Question: {query}\n\nCandidates:\n{listing}"
    try:
        ordered_labels = _parse_ranking(llm.chat_json(RERANK_SYSTEM, user), labels)
    except LLMError:
        ordered_labels = []

    by_label = dict(zip(labels, hits, strict=True))
    ordered = [by_label[label] for label in ordered_labels]
    ordered += [hit for label, hit in by_label.items() if label not in ordered_labels]
    return ordered[:keep]


class Retriever:
    def __init__(self, settings: Settings, llm: OllamaClient) -> None:
        self._settings = settings
        self._llm = llm
        self._chunks: list[Chunk] | None = None
        self._collection: Any = None

    @property
    def chunks(self) -> list[Chunk]:
        """All indexed chunks, including superseded versions. Callers must filter."""
        if self._chunks is None:
            path: Path = chunks_file(self._settings.index_dir, self._settings.chunk_mode)
            if not path.exists():
                raise IndexNotReady(f"index not built: {path} is missing")
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._chunks = [Chunk(**item) for item in raw]
        return self._chunks

    def visible(self, allowed: frozenset[str]) -> list[Chunk]:
        """Chunks a team may search: allowed team tag and latest version only."""
        return [c for c in self.chunks if c.is_latest and c.team in allowed]

    def _get_collection(self) -> Any:
        if self._collection is None:
            client = chromadb.PersistentClient(
                path=str(chroma_dir(self._settings.index_dir))
            )
            try:
                self._collection = client.get_collection(
                    name=collection_name(self._settings.chunk_mode),
                    embedding_function=None,
                )
            except Exception as exc:  # noqa: BLE001 - surface as not-ready
                raise IndexNotReady("vector index is missing; run the ingest step") from exc
        return self._collection

    def search(self, allowed: frozenset[str], query: str) -> list[Hit]:
        visible = self.visible(allowed)
        if not visible or not query.strip():
            return []
        by_id = {c.chunk_id: c for c in visible}
        k = self._settings.candidate_k

        query_vector = self._llm.embed([query], kind="query")[0]
        where = {
            "$and": [
                {"team": {"$in": sorted(allowed)}},
                {"is_latest": True},
            ]
        }
        result = self._get_collection().query(
            query_embeddings=[query_vector],
            n_results=min(k, len(visible)),
            where=where,
        )
        vector_ids = [cid for cid in result["ids"][0] if cid in by_id]
        similarity = {
            cid: 1.0 - dist
            for cid, dist in zip(result["ids"][0], result["distances"][0], strict=True)
            if cid in by_id
        }

        keyword = bm25_scores(query, visible)
        keyword_ids = sorted(keyword, key=lambda cid: keyword[cid], reverse=True)[:k]

        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
        # Relevance gate: a result must share a content word with the query. Cosine
        # similarity is not used as a gate because nomic-embed-text scores unrelated text
        # at 0.5-0.8 (measured), the same range as relevant text. Vectors only rank.
        kept = [cid for cid in fused if cid in keyword]

        hits = [Hit(chunk=by_id[cid], score=similarity.get(cid, 0.0)) for cid in kept]
        return rerank(self._llm, query, hits[: self._settings.rerank_k], self._settings.final_k)
