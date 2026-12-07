"""Build the on-disk index: chunk metadata (JSON) and vectors (ChromaDB)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import chromadb

from app.config import Settings
from app.ingest.chunker import Chunk, build_chunks, latest_by_doc_id
from app.ingest.parser import load_documents
from app.llm import OllamaClient

EMBED_BATCH_SIZE = 32


def chunks_file(index_dir: Path, mode: str) -> Path:
    return index_dir / f"chunks_{mode}.json"


def collection_name(mode: str) -> str:
    return f"knowledge_{mode}"


def chroma_dir(index_dir: Path) -> Path:
    return index_dir / "chroma"


def build_index(settings: Settings, llm: OllamaClient) -> int:
    documents = load_documents(settings.docs_dir)
    latest = latest_by_doc_id(documents)

    chunks: list[Chunk] = []
    for doc in documents:
        chunks.extend(
            build_chunks(doc, settings.chunk_mode, is_latest=latest[doc.doc_id] is doc)
        )
    if not chunks:
        raise ValueError("documents produced no chunks")

    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        vectors.extend(llm.embed([c.embed_text for c in batch], kind="document"))

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    chunks_file(settings.index_dir, settings.chunk_mode).write_text(
        json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    client = chromadb.PersistentClient(path=str(chroma_dir(settings.index_dir)))
    name = collection_name(settings.chunk_mode)
    try:
        client.delete_collection(name)
    except Exception:  # noqa: BLE001 - collection may not exist yet
        pass
    # embedding_function=None: vectors come from Ollama, so Chroma never downloads a model.
    collection = client.create_collection(
        name=name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[
            {"doc_id": c.doc_id, "team": c.team, "is_latest": c.is_latest}
            for c in chunks
        ],
    )
    return len(chunks)
