"""Runtime settings.

All model calls go to the local Ollama server. Cloud model tags and non-local
hosts are rejected at startup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]

NOT_FOUND_MESSAGE = (
    "I don't know. The documents available to you do not contain an answer to this question."
)

LOCAL_OLLAMA_HOSTS = frozenset({"localhost", "127.0.0.1", "host.docker.internal"})
BANNED_MODEL_MARKERS = (":cloud", "-cloud")
CHUNK_MODES = frozenset({"subsection", "chapter"})


class ConfigError(ValueError):
    """Raised when settings violate the local-only or access rules."""


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    chat_model: str
    embed_model: str
    chunk_mode: str
    docs_dir: Path
    index_dir: Path
    keys_file: Path
    audit_log: Path
    candidate_k: int = 20
    rerank_k: int = 10
    final_k: int = 5
    max_question_chars: int = 1000


def validate_model_name(name: str) -> str:
    if not name:
        raise ConfigError("model name cannot be empty")
    lowered = name.lower()
    if any(marker in lowered for marker in BANNED_MODEL_MARKERS):
        raise ConfigError(f"cloud-hosted model tags are not allowed: {name!r}")
    return name


def validate_ollama_host(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_OLLAMA_HOSTS:
        raise ConfigError(
            f"OLLAMA_HOST must point to a local Ollama server, got {url!r}"
        )
    return url.rstrip("/")


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_settings(environ: dict[str, str] | None = None) -> Settings:
    env = os.environ if environ is None else environ

    chunk_mode = env.get("CHUNK_MODE", "subsection").strip()
    if chunk_mode not in CHUNK_MODES:
        raise ConfigError(f"CHUNK_MODE must be one of {sorted(CHUNK_MODES)}")

    return Settings(
        ollama_host=validate_ollama_host(
            env.get("OLLAMA_HOST", "http://localhost:11434").strip()
        ),
        chat_model=validate_model_name(env.get("CHAT_MODEL", "llama3.1:8b").strip()),
        embed_model=validate_model_name(
            env.get("EMBED_MODEL", "nomic-embed-text").strip()
        ),
        chunk_mode=chunk_mode,
        docs_dir=_path(env.get("DOCS_DIR", "data/docs")),
        index_dir=_path(env.get("INDEX_DIR", "data/index")),
        keys_file=_path(env.get("KEYS_FILE", "data/keys.json")),
        audit_log=_path(env.get("AUDIT_LOG", "data/logs/audit.jsonl")),
    )
