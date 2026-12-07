"""Shared fixtures. Tests use synthetic documents in tests/fixtures/docs and a fake LLM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.auth import hash_api_key
from app.config import ROOT, Settings
from app.ingest.indexer import build_index
from app.runtime import Runtime, build_runtime
from tests.fakes import FakeLLM

FIXTURE_DOCS = ROOT / "tests" / "fixtures" / "docs"
RAW_KEYS = {
    "hr_key": "test-hr-key-0123456789abcdef",
    "finance_key": "test-finance-key-0123456789abc",
    "general_key": "test-general-key-0123456789ab",
    "revoked_key": "test-revoked-key-0123456789ab",
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_host="http://localhost:11434",
        chat_model="llama3.1:8b",
        embed_model="nomic-embed-text",
        chunk_mode="subsection",
        docs_dir=FIXTURE_DOCS,
        index_dir=tmp_path / "index",
        keys_file=tmp_path / "keys.json",
        audit_log=tmp_path / "logs" / "audit.jsonl",
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def keys_file(settings: Settings) -> Path:
    entries = [
        {"key_id": "hr", "team": "hr", "sha256": hash_api_key(RAW_KEYS["hr_key"]), "revoked": False},
        {"key_id": "finance", "team": "finance", "sha256": hash_api_key(RAW_KEYS["finance_key"]), "revoked": False},
        {"key_id": "general", "team": "general", "sha256": hash_api_key(RAW_KEYS["general_key"]), "revoked": False},
        {"key_id": "revoked", "team": "general", "sha256": hash_api_key(RAW_KEYS["revoked_key"]), "revoked": True},
    ]
    settings.keys_file.write_text(json.dumps({"keys": entries}), encoding="utf-8")
    return settings.keys_file


@pytest.fixture
def runtime(settings: Settings, llm: FakeLLM, keys_file: Path) -> Runtime:
    build_index(settings, llm)
    return build_runtime(settings, llm=llm)


@pytest.fixture
def audit_path(settings: Settings) -> Path:
    return settings.audit_log

