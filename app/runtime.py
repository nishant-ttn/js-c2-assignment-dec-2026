"""Builds the shared runtime objects once per process."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from app.audit import AuditLog
from app.auth import KeyStore
from app.config import Settings, load_settings
from app.llm import OllamaClient
from app.retrieval.search import Retriever
from app.service import KnowledgeService


@dataclass
class Runtime:
    settings: Settings
    llm: OllamaClient
    keys: KeyStore
    audit: AuditLog
    service: KnowledgeService


def build_runtime(settings: Settings, llm: OllamaClient | None = None) -> Runtime:
    llm = llm if llm is not None else OllamaClient(settings)
    audit = AuditLog(settings.audit_log)
    retriever = Retriever(settings, llm)
    return Runtime(
        settings=settings,
        llm=llm,
        keys=KeyStore(settings.keys_file),
        audit=audit,
        service=KnowledgeService(settings, llm, retriever, audit),
    )


@lru_cache(maxsize=1)
def get_runtime() -> Runtime:
    return build_runtime(load_settings())
