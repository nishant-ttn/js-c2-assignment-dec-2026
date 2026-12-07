"""API key checks, access rules, and audit log content."""

import json
from pathlib import Path

from app.access import allowed_tags
from app.audit import AuditLog, redact_query
from app.auth import KeyStore, hash_api_key
from tests.conftest import RAW_KEYS


def test_team_access_rules():
    assert allowed_tags("hr") == frozenset({"hr", "all"})
    assert allowed_tags("finance") == frozenset({"finance", "all"})
    assert allowed_tags("general") == frozenset({"all"})
    assert allowed_tags("legal") is None


def test_valid_key_returns_principal(keys_file: Path):
    principal = KeyStore(keys_file).authenticate(RAW_KEYS["finance_key"])
    assert principal is not None
    assert principal.team == "finance"
    assert principal.key_id == "finance"


def test_missing_invalid_and_revoked_keys_all_return_none(keys_file: Path):
    store = KeyStore(keys_file)
    assert store.authenticate(None) is None
    assert store.authenticate("") is None
    assert store.authenticate("not-a-real-key") is None
    assert store.authenticate(RAW_KEYS["revoked_key"]) is None


def test_missing_key_file_means_no_access(tmp_path: Path):
    assert KeyStore(tmp_path / "nope.json").authenticate(RAW_KEYS["hr_key"]) is None


def test_overlong_key_is_rejected_without_hashing_cost(keys_file: Path):
    assert KeyStore(keys_file).authenticate("x" * 10_000) is None


def test_key_file_stores_hashes_only(keys_file: Path):
    text = keys_file.read_text(encoding="utf-8")
    for raw in RAW_KEYS.values():
        assert raw not in text
    assert hash_api_key(RAW_KEYS["hr_key"]) in text


def test_audit_never_contains_raw_keys_or_document_text(tmp_path: Path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record(tool="ask", outcome="ok", team="hr", key_id="hr", query="what is leave?", result_count=1)
    log.record(tool="ask", outcome="not_found", team="finance", key_id="finance", query="salary")
    content = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert RAW_KEYS["hr_key"] not in content
    assert "90,000" not in content
    entries = [json.loads(line) for line in content.splitlines()]
    assert {"ts", "tool", "team", "key_id", "query", "outcome", "result_count"} <= set(entries[0])


def test_long_token_like_strings_are_masked_in_queries():
    token = "sk-" + "A" * 40
    assert token not in redact_query(f"use {token} please")
    assert "[redacted]" in redact_query(f"use {token} please")


def test_queries_are_truncated_in_the_log():
    assert len(redact_query("word " * 200) or "") <= 300
