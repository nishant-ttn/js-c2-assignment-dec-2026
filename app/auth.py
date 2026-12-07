"""API key authentication. Keys are stored only as SHA-256 hashes."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.access import allowed_tags

MAX_KEY_CHARS = 256


@dataclass(frozen=True)
class Principal:
    key_id: str
    team: str


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class KeyStore:
    """Reads the hashed key file on every check, so revocations apply immediately."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def _entries(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        data = json.loads(self._path.read_text(encoding="utf-8"))
        return list(data.get("keys", []))

    def authenticate(self, raw_key: str | None) -> Principal | None:
        if not raw_key or len(raw_key) > MAX_KEY_CHARS:
            return None

        digest = hash_api_key(raw_key)
        match: dict[str, Any] | None = None
        # Compare against every entry so timing does not depend on which key matched.
        for entry in self._entries():
            stored = str(entry.get("sha256", ""))
            if hmac.compare_digest(stored, digest) and match is None:
                match = entry

        if match is None or match.get("revoked", False):
            return None
        team = str(match.get("team", ""))
        if allowed_tags(team) is None:
            return None
        return Principal(key_id=str(match.get("key_id", "")), team=team)
