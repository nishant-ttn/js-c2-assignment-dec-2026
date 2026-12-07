"""Append-only JSONL audit log.

Records time, team, tool, query and outcome. Never records raw API keys,
headers, or retrieved document text.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

MAX_LOGGED_QUERY_CHARS = 300
# Long opaque tokens are treated as possible secrets and masked.
_TOKEN_LIKE = re.compile(r"[A-Za-z0-9_\-]{24,}")


def redact_query(query: str | None) -> str | None:
    if query is None:
        return None
    trimmed = query[:MAX_LOGGED_QUERY_CHARS]
    return _TOKEN_LIKE.sub("[redacted]", trimmed)


class AuditLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def record(
        self,
        *,
        tool: str,
        outcome: str,
        team: str | None = None,
        key_id: str | None = None,
        query: str | None = None,
        result_count: int = 0,
    ) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": tool,
            "team": team,
            "key_id": key_id,
            "query": redact_query(query),
            "outcome": outcome,
            "result_count": result_count,
        }
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
