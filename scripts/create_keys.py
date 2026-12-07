"""Create the demo API keys. Only SHA-256 hashes are written to disk.

Raw keys are printed once. Store them somewhere safe; they cannot be recovered.

Usage:
  python scripts/create_keys.py            # refuses to overwrite an existing key file
  python scripts/create_keys.py --force    # replaces the key file
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth import hash_api_key  # noqa: E402
from app.config import load_settings  # noqa: E402

DEMO_KEYS = [
    ("hr_key", "hr", False),
    ("finance_key", "finance", False),
    ("general_key", "general", False),
    ("revoked_key", "general", True),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    keys_file: Path = load_settings().keys_file
    if keys_file.exists() and not args.force:
        print(f"{keys_file} already exists. Use --force to replace it.", file=sys.stderr)
        return 1

    entries = []
    printed = []
    for key_id, team, revoked in DEMO_KEYS:
        raw = secrets.token_urlsafe(32)
        entries.append(
            {"key_id": key_id, "team": team, "sha256": hash_api_key(raw), "revoked": revoked}
        )
        printed.append((key_id, team, revoked, raw))

    keys_file.parent.mkdir(parents=True, exist_ok=True)
    keys_file.write_text(json.dumps({"keys": entries}, indent=2), encoding="utf-8")

    print(f"Wrote hashed keys to {keys_file}. Raw keys are shown once:")
    for key_id, team, revoked, raw in printed:
        suffix = " (revoked)" if revoked else ""
        print(f"  {key_id:<13} team={team:<8}{suffix}  {raw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
