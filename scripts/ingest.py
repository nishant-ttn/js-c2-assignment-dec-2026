"""Build the search index from data/docs. Requires the local Ollama embedding model.

Usage:
  python scripts/ingest.py                 # build with CHUNK_MODE from settings
  python scripts/ingest.py --if-missing    # skip when the index already exists
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.ingest.indexer import build_index, chunks_file  # noqa: E402
from app.llm import OllamaClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--if-missing", action="store_true", help="skip if the index exists")
    args = parser.parse_args()

    settings = load_settings()
    if args.if_missing and chunks_file(settings.index_dir, settings.chunk_mode).exists():
        print("Index already exists; skipping. Delete it to rebuild.")
        return 0

    llm = OllamaClient(settings)
    status = llm.status()
    if not (status["reachable"] and status["embed_model"]):
        print(
            f"Ollama is not reachable at {settings.ollama_host} or {settings.embed_model} "
            "is not pulled. Run: ollama pull " + settings.embed_model,
            file=sys.stderr,
        )
        return 1

    count = build_index(settings, llm)
    print(f"Indexed {count} chunks (mode={settings.chunk_mode}) into {settings.index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
