"""Fast check of chosen questions with the current prompts and index. No servers needed.

Runs each question straight through the service (same agent, same access rules as the API) and
scores it with the rules from eval/run_eval.py. Use it while changing prompts or retrieval, then run
the full evaluation (scripts/test_all.py) before trusting the result.

Usage:
  python eval/quick_check.py 10,11,20,35
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth import Principal  # noqa: E402
from app.config import NOT_FOUND_MESSAGE, load_settings  # noqa: E402
from app.runtime import build_runtime  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)  # reuse facts_ok, citation_ok and the Q42 rule


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", help="comma-separated question IDs, e.g. 10,11,20,35")
    args = parser.parse_args()

    wanted = [int(i) for i in args.ids.split(",")]
    by_id = {q["id"]: q for q in json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]}
    runtime = build_runtime(load_settings())

    passed = 0
    for qid in wanted:
        q = by_id[qid]
        start = time.monotonic()
        body = runtime.service.ask(Principal("quick-check", q["key"]), q["question"])
        status = run_eval.judge(q, body)
        passed += status == "PASS"
        sections = [c["section"] for c in body.get("citations", [])]
        print(f"Q{qid:<2} {status:<6} {time.monotonic() - start:3.0f}s {body['answer'][:140]!r} {sections}", flush=True)
    print(f"{passed}/{len(wanted)} passed")
    return 0 if passed == len(wanted) else 1


if __name__ == "__main__":
    raise SystemExit(main())
