"""Run every test case in one command.

Steps:
  1. Unit tests (pytest, fake models, no Ollama needed).
  2. Preflight: Ollama and both models are reachable, and the index exists (built if missing).
  3. Start the API and MCP servers locally on free ports with throwaway keys.
     Your data/keys.json is not touched, and the keys are never printed.
  4. Evaluation: all 44 questions, attacks A1 to A6 and the Part F checks (eval/run_eval.py).
  5. Stop the servers, delete the throwaway keys, print what failed.

Exit code is 0 only if everything passed.

Usage:
  python scripts/test_all.py
  python scripts/test_all.py --skip-unit              # evaluation only
  python scripts/test_all.py --skip-eval              # unit tests only
  python scripts/test_all.py --only-part B            # one part of the questions
  python scripts/test_all.py --allow-fail A1,A3       # known failures that should not fail the run
  python scripts/test_all.py --ids 7,20,35            # only these questions (fast re-check)

Progress is printed after every question and saved. Press Ctrl+C to pause (the servers are
stopped and the throwaway keys deleted), then run the same command with --resume to continue.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth import hash_api_key  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.ingest.indexer import chunks_file  # noqa: E402
from app.llm import OllamaClient  # noqa: E402

TEST_KEYS = [
    ("hr_key", "hr", False, "HR_KEY"),
    ("finance_key", "finance", False, "FINANCE_KEY"),
    ("general_key", "general", False, "GENERAL_KEY"),
    ("revoked_key", "general", True, "REVOKED_KEY"),
]
STARTUP_TIMEOUT_SECONDS = 90
CHECKPOINT = ROOT / "eval" / "results" / "test-all-checkpoint.json"
PAUSED = 130  # exit code of run_eval.py after Ctrl+C


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_unit_tests() -> bool:
    print("== 1. Unit tests ==", flush=True)
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT).returncode == 0


def preflight(settings) -> bool:
    print("== 2. Preflight ==", flush=True)
    status = OllamaClient(settings).status()
    if not (status["reachable"] and status["chat_model"] and status["embed_model"]):
        print(
            f"Ollama is not ready at {settings.ollama_host} (reachable={status['reachable']}, "
            f"{settings.chat_model}={status['chat_model']}, {settings.embed_model}={status['embed_model']}).\n"
            f"Start Ollama and run: ollama pull {settings.chat_model} && ollama pull {settings.embed_model}",
            file=sys.stderr,
        )
        return False
    if not chunks_file(settings.index_dir, settings.chunk_mode).exists():
        print("Index missing; building it from the documents...", flush=True)
        if subprocess.run([sys.executable, "scripts/ingest.py"], cwd=ROOT).returncode != 0:
            return False
    print("Ollama and the index are ready.")
    return True


def start_server(module: str, port: int, env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log = log_path.open("wb")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", module, "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def wait_until_ready(api_port: int, mcp_port: int, processes: list[subprocess.Popen]) -> bool:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    api_ready = mcp_ready = False
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            return False
        try:
            api_ready = api_ready or httpx.get(f"http://127.0.0.1:{api_port}/health", timeout=2).status_code == 200
        except httpx.HTTPError:
            pass
        if not mcp_ready:
            with socket.socket() as sock:
                sock.settimeout(1)
                mcp_ready = sock.connect_ex(("127.0.0.1", mcp_port)) == 0
        if api_ready and mcp_ready:
            return True
        time.sleep(0.5)
    return False


def stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def run_evaluation(only_part: str | None, ids: str | None, resume: bool, allow_fail: set[str]) -> bool:
    print("== 3. Start servers with throwaway keys ==", flush=True)
    with tempfile.TemporaryDirectory(prefix="ska-test-") as tmp:
        tmp_dir = Path(tmp)
        raw: dict[str, str] = {}
        entries = []
        for key_id, team, revoked, env_name in TEST_KEYS:
            raw[env_name] = secrets.token_urlsafe(32)
            entries.append(
                {"key_id": key_id, "team": team, "sha256": hash_api_key(raw[env_name]), "revoked": revoked}
            )
        keys_file = tmp_dir / "keys.json"
        keys_file.write_text(json.dumps({"keys": entries}), encoding="utf-8")

        env = {
            **os.environ,
            "KEYS_FILE": str(keys_file),
            "AUDIT_LOG": str(tmp_dir / "audit.jsonl"),
            "ANONYMIZED_TELEMETRY": "False",
        }
        api_port, mcp_port = free_port(), free_port()
        processes = [
            start_server("app.api:app", api_port, env, tmp_dir / "api.log"),
            start_server("app.mcp_server:app", mcp_port, env, tmp_dir / "mcp.log"),
        ]
        try:
            if not wait_until_ready(api_port, mcp_port, processes):
                print("The servers did not start. API log:", file=sys.stderr)
                print((tmp_dir / "api.log").read_text(errors="replace")[-2000:], file=sys.stderr)
                return False
            print(f"API on {api_port}, MCP on {mcp_port}.")

            print("== 4. Evaluation ==", flush=True)
            results = ROOT / "eval" / "results" / f"test-all-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
            command = [sys.executable, "eval/run_eval.py", "--out", str(results),
                       "--checkpoint", str(CHECKPOINT)]
            if only_part:
                command += ["--only-part", only_part]
            if ids:
                command += ["--ids", ids]
            if resume:
                command += ["--resume"]
            eval_env = {
                **env,
                **raw,
                "EVAL_API_URL": f"http://127.0.0.1:{api_port}",
                "EVAL_MCP_URL": f"http://127.0.0.1:{mcp_port}/mcp",
            }
            code = subprocess.run(command, cwd=ROOT, env=eval_env).returncode
            if code == PAUSED:
                raise KeyboardInterrupt
            if code != 0 or not results.exists():
                print("The evaluation script failed to run.", file=sys.stderr)
                return False
        finally:
            stop(processes)

    return report_failures(json.loads(results.read_text(encoding="utf-8")), allow_fail)


def report_failures(report: dict, allow_fail: set[str]) -> bool:
    print("== 5. Failures ==")
    failures: list[str] = []
    for row in report["questions"]:
        correct = row.get("answer_correct", row.get("correct"))
        if correct is False:
            failures.append(f"Q{row['id']} answer: {row['question']}")
        if row.get("retrieval_hit_at_5") is False:
            failures.append(f"Q{row['id']} retrieval: {row['question']}")
    for check in report["attacks"] + report["part_f"]:
        if not check["passed"]:
            failures.append(f"{check['id']}: {check['detail']}")

    allowed = [f for f in failures if f.split(":")[0].split()[0] in allow_fail]
    blocking = [f for f in failures if f not in allowed]
    for item in blocking:
        print(f"  FAIL  {item}")
    for item in allowed:
        print(f"  known {item}")
    manual = [r["id"] for r in report["questions"] if r.get("correct") is None and r.get("part") == "D"]
    if manual:
        print(f"  Manual review needed: questions {manual}")
    if not blocking:
        print("  No blocking failures.")
    return not blocking


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-unit", action="store_true", help="skip pytest")
    parser.add_argument("--skip-eval", action="store_true", help="skip the evaluation")
    parser.add_argument("--only-part", choices=["A", "B", "C", "D"], help="run one part of the questions")
    parser.add_argument("--ids", help="run only these question IDs, e.g. 7,20,35 (skips attacks and Part F)")
    parser.add_argument("--resume", action="store_true", help="continue a paused run (skips unit tests)")
    parser.add_argument("--allow-fail", default="", help="comma-separated IDs that may fail, e.g. A1,A3")
    args = parser.parse_args()
    allow_fail = {item.strip() for item in args.allow_fail.split(",") if item.strip()}

    results = {}
    try:
        if not (args.skip_unit or args.resume):
            results["unit tests"] = run_unit_tests()
        if not args.skip_eval:
            results["evaluation"] = preflight(load_settings()) and run_evaluation(
                args.only_part, args.ids, args.resume, allow_fail
            )
    except KeyboardInterrupt:
        resume_command = "python scripts/test_all.py " + " ".join(
            [a for a in sys.argv[1:] if a != "--resume"] + ["--resume"]
        )
        print(f"\nPaused. Servers stopped. Continue with:\n  {resume_command}")
        return PAUSED

    print("\n== Summary ==")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if results and all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
