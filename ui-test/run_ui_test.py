"""Drive the web page in a real browser with Playwright and record the screen.

For each question the script opens the page, types the API key and the question the way a user
would, clicks Ask, waits for the answer, and checks it with the same rules as eval/run_eval.py
(expected facts, expected citation, exact "I don't know" reply for refusals).

It starts its own API server with throwaway keys, so you do not need your own keys. The key field
is a password field, so the recording shows dots, not the key.

Setup (once):
  pip install -r ui-test/requirements.txt
  python -m playwright install chromium

Usage:
  python ui-test/run_ui_test.py                 # question 1 only (default)
  python ui-test/run_ui_test.py --ids 1,7,36    # chosen questions
  python ui-test/run_ui_test.py --all           # all 44 questions
  python ui-test/run_ui_test.py --headed        # show the browser window while it runs

Output goes to ui-test/output/<timestamp>/: video.webm, video-4x.webm (4 times faster, needs ffmpeg),
results.json and one screenshot per question. Use --speed N to change the factor.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import test_all as harness  # noqa: E402  (free_port, start_server, stop, TEST_KEYS)
from app.auth import hash_api_key  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)  # reuse facts_ok and citation_ok

OUTPUT_DIR = ROOT / "ui-test" / "output"
VIEWPORT = {"width": 1100, "height": 760}
ANSWER_TIMEOUT_MS = 180_000
STARTUP_TIMEOUT_SECONDS = 90


def wait_for_api(port: int, process) -> bool:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    return False


def parse_citations(lines: list[str]) -> list[dict]:
    """The page shows each source as 'Title — Section'."""
    citations = []
    for line in lines:
        title, _, section = line.partition(" \u2014 ")
        citations.append({"title": title.strip(), "section": section.strip()})
    return citations


def ask_in_browser(page, base_url: str, key: str, question: str, shot: Path) -> dict:
    page.goto(base_url)
    page.wait_for_selector("#health.ok", timeout=30_000)  # badge says "ready"
    page.click("#key")
    page.keyboard.type(key, delay=5)  # password field: the video shows dots
    page.click("#question")
    page.keyboard.type(question, delay=25)
    page.wait_for_timeout(500)
    page.click("#ask")
    # Selector waits only: the page's security policy forbids string evaluation (and should).
    page.wait_for_selector("#result:not([hidden])", timeout=ANSWER_TIMEOUT_MS)
    page.wait_for_selector("#ask:not([disabled])", timeout=ANSWER_TIMEOUT_MS)
    page.wait_for_timeout(1500)  # let the viewer read the answer
    page.screenshot(path=str(shot))
    return {
        "kind": page.get_attribute("#result", "class") or "",
        "answer": page.inner_text("#answer"),
        "citations": parse_citations(page.locator("#citations li").all_inner_texts()),
    }


def make_fast_copy(video: Path, speed: int) -> Path | None:
    """Write video-<speed>x.webm next to the video. Needs ffmpeg; the original is kept."""
    if speed <= 1 or shutil.which("ffmpeg") is None:
        return None
    fast = video.with_name(f"{video.stem}-{speed}x{video.suffix}")
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-an",
               "-vf", f"setpts=PTS/{speed}", "-r", "25", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "34",
               "-deadline", "realtime", "-cpu-used", "8", str(fast)]
    return fast if subprocess.run(command, check=False).returncode == 0 else None


def judge(q: dict, got: dict) -> str:
    """PASS or FAIL, using the same rules as the API evaluation (eval/run_eval.py)."""
    body = {"answer": got["answer"], "found": got["kind"] == "found", "citations": got["citations"]}
    return run_eval.judge(q, body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", default="1", help="comma-separated question IDs (default: 1)")
    parser.add_argument("--all", action="store_true", help="run all 44 questions")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--speed", type=int, default=4, help="also write video-<N>x.webm, N times faster (default 4; 1 = off)")
    args = parser.parse_args()

    all_questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    wanted = None if args.all else {int(i) for i in args.ids.split(",")}
    questions = [q for q in all_questions if wanted is None or q["id"] in wanted]
    if not questions:
        print("No matching questions.", file=sys.stderr)
        return 2

    run_dir = OUTPUT_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    (run_dir / "screenshots").mkdir(parents=True)

    with tempfile.TemporaryDirectory(prefix="ska-ui-") as tmp:
        tmp_dir = Path(tmp)
        raw_keys: dict[str, str] = {}
        entries = []
        for key_id, team, revoked, _ in harness.TEST_KEYS:
            raw = secrets.token_urlsafe(32)
            entries.append({"key_id": key_id, "team": team, "sha256": hash_api_key(raw), "revoked": revoked})
            if not revoked:
                raw_keys[team] = raw
        keys_file = tmp_dir / "keys.json"
        keys_file.write_text(json.dumps({"keys": entries}), encoding="utf-8")

        env = {**os.environ, "KEYS_FILE": str(keys_file), "AUDIT_LOG": str(tmp_dir / "audit.jsonl"),
               "ANONYMIZED_TELEMETRY": "False"}
        port = harness.free_port()
        server = harness.start_server("app.api:app", port, env, tmp_dir / "api.log")
        base_url = f"http://127.0.0.1:{port}/"
        rows: list[dict] = []
        try:
            if not wait_for_api(port, server):
                print("The API did not start:", file=sys.stderr)
                print((tmp_dir / "api.log").read_text(errors="replace")[-2000:], file=sys.stderr)
                return 1
            print(f"Page: {base_url}   Questions: {len(questions)}", flush=True)

            started = time.monotonic()
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=not args.headed)
                context = browser.new_context(
                    viewport=VIEWPORT, record_video_dir=str(tmp_dir / "video"), record_video_size=VIEWPORT
                )
                page = context.new_page()
                video = page.video
                try:
                    for index, q in enumerate(questions, start=1):
                        shot = run_dir / "screenshots" / f"q{q['id']}.png"
                        got = ask_in_browser(page, base_url, raw_keys[q["key"]], q["question"], shot)
                        status = judge(q, got)
                        rows.append({"id": q["id"], "key": q["key"], "question": q["question"],
                                     "status": status, **got})
                        elapsed = time.monotonic() - started
                        print(f"[{index:>2}/{len(questions)}] Q{q['id']:<2} {status:<6} "
                              f"{got['answer'][:60]!r}  elapsed {int(elapsed // 60)}:{int(elapsed % 60):02d}",
                              flush=True)
                finally:
                    context.close()  # finishes the video file
                    video.save_as(str(run_dir / "video.webm"))
                    browser.close()
        finally:
            harness.stop([server])

    passed = sum(r["status"] == "PASS" for r in rows)
    review = sum(r["status"] == "REVIEW" for r in rows)
    summary = {"run_at": datetime.now(timezone.utc).isoformat(), "total": len(rows), "passed": passed,
               "review": review, "failed": len(rows) - passed - review, "questions": rows}
    (run_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPassed {passed}/{len(rows)}" + (f", {review} need a manual read" if review else ""))
    print(f"Video:       {run_dir / 'video.webm'}")
    fast = make_fast_copy(run_dir / "video.webm", args.speed)
    if fast:
        print(f"Video {args.speed}x:    {fast}")
    elif args.speed > 1:
        print(f"No {args.speed}x copy: install ffmpeg (brew install ffmpeg) and re-run.")
    print(f"Screenshots: {run_dir / 'screenshots'}")
    print(f"Results:     {run_dir / 'results.json'}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
