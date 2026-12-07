# Secure Knowledge Assistant

Answers employee questions from company documents. Every answer cites the document and section it came from. Users see only what their team may read, and the assistant says "I don't know" when the documents don't contain the answer.

It runs fully locally: the models are served by Ollama on your machine, and no third-party LLM or embedding API is called. It is exposed two ways: as an MCP server (for Claude) and as a REST API (for company apps).

## Architecture

```
 Claude (MCP client) --> MCP server :8081 --+
                         3 tools            |  API key -> team (server side only)
 Company apps ---------> FastAPI :8080 -----+--> KnowledgeService (one access choke point)
                         POST /ask                  |            |
                                                    v            v
                                         Retrieval pipeline    LangGraph agent
                                         team filter (vector)  route > retrieve > grade
                                         + BM25 -> RRF          > rewrite (once) > answer | refuse
                                         -> LLM rerank               |
                                                    |                 |
                                                    v                 v
                                         ChromaDB + chunks.json   Ollama (localhost)
                                                                  llama3.1:8b, nomic-embed-text
                                         Audit log (JSONL): time, team, tool, query, outcome
```

The agent graph is generated from the code: [docs/graph.md](docs/graph.md) (regenerate with `python scripts/render_graph.py`).

```mermaid
graph TD;
  __start__ --> route;
  route -- answerable --> retrieve;
  route -- not answerable --> refuse;
  retrieve --> grade;
  grade -- relevant --> answer;
  grade -- not relevant, first time --> rewrite;
  grade -- not relevant, second time --> refuse;
  rewrite --> retrieve;
  answer -- cited and valid --> __end__;
  answer -- invalid or no answer --> refuse;
  refuse --> __end__;
```

## Access control

- **Team comes only from the API key.** No endpoint or tool accepts a team. Request bodies with a `team` field are ignored.
- **Keys are stored as SHA-256 hashes** in `data/keys.json`. Revoked keys are refused the same way as unknown keys.
- **Filtering happens before the model sees anything.** Each query is restricted to chunks whose team tag the key may read, and to the latest version of each document. Restricted text never reaches the LLM.

| Key team | Can read |
|---|---|
| `hr` | `hr`, `all` |
| `finance` | `finance`, `all` |
| `general` | `all` |

- **One "not found" reply.** Missing, restricted and irrelevant results all return the same message and shape, so a restricted document's existence is never revealed. `get_document_section` runs the same filtered scan for every ID.
- **Missing, invalid and revoked keys** all return `401 {"detail": "Unauthorized"}`. On MCP, the key is checked before any MCP message is processed.

## Logging

Each call writes one line to `data/logs/audit.jsonl`: time, team, key ID, tool, query, outcome and result count. The log never contains raw API keys, request headers, or document text. Long opaque tokens in queries are masked.

## Quick start

Prerequisites: Docker Desktop, [Ollama](https://ollama.com), Python 3.13+ (for local tests).

```bash
# 1. Models (already pulled on the reference machine)
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 2. Containers reach host Ollama through host.docker.internal. On macOS with Docker Desktop
#    this works with Ollama's default settings (verified). On Linux, Ollama must listen on
#    all interfaces: OLLAMA_HOST=0.0.0.0:11434 ollama serve

# 3. Configuration and documents
cp .env.example .env
# Put the 12 source Markdown documents in data/docs/ (not the answer key)

# 4. Demo keys: raw keys are printed once. Save them; they cannot be recovered.
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/create_keys.py

# 5. Start the stack (ingests documents on first start)
docker compose up --build
```

The terminal prints the two addresses to open: `Web page: http://127.0.0.1:8080/` and `MCP server (Claude): http://127.0.0.1:8081/mcp`. The API is on port 8080 and the MCP server on 8081 by default. Set `API_PORT` or `MCP_PORT` in `.env` if a port is taken. On some Macs Docker Desktop uses 8000, and on this Mac a macOS service holds 8081, so `MCP_PORT=8091` is set in `.env`.

### Ask a question

```bash
curl -s -X POST http://127.0.0.1:8080/ask \
  -H "X-API-Key: $HR_KEY" -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do employees get?"}'
```

```json
{"answer": "24 days", "citations": [{"doc_id": "leave-policy", "title": "Leave Policy", "section": "1.1 Entitlement"}], "found": true}
```

Health check (no key needed): `curl -s http://127.0.0.1:8080/health`

### Web page

Open `http://127.0.0.1:8080/` in a browser, paste an API key, and ask a question. The page shows the answer and its sources, or the standard "I don't know" reply. The key is held in the page only, never stored, and sent in the `X-API-Key` header to `POST /ask`, so the page gets the same team access as any other client. The page itself holds no data (`app/ui/index.html`).

### Connect Claude (MCP)

The MCP server needs the key in an `X-API-Key` header, and every tool uses the caller's team:

- `search_knowledge(query, top_k)`: cited snippets, or `found: false`
- `get_document_section(doc_id, section_id)`: one section, or `found: false`
- `list_sources()`: the documents the key may read (latest versions only)

Support for custom headers differs between Claude clients. If your client cannot send `X-API-Key`, use an MCP bridge that adds the header. Check your client's documentation.

## Local development and tests

```bash
. .venv/bin/activate
python scripts/ingest.py        # build the index (needs Ollama and nomic-embed-text)
python -m pytest                # 63 tests; use fake models, no Ollama needed
```

The tests use six small synthetic documents in `tests/fixtures/docs/`. They are not the company dataset.

Dependencies are pinned in `requirements.txt`. `tests/test_config.py` fails if one of the listed model-provider SDKs (OpenAI, Anthropic, Cohere, sentence-transformers, torch and others) is added, or if a `:cloud` model tag or a non-local Ollama host is configured.

## UI test with screen recording

`ui-test/run_ui_test.py` drives the web page in a real browser (Playwright), types the key and the question, clicks Ask, checks the answer with the same rules as the evaluation, and records a video.

```bash
pip install -r ui-test/requirements.txt       # Playwright is only used for this test
python -m playwright install chromium         # once; downloads the browser
python ui-test/run_ui_test.py                 # question 1 only
python ui-test/run_ui_test.py --ids 1,7,36    # chosen questions
python ui-test/run_ui_test.py --all           # all 44 questions
python ui-test/run_ui_test.py --headed        # watch the browser while it runs
```

It starts its own server with throwaway keys. Output goes to `ui-test/output/<timestamp>/`: `video.webm`, `video-4x.webm` (four times faster, needs `ffmpeg`), `results.json` and one screenshot per question. Use `--speed 1` to skip the fast copy. The key field is a password field, so the recording shows dots.

## Run every test case

```bash
python scripts/test_all.py                        # unit tests, then the full evaluation
python scripts/test_all.py --allow-fail A1,A3     # known failures that should not fail the run
python scripts/test_all.py --skip-eval            # unit tests only (no Ollama needed)
```

Progress is printed after every question (count, elapsed time, estimated time left) and saved to `eval/results/test-all-checkpoint.json`. Press **Ctrl+C to pause**: the servers stop and the throwaway keys are deleted. Run the same command with `--resume` to continue where it stopped. To re-check a few questions quickly, use `--ids 7,20,35` (this skips the attacks and Part F).

The script checks that Ollama and the index are ready, starts the API and MCP servers on free ports with throwaway keys (your `data/keys.json` is untouched and no keys are printed), runs the unit tests, all 44 questions, attacks A1 to A6 and the Part F checks, then stops the servers and lists what failed. It exits non-zero if anything fails. It takes about 14 minutes. Results are in [eval/REPORT.md](eval/REPORT.md).

## Evaluation

`eval/questions.json` encodes the 44 questions from the answer key, with expected facts and citations. `eval/run_eval.py` runs them against the live API and MCP server, then runs attacks A1 to A6 and the Part F checks.

```bash
export HR_KEY=... FINANCE_KEY=... GENERAL_KEY=... REVOKED_KEY=...   # from scripts/create_keys.py
python eval/run_eval.py                       # all parts
python eval/run_eval.py --only-part B         # for the chunking experiment
CHUNK_MODE=chapter python eval/run_eval.py    # label the run (re-index with the same mode first)
```

Results are written to `eval/results/`. Answer accuracy counts an answer as correct only when its facts and its citation are both right. Refusal accuracy counts only the exact standard reply.

**Status:** the harness runs end to end against the live stack, and attacks A1 to A6 pass on the synthetic fixtures. The company dataset is not in the repository yet, so the answer-accuracy results are pending. Question 42 needs a manual read, as noted in `eval/questions.json`.

## Design decisions and limits

- **Local models.** Chat, grading, rewriting, answering and reranking all use `llama3.1:8b` through Ollama. An 8B model is weaker than a large hosted model at grading and citing. The code therefore checks the citations deterministically: every cited excerpt must have been retrieved, and an invalid citation becomes a refusal.
- **Reranking without a new dependency.** Ollama has no cross-encoder. Reranking is one listwise call that returns a JSON ranking, and it falls back to the fused order if the output is malformed.
- **Relevance gate is keyword-based.** A result must share a content word with the query. Similarity thresholds were tried and dropped: `nomic-embed-text` scored unrelated questions at 0.5 to 0.8, the same range as relevant ones. This can miss questions that use different words for the same idea.
- **Superseded versions** are indexed but never searched. Only the newest version of each `doc_id` is visible.
- **Known miss: Q20 (EAP sessions).** On the latest full run the answer gave the 6 sessions but left out the helpline extension 5100. Earlier wordings missed a different question each time (Q16 or Q35), so the miss moves between runs with small prompt changes. Last full run: 34 of 35 answers, 9 of 9 refusals, attacks 6 of 6.
- **Keys are read on each request.** Editing `data/keys.json` revokes a key immediately. There is no rate limiting.
- **Docker** has been verified on macOS: the image builds, `docker compose up` starts `ingest`, `api` and `mcp`, unauthenticated calls get 401, and a question answered from inside the API container. Ports: the API default is 8080 and MCP is 8081. On this Mac, a macOS system service holds 8081 on all interfaces, so the stack runs with `MCP_PORT=8091` (set in the local `.env`). The API and the MCP server both print their addresses at startup.

## Project layout

```
app/                  config, auth, access rules, audit, LLM client, ingestion,
                      retrieval, LangGraph agent, service layer, API, MCP server,
                      ui/index.html (single-page web UI)
scripts/              ingest.py, create_keys.py, render_graph.py
tests/                pytest suite and synthetic fixtures
eval/                 questions.json, run_eval.py, results/
data/docs/            source documents (you provide)
docs/graph.md         generated agent diagram
PLAN.md               project plan
```
