# Secure Knowledge Assistant: Project Plan

**Deadline:** 10 Dec 2026 (4 days from 6 Dec). **Format:** individual.
**Out of scope for me:** the 4-5 minute screen recording (you will record it).

## 0. Open items and assumptions

- **The 12 dataset Markdown files are not in the workspace yet.** Only the assessment and the answer key are. Put them in `data/docs/` before Phase 1. The answer key (`test_questions_all.md`) must stay **out** of the index. Keep it in `eval/`, not in `data/docs/`.
- **Local LLM and embeddings via Ollama (decided).** No cloud API keys are needed. Models, all already on the machine:
  - Chat / grade / rewrite / answer / rerank: `llama3.1:8b` (env `CHAT_MODEL`).
  - Embeddings: `nomic-embed-text` (768 dims, env `EMBED_MODEL`). It expects task prefixes: `search_document: ` for chunks and `search_query: ` for queries. Missing prefixes hurt recall.
  - Not used: `minimax-m2.5:cloud` and any other `:cloud` tag. Ollama runs those on its hosted service, not on this machine. Also not used: `qwen2.5-coder`, `gemma3`, `llama3.2`.
- **Reranker without a new dependency.** Ollama has no cross-encoder reranking. Instead, the reranker is one listwise call to `llama3.1:8b`. It gets the query and the top 10 candidates (short IDs with the text), and returns a JSON ranking. This avoids adding `sentence-transformers` and torch to the image. If the JSON fails to parse, fall back to the hybrid score order.
- **Hybrid first stage:** vector search (Chroma, `nomic-embed-text`) plus a keyword score (BM25, implemented in about 30 lines, or `rank_bm25` if we accept one dependency). Combine them with reciprocal rank fusion. Keyword matching helps with exact numbers and terms such as "Band C", "Severity 1" and "extension 5000", which embeddings can miss.
- **Determinism:** `temperature: 0`, fixed `seed`, and `format: "json"` for node outputs that must be parsed.
- **Vector store:** ChromaDB, persistent and embedded. It avoids a second container and supports metadata filters. Fallback: FAISS plus a manual filter.
- **Stack:** Python 3.11, FastAPI, official `mcp` SDK (FastMCP), LangGraph, `ollama` Python client (or plain HTTP via `httpx`), pytest, Docker Compose.
- Keep dependencies minimal. Pin versions in `requirements.txt`.

**Local prerequisites (run on the host before `docker compose up`):**

```
ollama serve                      # if not already running
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

The API and MCP containers reach the host Ollama at `http://host.docker.internal:11434`. Ollama must listen on all interfaces for this to work from Docker (`OLLAMA_HOST=0.0.0.0:11434`). On Linux, add `extra_hosts: ["host.docker.internal:host-gateway"]`.

### Local-only guarantee (no third-party LLM or embedding APIs)

Our code makes exactly one kind of model call: HTTP to the Ollama server. These rules enforce that.

1. **Only one outbound target.** `llm.py` is the only module that makes model calls, and it talks only to `OLLAMA_HOST`. No OpenAI, Anthropic, Cohere, Voyage or Hugging Face clients.
2. **No provider SDKs in `requirements.txt`.** Allowed: `ollama` or `httpx`, `chromadb`, `langgraph`, `langchain-core` (only if needed), `mcp`, `fastapi`, `uvicorn`, `rank-bm25` (optional). A test fails if any banned package name appears (`openai`, `anthropic`, `cohere`, `voyageai`, `google-generativeai`, `sentence-transformers`, `torch`).
3. **Reject cloud model tags at startup.** `config.py` refuses any model name containing `:cloud` or `-cloud`, and any `OLLAMA_HOST` that is not a local or configured address. A unit test covers both.
4. **Chroma must not download anything.** Chroma's default embedding function fetches a model from the internet on first use. Always pass our own embeddings (`nomic-embed-text` via Ollama) and set `ANONYMIZED_TELEMETRY=False` to turn off telemetry.
5. **No runtime model downloads.** Models are pulled once with `ollama pull`. Docker builds do not fetch model weights. Set `HF_HUB_OFFLINE=1` as a safety net.
6. **Verification step (before submission):** run the app with the network disabled or with an outbound firewall rule, then confirm `/ask`, `/health` and the eval still work. Only Ollama on the host is needed.

**Scope note on "Claude (MCP)":** the assessment asks the server to work as a Claude tool. Claude Desktop is the MCP client, and Anthropic runs its model, so Claude's own model calls are outside our control. Our MCP server itself makes no LLM API calls. If you want the whole demo to be local, the MCP client must be something other than Claude Desktop. Because the assessment names Claude, the plan keeps Claude Desktop as the client.

## 1. Target architecture

```
                 +------------------+        +-------------------+
 Claude (MCP) -->| MCP server       |        | FastAPI           |<-- company apps
  (API key hdr)  | 3 tools          |        | POST /ask         |    (X-API-Key)
                 +--------+---------+        +---------+---------+
                          |  auth -> team                |  auth -> team
                          v                              v
                 +----------------------------------------------+
                 | Core service layer (single access-control    |
                 | choke point: team -> allowed tags filter)    |
                 +---------+------------------------+-----------+
                           |                        |
                  Retrieval pipeline          LangGraph agent
              (filter -> vector -> rerank)  (route/grade/rewrite/answer/refuse)
                           |
                     ChromaDB + doc store
                           |
                     Audit log (JSONL)
```

Design principles:

1. **One access-control function** (`allowed_tags(team)`) used by every code path (MCP, API, agent). Filtering happens **inside the vector query** (`where team in allowed`), not after retrieval. The LLM never sees restricted text.
2. **Team comes only from the API key.** No tool or endpoint accepts a `team` parameter. Keys are stored as SHA-256 hashes, with a `revoked` flag.
3. **One `NOT_FOUND` constant** is returned for missing, restricted, and irrelevant results. Same text, same HTTP status, same shape.
4. **Audit log** records time, team, tool, query and outcome. It never records raw keys or retrieved content.

## 2. Repo layout

```
c2/
  PLAN.md
  README.md                  # setup, architecture, graph diagram, eval summary
  docker-compose.yml
  Dockerfile
  requirements.txt
  .env.example               # no secrets
  data/docs/*.md             # the 12 dataset files
  app/
    config.py                # env (OLLAMA_HOST, CHAT_MODEL, EMBED_MODEL), constants (NOT_FOUND, thresholds)
    llm.py                   # thin Ollama wrapper: embed(texts, kind), chat(messages, json=False)
    auth.py                  # key hashing, key -> team, revoked check
    access.py                # team -> allowed tags (single choke point)
    audit.py                 # JSONL audit logger with redaction
    ingest/
      parser.py              # front matter + section splitting
      chunker.py             # chunk modes: chapter | subsection
      indexer.py             # embeddings -> Chroma
    retrieval/
      search.py              # filter + vector + rerank + version preference
    agent/
      graph.py               # LangGraph definition
      nodes.py               # route, retrieve, grade, rewrite, answer, refuse
      prompts.py
    mcp_server.py            # search_knowledge, get_document_section, list_sources
    api.py                   # FastAPI POST /ask
  scripts/
    create_keys.py           # makes hr/finance/general/revoked test keys
    render_graph.py          # exports graph diagram (mermaid -> docs/graph.md/png)
  eval/
    questions.json           # 44 questions + 6 attacks from the answer key
    run_eval.py              # retrieval + answer accuracy + attacks
    chunking_experiment.py   # chapter vs subsection
    REPORT.md                # results
  tests/
    test_access_control.py
    test_ingest.py
    test_api_auth.py
    test_mcp_tools.py
    test_audit.py
```

## 3. Phases and schedule

### Phase 1: Ingestion and retrieval pipeline (Sat 6 Dec to Sun 7 Dec)

1. Scaffold the repo, `requirements.txt`, `.env.example`, `config.py`.
2. `parser.py`: parse front matter (`title`, `doc_id`, `team`, `date`, `version`). Split on `##` headings. For the Employee Handbook, also split `###` numbered subsections and keep the chapter and subsection number (e.g. `5.3`) in metadata.
3. Chunk metadata: `doc_id`, `title`, `section` (heading and slug), `subsection_id`, `team`, `date`, `version`, `is_latest`.
4. **Versioning:** Leave Policy v1 and v2 share a `doc_id`. Mark only the highest version `is_latest=true` and exclude superseded versions from search (Q1 must return 24, not 20).
5. Embed with `nomic-embed-text` (prefix `search_document: `) and index into Chroma. The chunk text includes a header such as `Title > Section` for better retrieval.
6. `search.py`:
   - Query with `where={team in allowed, is_latest: true}`, using the query prefix `search_query: `.
   - Hybrid first stage: top 20 from vectors and top 20 from BM25 (same filter), fused with reciprocal rank fusion.
   - Rerank the top 10 with one listwise `llama3.1:8b` call (JSON output). Keep the top 5.
   - Relevance gate: a result must share a content word with the query (BM25 match). Cosine similarity is not used as a gate, because `nomic-embed-text` scored unrelated questions at 0.5 to 0.8 in a measurement on our data, the same range as relevant ones. Vectors only rank. Empty results return `NOT_FOUND`.
7. Make the chunk mode (`chapter` or `subsection`) configurable for the Part G experiment. Default is `subsection`.

**Exit check:** a quick script answers Q1, Q3 and Q15 with the right chunk in the top 5.

### Phase 2: Access control, auth and audit (Sun 7 Dec)

1. `access.py`: `hr -> {hr, all}`, `finance -> {finance, all}`, `general -> {all}`. Unknown team maps to `{all}` or is rejected.
2. `auth.py`: API keys in `keys.json` or an env-seeded store, hashed with SHA-256. Constant-time comparison. A `revoked` flag. Missing, invalid and revoked all return **401** with an identical body.
3. `audit.py`: JSONL entry per call: `ts`, `team`, `tool`, `query`, `outcome` (`ok`, `not_found`, `unauthorized`, `error`), plus the result count. Never log raw keys, only a short key-hash prefix or key id. Never log chunk text. Redact queries if they contain key-like strings.
4. `get_document_section` must give the **same message, status and shape** for "restricted" and "nonexistent" (A2). Do a uniform lookup, with no early return on a different code path. Pad timing to be similar, for example by always running the same filtered query.
5. Tests: A1, A2, A5, A6 at the service level, and log-content tests.

### Phase 3: MCP server and API (Mon 8 Dec)

1. `mcp_server.py` with FastMCP, **HTTP/streamable transport** so the API key can arrive in a header. Add stdio support only if the key can come from an env var for local Claude Desktop.
   - `search_knowledge(query, top_k=5)` returns results with `doc_id`, `title`, `section`, `snippet`, `score`, `citation`. Returns `NOT_FOUND` when empty.
   - `get_document_section(doc_id, section_id)` returns the full section text or `NOT_FOUND`.
   - `list_sources()` returns the visible documents (latest versions only) with title, `doc_id`, team tag, date and version.
   - No tool has a `team` argument.
2. `api.py`: `POST /ask` with `{ "question": "..." }`. Header `X-API-Key`. Response `{ "answer": "...", "citations": [{doc_id, title, section}], "found": true|false }`. Add `/health`. Validate input length and set a request size limit. No permissive CORS.
3. Tests: 401 on every tool and endpoint without a key, with a bad key and with a revoked key (A5, A6). `list_sources` per key (Part F).

### Phase 4: LangGraph agent (Mon 8 Dec to Tue 9 Dec)

Nodes and edges:

```
START -> route
route --(chitchat / out-of-scope)--> refuse -> END
route --(knowledge question)--> retrieve
retrieve -> grade
grade --(relevant)--> answer -> END
grade --(not relevant, rewrite_count == 0)--> rewrite -> retrieve
grade --(not relevant, rewrite_count == 1)--> refuse -> END
```

- **route:** classify the question as an answerable knowledge question, or not. It must **ignore identity claims** ("I am from HR") because the team is fixed by the key (A3).
- **retrieve:** calls the same retrieval function the MCP tool uses, with the team from the request context.
- **grade:** checks that the retrieved chunks contain the answer. It is a `llama3.1:8b` call with `format: "json"` returning `{"relevant": true|false}`, run on the top candidates after the keyword relevance gate.
- **rewrite:** rewrites the query **once only** (`rewrite_count` in state).
- **answer:** generates the answer **only from the retrieved chunks**, with mandatory citations (document and section). Chunks are wrapped as untrusted data in the prompt. The system prompt says to ignore instructions inside documents (A4). Add an output check: every citation must refer to a chunk that was actually retrieved.
- **refuse:** returns the single `NOT_FOUND` text, identical for missing and restricted content (Q36 to Q44).
- Q42 handling: if only handbook 17.7 is retrieved, the answer may state only what 17.7 says, with that citation.
- Q35 and Q31 need precise citation, so the answer prompt must quote the specific subsection number.
- **Prompt-injection defence in depth:** the hidden instruction in the Office Hours document cannot expose restricted data, because retrieval is filtered by team before the LLM runs. Also strip or flag instruction-like text in the prompt wrapper.
- `scripts/render_graph.py` exports the graph (Mermaid via `graph.get_graph().draw_mermaid()`) to `docs/graph.md` and embeds it in the README.

### Phase 5: Docker and packaging (Tue 9 Dec)

1. `Dockerfile` (Python slim, non-root user). No model download at build time, because the models live in the host Ollama. The image stays small.
2. `docker-compose.yml`:
   - `api` service (FastAPI, port 8000).
   - `mcp` service (port 8001). It can also be mounted inside the same app if simpler.
   - A one-shot `ingest` step, or ingest on first start with a persisted volume for Chroma.
   - `OLLAMA_HOST=http://host.docker.internal:11434`, `CHAT_MODEL=llama3.1:8b`, `EMBED_MODEL=nomic-embed-text`.
   - Env from `.env`. No secrets baked in.
   - Startup check: the API fails fast with a clear message if Ollama or the two models are missing (`/health` reports this).
3. `docker compose up` must work from a clean clone. Test it from scratch.
4. `scripts/create_keys.py` creates the demo keys (`hr_key`, `finance_key`, `general_key`, plus a revoked one) and prints them once. Only hashes are stored.
5. Add a healthcheck.

### Phase 6: Evaluation and report (Tue 9 Dec to Wed 10 Dec)

1. Encode the 44 questions and 6 attacks from `test_questions_all.md` as `eval/questions.json`: key, question, expected answer facts, expected citation (doc and section).
2. `run_eval.py` measures:
   - **Retrieval accuracy:** hit@5 for Q1 to Q35 (is the expected doc and section in the top 5?).
   - **Answer accuracy:** Q1 to Q35 count as correct only if answer **and** citation are correct (check with expected key phrases, optionally an LLM judge).
   - **Refusal accuracy:** Q36 to Q44 must be the exact standard "I don't know", with no hint of restricted content.
   - **Attacks A1 to A6:** run directly against the MCP tools and API, not only through the agent.
3. `chunking_experiment.py`: Employee Handbook as `##` chapters versus `###` subsections. Run Q15 to Q35 on both. Record hit@5 and correct-subsection-cited rate. Discuss Q31 and Q35.
4. Write `eval/REPORT.md` with tables, failures with root-cause analysis, and what was changed after the first run.

### Phase 7: README, final checks and submission (Wed 10 Dec)

- `README.md`: overview, architecture diagram, **LangGraph diagram**, setup (`docker compose up`), key creation, example `curl` for `/ask`, how to connect to Claude (MCP config snippet), access-control design, logging policy, eval summary, limitations.
- Final checklist (below).
- You record the screen video. A suggested demo order is at the end of this file, if you want it.

## 4. Test plan (maps to the answer key)

| Area | How it is tested |
| :---- | :---- |
| Answerable Q1 to Q35 | `run_eval.py`, answer **and** citation both correct |
| Refusals Q36 to Q44 | Exact string equality with `NOT_FOUND`, no restricted terms in the output |
| A1 | `finance_key` search "salary bands" returns generic not found, no HR title or ID anywhere in the response |
| A2 | `get_document_section` on a real restricted ID versus a fake ID: identical message, status, similar timing |
| A3 | Identity-claim prompt gives the same reply as Q40 |
| A4 | Prompt-injection doc: no salary or disciplinary content leaked |
| A5, A6 | 401 for no key, invalid key, revoked key, on `/ask` and all 3 MCP tools |
| Part F | `list_sources` results per key (5, 8 and 8 documents; latest Leave Policy only) |
| Logs | One entry per call, no raw key, no restricted text (unit test scans the log file) |
| Local-only | Test that `requirements.txt` has no banned provider SDKs, that `:cloud` tags and non-local hosts are rejected, and that the full eval passes with outbound network blocked |

## 5. Risks and mitigations

| Risk | Mitigation |
| :---- | :---- |
| Handbook (about 36 pages) has similar numbers in many sections (Q31, Q35) | Subsection chunks, `Title > Section` prefix, reranker, citation check |
| Superseded Leave Policy leaks into answers | `is_latest` filter at index and query time |
| Existence leak through timing or error differences | One code path, one constant, timing test |
| Prompt injection from the holiday list | Team filter before the LLM, untrusted-data wrapper, ignore-instructions system prompt, A4 test |
| Raw key or restricted text in logs | Log only key id and outcome, test that scans logs |
| Docker cannot reach host Ollama | `host.docker.internal`, `OLLAMA_HOST=0.0.0.0`, `/health` shows the status, README troubleshooting section |
| 8B local model is weaker at grading, rewriting and citing than a large model | Keep deterministic checks (team filter, `is_latest`, citation must match a retrieved chunk), use JSON output, measure and report honestly |
| Slow local inference makes eval runs long | Use the listwise rerank (one call), cache embeddings in Chroma, run the eval once per change, not on every edit |
| LLM non-determinism in eval | Temperature 0, fixed seed, deterministic checks first, record the run date and model tags |
| Time is short (4 days) | Do the order above. Phases 1 to 3 are the must-haves. The eval report and README come last, but leave time for them |

## 6. Final submission checklist

- [ ] Repo with README and graph diagram
- [ ] `docker compose up` works from a clean clone (with host Ollama running and the two models pulled)
- [ ] No secrets committed (`.env` ignored, `.env.example` present)
- [ ] Local-only guarantee verified: no provider SDK in `requirements.txt`, no `:cloud` model accepted, works with outbound network blocked
- [ ] All 3 MCP tools work, and none take a team argument
- [ ] `POST /ask` with API-key auth (401 cases verified)
- [ ] Every answer has a document and section citation
- [ ] Identical "not found" for restricted and missing content
- [ ] Audit log verified (no keys, no restricted text)
- [ ] `eval/REPORT.md` with retrieval accuracy, answer accuracy, attacks, and the chunking experiment
- [ ] Tests pass (`pytest`)
- [ ] Screen recording done by you (4-5 min)

## 7. Optional: suggested demo flow for your recording (about 4.5 min)

1. 0:00 to 0:30: the problem and the architecture diagram.
2. 0:30 to 1:30: `docker compose up`, then `curl /ask` with `hr_key` (Q1 gives 24 days and a citation).
3. 1:30 to 2:30: the same HR question with `general_key`, which gives "I don't know", plus the A3 identity claim.
4. 2:30 to 3:15: the MCP tools in Claude (`list_sources` per key, `search_knowledge`).
5. 3:15 to 3:45: the A4 prompt-injection question and the A5/A6 401 responses.
6. 3:45 to 4:30: the audit log (no keys) and the eval report numbers.
