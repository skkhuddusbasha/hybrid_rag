# Hybrid RAG - healthcare support agent

Hybrid retrieval (dense BGE + BM25 + knowledge graph + CLIP images) over healthcare policy docs, with a
retrieval-triage agent, MCP server, Apify crawl ingestion and a visual inspector. Python 3.14, venv in `.venv`.

## Commands
| Command | Purpose |
|---|---|
| `source .venv/bin/activate && pip install -e ".[dev]"` | setup (`rag` CLI lands on PATH) |
| `python -m pytest -q` | all tests (~30 s; first run downloads ~600 MB of models) |
| `python scripts/make_synthetic.py --clinics 12 --scans 6` | regenerate synthetic corpus + ground truth + QA (`data/synthetic`) |
| `rag --ws bench --data data/synthetic/docs ingest` | extract -> chunk -> embed -> Qdrant + graph (+ trace) |
| `rag --ws bench --data data/synthetic/docs golden` | build/validate/split the golden set |
| `rag --ws bench --data data/synthetic/docs tune --apply` | triage agent; writes `workspaces/bench/tune/report.json` and `tuned.json` |
| `OPENROUTER_API_KEY=... rag --ws bench --data data/synthetic/docs bench --llm 20` | throughput / TTFT / WER benchmark |
| `rag --ws bench --data data/synthetic/docs serve` | UI on :8765 (`/`, `/ask`, `/bench`, `/tune`, `/mcp`, `/workflow`) |
| `rag mcp` | the RAG as an MCP stdio server (`RAG_WS`, `RAG_DATA` env) |
| `rag --ws bench --data data/synthetic/docs mcp-demo` | record a REAL MCP session + plugin state -> `/mcp` page (stop other rag processes first) |
| `APIFY_TOKEN=... rag crawl <url>` | crawl via Apify MCP into `data/crawled` |

## Architecture (`src/hybrid_rag/`)
- `extract.py` -> `entities.py` -> `chunking.py` (semantic + entity-aware, WordPiece sizes) -> `embedding.py` -> `index.py` (Qdrant + `graph.py`)
- `retrieve.py` live search = `spell.py` correction -> dense/sparse/graph -> `fusion.py` (RRF, rerank, select) -> optional image channel
- `fusion.py` is shared by live search AND the tuner (`tune.py`); never fork that logic.
- `golden.py` + `tune.py` = triage agent; `bench.py` + `metrics.py` = benchmarks; `report.py` + `server.py` = UI
- `mcp_server.py` (we serve MCP), `crawl.py` (we call Apify MCP); `plugins/hybrid-rag/` packages both for Claude Code

## Environment
- Secrets only via env: `OPENROUTER_API_KEY` (LLM), `APIFY_TOKEN` (crawl). Never write keys to files or `.mcp.json`.
- LLM is any OpenAI-compatible endpoint: `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL` (default `anthropic/claude-haiku-5.5` on OpenRouter).
- `RAG_NO_TUNED=1` ignores `workspaces/<ws>/tuned.json` (use to A/B the agent's change).

## Gotchas
- Embedded Qdrant allows ONE process per folder: stop `rag serve` / `rag mcp` before `ingest`, `tune`, `bench` on the same `--ws`.
- Without `--ws bench --data data/synthetic/docs` you query the 5-doc sample KB in `data/raw`, not the synthetic one.
- Regenerating `data/synthetic` invalidates the index and golden labels: re-run `ingest` then `golden`. `bench` refuses stale data (fingerprint).
- Do not `pkill -f "rag ..."`: it matches your own shell. Use `ps aux | grep '[b]in/rag' | awk '{print $2}' | xargs kill`.
- `mcp` SDK is 2.x: `MCPServer` (not FastMCP), `streamable_http_client(url, http_client=httpx2.AsyncClient(headers=...))`. HTTP lib is `httpx2`.
- Apify MCP returns 401 on every connection without `Authorization: Bearer $APIFY_TOKEN`; the live crawl path is unit-tested against fakes only.
- fpdf2 `multi_cell` needs `new_x="LMARGIN", new_y="NEXT"` or it raises "not enough horizontal space".
- OCR (rapidocr) mangles digits (`$30`->`$3o`); `extract.fix_ocr_digits` repairs numeric tokens only. Render scale 2 is the best tested.
- UI colours come only from `src/hybrid_rag/theme.py` tokens (light + dark); `tests/test_ui.py` fails on any hard-coded hex in `report.py`.
- Claude Code does not activate the venv, so `rag` is not on its PATH: the plugin starts the server via `plugins/hybrid-rag/bin/rag-mcp` (finds `.venv/bin/rag`). A failed MCP connect is cached ~15 min: fix, then `/reload-plugins`.
- Claude Code loads plugin skills at session start: after `claude plugin install`, restart or `/reload-plugins` before invoking them.
- Regenerate docs images with `python scripts/make_diagrams.py` (needs Chrome); `docs/*.png` are served on `/workflow`.
- Triage agent accepts a change only if dev dJ >= 0.003 AND >= 3 queries net improve; judge by held-out test CI, never dev.

## Testing
- `tests/test_triage.py::test_simulator_matches_live_pipeline` proves offline tuning == live retrieval; keep it green when touching `fusion.py`/`retrieve.py`.
- `-m "not slow"` skips model-downloading tests. MCP stdio test needs the `bench` workspace.
