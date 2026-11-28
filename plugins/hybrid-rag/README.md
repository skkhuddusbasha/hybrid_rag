# hybrid-rag (Claude Code plugin)

Query, triage-tune and extend a hybrid (dense + BM25 + knowledge-graph) healthcare RAG from Claude Code.

| Component | What it does |
|---|---|
| MCP server `hybrid-rag` | `search_kb`, `answer_kb`, `kb_stats`, `triage_report`, `crawl_url` (stdio, launched by `bin/rag-mcp`) |
| MCP server `apify` | `https://mcp.apify.com` for web crawling with `apify/website-content-crawler` (Bearer `APIFY_TOKEN`) |
| Skills | `rag-search`, `rag-triage`, `rag-crawl` |
| Command | `/rag-status` |

## Install
```bash
claude plugin marketplace add <path-or-owner/repo>        # the repo root holds .claude-plugin/marketplace.json
claude plugin install hybrid-rag@hybrid-rag-local
```
Then `/reload-plugins` (or restart): Claude Code loads plugin skills and MCP servers at session start.

## Requirements
- The repo's virtualenv (`pip install -e .`). Claude Code does not activate one, so `bin/rag-mcp` looks for the `rag` CLI in
  `$RAG_BIN`, then `PATH`, then `<repo>/.venv/bin/rag`. Set `RAG_BIN` or `RAG_HOME` to override.
- `RAG_WS` / `RAG_DATA` choose the workspace (default `bench`, `data/synthetic/docs`).
- `APIFY_TOKEN` for crawling: the hosted Apify MCP server answers HTTP 401 without it. Tokens are read from the environment only.
- Embedded Qdrant allows one process per index folder: don't run `rag serve` / `rag tune` on the same workspace while this server is in use.

## Privacy
Retrieval runs locally. `answer_kb` sends the retrieved text and question to the configured LLM endpoint. The `apify` server sends
crawl requests to Apify (https://docs.apify.com/legal/privacy-policy).
