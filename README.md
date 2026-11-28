<p align="center"><img src="docs/banner.png" alt="Hybrid RAG for Healthcare Support" width="100%"></p>

**Hybrid retrieval (dense + BM25 + knowledge graph + CLIP images) for a healthcare support agent**, with a self-triaging quality loop,
an MCP server, Apify web-crawl ingestion, a Claude Code plugin, and a browser inspector that shows every pipeline stage.
Retrieval, reranking and OCR run locally; only answer generation calls an LLM (OpenRouter by default, or any local OpenAI-compatible server).

<p align="center"><img src="docs/workflow.png" alt="End-to-end workflow" width="100%"></p>

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
python scripts/make_synthetic.py --clinics 12 --scans 6          # synthetic corpus + ground truth + QA (data/synthetic)
rag --ws bench --data data/synthetic/docs ingest                  # extract -> chunk -> embed -> Qdrant + graph
rag --ws bench --data data/synthetic/docs serve                   # http://localhost:8765
python -m pytest -q
```
| Page | What you see |
|---|---|
| `/` Ingestion | raw vs extracted text · entity underlines · chunk tints with ✂ cuts (hover = why) · WordPiece chips · embedding strips · auto checks · PCA map · graph |
| `/query?q=…` | query entities / sub-words, each channel's ranking, RRF, rerank, the exact LLM context |
| `/ask` | live streaming answer with first-token time measured in the browser |
| `/bench` | ingestion throughput, per-stage latency, TTFT, decode tok/s, WER (incl. OCR of noisy scans) |
| `/tune` | the retrieval triage agent: golden set, failure classes, experiment log, held-out verdict |
| `/mcp` | **MCP & Plugins**: a real recorded MCP session (every request/response/latency), tool schemas, Apify 401 probe, simulated crawl, captured `claude plugin` state |
| `/workflow` | live system status + both workflow diagrams + how to use it from Claude Code |

Light and dark themes (toggle in the header); colours are the validated categorical palette, never hard-coded in page code.

## MCP + Claude Code plugin
<p align="center"><img src="docs/mcp-workflow.png" alt="MCP and plugin workflow" width="100%"></p>

**Our MCP server** (`rag mcp`, stdio) exposes `search_kb`, `answer_kb`, `kb_stats`, `triage_report`, `crawl_url`.
**Apify MCP** (`https://mcp.apify.com`) is used for web crawling with `apify/website-content-crawler`.
`.mcp.json` registers both for this project; `plugins/hybrid-rag/` packages them with 3 skills and a `/rag-status` command.
```bash
claude plugin marketplace add .                                   # or <owner>/<repo>
claude plugin install hybrid-rag@hybrid-rag-local                 # add --scope project to share with a team
claude plugin install claude-md-management@claude-plugins-official  # keeps CLAUDE.md audited (see below)
```
**Crawl → ingest** (needs an Apify token: the hosted server answers `401` to unauthenticated connections):
```bash
export APIFY_TOKEN=...                       # https://console.apify.com/settings/integrations
rag crawl https://example-clinic.org --max-pages 5           # -> data/crawled/*.md with source_url front matter
rag --ws web --data data/crawled ingest
```
> The crawl client is unit-tested against a fake MCP server; it has **not** been run against live Apify (no token was available).

<p align="center"><img src="docs/claude-md-workflow.png" alt="claude-md-management workflow on this project" width="100%"></p>

`claude-md-management` audits `CLAUDE.md` with a 6-criterion rubric (report first, edits after approval) and `/revise-claude-md` records session learnings.
This repo went from no `CLAUDE.md` (0/100, F) to a verified one (92/100, A); `tests/test_mcp_plugin.py` fails if a path or `rag` command in it rots.

## Retrieval triage agent
```bash
rag --ws bench --data data/synthetic/docs golden          # 269-query golden set: exact · paraphrase · typo · clinic-typo · abbreviation · out-of-scope
rag --ws bench --data data/synthetic/docs tune --apply    # diagnose -> hypothesise -> sweep -> confirm on held-out test
```
Failures are classified by the stage that lost the gold chunk (`NEAR_DUPLICATE`, `RECALL_MISS`, `FUSION_LOSS`, `RANK_ORDER`, `OOS_FALSE_ACCEPT`, …).
A change is accepted only if dev ΔJ ≥ 0.003 **and** ≥ 3 queries net improve; the verdict comes from a held-out split with a paired-bootstrap CI.
Measured here: held-out Hit@1 **96.2% → 100%** (J +0.024, 95% CI [+0.005, +0.050]) from index-vocabulary spell correction; two plausible tweaks were rejected as overfit.
Known limit: an out-of-scope question that names a real clinic ("stock price of Lakeshore Clinic") is still retrieved; no tested signal separates it from legitimate paraphrases without losing recall.

## Layout
```
src/hybrid_rag/   extract · entities · chunking · embedding · index · graph · retrieve · spell · fusion   (pipeline)
                  golden · tune · bench · metrics                                                          (quality)
                  mcp_server · crawl                                                                       (MCP)
                  report · theme · server                                                                  (UI)
plugins/hybrid-rag/  Claude Code plugin      .mcp.json  project MCP servers      CLAUDE.md  project memory
scripts/          make_synthetic · make_diagrams       docs/  generated images       tests/  51 tests
```
Secrets only via environment: `OPENROUTER_API_KEY`, `APIFY_TOKEN`. Local LLM: set `RAG_LLM_BASE_URL=http://localhost:11434/v1` and `RAG_LLM_MODEL`.
