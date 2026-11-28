"""The RAG as an MCP server (stdio). Lets Claude Code / Claude Desktop / any MCP client query the knowledge base.

Tools   search_kb      hybrid retrieval, no LLM (fast, local): hits + spelling fixes + org + per-stage timings
        answer_kb      retrieval + streamed LLM answer with citations (needs OPENROUTER_API_KEY)
        kb_stats       index / graph / tuned-config summary
        triage_report  summary of the latest retrieval-triage-agent run
        crawl_url      crawl pages via the Apify MCP server into data/crawled (needs APIFY_TOKEN)
Config  RAG_WS (workspace, default "default"), RAG_DATA (data dir override)
Note    embedded Qdrant allows ONE process per index folder: stop `rag serve` before starting this server on the same workspace.
"""
import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("hybrid-rag", instructions="Hybrid (dense+BM25+graph) healthcare knowledge base. Use search_kb for evidence, answer_kb for a cited answer.")
_state: dict = {}


def _cfg():
    from .config import Config
    return Config().for_workspace(os.getenv("RAG_WS", "default"), os.getenv("RAG_DATA"))


def _agent():
    if "agent" not in _state:
        from .pipeline import Agent
        try:
            _state["agent"] = Agent(_cfg())
        except RuntimeError as e:
            if "already accessed" in str(e):
                raise RuntimeError("The index folder is locked by another process (embedded Qdrant allows one). "
                                   "Stop `rag serve` / `rag tune` / `rag bench` on this workspace, then retry.") from e
            raise
    return _state["agent"]


def safe(fn):
    """Tool errors become data the model can act on ({"error": ...}) instead of an opaque 'Error executing tool'."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except RuntimeError as e:
            return {"error": str(e)}
    return wrapper


def _hit(i, h):
    p = h.payload
    return {"rank": i, "score": round(h.score, 3), "title": p["title"], "section": p.get("section") or "overview", "doc_id": p["doc_id"],
            "version": p.get("version"), "source_file": p.get("source_file"), "source_url": p.get("source_url"), "text": p["parent_text"]}


@mcp.tool()
@safe
def search_kb(query: str, audience: str = "patient", top_k: int = 5) -> dict:
    """Hybrid retrieval over the healthcare knowledge base (no LLM call). Returns ranked sections with scores, the
    spell-corrected query, the detected organisation and per-stage latency. `audience` is 'patient' or 'staff'."""
    from .safety import triage
    if (msg := triage(query)):
        return {"route": "emergency", "message": msg, "hits": []}
    res = _agent().retriever.search(query, audience=audience)
    return {"route": "answer" if (res.hits or res.images) else "escalate", "query_used": res.trace["query_used"],
            "spelling_fixes": res.trace["spelling_fixes"], "org": res.trace["org"], "timings_ms": res.trace["timings_ms"],
            "hits": [_hit(i, h) for i, h in enumerate(res.hits[:top_k], 1)], "figures": [h.payload["title"] for h in res.images]}


@mcp.tool()
def answer_kb(question: str, audience: str = "patient") -> dict:
    """Retrieve, then generate a short cited answer with the configured LLM (OPENROUTER_API_KEY / RAG_LLM_BASE_URL)."""
    try:
        r = _agent().ask(question, audience)
    except Exception as e:                                   # missing key, network, ...
        return {"error": f"{type(e).__name__}: {e}"}
    out = {"route": r["route"], "answer": r["answer"]}
    if r.get("stats"):
        out["ttft_ms"], out["tokens"] = r["stats"]["ttft_ms"], r["stats"]["tokens"]
    if r.get("result"):
        out["sources"] = [{"title": h.payload["title"], "section": h.payload.get("section")} for h in r["result"].hits]
    return out


@mcp.tool()
@safe
def kb_stats() -> dict:
    """Index size, graph size, active workspace and which tuned parameters are in force."""
    cfg = _cfg()
    tuned = Path("workspaces") / os.getenv("RAG_WS", "default") / "tuned.json"
    n = _agent().retriever.client.count(cfg.collection).count
    return {"workspace": os.getenv("RAG_WS", "default"), "collection": cfg.collection, "points": n,
            "graph": _agent().retriever.kg.stats(), "llm_model": cfg.llm_model,
            "spell_correct": cfg.spell_correct, "org_filter": cfg.org_filter,
            "tuned_params": json.loads(tuned.read_text())["params"] if tuned.exists() else None}


@mcp.tool()
@safe
def triage_report() -> dict:
    """Headline of the latest retrieval-triage-agent run: recommendation, held-out test gain, failure classes, accepted changes."""
    f = Path(_cfg().graph_path).parent / "tune" / "report.json"
    if not f.exists():
        return {"error": "no triage run yet; run `rag golden` then `rag tune`"}
    r = json.loads(f.read_text())
    bt, tt, bs = r["test"]["baseline"], r["test"]["tuned"], r["test"]["bootstrap"]
    return {"recommendation": r["recommendation"], "test_J": [round(bt["J"], 4), round(tt["J"], 4)], "delta_ci95": [round(x, 4) for x in bs["ci95"]],
            "hit@1": [round(bt["hit@1"], 3), round(tt["hit@1"], 3)], "initial_failures": r["triage_initial_dev"]["counts"],
            "remaining_failures_test": r["triage_final_test"]["counts"], "changes": {k: [v["from"], v["to"]] for k, v in r["changed"].items()}}


@mcp.tool()
def crawl_url(url: str, max_pages: int = 5, audience: str = "patient") -> dict:
    """Crawl a website through the Apify MCP server (apify/website-content-crawler) and write Markdown into data/crawled.
    Requires APIFY_TOKEN. After crawling run: rag --ws web --data data/crawled ingest"""
    from .crawl import CrawlError, crawl, items_to_markdown
    try:
        items = crawl([url], max_pages=max_pages)
    except CrawlError as e:
        return {"error": str(e)}
    files = items_to_markdown(items, Path("data/crawled"), audience=audience)
    return {"pages_crawled": len(items), "files_written": [str(f) for f in files],
            "next": "rag --ws web --data data/crawled ingest   (then RAG_WS=web for this server)"}


def main():
    mcp.run()          # stdio


if __name__ == "__main__":
    main()
