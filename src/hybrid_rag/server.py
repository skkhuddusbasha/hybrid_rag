"""`rag serve` - local web UI. / = ingestion inspector, /query?q=... = query inspector (no LLM call)."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import Config
from .pipeline import Agent
from .report import ASK_PAGE, esc, page, render_bench, render_ingest, render_mcp, render_query, render_tune, render_workflow


def load_images() -> dict[str, str]:
    import base64
    return {p.stem: base64.b64encode(p.read_bytes()).decode() for p in Path("docs").glob("*.png") if p.stem != "banner"}


def system_status(cfg: Config) -> dict:
    """Real state, read at request time: index, tuned config, credentials presence (never values), MCP + plugins."""
    import os
    tr = Path(cfg.trace_dir) / "ingest.json"
    ix = json.loads(tr.read_text()) if tr.exists() else {}
    tuned = Path(cfg.graph_path).parent / "tuned.json"
    rep = Path(cfg.graph_path).parent / "tune" / "report.json"
    verdict = json.loads(rep.read_text()) if rep.exists() else None
    plug = Path("plugins/hybrid-rag/.claude-plugin/plugin.json")
    mcp = json.loads(Path(".mcp.json").read_text())["mcpServers"] if Path(".mcp.json").exists() else {}
    return {"groups": [
        ("Knowledge base", [(f"{ix['index']['text_chunks']} chunks · {len(ix['docs'])} documents · {ix['index']['images']} images" if ix else "not ingested yet", bool(ix), False),
                            (f"graph: {ix['graph_stats']['nodes']} nodes · {ix['graph_stats']['edges']} edges" if ix else "graph: –", bool(ix), False),
                            (f"workspace collection: {cfg.collection}", True, False)]),
        ("Triage agent", [((f"verdict {verdict['recommendation']} · held-out J {verdict['test']['baseline']['J']:.3f} → {verdict['test']['tuned']['J']:.3f}") if verdict else "no run yet (rag golden; rag tune)", bool(verdict), False),
                          ("tuned.json applied: " + (", ".join(f"{k}={v}" for k, v in json.loads(tuned.read_text())["params"].items() if k in ("spell_correct", "org_filter", "min_rerank_score")) if tuned.exists() else "no"), tuned.exists(), False)]),
        ("MCP", [("hybrid-rag server: " + ("registered in .mcp.json" if "hybrid-rag" in mcp else "not registered"), "hybrid-rag" in mcp, False),
                 ("tools: search_kb · answer_kb · kb_stats · triage_report · crawl_url", True, False),
                 ("apify server: " + ("registered" if "apify" in mcp else "not registered"), "apify" in mcp, False)]),
        ("Credentials (presence only)", [("OPENROUTER_API_KEY " + ("set" if os.getenv("OPENROUTER_API_KEY") else "not set: /ask answers disabled"), bool(os.getenv("OPENROUTER_API_KEY")), True),
                                         ("APIFY_TOKEN " + ("set" if os.getenv("APIFY_TOKEN") else "not set: web crawl disabled (Apify MCP returns 401)"), bool(os.getenv("APIFY_TOKEN")), True)]),
        ("Claude Code plugins", [("hybrid-rag " + (json.loads(plug.read_text())["version"] if plug.exists() else "–") + " (local marketplace)", plug.exists(), False),
                                 ("claude-md-management (claude-plugins-official)", (Path.home() / ".claude/plugins/cache/claude-plugins-official/claude-md-management").exists(), False),
                                 ("CLAUDE.md " + ("present" if Path("CLAUDE.md").exists() else "missing"), Path("CLAUDE.md").exists(), False)]),
        ("LLM", [(f"{cfg.llm_model}", True, False), (f"endpoint {cfg.llm_base_url}", True, False)])]}


def make_handler(cfg: Config):
    state = {"agent": None, "err": None}

    def get_agent():
        """ONE agent (embedded Qdrant allows one process per folder). Lazy + retried, so pages that need no retrieval
        (/mcp, /workflow, /tune, /bench, /) keep working while another process (e.g. Claude Code's MCP server) holds the index."""
        if state["agent"] is None:
            try:
                a = Agent(cfg)
                a.retriever.search("warm up", "patient")      # load + JIT models now, not on the first user request
                state["agent"], state["err"] = a, None
            except RuntimeError as e:
                state["err"] = ("The index is locked by another process (embedded Qdrant allows one). Stop `rag mcp` / Claude Code's MCP server "
                                "for this workspace, then reload." if "already accessed" in str(e) else str(e))
        return state["agent"]
    get_agent()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: str, code=200):
            b = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _stream(self, q, aud):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()                          # HTTP/1.0: body streams until the connection closes
            try:
                agent = get_agent()
                if agent is None:
                    raise RuntimeError(state["err"])
                for ev in agent.stream(q, aud):
                    self.wfile.write((json.dumps(ev) + "\n").encode()); self.wfile.flush()
            except Exception as e:
                self.wfile.write((json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}) + "\n").encode())

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    f = Path(cfg.trace_dir) / "ingest.json"
                    self._send(render_ingest(json.loads(f.read_text())) if f.exists()
                               else page("Inspector", "<h1>No trace yet</h1><p>Run <code>rag ingest</code> first.</p>"))
                elif u.path == "/bench":
                    f = Path(cfg.report_dir) / "bench.json"
                    self._send(render_bench(json.loads(f.read_text())) if f.exists()
                               else page("Benchmarks", "<h1>No benchmark yet</h1><p>Run <code>rag bench</code>.</p>"))
                elif u.path == "/tune":
                    f = Path(cfg.graph_path).parent / "tune" / "report.json"
                    self._send(render_tune(json.loads(f.read_text())) if f.exists()
                               else page("Triage agent", "<h1>No triage run yet</h1><p>Run <code>rag golden</code> then <code>rag tune</code>.</p>"))
                elif u.path == "/mcp":
                    f = Path(cfg.graph_path).parent / "mcp" / "transcript.json"
                    self._send(render_mcp(json.loads(f.read_text()), load_images()) if f.exists()
                               else page("MCP & Plugins", "<h1>No MCP session recorded yet</h1><p>Stop other <code>rag</code> processes on this workspace, then run <code>rag --ws bench --data data/synthetic/docs mcp-demo</code>.</p>", active="mcp"))
                elif u.path == "/workflow":
                    self._send(render_workflow(system_status(cfg), load_images()))
                elif u.path == "/ask":
                    self._send(page("Ask", ASK_PAGE, active="ask"))
                elif u.path == "/api/ask":
                    a = parse_qs(u.query)
                    self._stream((a.get("q") or [""])[0].strip(), (a.get("audience") or ["patient"])[0])
                elif u.path == "/query":
                    a = parse_qs(u.query)
                    q = (a.get("q") or [""])[0].strip()
                    aud = (a.get("audience") or ["patient"])[0]
                    if not q:
                        return self._send(page("Query", "<h1>Type a question above</h1>"))
                    agent = get_agent()
                    if agent is None:
                        return self._send(page("Query", f"<h1>Retrieval unavailable</h1><div class='banner b-escalate'>{esc(state['err'])}</div>", active="query"))
                    route, msg, res = agent.route(q, aud)
                    self._send(render_query(res.trace if res else {"query": q}, route, msg,
                                            hits=res.hits if res else (), images=res.images if res else ()) if res or route == "emergency"
                               else page("Query", "error"))
                else:
                    self._send("not found", 404)
            except Exception as e:                      # show errors in the browser, not a dead socket
                self._send(page("Error", f"<h1>Error</h1><pre>{esc(repr(e))}</pre>"), 500)
    return H


def serve(cfg: Config, port=8765):
    print(f"Inspector on http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg)).serve_forever()
