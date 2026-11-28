"""Records a REAL MCP session against `rag mcp` (stdio) so the UI can show how the MCP server + plugin work out.

What is real:   every tool call below goes through the MCP protocol to a separate server process; latencies are measured
                client-side; Apify's 401 is probed live; `claude plugin ...` output is captured from the CLI.
What is simulated (and labelled so): the Apify crawl, because the hosted server needs an APIFY_TOKEN. It is replayed
                through the real crawl client against a fake MCP session to show the Markdown it would write.
The recorded MCP child never receives APIFY_TOKEN, so the demo can never spend Apify credits.
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace as N

SCENARIOS = [
    ("Typo'd clinic name is repaired and linked", "search_kb", {"query": "How long is the portal password reset link valid at Rievrside Clinic?", "top_k": 2}),
    ("Paraphrase with no shared keywords", "search_kb", {"query": "How soon will I get my money back after overpaying at Cedar Park Clinic?", "top_k": 2}),
    ("Staff-only guidance respects the audience filter", "search_kb", {"query": "At Briarwood Clinic what BP reading sends a caller to the nurse?", "audience": "staff", "top_k": 1}),
    ("Emergency rules fire before any retrieval", "search_kb", {"query": "I have chest pain and my left arm is numb"}),
    ("Out-of-scope question is refused, not guessed", "search_kb", {"query": "Who won the football world cup?"}),
    ("Index, graph and tuned settings", "kb_stats", {}),
    ("Latest triage-agent verdict", "triage_report", {}),
    ("Cited answer from the configured LLM", "answer_kb", {"question": "What is the no-show fee at Rievrside Clinic?"}),
    ("Crawl without an Apify token fails clearly", "crawl_url", {"url": "https://example.com", "max_pages": 2}),
]
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _clean(s: str) -> str:
    return _ANSI.sub("", s).strip()


def _params(env, ws, data):
    from mcp import StdioServerParameters
    e = {**env, "RAG_WS": ws}
    if data:
        e["RAG_DATA"] = data
    return StdioServerParameters(command=sys.executable, args=["-m", "hybrid_rag.mcp_server"], env=e, errlog=open(os.devnull, "w"))


async def _session(ws, data, scenarios, env):
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    out = {"server": None, "tools": [], "calls": []}
    t0 = time.perf_counter()
    async with stdio_client(_params(env, ws, data)) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            out["server"] = {"name": init.server_info.name, "version": init.server_info.version, "instructions": getattr(init, "instructions", None),
                             "startup_ms": round((time.perf_counter() - t0) * 1000)}
            for t in (await s.list_tools()).tools:
                out["tools"].append({"name": t.name, "description": (t.description or "").strip(), "input_schema": t.input_schema})
            for title, tool, args in scenarios:
                a = time.perf_counter()
                try:
                    res = await s.call_tool(tool, args)
                    text = res.content[0].text if res.content else ""
                    try:
                        body = json.loads(text)
                    except json.JSONDecodeError:
                        body = text
                    out["calls"].append({"title": title, "tool": tool, "args": args, "ms": round((time.perf_counter() - a) * 1000), "is_error": bool(res.is_error), "result": body})
                except Exception as e:                                   # a failing tool must not abort the recording
                    out["calls"].append({"title": title, "tool": tool, "args": args, "ms": round((time.perf_counter() - a) * 1000), "is_error": True, "result": f"{type(e).__name__}: {e}"})
    return out


async def _launcher_check(root: Path) -> dict:
    """Start the PLUGIN's own launcher in a bare environment (no venv, rag not on PATH, other cwd), as Claude Code does."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    launcher = root / "plugins/hybrid-rag/bin/rag-mcp"
    if not launcher.exists():
        return {"ok": False, "detail": "launcher missing"}
    t0 = time.perf_counter()
    p = StdioServerParameters(command=str(launcher), args=[], cwd=tempfile.gettempdir(), errlog=open(os.devnull, "w"),
                              env={"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "RAG_WS": "bench", "RAG_DATA": "data/synthetic/docs"})
    try:
        async with stdio_client(p) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = [t.name for t in (await s.list_tools()).tools]
        return {"ok": True, "ms": round((time.perf_counter() - t0) * 1000), "tools": tools, "env": "PATH=/usr/bin:/bin, no virtualenv, cwd=/tmp"}
    except Exception as e:
        return {"ok": False, "detail": f"{type(e).__name__}: {e}"}


def probe_apify() -> dict:
    """Unauthenticated initialize against the hosted Apify MCP server: documents why a token is required."""
    req = urllib.request.Request("https://mcp.apify.com/", method="POST", headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                                 data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "probe", "version": "1"}}}).encode())
    try:
        urllib.request.urlopen(req, timeout=20)
        return {"status": 200, "note": "server accepted an unauthenticated connection"}
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get("error_description", "")
        except Exception:
            msg = ""
        return {"status": e.code, "message": msg[:260]}
    except Exception as e:
        return {"status": None, "message": f"probe failed: {type(e).__name__}: {e}"}


def simulate_crawl() -> dict:
    """Runs the REAL crawl client code against a fake MCP session (no network) to show the files it writes."""
    from .crawl import crawl_with_session, items_to_markdown
    page = {"url": "https://clinic.example/fees", "metadata": {"title": "Clinic Fees"},
            "markdown": "## Fees\nThe no-show fee is $40. Cancel at least 24 hours before your visit.\n\n## Records\nA paper copy costs $0.25 per page."}

    class Fake:
        def __init__(self):
            self.calls = []

        async def list_tools(self):
            return N(tools=[N(name="search-actors"), N(name="apify-slash-website-content-crawler")])

        async def call_tool(self, name, args):
            self.calls.append((name, args))
            return N(is_error=False, content=[N(text=json.dumps([page, {"url": "https://clinic.example/tiny", "text": "x"}]))])
    f = Fake()
    items = asyncio.run(crawl_with_session(f, ["https://clinic.example"], 5))
    d = Path(tempfile.mkdtemp())
    files = items_to_markdown(items, d)
    return {"simulated": True, "tool_called": f.calls[0][0], "tool_args": f.calls[0][1], "pages_returned": len(items),
            "files": [{"name": p.name, "text": p.read_text()} for p in files], "dropped": "1 page under 80 characters"}


def capture_plugins(root: Path) -> dict:
    exe = shutil.which("claude")
    if not exe:
        return {"available": False}
    def run(*a):
        try:
            return _clean(subprocess.run([exe, "plugin", *a], capture_output=True, text=True, timeout=60, cwd=root).stdout)
        except Exception as e:
            return f"(failed: {e})"
    return {"available": True, "list": run("list"), "details": run("details", "hybrid-rag@hybrid-rag-local"),
            "validate_plugin": run("validate", "plugins/hybrid-rag"), "validate_marketplace": run("validate", "."),
            "claude_md_details": run("details", "claude-md-management@claude-plugins-official")}


def record(ws: str = "bench", data: str | None = "data/synthetic/docs", out_dir: Path | None = None, with_llm: bool | None = None, log=print) -> dict:
    root = Path.cwd()
    env = {k: v for k, v in os.environ.items() if k != "APIFY_TOKEN"}            # never let the demo spend Apify credits
    scen = [s for s in SCENARIOS if not (s[1] == "answer_kb" and not (with_llm if with_llm is not None else env.get("OPENROUTER_API_KEY")))]
    log(f"recording {len(scen)} MCP calls against `rag mcp` (stdio) ...")
    sess = asyncio.run(_session(ws, data, scen, env))
    log("probing Apify MCP (unauthenticated) ...")
    log("starting the plugin launcher from a bare environment ...")
    t = {"recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "workspace": ws, **sess, "launcher_check": asyncio.run(_launcher_check(root)), "apify_probe": probe_apify(), "apify_simulation": simulate_crawl(),
         "plugins": capture_plugins(root), "mcp_json": json.loads((root / ".mcp.json").read_text()) if (root / ".mcp.json").exists() else None,
         "plugin_manifest": json.loads((root / "plugins/hybrid-rag/.claude-plugin/plugin.json").read_text()) if (root / "plugins/hybrid-rag/.claude-plugin/plugin.json").exists() else None,
         "skills": [{"name": p.parent.name, "text": p.read_text()} for p in sorted((root / "plugins/hybrid-rag/skills").glob("*/SKILL.md"))],
         "commands": [{"name": p.stem, "text": p.read_text()} for p in sorted((root / "plugins/hybrid-rag/commands").glob("*.md"))]}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "transcript.json").write_text(json.dumps(t, indent=1, default=str))
    return t
