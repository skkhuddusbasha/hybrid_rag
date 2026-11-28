"""Renders docs/workflow.png, docs/claude-md-workflow.png, docs/banner.png (HTML -> headless Chrome).
Colours: validated categorical slots (scripts via dataviz validator): blue/aqua/orange/violet/green; text stays in ink."""
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("docs"); OUT.mkdir(exist_ok=True)
C = {"data": "#257de0", "index": "#00b894", "query": "#f47230", "quality": "#6a4ce2", "ui": "#008a17"}
BASE = """
*{box-sizing:border-box;margin:0}body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#f9f9f9;color:#191919;-webkit-font-smoothing:antialiased}
.sec{color:#666}.card{background:#fff;border:1px solid rgba(11,11,11,.10);border-radius:14px}
h1{font-size:34px;letter-spacing:-.02em}h2{font-size:15px;letter-spacing:.06em;text-transform:uppercase}
.chip{display:inline-block;border-radius:999px;padding:3px 11px;font-size:13px;font-weight:600;background:#efefef;color:#333}
"""


def box(title, sub="", color="#257de0", w=None, mono=False):
    st = f"width:{w}px;" if w else ""
    return (f'<div class="card node" style="{st}border-left:6px solid {color}"><b>{title}</b>'
            + (f'<div class="sec sub{" mono" if mono else ""}">{sub}</div>' if sub else "") + "</div>")


ARROW = '<div class="arrow"><svg width="34" height="20" viewBox="0 0 34 20"><path d="M2 10h26M21 3l8 7-8 7" fill="none" stroke="#9c9c9c" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg></div>'


def lane(num, title, color, body, note=""):
    return (f'<section class="lane"><div class="lh"><span class="num" style="background:{color}">{num}</span><h2>{title}</h2>'
            f'<div class="sec lnote">{note}</div></div><div class="row">{body}</div></section>')


DOWN = '<div class="down"><svg width="22" height="20" viewBox="0 0 22 20"><path d="M11 2v13M5 10l6 7 6-7" fill="none" stroke="#b0b0b0" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg></div>'


def workflow():
    row = lambda *xs: ARROW.join(xs)
    lanes = [
        lane(1, "Ingest", C["data"], row(
            '<div class="card node" style="border-left:6px solid #257de0;min-width:250px"><b>Sources</b><div class="chips">'
            '<span class="chip">Apify crawl (MCP)</span><span class="chip">PDF + scans (OCR)</span><span class="chip">HTML</span><span class="chip">CSV FAQ</span><span class="chip">Markdown</span><span class="chip">Images</span></div></div>',
            box("Extract", "text layer · local OCR · table→key:value", C["data"]), box("Entities", "regex + gazetteer", C["data"]),
            box("Semantic + entity chunking", "heading cuts · similarity drops · entity continuity", C["data"]),
            box("Sub-word tokens", "WordPiece sizes · BM25 medical tokens", C["data"]), box("Embeddings", "BGE-small text · CLIP image", C["data"])),
            "5.7 docs/s · embedding is 63% of time (CPU)"),
        lane(2, "Dual index", C["index"],
             box("Vector DB · Qdrant", "dense HNSW · sparse BM25 (IDF) · image vector · payload filters", C["index"], 520) + box("Knowledge graph", "doc ─ chunk ─ entity · co-occurrence · personalised PageRank", C["index"], 520),
             "hybrid = vector + graph, built in one pass"),
        lane(3, "Query", C["query"], row(
            box("Question", "patient / staff", C["query"]), box("Emergency rules", "911 / 988 before anything else", C["query"]),
            box("Spell fix + org link", "Rievrside → Riverside", C["query"]),
            box("4 channels", "dense · BM25 · graph · CLIP image", C["query"]), box("RRF fusion", "weighted reciprocal rank", C["query"]),
            box("Rerank + dedupe", "cross-encoder · parent section · threshold", C["query"]), box("LLM answer", "OpenRouter stream · [1] citations", C["query"])),
            "retrieval p50 348 ms · first token p50 0.87 s · end-to-end 1.16 s"),
        lane(4, "Quality loop · retrieval triage agent", C["quality"], row(
            box("Golden set", "269 queries · 6 categories · group split", C["quality"]), box("Triage", "8 failure classes with per-stage evidence", C["quality"]),
            box("Hypotheses → sweeps", "structure ablation + 10 parameters", C["quality"]),
            box("Held-out confirm", "paired bootstrap CI · ≥3 queries net", C["quality"]), box("tuned.json", "auto-loaded by the live pipeline", C["quality"])),
            "held-out Hit@1 96.2% → 100% (J +0.024, CI [+0.005, +0.050]) · tuned.json feeds lane 3"),
        lane(5, "Interfaces", C["ui"],
             box("MCP server  ·  rag mcp", "search_kb · answer_kb · kb_stats · triage_report · crawl_url", C["ui"], 430)
             + box("Claude Code plugin  ·  hybrid-rag", "4 skills · 2 MCP servers (RAG + Apify)", C["ui"], 380)
             + box("Inspector UI", "/ · /ask · /bench · /tune · /workflow", C["ui"], 330)
             + box("claude-md-management", "audits & maintains CLAUDE.md", C["ui"], 300),
             "tool access for Claude Code · human review in the browser"),
    ]
    css = BASE + """
    body{width:1800px;padding:44px 52px 36px}.head{display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:26px}
    .head p{font-size:16px;margin-top:6px}.down{display:grid;place-items:center;height:20px}.lane{margin:0;padding:16px 18px 18px;background:#f1f3f5;border-radius:18px}
    .lh{display:flex;align-items:center;gap:12px;margin-bottom:12px}.num{width:28px;height:28px;border-radius:50%;color:#fff;font-weight:700;display:grid;place-items:center;font-size:14px}
    .lnote{margin-left:auto;font-size:14px}.row{display:flex;align-items:stretch;gap:0}.node{padding:13px 16px;font-size:15.5px;min-width:150px;flex:1}
    .sub{font-size:12.8px;margin-top:5px;line-height:1.4}.arrow{display:grid;place-items:center;padding:0 3px}.chips{margin-top:8px;display:flex;flex-wrap:wrap;gap:5px}
    .chip{font-size:12px;padding:2px 9px}.foot{display:flex;gap:22px;font-size:13.5px;margin-top:8px;color:#666}.foot i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
    """
    html = f"""<html><head><meta charset=utf-8><style>{css}</style></head><body>
    <div class="head"><div><h1>Hybrid RAG for healthcare support · end-to-end workflow</h1><p class="sec">Crawl and ingest → dual index → hybrid retrieval → measured, self-triaging quality loop → MCP + Claude Code plugin</p></div>
    <div class="chip" style="font-size:14px">numbers from this repo's own benchmarks</div></div>
    {DOWN.join(lanes)}
    <div class="foot">{''.join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c in [("ingest", C["data"]), ("index", C["index"]), ("query", C["query"]), ("quality loop", C["quality"]), ("interfaces", C["ui"])])}
    <span style="margin-left:auto">Apify MCP needs APIFY_TOKEN · LLM via OPENROUTER_API_KEY or a local OpenAI-compatible server · all retrieval runs locally</span></div></body></html>"""
    return html, (1900, 1215)


def claude_md():
    crit = [("Commands / workflows", 0, 18, 20), ("Architecture clarity", 0, 17, 20), ("Non-obvious patterns", 0, 15, 15),
            ("Conciseness", 0, 13, 15), ("Currency", 0, 15, 15), ("Actionability", 0, 14, 15)]
    bars = "".join(f'<div class="crit"><span>{n}</span><div class="track"><div class="fill" style="width:{100 * a / m:.0f}%"></div></div><b>{a}/{m}</b></div>' for n, b, a, m in crit)
    phases = [("1", "Discovery", "find CLAUDE.md / .claude.local.md", "found 0 files"), ("2", "Assess", "6-criterion rubric, A–F", "baseline 0 / 100 · F"),
              ("3", "Report", "always BEFORE any edit", "quality report shown"), ("4", "Propose", "targeted additions, shown as diffs", "10 commands · 9 gotchas"),
              ("5", "Apply", "after approval (Edit tool)", "CLAUDE.md written")]
    ph = ARROW.join(f'<div class="card ph"><span class="n">{n}</span><b>{t}</b><div class="sec">{d}</div><div class="res">{r}</div></div>' for n, t, d, r in phases)
    css = BASE + """
    body{width:1700px;padding:44px 52px 40px}.flow{display:flex;align-items:stretch;margin:26px 0}.ph{flex:1;padding:16px 18px;position:relative}
    .ph .n{position:absolute;top:-13px;left:14px;background:#6a4ce2;color:#fff;border-radius:50%;width:26px;height:26px;display:grid;place-items:center;font-weight:700;font-size:13px}
    .ph b{font-size:19px;display:block;margin-top:6px}.ph .sec{font-size:13.5px;margin:4px 0 12px}.res{font-size:13.5px;font-weight:600;color:#006c10;background:#e8f4ea;border-radius:8px;padding:6px 9px}
    .arrow{display:grid;place-items:center;padding:0 4px}.cols{display:grid;grid-template-columns:1fr 1.15fr;gap:22px}.panel{padding:22px 24px}
    .crit{display:grid;grid-template-columns:190px 1fr 56px;align-items:center;gap:12px;margin:11px 0;font-size:14.5px}.track{height:10px;background:#e7e7e7;border-radius:5px;overflow:hidden}
    .fill{height:100%;background:#257de0;border-radius:5px}.big{font-size:56px;font-weight:700;letter-spacing:-.03em;line-height:1}.grade{font-size:22px;font-weight:700;color:#006c10}
    pre{font:13px/1.55 ui-monospace,Menlo,monospace;background:#fbfcfd;border:1px solid #e7e7e7;border-radius:10px;padding:13px 15px;white-space:pre-wrap;margin-top:10px}
    .add{color:#006c10;background:#e8f4ea}.tag{font-size:12.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:#6a4ce2}
    li{margin:6px 0 6px 18px;font-size:14.5px}.loop{border:2px dashed #6a4ce2;border-radius:14px;padding:16px 20px;margin-top:20px;display:flex;gap:28px;align-items:flex-start}
    """
    html = f"""<html><head><meta charset=utf-8><style>{css}</style></head><body>
    <h1>claude-md-management · the workflow, run on this project</h1>
    <p class="sec" style="margin-top:6px;font-size:16px">claude-md-management@claude-plugins-official · skills <b>claude-md-improver</b> and <b>revise-claude-md</b> · phases and rubric are the plugin's own</p>
    <div class="flow">{ph}</div>
    <div class="cols"><div class="card panel"><div class="tag">Before → after (rubric: 100 pts)</div>
      <div style="display:flex;align-items:baseline;gap:14px;margin:12px 0 10px"><span class="big" style="color:#c62828">0</span><span style="font-size:28px;color:#9c9c9c">→</span><span class="big">92</span><span class="grade">Grade A</span></div>
      {bars}<p class="sec" style="font-size:12.5px;margin-top:10px">Self-assessed against the plugin's rubric; currency is mechanically checked by tests/test_mcp_plugin.py (every path and rag command exists).</p></div>
      <div class="card panel"><div class="tag">Phase 4 · what the diff added (excerpt)</div>
      <pre class="add">+ ## Gotchas
+ - Embedded Qdrant allows ONE process per folder: stop `rag serve` / `rag mcp`
+   before `ingest`, `tune`, `bench` on the same `--ws`.
+ - Regenerating `data/synthetic` invalidates the index and golden labels.
+   `bench` refuses stale data (fingerprint).
+ - Do not `pkill -f "rag ..."`: it matches your own shell.
+ - Apify MCP returns 401 without `Authorization: Bearer $APIFY_TOKEN`.
+ - Triage agent: accept a change only if dev ΔJ ≥ 0.003 AND ≥ 3 queries
+   net improve; judge by the held-out test CI, never dev.</pre>
      <div class="loop"><div><div class="tag">/revise-claude-md</div><b style="font-size:16px">keeps it current</b><div class="sec" style="font-size:13.5px;margin-top:4px">reflect → find files → draft one-liners → show diff → apply with approval</div></div>
      <ul><li>commands discovered this session</li><li>gotchas hit (lock, stale index, 401)</li><li>one line per concept; no one-offs</li></ul></div></div></div></body></html>"""
    return html, (1800, 860)


def banner():
    tiles = [("100%", "held-out Hit@1", "after the triage agent"), ("348 ms", "retrieval p50", "local, 4 CPU cores"), ("0.87 s", "LLM first token p50", "streamed via OpenRouter"),
             ("5.7 / s", "docs ingested", "incl. OCR-capable extraction"), ("52", "tests passing", "simulator == live pipeline")]
    t = "".join(f'<div class="tile"><b>{a}</b><span>{b}</span><i>{c}</i></div>' for a, b, c in tiles)
    css = BASE + """
    body{width:1800px;height:430px;padding:56px 64px;background:linear-gradient(120deg,#0e3d7e 0%,#1757ac 45%,#257de0 100%);color:#fff;position:relative;overflow:hidden}
    body:before{content:"";position:absolute;right:-120px;top:-160px;width:560px;height:560px;border-radius:50%;background:rgba(255,255,255,.07)}
    body:after{content:"";position:absolute;right:160px;bottom:-250px;width:420px;height:420px;border-radius:50%;background:rgba(0,184,148,.22)}
    h1{font-size:52px;letter-spacing:-.03em;position:relative}p{font-size:21px;margin-top:12px;opacity:.9;position:relative;max-width:1100px}
    .tiles{display:flex;gap:18px;margin-top:44px;position:relative}.tile{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.22);border-radius:16px;padding:18px 22px;min-width:225px;backdrop-filter:blur(2px)}
    .tile b{font-size:40px;display:block;letter-spacing:-.02em}.tile span{font-size:16px;font-weight:600}.tile i{display:block;font-style:normal;font-size:13px;opacity:.75;margin-top:2px}
    .tags{margin-top:20px;position:relative;display:flex;gap:8px}.tags .chip{background:rgba(255,255,255,.16);color:#fff;font-size:14px}"""
    html = f"""<html><head><meta charset=utf-8><style>{css}</style></head><body><h1>Hybrid RAG for Healthcare Support</h1>
    <p>Dense + BM25 + knowledge-graph + image retrieval, a self-triaging quality loop, an MCP server and a Claude Code plugin, with every pipeline stage visible in the browser.</p>
    <div class="tiles">{t}</div></body></html>"""
    return html, (1800, 430)


def mcp_flow():
    """MCP + plugin workflow. Latencies/outcomes come from the recorded session (workspaces/bench/mcp/transcript.json)."""
    tp = Path("workspaces/bench/mcp/transcript.json")
    t = json.loads(tp.read_text()) if tp.exists() else {"calls": [], "apify_probe": {"status": "?"}}
    calls = t["calls"]
    mx = max([c["ms"] for c in calls] or [1])

    def tone(c):
        r = c["result"]
        if c["is_error"]:
            return "#ec4647"
        if isinstance(r, dict) and r.get("route") == "emergency":
            return "#ec4647"
        if isinstance(r, dict) and (r.get("route") == "escalate" or r.get("error")):
            return "#f2a600"
        return "#008a17"
    col = lambda title, items, color: (f'<div class="col"><div class="ct" style="color:{color}">{title}</div>' + "".join(items) + "</div>")
    nd = lambda b, s, color, extra="": f'<div class="card nd" style="border-left:6px solid {color}"><b>{b}</b><div class="sec s">{s}</div>{extra}</div>'
    SHORT = ["typo repaired + clinic linked", "paraphrase, no shared words", "staff-only audience", "emergency rules first", "out-of-scope refused",
             "index + tuned settings", "triage-agent verdict", "cited LLM answer", "no Apify token → clear error"]
    lab = lambda i, c: SHORT[i] if len(calls) == len(SHORT) else c["title"][:30]
    tl = "".join(
        f'<div class="tc"><div class="tbar"><i style="height:{max(6, 92 * (c["ms"] / mx) ** 0.5):.0f}px;background:{tone(c)}"></i></div><b>{c["tool"]}</b><span>{c["ms"]} ms</span>'
        f'<em>{lab(i, c)}</em></div>' for i, c in enumerate(calls))
    css = BASE + """
    body{width:1900px;padding:44px 52px 36px}.head{margin-bottom:22px}.head p{font-size:16px;margin-top:6px}
    .grid{display:grid;grid-template-columns:1fr 34px 1.1fr 34px 1.25fr 34px 1.25fr 34px 1.15fr;align-items:stretch}.col{display:flex;flex-direction:column;gap:12px;justify-content:flex-start}
    .ct{font-size:13px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;margin-bottom:2px}.nd{padding:13px 15px;font-size:15px}.s{font-size:12.6px;margin-top:4px;line-height:1.45}
    .ar{display:grid;place-items:start center;padding-top:62px}.pill{display:inline-block;font-size:11.5px;font-weight:700;border-radius:999px;padding:2px 9px;margin-top:7px}
    .ok{background:#e8f4ea;color:#006c10}.warn{background:#fff3d6;color:#8a5a00}.bad{background:#fdeceb;color:#b3261e}
    .tlw{margin-top:26px;padding:18px 22px}.tl{display:flex;gap:10px;align-items:flex-start;margin-top:12px}.tc{flex:1;display:flex;flex-direction:column;gap:2px;font-size:12.5px;min-width:0}
    .tbar{height:96px;display:flex;align-items:flex-end}.tbar i{display:block;width:100%;border-radius:6px 6px 0 0}.tc b{font-size:13px;margin-top:6px}.tc span{color:#666}.tc em{font-style:normal;color:#666;font-size:11.5px;line-height:1.3}
    .foot{display:flex;gap:22px;font-size:13px;margin-top:12px;color:#666}.foot i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px}
    """
    ap = t["apify_probe"]["status"]
    html = f"""<html><head><meta charset=utf-8><style>{css}</style></head><body>
    <div class="head"><h1>MCP + Claude Code plugin · how it works out</h1><p class="sec">One plugin wires Claude Code to two MCP servers: our RAG over stdio, and Apify over HTTP for web crawling. Timeline below is a real recorded session.</p></div>
    <div class="grid">
      {col("You", [nd("Claude Code", "asks a clinic question or says 'crawl this site'", "#257de0"), nd("claude-md-management", "audits CLAUDE.md so each session starts with known gotchas", "#6a4ce2")], "#257de0")}
      <div class="ar">{ARROW}</div>
      {col("Plugin · hybrid-rag", [nd("skills", "rag-search · rag-triage · rag-crawl", "#008a17"), nd("/rag-status", "index size, tuned settings, triage verdict", "#008a17"), nd(".mcp.json + bin/rag-mcp", "launcher finds the venv itself (Claude Code does not activate one)", "#008a17")], "#008a17")}
      <div class="ar">{ARROW}</div>
      {col("MCP servers", [nd("hybrid-rag · stdio", "search_kb · answer_kb · kb_stats · triage_report · crawl_url", "#00b894", '<span class="pill ok">connected, 5 tools</span>'),
                            nd("apify · HTTP + Bearer", "https://mcp.apify.com · needs APIFY_TOKEN", "#f47230", f'<span class="pill warn">HTTP {ap} without a token</span>')], "#00b894")}
      <div class="ar">{ARROW}</div>
      {col("Backends", [nd("Hybrid RAG", "spell fix · dense + BM25 + graph · RRF · rerank · LLM", "#257de0", '<span class="pill ok">run for real</span>'),
                         nd("website-content-crawler", "Apify Actor → pages as Markdown", "#f47230", '<span class="pill warn">simulated, not live</span>')], "#257de0")}
      <div class="ar">{ARROW}</div>
      {col("Results", [nd("Cited answer or a refusal", "emergency / escalate / answer routes", "#6a4ce2"), nd("data/crawled/*.md", "then: rag --ws web --data data/crawled ingest", "#6a4ce2")], "#6a4ce2")}
    </div>
    <div class="card tlw"><h2 style="color:#666">Recorded session · tools/call latency (bar height ∝ √ms) · colour = outcome</h2><div class="tl">{tl}</div>
      <div class="foot"><span><i style="background:#008a17"></i>data returned</span><span><i style="background:#f2a600"></i>refused / clear error returned as data</span><span><i style="background:#ec4647"></i>emergency route</span>
      <span style="margin-left:auto">first call is cold: it loads the models inside the server process</span></div></div></body></html>"""
    return html, (1900, 800)


def render(name, html_size):
    html, (w, h) = html_size
    src = OUT / f".{name}.html"
    src.write_text(html)
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                    "--force-device-scale-factor=2", f"--screenshot={OUT / (name + '.png')}", f"file://{src.resolve()}"], check=True, capture_output=True)
    src.unlink()
    print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    for n, f in (("workflow", workflow), ("claude-md-workflow", claude_md), ("mcp-workflow", mcp_flow), ("banner", banner)):
        render(n, f())
