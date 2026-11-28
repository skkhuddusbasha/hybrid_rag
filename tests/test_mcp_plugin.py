import asyncio
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as N

import pytest
import yaml

from hybrid_rag.crawl import CrawlError, crawl, crawl_with_session, items_to_markdown, parse_items, slug
from hybrid_rag.extract import extract

ROOT = Path(__file__).resolve().parent.parent
PAGE = {"url": "https://clinic.example/fees", "markdown": "## Fees\nThe no-show fee is $40 at the clinic. " * 4, "metadata": {"title": "Clinic Fees"}}


class FakeSession:
    def __init__(self, names, payload=None, error=False):
        self.names, self.calls, self.payload, self.error = names, [], payload or [PAGE, {"url": "https://clinic.example/tiny", "text": "x"}], error

    async def list_tools(self):
        return N(tools=[N(name=n) for n in self.names])

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        return N(is_error=self.error, content=[N(text=json.dumps(self.payload))])


def test_crawl_picks_dedicated_tool_then_generic_call_actor():
    a = FakeSession(["search-actors", "apify-slash-website-content-crawler"])
    asyncio.run(crawl_with_session(a, ["https://clinic.example"], 3))
    assert a.calls[0][0] == "apify-slash-website-content-crawler" and a.calls[0][1]["maxCrawlPages"] == 3
    b = FakeSession(["call-actor"])
    asyncio.run(crawl_with_session(b, ["https://clinic.example"]))
    assert b.calls[0][0] == "call-actor" and b.calls[0][1]["actor"] == "apify/website-content-crawler" and "startUrls" in b.calls[0][1]["input"]


def test_crawl_errors_are_explicit():
    with pytest.raises(CrawlError, match="Available"):
        asyncio.run(crawl_with_session(FakeSession(["x"]), ["u"]))
    with pytest.raises(CrawlError, match="tool error"):
        asyncio.run(crawl_with_session(FakeSession(["call-actor"], error=True), ["u"]))
    os.environ.pop("APIFY_TOKEN", None)
    with pytest.raises(CrawlError, match="APIFY_TOKEN"):
        crawl(["https://x"])


def test_items_become_ingestible_markdown(tmp_path):
    items = parse_items(N(is_error=False, content=[N(text=json.dumps({"items": [PAGE, PAGE, {"url": "https://a/b", "text": "tiny"}]}))]))
    files = items_to_markdown(items, tmp_path)
    assert [f.name for f in files] == ["web-clinic-example-fees.md"]          # duplicate + tiny page dropped
    ex = extract(files[0])                                                      # the normal pipeline reads it unchanged
    assert ex.meta["doc_id"] == "web-clinic-example-fees" and ex.meta["source_url"] == PAGE["url"] and ex.text.startswith("# Clinic Fees")
    assert slug("https://www.Example.com/a b?x=1") == "example-com-a-b-x-1"


# ---------------- plugin + MCP manifests
def test_plugin_manifests_are_consistent():
    plug = ROOT / "plugins" / "hybrid-rag"
    meta = json.loads((plug / ".claude-plugin" / "plugin.json").read_text())
    assert meta["name"] == "hybrid-rag" and meta["privacyPolicyUrl"].startswith("https://")
    mkt = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert mkt["plugins"][0]["name"] == "hybrid-rag" and (ROOT / mkt["plugins"][0]["source"]).is_dir()
    for f in (plug / ".mcp.json", ROOT / ".mcp.json"):
        servers = json.loads(f.read_text())["mcpServers"]
        assert set(servers) == {"hybrid-rag", "apify"} and servers["apify"]["url"].startswith("https://mcp.apify.com/")
        assert "${APIFY_TOKEN}" in servers["apify"]["headers"]["Authorization"] and "sk-" not in f.read_text()   # secrets only via env
    for sk in (plug / "skills").glob("*/SKILL.md"):
        fm = yaml.safe_load(sk.read_text().split("---")[1])
        assert fm["name"] == sk.parent.name and len(fm["description"]) > 40


def test_claude_md_references_exist():
    """The CLAUDE.md we keep must not rot: every `path` and `rag <cmd>` it mentions must exist."""
    text = (ROOT / "CLAUDE.md").read_text()
    runtime = {"data/crawled"}                       # created by `rag crawl`, not shipped
    for path in set(re.findall(r"`((?:src|tests|scripts|plugins|docs|data)/[\w./-]+)`", text)) - runtime:
        assert (ROOT / path.rstrip("/")).exists(), path
    from hybrid_rag.cli import main  # noqa: F401
    cmds = set(re.findall(r"\brag (?:--ws \w+ )?(?:--data \S+ )?(ingest|search|ask|serve|bench|tune|golden|crawl|mcp|report)\b", text))
    assert {"ingest", "tune", "golden", "serve", "mcp"} <= cmds


# ---------------- the MCP server over a real stdio client
@pytest.mark.slow
@pytest.mark.skipif(not (ROOT / "workspaces" / "bench" / "qdrant").exists(), reason="needs the bench workspace (rag --ws bench ingest)")
def test_mcp_server_over_stdio():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        env = {**os.environ, "RAG_WS": "bench", "RAG_DATA": "data/synthetic/docs"}
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "hybrid_rag.mcp_server"], env=env, cwd=str(ROOT))) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                d = json.loads((await s.call_tool("search_kb", {"query": "password reset link at Rievrside Clinic", "top_k": 1})).content[0].text)
                e = json.loads((await s.call_tool("search_kb", {"query": "I have chest pain"})).content[0].text)
                return names, d, e
    names, d, e = asyncio.run(go())
    assert names == {"search_kb", "answer_kb", "kb_stats", "triage_report", "crawl_url"}
    assert d["route"] == "answer" and d["org"] == "riverside" and d["hits"][0]["doc_id"].startswith("riverside")
    assert e["route"] == "emergency"


@pytest.mark.slow
@pytest.mark.skipif(not (ROOT / "workspaces" / "bench" / "qdrant").exists(), reason="needs the bench workspace")
def test_mcp_lock_conflict_is_actionable_data():
    """Another process holding the embedded-Qdrant folder must yield {"error": ...} the model can act on, not an opaque failure."""
    import subprocess
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    holder = subprocess.Popen([sys.executable, "-c", "from qdrant_client import QdrantClient; import time; c=QdrantClient(path='workspaces/bench/qdrant'); print('LOCKED', flush=True); time.sleep(90)"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=str(ROOT))
    try:
        assert holder.stdout.readline().strip() == "LOCKED"

        async def go():
            env = {**os.environ, "RAG_WS": "bench", "RAG_DATA": "data/synthetic/docs"}
            p = StdioServerParameters(command=sys.executable, args=["-m", "hybrid_rag.mcp_server"], env=env, cwd=str(ROOT), errlog=open(os.devnull, "w"))
            async with stdio_client(p) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    return json.loads((await s.call_tool("kb_stats", {})).content[0].text)
        out = asyncio.run(go())
    finally:
        holder.kill()
    assert "locked by another process" in out["error"] and "rag serve" in out["error"]
