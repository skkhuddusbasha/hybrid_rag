import json
import os
import stat
import subprocess
from pathlib import Path

from hybrid_rag.report import render_mcp
from hybrid_rag.theme import TABS

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "plugins" / "hybrid-rag" / "bin" / "rag-mcp"


def _transcript():
    return {"recorded_at": "t", "workspace": "bench", "server": {"name": "hybrid-rag", "startup_ms": 900}, "launcher_check": {"ok": True, "ms": 1200, "tools": ["a", "b"], "env": "bare"},
            "tools": [{"name": "kb_stats", "description": "d", "input_schema": {"properties": {}}}, {"name": "search_kb", "description": "d", "input_schema": {"properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}}],
            "calls": [{"title": "t1", "tool": "search_kb", "args": {"query": "q"}, "ms": 50, "is_error": False, "result": {"route": "answer", "spelling_fixes": [["a", "b"]], "org": "x", "timings_ms": {"total": 5.0}, "hits": []}},
                      {"title": "t2", "tool": "crawl_url", "args": {}, "ms": 5, "is_error": False, "result": {"error": "APIFY_TOKEN is not set"}}],
            "apify_probe": {"status": 401, "message": "token required"}, "apify_simulation": {"tool_called": "t", "tool_args": {}, "pages_returned": 2, "files": [{"name": "f.md", "text": "x"}], "dropped": "1"},
            "plugins": {"available": False}, "mcp_json": {"mcpServers": {"hybrid-rag": {"command": "x", "args": []}, "apify": {"type": "http", "url": "https://mcp.apify.com/", "headers": {"Authorization": "Bearer ${APIFY_TOKEN}"}}}},
            "skills": [{"name": "rag-search", "text": "---\nname: rag-search\ndescription: Search the KB\n---"}], "commands": []}


def test_mcp_page_renders_recorded_session():
    html = render_mcp(_transcript(), {"mcp-workflow": "AAAA"})
    for needle in ("data:image/png;base64,AAAA", "HTTP 401", "(no arguments)", "query: string, top_k: integer?", "Plugin launcher", "simulated", "APIFY_TOKEN is not set", "Search the KB"):
        assert needle in html, needle
    assert 'href="/mcp" class="on">MCP' in html and any(k == "mcp" for k, _, _ in TABS)


def test_launcher_is_executable_and_valid_bash():
    assert LAUNCHER.exists() and os.access(LAUNCHER, os.X_OK)
    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0
    assert json.loads((ROOT / "plugins/hybrid-rag/.mcp.json").read_text())["mcpServers"]["hybrid-rag"]["command"] == "${CLAUDE_PLUGIN_ROOT}/bin/rag-mcp"
    assert (ROOT / "plugins/hybrid-rag/README.md").exists()


def test_launcher_finds_rag_without_a_venv_and_fails_loudly_when_it_cannot(tmp_path):
    fake = tmp_path / "rag"
    fake.write_text('#!/usr/bin/env bash\necho "FAKE-RAG $@"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    ok = subprocess.run([str(LAUNCHER)], env={"PATH": "/usr/bin:/bin", "RAG_BIN": str(fake), "RAG_HOME": str(tmp_path)}, capture_output=True, text=True, cwd="/tmp")
    assert ok.returncode == 0 and ok.stdout.strip() == "FAKE-RAG mcp"                  # RAG_BIN wins, started with `mcp`
    bad = subprocess.run([str(LAUNCHER)], env={"PATH": "/usr/bin:/bin", "RAG_HOME": str(tmp_path)}, capture_output=True, text=True, cwd="/tmp")
    assert bad.returncode == 127 and "cannot find the 'rag' CLI" in bad.stderr           # clear failure, not a silent hang
