"""Web crawl through the Apify MCP server (https://mcp.apify.com) -> Markdown files the pipeline can ingest.

Auth: the hosted server answers 401 until it receives `Authorization: Bearer <APIFY_TOKEN>`
(create one at https://console.apify.com/settings/integrations). The token is read from the environment only.

Flow:  connect (streamable HTTP) -> list_tools -> pick the crawler tool -> call it -> parse dataset items
       -> one Markdown file per page with YAML front matter (doc_id, title, source_url, crawled_at ...).
The tool is chosen from what the server actually advertises, so a rename on Apify's side degrades to a clear
error listing the available tools instead of a silent failure.
"""
import asyncio
import json
import os
import re
import time
from pathlib import Path

import yaml

APIFY_MCP_URL = "https://mcp.apify.com/"
ACTOR = "apify/website-content-crawler"
TOOL_CANDIDATES = ("apify-slash-website-content-crawler", "apify/website-content-crawler", ACTOR)


class CrawlError(RuntimeError):
    pass


def actor_input(urls: list[str], max_pages: int, depth: int = 1) -> dict:
    return {"startUrls": [{"url": u} for u in urls], "maxCrawlPages": max_pages, "maxCrawlDepth": depth,
            "crawlerType": "cheerio", "saveMarkdown": True, "removeCookieWarnings": True}


def _pick_tool(tools) -> tuple[str, bool]:
    """-> (tool name, is_generic_call_actor)."""
    names = [t.name for t in tools]
    for c in TOOL_CANDIDATES:
        if c in names:
            return c, False
    if "call-actor" in names:
        return "call-actor", True
    raise CrawlError(f"Apify MCP exposes no crawler tool. Available: {names}")


def parse_items(result) -> list[dict]:
    """Tool result -> list of crawled page dicts ({url, markdown|text, metadata.title})."""
    if getattr(result, "is_error", False) or getattr(result, "isError", False):
        raise CrawlError("Apify tool error: " + " ".join(getattr(b, "text", "") for b in result.content)[:400])
    items: list[dict] = []
    for block in result.content:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = data.get("items") or data.get("results") or [data]
        items += [d for d in data if isinstance(d, dict)]
    return items


async def crawl_with_session(session, urls: list[str], max_pages: int = 10, depth: int = 1) -> list[dict]:
    """Runs on any object exposing list_tools()/call_tool() - the real ClientSession or a test double."""
    tools = (await session.list_tools()).tools
    name, generic = _pick_tool(tools)
    args = {"actor": ACTOR, "input": actor_input(urls, max_pages, depth)} if generic else actor_input(urls, max_pages, depth)
    return parse_items(await session.call_tool(name, args))


async def _crawl(urls, max_pages, depth, token, base_url) -> list[dict]:
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    http = httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=httpx2.Timeout(60, read=900))
    async with http:
        async with streamable_http_client(f"{base_url}?tools={ACTOR}", http_client=http) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return await crawl_with_session(s, urls, max_pages, depth)


def crawl(urls: list[str], max_pages: int = 10, depth: int = 1, token: str | None = None, base_url: str = APIFY_MCP_URL) -> list[dict]:
    token = token or os.getenv("APIFY_TOKEN")
    if not token:
        raise CrawlError("APIFY_TOKEN is not set. Create a token at https://console.apify.com/settings/integrations "
                         "and export APIFY_TOKEN (the Apify MCP server rejects unauthenticated connections with 401).")
    try:
        return asyncio.run(_crawl(urls, max_pages, depth, token, base_url))
    except BaseExceptionGroup as e:                      # anyio task-group wrapper -> readable message
        raise CrawlError("; ".join(f"{type(x).__name__}: {x}" for x in e.exceptions)) from e


# ------------------------------------------------------------------ items -> ingestible markdown
def slug(url: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"^https?://(www\.)?", "", url.lower())).strip("-")[:80] or "page"


def items_to_markdown(items: list[dict], out_dir: Path, audience: str = "patient", doc_type: str = "web", min_chars: int = 80) -> list[Path]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    seen, written = set(), []
    for it in items:
        url = it.get("url") or (it.get("metadata") or {}).get("canonicalUrl") or ""
        body = (it.get("markdown") or it.get("text") or "").strip()
        if not url or url in seen or len(body) < min_chars:
            continue
        seen.add(url)
        title = ((it.get("metadata") or {}).get("title") or it.get("title") or url).strip()
        meta = {"doc_id": f"web-{slug(url)}", "title": title, "doc_type": doc_type, "audience": audience, "version": "1",
                "effective_date": time.strftime("%Y-%m-%d"), "source": "apify website-content-crawler", "source_url": url,
                "crawled_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if not re.match(r"^\s*#\s", body):
            body = f"# {title}\n\n{body}"
        p = out_dir / f"{meta['doc_id']}.md"
        p.write_text(f"---\n{yaml.safe_dump(meta, sort_keys=False)}---\n{body}\n", encoding="utf-8")
        written.append(p)
    return written
