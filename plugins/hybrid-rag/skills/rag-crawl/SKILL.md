---
name: rag-crawl
description: Crawl a website into the RAG knowledge base using the Apify MCP server (apify/website-content-crawler), then ingest it. Use when the user wants to add web pages to the knowledge base.
---

# Crawl -> ingest

Needs an Apify account. The hosted Apify MCP server rejects unauthenticated connections: set `APIFY_TOKEN`
(https://console.apify.com/settings/integrations) or complete the OAuth prompt Claude Code shows.

1. Crawl with the **apify** MCP tool for `apify/website-content-crawler`
   (`startUrls`, `maxCrawlPages` small - start with 5, `crawlerType: cheerio`, `saveMarkdown: true`),
   **or** call the **hybrid-rag** tool `crawl_url` which does the same and writes Markdown for you.
2. Each page must become `data/crawled/<slug>.md` with YAML front matter:
   `doc_id, title, doc_type: web, audience, version, source_url` (see `src/hybrid_rag/crawl.py:items_to_markdown`).
3. Ingest into an isolated workspace, then re-run the golden set check:
   ```bash
   rag --ws web --data data/crawled ingest
   ```
4. Only crawl sites the user owns or is permitted to crawl; respect robots.txt and terms of service.
