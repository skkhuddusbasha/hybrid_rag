---
description: Show knowledge-base size, tuned settings and the latest retrieval-triage verdict
allowed-tools: mcp__hybrid-rag__kb_stats, mcp__hybrid-rag__triage_report
---

Call the hybrid-rag MCP tools `kb_stats` and `triage_report` and summarise in five lines:
index size, graph size, which tuned parameters are active, the triage recommendation with its held-out test gain (and CI),
and the remaining failure classes. Flag anything stale or unapplied.
