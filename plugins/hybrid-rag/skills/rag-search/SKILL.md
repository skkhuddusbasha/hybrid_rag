---
name: rag-search
description: Search the healthcare knowledge base (hybrid dense + BM25 + graph retrieval) and answer from retrieved evidence. Use when the user asks a clinic policy, fee, hours, billing, insurance, records or portal question that the RAG knowledge base may cover.
---

# Search the knowledge base

1. Call the **hybrid-rag** MCP tool `search_kb` with the user's question (`audience` = `patient` unless they are staff).
2. Read `route`:
   - `emergency` → show the message verbatim, do nothing else.
   - `escalate` → say the knowledge base has no answer and offer a human agent. Do not answer from general knowledge.
   - `answer` → answer **only** from `hits[].text`; quote fees, hours, doses and day-counts exactly; cite as `[title - section]`.
3. If `spelling_fixes` is non-empty, mention what was corrected (e.g. "Rievrside → Riverside") so the user can object.
4. Use `answer_kb` only when the user wants a ready-made cited answer and an LLM key is configured.

Never invent facts that are not in `hits`. Never ask for personal identifiers.
