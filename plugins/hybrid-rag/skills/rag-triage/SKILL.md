---
name: rag-triage
description: Diagnose and improve RAG retrieval quality with the retrieval triage agent - golden set, failure classification, hyper-parameter sweeps, held-out confirmation. Use when the user asks why retrieval is wrong, wants to tune retrieval, or asks about the golden set.
---

# Retrieval triage agent

Read the current verdict first: call the **hybrid-rag** MCP tool `triage_report`.

To (re)run the agent from a shell:
```bash
rag --ws bench --data data/synthetic/docs golden          # build + validate + split the golden set
rag --ws bench --data data/synthetic/docs tune --apply    # diagnose -> hypothesise -> sweep -> confirm on held-out test
```
Interpret the report like this:
- **Failure classes** say which stage lost the gold chunk: `RECALL_MISS`, `FUSION_LOSS`, `NEAR_DUPLICATE`, `RANK_ORDER`, `THRESHOLD_ABSTAIN`, `OOS_FALSE_ACCEPT`, `LABEL_ERROR`.
- A change is real only if the **held-out test** CI excludes 0 and it fixed >= 3 queries net. Dev-only gains are overfitting.
- `LABEL_ERROR` means fix the golden set, not the parameters.
- Re-run `golden` after any re-ingest: a stale index invalidates the labels (the bench refuses to run on stale data).

The HTML report is served at `/tune` by `rag serve`.
