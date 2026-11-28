"""Benchmark: throughput, first-token latency, WER, retrieval quality - all measured, none estimated.

 ingestion   docs/s, chunks/s, sub-word tokens/s, per-stage seconds       (from the ingest trace)
 extraction  corpus WER of extracted text vs the generator's ground truth  (text-layer PDFs, HTML, CSV, MD)
 retrieval   per-stage latency p50/p95, sequential QPS, Hit@1 / Hit@5 / MRR, key-fact context recall
 generation  TTFT, total latency, decode tokens/s, answer WER vs reference, key-fact accuracy, citations
 end-to-end  first-token latency = retrieval + LLM TTFT
"""
import json
import os
import re
import platform
import time
from pathlib import Path

from .config import Config
from .extract import discover, extract
from .metrics import normalize, summary, wer
from .pipeline import Agent


def bench_extraction(cfg: Config, truth_dir: Path, scans_dir: Path | None = None) -> dict:
    per_doc, by_fmt, ocr_t, ocr_pages = [], {}, 0.0, 0
    files = discover(cfg.data_dir) + (discover(scans_dir) if scans_dir and scans_dir.exists() else [])
    if scans_dir and scans_dir.exists():                 # warm the OCR engine so model load is not timed
        from .extract import _ocr_engine
        _ocr_engine()
    for p in files:
        t = truth_dir / f"{p.name}.txt"
        if not t.exists():
            continue
        t0 = time.perf_counter(); ex = extract(p); dt = time.perf_counter() - t0
        ocr = "OCR" in ex.extractor
        label = ("scan " + p.stem.rsplit("-", 1)[-1]) if ocr else ex.fmt
        if ocr:
            ocr_t += dt; ocr_pages += 1
        ref, hyp = normalize(t.read_text()), normalize(ex.text)
        r = wer(ref, hyp)
        per_doc.append({"file": p.name, "fmt": label, **r, "ref": t.read_text(), "hyp": ex.text})
        agg = by_fmt.setdefault(label, {"S": 0, "D": 0, "I": 0, "N": 0, "docs": 0})
        for k in "SDIN":
            agg[k] += r[k]
        agg["docs"] += 1
    for a in by_fmt.values():
        a["wer"] = (a["S"] + a["D"] + a["I"]) / a["N"] if a["N"] else 0
    tot = {k: sum(a[k] for a in by_fmt.values()) for k in "SDIN"}
    per_doc.sort(key=lambda d: -d["wer"])
    return {"corpus_wer": (tot["S"] + tot["D"] + tot["I"]) / tot["N"] if tot["N"] else 0, **tot, "docs": len(per_doc),
            "ocr_pages_per_s": round(ocr_pages / ocr_t, 2) if ocr_t else None,
            "by_format": by_fmt, "worst": per_doc[:3], "per_doc": [{k: v for k, v in d.items() if k not in ("ref", "hyp")} for d in per_doc]}


def bench_retrieval_and_generation(cfg: Config, qa_path: Path, n_retrieval: int | None, n_llm: int, warmup=3, log=print) -> dict:
    qa = [json.loads(l) for l in qa_path.read_text().splitlines()]
    if n_retrieval:
        qa = qa[:n_retrieval]
    agent = Agent(cfg)
    for r in qa[:warmup]:                                  # JIT/cache warm-up: excluded from numbers
        agent.retriever.search(r["question"], r["audience"])

    rows, stage = [], {}
    t0 = time.perf_counter()
    for r in qa:
        res = agent.retriever.search(r["question"], r["audience"])
        ids = [h.payload["doc_id"] for h in res.hits]
        ctx = " ".join(h.payload["parent_text"] for h in res.hits).lower()
        rank = ids.index(r["doc_id"]) + 1 if r["doc_id"] in ids else None
        rows.append({"q": r["question"], "doc": r["doc_id"], "rank": rank, "fact_in_ctx": r["key_fact"].lower() in ctx,
                     "retrieval_ms": res.trace["timings_ms"]["total"], "top": ids[:3]})
        for k, v in res.trace["timings_ms"].items():
            stage.setdefault(k, []).append(v)
    wall = time.perf_counter() - t0
    n = len(rows)
    out = {"retrieval": {
        "queries": n, "qps_sequential": round(n / wall, 2), "latency_ms": summary([r["retrieval_ms"] for r in rows]),
        "stage_ms_p50": {k: round(summary(v)["p50"], 2) for k, v in stage.items() if k != "total"},
        "hit@1": sum(r["rank"] == 1 for r in rows) / n, "hit@5": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n, "fact_recall": sum(r["fact_in_ctx"] for r in rows) / n,
        "misses": [r for r in rows if r["rank"] != 1][:12]}}

    if n_llm > 0:
        have_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("RAG_LLM_API_KEY") or "localhost" in cfg.llm_base_url or cfg.llm_provider == "anthropic"
        if not have_key:
            out["generation"] = {"skipped": "no OPENROUTER_API_KEY in the environment"}
            return out
        for _ in agent.stream(qa[0]["question"], qa[0]["audience"]):   # warm-up: connection pool + provider route
            pass
        step = max(1, len(qa) // n_llm)
        gen = []
        for r in qa[::step][:n_llm]:
            done, text = None, ""
            for ev in agent.stream(r["question"], r["audience"]):
                if ev["type"] == "done":
                    done = ev
            if not done or done.get("route") != "answer":
                continue
            clean = re.sub(r"\s*\[\d+\]", "", done["text"])           # citation markers are not content words
            w = wer(r["reference"], clean)
            gen.append({"q": r["question"], "answer": clean, "reference": r["reference"], "wer": w["wer"],
                        "fact_ok": r["key_fact"].lower() in clean.lower(), "cited": "[" in done["text"],
                        "ttft_ms": done["ttft_ms"], "e2e_first_token_ms": done["e2e_first_token_ms"],
                        "total_ms": done["total_ms"], "tokens": done["tokens"], "decode_tok_s": done["decode_tok_s"],
                        "retrieval_ms": done["retrieval_ms"]})
            log(f"  llm {len(gen)}/{n_llm}: ttft {done['ttft_ms']:.0f} ms, {done['decode_tok_s']:.0f} tok/s")
        ok = lambda k: [g[k] for g in gen]
        tok_total, wall_llm = sum(ok("tokens")), sum(ok("total_ms")) / 1000
        out["generation"] = {
            "model": cfg.llm_model, "base_url": cfg.llm_base_url, "n": len(gen),
            "ttft_ms": summary(ok("ttft_ms")), "e2e_first_token_ms": summary(ok("e2e_first_token_ms")),
            "total_ms": summary(ok("total_ms")), "decode_tok_s": summary([x for x in ok("decode_tok_s") if x]),
            "overall_tok_s": round(tok_total / wall_llm, 1) if wall_llm else 0, "tokens_total": tok_total,
            "answer_wer": summary(ok("wer")), "fact_accuracy": sum(ok("fact_ok")) / max(1, len(gen)),
            "citation_rate": sum(ok("cited")) / max(1, len(gen)), "samples": gen}
    return out


def run(cfg: Config, truth_dir: Path, qa_path: Path, n_retrieval=None, n_llm=10, scans_dir: Path | None = None, log=print) -> dict:
    ingest = json.loads((Path(cfg.trace_dir) / "ingest.json").read_text())
    from .index import data_fingerprint
    if ingest.get("data_fingerprint") != data_fingerprint(cfg.data_dir):
        raise SystemExit(f"index is STALE: {cfg.data_dir} changed since `rag ingest` - re-run ingest before benchmarking")
    log("extraction WER ...")
    res = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "env": {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "python": platform.python_version(),
                   "dense": cfg.dense_model, "rerank": cfg.rerank_model, "vector_db": "Qdrant (embedded)", "llm": cfg.llm_model},
           "ingestion": ingest["timings"], "extraction": bench_extraction(cfg, truth_dir, scans_dir)}
    log("retrieval / generation ...")
    res |= bench_retrieval_and_generation(cfg, qa_path, n_retrieval, n_llm, log=log)
    out = Path(cfg.report_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    return res
