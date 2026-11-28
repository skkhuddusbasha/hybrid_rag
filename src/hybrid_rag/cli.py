import argparse
import json
from pathlib import Path

from .config import Config


def main():
    p = argparse.ArgumentParser(prog="rag")
    p.add_argument("--ws", default="default", help="workspace (isolated index/graph/trace/report), e.g. bench")
    p.add_argument("--data", default=None, help="override data directory to ingest")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="extract, chunk, tokenize, embed and dual-index data/raw; writes the trace")
    sub.add_parser("report", help="write report/ingest.html (open in a browser)")
    s = sub.add_parser("search", help="retrieval only (no LLM); writes report/query.html")
    s.add_argument("query"); s.add_argument("--audience", default=None)
    a = sub.add_parser("ask", help="full pipeline (needs Claude credentials)")
    a.add_argument("question"); a.add_argument("--audience", default="patient")
    bn = sub.add_parser("bench", help="throughput, first-token latency, WER, retrieval quality -> report/bench.json")
    bn.add_argument("--truth", default="data/synthetic/truth"); bn.add_argument("--qa", default="data/synthetic/qa.jsonl"); bn.add_argument("--scans", default="data/synthetic/scans")
    bn.add_argument("--queries", type=int, default=None, help="limit retrieval queries"); bn.add_argument("--llm", type=int, default=10, help="LLM-streamed questions (0 = skip)")
    sub.add_parser("golden", help="build + validate + split the golden set (data/synthetic/golden.jsonl)")
    tu = sub.add_parser("tune", help="retrieval triage agent: diagnose failures, sweep hyper-parameters, confirm on held-out test")
    tu.add_argument("--golden", default="data/synthetic/golden.jsonl"); tu.add_argument("--w-oos", type=float, default=0.2)
    tu.add_argument("--apply", action="store_true", help="write tuned.json if the held-out test confirms the gain")
    tu.add_argument("--verify", type=int, default=40, help="queries replayed through the live pipeline")
    sub.add_parser("mcp", help="run the RAG as an MCP server over stdio (search_kb, answer_kb, kb_stats, triage_report, crawl_url)")
    sub.add_parser("mcp-demo", help="record a real MCP session against `rag mcp` (+plugin state) for the /mcp page; stop `rag serve` first")
    cr = sub.add_parser("crawl", help="crawl URLs via the Apify MCP server into Markdown (needs APIFY_TOKEN)")
    cr.add_argument("urls", nargs="+"); cr.add_argument("--max-pages", type=int, default=10); cr.add_argument("--out", default="data/crawled")
    cr.add_argument("--audience", default="patient")
    sv = sub.add_parser("serve", help="local web inspector with a query box")
    sv.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    cfg = Config().for_workspace(args.ws, args.data)
    out = Path(cfg.report_dir); out.mkdir(parents=True, exist_ok=True)

    if args.cmd == "ingest":
        from .index import build_index
        from .report import render_ingest
        t = build_index(cfg)
        (out / "ingest.html").write_text(render_ingest(t))
        print(f"indexed {t['index']['points']} points ({t['index']['images']} images), graph {t['graph_stats']}\n"
              f"open {out / 'ingest.html'}  (or: rag serve)")
    elif args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
    elif args.cmd == "mcp-demo":
        from .mcp_demo import record
        t = record(args.ws, args.data, Path(cfg.graph_path).parent / "mcp")
        ok = sum(not c["is_error"] for c in t["calls"])
        print(f"recorded {len(t['calls'])} calls ({ok} ok, {len(t['calls']) - ok} error) from {t['server']['name']} in {t['server']['startup_ms']} ms startup; "
              f"apify probe: HTTP {t['apify_probe']['status']}\n-> {Path(cfg.graph_path).parent / 'mcp' / 'transcript.json'}  (view at /mcp)")
    elif args.cmd == "crawl":
        from .crawl import CrawlError, crawl, items_to_markdown
        try:
            items = crawl(args.urls, max_pages=args.max_pages)
        except CrawlError as e:
            raise SystemExit(f"crawl failed: {e}")
        files = items_to_markdown(items, Path(args.out), args.audience)
        print(f"crawled {len(items)} pages -> {len(files)} markdown files in {args.out}\nnext: rag --ws web --data {args.out} ingest")
    elif args.cmd == "bench":
        from .bench import run
        res = run(cfg, Path(args.truth), Path(args.qa), args.queries, args.llm, Path(args.scans))
        g, r = res.get("generation", {}), res["retrieval"]
        print(f"ingest {res['ingestion']['docs_per_s']} docs/s, {res['ingestion']['chunks_per_s']} chunks/s | extraction WER {100 * res['extraction']['corpus_wer']:.2f}% | "
              f"retrieval p50 {r['latency_ms']['p50']} ms, {r['qps_sequential']} QPS, hit@1 {100 * r['hit@1']:.0f}% | "
              + (f"TTFT p50 {g['ttft_ms']['p50']:.0f} ms, e2e {g['e2e_first_token_ms']['p50']:.0f} ms, {g['decode_tok_s']['p50']:.0f} tok/s, fact acc {100 * g['fact_accuracy']:.0f}%" if "ttft_ms" in g else str(g)))
        print(f"open {Path(cfg.report_dir) / 'bench.json'} via: rag --ws {args.ws} serve  ->  /bench")
    elif args.cmd in ("golden", "tune"):
        _golden_or_tune(args, cfg)
    elif args.cmd == "report":
        from .report import render_ingest
        (out / "ingest.html").write_text(render_ingest(json.loads((Path(cfg.trace_dir) / "ingest.json").read_text())))
        print(f"wrote {out / 'ingest.html'}")
    elif args.cmd == "search":
        from .pipeline import Agent
        from .report import render_query
        route, msg, res = Agent(cfg).route(args.query, args.audience)
        if res is None:
            print(msg); return
        (out / "query.html").write_text(render_query(res.trace, route, msg, hits=res.hits, images=res.images))
        for h in res.hits:
            print(f"{h.score:7.2f}  {h.payload['header']}")
        for h in res.images:
            print(f"  img {h.score:.3f}  {h.payload['title']}")
        print(f"[{route}] details: {out / 'query.html'}")
    elif args.cmd == "ask":
        from .pipeline import Agent
        from .report import render_query
        r = Agent(cfg).ask(args.question, args.audience)
        res = r["result"]
        if r.get("stats"):
            st = r["stats"]; print(f"(first token {st['ttft_ms']:.0f} ms, {st['decode_tok_s']} tok/s)")
        if res:
            (out / "query.html").write_text(render_query(res.trace, r["route"], answer=r["answer"], hits=res.hits, images=res.images))
        print(f"[{r['route']}]\n{r['answer']}")
    else:
        from .server import serve
        serve(cfg, args.port)


if __name__ == "__main__":
    main()


def _golden_or_tune(args, cfg):
    import json
    from . import golden as G, tune as T
    from .embedding import get_models
    from .index import get_client
    from .retrieve import Retriever
    from .fusion import rrf_fuse  # noqa: F401  (import check)
    tdir = Path(cfg.graph_path).parent / "tune"; tdir.mkdir(parents=True, exist_ok=True)
    client = get_client(cfg)
    gpath = Path(getattr(args, "golden", "data/synthetic/golden.jsonl"))

    if args.cmd == "golden":
        items = G.split(G.build(Path("data/synthetic/qa.jsonl")))
        chunks = []
        for p in client.scroll(cfg.collection, limit=10000, with_payload=True)[0]:
            if p.payload["modality"] == "text":
                chunks.append({**p.payload, "_id": str(p.id)})
        rep = G.validate(items, chunks)
        G.save(items, gpath)
        (tdir / "golden_validation.json").write_text(json.dumps(rep, indent=1))
        print(f"golden set: {rep['n']} items ({rep['answerable']} answerable, {rep['oos']} out-of-scope) splits {rep['splits']}")
        print(f"categories: { {k: v['dev'] + v['test'] for k, v in rep['categories'].items()} }")
        print(f"validation: {'OK' if rep['ok'] else 'ISSUES'}  issues={len(rep['issues'])} leakage={len(rep['group_leakage'])} -> {gpath}")
        return

    items = G.load(gpath)
    models = get_models(cfg)
    rc = T.RerankCache(models, tdir / "rerank_cache.json")
    pools = {}
    for name, flags in T.VARIANTS:                      # candidate pools for each structural variant (cached)
        f = tdir / f"pool_{name.split()[0]}.json"
        pool = T.Pool.load(f) if f.exists() else T.Pool()
        todo = [i for i in items if i["id"] not in pool.q]
        if todo:
            print(f"building candidate pool [{name}] for {len(todo)} queries ...")
            pool.build(Retriever(cfg.with_overrides(**flags), client, models), items); pool.save(f)
        pools[name] = pool
    dev, test = [i for i in items if i["split"] == "dev"], [i for i in items if i["split"] == "test"]
    res = T.tune(cfg, dev, test, pools, rc, args.w_oos)
    rc.save()
    tuned_kw = {**{k: res["tuned_cfg"][k] for k in cfg.TUNABLE_QUERY_TIME if k in res["tuned_cfg"]}, **res["structure"]}
    base_r = Retriever(cfg.with_overrides(**dict(T.VARIANTS)[T.VARIANTS[0][0]]), client, models)
    print(f"verifying {args.verify} test queries through the LIVE pipeline ...")
    res["live_check"] = T.verify_live(base_r, Retriever(cfg.with_overrides(**tuned_kw), client, models), test, args.w_oos, n=args.verify)
    res["golden_validation"] = json.loads((tdir / "golden_validation.json").read_text()) if (tdir / "golden_validation.json").exists() else None
    res["created"] = __import__("time").strftime("%Y-%m-%d %H:%M:%S")
    res["applied_params"] = tuned_kw
    (tdir / "report.json").write_text(json.dumps(res, indent=1))
    b, t, bs = res["test"]["baseline"], res["test"]["tuned"], res["test"]["bootstrap"]
    print(f"\nHELD-OUT TEST  J {b['J']:.4f} -> {t['J']:.4f}  (delta {bs['delta']:+.4f}, 95% CI [{bs['ci95'][0]:+.4f}, {bs['ci95'][1]:+.4f}])  "
          f"hit@1 {b['hit@1']:.3f}->{t['hit@1']:.3f}  abstain {b['abstain']:.2f}->{t['abstain']:.2f}")
    print(f"structure: {res['structure_name']}   changed: { {k: (v['from'], v['to']) for k, v in res['changed'].items()} }")
    print(f"recommendation: {res['recommendation']}   live check J: {res['live_check']['baseline']['J']:.4f} -> {res['live_check']['tuned']['J']:.4f}")
    if args.apply and res["recommendation"] == "APPLY":
        f = Path("workspaces") / args.ws / "tuned.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"params": tuned_kw, "source": "rag tune", "test_delta": bs["delta"]}, indent=1))
        print(f"applied -> {f}")
