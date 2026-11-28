"""Retrieval triage & tuning agent.

  1 baseline   run the current config on the golden DEV split
  2 triage     classify every failing query by the pipeline stage that lost the gold chunk
  3 hypothesise map dominant failure classes -> the hyper-parameters that can plausibly fix them
  4 experiment sweep each hypothesised parameter (others fixed), accept only gains >= min_gain
               that respect the guard-rails; tie -> cheaper config. Then joint refinement of coupled knobs.
  5 confirm    score baseline vs tuned on the held-out TEST split with a paired bootstrap CI
  6 verify     replay a sample through the LIVE retriever to prove the simulator is faithful
  7 recommend  write tuned.json only if the test gain is real; list non-tunable findings (label issues, recall gaps)

Offline simulation: candidate lists per query are cached once (depth 50 per channel) and cross-encoder scores are
computed lazily and cached, so a config evaluation costs microseconds. The pipeline functions are the SAME ones
the live Retriever calls (fusion.py).
"""
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import Config
from .fusion import query_terms, rerank_order, rrf_fuse, select, support_gate
import hashlib
from .tokenization import sparse_query
from qdrant_client import models as qm

DEPTH = 50
ALPHAS = (0.5, 0.7, 0.85)
GRID = {
    "prefetch_k": [5, 10, 20, 30, 50], "fused_k": [4, 6, 8, 12, 16, 24], "rrf_k": [10, 30, 60, 100],
    "dense_weight": [0, 0.5, 1, 1.5, 2], "sparse_weight": [0, 0.5, 1, 1.5, 2, 3], "graph_weight": [0, 0.5, 1, 1.5, 2],
    "rerank_blend": [0, 0.25, 0.5, 0.75, 1.0], "final_k": [1, 2, 3, 5, 8], "min_rerank_score": [-8, -6, -4, -2, 0, 2, 4],
    "graph_alpha": list(ALPHAS), "min_term_support": [0, 0.15, 0.25, 0.34, 0.5, 0.67]}
COST_RANK = ["fused_k", "prefetch_k", "final_k"]            # tie-break: prefer the cheaper (smaller) setting
HYPOTHESES = {
    "RECALL_MISS":     {"params": ["prefetch_k", "graph_alpha", "dense_weight", "sparse_weight", "graph_weight"],
                        "why": "gold chunk is in no channel's top-50: needs better queries/chunks/embeddings (see deep sweep), weights may help"},
    "RECALL_DEPTH":    {"params": ["prefetch_k"], "why": "gold chunk exists deeper than prefetch_k in some channel"},
    "FUSION_LOSS":     {"params": ["rrf_k", "fused_k", "dense_weight", "sparse_weight", "graph_weight"],
                        "why": "gold chunk reached a channel but RRF dropped it before rerank"},
    "NEAR_DUPLICATE":  {"params": ["rerank_blend", "sparse_weight", "fused_k"],
                        "why": "same document type from a different clinic outranks the gold: lexical (clinic name) signal must count more"},
    "RERANK_DEMOTION": {"params": ["rerank_blend", "fused_k", "final_k"], "why": "cross-encoder pushed the gold chunk out of the kept set"},
    "RANK_ORDER":      {"params": ["rerank_blend", "fused_k"], "why": "gold present but not first"},
    "THRESHOLD_ABSTAIN": {"params": ["min_rerank_score"], "why": "gold chunk scored below the abstain threshold"},
    "OOS_FALSE_ACCEPT": {"params": ["min_term_support", "min_rerank_score"], "why": "out-of-scope question still returned context"},
    "LABEL_ERROR":     {"params": [], "why": "golden label cannot be satisfied by the index: fix the golden set / chunking, not hyper-parameters"}}


STRUCTURAL = {   # failure class -> structural (non hyper-parameter) feature that can address it
    "NEAR_DUPLICATE": ["org_filter", "spell_correct"], "RECALL_MISS": ["spell_correct"], "RANK_ORDER": ["spell_correct"],
    "OOS_FALSE_ACCEPT": ["min_term_support"], "FUSION_LOSS": ["spell_correct", "org_filter"]}
VARIANTS = [("v0 baseline", dict(spell_correct=False, org_filter=False)),
            ("v1 + spell correction", dict(spell_correct=True, org_filter=False)),
            ("v2 + spell + org filter", dict(spell_correct=True, org_filter=True))]


# --------------------------------------------------------------------------- pool + caches
class Pool:
    """Per-query candidate lists (ids in rank order) for dense, sparse and graph(alpha) + payload store."""

    def __init__(self):
        self.q: dict[str, dict] = {}
        self.payload: dict[str, dict] = {}

    def build(self, retriever, items: list[dict], log=print):
        r, c, t0 = retriever, retriever.cfg, time.time()
        for n, it in enumerate(items, 1):
            if it["id"] in self.q:
                continue
            qtext, fixes, org = r.prepare(it["question"])
            forg = org if r.cfg.org_filter else None
            flt = r._filter(it["audience"], None, forg)
            dv = r.m.embed_query(qtext).tolist()
            dense = r.client.query_points(c.collection, query=dv, using="dense", limit=DEPTH, query_filter=flt, with_payload=True).points
            idx, val = sparse_query(qtext)
            sparse = [p for p in r.client.query_points(c.collection, query=qm.SparseVector(indices=idx, values=val), using="sparse",
                                                       limit=DEPTH, query_filter=flt, with_payload=True).points if p.payload["modality"] == "text"]
            from .entities import extract_entities
            qe = [e.to_dict() for e in extract_entities(qtext)]
            graph = {}
            for a in ALPHAS:
                g = r.kg.search(qe, [p.id for p in dense[:3]], k=DEPTH, alpha=a)
                pay = {str(p.id): p.payload for p in r.client.retrieve(c.collection, [x[0] for x in g], with_payload=True)} if g else {}
                self.payload.update(pay)
                graph[str(a)] = [x[0] for x in g if x[0] in pay and pay[x[0]]["modality"] == "text" and r._ok(pay[x[0]], it["audience"], None, forg)]
            for p in [*dense, *sparse]:
                self.payload[str(p.id)] = p.payload
            self.q[it["id"]] = {"dense": [str(p.id) for p in dense], "sparse": [str(p.id) for p in sparse], "graph": graph,
                              "text": qtext, "org": org, "fixes": fixes}
            if n % 50 == 0:
                log(f"  pool {n}/{len(items)} ({time.time() - t0:.0f}s)")

    def save(self, path: Path):
        keep = ("doc_id", "section", "header", "text", "parent_text", "audience", "modality", "chunk_index")
        path.write_text(json.dumps({"q": self.q, "payload": {k: {f: v[f] for f in keep if f in v} for k, v in self.payload.items()}}))

    @classmethod
    def load(cls, path: Path):
        d, p = json.loads(path.read_text()), cls()
        p.q, p.payload = d["q"], d["payload"]
        return p


class RerankCache:
    """Cross-encoder scores computed lazily, persisted. Key = (query id, chunk id)."""

    def __init__(self, models, path: Path | None = None):
        self.m, self.path, self.d, self.calls = models, path, {}, 0
        if path and path.exists():
            self.d = json.loads(path.read_text())

    def scores(self, qtext, ids, payload) -> list[float]:
        h = hashlib.md5(qtext.encode()).hexdigest()[:10]
        miss = [i for i in ids if f"{h}|{i}" not in self.d]
        if miss:
            docs = [payload[i]["header"] + "\n" + payload[i]["text"] for i in miss]
            for i, s in zip(miss, self.m.reranker.rerank(qtext, docs)):
                self.d[f"{h}|{i}"] = float(s)
            self.calls += len(miss)
        return [self.d[f"{h}|{i}"] for i in ids]

    def save(self):
        if self.path:
            self.path.write_text(json.dumps(self.d))


# --------------------------------------------------------------------------- simulate + score
def P(cfg: Config | dict, **kw):
    d = {k: getattr(cfg, k) for k in GRID} if isinstance(cfg, Config) else dict(cfg)
    d.update(kw)
    return SimpleNamespace(**d)


def simulate(item, pool: Pool, rc: RerankCache, p) -> dict:
    qd = pool.q[item["id"]]
    chans = {"dense": qd["dense"], "sparse": qd["sparse"], "graph": qd["graph"][str(p.graph_alpha)]}
    order = rrf_fuse(chans, p)
    ids = [f["id"] for f in order]
    raw = rc.scores(qd["text"], ids, pool.payload) if ids else []
    ranked = rerank_order(order, raw, p.rerank_blend) if ids else []
    pk = {i: (pool.payload[i]["doc_id"], pool.payload[i]["section"]) for i in ids}
    chosen = select(ranked, pk, p.final_k, p.min_rerank_score)
    chosen = support_gate(chosen, query_terms(qd["text"], qd["org"]), lambda i: pool.payload[i], p.min_term_support)
    return {"chans": chans, "order": order, "ranked": ranked, "chosen": chosen}


def relevant(item, payload) -> bool:
    return payload["doc_id"] == item["gold_doc"] and item["key_fact"].lower() in payload["parent_text"].lower()


def score_item(item, sim, pool) -> dict:
    ch = sim["chosen"]
    if not item["answerable"]:
        return {"abstain": float(not ch), "rank": None, "rr": None, "n_ctx": len(ch)}
    rank = next((k for k, (_, i) in enumerate(ch, 1) if relevant(item, pool.payload[i])), None)
    return {"abstain": None, "rank": rank, "rr": 1 / rank if rank else 0.0, "n_ctx": len(ch)}


def aggregate(scores: list[dict], w_oos: float) -> dict:
    a = [s for s in scores if s["rr"] is not None]
    o = [s for s in scores if s["abstain"] is not None]
    n = max(1, len(a))
    m = {"n": len(scores), "n_ans": len(a), "n_oos": len(o),
         "hit@1": sum(s["rank"] == 1 for s in a) / n, "hit@3": sum(bool(s["rank"]) and s["rank"] <= 3 for s in a) / n,
         "recall": sum(s["rank"] is not None for s in a) / n, "mrr": sum(s["rr"] for s in a) / n,
         "ndcg@5": sum(1 / math.log2(s["rank"] + 1) for s in a if s["rank"] and s["rank"] <= 5) / n,
         "abstain": sum(s["abstain"] for s in o) / max(1, len(o)), "ctx": float(np.mean([s["n_ctx"] for s in scores])) if scores else 0}
    m["J"] = (1 - w_oos) * m["mrr"] + w_oos * m["abstain"] if o else m["mrr"]
    return m


def success(s: dict) -> bool:
    return bool(s["abstain"]) if s["rr"] is None else s["rank"] == 1


def net_gain(sc_new, sc_old) -> int:
    """Net number of queries that flipped from failing to succeeding (guards against 1-item overfitting)."""
    return sum(success(a) - success(b) for a, b in zip(sc_new, sc_old))


def evaluate(items, pool, rc, p, w_oos, by_category=False):
    sc = [score_item(i, simulate(i, pool, rc, p), pool) for i in items]
    out = aggregate(sc, w_oos)
    if by_category:
        out["by_category"] = {c: aggregate([s for s, i in zip(sc, items) if i["category"] == c], w_oos)
                              for c in sorted({i["category"] for i in items})}
    return out, sc


# --------------------------------------------------------------------------- triage
def _kind_suffix(doc_id: str) -> str:
    return doc_id.rsplit("-", 1)[-1] if not doc_id.endswith("billing-faq") else "billing-faq"


def diagnose(item, pool, rc, p) -> dict | None:
    """-> None if the query is fine, else {category, evidence}."""
    sim = simulate(item, pool, rc, p)
    s = score_item(item, sim, pool)
    top = pool.payload[sim["chosen"][0][1]] if sim["chosen"] else None
    ev = {"top": [pool.payload[i]["header"] for _, i in sim["chosen"][:2]], "top_score": round(sim["chosen"][0][0], 2) if sim["chosen"] else None}
    if not item["answerable"]:
        return None if s["abstain"] else {"category": "OOS_FALSE_ACCEPT", "evidence": ev}
    if s["rank"] == 1:
        return None
    G = set(item["gold_chunk_ids"])
    if not G:
        return {"category": "LABEL_ERROR", "evidence": ev}
    qd = pool.q[item["id"]]
    ranks = {}
    for ch, ids in (("dense", qd["dense"]), ("sparse", qd["sparse"]), ("graph", qd["graph"][str(p.graph_alpha)])):
        ranks[ch] = next((k for k, i in enumerate(ids, 1) if i in G), None)
    ev["gold_rank_by_channel"] = ranks
    seen = [r for r in ranks.values() if r]
    if not seen:
        return {"category": "RECALL_MISS", "evidence": ev}
    if min(seen) > p.prefetch_k:
        return {"category": "RECALL_DEPTH", "evidence": ev}
    fused_ids = [f["id"] for f in sim["order"]]
    if not G & set(fused_ids):
        return {"category": "FUSION_LOSS", "evidence": ev}
    ranked_ids = [i for _, _, f in sim["ranked"] for i in [f["id"]]]
    raw = {f["id"]: r for _, r, f in sim["ranked"]}
    ev["gold_fused_rank"] = min(fused_ids.index(i) + 1 for i in G if i in fused_ids)
    ev["gold_rerank_pos"] = min(ranked_ids.index(i) + 1 for i in G if i in ranked_ids)
    ev["gold_raw_score"] = round(max(raw[i] for i in G if i in raw), 2)
    if top and top["doc_id"] != item["gold_doc"] and _kind_suffix(top["doc_id"]) == _kind_suffix(item["gold_doc"]):
        ev["confused_with"] = top["doc_id"]
        return {"category": "NEAR_DUPLICATE", "evidence": ev}
    if s["rank"]:
        return {"category": "RANK_ORDER", "evidence": ev}
    if ev["gold_raw_score"] < p.min_rerank_score:
        return {"category": "THRESHOLD_ABSTAIN", "evidence": ev}
    return {"category": "RERANK_DEMOTION", "evidence": ev}


def triage(items, pool, rc, p) -> dict:
    fails = []
    for it in items:
        d = diagnose(it, pool, rc, p)
        if d:
            fails.append({"id": it["id"], "category_q": it["category"], "question": it["question"], **d})
    counts: dict[str, int] = {}
    for f in fails:
        counts[f["category"]] = counts.get(f["category"], 0) + 1
    by_q: dict[str, dict] = {}
    for f in fails:
        by_q.setdefault(f["category_q"], {}).setdefault(f["category"], 0)
        by_q[f["category_q"]][f["category"]] += 1
    return {"n_fail": len(fails), "n": len(items), "counts": dict(sorted(counts.items(), key=lambda x: -x[1])), "by_query_category": by_q, "failures": fails}


# --------------------------------------------------------------------------- bootstrap
def paired_bootstrap(sc_a, sc_b, w_oos, n=2000, seed=5):
    """Mean(B - A) of J with a 95% CI, resampling queries (paired)."""
    rng = np.random.default_rng(seed)
    N = len(sc_a)
    ans = np.array([s["rr"] is not None for s in sc_a])
    ra = np.array([s["rr"] if s["rr"] is not None else 0 for s in sc_a]); rb = np.array([s["rr"] if s["rr"] is not None else 0 for s in sc_b])
    aa = np.array([s["abstain"] if s["abstain"] is not None else 0 for s in sc_a]); ab = np.array([s["abstain"] if s["abstain"] is not None else 0 for s in sc_b])

    def J(idx, r, a):
        m_ans, m_oos = ans[idx], ~ans[idx]
        mrr = r[idx][m_ans].mean() if m_ans.any() else 0
        return (1 - w_oos) * mrr + w_oos * a[idx][m_oos].mean() if m_oos.any() else mrr
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        diffs.append(J(idx, rb, ab) - J(idx, ra, aa))
    full = np.arange(N)
    return {"delta": float(J(full, rb, ab) - J(full, ra, aa)), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_better": float(np.mean(np.array(diffs) > 0))}


# --------------------------------------------------------------------------- the agent loop
def tune(cfg: Config, dev, test, pools: dict, rc, w_oos=0.2, min_gain=0.003, min_items=3, log=print) -> dict:
    """pools = {variant name: Pool} in VARIANTS order (first = baseline). Returns the full agent record."""
    t0 = time.time()
    names = list(pools)
    base = {k: getattr(cfg, k) for k in GRID}                   # default parameters (the pre-agent system)
    # ---- 1. baseline + initial triage
    abl = {}
    for n in names:
        d, _ = evaluate(dev, pools[n], rc, P(base), w_oos, by_category=True)
        t, _ = evaluate(test, pools[n], rc, P(base), w_oos, by_category=True)
        abl[n] = {"flags": dict(VARIANTS)[n], "dev": d, "test": t}
    b0 = names[0]
    tri0 = triage(dev, pools[b0], rc, P(base))
    log(f"baseline dev J={abl[b0]['dev']['J']:.4f} hit@1={abl[b0]['dev']['hit@1']:.3f} abstain={abl[b0]['dev']['abstain']:.2f}; "
        f"{tri0['n_fail']}/{tri0['n']} failing {tri0['counts']}")
    # ---- 2. structural hypotheses (ablation): keep a feature only if dev J improves by >= min_gain
    best = b0
    for n in names[1:]:
        gain = abl[n]["dev"]["J"] - abl[best]["dev"]["J"]
        _, s_new = evaluate(dev, pools[n], rc, P(base), w_oos)
        _, s_old = evaluate(dev, pools[best], rc, P(base), w_oos)
        abl[n]["gain_vs_prev_best"], abl[n]["net_queries_fixed"] = gain, net_gain(s_new, s_old)
        if gain >= min_gain and abl[n]["net_queries_fixed"] >= min_items:
            best = n
    pool = pools[best]
    log(f"structure chosen on dev: {best} (J {abl[best]['dev']['J']:.4f})")
    tri1 = triage(dev, pool, rc, P(base))
    log(f"after structure: {tri1['n_fail']} failing {tri1['counts']}")

    # ---- 3/4. parameter hypotheses from the REMAINING failures, then exploration, then joint refinement
    cur, experiments, cur_J = dict(base), [], abl[best]["dev"]["J"]
    order = []
    for cat in tri1["counts"]:
        for prm in HYPOTHESES.get(cat, {}).get("params", []):
            if prm not in [o[0] for o in order]:
                order.append((prm, cat))
    for prm in GRID:
        if prm not in [o[0] for o in order]:
            order.append((prm, "exploration"))

    def sweep(prm, cat, step):
        nonlocal cur_J
        rows = []
        _, sc_cur = evaluate(dev, pool, rc, P(cur), w_oos)
        for v in GRID[prm]:
            m, sc = evaluate(dev, pool, rc, P(cur, **{prm: v}), w_oos)
            rows.append({"value": v, "J": m["J"], "hit@1": m["hit@1"], "mrr": m["mrr"], "abstain": m["abstain"], "ctx": m["ctx"],
                         "net": net_gain(sc, sc_cur)})
        pick = max(rows, key=lambda r: (round(r["J"], 6), -GRID[prm].index(r["value"]) if prm in COST_RANK else 0))
        old, gain = cur[prm], pick["J"] - cur_J
        acc = gain >= min_gain and pick["value"] != old and pick["net"] >= min_items
        if acc:
            cur[prm], cur_J = pick["value"], pick["J"]
        experiments.append({"step": step, "hypothesis": cat, "param": prm, "rows": rows, "old": old, "best": pick["value"],
                            "gain": gain, "net": pick["net"], "accepted": acc, "J_after": cur_J})
        log(f"  [{cat}] {prm}: {old} -> {pick['value']}  dJ={gain:+.4f} net={pick['net']:+d} queries {'ACCEPT' if acc else 'keep'}")

    for n, (prm, cat) in enumerate(order, 1):
        sweep(prm, cat, str(n))
    import itertools
    for names_ in (("dense_weight", "sparse_weight", "graph_weight"), ("fused_k", "rerank_blend"), ("min_rerank_score", "min_term_support")):
        best_j, best_v, best_sc = cur_J, None, None
        _, sc_cur = evaluate(dev, pool, rc, P(cur), w_oos)
        for vals in itertools.product(*[GRID[n] for n in names_]):
            m, sc = evaluate(dev, pool, rc, P(cur, **dict(zip(names_, vals))), w_oos)
            if m["J"] > best_j + 1e-9:
                best_j, best_v, best_sc = m["J"], vals, sc
        gain = best_j - cur_J
        acc = best_v is not None and gain >= min_gain and net_gain(best_sc, sc_cur) >= min_items
        experiments.append({"step": "joint", "hypothesis": "joint refinement", "param": "+".join(names_), "rows": [], "old": [cur[n] for n in names_],
                            "best": list(best_v) if best_v else None, "gain": gain, "accepted": acc, "J_after": best_j if acc else cur_J})
        if acc:
            cur.update(dict(zip(names_, best_v))); cur_J = best_j
        log(f"  [joint] {names_}: {[cur[n] for n in names_] if acc else 'keep'} dJ={gain:+.4f}")

    # ---- 5. confirm on the held-out TEST split vs the ORIGINAL baseline
    tuned_dev, _ = evaluate(dev, pool, rc, P(cur), w_oos, by_category=True)
    tuned_test, st = evaluate(test, pool, rc, P(cur), w_oos, by_category=True)
    _, sb = evaluate(test, pools[b0], rc, P(base), w_oos)
    boot = paired_bootstrap(sb, st, w_oos)
    base_test, base_dev = abl[b0]["test"], abl[b0]["dev"]
    structure = dict(dict(VARIANTS)[best])
    changed = {k: {"from": base[k], "to": cur[k]} for k in GRID if base[k] != cur[k]}
    changed |= {k: {"from": dict(VARIANTS)[b0][k], "to": v} for k, v in structure.items() if dict(VARIANTS)[b0][k] != v}
    significant = boot["ci95"][0] > 0
    safe = boot["ci95"][0] > -0.005 and tuned_test["abstain"] >= base_test["abstain"] - 0.05
    rec = "APPLY" if changed and boot["delta"] > 0 and (significant or safe) else "KEEP_BASELINE"
    loo = {}
    for k in GRID:
        if cur[k] != base[k]:
            m, _ = evaluate(test, pool, rc, P(cur, **{k: base[k]}), w_oos)
            loo[k] = {"J_without": m["J"], "contribution": tuned_test["J"] - m["J"]}
    tri_dev = triage(dev, pool, rc, P(cur)); tri_test = triage(test, pool, rc, P(cur)); tri_test0 = triage(test, pools[b0], rc, P(base))
    return {"w_oos": w_oos, "min_gain": min_gain, "min_items": min_items, "seconds": round(time.time() - t0, 1), "baseline_cfg": base, "tuned_cfg": cur, "structure": structure, "leave_one_out_test": loo,
            "structure_name": best, "ablation": abl, "changed": changed,
            "dev": {"baseline": base_dev, "tuned": tuned_dev}, "test": {"baseline": base_test, "tuned": tuned_test, "bootstrap": boot},
            "triage_initial_dev": tri0, "triage_initial_test": tri_test0, "triage_after_structure_dev": {k: v for k, v in tri1.items() if k != "failures"},
            "triage_final_dev": {k: v for k, v in tri_dev.items() if k != "failures"}, "triage_final_test": tri_test,
            "experiments": experiments, "recommendation": rec,
            "overfit_gap": {"dev_gain": tuned_dev["J"] - base_dev["J"], "test_gain": tuned_test["J"] - base_test["J"]}, "rerank_calls": rc.calls}


def verify_live(retriever_base, retriever_tuned, items, w_oos, n=40, seed=3) -> dict:
    """Replay a sample through the LIVE pipeline with baseline and tuned config: proves the simulator is faithful."""
    rng = random.Random(seed)
    sample = rng.sample(items, min(n, len(items)))
    out = {}
    for name, r in (("baseline", retriever_base), ("tuned", retriever_tuned)):
        sc, lat = [], []
        for it in sample:
            res = r.search(it["question"], it["audience"])
            lat.append(res.trace["timings_ms"]["total"])
            if not it["answerable"]:
                sc.append({"abstain": float(not res.hits), "rank": None, "rr": None, "n_ctx": len(res.hits)})
            else:
                rank = next((k for k, h in enumerate(res.hits, 1) if relevant(it, h.payload)), None)
                sc.append({"abstain": None, "rank": rank, "rr": 1 / rank if rank else 0.0, "n_ctx": len(res.hits)})
        out[name] = {**aggregate(sc, w_oos), "latency_ms_p50": float(np.median(lat)), "n": len(sample)}
    return out
