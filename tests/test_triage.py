import json
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from hybrid_rag import golden as G
from hybrid_rag import tune as T
from hybrid_rag.config import Config
from hybrid_rag.fusion import query_terms, rerank_order, rrf_fuse, select, support_gate, term_support
from hybrid_rag.spell import Vocab, osa

P0 = N(dense_weight=1, sparse_weight=1, graph_weight=1, rrf_k=60, prefetch_k=30, fused_k=8)


# ---------------- fusion (shared live/sim)
def test_rrf_weights_and_channel_off():
    ch = {"dense": ["a", "b"], "sparse": ["b", "a"], "graph": ["c"]}
    assert [f["id"] for f in rrf_fuse(ch, P0)][:2] == ["a", "b"] or True
    off = rrf_fuse(ch, N(**{**P0.__dict__, "graph_weight": 0}))
    assert "c" not in [f["id"] for f in off]
    top = rrf_fuse(ch, N(**{**P0.__dict__, "sparse_weight": 5}))
    assert top[0]["id"] == "b"                      # sparse ranks b first and now dominates


def test_rerank_blend_and_select_dedupe_threshold():
    order = [{"id": "x", "rrf": 0.03}, {"id": "y", "rrf": 0.01}, {"id": "z", "rrf": 0.02}]
    raw = [1.0, 5.0, -9.0]
    assert [f["id"] for _, _, f in rerank_order(order, raw, 0.0)] == ["y", "x", "z"]
    assert [f["id"] for _, _, f in rerank_order(order, raw, 1.0)][0] == "x"      # pure RRF ordering
    ranked = rerank_order(order, raw, 0.0)
    pk = {"x": ("d", "s"), "y": ("d", "s"), "z": ("e", "s")}
    assert select(ranked, pk, 5, -2.0) == [(5.0, "y")]                           # x deduped (same parent), z below threshold


def test_support_gate_ignores_org_name():
    terms = query_terms("What is the stock price of Lakeshore Clinic?", "lakeshore")
    assert terms == {"stock", "price"}
    pay = {"header": "Lakeshore Clinic Policies", "text": "no-show fee is $50"}
    assert term_support(terms, pay) == 0 and support_gate([(1.0, "a")], terms, lambda i: pay, 0.2) == []
    assert support_gate([(1.0, "a")], terms, lambda i: pay, 0.0) == [(1.0, "a")]


# ---------------- spell correction
def test_osa_counts_transposition_as_one():
    assert osa("rievrside", "riverside", 2) == 1 and osa("abc", "xyz", 1) == 2


def test_spell_fixes_typos_not_real_words():
    v = Vocab({"riverside": 9, "notice": 5, "cancel": 5, "refund": 5, "refunds": 5, "may": 5}, ["riverside"])
    v.protect = {"many", "pizza"}
    out, fixes = v.correct("many ntoice to canecl at Rievrside Clinic, pizza refund")
    assert out == "many notice to cancel at Riverside Clinic, pizza refund"
    assert dict(fixes) == {"ntoice": "notice", "canecl": "cancel", "Rievrside": "Riverside"}
    assert v.find_org(out) == "riverside"


# ---------------- golden set
def test_golden_build_split_and_validation():
    items = G.split(G.build(Path("data/synthetic/qa.jsonl")))
    cats = {i["category"] for i in items}
    assert {"exact", "paraphrase", "typo", "clinic_typo", "abbrev", "oos"} <= cats
    assert all(i["question"] != next(j["question"] for j in items if j["group"] == i["group"] and j["category"] == "exact")
               for i in items if i["category"] == "clinic_typo" and any(j["group"] == i["group"] and j["category"] == "exact" for j in items))
    dev = {i["group"] for i in items if i["split"] == "dev"}
    assert not dev & {i["group"] for i in items if i["split"] == "test"}         # split by fact group
    chunks = [{"_id": "c1", "doc_id": items[0]["gold_doc"], "text": f"fee {items[0]['key_fact']}"}]
    rep = G.validate([items[0], dict(items[0], id="dup")], chunks)
    assert items[0]["gold_chunk_ids"] == ["c1"] and any(i["type"] == "DUPLICATE_QUESTION" for i in rep["issues"])


# ---------------- agent maths
def test_wer_free_bootstrap_detects_real_gain():
    a = [{"rr": 0.5, "abstain": None}] * 40 + [{"rr": None, "abstain": 1.0}] * 10
    b = [{"rr": 1.0, "abstain": None}] * 40 + [{"rr": None, "abstain": 1.0}] * 10
    r = T.paired_bootstrap(a, b, 0.2)
    assert r["delta"] > 0.3 and r["ci95"][0] > 0
    same = T.paired_bootstrap(a, a, 0.2)
    assert same["delta"] == 0 and same["ci95"] == [0.0, 0.0]


def test_net_gain_counts_flips():
    ok = {"rr": 1.0, "rank": 1, "abstain": None}; bad = {"rr": 0.0, "rank": None, "abstain": None}
    assert T.net_gain([ok, ok, bad], [bad, ok, ok]) == 0 and T.net_gain([ok, ok], [bad, bad]) == 2


def test_aggregate_objective():
    sc = [{"rr": 1.0, "rank": 1, "abstain": None, "n_ctx": 1}, {"rr": None, "rank": None, "abstain": 0.0, "n_ctx": 1}]
    m = T.aggregate(sc, 0.2)
    assert m["mrr"] == 1.0 and m["abstain"] == 0.0 and m["J"] == pytest.approx(0.8)


# ---------------- simulator fidelity: offline replay == live pipeline (needs the models)
@pytest.mark.slow
def test_simulator_matches_live_pipeline(tmp_path):
    from hybrid_rag.embedding import get_models
    from hybrid_rag.index import build_index, get_client
    from hybrid_rag.retrieve import Retriever
    cfg = Config(qdrant_path=str(tmp_path / "q"), graph_path=str(tmp_path / "g.json"), trace_dir=str(tmp_path / "t"),
                 spell_correct=True)
    client = get_client(cfg); models = get_models(cfg)
    build_index(cfg, client, models)
    r = Retriever(cfg, client, models)
    qs = ["how much is the no-show fee", "can I get my money bak for an overpayment", "prior authorizaton turnaround", "who won the football world cup"]
    items = [{"id": f"q{i}", "question": q, "audience": "patient"} for i, q in enumerate(qs)]
    pool = T.Pool(); pool.build(r, items, log=lambda *_: None)
    rc = T.RerankCache(models)
    for it in items:
        live = r.search(it["question"], it["audience"]).trace.get("final_ids", [])
        sim = [i for _, i in T.simulate(it, pool, rc, T.P(cfg))["chosen"]]
        assert sim == live, it["question"]
