"""Pure retrieval-pipeline functions shared by the live Retriever and the offline tuner.
One implementation => a config tuned in simulation behaves identically in production."""


def rrf_fuse(channels: dict[str, list[str]], p) -> list[dict]:
    """Weighted reciprocal-rank fusion over ranked id lists. `p` needs: dense/sparse/graph_weight,
    rrf_k, prefetch_k, fused_k. A weight of 0 switches a channel off (ablation)."""
    w = {"dense": p.dense_weight, "sparse": p.sparse_weight, "graph": p.graph_weight}
    fused: dict[str, dict] = {}
    for ch, ids in channels.items():
        if w.get(ch, 0) <= 0:
            continue
        for rank, i in enumerate(ids[:p.prefetch_k], 1):
            f = fused.setdefault(i, {"id": i, "rrf": 0.0, "ranks": {}})
            f["rrf"] += w[ch] / (p.rrf_k + rank)
            f["ranks"][ch] = rank
    return sorted(fused.values(), key=lambda f: (-f["rrf"], f["id"]))[:p.fused_k]


def _minmax(xs):
    lo, hi = min(xs), max(xs)
    return [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in xs]


def rerank_order(order: list[dict], raw_scores: list[float], blend: float) -> list[tuple[float, float, dict]]:
    """-> [(ordering_score, raw_cross_encoder_score, fused_row)] best first.
    blend=0: order purely by the cross-encoder; blend=1: purely by RRF (cross-encoder only gates)."""
    if blend > 0 and len(order) > 1:
        a, b = _minmax(raw_scores), _minmax([f["rrf"] for f in order])
        fin = [(1 - blend) * x + blend * y for x, y in zip(a, b)]
    else:
        fin = list(raw_scores)
    return sorted(zip(fin, raw_scores, order), key=lambda t: (-t[0], t[2]["id"]))


def select(ranked, parent_key: dict[str, tuple], final_k: int, min_score: float) -> list[tuple[float, str]]:
    """Drop irrelevant (raw score < min_score) and duplicate-parent candidates -> [(raw_score, id)]."""
    out, seen = [], set()
    for _, raw, f in ranked:
        if raw < min_score:
            continue
        k = parent_key[f["id"]]
        if k in seen:
            continue
        seen.add(k)
        out.append((raw, f["id"]))
        if len(out) == final_k:
            break
    return out


def query_terms(query: str, org: str | None) -> set[str]:
    """Content words of the question: stop-words and the organisation's own name removed."""
    from .tokenization import tokenize
    skip = set(tokenize(org or "")) | {"clinic"}
    return {t for t in tokenize(query) if t not in skip}


def term_support(terms: set[str], payload: dict) -> float:
    """Fraction of the question's content words that occur in the chunk (after the same stemming/abbreviation expansion)."""
    from .tokenization import tokenize
    if not terms:
        return 1.0
    have = set(tokenize(payload["header"] + " " + payload["text"]))
    return len(terms & have) / len(terms)


def support_gate(chosen, terms, payload_of, min_support: float):
    """Drop chosen chunks whose content-word support is below the threshold (kills 'right clinic, wrong question')."""
    if min_support <= 0:
        return chosen
    return [(s, i) for s, i in chosen if term_support(terms, payload_of(i)) >= min_support]
