"""Knowledge-graph engine (second index). NetworkX in-process, persisted as JSON.
Swap for Neo4j/Kuzu later: only add_chunk / search / save / load are used elsewhere.

Nodes   doc:<id>   chunk:<uuid>   ent:<TYPE>:<norm>
Edges   doc-HAS_CHUNK->chunk   chunk-NEXT->chunk   chunk-MENTIONS->ent   ent-CO_OCCURS->ent (weight = #chunks)
Search  Personalised PageRank seeded on the query's entities (+ weaker seeds from the entities of the
        top vector hits). Chunks reachable through shared / co-occurring entities score high even with
        zero lexical or embedding overlap with the question.
"""
import json
import math
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np


class KnowledgeGraph:
    def __init__(self):
        self.g = nx.Graph()
        self._prev: dict[str, str] = {}

    # ---------------- build
    def add_chunk(self, chunk_id: str, doc_id: str, title: str, entities: list[dict], modality="text", label=""):
        d, c = f"doc:{doc_id}", f"chunk:{chunk_id}"
        self.g.add_node(d, kind="doc", label=title)
        self.g.add_node(c, kind="image" if modality == "image" else "chunk", label=label[:40])
        self.g.add_edge(d, c, rel="HAS_CHUNK", weight=0.0)
        if (p := self._prev.get(doc_id)):
            self.g.add_edge(p, c, rel="NEXT", weight=0.3)
        self._prev[doc_id] = c
        norms = []
        for e in entities:
            en = f"ent:{e['type']}:{e['norm']}"
            self.g.add_node(en, kind="entity", etype=e["type"], label=e["norm"])
            self.g.add_edge(c, en, rel="MENTIONS", weight=1.0)
            norms.append(en)
        for a, b in combinations(sorted(set(norms)), 2):
            w = self.g.get_edge_data(a, b, {}).get("count", 0) + 1
            self.g.add_edge(a, b, rel="CO_OCCURS", count=w, weight=min(2.0, 0.5 + 0.5 * w))

    def stats(self) -> dict:
        kinds = [d["kind"] for _, d in self.g.nodes(data=True)]
        return {"nodes": len(kinds), "edges": self.g.number_of_edges(),
                **{k: kinds.count(k) for k in ("doc", "chunk", "image", "entity")}}

    # ---------------- search
    def search(self, query_ents: list[dict], vec_chunks: list[str] = (), k: int = 20, alpha: float = 0.7):
        """-> [(chunk_id, score, path_labels, path_kinds)] sorted desc."""
        seeds: dict[str, float] = {}
        for e in query_ents:
            n = f"ent:{e['type']}:{e['norm']}"
            if n in self.g:
                seeds[n] = seeds.get(n, 0) + 1.0
        for cid in vec_chunks:                       # entities of the best vector hits: weaker seeds
            n = f"chunk:{cid}"
            if n in self.g:
                for nb in self.g[n]:
                    if self.g.nodes[nb]["kind"] == "entity":
                        hub = 1 + math.log(max(1, self.g.degree(nb)))      # damp hub entities
                        seeds[nb] = seeds.get(nb, 0) + 0.25 / hub
        if not seeds:
            return []
        sub = self.g.subgraph([n for n, d in self.g.nodes(data=True) if d["kind"] != "doc"])
        pr = _ppr(sub, seeds, alpha=alpha)
        ranked = sorted(((n, s) for n, s in pr.items() if self.g.nodes[n]["kind"] in ("chunk", "image")),
                        key=lambda x: -x[1])[:k]
        out = []
        for n, s in ranked:                              # explanation paths only for the kept top-k
            best = min(seeds, key=lambda sd: _dist(sub, sd, n) - 0.01 * seeds[sd])
            path = nx.shortest_path(sub, best, n) if _dist(sub, best, n) < 99 else [best, n]
            out.append((n[6:], s, [self.g.nodes[p].get("label", p) for p in path],
                        [self.g.nodes[p]["kind"] for p in path]))
        return out

    # ---------------- persistence / layout
    def layout(self):
        pos = nx.spring_layout(self.g, seed=7, k=0.9, weight=None)
        return {n: [float(x), float(y)] for n, (x, y) in pos.items()}

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(nx.node_link_data(self.g, edges="edges")))

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        kg = cls()
        kg.g = nx.node_link_graph(json.loads(Path(path).read_text()), edges="edges")
        return kg


def _ppr(g, seeds: dict, alpha=0.7, iters=60) -> dict:
    """Personalised PageRank by power iteration (numpy only; no scipy needed)."""
    nodes = list(g.nodes)
    ix = {n: i for i, n in enumerate(nodes)}
    w = np.zeros((len(nodes), len(nodes)))
    for a, b, d in g.edges(data=True):
        w[ix[a], ix[b]] = w[ix[b], ix[a]] = d.get("weight", 1.0)
    rs = w.sum(1, keepdims=True)
    w = np.divide(w, rs, out=np.zeros_like(w), where=rs > 0)
    p = np.zeros(len(nodes))
    for n, v in seeds.items():
        p[ix[n]] = v
    p /= p.sum()
    r = p.copy()
    for _ in range(iters):
        r = (1 - alpha) * p + alpha * (r @ w)
    return {n: float(r[ix[n]]) for n in nodes}


def _dist(g, a, b):
    try:
        return nx.shortest_path_length(g, a, b)
    except nx.NetworkXNoPath:
        return 99
