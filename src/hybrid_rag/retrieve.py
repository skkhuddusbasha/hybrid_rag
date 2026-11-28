"""Four retrieval channels -> weighted RRF -> cross-encoder rerank -> parent de-dupe.

 dense  (BGE, HNSW)          meaning
 sparse (BM25, med tokens)   exact words / doses / codes
 graph  (PPR over entities)  multi-hop links through shared entities
 image  (CLIP text->image)   figures / charts / scanned forms (separate evidence list)
Fusion is done client-side so every channel's rank is visible in the inspector trace.
"""
import time
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models as qm

from .config import Config
from .embedding import Models, get_models
from .entities import extract_entities
from .fusion import query_terms, rerank_order, rrf_fuse, select, support_gate
from .spell import Vocab
import re
from pathlib import Path
from .graph import KnowledgeGraph
from .index import get_client
from .tokenization import sparse_query, tokenize


@dataclass
class Hit:
    score: float
    payload: dict


@dataclass
class SearchResult:
    hits: list[Hit]
    images: list[Hit]
    trace: dict = field(default_factory=dict)


def _row(rank, pid, payload, score, **extra):
    return {"rank": rank, "id": pid, "score": round(float(score), 4), "header": payload["header"],
            "snippet": payload["text"][:160], **extra}


class Retriever:
    def __init__(self, cfg: Config, client: QdrantClient | None = None, models: Models | None = None,
                 graph: KnowledgeGraph | None = None):
        self.cfg, self.client, self.m = cfg, client or get_client(cfg), models or get_models(cfg)
        self.kg = graph or KnowledgeGraph.load(cfg.graph_path)
        vf = Path(cfg.graph_path).with_name("vocab.json")
        if vf.exists():
            self.vocab = Vocab.load(vf)
        else:                                            # older index: derive from the stored chunks
            pts = self.client.scroll(cfg.collection, limit=100000, with_payload=True)[0]
            self.vocab = Vocab.build([p.payload for p in pts if p.payload["modality"] == "text"])
            self.vocab.save(vf)

        self.vocab.protect = {t for t in self.m.tokenizer.get_vocab() if t.isalpha() and len(t) >= 3}

    def prepare(self, query: str):
        """-> (query_used, spelling_fixes, org). Shared by live search and the tuner's pool builder."""
        q, fixes = self.vocab.correct(query) if self.cfg.spell_correct else (query, [])
        return q, fixes, self.vocab.find_org(q)         # org is always detected: the support gate needs it; filtering is optional

    def _filter(self, audience, doc_type, org=None):
        must = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v))
                for k, v in (("audience", audience), ("doc_type", doc_type), ("org", org)) if v]
        return qm.Filter(must=must) if must else None

    def _ok(self, p, audience, doc_type, org=None):
        return ((not audience or p["audience"] == audience) and (not doc_type or p["doc_type"] == doc_type)
                and (not org or p.get("org") == org))

    def search(self, query: str, audience: str | None = None, doc_type: str | None = None) -> SearchResult:
        orig = query
        query, fixes, org = self.prepare(orig)
        c, q = self.cfg, self.client
        forg = org if c.org_filter else None            # restrict retrieval to the org only when enabled
        flt = self._filter(audience, doc_type, forg)
        T, _t = {}, [time.perf_counter()]
        t_start = _t[0]

        def lap(name):
            now = time.perf_counter(); T[name] = round((now - _t[0]) * 1000, 2); _t[0] = now
        q_ents = [e.to_dict() for e in extract_entities(query)]
        tr: dict = {"query": orig, "query_used": query, "spelling_fixes": fixes, "org": org, "audience": audience, "q_entities": q_ents,
                    "q_subwords": self.m.subwords(query), "q_bm25": tokenize(query), "channels": {}}

        # --- dense
        lap("understand")
        dv = self.m.embed_query(query).tolist()
        lap("embed_query")
        dense = q.query_points(c.collection, query=dv, using="dense", limit=c.prefetch_k, query_filter=flt,
                               with_payload=True).points
        lap("dense_search")
        tr["q_dense_head"] = [round(x, 3) for x in dv[:64]]
        # --- sparse
        idx, val = sparse_query(query)
        sparse = [p for p in q.query_points(c.collection, query=qm.SparseVector(indices=idx, values=val),
                                            using="sparse", limit=c.prefetch_k, query_filter=flt,
                                            with_payload=True).points if p.payload["modality"] == "text"]
        lap("sparse_search")
        qset = set(tr["q_bm25"])
        # --- graph (seeded by query entities + entities of the best dense hits)
        gres = self.kg.search(q_ents, [p.id for p in dense[:3]], k=c.prefetch_k, alpha=c.graph_alpha)
        gpay = {str(p.id): p.payload for p in q.retrieve(c.collection, [g[0] for g in gres], with_payload=True)} if gres else {}
        gres = [g for g in gres if g[0] in gpay and gpay[g[0]]["modality"] == "text" and self._ok(gpay[g[0]], audience, doc_type, forg)]

        lap("graph_search")
        payloads = {str(p.id): p.payload for p in [*dense, *sparse]} | gpay
        tr["channels"]["dense"] = [_row(i + 1, str(p.id), p.payload, p.score) for i, p in enumerate(dense)]
        tr["channels"]["sparse"] = [_row(i + 1, str(p.id), p.payload, p.score,
                                         matched=sorted(qset & set(tokenize(p.payload["header"] + " " + p.payload["text"]))))
                                    for i, p in enumerate(sparse)]
        tr["channels"]["graph"] = [_row(i + 1, g[0], gpay[g[0]], g[1], path=g[2], kinds=g[3]) for i, g in enumerate(gres)]

        # --- weighted RRF (shared with the offline tuner: fusion.py)
        order = rrf_fuse({ch: [r["id"] for r in rows] for ch, rows in tr["channels"].items()}, c)
        tr["fused"] = [{**f, "header": payloads[f["id"]]["header"]} for f in order]

        lap("fusion")
        # --- rerank + parent de-dupe + threshold
        hits: list[Hit] = []
        if order:
            docs = [payloads[f["id"]]["header"] + "\n" + payloads[f["id"]]["text"] for f in order]
            raw = [float(x) for x in self.m.reranker.rerank(query, docs)]
            ranked = rerank_order(order, raw, c.rerank_blend)
            tr["reranked"] = [{"id": f["id"], "score": round(r, 3), "header": payloads[f["id"]]["header"]} for _, r, f in ranked]
            pk = {f["id"]: (payloads[f["id"]]["doc_id"], payloads[f["id"]]["section"]) for f in order}
            chosen = select(ranked, pk, c.final_k, c.min_rerank_score)
            chosen = support_gate(chosen, query_terms(query, org), lambda i: payloads[i], c.min_term_support)
            hits = [Hit(sc, payloads[i]) for sc, i in chosen]
            tr["final_ids"] = [i for _, i in chosen]
        lap("rerank")
        tr["min_rerank_score"] = c.min_rerank_score
        tr["final"] = [h.payload["header"] for h in hits]

        # --- image channel (multimodal)
        cv = self.m.embed_clip_text(query).tolist()
        im = q.query_points(c.collection, query=cv, using="image", limit=c.image_k + 2, query_filter=flt,
                            with_payload=True).points
        images = [Hit(float(p.score), p.payload) for p in im if p.score >= c.min_image_score][:c.image_k]
        tr["channels"]["image"] = [{"rank": i + 1, "id": str(p.id), "score": round(float(p.score), 4),
                                    "header": p.payload["header"], "file": p.payload["source_file"],
                                    "passed": p.score >= c.min_image_score,
                                    "thumb_path": p.payload.get("image_path")} for i, p in enumerate(im)]
        lap("image_clip")
        T["total"] = round((time.perf_counter() - t_start) * 1000, 2)
        tr["timings_ms"] = T
        return SearchResult(hits, images, tr)
