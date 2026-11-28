"""Dual indexing: (1) Qdrant = dense + sparse + image vectors, (2) knowledge graph.
Runs the whole ingestion pipeline and records a JSON trace of every stage for the inspector."""
import json
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models as qm

from .chunking import chunk_document
from .config import Config
from .embedding import Models, get_models
from .entities import extract_entities
from .extract import discover, extract
from .graph import KnowledgeGraph
from .spell import Vocab
from .tokenization import sparse_doc, tokenize

FILTER_FIELDS = ("doc_type", "audience", "doc_id", "modality", "org")


def data_fingerprint(data_dir) -> str:
    """Hash of (relative path, size, mtime) of every ingestible file - detects a stale index."""
    import hashlib
    h = hashlib.sha1()
    for p in discover(data_dir):
        st = p.stat()
        h.update(f"{p.relative_to(data_dir)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def get_client(cfg: Config) -> QdrantClient:
    return QdrantClient(url=cfg.qdrant_url) if cfg.qdrant_url else QdrantClient(path=cfg.qdrant_path)


def _pca2(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return np.zeros((len(x), 2))
    c = x - x.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return c @ vt[:2].T


def build_index(cfg: Config, client: QdrantClient | None = None, models: Models | None = None) -> dict:
    t0 = time.time()
    client, models = client or get_client(cfg), models or get_models(cfg)

    # 1. ingest + extract + entities + chunk ---------------------------------------------------
    S = {k: 0.0 for k in ("extract", "entities", "chunk", "embed_text", "embed_image", "qdrant", "graph")}
    nbytes = 0
    docs, all_chunks, imgs = [], [], []
    models.dense, models.tokenizer          # warm models so load time is not charged to throughput
    for path in discover(cfg.data_dir):
        a = time.perf_counter(); ex = extract(path); S["extract"] += time.perf_counter() - a
        nbytes += path.stat().st_size
        a = time.perf_counter(); ents = extract_entities(ex.text); S["entities"] += time.perf_counter() - a
        a = time.perf_counter(); chunks, ctrace = chunk_document(ex, ents, cfg, models); S["chunk"] += time.perf_counter() - a
        docs.append({"ex": ex, "ents": ents, "chunks": chunks, "trace": ctrace})
        all_chunks += chunks
        if ex.modality == "image":
            imgs.append((ex, chunks[0]))
    text_chunks = [c for c in all_chunks if c.payload["modality"] == "text"]

    # 2. embeddings -----------------------------------------------------------------------------
    a = time.perf_counter()
    dense = models.embed_passages([c.text for c in text_chunks]) if text_chunks else np.zeros((0, cfg.dense_dim))
    S["embed_text"] = time.perf_counter() - a
    a = time.perf_counter()
    img_vecs = models.embed_images([e.image_path for e, _ in imgs]) if imgs else np.zeros((0, cfg.image_dim))
    S["embed_image"] = time.perf_counter() - a

    # 3. vector index (Qdrant) --------------------------------------------------------------------
    a = time.perf_counter()
    if client.collection_exists(cfg.collection):
        client.delete_collection(cfg.collection)
    client.create_collection(
        cfg.collection,
        vectors_config={
            "dense": qm.VectorParams(size=cfg.dense_dim, distance=qm.Distance.COSINE,
                                     hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=128)),
            "image": qm.VectorParams(size=cfg.image_dim, distance=qm.Distance.COSINE)},
        sparse_vectors_config={"sparse": qm.SparseVectorParams(modifier=qm.Modifier.IDF)})
    for f in FILTER_FIELDS:
        client.create_payload_index(cfg.collection, f, qm.PayloadSchemaType.KEYWORD)
    points, sparse_info = [], {}
    vec_of = {c.id: v for c, v in zip(text_chunks, dense)}
    img_of = {c.id: v for (_, c), v in zip(imgs, img_vecs)}
    for c in all_chunks:
        idx, val = sparse_doc(c.text)
        sparse_info[c.id] = sorted(zip(idx, val), key=lambda x: -x[1])
        vecs = {"sparse": qm.SparseVector(indices=idx, values=val)}
        if c.id in vec_of:
            vecs["dense"] = vec_of[c.id].tolist()
        if c.id in img_of:
            vecs["image"] = img_of[c.id].tolist()
        points.append(qm.PointStruct(id=c.id, payload=c.payload, vector=vecs))
    client.upload_points(cfg.collection, points, batch_size=64)
    S["qdrant"] = time.perf_counter() - a

    # 4. graph index ----------------------------------------------------------------------------------
    a = time.perf_counter()
    kg = KnowledgeGraph()
    for d in docs:
        for c in d["chunks"]:
            kg.add_chunk(c.id, c.payload["doc_id"], c.payload["title"],
                         [{"type": e.type, "norm": e.norm} for e in c.entities], c.payload["modality"], c.payload["header"])
    kg.save(cfg.graph_path)
    Vocab.build([c.payload for c in text_chunks]).save(Path(cfg.graph_path).with_name("vocab.json"))
    S["graph"] = time.perf_counter() - a

    # 5. trace for the visual inspector ---------------------------------------------------------------------
    proj = _pca2(dense)
    pid = {c.id: i for i, c in enumerate(text_chunks)}
    trace_docs = []
    for d in docs:
        ex, chs = d["ex"], []
        for c in d["chunks"]:
            sw = models.subwords(c.text)
            vec = vec_of.get(c.id) if c.id in vec_of else img_of.get(c.id)
            terms = {}
            for t in tokenize(c.text):
                terms[t] = terms.get(t, 0) + 1
            chs.append({
                "id": c.id, "index": c.payload["chunk_index"], "start": c.start, "end": c.end,
                "header": c.payload["header"], "text": c.payload["text"], "page": c.payload.get("page"),
                "n_tokens": len(sw), "subwords": sw, "bm25": sorted(terms.items(), key=lambda x: -x[1]),
                "vec_kind": "image / CLIP 512-d" if c.id in img_of else "text / BGE 384-d",
                "vec_head": [round(float(x), 3) for x in vec[:64]], "vec_dim": len(vec),
                "vec_norm": round(float(np.linalg.norm(vec)), 3),
                "vec_stats": [round(float(f(vec)), 3) for f in (np.min, np.max, np.mean, np.std)],
                "sparse_nnz": len(sparse_info[c.id]),
                "x": float(proj[pid[c.id]][0]) if c.id in pid else None,
                "y": float(proj[pid[c.id]][1]) if c.id in pid else None,
                "entities": [e.to_dict() for e in c.entities]})
        trace_docs.append({
            "doc_id": ex.meta["doc_id"], "title": ex.meta["title"], "path": ex.path, "fmt": ex.fmt,
            "extractor": ex.extractor, "meta": ex.meta, "warnings": ex.warnings, "raw": ex.raw[:6000],
            "raw_truncated": len(ex.raw) > 6000, "text": ex.text, "thumb": ex.thumb_b64,
            "page_offsets": ex.page_offsets, "entities": [e.to_dict() for e in d["ents"]],
            "chunks": chs, **d["trace"]})
    trace = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
        "data_fingerprint": data_fingerprint(cfg.data_dir), "data_dir": str(cfg.data_dir),
        "limits": {"chunk_tokens": cfg.chunk_tokens, "min_chunk_tokens": cfg.min_chunk_tokens, "max_seq": 512},
        "docs": trace_docs, "graph_stats": kg.stats(), "graph_layout": kg.layout(),
        "graph": {n: dict(d) for n, d in kg.g.nodes(data=True)},
        "graph_edges": [[a, b, d["rel"]] for a, b, d in kg.g.edges(data=True) if d["rel"] != "HAS_CHUNK"],
        "index": {"collection": cfg.collection, "points": len(points), "text_chunks": len(text_chunks),
                  "images": len(imgs), "dense": f"{cfg.dense_model} ({cfg.dense_dim}-d, HNSW m=16 ef=128, cosine)",
                  "sparse": "BM25 TF x server-side IDF (medical tokenizer, hashed vocab)",
                  "image": f"{cfg.image_model} ({cfg.image_dim}-d, cosine)"}}
    pipeline_s = sum(S.values())
    n_tok = sum(c["n_tokens"] for d in trace_docs for c in d["chunks"])
    trace["timings"] = {
        "stages_s": {k: round(v, 3) for k, v in S.items()}, "pipeline_s": round(pipeline_s, 3),
        "docs": len(docs), "chunks": len(all_chunks), "subword_tokens": n_tok, "bytes": nbytes,
        "docs_per_s": round(len(docs) / pipeline_s, 2), "chunks_per_s": round(len(all_chunks) / pipeline_s, 2),
        "tokens_per_s": round(n_tok / pipeline_s), "mb_per_s": round(nbytes / 1e6 / pipeline_s, 3),
        "embed_chunks_per_s": round(len(text_chunks) / max(S["embed_text"], 1e-9), 1)}
    Path(cfg.trace_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.trace_dir) / "ingest.json").write_text(json.dumps(trace))
    return trace
