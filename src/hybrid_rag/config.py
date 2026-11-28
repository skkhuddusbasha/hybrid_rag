"""Single place for every tunable. Change a value here, re-run `rag ingest`."""
import os
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # --- storage -----------------------------------------------------------
    qdrant_path: str = "qdrant_data"      # embedded mode; set qdrant_url for a server
    qdrant_url: str | None = None         # e.g. "http://localhost:6333" in production
    collection: str = "healthcare_kb"
    data_dir: Path = Path("data/raw")

    graph_path: str = "graph_data/graph.json"
    trace_dir: str = "trace"              # ingestion trace (feeds the visual inspector)
    report_dir: str = "report"

    # --- chunking: semantic + entity aware ---------------------------------
    chunk_tokens: int = 300               # hard cap per chunk, in WordPiece sub-word tokens
    min_chunk_tokens: int = 40            # do not cut below this even on a topic shift
    chunk_overlap_tokens: int = 40        # last sentence repeated after a size-forced cut
    breakpoint_percentile: int = 30       # lowest-similarity 30% of sentence gaps are cut candidates
    entity_weight: float = 0.25           # shared entities make a gap look *more* similar
    parent_max_tokens: int = 1200         # section text handed to the LLM

    # --- embedding / rerank ------------------------------------------------
    dense_model: str = "BAAI/bge-small-en-v1.5"   # 384-d; swap for bge-m3 / MedCPT
    dense_dim: int = 384
    image_model: str = "Qdrant/clip-ViT-B-32-vision"   # multimodal: image tower
    clip_text_model: str = "Qdrant/clip-ViT-B-32-text" # multimodal: text tower (same space)
    image_dim: int = 512
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- retrieval ---------------------------------------------------------
    threads: int = field(default_factory=lambda: os.cpu_count() or 4)   # ONNX intra-op threads
    prefetch_k: int = 30                  # candidates per retriever (dense, sparse)
    fused_k: int = 8                      # after RRF -> reranked (cross-encoder cost is linear in this)
    final_k: int = 5                      # after rerank, sent to the LLM
    min_rerank_score: float = -2.0        # below this => abstain / escalate
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    rerank_blend: float = 0.0             # 0 = order by cross-encoder only; 1 = order by RRF only
    spell_correct: bool = False           # repair out-of-vocabulary query words against the index vocabulary
    org_filter: bool = False              # restrict retrieval to the organisation named in the query
    min_term_support: float = 0.0         # chunk must contain this fraction of the question's content words
    graph_alpha: float = 0.7              # personalised-PageRank continuation probability
    graph_weight: float = 1.0             # weight of the graph channel in fusion
    image_k: int = 2
    min_image_score: float = 0.29         # CLIP text->image cosine floor (relevant ~0.31, unrelated ~0.26)

    # --- generation --------------------------------------------------------
    # provider: "openrouter" (any OpenAI-compatible endpoint, incl. local Ollama/vLLM) or "anthropic"
    llm_provider: str = field(default_factory=lambda: os.getenv("RAG_LLM_PROVIDER", "openrouter"))
    llm_model: str = field(default_factory=lambda: os.getenv("RAG_LLM_MODEL", "anthropic/claude-haiku-5.5"))
    llm_base_url: str = field(default_factory=lambda: os.getenv("RAG_LLM_BASE_URL", "https://openrouter.ai/api/v1"))
    max_tokens: int = 600                 # answers are short; also bounds decode time in benchmarks

    TUNABLE_QUERY_TIME = ("prefetch_k", "fused_k", "final_k", "min_rerank_score", "rrf_k", "dense_weight", "sparse_weight",
                          "graph_weight", "rerank_blend", "graph_alpha", "min_term_support", "spell_correct", "org_filter")

    def _with_tuned(self, ws: str) -> "Config":
        """Apply workspaces/<ws>/tuned.json (written by `rag tune --apply`) unless RAG_NO_TUNED is set."""
        import json
        f = Path("workspaces") / ws / "tuned.json"
        if os.getenv("RAG_NO_TUNED") or not f.exists():
            return self
        d = json.loads(f.read_text())
        return replace(self, **{k: v for k, v in d.get("params", {}).items() if k in self.TUNABLE_QUERY_TIME})

    def with_overrides(self, **kw) -> "Config":
        return replace(self, **kw)

    def for_workspace(self, ws: str, data_dir: str | None = None) -> "Config":
        """Isolated stores per workspace so the sample KB and the synthetic benchmark KB never mix."""
        self = self._with_tuned(ws)
        if ws == "default" and not data_dir:
            return self
        base = Path("workspaces") / ws
        return replace(self, qdrant_path=str(base / "qdrant"), graph_path=str(base / "graph.json"),
                       trace_dir=str(base / "trace"), report_dir=str(base / "report"),
                       data_dir=Path(data_dir) if data_dir else self.data_dir,
                       collection=f"kb_{ws}")
