"""All models in one lazy container.

dense text   BGE-small (384-d)        -> chunks + queries
sub-word     the SAME WordPiece tokenizer BGE uses -> true token counts for chunk sizing + inspector
multimodal   CLIP ViT-B/32 (512-d)    -> image tower for figures, text tower for queries (shared space)
rerank       cross-encoder
"""
from functools import cached_property, lru_cache

import numpy as np
from fastembed import ImageEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .config import Config


class Models:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    @cached_property
    def dense(self):
        return TextEmbedding(self.cfg.dense_model, threads=self.cfg.threads)

    @cached_property
    def tokenizer(self):
        return self.dense.model.tokenizer

    @cached_property
    def clip_img(self):
        return ImageEmbedding(self.cfg.image_model, threads=self.cfg.threads)

    @cached_property
    def clip_txt(self):
        return TextEmbedding(self.cfg.clip_text_model, threads=self.cfg.threads)

    @cached_property
    def reranker(self):
        return TextCrossEncoder(self.cfg.rerank_model, threads=self.cfg.threads)

    # --- sub-word tokenization
    def subwords(self, text: str) -> list[str]:
        return self.tokenizer.encode(text, add_special_tokens=False).tokens

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    # --- embeddings (all L2-normalised float32)
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _norm(np.array(list(self.dense.passage_embed(texts)), dtype="float32"))

    def embed_query(self, q: str) -> np.ndarray:
        return _norm(np.array(list(self.dense.query_embed(q)), dtype="float32"))[0]

    def embed_images(self, paths: list[str]) -> np.ndarray:
        return _norm(np.array(list(self.clip_img.embed(paths)), dtype="float32"))

    def embed_clip_text(self, q: str) -> np.ndarray:
        return _norm(np.array(list(self.clip_txt.embed([q])), dtype="float32"))[0]


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9, None)


@lru_cache(maxsize=4)
def get_models(cfg: Config) -> Models:
    return Models(cfg)
