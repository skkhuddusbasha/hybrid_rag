"""Medical-aware lexical tokenizer for the sparse (BM25) side.

Differences from a generic analyzer:
 * keeps negations (no/not/without/never) - "do not take" != "take"
 * keeps dose/code tokens whole AND split: "10mg" -> 10mg, 10, mg ; "e11.9" -> e11.9, e11
 * expands common clinical abbreviations on both documents and queries
 * light suffix stemming (plural / -ing / -ed)
Dense embeddings use the embedding model's own WordPiece/BPE tokenizer; this one is
only for the sparse index. Hashing tokens to ints gives a fixed vocabulary for Qdrant
sparse vectors, with IDF applied server-side (Modifier.IDF).
"""
import re
import zlib
from collections import Counter

STOP = frozenset("""a an and are as at be by for from has have in is it its of on or that the
this to was were will with you your we our i can may what how which who whom when where why do does did my me if any there about please""".split())

ABBREV = {
    "bp": "blood pressure", "htn": "hypertension", "dm": "diabetes", "t2dm": "type 2 diabetes",
    "mi": "myocardial infarction heart attack", "er": "emergency room", "ed": "emergency department",
    "pcp": "primary care physician", "rx": "prescription", "otc": "over the counter",
    "ehr": "electronic health record", "phi": "protected health information",
    "pt": "patient", "dx": "diagnosis", "tx": "treatment", "sob": "shortness of breath",
}

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_ALNUM = re.compile(r"\d+|[a-z]+")


def _stem(w: str) -> str:
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        for w in ABBREV.get(raw, raw).split():
            if w in STOP:
                continue
            toks.append(_stem(w))
            parts = [p for p in re.split(r"[.\-/]", w) if p]
            if len(parts) > 1:                       # e11.9, follow-up
                toks.extend(_stem(p) for p in parts)
            elif re.search(r"\d", w) and re.search(r"[a-z]", w):  # 10mg
                toks.extend(_ALNUM.findall(w))
    return toks


def _hash(tok: str) -> int:
    return zlib.crc32(tok.encode()) & 0x7FFFFFFF


def sparse_doc(text: str, k1: float = 1.2, b: float = 0.75, avgdl: float = 120.0):
    """BM25 term-frequency saturation + length norm; Qdrant multiplies by IDF."""
    toks = tokenize(text)
    dl, tf = len(toks), Counter(toks)
    acc: dict[int, float] = {}
    for t, f in tf.items():
        acc[_hash(t)] = acc.get(_hash(t), 0.0) + f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
    return list(acc.keys()), list(acc.values())


def sparse_query(text: str):
    ids = sorted({_hash(t) for t in tokenize(text)})
    return ids, [1.0] * len(ids)
