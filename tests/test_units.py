from pathlib import Path

import numpy as np

from hybrid_rag.chunking import chunk_document, split_units
from hybrid_rag.config import Config
from hybrid_rag.entities import extract_entities
from hybrid_rag.extract import discover, extract, parse_markdown
from hybrid_rag.graph import KnowledgeGraph
from hybrid_rag.safety import triage
from hybrid_rag.tokenization import sparse_doc, tokenize

CFG = Config()


class FakeModels:
    """Deterministic stand-in: bag-of-words hash embeddings, whitespace 'sub-words'."""
    def count_tokens(self, t): return len(t.split())
    def subwords(self, t): return t.split()
    def embed_passages(self, texts):
        out = np.zeros((len(texts), 64))
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, hash(w) % 64] += 1
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)


def test_tokenizer_keeps_negation_doses_drops_question_words():
    t = tokenize("What if I do NOT take 10mg of E11.9")
    assert "not" in t and "10mg" in t and "mg" in t and "e11.9" in t and "what" not in t


def test_abbreviation_expansion():
    assert set(tokenize("BP")) == set(tokenize("blood pressure"))


def test_sparse_unique_indices():
    idx, val = sparse_doc("pain pain pain relief")
    assert len(idx) == len(set(idx)) == 2


def test_entities_regex_and_gazetteer():
    es = {(e.type, e.norm) for e in extract_entities("Take metformin 500 mg; fee is $35.50 within 7 to 10 days. BP 180/120")}
    assert {("DRUG", "metformin"), ("DOSE", "500 mg"), ("MONEY", "$35.50"), ("DURATION", "7 to 10 days"), ("BP_READING", "180/120")} <= es
    assert ("CONDITION", "hypertension") in {(e.type, e.norm) for e in extract_entities("high blood pressure")}


def test_sentence_split_respects_abbreviations_and_entities():
    text = "Ask Dr. Smith about the $35.50 fee. Then pay."
    us = split_units(text, 0, extract_entities(text))
    assert [u.text for u in us] == ["Ask Dr. Smith about the $35.50 fee.", "Then pay."]


def test_extract_all_formats():
    fmts = {p.suffix: extract(p) for p in discover("data/raw")}
    assert "Department: Pharmacy; Hours: 8 AM to 6 PM" in fmts[".html"].text and "alert" not in fmts[".html"].text
    assert fmts[".csv"].text.startswith("## How do I reset") and fmts[".pdf"].page_offsets
    assert fmts[".png"].thumb_b64 and fmts[".md"].meta["doc_id"]


def test_chunks_trace_and_stable_ids():
    ex = next(extract(p) for p in discover("data/raw") if p.name == "appointments.md")
    ents = extract_entities(ex.text)
    a, ta = chunk_document(ex, ents, CFG, FakeModels())
    b, _ = chunk_document(ex, ents, CFG, FakeModels())
    assert [c.id for c in a] == [c.id for c in b]
    fee = next(c for c in a if "$35" in c.text)
    assert fee.text.startswith("Appointment Scheduling and Cancellation > Appointments > Cancellation")
    assert any(x["reason"].startswith("heading") for x in ta["boundaries"])


def test_size_limit_and_semantic_cut():
    from hybrid_rag.extract import Extracted
    para = " ".join(f"Sentence number {i} explains the policy in detail." for i in range(120))
    ex = Extracted("x", "md", "t", {"doc_id": "x", "title": "T", "doc_type": "faq", "audience": "patient"}, "# H\n" + para)
    cs, tr = chunk_document(ex, [], Config(chunk_tokens=100), FakeModels())
    assert len(cs) > 3 and all(len(c.text.split()) < 130 for c in cs)
    assert any("size limit" in b["reason"] for b in tr["boundaries"])


def test_front_matter_validated():
    try:
        parse_markdown("---\ntitle: x\n---\nbody")
    except ValueError as e:
        assert "doc_id" in str(e)
    else:
        raise AssertionError


def test_graph_multihop(tmp_path):
    kg = KnowledgeGraph()
    kg.add_chunk("a", "d1", "D1", [{"type": "DRUG", "norm": "metformin"}, {"type": "CONDITION", "norm": "diabetes"}])
    kg.add_chunk("b", "d2", "D2", [{"type": "CONDITION", "norm": "diabetes"}, {"type": "SERVICE", "norm": "telehealth"}])
    kg.add_chunk("c", "d3", "D3", [{"type": "SERVICE", "norm": "parking"}])
    res = kg.search([{"type": "DRUG", "norm": "metformin"}])
    ids = [r[0] for r in res]
    assert ids[0] == "a" and ids.index("b") < ids.index("c")        # b reached via metformin→diabetes
    kg.save(str(tmp_path / "g.json"))
    assert KnowledgeGraph.load(str(tmp_path / "g.json")).stats() == kg.stats()


def test_triage():
    assert triage("I have chest pain") and "988" in triage("i want to end my life") and triage("cancel my appointment") is None
