"""End-to-end on the multi-format sample KB (downloads BGE + CLIP + reranker the first time)."""
import json
from pathlib import Path

import pytest

from hybrid_rag.config import Config
from hybrid_rag.index import build_index, get_client
from hybrid_rag.report import render_ingest, render_query
from hybrid_rag.retrieve import Retriever

pytestmark = pytest.mark.slow

CASES = [
    ("how much is the fee if I miss my appointment", "appointments"),   # semantic
    ("can I get my money back for an overpayment", "billing"),          # semantic + alias
    ("prior authorization turnaround", "insurance"),                    # lexical
    ("what dose of metformin", "patient-handbook"),                     # PDF + entity
    ("how much does a paper copy of my records cost", "portal-faq"),    # CSV
    ("what time does the pharmacy open", "visitor-guide"),              # HTML table
]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    cfg = Config(qdrant_path=str(d / "q"), graph_path=str(d / "g.json"), trace_dir=str(d / "t"))
    client = get_client(cfg)
    trace = build_index(cfg, client)
    return cfg, trace, Retriever(cfg, client)


@pytest.mark.parametrize("q,doc", CASES)
def test_top_hit(env, q, doc):
    assert env[2].search(q, audience="patient").hits[0].payload["doc_id"] == doc


def test_image_channel_and_threshold(env):
    r = env[2]
    assert r.search("show me a chart of blood pressure categories", "patient").images[0].payload["doc_id"] == "bp-chart"
    assert not r.search("what dose of metformin", "patient").images


def test_out_of_scope_returns_nothing(env):
    res = env[2].search("who won the football world cup", "patient")
    assert not res.hits and not res.images


def test_graph_channel_contributes(env):
    tr = env[2].search("what dose of metformin", "patient").trace
    assert tr["channels"]["graph"] and tr["q_entities"][0]["norm"] == "metformin"


def test_audience_filter(env):
    assert env[2].search("BP 180/120 symptoms", audience="staff").hits[0].payload["doc_id"] == "triage-staff"


def test_reports_render(env):
    cfg, trace, r = env
    html = render_ingest(json.loads((Path(cfg.trace_dir) / "ingest.json").read_text()))
    assert "semantic drop" in html and "##" in html and "<svg" in html
    res = r.search("what dose of metformin", "patient")
    q = render_query(res.trace, "answer", hits=res.hits, images=res.images)
    assert "Weighted RRF" in q and "Personalised" in q or "personalised" in q
