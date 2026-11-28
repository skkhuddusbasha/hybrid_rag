import json
import subprocess
import sys

from hybrid_rag.extract import fix_ocr_digits
from hybrid_rag.generate import SYSTEM, build_context
from hybrid_rag.index import data_fingerprint
from hybrid_rag.metrics import normalize, pct, summary, wer
from hybrid_rag.report import diff_html, render_bench


def test_wer_exact_cases():
    assert wer("a b c d", "a b c d")["wer"] == 0
    r = wer("the fee is $55", "the fee was $55 today")      # 1 sub + 1 ins over 4 words
    assert (r["S"], r["D"], r["I"], r["N"]) == (1, 0, 1, 4) and r["wer"] == 0.5
    assert wer("a b c", "")["D"] == 3 and wer("", "a")["wer"] == 1.0


def test_normalize_keeps_clinical_tokens_ignores_markdown():
    assert normalize("## No-show fee: $0.25 at 180/120 mmHg!") == ["no-show", "fee", "$0.25", "at", "180/120", "mmhg"]


def test_percentiles():
    assert pct([1, 2, 3, 4, 5], 50) == 3 and summary([10, 20])["p95"] == 19.5


def test_ocr_digit_repair_never_touches_words():
    assert fix_ocr_digits("fee $3o within 4o days $o.25 180/l2O") == "fee $30 within 40 days $0.25 180/120"
    assert fix_ocr_digits("look told Oct ready") == "look told Oct ready"


def test_prompt_and_context():
    from types import SimpleNamespace as N
    h = N(payload={"title": "T", "version": "1", "section": "S", "parent_text": "fee is $5"}, score=1.0)
    assert build_context([h]).startswith("[1] T (v1, S)") and "[1]" in SYSTEM


def test_synthetic_generator_is_deterministic_and_complete(tmp_path):
    for out in ("a", "b"):
        subprocess.run([sys.executable, "scripts/make_synthetic.py", "--out", str(tmp_path / out), "--clinics", "2", "--scans", "1"], check=True, capture_output=True)
    qa_a, qa_b = [(tmp_path / x / "qa.jsonl").read_text() for x in "ab"]
    assert qa_a == qa_b                                   # scans use their own RNG: facts are stable
    rows = [json.loads(l) for l in qa_a.splitlines()]
    assert len(rows) == 24 and all(r["key_fact"] and r["doc_id"] for r in rows)
    assert len(list((tmp_path / "a" / "scans").glob("*.pdf"))) == 3
    for r in rows:                                        # every key fact really is in some ground-truth file
        assert any(r["key_fact"] in f.read_text() for f in (tmp_path / "a" / "truth").glob(f"{r['doc_id']}.*"))


def test_fingerprint_changes_when_data_changes(tmp_path):
    (tmp_path / "x.md").write_text("---\ndoc_id: x\ntitle: t\ndoc_type: faq\naudience: patient\n---\nhello")
    a = data_fingerprint(tmp_path)
    (tmp_path / "y.md").write_text("---\ndoc_id: y\ntitle: t\ndoc_type: faq\naudience: patient\n---\nhi")
    assert a != data_fingerprint(tmp_path)


def test_diff_and_dashboard_render():
    assert "<del>" in diff_html("pay $30 now", "pay $3o now") and "<ins>" in diff_html("pay $30 now", "pay $3o now")
    stat = {"n": 1, "mean": 1, "p50": 1, "p95": 1, "min": 1, "max": 1}
    res = {"created": "t", "env": {"cores": 4, "dense": "d", "vector_db": "q", "llm": "m"},
           "ingestion": {"docs_per_s": 1, "chunks_per_s": 1, "embed_chunks_per_s": 1, "tokens_per_s": 1, "docs": 1, "chunks": 1, "bytes": 1,
                         "subword_tokens": 1, "pipeline_s": 1, "mb_per_s": 1, "stages_s": {"extract": 0.1, "embed_text": 0.5}},
           "extraction": {"corpus_wer": 0.1, "N": 10, "ocr_pages_per_s": 0.5, "by_format": {"pdf": {"docs": 1, "N": 10, "S": 1, "D": 0, "I": 0, "wer": 0.1}}, "worst": []},
           "retrieval": {"queries": 1, "qps_sequential": 2, "latency_ms": stat, "stage_ms_p50": {"rerank": 5}, "hit@1": 1, "hit@5": 1, "mrr": 1, "fact_recall": 1, "misses": []}}
    html = render_bench(res)
    assert "Benchmarks" in html and "scan" in html and "10.00%" in html
