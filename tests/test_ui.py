import re
from pathlib import Path

from hybrid_rag import theme
from hybrid_rag.report import ASK_PAGE, diff_html, render_workflow
from hybrid_rag.theme import CAT_COL, DOC_COL, ENT_COL, page

SRC = Path(__file__).resolve().parent.parent / "src" / "hybrid_rag"


def test_report_uses_theme_tokens_only():
    """Dark mode is a selected set of values: report code must not hard-code colours."""
    found = re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b(?![\w-])", (SRC / "report.py").read_text().replace("&#", ""))
    assert [c for c in found if c.lower() not in ("#fff", "#ffffff")] == []        # white label ink on a coloured fill is the one allowed literal


def test_theme_has_light_dark_and_validated_slots():
    css = theme.CSS
    assert ":root[data-theme=dark]" in css and "prefers-color-scheme:dark" in css
    light = dict(re.findall(r"--c([1-8]):(#[0-9a-f]{6})", css.split(":root[data-theme=dark]")[0]))
    assert light == {"1": "#257de0", "2": "#f47230", "3": "#00b894", "4": "#f2a600", "5": "#ee7fac", "6": "#008a17", "7": "#6a4ce2", "8": "#ec4647"}
    assert len(DOC_COL) == 9 and DOC_COL[-1] == theme.OTHER                       # 9th series folds into a neutral
    assert set(CAT_COL.values()) <= set(DOC_COL) and all(v.startswith("var(--") for v in ENT_COL.values())


def test_page_chrome_active_tab_and_toggle():
    html = page("T", "<p>x</p>", active="tune", q="a<b")
    assert 'href="/tune" class="on"' in html and 'id="theme"' in html and "a&lt;b" in html
    assert all(f'href="{h}"' in html for _, h, _ in theme.TABS)


def test_workflow_and_ask_pages_render():
    st = {"groups": [("Credentials", [("APIFY_TOKEN not set", False, True), ("KEY set", True, False)])]}
    html = render_workflow(st, {"workflow": "AAAA", "claude-md-workflow": "BBBB"})
    assert "data:image/png;base64,AAAA" in html and "APIFY_TOKEN not set" in html and 'class="on">Workflow' in html
    assert "<script>" in ASK_PAGE and 'class="ask"' in ASK_PAGE


def test_diff_marks_changes():
    assert "<del>" in diff_html("fee $30", "fee $3o") and "<ins>" in diff_html("fee $30", "fee $3o")


def test_page_scripts_are_valid_javascript(tmp_path):
    """Regression: a literal newline inside a JS string ('\\n' written as a real line break) silently killed the /ask page."""
    import shutil
    import subprocess
    import pytest
    if not shutil.which("node"):
        pytest.skip("node not installed")
    from hybrid_rag.report import LIVE_ANSWER
    for name, h in (("ask", ASK_PAGE), ("live", LIVE_ANSWER.replace("__Q__", "x").replace("__AUD__", "patient")), ("chrome", page("t", "x"))):
        js = "\n".join(re.findall(r"<script>(.*?)</script>", h, re.S))
        f = tmp_path / f"{name}.js"
        f.write_text(js)
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{name}: {r.stderr[:300]}"
    assert "indexOf('\\\\n')" in ASK_PAGE.replace("\n", "\\n") or "indexOf('\\n')" in ASK_PAGE   # newline is escaped, not literal
