"""Ingestion + extraction. One entry point: extract(path) -> Extracted.

Formats: .md (YAML front matter) .txt .html .pdf .csv (FAQ tables) .png/.jpg (images)
Everything is normalised to *Markdown text* + a metadata dict, so the rest of the
pipeline (entities, chunking, indexing) is format-agnostic. Non-markdown sources take
metadata from a sidecar `<file>.meta.yaml` (or sane defaults + a visible warning).
"""
import base64
import csv
import io
import re
from dataclasses import dataclass, field
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

import yaml

TEXT_SUFFIXES = {".md", ".txt", ".html", ".htm", ".pdf", ".csv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
REQUIRED = ("doc_id", "title", "doc_type", "audience")


@dataclass
class Extracted:
    path: str
    fmt: str
    extractor: str
    meta: dict
    text: str                              # normalised markdown
    raw: str = ""                          # human-viewable view of the source (for side-by-side)
    warnings: list[str] = field(default_factory=list)
    thumb_b64: str | None = None           # images
    image_path: str | None = None
    page_offsets: list[int] = field(default_factory=list)   # pdf: char offset where each page starts

    @property
    def modality(self) -> str:
        return "image" if self.image_path else "text"


def _sidecar(path: Path) -> dict:
    sc = path.with_name(path.name + ".meta.yaml")
    return yaml.safe_load(sc.read_text()) or {} if sc.exists() else {}


def _finish_meta(meta: dict, path: Path, title_guess: str, warnings: list[str], default_type="document") -> dict:
    defaults = {"doc_id": path.stem.lower().replace(" ", "-"), "title": title_guess or path.stem,
                "doc_type": default_type, "audience": "patient"}
    for k, v in defaults.items():
        if k not in meta:
            meta[k] = v
            warnings.append(f"metadata '{k}' missing -> defaulted to {v!r} (add {path.name}.meta.yaml)")
    meta["effective_date"] = str(meta.get("effective_date", ""))
    meta["version"] = str(meta.get("version", ""))
    meta["source_file"] = path.name
    return meta


# ------------------------------------------------------------------ markdown / txt
def parse_markdown(text: str, path: str = "<memory>") -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing YAML front matter")
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm) or {}
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"{path}: front matter missing {missing}")
    return meta, body.strip()


def _md(path: Path) -> Extracted:
    raw = path.read_text(encoding="utf-8")
    w: list[str] = []
    if raw.startswith("---"):
        meta, body = parse_markdown(raw, str(path))
    else:
        meta, body = _sidecar(path), raw.strip()
    first = re.search(r"^#\s+(.*)$", body, re.M)
    meta = _finish_meta(meta, path, first.group(1) if first else "", w)
    return Extracted(str(path), path.suffix[1:], "markdown front-matter parser", meta, body, raw, w)


# ------------------------------------------------------------------ html
class _HTML(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "head", "noscript"}

    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self.meta: dict = {}
        self.title = ""
        self._skip = 0
        self._buf: list[str] = []
        self._tag = None
        self._row: list[tuple[str, str]] = []
        self._rows: list[list[tuple[str, str]]] = []
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and (a.get("name") or "").startswith("rag:"):
            self.meta[a["name"][4:]] = a.get("content", "")
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP and tag != "head":
            self._skip += 1
        if tag in {"h1", "h2", "h3", "h4", "p", "li", "td", "th"}:
            self._tag, self._buf = tag, []
        if tag == "table":
            self._rows = []
        if tag == "tr":
            self._row = []

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and tag != "head":
            self._skip = max(0, self._skip - 1)
        txt = " ".join("".join(self._buf).split())
        if tag in {"h1", "h2", "h3", "h4"} and txt and not self._skip:
            self.out.append("#" * int(tag[1]) + " " + txt)
        elif tag == "p" and txt and not self._skip:
            self.out.append(txt)
        elif tag == "li" and txt and not self._skip:
            self.out.append("- " + txt)
        elif tag in {"td", "th"}:
            self._row.append((tag, txt))
        elif tag == "tr" and self._row:
            self._rows.append(self._row)
        elif tag == "table" and self._rows:
            self.out.append(self._table())
        if tag in {"h1", "h2", "h3", "h4", "p", "li", "td", "th"}:
            self._buf = []

    def handle_data(self, d):
        if self._in_title:
            self.title += d
        if not self._skip:
            self._buf.append(d)

    def _table(self) -> str:
        head = self._rows[0]
        if all(t == "th" for t, _ in head) and len(self._rows) > 1:     # header row -> key:value lines
            names = [x for _, x in head]
            return "\n".join("- " + "; ".join(f"{n}: {v}" for n, (_, v) in zip(names, r)) for r in self._rows[1:])
        return "\n".join("- " + " | ".join(x for _, x in r) for r in self._rows)


def _html(path: Path) -> Extracted:
    raw = path.read_text(encoding="utf-8")
    p = _HTML()
    p.feed(raw)
    w: list[str] = []
    meta = _finish_meta({**p.meta, **_sidecar(path)}, path, p.title.strip(), w)
    text = "\n\n".join(p.out)
    text = re.sub(r"\n\n(- )", r"\n\1", text)          # keep list items together
    text = re.sub(r"(- [^\n]*)\n\n(?=- )", r"\1\n", text)
    return Extracted(str(path), "html", "html parser (headings/lists/tables -> markdown)", meta, text, raw, w)


# ------------------------------------------------------------------ pdf
_HEAD = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+[A-Z][^.]{2,60}|[A-Z][A-Z &/\-]{3,60})$")


@lru_cache(maxsize=1)
def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except ImportError:
        return None


_NUMTOK = re.compile(r"[$(]?[\dOolI.,:/%-]+[)%.,]?")


def fix_ocr_digits(text: str) -> str:
    """OCR confuses 0/O and 1/l/I. Inside tokens that are numeric-looking AND contain a real digit
    ($3o -> $30, 4o -> 40, $o.25 -> $0.25) map the look-alike letters back. Words are never touched."""
    def fix(m):
        t = m.group()
        return t.translate(str.maketrans("OolI", "0011")) if re.search(r"\d", t) else t
    return re.sub(r"\S+", lambda m: fix(m) if _NUMTOK.fullmatch(m.group()) else m.group(), text)


def ocr_pil(im) -> str:
    """Local OCR (RapidOCR / ONNX). Lines in reading order, joined with newlines."""
    import numpy as np
    res, _ = _ocr_engine()(np.array(im.convert("RGB")))
    return fix_ocr_digits("\n".join(r[1] for r in sorted(res or [], key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))))


def _pdf(path: Path) -> Extracted:
    from pypdf import PdfReader
    r = PdfReader(str(path))
    w: list[str] = []
    raw_pages, md_pages, offsets, pos, ocr_pages = [], [], [], 0, 0
    for i, pg in enumerate(r.pages, 1):
        t = pg.extract_text() or ""
        if len(t.strip()) < 20:                                    # no text layer -> scanned page
            if _ocr_engine() is not None:
                import pypdfium2 as pdfium
                t = ocr_pil(pdfium.PdfDocument(str(path))[i - 1].render(scale=2).to_pil())
                ocr_pages += 1
                w.append(f"page {i}: no text layer -> OCR used (check text for recognition errors)")
            else:
                w.append(f"page {i}: almost no text layer (scanned? install rapidocr-onnxruntime for OCR)")
        raw_pages.append(f"----- page {i} -----\n{t}")
        t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)                      # de-hyphenate line wraps
        paras, cur = [], []
        for line in (l.strip() for l in t.splitlines()):
            if not line:
                paras.append(" ".join(cur)); cur = []
            elif _HEAD.match(line) and not cur:
                paras.append("## " + line.title() if line.isupper() else "## " + line)
            else:
                cur.append(line)
        paras.append(" ".join(cur))
        page_md = "\n\n".join(p for p in paras if p.strip())
        offsets.append(pos)
        md_pages.append(page_md)
        pos += len(page_md) + 2
    info_title = (r.metadata.title if r.metadata and r.metadata.title else "")
    meta = _finish_meta(_sidecar(path), path, info_title, w)
    how = "pypdf text layer + line re-flow + heading heuristics" + (f" + local OCR on {ocr_pages} page(s)" if ocr_pages else "")
    return Extracted(str(path), "pdf", how, meta,
                     "\n\n".join(md_pages), "\n\n".join(raw_pages), w, page_offsets=offsets)


# ------------------------------------------------------------------ csv
def _csv(path: Path) -> Extracted:
    raw = path.read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    w: list[str] = []
    cols = {c.lower(): c for c in (rows[0].keys() if rows else [])}
    q, a = cols.get("question"), cols.get("answer")
    if q and a:
        text = "\n\n".join(f"## {r[q].strip()}\n{r[a].strip()}" for r in rows)
    else:
        w.append("no question/answer columns -> first column used as heading")
        k0 = list(rows[0].keys())[0]
        text = "\n\n".join(f"## {r[k0]}\n" + "; ".join(f"{k}: {v}" for k, v in r.items() if k != k0) for r in rows)
    meta = _finish_meta(_sidecar(path), path, path.stem.replace("_", " ").title(), w, default_type="faq")
    return Extracted(str(path), "csv", "csv rows -> one Q/A section each", meta, text, raw, w)


# ------------------------------------------------------------------ images
def _image(path: Path) -> Extracted:
    from PIL import Image
    w: list[str] = []
    sc = _sidecar(path)
    meta = _finish_meta(sc, path, sc.get("title", ""), w, default_type="figure")
    caption = " ".join(x for x in (meta.get("title"), sc.get("caption"), sc.get("alt_text")) if x)
    if not sc.get("caption"):
        w.append("no caption/alt_text in sidecar -> image is findable only via CLIP, not keywords/graph")
    im = Image.open(path).convert("RGB")
    meta["image_size"] = f"{im.width}x{im.height}"
    meta["image_path"] = str(path)
    th = im.copy(); th.thumbnail((420, 420))
    buf = io.BytesIO(); th.save(buf, "PNG")
    return Extracted(str(path), "image", "PIL decode + sidecar caption (OCR not enabled)", meta, caption,
                     f"{im.width}x{im.height} image", w, thumb_b64=base64.b64encode(buf.getvalue()).decode(),
                     image_path=str(path))


EXTRACTORS = {".md": _md, ".txt": _md, ".html": _html, ".htm": _html, ".pdf": _pdf, ".csv": _csv,
              **{s: _image for s in IMAGE_SUFFIXES}}


def extract(path: Path | str) -> Extracted:
    path = Path(path)
    return EXTRACTORS[path.suffix.lower()](path)


def discover(data_dir: Path | str) -> list[Path]:
    return sorted(p for p in Path(data_dir).rglob("*") if p.suffix.lower() in EXTRACTORS)
