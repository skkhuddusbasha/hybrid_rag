"""Visual inspector: renders the ingestion trace and per-query traces as self-contained HTML
(no JS, no CDN, works offline) so every stage can be validated by eye."""
import base64
import html
import io
import re
from pathlib import Path

from .entities import extract_entities
from .tokenization import tokenize

from .theme import CAT_COL, CK, DOC_COL, ENT_COL, C, CSS, esc, page  # noqa: F401  (design tokens + chrome)


# ------------------------------------------------------------------ primitives
def bar(v, vmax, cls=""):
    w = max(0, min(100, 100 * v / vmax if vmax else 0))
    return f'<div class="bar {cls}"><div style="width:{w:.0f}%"></div></div>'


def strip(vals):
    m = max((abs(v) for v in vals), default=1) or 1
    cells = []
    for v in vals:
        a = abs(v) / m
        col = f"rgba(211,47,47,{a:.2f})" if v >= 0 else f"rgba(25,118,210,{a:.2f})"
        cells.append(f'<span style="background:{col}" title="{v}"></span>')
    return f'<div class="strip">{"".join(cells)}</div>'


def chips(subwords):
    return "".join(f'<span class="sw{" cont" if t.startswith("##") else ""}">{esc(t)}</span>' for t in subwords)


def ent_legend(types):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{ENT_COL.get(t, "var(--other)")}"></i>{t}</span>' for t in sorted(types)) + "</div>"


def annotate(text, chunks=(), ents=(), boundaries=()):
    """Text with chunk background colours, entity underlines, chunk badges and cut markers."""
    cuts = {0, len(text)}
    for c in chunks:
        cuts |= {c["start"], c["end"]}
    for e in ents:
        cuts |= {e["start"], e["end"]}
    for b in boundaries:
        cuts.add(b["pos"])
    pts = sorted(p for p in cuts if 0 <= p <= len(text))
    bmap = {b["pos"]: b for b in boundaries}
    out = []
    for a, b in zip(pts, pts[1:]):
        if a in bmap:
            bd = bmap[a]
            tip = esc(f'{bd["decision"].upper()}: {bd["reason"]}' + (f' | sim={bd["sim"]:.2f} adj={bd["adj"]:.2f}' if bd["sim"] is not None else ""))
            out.append(f'<span class="cut" title="{tip}">✂</span>' if bd["decision"] == "break"
                       else f'<span class="keep" title="{tip}">┊</span>')
        for c in chunks:
            if c["start"] == a:
                out.append(f'<span class="cb" title="{esc(c["header"])}">#{c["index"]}</span>')
        seg = esc(text[a:b])
        e = next((e for e in ents if e["start"] <= a and b <= e["end"]), None)
        if e:
            seg = f'<mark class="ent" style="--ec:{ENT_COL.get(e["type"], "var(--other)")}" title="{e["type"]}: {esc(e["norm"])}">{seg}</mark>'
        cs = [c for c in chunks if c["start"] <= a and b <= c["end"]]
        if cs:
            seg = f'<span class="ck" style="background:{CK[cs[-1]["index"] % 8]}">{seg}</span>'
        out.append(seg)
    return f'<div class="doc-text">{"".join(out)}</div>'


def hl_terms(text, matched):
    m = set(matched)
    return "".join(f"<mark>{esc(w)}</mark>" if re.match(r"\w", w) and set(tokenize(w)) & m else esc(w)
                   for w in re.findall(r"\w+|\W+", text))


def thumb_b64(path, size=300):
    from PIL import Image
    im = Image.open(path).convert("RGB"); im.thumbnail((size, size))
    b = io.BytesIO(); im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


# ------------------------------------------------------------------ ingestion report
def scatter_svg(docs):
    fmts = sorted({d["fmt"] for d in docs})
    col = {f: C[i] if i < 8 else "var(--other)" for i, f in enumerate(fmts)}
    pts = [(c, d) for d in docs for c in d["chunks"] if c["x"] is not None]
    if len(pts) < 3:
        return "<p class='sub'>need ≥3 text chunks</p>"
    xs, ys = [c["x"] for c, _ in pts], [c["y"] for c, _ in pts]
    sx = lambda v: 50 + (v - min(xs)) / ((max(xs) - min(xs)) or 1) * 740
    sy = lambda v: 30 + (v - min(ys)) / ((max(ys) - min(ys)) or 1) * 340
    r = 9 if len(pts) < 60 else 6                                   # 2px surface ring keeps overlapping marks separable
    s = ['<svg viewBox="0 0 840 410" width="840"><g stroke="var(--grid)"><path d="M50 30v340M50 370h740"/></g>']
    for c, d in pts:
        s.append(f'<circle cx="{sx(c["x"]):.0f}" cy="{sy(c["y"]):.0f}" r="{r}" fill="{col[d["fmt"]]}" stroke="var(--surface)" stroke-width="2" opacity=".92">'
                 f'<title>{esc(d["title"])} · {d["fmt"]}\n{esc(c["header"])}\n{esc(c["text"][:120])}</title></circle>')
        if len(pts) < 40:
            s.append(f'<text x="{sx(c["x"]):.0f}" y="{sy(c["y"]) + 3.5:.0f}" font-size="9.5" fill="#fff" text-anchor="middle" style="fill:#fff;pointer-events:none">{c["index"]}</text>')
    s.append('<text x="50" y="396" class="mut" font-size="11">PC1 →</text><text x="12" y="32" class="mut" font-size="11">PC2</text>')
    leg = "".join(f'<span><i style="background:{col[f]}"></i>{f} · {sum(1 for _, d in pts if d["fmt"] == f)} chunks</span>' for f in fmts)
    return "".join(s) + f'</svg><div class="legend">{leg}</div><p class="sub">Each dot is a text chunk; colour = source format. Hover for the chunk. Same-topic chunks sit together.</p>'


def graph_svg(t):
    lay, nodes = t["graph_layout"], t["graph"]
    xs, ys = [p[0] for p in lay.values()], [p[1] for p in lay.values()]
    sx = lambda v: 50 + (v - min(xs)) / ((max(xs) - min(xs)) or 1) * 1000
    sy = lambda v: 40 + (v - min(ys)) / ((max(ys) - min(ys)) or 1) * 620
    st = {"NEXT": 'stroke="var(--axis)" stroke-dasharray="4 3"', "CO_OCCURS": 'stroke="var(--c4)" stroke-width="1.6" opacity=".8"', "MENTIONS": 'stroke="var(--grid)"'}
    s = ['<svg viewBox="0 0 1100 700" width="1100">']
    for a, b, rel in t["graph_edges"]:
        s.append(f'<line x1="{sx(lay[a][0]):.0f}" y1="{sy(lay[a][1]):.0f}" x2="{sx(lay[b][0]):.0f}" y2="{sy(lay[b][1]):.0f}" {st[rel]}/>')
    for n, d in nodes.items():
        if d["kind"] == "doc":
            continue
        x, y = sx(lay[n][0]), sy(lay[n][1])
        if d["kind"] == "entity":
            s.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="6" fill="{ENT_COL.get(d["etype"], "var(--other)")}" stroke="var(--surface)" stroke-width="2"><title>{d["etype"]}: {esc(d["label"])}</title></circle>'
                     f'<text x="{x + 9:.0f}" y="{y + 4:.0f}" font-size="10">{esc(d["label"])}</text>')
        else:
            col = "var(--c3)" if d["kind"] == "image" else "var(--c1)"
            s.append(f'<rect x="{x - 8:.0f}" y="{y - 8:.0f}" width="16" height="16" rx="{8 if d["kind"] == "chunk" else 3}" fill="{col}" stroke="var(--surface)" stroke-width="2"><title>{esc(d["label"])}</title></rect>'
                     f'<text x="{x + 11:.0f}" y="{y + 4:.0f}" font-size="9.5" class="mut">{esc(d["label"][:26])}</text>')
    return "".join(s) + ("</svg><div class='legend'><span><i style='background:var(--c1)'></i>text chunk</span><span><i style='background:var(--c3)'></i>image</span>"
                         "<span><i style='background:var(--c2)'></i>entity (colour = type family)</span><span>── mentions</span><span style='color:var(--c4)'>── co-occurs</span><span>- - next chunk</span></div>")


def doc_checks(d, lim):
    ok, warn = [], []
    warn += d["warnings"]
    if len(d["text"].strip()) < 20:
        warn.append("extraction produced (almost) no text")
    big = [c for c in d["chunks"] if c["n_tokens"] > lim["chunk_tokens"] * 1.25]
    (warn if big else ok).append(f"{len(big)} chunk(s) exceed the {lim['chunk_tokens']}-token cap" if big
                                 else f"all {len(d['chunks'])} chunk(s) within the {lim['chunk_tokens']}-token cap (model limit {lim['max_seq']})")
    tiny = [c for c in d["chunks"] if c["n_tokens"] < 15]
    if tiny:
        warn.append(f"{len(tiny)} very small chunk(s) (<15 tokens): check headings/lists")
    (warn if not d["entities"] else ok).append("no entities found: graph channel cannot reach this document" if not d["entities"]
                                                else f"{len(d['entities'])} entity mentions → graph links")
    return ok, warn


def render_ingest(t: dict) -> str:
    lim, docs = t["limits"], t["docs"]
    n_ch = sum(len(d["chunks"]) for d in docs)
    n_ent = sum(len(d["entities"]) for d in docs)
    types = {e["type"] for d in docs for e in d["entities"]}
    g = t["graph_stats"]
    b = [f"<h1>Ingestion inspector</h1><p class='sub'>built {t['created']} in {t['seconds']}s</p>",
         '<div class="cards">' + "".join(f'<div class="card"><span class="sub">{k}</span><b class="big">{v}</b></div>' for k, v in
         [("documents", len(docs)), ("chunks", n_ch), ("images", t["index"]["images"]), ("entity mentions", n_ent),
          ("graph nodes", g["nodes"]), ("graph edges", g["edges"])]) + "</div>",
         '<div class="pipe"><span class="st">1 ingest</span><i>→</i><span class="st">2 extract</span><i>→</i><span class="st">3 entities</span><i>→</i>'
         '<span class="st">4 semantic+entity chunk</span><i>→</i><span class="st">5 sub-word tokens</span><i>→</i><span class="st">6 embed (BGE + CLIP)</span><i>→</i>'
         '<span class="st">7 dual index: Qdrant + graph</span></div>',
         "<h4>Legend</h4>" + ent_legend(types) + '<div class="legend">' + "".join(
             f'<span><i style="background:{CK[i]};border:1px solid var(--axis)"></i>chunk colour {i}</span>' for i in range(4)) +
         '<span><span class="cut">✂</span> cut</span><span><span class="keep">┊</span> kept together (hover for why)</span>'
         '<span><span class="cb">#n</span> chunk start</span><span><span class="sw cont">##x</span> sub-word continuation</span></div>']
    for i, d in enumerate(docs):
        ok, warn = doc_checks(d, lim)
        b.append(f'<details class="doc"{" open" if i == 0 else ""}><summary>{esc(d["title"])}<span class="badge">{d["fmt"]}</span>'
                 f'<span class="badge">{len(d["chunks"])} chunks</span><span class="badge">{len(d["entities"])} entities</span>'
                 f'{"<span class=\"badge warn\">⚠ " + str(len(warn)) + "</span>" if warn else "<span class=\"badge ok\">✓ clean</span>"}</summary><div class="in">')
        b.append("<h4>Validation checks</h4><ul>" + "".join(f"<li class='ok'>✓ {esc(x)}</li>" for x in ok) +
                 "".join(f"<li class='warn'>⚠ {esc(x)}</li>" for x in warn) + "</ul>")
        # 1 extraction
        b.append(f"<h4>1 · Ingestion &amp; extraction <span class='sub'>({esc(d['path'])} → {esc(d['extractor'])})</span></h4>")
        if d["thumb"]:
            b.append(f'<div class="two"><div><div class="sub">source image</div><img class="th" src="data:image/png;base64,{d["thumb"]}"></div>'
                     f'<div><div class="sub">text used for keyword / entity / graph indexing (sidecar caption)</div><pre class="raw">{esc(d["text"])}</pre></div></div>')
        else:
            tr = " … (truncated)" if d["raw_truncated"] else ""
            b.append(f'<div class="two"><div><div class="sub">RAW source</div><pre class="raw">{esc(d["raw"])}{tr}</pre></div>'
                     f'<div><div class="sub">EXTRACTED markdown (what the pipeline sees)</div><pre class="raw">{esc(d["text"])}</pre></div></div>')
        b.append("<p class='kv'>metadata: " + esc(", ".join(f"{k}={v}" for k, v in d["meta"].items() if k not in ("image_path",))) + "</p>")
        # 2 entities
        b.append("<h4>2 · Entity extraction <span class='sub'>(regex values + medical gazetteer; hover for type → normalised form)</span></h4>")
        b.append(annotate(d["text"], ents=d["entities"]))
        cnt = {}
        for e in d["entities"]:
            cnt.setdefault((e["type"], e["norm"]), []).append(e["text"])
        b.append("<table><tr><th>type</th><th>normalised</th><th>surface forms</th><th>count</th></tr>" + "".join(
            f'<tr><td><i style="display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;background:{ENT_COL.get(k[0], "var(--other)")}"></i><b>{k[0]}</b></td><td>{esc(k[1])}</td><td>{esc(", ".join(sorted(set(v))))}</td><td class="num">{len(v)}</td></tr>'
            for k, v in sorted(cnt.items())) + "</table>")
        # 3 chunking
        thr = d["threshold"]
        b.append(f"<h4>3 · Semantic + entity chunking <span class='sub'>(cut threshold on adjusted similarity = {thr:.3f})</span></h4>" if thr is not None
                 else "<h4>3 · Chunking <span class='sub'>(too few sentence gaps for a similarity threshold: heading cuts + size cap only)</span></h4>")
        b.append(annotate(d["text"], d["chunks"], d["entities"], d["boundaries"]))
        if d["boundaries"]:
            b.append("<table><tr><th>decision</th><th>cosine</th><th>entity overlap</th><th>adjusted</th><th>reason</th><th>left | right</th></tr>" + "".join(
                f'<tr class="{"brk" if x["decision"] == "break" else ""}"><td>{"✂ cut" if x["decision"] == "break" else "┊ keep"}</td>'
                f'<td class="num">{"" if x["sim"] is None else f"{x['sim']:.3f}"}</td><td class="num">{"" if x["ent_overlap"] is None else f"{x['ent_overlap']:.2f}"}</td>'
                f'<td class="num">{"" if x["adj"] is None else f"{x['adj']:.3f}"}</td><td>{esc(x["reason"])}</td>'
                f'<td class="sub">…{esc(x["left"][-40:])} <b>|</b> {esc(x["right"][:40])}…</td></tr>' for x in d["boundaries"]) + "</table>")
        # 4+5 tokens & embeddings per chunk
        b.append("<h4>4 · Sub-word tokens &nbsp;·&nbsp; 5 · Embeddings <span class='sub'>(per chunk)</span></h4>")
        for c in d["chunks"]:
            e_t = ", ".join(sorted({f'{e["type"]}:{e["norm"]}' for e in c["entities"]})) or "—"
            b.append(f'<div class="chunk" style="--c:{DOC_COL[i % 9]}"><h5>#{c["index"]} · {esc(c["header"])}'
                     f'{f" · page {c['page']}" if c["page"] else ""} <span class="badge">{c["n_tokens"]} sub-word tokens</span></h5>'
                     f'<div class="sub">{esc(c["text"][:300])}{"…" if len(c["text"]) > 300 else ""}</div>'
                     f'<div style="display:flex;gap:8px;align-items:center;margin:4px 0"><span class="sub">size</span><div style="width:240px">{bar(c["n_tokens"], lim["max_seq"], "lim")}</div>'
                     f'<span class="sub">{c["n_tokens"]}/{lim["max_seq"]} model limit (cap {lim["chunk_tokens"]})</span></div>'
                     f'<div><span class="sub">WordPiece:</span> {chips(c["subwords"])}</div>'
                     f'<div class="sub" style="margin-top:4px">BM25 terms (word-level, medical tokenizer): {esc(" ".join(f"{k}×{v}" if v > 1 else k for k, v in c["bm25"][:40]))}</div>'
                     f'<div class="sub">entities: {esc(e_t)}</div>'
                     f'<div class="sub" style="margin-top:4px">{c["vec_kind"]} · first 64 of {c["vec_dim"]} dims (red + / blue −) · ‖v‖={c["vec_norm"]} · min/max/mean/std={c["vec_stats"]} · sparse non-zeros={c["sparse_nnz"]}</div>'
                     f'{strip(c["vec_head"])}</div>')
        b.append("</div></details>")
    b.append("<h2>Embedding space (PCA of text chunk vectors)</h2><p class='sub'>Chunks on the same topic should sit together; hover for text.</p>" + scatter_svg(docs))
    b.append("<h2>Knowledge graph (second index)</h2>" + graph_svg(t))
    ix = t["index"]
    b.append("<h2>Dual index summary</h2><table>" + "".join(f"<tr><th>{k}</th><td>{esc(str(v))}</td></tr>" for k, v in [
        ("vector DB", f'Qdrant collection “{ix["collection"]}”: {ix["points"]} points ({ix["text_chunks"]} text, {ix["images"]} image)'),
        ("dense vector", ix["dense"]), ("sparse vector", ix["sparse"]), ("image vector", ix["image"]),
        ("graph engine", "NetworkX property graph: " + ", ".join(f"{k}={v}" for k, v in g.items()))]) + "</table>")
    return page("Ingestion inspector", "".join(b))


# ------------------------------------------------------------------ query report
def render_query(tr: dict, route="answer", message=None, answer=None, hits=(), images=()) -> str:
    q, ch = tr["query"], tr["channels"]
    b = [f"<h1>Query inspector</h1><h3>“{esc(q)}”</h3>"]
    if route == "emergency":
        b.append(f'<div class="banner b-emergency">Rule-based emergency triage fired before retrieval:<br>{esc(message)}</div>')
        return page("Query inspector", "".join(b), active="query", q=q)
    if route == "answer" and answer is None:
        b.append(LIVE_ANSWER.replace("__Q__", html.escape(tr["query"], quote=True)).replace("__AUD__", esc(tr.get("audience") or "patient")))
    # understanding
    b.append("<h2>1 · Query understanding</h2>")
    qe = tr["q_entities"]
    b.append("<table><tr><th>entities found in query (seed the graph)</th><td>" + (" ".join(
        f'<span class="badge" style="background:{ENT_COL.get(e["type"], "var(--other)")};color:#fff">{e["type"]}: {esc(e["norm"])}</span>' for e in qe) or "<i>none → graph channel relies on vector hits</i>") + "</td></tr>"
        f'<tr><th>WordPiece sub-words (dense)</th><td>{chips(tr["q_subwords"])}</td></tr>'
        f'<tr><th>BM25 tokens (sparse)</th><td>{esc(" ".join(tr["q_bm25"]))}</td></tr>'
        f'<tr><th>query embedding (64 dims)</th><td>{strip(tr["q_dense_head"])}</td></tr></table>')
    # channels
    b.append("<h2>2 · Retrieval channels (each ranked independently)</h2><div class='col4'>")
    mx = lambda rows: max((r["score"] for r in rows), default=1) or 1
    def rows_html(rows, extra):
        return "<table><tr><th>#</th><th>score</th><th>chunk</th></tr>" + "".join(
            f'<tr><td>{r["rank"]}</td><td class="num">{r["score"]}{bar(r["score"], mx(rows))}</td><td><b>{esc(r["header"])}</b><br>{extra(r)}</td></tr>'
            for r in rows[:8]) + "</table>" if rows else "<i>no results</i>"
    b.append(f'<div class="panel"><h3>Dense · BGE + HNSW (cosine)</h3>{rows_html(ch["dense"], lambda r: f"<span class=sub>{esc(r["snippet"][:110])}…</span>")}</div>')
    b.append(f'<div class="panel"><h3>Sparse · BM25 (matched terms highlighted)</h3>{rows_html(ch["sparse"], lambda r: f"<span class=sub>{hl_terms(r["snippet"][:130], r["matched"])}…<br>matched: {esc(", ".join(r["matched"]))}</span>")}</div>')
    def gpath(r):
        return "<div class='path'>" + " → ".join(f'<b class="{k}">{esc(l[:28])}</b>' for l, k in zip(r["path"], r["kinds"])) + "</div>"
    b.append(f'<div class="panel"><h3>Graph · personalised PageRank over entities</h3>{rows_html(ch["graph"], gpath)}</div>')
    imgs = "".join(
        f'<tr class="{"final" if r["passed"] else ""}"><td>{r["rank"]}</td><td class="num">{r["score"]}</td><td><b>{esc(r["header"])}</b> {"✓" if r["passed"] else "<span class=sub>(below threshold)</span>"}'
        + (f'<br><img class="th" src="data:image/png;base64,{thumb_b64(r["thumb_path"], 200)}">' if r.get("thumb_path") and Path(r["thumb_path"]).exists() else "") + "</td></tr>"
        for r in ch["image"])
    b.append(f'<div class="panel"><h3>Image · CLIP text→image (multimodal)</h3><table><tr><th>#</th><th>cos</th><th>figure</th></tr>{imgs}</table></div></div>')
    # fusion
    b.append("<h2>3 · Weighted RRF fusion</h2><table><tr><th>chunk</th><th>dense</th><th>sparse</th><th>graph</th><th>RRF score</th></tr>" + "".join(
        f'<tr><td>{esc(f["header"])}</td>' + "".join(f'<td class="num">{f["ranks"].get(c, "–")}</td>' for c in ("dense", "sparse", "graph")) +
        f'<td class="num">{f["rrf"]:.4f}{bar(f["rrf"], tr["fused"][0]["rrf"])}</td></tr>' for f in tr["fused"][:12]) + "</table>")
    # rerank
    b.append("<h2>4 · Cross-encoder rerank &amp; parent de-dupe</h2>")
    thr = tr.get("min_rerank_score")
    final = set(tr.get("final_ids", []))
    rr = tr.get("reranked", [])
    b.append(f"<p class='sub'>abstain threshold = {thr}; green = sent to the LLM; struck = same parent section already selected</p><table><tr><th>score</th><th>chunk</th></tr>" + "".join(
        f'<tr class="{"final" if r["id"] in final else ""}"><td class="num">{r["score"]}</td><td class="{"" if r["id"] in final else "drop"}">{esc(r["header"])}</td></tr>' for r in rr[:10]) + "</table>")
    cls = {"answer": "b-answer", "escalate": "b-escalate"}[route]
    b.append(f'<div class="banner {cls}">Decision: {route.upper()}' + (f" — best rerank {rr[0]['score']}, threshold {thr}; {len(hits)} text chunk(s) + {len(images)} figure(s) kept" if rr else " — no candidates") + "</div>")
    # context
    b.append("<h2>5 · Context sent to the LLM</h2>")
    qn = {e["norm"] for e in qe}
    for h in hits:
        p = h.payload
        ents = [e.to_dict() for e in extract_entities(p["parent_text"]) if e.norm in qn]
        b.append(f'<div class="ctx"><b>{esc(p["title"])}</b> · v{esc(p["version"])} · {esc(p["section"] or "overview")} · rerank {h.score:.2f}'
                 f'{annotate(p["parent_text"], ents=ents)}</div>')
    for h in images:
        p = h.payload
        b.append(f'<div class="ctx"><b>Figure: {esc(p["title"])}</b> · CLIP cos {h.score:.3f}<br><img class="th" src="data:image/png;base64,{thumb_b64(p["image_path"])}"></div>')
    if answer:
        b.append(f'<h2>6 · Answer</h2><div class="ctx"><pre style="white-space:pre-wrap;font:14px system-ui;margin:0">{esc(answer)}</pre></div>')
    return page("Query inspector", "".join(b), active="query", q=q)


LIVE_ANSWER = """<h2>Answer</h2><div class="ctx" id="llm" style="min-height:64px;font-size:15.5px;line-height:1.65;white-space:pre-wrap"><span class="sub">generating…</span></div>
<div class="sub" id="llm-stats"></div>
<script>(async()=>{const el=document.getElementById('llm'),st=document.getElementById('llm-stats');let text='',first=null;const t0=performance.now();
try{const r=await fetch('/api/ask?q='+encodeURIComponent(new DOMParser().parseFromString('__Q__','text/html').body.textContent)+'&audience=__AUD__');const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
while(true){const {done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let k;while((k=buf.indexOf('\\n'))>=0){const ln=buf.slice(0,k);buf=buf.slice(k+1);if(!ln)continue;const ev=JSON.parse(ln);
if(ev.type==='token'){if(first===null)first=performance.now()-t0;text+=ev.text;el.textContent=text}
else if(ev.type==='done'){st.textContent='first token '+Math.round(first)+' ms · LLM TTFT '+Math.round(ev.ttft_ms)+' ms · '+ev.tokens+' tokens · '+ev.decode_tok_s+' tok/s'}
else if(ev.type==='error'){el.innerHTML='<span class="bad">'+ev.message+'</span>'}}}}
catch(e){el.innerHTML='<span class="sub">Live answers need the web server (rag serve). '+e+'</span>'}})();</script>"""


# ------------------------------------------------------------------ benchmark dashboard
import difflib


def diff_html(ref: str, hyp: str) -> str:
    from .metrics import normalize
    r, h = normalize(ref), normalize(hyp)
    out = []
    for op, a, b, c, d in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(esc(" ".join(r[a:b])))
        else:
            if b > a:
                out.append(f"<del>{esc(' '.join(r[a:b]))}</del>")
            if d > c:
                out.append(f"<ins>{esc(' '.join(h[c:d]))}</ins>")
    return " ".join(out)


def _hbars(items, unit="ms", colors=DOC_COL):
    tot = sum(v for _, v in items) or 1
    seg = "".join(f'<span style="width:{100 * v / tot:.2f}%;background:{colors[i % 9]}" title="{k}: {v}{unit}"></span>' for i, (k, v) in enumerate(items))
    leg = "".join(f'<span style="margin-right:12px;font-size:12.5px"><i style="display:inline-block;width:11px;height:11px;background:{colors[i % 9]};border-radius:2px;margin-right:4px"></i>{k} <b>{v}{unit}</b> ({100 * v / tot:.0f}%)</span>' for i, (k, v) in enumerate(items))
    return f'<div class="hbar">{seg}</div><div>{leg}</div>'


def _card(label, val, sub=""):
    return f'<div class="card"><span class="sub">{label}</span><b class="big">{val}</b><span class="sub">{sub}</span></div>'


def render_bench(r: dict) -> str:
    ing, ex, rt, gen = r["ingestion"], r["extraction"], r["retrieval"], r.get("generation", {})
    b = [f"<h1>Benchmarks</h1><p class='sub'>run {r['created']} · {r['env']['cores']} cores · {esc(r['env']['dense'])} · {esc(r['env']['vector_db'])} · LLM {esc(r['env']['llm'])}</p>"]
    cards = [_card("ingest docs/s", ing["docs_per_s"], f'{ing["docs"]} docs, {ing["chunks"]} chunks'),
             _card("ingest chunks/s", ing["chunks_per_s"], f'{ing["tokens_per_s"]} sub-word tok/s'),
             _card("embedding chunks/s", ing["embed_chunks_per_s"], "BGE, CPU"),
             _card("retrieval p50", f'{rt["latency_ms"]["p50"]} ms', f'p95 {rt["latency_ms"]["p95"]} ms'),
             _card("retrieval QPS", rt["qps_sequential"], "sequential, 1 thread")]
    if "ttft_ms" in gen:
        cards += [_card("LLM first token p50", f'{gen["ttft_ms"]["p50"]:.0f} ms', f'p95 {gen["ttft_ms"]["p95"]:.0f} ms'),
                  _card("end-to-end first token", f'{gen["e2e_first_token_ms"]["p50"]:.0f} ms', "retrieval + LLM TTFT, p50"),
                  _card("decode (billed tok/s)", f'{gen["decode_tok_s"]["p50"]:.0f} tok/s', "upper bound: provider tokens include hidden ones")]
    cards += [_card("extraction WER", f'{100 * ex["corpus_wer"]:.2f}%', f'{ex["N"]} ref words' + (f' · OCR {ex["ocr_pages_per_s"]} pages/s' if ex.get("ocr_pages_per_s") else '')),
              _card("Hit@1 / Hit@5", f'{100 * rt["hit@1"]:.0f}% / {100 * rt["hit@5"]:.0f}%', f'MRR {rt["mrr"]:.3f}'),
              _card("key-fact in context", f'{100 * rt["fact_recall"]:.0f}%', "answerable from retrieved text")]
    if "answer_wer" in gen:
        cards += [_card("answer WER (mean)", f'{100 * gen["answer_wer"]["mean"]:.0f}%', "vs reference sentence"),
                  _card("fact accuracy", f'{100 * gen["fact_accuracy"]:.0f}%', f'cited {100 * gen["citation_rate"]:.0f}%')]
    b.append('<div class="cards">' + "".join(cards) + "</div>")

    b.append("<h2>Ingestion throughput</h2>" + _hbars([(k, round(v * 1000)) for k, v in ing["stages_s"].items() if v]) +
             f'<p class="sub">{ing["docs"]} docs · {ing["bytes"] / 1e6:.2f} MB · {ing["subword_tokens"]} sub-word tokens in {ing["pipeline_s"]} s '
             f'→ {ing["docs_per_s"]} docs/s · {ing["mb_per_s"]} MB/s. Model load time excluded.</p>')
    b.append("<h2>Retrieval latency per stage (p50)</h2>" + _hbars(list(rt["stage_ms_p50"].items()), "ms") +
             f'<p class="sub">{rt["queries"]} queries · total p50 {rt["latency_ms"]["p50"]} ms / p95 {rt["latency_ms"]["p95"]} ms / max {rt["latency_ms"]["max"]} ms</p>')
    if "samples" in gen:
        b.append(f"<h2>First-token latency &amp; throughput (LLM: {esc(gen['model'])})</h2><p class='sub'>bar = retrieval (local) + LLM time-to-first-token (network + model). {gen['n']} streamed requests.</p>")
        mx = max(g["e2e_first_token_ms"] for g in gen["samples"]) or 1
        b.append("<table><tr><th>question</th><th style='width:46%'>end-to-end first token</th><th>TTFT</th><th>total</th><th>tokens</th><th>tok/s</th></tr>" + "".join(
            f'<tr><td>{esc(g["q"])}</td><td><div class="hbar" style="margin:0"><span style="width:{100 * g["retrieval_ms"] / mx:.1f}%;background:var(--c6)" title="retrieval {g["retrieval_ms"]} ms"></span>'
            f'<span style="width:{100 * g["ttft_ms"] / mx:.1f}%;background:var(--c1)" title="llm ttft {g["ttft_ms"]} ms"></span></div>'
            f'<span class="sub">{g["e2e_first_token_ms"]:.0f} ms = {g["retrieval_ms"]:.0f} retrieval + {g["ttft_ms"]:.0f} LLM</span></td>'
            f'<td class="num">{g["ttft_ms"]:.0f} ms</td><td class="num">{g["total_ms"]:.0f} ms</td><td class="num">{g["tokens"]}</td><td class="num">{g["decode_tok_s"]:.0f}</td></tr>'
            for g in gen["samples"]) + "</table><div class='legend'><span><i style='background:var(--c6)'></i>retrieval (local)</span><span><i style='background:var(--c1)'></i>LLM first token</span></div>")
    elif gen.get("skipped"):
        b.append(f"<h2>Generation</h2><p class='warn'>⚠ skipped: {esc(gen['skipped'])}</p>")
    # WER
    b.append("<h2>Word error rate</h2><h4>Extraction (extracted text vs generator ground truth)</h4><table><tr><th>format</th><th>docs</th><th>ref words</th><th>sub</th><th>del</th><th>ins</th><th>WER</th><th></th></tr>" + "".join(
        f'<tr><td>{k}</td><td class="num">{a["docs"]}</td><td class="num">{a["N"]}</td><td class="num">{a["S"]}</td><td class="num">{a["D"]}</td><td class="num">{a["I"]}</td>'
        f'<td class="num">{100 * a["wer"]:.2f}%</td><td style="width:30%">{bar(a["wer"], 0.2)}</td></tr>' for k, a in sorted(ex["by_format"].items())) + "</table>"
        "<p class='sub'>Text-layer formats are exact by construction; the “scan …” rows are image-only PDFs with synthetic scanner degradation read by local OCR, which is where WER is informative.</p>")
    for d in ex["worst"][:2]:
        b.append(f'<h4>Worst: {esc(d["file"])} · WER {100 * d["wer"]:.2f}% (S{d["S"]} D{d["D"]} I{d["I"]}) <span class="sub">red = in truth but missing/changed, green = extra in extraction</span></h4>'
                 f'<div class="doc-text">{diff_html(d["ref"], d["hyp"])}</div>')
    if "samples" in gen:
        b.append("<h4>Answers (LLM) vs reference sentence</h4><table><tr><th>question</th><th>diff: reference vs answer</th><th>WER</th><th>fact</th></tr>" + "".join(
            f'<tr><td>{esc(g["q"])}</td><td class="sub">{diff_html(g["reference"], g["answer"])}<br><b>answer:</b> {esc(g["answer"])}</td><td class="num">{100 * g["wer"]:.0f}%</td>'
            f'<td>{"✓" if g["fact_ok"] else "✗"}</td></tr>' for g in gen["samples"]) + "</table>"
            "<p class='sub'>Answer WER is a harsh proxy for free-form generation (extra words count as insertions); fact accuracy is the stricter correctness signal.</p>")
    b.append("<h2>Retrieval quality</h2>" + f"<p>Hit@1 <b>{100 * rt['hit@1']:.1f}%</b> · Hit@5 <b>{100 * rt['hit@5']:.1f}%</b> · MRR <b>{rt['mrr']:.3f}</b></p>")
    if rt["misses"]:
        b.append("<table><tr><th>question (not ranked #1)</th><th>gold doc</th><th>rank</th><th>top-3 returned</th></tr>" + "".join(
            f'<tr><td>{esc(m["q"])}</td><td>{esc(m["doc"])}</td><td>{m["rank"] or "miss"}</td><td class="sub">{esc(", ".join(m["top"]))}</td></tr>' for m in rt["misses"]) + "</table>")
    return page("Benchmarks", "".join(b), active="bench")


ASK_PAGE = """<h1>Ask · live</h1><p class="sub">Retrieval runs locally; the answer streams from the configured LLM. First-token time is measured live in your browser.</p>
<form id="f" class="ask"><input id="q" autofocus placeholder="e.g. What is the no-show fee at Riverside Clinic?"><select id="aud"><option>patient</option><option>staff</option></select><button>Ask</button></form>
<div id="route"></div><div class="ctx" id="ans" style="min-height:76px;white-space:pre-wrap;font-size:15.5px;line-height:1.65"></div>
<div id="src"></div><div class="cards" id="stats"></div>
<script>
const $=id=>document.getElementById(id);
const qs=new URLSearchParams(location.search);
$('f').onsubmit=async e=>{e.preventDefault();
 for(const i of ['route','ans','src','stats']) $(i).innerHTML='';
 const t0=performance.now(); let first=null, text='';
 const r=await fetch('/api/ask?q='+encodeURIComponent($('q').value)+'&audience='+$('aud').value);
 const rd=r.body.getReader(), dec=new TextDecoder(); let buf='';
 const card=(l,v)=>`<div class="card"><span class="sub">${l}</span><b class="big">${v}</b></div>`;
 while(true){const {done,value}=await rd.read(); if(done)break; buf+=dec.decode(value,{stream:true});
  let k; while((k=buf.indexOf('\\n'))>=0){const ln=buf.slice(0,k); buf=buf.slice(k+1); if(!ln)continue; const ev=JSON.parse(ln);
   if(ev.type==='route'){ $('route').innerHTML=`<div class="banner b-${ev.route}">route: ${ev.route} · retrieval ${ev.retrieval_ms} ms</div>`;
     $('src').innerHTML=ev.sources.length?'<h4>Sources</h4>'+ev.sources.map(s=>`<div class="sub">[${s.n}] ${s.title} · ${s.section} · rerank ${s.score}</div>`).join(''):''; }
   else if(ev.type==='token'){ if(first===null) first=performance.now()-t0; text+=ev.text; $('ans').textContent=text; }
   else if(ev.type==='done'){ $('stats').innerHTML=card('browser first token',Math.round(first)+' ms')+card('retrieval (local)',ev.retrieval_ms+' ms')+
     card('LLM TTFT',Math.round(ev.ttft_ms)+' ms')+card('end-to-end first token',Math.round(ev.e2e_first_token_ms)+' ms')+card('decode',ev.decode_tok_s+' tok/s')+card('tokens',ev.tokens); }
   else if(ev.type==='error'){ $('ans').innerHTML='<span class="bad">'+ev.message+'</span>'; } }}};
if(qs.get('q')){ $('q').value=qs.get('q'); if(qs.get('audience')) $('aud').value=qs.get('audience'); $('f').requestSubmit(); }
</script>"""


# ------------------------------------------------------------------ retrieval triage agent report

def _spark(rows, chosen, w=190, h=46):
    xs = list(range(len(rows)))
    ys = [r["J"] for r in rows]
    lo, hi = min(ys), max(ys)
    sy = lambda v: h - 6 - (v - lo) / ((hi - lo) or 1) * (h - 14)
    sx = lambda i: 8 + i * (w - 16) / max(1, len(rows) - 1)
    pts = " ".join(f"{sx(i):.0f},{sy(y):.0f}" for i, y in zip(xs, ys))
    dots = "".join(f'<circle cx="{sx(i):.0f}" cy="{sy(r["J"]):.0f}" r="{4.5 if r["value"] == chosen else 2.5}" fill="{"var(--c5)" if r["value"] == chosen else "var(--c1)"}">'
                   f'<title>{r["value"]}: J={r["J"]:.4f}</title></circle>' for i, r in enumerate(rows))
    return f'<svg width="{w}" height="{h}" style="border:0;background:none"><polyline points="{pts}" fill="none" stroke="var(--axis)"/>{dots}</svg>'


def catlabel(c: str, extra: str = "") -> str:
    return f'<span style="white-space:nowrap"><i style="display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;background:{CAT_COL.get(c, "var(--other)")}"></i><b>{c}</b>{extra}</span>'


def _cat_bar(counts):
    tot = sum(counts.values()) or 1
    seg = "".join(f'<span style="width:{100 * v / tot:.1f}%;background:{CAT_COL.get(k, "var(--other)")}" title="{k}: {v}"></span>' for k, v in counts.items())
    leg = "".join(f'<span style="margin-right:12px;font-size:12.5px"><i style="display:inline-block;width:11px;height:11px;background:{CAT_COL.get(k, "var(--other)")};border-radius:2px;margin-right:4px"></i>{k} <b>{v}</b></span>' for k, v in counts.items())
    return f'<div class="hbar">{seg}</div><div>{leg}</div>' if counts else "<p class='ok'>✓ no failures</p>"


def _fail_rows(fails, n=8):
    from .tune import HYPOTHESES
    out = []
    for f in fails[:n]:
        e = f["evidence"]
        bits = []
        if "gold_rank_by_channel" in e:
            bits.append("gold rank by channel: " + ", ".join(f"{k}={v or '–'}" for k, v in e["gold_rank_by_channel"].items()))
        for k, lab in (("gold_fused_rank", "fused"), ("gold_rerank_pos", "rerank pos"), ("gold_raw_score", "gold score")):
            if k in e:
                bits.append(f"{lab}={e[k]}")
        if e.get("confused_with"):
            bits.append(f"confused with <b>{esc(e['confused_with'])}</b>")
        if e.get("top"):
            bits.append(f"returned: {esc(e['top'][0][:70])} (score {e['top_score']})")
        out.append(f'<tr><td><span class="badge" style="background:{CAT_COL.get(f["category"], "var(--other)")};color:#fff">{f["category"]}</span><br><span class="sub">{f["category_q"]}</span></td>'
                   f'<td>{esc(f["question"])}<br><span class="sub">{" · ".join(bits)}</span></td></tr>')
    return "<table><tr><th style='width:170px'>failure class</th><th>query &amp; evidence</th></tr>" + "".join(out) + "</table>"


def render_tune(r: dict) -> str:
    from .tune import HYPOTHESES, STRUCTURAL
    bt, tt, bs = r["test"]["baseline"], r["test"]["tuned"], r["test"]["bootstrap"]
    rec = r["recommendation"]
    b = [f"<h1>Retrieval triage agent</h1><p class='sub'>{r.get('created', '')} · objective J = {1 - r['w_oos']:.1f}·MRR(answerable) + {r['w_oos']:.1f}·abstain(out-of-scope) · accept a change only if ΔJ ≥ {r['min_gain']} AND ≥ {r.get('min_items', 1)} queries net improved · {r['seconds']} s</p>"]
    b.append(f'<div class="banner {"b-answer" if rec == "APPLY" else "b-escalate"}">Recommendation: {rec.replace("_", " ")} — held-out test J {bt["J"]:.4f} → {tt["J"]:.4f} '
             f'(Δ {bs["delta"]:+.4f}, 95% CI [{bs["ci95"][0]:+.4f}, {bs["ci95"][1]:+.4f}], P(better) {bs["p_better"]:.2f})</div>')
    card = lambda l, a, c: _card(l, f"{a} → {c}", "held-out test")
    lc = r.get("live_check", {})
    b.append('<div class="cards">' + card("Hit@1", f'{100 * bt["hit@1"]:.1f}%', f'{100 * tt["hit@1"]:.1f}%') + card("MRR", f'{bt["mrr"]:.3f}', f'{tt["mrr"]:.3f}') +
             card("out-of-scope refused", f'{100 * bt["abstain"]:.0f}%', f'{100 * tt["abstain"]:.0f}%') + card("recall@final_k", f'{100 * bt["recall"]:.1f}%', f'{100 * tt["recall"]:.1f}%') +
             (_card("live pipeline check", f'{lc["baseline"]["J"]:.3f} → {lc["tuned"]["J"]:.3f}', f'{lc["baseline"]["n"]} queries replayed; latency p50 {lc["baseline"]["latency_ms_p50"]:.0f} → {lc["tuned"]["latency_ms_p50"]:.0f} ms') if lc else "") +
             _card("overfit check", f'dev {r["overfit_gap"]["dev_gain"]:+.3f} / test {r["overfit_gap"]["test_gain"]:+.3f}', "J gain; similar = no overfit") + "</div>")
    gv = r.get("golden_validation")
    if gv:
        cats = "".join(f'<tr><td>{k}</td><td class="num">{v["dev"]}</td><td class="num">{v["test"]}</td></tr>' for k, v in gv["categories"].items())
        b.append(f'<h2>1 · Golden set</h2><p>{gv["n"]} items ({gv["answerable"]} answerable, {gv["oos"]} out-of-scope). Validation: <b class="{"ok" if gv["ok"] else "bad"}">{"OK" if gv["ok"] else "ISSUES"}</b> · '
                 f'{len(gv["issues"])} label issues · {len(gv["group_leakage"])} dev/test leaks (split is by fact group, so variants of one fact never straddle). '
                 f'{gv["ambiguous_fact_strings"]["items"]} items share their key-fact string with another document (distractor risk).</p>'
                 f'<table style="width:50%"><tr><th>category</th><th>dev</th><th>test</th></tr>{cats}</table>')
        if gv["issues"]:
            b.append("<table>" + "".join(f'<tr><td>{esc(i["id"])}</td><td>{i["type"]}</td><td>{esc(i["detail"])}</td></tr>' for i in gv["issues"]) + "</table>")
    t0, t1, tf = r["triage_initial_dev"], r["triage_after_structure_dev"], r["triage_final_dev"]
    b.append(f"<h2>2 · Failure triage (dev)</h2><h4>Initial system: {t0['n_fail']}/{t0['n']} queries wrong</h4>{_cat_bar(t0['counts'])}")
    b.append("<table><tr><th>failure class</th><th>diagnosis</th><th>parameters the agent hypothesised</th><th>structural fix</th></tr>" + "".join(
        f'<tr><td>{catlabel(c, f" ×{n}")}</td><td>{esc(HYPOTHESES[c]["why"])}</td><td>{esc(", ".join(HYPOTHESES[c]["params"]) or "— (fix the golden set)")}</td>'
        f'<td>{esc(", ".join(STRUCTURAL.get(c, [])) or "—")}</td></tr>' for c, n in t0["counts"].items() if c in HYPOTHESES) + "</table>")
    bq = t0.get("by_query_category", {})
    if bq:
        b.append("<h4>Where it fails (golden category × failure class)</h4><table><tr><th>golden category</th><th>failures</th></tr>" + "".join(
            f'<tr><td>{c}</td><td>' + ", ".join(catlabel(k, f" ×{v}") for k, v in d.items()) + "</td></tr>" for c, d in bq.items()) + "</table>")
    b.append(f"<h4>After structural fixes: {t1['n_fail']}/{t1['n']} wrong</h4>{_cat_bar(t1['counts'])}<h4>After parameter tuning: {tf['n_fail']}/{tf['n']} wrong</h4>{_cat_bar(tf['counts'])}")
    b.append("<h4>Example failures of the initial system (test split)</h4>" + _fail_rows(r["triage_initial_test"]["failures"], 8))
    ab = r["ablation"]
    b.append("<h2>3 · Structural ablation (each feature kept only if dev J improves ≥ min gain)</h2><table><tr><th>variant</th><th>dev J</th><th>test J</th><th>test Hit@1</th><th>test abstain</th><th>net queries fixed (dev)</th>" +
             "".join(f"<th>{c} hit@1</th>" for c in ab[next(iter(ab))]["test"]["by_category"]) + "<th></th></tr>" + "".join(
        f'<tr class="{"final" if n == r["structure_name"] else ""}"><td><b>{esc(n)}</b></td><td class="num">{a["dev"]["J"]:.4f}</td><td class="num">{a["test"]["J"]:.4f}</td>'
        f'<td class="num">{100 * a["test"]["hit@1"]:.1f}%</td><td class="num">{100 * a["test"]["abstain"]:.0f}%</td><td class="num">{a.get("net_queries_fixed", "")}</td>' +
        "".join(f'<td class="num">{100 * m["hit@1"]:.0f}%</td>' if m["n_ans"] else f'<td class="num">–</td>' for m in a["test"]["by_category"].values()) +
        f'<td>{"✓ chosen" if n == r["structure_name"] else ""}</td></tr>' for n, a in ab.items()) + "</table>")
    b.append("<h2>4 · Agent experiment log (parameter sweeps on dev)</h2><p class='sub'>Each row = one hypothesis. The curve shows dev J across the swept values (pink dot = chosen). A change is accepted only if it gains ≥ min gain.</p>"
             "<table><tr><th>#</th><th>hypothesis</th><th>parameter</th><th>sweep</th><th>old → best</th><th>ΔJ</th><th>net queries</th><th>decision</th></tr>" + "".join(
        f'<tr class="{"final" if e["accepted"] else ""}"><td>{e["step"]}</td><td>{catlabel(e["hypothesis"]) if e["hypothesis"] in CAT_COL else "<b>" + esc(e["hypothesis"]) + "</b>"}</td><td>{esc(e["param"])}</td>'
        f'<td>{_spark(e["rows"], e["best"]) if e["rows"] else "<span class=sub>grid search</span>"}</td><td>{esc(str(e["old"]))} → {esc(str(e["best"]))}</td>'
        f'<td class="num">{e["gain"]:+.4f}</td><td class="num">{e.get("net", "")}</td><td>{"✓ ACCEPT" if e["accepted"] else "keep"}</td></tr>' for e in r["experiments"]) + "</table>")
    if r.get("leave_one_out_test"):
        b.append("<h4>Leave-one-out: what each accepted parameter contributes on the held-out test</h4><table style='width:60%'><tr><th>parameter</th><th>test J without it</th><th>contribution</th></tr>" + "".join(
            f'<tr><td>{esc(k)}</td><td class="num">{v["J_without"]:.4f}</td><td class="num {"good" if v["contribution"] > 0.0005 else "warn"}">{v["contribution"]:+.4f}</td></tr>'
            for k, v in r["leave_one_out_test"].items()) + "</table><p class='sub'>≈0 means the change is neutral on unseen data (kept only because it did not hurt).</p>")
    def pc(m, k, oos=False):
        n = m["n_oos"] if oos else m["n_ans"]
        return "–" if not n else f"{100 * m[k]:.0f}%"
    b.append("<h2>5 · Before / after by query category (held-out test)</h2><table><tr><th>category</th><th>n</th><th>Hit@1 before</th><th>after</th><th>MRR before</th><th>after</th><th>abstain before</th><th>after</th></tr>" + "".join(
        f'<tr><td>{c}</td><td class="num">{m["n"]}</td><td class="num">{pc(m, "hit@1")}</td><td class="num"><b>{pc(tt["by_category"][c], "hit@1")}</b></td>'
        f'<td class="num">{"–" if not m["n_ans"] else f"{m['mrr']:.3f}"}</td><td class="num"><b>{"–" if not m["n_ans"] else f"{tt['by_category'][c]['mrr']:.3f}"}</b></td>'
        f'<td class="num">{pc(m, "abstain", True)}</td><td class="num"><b>{pc(tt["by_category"][c], "abstain", True)}</b></td></tr>'
        for c, m in bt["by_category"].items()) + "</table>")
    if r["changed"]:
        b.append("<h2>6 · Configuration change</h2><table><tr><th>setting</th><th>before</th><th>after</th></tr>" + "".join(
            f'<tr><td>{esc(k)}</td><td>{esc(str(v["from"]))}</td><td><b>{esc(str(v["to"]))}</b></td></tr>' for k, v in r["changed"].items()) + "</table>")
    b.append(f'<h2>7 · Remaining failures after tuning (held-out test: {r["triage_final_test"]["n_fail"]}/{r["triage_final_test"]["n"]})</h2>{_cat_bar(r["triage_final_test"]["counts"])}' +
             (_fail_rows(r["triage_final_test"]["failures"], 8) if r["triage_final_test"]["failures"] else ""))
    return page("Triage agent", "".join(b), active="tune")


# ------------------------------------------------------------------ workflow / status page
def render_workflow(st: dict, images: dict[str, str]) -> str:
    dot = lambda ok, warn=False: f'<span class="dot" style="background:var(--{"c6" if ok else ("c4" if warn else "c8")})"></span>'
    cards = "".join(
        f'<div class="card"><span class="sub" style="text-transform:uppercase;letter-spacing:.06em;font-size:11px;font-weight:650">{esc(t)}</span>'
        f'<div style="margin-top:6px">{"".join(f"<div>{dot(ok, w)}{esc(txt)}</div>" for txt, ok, w in rows)}</div></div>'
        for t, rows in st["groups"])
    img = lambda k, alt: f'<img class="hero-img" alt="{esc(alt)}" src="data:image/png;base64,{images[k]}">' if k in images else "<p class='warn'>run python scripts/make_diagrams.py</p>"
    b = ["<h1>Workflow</h1><p class='sub'>How the pieces fit: ingestion, dual index, hybrid retrieval, the triage agent, MCP and the Claude Code plugins.</p>",
         f'<h2>System status</h2><div class="status">{cards}</div>',
         f"<h2>End-to-end workflow</h2>{img('workflow', 'end-to-end workflow')}",
         "<h2>Use it from Claude Code</h2>"
         '<div class="step"><div class="n">1</div><div><b>Start the MCP server</b><div class="sub">Project-scoped <code>.mcp.json</code> registers <code>hybrid-rag</code> (this RAG) and <code>apify</code> (web crawl). Approve both when Claude Code asks.</div></div></div>'
         '<div class="step"><div class="n">2</div><div><b>Ask with evidence</b><div class="sub">“Use search_kb: how long is the reset link valid at Rievrside Clinic?” → route, spelling fixes, ranked sections, per-stage timings.</div></div></div>'
         '<div class="step"><div class="n">3</div><div><b>Grow the knowledge base</b><div class="sub">Set <code>APIFY_TOKEN</code>, then <code>/rag-crawl</code> (or <code>rag crawl &lt;url&gt;</code>) → Markdown in <code>data/crawled</code> → <code>rag --ws web --data data/crawled ingest</code>.</div></div></div>'
         '<div class="step"><div class="n">4</div><div><b>Keep it honest</b><div class="sub"><code>/rag-status</code> shows the triage verdict; the <b>claude-md-management</b> plugin audits <code>CLAUDE.md</code> so the next session starts with the gotchas already known.</div></div></div>',
         f"<h2>MCP + plugin: how it works out</h2>{img('mcp-workflow', 'MCP and plugin workflow')}<p class='sub'>Full recorded session, schemas and plugin state: <a href='/mcp'>MCP &amp; Plugins →</a></p>",
         f"<h2>claude-md-management in practice</h2>{img('claude-md-workflow', 'claude-md-management workflow')}"]
    return page("Workflow", "".join(b), active="workflow")


# ------------------------------------------------------------------ MCP & plugins page (renders a RECORDED real session)
import json as _json


def _pre(x, n=1800):
    t = x if isinstance(x, str) else _json.dumps(x, indent=2, default=str)
    return f'<pre class="raw" style="max-height:300px">{esc(t[:n])}{"…" if len(t) > n else ""}</pre>'


def _desc(text: str) -> str:
    m = re.search(r"^description:\s*(.+)$", text, re.M)
    return m.group(1).strip()[:200] if m else ""


def _summary(c: dict) -> str:
    r, tool = c["result"], c["tool"]
    if isinstance(r, str):
        return f'<div class="banner b-escalate">{esc(r[:300])}</div>'
    if tool == "search_kb":
        route = r.get("route", "?")
        cls = {"answer": "b-answer", "escalate": "b-escalate", "emergency": "b-emergency"}.get(route, "b-escalate")
        out = [f'<div class="banner {cls}" style="margin:0 0 8px">route: {route}</div>']
        if route == "emergency":
            return out[0] + f'<div class="sub">{esc(r.get("message", "")[:200])}</div>'
        fx = ", ".join(f"{a} → {b}" for a, b in r.get("spelling_fixes", [])) or "none"
        out.append(f'<div class="sub">spelling fixes: <b>{esc(fx)}</b> · organisation: <b>{esc(str(r.get("org")))}</b> · retrieval {r["timings_ms"]["total"]:.0f} ms</div>')
        for h in r.get("hits", [])[:2]:
            out.append(f'<div style="margin-top:6px"><b>{esc(h["title"])}</b> <span class="sub">· {esc(h["section"][:95])} · score {h["score"]}</span><div class="sub">{esc(h["text"][:170])}…</div></div>')
        if not r.get("hits"):
            out.append("<div class='sub'>no sections returned: the model is told to hand off to a human, not guess.</div>")
        return "".join(out)
    if tool == "kb_stats":
        g = r.get("graph", {})
        return (f'<div class="sub">workspace <b>{esc(r["workspace"])}</b> · {r["points"]} points · graph {g.get("nodes")} nodes / {g.get("edges")} edges · '
                f'spell_correct <b>{r["spell_correct"]}</b> · org_filter <b>{r["org_filter"]}</b> · model {esc(r["llm_model"])}</div>')
    if tool == "triage_report":
        return (f'<div class="sub">verdict <b>{r["recommendation"]}</b> · held-out J {r["test_J"][0]} → <b>{r["test_J"][1]}</b> (95% CI {r["delta_ci95"]}) · '
                f'Hit@1 {r["hit@1"][0]} → <b>{r["hit@1"][1]}</b> · changes {esc(str(r["changes"]))}</div>')
    if tool == "answer_kb":
        return (f'<div class="ctx" style="margin:0">{esc(r.get("answer", r.get("error", "")))}</div><div class="sub">route {r.get("route")} · '
                f'LLM TTFT {r.get("ttft_ms", "–")} ms · {r.get("tokens", "–")} tokens · sources: {esc(", ".join(s["title"] for s in r.get("sources", [])[:2]))}</div>')
    if tool == "crawl_url" and r.get("error"):
        return f'<div class="banner b-escalate" style="margin:0">{esc(r["error"][:260])}</div><div class="sub">a clear, actionable error, returned as data (not a crash)</div>'
    return _pre(r, 500)


def render_mcp(t: dict, images: dict) -> str:
    calls, tools = t["calls"], t["tools"]
    mx = max((c["ms"] for c in calls), default=1) or 1
    ok = sum(not c["is_error"] for c in calls)
    img = (f'<img class="hero-img" alt="MCP and plugin workflow" src="data:image/png;base64,{images["mcp-workflow"]}">' if "mcp-workflow" in images
           else "<p class='warn'>run python scripts/make_diagrams.py to create docs/mcp-workflow.png</p>")
    b = [f'<h1>MCP &amp; Plugins</h1><p class="sub">A <b>real</b> MCP session recorded against <code>rag mcp</code> over stdio, plus the captured Claude Code plugin state · recorded {esc(t["recorded_at"])} · workspace {esc(t["workspace"])}</p>',
         '<div class="cards">' + "".join(f'<div class="card"><span class="sub">{k}</span><b class="big">{v}</b><span class="sub">{n}</span></div>' for k, v, n in [
             ("server", esc(t["server"]["name"]), f'MCP over stdio · starts in {t["server"]["startup_ms"]} ms'), ("tools", len(tools), ", ".join(x["name"] for x in tools)[:60]),
             ("calls recorded", len(calls), f"{ok} returned data · cold first call {calls[0]['ms']} ms"), ("Apify MCP", f'HTTP {t["apify_probe"]["status"]}', "without a token: auth is required"),
             ("plugins", "2", "hybrid-rag + claude-md-management")]) + "</div>",
         f"<h2>Workflow</h2>{img}"]
    # registered servers
    mj = (t.get("mcp_json") or {}).get("mcpServers", {})
    b.append("<h2>1 · Servers registered for Claude Code</h2><table><tr><th>name</th><th>transport</th><th>launch / endpoint</th><th>auth</th></tr>" + "".join(
        f'<tr><td><b>{esc(n)}</b></td><td>{esc(v.get("type", "stdio"))}</td><td><code>{esc(v.get("url") or (v.get("command", "") + " " + " ".join(v.get("args", []))))}</code></td>'
        f'<td>{"Bearer ${APIFY_TOKEN} (env, never in a file)" if v.get("headers") else "none: local process"}</td></tr>' for n, v in mj.items()) +
        "</table>" + (lambda lc: (f'<div class="banner b-answer">Plugin launcher <code>bin/rag-mcp</code> started the server from a bare environment ({esc(lc["env"])}) and listed {len(lc["tools"])} tools in {lc["ms"]} ms</div>' if lc.get("ok") else f'<div class="banner b-escalate">Plugin launcher check failed: {esc(str(lc.get("detail")))}</div>') if lc else "")(t.get("launcher_check")) + "<p class='sub'>Project <code>.mcp.json</code>. The plugin ships its own copy, launched through <code>bin/rag-mcp</code>, which finds the virtualenv itself because Claude Code does not activate one.</p>")
    # timeline
    b.append(f"<h2>2 · The recorded session</h2><p class='sub'>Each card is one MCP <code>tools/call</code>: the request arguments, the structured response and the client-measured latency. The first call is slow because it loads the models inside the server process.</p>")
    for i, c in enumerate(calls, 1):
        r = c["result"]
        badge = ("bad", "tool error") if c["is_error"] else (("warn", "refused") if isinstance(r, dict) and r.get("route") in ("escalate",) else
                 (("bad", "emergency") if isinstance(r, dict) and r.get("route") == "emergency" else (("warn", "clear error") if isinstance(r, dict) and r.get("error") else ("ok", "ok"))))
        b.append(f'<div class="card" style="margin:12px 0"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><span class="badge" style="margin:0">{i}</span><b style="font-size:15.5px">{esc(c["title"])}</b>'
                 f'<span class="badge">{c["tool"]}</span><span class="badge {badge[0]}">{badge[1]}</span><span class="sub" style="margin-left:auto">{c["ms"]} ms</span></div>'
                 f'<div class="bar" style="margin:8px 0 10px"><div style="width:{max(2, 100 * c["ms"] / mx):.0f}%"></div></div>'
                 f'<div class="two"><div><div class="sub" style="margin-bottom:4px">request arguments</div>{_pre(c["args"], 600)}</div><div><div class="sub" style="margin-bottom:4px">response</div>{_summary(c)}'
                 f'<details style="margin-top:8px"><summary class="sub" style="cursor:pointer">full JSON-RPC result</summary>{_pre(r)}</details></div></div></div>')
    # tools & schemas
    b.append("<h2>3 · Tools the server advertises (<code>tools/list</code>)</h2><table><tr><th>tool</th><th>what it does</th><th>input schema</th></tr>" + "".join(
        f'<tr><td><b>{esc(x["name"])}</b></td><td class="sub">{esc(x["description"][:230])}</td><td><code>' +
        (esc(", ".join(f'{k}: {v.get("type", "any")}' + ("" if k in x["input_schema"].get("required", []) else "?") for k, v in x["input_schema"].get("properties", {}).items())) or "(no arguments)") + "</code></td></tr>" for x in tools) + "</table>")
    # apify
    pr, sim = t["apify_probe"], t["apify_simulation"]
    b.append("<h2>4 · Apify web crawl</h2>"
             f'<div class="banner b-escalate">Live probe of https://mcp.apify.com without a token → <b>HTTP {pr["status"]}</b>: {esc(pr.get("message", ""))}</div>'
             "<p>So a real crawl needs <code>APIFY_TOKEN</code>. What is shown below is the <b>real crawl client</b> run against a <b>simulated</b> MCP session (no network, no Apify): it proves the tool selection and the Markdown the pipeline would ingest, not a live crawl.</p>"
             f'<div class="two"><div><div class="sub">tool the client chose, and the actor input it sent</div>{_pre({"tool": sim["tool_called"], "arguments": sim["tool_args"]}, 900)}</div>'
             f'<div><div class="sub">{sim["pages_returned"]} pages returned → {len(sim["files"])} file written ({esc(sim["dropped"])} dropped)</div>' +
             "".join(f'<div class="sub" style="margin-top:4px"><code>data/crawled/{esc(f["name"])}</code></div>{_pre(f["text"], 700)}' for f in sim["files"]) + "</div></div>")
    # plugins
    pl = t.get("plugins", {})
    b.append("<h2>5 · Claude Code plugins (captured from <code>claude plugin …</code>)</h2>")
    if pl.get("available"):
        b.append(f'<div class="two"><div><div class="sub">claude plugin list</div>{_pre(pl["list"], 1500)}</div><div><div class="sub">claude plugin details hybrid-rag@hybrid-rag-local</div>{_pre(pl["details"], 1500)}</div></div>'
                 f'<div class="two"><div><div class="sub">claude plugin validate plugins/hybrid-rag</div>{_pre(pl["validate_plugin"], 700)}</div><div><div class="sub">claude plugin validate . (marketplace)</div>{_pre(pl["validate_marketplace"], 700)}</div></div>'
                 f'<div class="sub" style="margin-top:10px">claude-md-management</div>{_pre(pl["claude_md_details"], 900)}')
    else:
        b.append("<p class='warn'>the claude CLI was not available when this was recorded</p>")
    b.append("<h4>What the hybrid-rag plugin adds</h4><table><tr><th>component</th><th>name</th><th>purpose</th></tr>" + "".join(
        f'<tr><td>skill</td><td><b>{esc(s["name"])}</b></td><td class="sub">{esc(_desc(s["text"]))}</td></tr>' for s in t.get("skills", [])) +
        "".join(f'<tr><td>command</td><td><b>/{esc(c["name"])}</b></td><td class="sub">{esc(_desc(c["text"]))}</td></tr>' for c in t.get("commands", [])) +
        '<tr><td>MCP</td><td><b>hybrid-rag</b>, <b>apify</b></td><td class="sub">declared in the plugin\'s <code>.mcp.json</code>; tools appear as <code>mcp__plugin_hybrid-rag_hybrid-rag__search_kb</code> after <code>/reload-plugins</code></td></tr></table>')
    b.append("<h2>6 · Things to know</h2><ul><li>Embedded Qdrant allows <b>one process per index folder</b>: the MCP server, <code>rag serve</code> and <code>rag tune</code> cannot run on the same workspace at once. The UI keeps this page and the others available while another process holds the index; only <code>/ask</code> and <code>/query</code> need it.</li>"
             "<li>Tool errors (locked index, missing token) come back as <code>{\"error\": …}</code> data so the model can tell the user what to do.</li><li>Re-record with <code>rag --ws bench --data data/synthetic/docs mcp-demo</code> (stop other rag processes first).</li></ul>")
    return page("MCP & Plugins", "".join(b), active="mcp")
