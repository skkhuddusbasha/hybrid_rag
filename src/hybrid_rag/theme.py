"""Design system for the inspector UI.

Tokens follow the validated data-viz palette (8 categorical hues, fixed order, light + dark steps validated
with validate_palette.js; 9th series folds into a neutral "other"). Everything is plain CSS variables, so
dark mode is a selected set of values, not an automatic inversion. System sans only."""
import html

esc = html.escape

# categorical slots -> CSS variables (identity colours; text always stays in ink tokens)
C = [f"var(--c{i})" for i in range(1, 9)]
OTHER = "var(--other)"
DOC_COL = C + [OTHER]
ENT_COL = {"DRUG": C[1], "CONDITION": C[7], "SERVICE": C[0], "INSURANCE": C[6], "MONEY": C[5], "PERCENT": C[5],
           "DOSE": C[4], "BP_READING": C[4], "DURATION": C[2], "PHONE": C[3], "ICD10": C[3]}
CK = [f"color-mix(in srgb, {c} 17%, transparent)" for c in C]            # chunk tints work on both surfaces
CAT_COL = {"NEAR_DUPLICATE": C[4], "RECALL_MISS": C[6], "RECALL_DEPTH": C[0], "FUSION_LOSS": C[2], "RERANK_DEMOTION": C[3],
           "RANK_ORDER": C[1], "THRESHOLD_ABSTAIN": C[5], "OOS_FALSE_ACCEPT": C[7], "LABEL_ERROR": OTHER}

CSS = """
:root{color-scheme:light;--bg:#f6f7f9;--surface:#fff;--surface-2:#fafbfc;--ink:#191919;--ink-2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--shadow:0 1px 2px rgba(11,11,11,.05),0 6px 20px rgba(11,11,11,.05);--accent:#257de0;--accent-ink:#1757ac;
--good:#006c10;--good-bg:#e7f5ea;--warn:#8a5a00;--warn-bg:#fff3d6;--bad:#b3261e;--bad-bg:#fdeceb;--info-bg:#e8f1fd;
--c1:#257de0;--c2:#f47230;--c3:#00b894;--c4:#f2a600;--c5:#ee7fac;--c6:#008a17;--c7:#6a4ce2;--c8:#ec4647;--other:#9c9c9c;
--nav1:#0e3d7e;--nav2:#1757ac;--radius:14px}
:root[data-theme=dark]{color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--surface-2:#1f1f1f;--ink:#efefef;--ink-2:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--shadow:0 1px 2px rgba(0,0,0,.4),0 6px 20px rgba(0,0,0,.35);--accent:#338ced;--accent-ink:#84b9f3;
--good:#53c556;--good-bg:#12301a;--warn:#fbb315;--warn-bg:#352a0e;--bad:#f1807c;--bad-bg:#3a1917;--info-bg:#10243d;
--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;--c5:#e24d8b;--c6:#0aac23;--c7:#9887ef;--c8:#eb6263;--other:#7a7a7a;--nav1:#0b2745;--nav2:#12408a}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--surface-2:#1f1f1f;--ink:#efefef;--ink-2:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--shadow:0 1px 2px rgba(0,0,0,.4),0 6px 20px rgba(0,0,0,.35);--accent:#338ced;--accent-ink:#84b9f3;
--good:#53c556;--good-bg:#12301a;--warn:#fbb315;--warn-bg:#352a0e;--bad:#f1807c;--bad-bg:#3a1917;--info-bg:#10243d;
--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;--c5:#e24d8b;--c6:#0aac23;--c7:#9887ef;--c8:#eb6263;--other:#7a7a7a;--nav1:#0b2745;--nav2:#12408a}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font:14.5px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink);-webkit-font-smoothing:antialiased}
a{color:var(--accent-ink);text-decoration:none}a:hover{text-decoration:underline}
/* ---- top bar */
header.top{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:6px;padding:0 24px;height:60px;background:linear-gradient(100deg,var(--nav1),var(--nav2));
box-shadow:0 2px 14px rgba(0,0,0,.25);color:#fff}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;letter-spacing:-.01em;margin-right:18px;color:#fff}.brand small{display:block;font-weight:500;font-size:11px;opacity:.7;letter-spacing:.04em;margin-top:-2px}
nav.tabs{display:flex;gap:2px}nav.tabs a{color:rgba(255,255,255,.78);padding:8px 14px;border-radius:9px;font-weight:550;font-size:14px;text-decoration:none;transition:background .15s}
nav.tabs a:hover{background:rgba(255,255,255,.12);color:#fff}nav.tabs a.on{background:rgba(255,255,255,.2);color:#fff;box-shadow:inset 0 -2px 0 #fff}
.tools{margin-left:auto;display:flex;gap:8px;align-items:center}.tools form{display:flex;gap:6px}
.tools input[type=text]{width:340px;padding:8px 12px;border-radius:9px;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.12);color:#fff;font-size:14px;outline:none}
.tools input::placeholder{color:rgba(255,255,255,.6)}.tools input:focus{background:rgba(255,255,255,.2);border-color:#fff}
.tools select,.tools button{padding:8px 12px;border-radius:9px;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.14);color:#fff;font-size:14px;cursor:pointer}
.tools select option{color:#111}.tools button:hover{background:rgba(255,255,255,.26)}button#theme{width:38px;padding:8px 0;font-size:16px}
/* ---- layout */
main{max-width:1340px;margin:0 auto;padding:30px 28px 70px}footer{max-width:1340px;margin:0 auto;padding:0 28px 34px;color:var(--ink-2);font-size:12.5px}
h1{margin:0 0 4px;font-size:30px;line-height:1.2;letter-spacing:-.025em;font-weight:750}
h2{margin:44px 0 14px;font-size:19px;letter-spacing:-.01em;font-weight:700;display:flex;align-items:center;gap:10px}
h2:before{content:"";width:5px;height:20px;border-radius:3px;background:var(--accent)}
h3{margin:1.3em 0 .4em;font-size:16px}h4{margin:1.5em 0 .5em;font-size:13px;letter-spacing:.05em;text-transform:uppercase;color:var(--ink-2);font-weight:700}
.sub{color:var(--ink-2);font-size:13px}p{margin:.5em 0}code{font:12.5px ui-monospace,Menlo,monospace;background:var(--surface-2);border:1px solid var(--border);padding:1px 6px;border-radius:6px}
/* ---- cards & tiles */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px;margin:18px 0 6px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:15px 17px;box-shadow:var(--shadow)}
.cards .card{display:flex;flex-direction:column;gap:2px}.cards .card>.sub:first-child{text-transform:uppercase;letter-spacing:.06em;font-size:11px;font-weight:650}
.cards .card b{display:block}.card b.big,.big{font-size:25px;line-height:1.15;letter-spacing:-.02em;font-weight:750;font-variant-numeric:tabular-nums}.good{color:var(--good)}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:12px 16px;box-shadow:var(--shadow)}
.col4{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.pipe{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:14px 0}.pipe span.st{background:linear-gradient(100deg,var(--nav1),var(--nav2));color:#fff;border-radius:999px;padding:5px 13px;font-size:12.5px;font-weight:600}.pipe i{color:var(--ink-2);font-style:normal}
details.doc{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);margin:12px 0;box-shadow:var(--shadow)}
details.doc>summary{cursor:pointer;padding:13px 18px;font-weight:650;font-size:15.5px;list-style:none;display:flex;align-items:center;gap:6px;border-radius:var(--radius)}
details.doc>summary::-webkit-details-marker{display:none}details.doc>summary:before{content:"▸";color:var(--ink-2);transition:transform .15s;margin-right:4px}details[open].doc>summary:before{transform:rotate(90deg)}
details.doc>summary:hover{background:var(--surface-2)}details.doc>div.in{padding:2px 20px 18px;border-top:1px solid var(--border)}
.badge{display:inline-block;font-size:11.5px;border-radius:999px;padding:2px 10px;margin-left:6px;background:var(--info-bg);color:var(--accent-ink);font-weight:600;white-space:nowrap}
.badge.ok{background:var(--good-bg);color:var(--good)}.badge.warn{background:var(--warn-bg);color:var(--warn)}.badge.bad{background:var(--bad-bg);color:var(--bad)}
.ok{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}ul{padding-left:20px}li{margin:3px 0}
/* ---- tables */
table{width:100%;border-collapse:separate;border-spacing:0;background:var(--surface);font-size:13.2px;border:1px solid var(--border);border-radius:12px;overflow:hidden;margin:8px 0;box-shadow:var(--shadow)}
th,td{padding:7px 11px;text-align:left;vertical-align:top;border-bottom:1px solid var(--grid)}tr:last-child td,tr:last-child th{border-bottom:0}
th{background:var(--surface-2);font-weight:650;color:var(--ink-2);font-size:12px;letter-spacing:.03em;text-transform:uppercase}tbody tr:hover td,table tr:hover td{background:color-mix(in srgb,var(--accent) 5%,transparent)}
td.num{text-align:right;font-variant-numeric:tabular-nums}.brk td{background:var(--bad-bg)}tr.final td{background:var(--good-bg)}.drop{color:var(--ink-2);text-decoration:line-through}
/* ---- text views */
pre.raw,.doc-text{background:var(--surface-2);border:1px solid var(--border);border-radius:11px;padding:12px 14px;white-space:pre-wrap;word-break:break-word;font:12.5px/1.65 ui-monospace,Menlo,monospace;max-height:430px;overflow:auto;margin:0;color:var(--ink)}
.doc-text{font-family:system-ui,sans-serif;font-size:14px;line-height:1.95}
mark.ent{background:transparent;color:inherit;border-bottom:3px solid var(--ec);padding:0 1px}span.ck{padding:2px 0;border-radius:4px}mark{background:color-mix(in srgb,var(--c4) 45%,transparent);color:inherit;border-radius:3px;padding:0 2px}
.cb{display:inline-block;font:700 10px system-ui;background:var(--ink);color:var(--surface);border-radius:4px;padding:0 5px;margin-right:2px;vertical-align:super}
.cut{color:#fff;background:var(--c8);border-radius:4px;padding:0 4px;font-size:11px;margin:0 2px}.keep{color:var(--ink-2);font-size:11px;margin:0 1px}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin:6px 0}.legend span{font-size:12.5px;white-space:nowrap;color:var(--ink-2)}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
.chunk{border:1px solid var(--border);border-left:6px solid var(--c);border-radius:11px;background:var(--surface);margin:10px 0;padding:10px 14px;box-shadow:var(--shadow)}.chunk h5{margin:0 0 4px;font-size:13.5px}
.sw{display:inline-block;background:var(--surface-2);border:1px solid var(--border);border-radius:5px;padding:0 5px;margin:1px;font:12px ui-monospace,monospace}
.sw.cont{background:color-mix(in srgb,var(--c4) 22%,transparent);border-color:color-mix(in srgb,var(--c4) 55%,transparent)}
.bar{height:8px;background:var(--grid);border-radius:4px;overflow:hidden;min-width:70px}.bar>div{height:100%;background:var(--c1);border-radius:4px}.bar.lim>div{background:var(--c6)}
.strip{display:flex;margin:5px 0;border-radius:4px;overflow:hidden}.strip span{width:9px;height:18px;display:block}.kv{font:12px ui-monospace,monospace;color:var(--ink-2)}
.hbar{display:flex;height:22px;border-radius:6px;overflow:hidden;margin:8px 0;gap:2px}.hbar span{display:block;height:100%;border-radius:3px}
.banner{padding:12px 16px 12px 44px;border-radius:12px;font-weight:600;margin:14px 0;position:relative}.banner:before{position:absolute;left:16px;top:11px;font-size:18px}
.b-answer{background:var(--good-bg);color:var(--good)}.b-answer:before{content:"✓"}.b-escalate{background:var(--warn-bg);color:var(--warn)}.b-escalate:before{content:"⚠"}.b-emergency{background:var(--bad-bg);color:var(--bad)}.b-emergency:before{content:"✚"}
.path{font-size:12px}.path b{background:var(--surface-2);border:1px solid var(--border);border-radius:5px;padding:0 6px;margin:0 2px}.path .entity{background:color-mix(in srgb,var(--c5) 22%,transparent)}.path .chunk,.path .image{background:var(--info-bg)}
.ctx{border:1px solid color-mix(in srgb,var(--accent) 35%,var(--border));background:color-mix(in srgb,var(--accent) 5%,var(--surface));border-radius:12px;padding:12px 16px;margin:10px 0}img.th{max-width:260px;border:1px solid var(--border);border-radius:8px}
svg{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);max-width:100%;height:auto;box-shadow:var(--shadow)}svg text{fill:var(--ink)}svg .mut{fill:var(--ink-2)}
ins{background:color-mix(in srgb,var(--c6) 28%,transparent);text-decoration:none;border-radius:3px;padding:0 2px}del{background:color-mix(in srgb,var(--c8) 28%,transparent);border-radius:3px;padding:0 2px}
/* ---- ask page */
.ask{display:flex;gap:8px;margin:14px 0}.ask input{flex:1;padding:12px 15px;font-size:15.5px;border-radius:12px;border:1px solid var(--border);background:var(--surface);color:var(--ink);outline:none;box-shadow:var(--shadow)}
.ask input:focus{border-color:var(--accent)}.ask select,.ask button{padding:0 18px;border-radius:12px;border:1px solid var(--border);background:var(--surface);color:var(--ink);font-size:14.5px}
.ask button{background:var(--accent);color:#fff;border:0;font-weight:650;cursor:pointer}.ask button:hover{filter:brightness(1.08)}
.hero-img{width:100%;border-radius:var(--radius);border:1px solid var(--border);box-shadow:var(--shadow);background:#fff}
.step{display:grid;grid-template-columns:34px 1fr;gap:12px;align-items:start;margin:12px 0}.step .n{width:30px;height:30px;border-radius:50%;background:var(--accent);color:#fff;font-weight:700;display:grid;place-items:center}
.status{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}.status .card .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
@media (max-width:1000px){.tools input[type=text]{width:180px}nav.tabs a{padding:8px 9px}.two{grid-template-columns:1fr}}
"""

LOGO = ('<svg width="30" height="30" viewBox="0 0 32 32" style="background:none;border:0;box-shadow:none"><circle cx="16" cy="16" r="15" fill="rgba(255,255,255,.16)"/>'
        '<g stroke="#fff" stroke-width="1.8" stroke-linecap="round"><path d="M9 21l7-10 7 10M9 21h14"/></g>'
        '<g fill="#fff"><circle cx="16" cy="11" r="3"/><circle cx="9" cy="21" r="3"/><circle cx="23" cy="21" r="3"/></g></svg>')
TABS = [("ingest", "/", "Ingestion"), ("ask", "/ask", "Ask · live"), ("bench", "/bench", "Benchmarks"), ("tune", "/tune", "Triage agent"), ("mcp", "/mcp", "MCP & Plugins"), ("workflow", "/workflow", "Workflow")]
THEME_JS = """<script>(function(){var t=localStorage.getItem('theme');if(t)document.documentElement.setAttribute('data-theme',t)})()</script>"""
TOGGLE_JS = """<script>document.getElementById('theme').onclick=function(){var d=document.documentElement,c=d.getAttribute('data-theme')||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light'),n=c==='dark'?'light':'dark';d.setAttribute('data-theme',n);localStorage.setItem('theme',n)}</script>"""


def page(title: str, body: str, active="ingest", q="", aud="patient") -> str:
    sel = lambda v: " selected" if v == aud else ""
    tabs = "".join(f'<a href="{href}" class="{"on" if key == active else ""}">{label}</a>' for key, href, label in TABS)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)} · Hybrid RAG</title>{THEME_JS}<style>{CSS}</style></head><body>
<header class="top"><div class="brand">{LOGO}<div>Hybrid RAG<small>HEALTHCARE SUPPORT · INSPECTOR</small></div></div><nav class="tabs">{tabs}</nav>
<div class="tools"><form action="/query" method="get"><input type="text" name="q" value="{esc(q)}" placeholder="Inspect a query: every retrieval step…"><select name="audience"><option{sel('patient')}>patient</option><option{sel('staff')}>staff</option></select><button>Inspect</button></form>
<button id="theme" title="Toggle light / dark" aria-label="Toggle light / dark"><svg width="18" height="18" viewBox="0 0 24 24" style="background:none;border:0;box-shadow:none;display:block;margin:auto"><circle cx="12" cy="12" r="8.5" fill="none" stroke="#fff" stroke-width="2"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="#fff"/></svg></button></div></header>
<main>{body}</main><footer>Local retrieval · dense + BM25 + graph + image · every number on these pages is measured from this repository's own runs.</footer>{TOGGLE_JS}</body></html>"""
