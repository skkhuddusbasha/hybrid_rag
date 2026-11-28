"""Semantic + entity-aware chunking, with a full decision trace.

1. Heading boundaries are HARD cuts (a section is also the *parent* handed to the LLM).
2. Inside a section: split into sentence/list-item units. The splitter never cuts inside an
   entity span ("$35.50", "10 mg.") nor after abbreviations ("Dr.", "e.g.").
3. Embed every unit; for each adjacent pair compute
       adjusted = cosine(prev, next) + entity_weight * jaccard(entities(prev), entities(next))
   so sentences about the same drug/fee/service stay together even if wording differs.
4. Cut where `adjusted` falls in the lowest `breakpoint_percentile` of the document (a topic shift),
   unless the chunk would be < min_chunk_tokens or the next unit continues a list.
   Cut anyway when `chunk_tokens` (real WordPiece count) would be exceeded.
Every gap gets a row in `boundaries` explaining what happened - that is what the inspector draws.
"""
import re
import uuid
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .embedding import Models
from .entities import Entity, org_of
from .extract import Extracted

_HEADING = re.compile(r"^(#{1,4})\s+(.*)$", re.M)
_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(\"])")
_ABBR = {"dr", "mr", "mrs", "ms", "vs", "e.g", "i.e", "approx", "etc", "no", "st", "inc", "dept", "fig"}
_LIST = re.compile(r"^(?:- |\d+[.)] )")


@dataclass
class Unit:
    start: int
    end: int
    text: str
    kind: str              # sentence | item


@dataclass
class Chunk:
    id: str
    text: str              # header + body (this is what is embedded / BM25-indexed)
    payload: dict
    start: int = 0
    end: int = 0
    entities: list[Entity] = field(default_factory=list)


def sections(body: str):
    """-> [(heading_path, text, offset_of_text_in_body)]"""
    out, stack = [], []
    ms = list(_HEADING.finditer(body))
    if not ms:
        return [([], body.strip(), body.find(body.strip()) if body.strip() else 0)]
    if body[:ms[0].start()].strip():
        out.append(([], body[:ms[0].start()].strip(), body.find(body[:ms[0].start()].strip())))
    for i, m in enumerate(ms):
        level, title = len(m.group(1)), m.group(2).strip()
        stack = [s for s in stack if s[0] < level] + [(level, title)]
        s0, s1 = m.end(), ms[i + 1].start() if i + 1 < len(ms) else len(body)
        seg = body[s0:s1]
        if seg.strip():
            out.append(([t for _, t in stack], seg.strip(), s0 + len(seg) - len(seg.lstrip())))
    return out


def split_units(text: str, base: int, ents: list[Entity]) -> list[Unit]:
    units, pos = [], 0
    for block in re.split(r"\n\s*\n", text):
        b0 = text.find(block, pos)
        pos = b0 + len(block)
        cur = []
        for line in block.split("\n"):
            l0 = text.find(line, b0)
            if _LIST.match(line.strip()):
                if cur:
                    units += _sentences(text, cur[0], l0, base, ents); cur = []
                units.append(Unit(base + l0, base + l0 + len(line.rstrip()), line.strip(), "item"))
            elif line.strip():
                cur = cur or [l0]
        if cur:
            units += _sentences(text, cur[0], b0 + len(block.rstrip()), base, ents)
    return [u for u in units if u.text]


def _sentences(text: str, a: int, b: int, base: int, ents: list[Entity]) -> list[Unit]:
    seg, cuts = text[a:b], [0]
    for m in _BREAK.finditer(seg):
        last = seg[:m.start()].split()[-1].lower().rstrip(".") if seg[:m.start()].split() else ""
        g = base + a + m.start()
        if last in _ABBR or any(e.start < g < e.end for e in ents):
            continue
        cuts.append(m.end())
    cuts.append(len(seg) + 1)
    out = []
    for x, y in zip(cuts, cuts[1:]):
        piece = seg[x:y - 1] if y > len(seg) else seg[x:y]
        if piece.strip():
            s = x + len(piece) - len(piece.lstrip())
            out.append(Unit(base + a + s, base + a + s + len(piece.strip()), re.sub(r"\s+", " ", piece.strip()), "sentence"))
    return out


def _jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def chunk_document(ex: Extracted, ents: list[Entity], cfg: Config, models: Models) -> tuple[list[Chunk], dict]:
    """-> (chunks, trace) ; entity offsets are relative to ex.text."""
    body = ex.text
    if ex.modality == "image":                                   # a figure is one atomic chunk
        header = ex.meta["title"]
        ch = Chunk(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ex.meta['doc_id']}#0")), f"{header}\n{body}",
                   {**ex.meta, "org": org_of(ex.meta["title"]), "modality": "image", "section": "", "chunk_index": 0, "text": body,
                    "parent_text": body, "header": header, "start": 0, "end": len(body)}, 0, len(body), ents)
        return [ch], {"sections": [], "units": [], "boundaries": [], "threshold": None}

    secs = sections(body)
    sec_units = [split_units(t, off, ents) for _, t, off in secs]
    all_units = [u for us in sec_units for u in us]
    emb = models.embed_passages([u.text for u in all_units]) if all_units else np.zeros((0, 1))
    ntok = [models.count_tokens(u.text) for u in all_units]
    uent = [{e.norm for e in ents if e.start >= u.start and e.end <= u.end} for u in all_units]

    # adjacent-gap scores inside each section
    gaps, i0 = {}, 0
    for us in sec_units:
        for k in range(1, len(us)):
            i = i0 + k
            sim = float(emb[i - 1] @ emb[i])
            ov = _jacc(uent[i - 1], uent[i])
            gaps[i] = (sim, ov, sim + cfg.entity_weight * ov)
        i0 += len(us)
    adj = [g[2] for g in gaps.values()]
    thr = float(np.percentile(adj, cfg.breakpoint_percentile)) if len(adj) >= 4 else None

    chunks, boundaries, i0 = [], [], 0
    for si, ((path, stext, soff), us) in enumerate(zip(secs, sec_units)):
        if not us:
            continue
        if si:
            boundaries.append({"pos": us[0].start, "sim": None, "ent_overlap": None, "adj": None,
                               "decision": "break", "reason": "heading boundary (hard cut)",
                               "left": all_units[i0 - 1].text[-50:] if i0 else "", "right": us[0].text[:50]})
        header = " > ".join([ex.meta["title"], *path])
        parent = stext if models.count_tokens(stext) <= cfg.parent_max_tokens else None
        groups, cur, cur_t = [], [0], ntok[i0]
        for k in range(1, len(us)):
            i = i0 + k
            sim, ov, a = gaps[i]
            reason, cut = "similar enough", False
            if cur_t + ntok[i] > cfg.chunk_tokens:
                cut, reason = True, f"size limit ({cur_t}+{ntok[i]} > {cfg.chunk_tokens} tokens)"
            elif us[k].kind == "item" and (us[k - 1].kind == "item" or us[k - 1].text.endswith(":")):
                reason = "list continuation (kept together)"
            elif thr is not None and a < thr:
                if cur_t >= cfg.min_chunk_tokens:
                    cut, reason = True, "semantic drop (topic shift)"
                else:
                    reason = f"below min size ({cur_t} < {cfg.min_chunk_tokens} tokens)"
            elif thr is not None and sim < thr <= a:
                reason = "entity continuity (shared entities rescued a low similarity)"
            boundaries.append({"pos": us[k].start, "sim": sim, "ent_overlap": ov, "adj": a,
                               "decision": "break" if cut else "keep", "reason": reason,
                               "left": us[k - 1].text[-50:], "right": us[k].text[:50]})
            if cut:
                groups.append(cur)
                carry = [k - 1] if "size limit" in reason and ntok[i - 1] <= cfg.chunk_overlap_tokens else []
                cur, cur_t = carry + [k], sum(ntok[i0 + j] for j in carry) + ntok[i]
            else:
                cur.append(k); cur_t += ntok[i]
        groups.append(cur)
        for g in groups:
            s, e = us[g[0]].start, us[g[-1]].end
            idx = len(chunks)
            ce = [x for x in ents if x.start >= s and x.end <= e]
            page = sum(1 for o in ex.page_offsets if o <= s) or None if ex.page_offsets else None
            chunks.append(Chunk(
                str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ex.meta['doc_id']}#{idx}")),
                f"{header}\n{body[s:e]}",
                {**ex.meta, "org": org_of(ex.meta["title"]), "modality": "text", "section": " > ".join(path), "chunk_index": idx,
                 "text": body[s:e], "parent_text": parent or body[s:e], "header": header, "start": s, "end": e,
                 "page": page, "entities": [{"type": x.type, "norm": x.norm} for x in ce]},
                s, e, ce))
        i0 += len(us)
    return chunks, {"sections": [{"path": p, "start": o, "end": o + len(t)} for p, t, o in secs],
                    "boundaries": boundaries, "threshold": thr}
