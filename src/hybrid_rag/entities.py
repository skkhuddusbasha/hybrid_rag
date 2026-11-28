"""Clinical/administrative entity extraction: regex for structured values + gazetteer for terms.

Deliberately dependency-free and deterministic so every highlighted span in the inspector can
be explained. Swap `extract_entities` for scispaCy/GLiNER later - the rest only needs
(type, text, norm, start, end).
"""
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Entity:
    type: str
    text: str
    norm: str
    start: int
    end: int

    def to_dict(self):
        return asdict(self)


PATTERNS = [
    ("MONEY", r"\$\d[\d,]*(?:\.\d{2})?"),
    ("PERCENT", r"\d+(?:\.\d+)?\s?%"),
    ("DOSE", r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|units?)\b"),
    ("BP_READING", r"\b\d{2,3}/\d{2,3}(?:\s?mmHg)?"),
    ("DURATION", r"\b\d+(?:\s+(?:to|-)\s+\d+)?\s+(?:business\s+|calendar\s+)?(?:days?|weeks?|months?|hours?|minutes?)\b"),
    ("PHONE", r"\(?\b\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    ("ICD10", r"\b[A-TV-Z]\d{2}\.\d{1,4}\b"),
]
_RX = [(t, re.compile(p, re.I)) for t, p in PATTERNS]


@lru_cache
def _gaz(path: str | None = None):
    data = yaml.safe_load(Path(path or Path(__file__).with_name("gazetteer.yaml")).read_text())
    table = {}                                    # surface(lower) -> (type, canonical)
    for typ, ents in data.items():
        for canon, aliases in ents.items():
            for s in [canon, *aliases]:
                table[s.lower()] = (typ, canon)
    rx = re.compile(r"(?<![\w-])(" + "|".join(re.escape(s) for s in sorted(table, key=len, reverse=True)) + r")(?![\w-])", re.I)
    return table, rx


def extract_entities(text: str) -> list[Entity]:
    cands = [Entity(t, m.group(), " ".join(m.group().lower().split()), m.start(), m.end())
             for t, rx in _RX for m in rx.finditer(text)]
    table, rx = _gaz()
    for m in rx.finditer(text):
        typ, canon = table[m.group(1).lower()]
        cands.append(Entity(typ, m.group(1), canon, m.start(1), m.end(1)))
    cands.sort(key=lambda e: (-(e.end - e.start), e.start))      # longest first, then drop overlaps
    taken: list[Entity] = []
    for e in cands:
        if not any(e.start < t.end and t.start < e.end for t in taken):
            taken.append(e)
    return sorted(taken, key=lambda e: e.start)


_ORG = re.compile(r"^(.+?) Clinic\b")


def org_of(title: str) -> str | None:
    """Organisation key from a document title ("Riverside Clinic Patient Policies" -> "riverside")."""
    m = _ORG.match(title or "")
    return m.group(1).lower() if m else None
