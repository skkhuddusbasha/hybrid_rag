"""Index-vocabulary spell correction + organisation (clinic) detection for queries.

Why: near-duplicate documents (one policy per clinic) differ only in the clinic name. A typo in that name
("Rievrside") used to let another clinic's identical document win. We (1) repair out-of-vocabulary words
against the words that actually occur in the index, and (2) link the query to a known organisation so
retrieval can be restricted to that organisation's documents.
"""
import json
import re
from collections import Counter
from pathlib import Path

from .tokenization import _stem

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def osa(a: str, b: str, cap: int) -> int:
    """Optimal-string-alignment distance (insert/delete/substitute/adjacent transposition), early exit above cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]


class Vocab:
    def __init__(self, counts: dict[str, int], orgs: list[str]):
        self.counts, self.orgs = counts, sorted(set(orgs), key=len, reverse=True)
        self.protect: set[str] = set()                 # real English words (whole WordPiece entries): never "corrected"
        self.by_len: dict[int, list[str]] = {}
        for w in counts:
            self.by_len.setdefault(len(w), []).append(w)

    @classmethod
    def build(cls, payloads: list[dict]) -> "Vocab":
        c = Counter()
        for p in payloads:
            c.update(w.lower() for w in _WORD.findall(p["header"] + " " + p["text"]))
        return cls(dict(c), [p["org"] for p in payloads if p.get("org")])

    def save(self, path: Path):
        Path(path).write_text(json.dumps({"counts": self.counts, "orgs": self.orgs}))

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        d = json.loads(Path(path).read_text())
        return cls(d["counts"], d["orgs"])

    def _fix(self, w: str) -> str | None:
        lw = w.lower()
        if len(lw) < 4 or lw in self.counts or lw in self.protect:
            return None
        cap = 1 if len(lw) <= 5 else 2
        best = None
        for L in range(len(lw) - cap, len(lw) + cap + 1):
            for cand in self.by_len.get(L, ()):
                if cand[0] != lw[0]:                       # typos rarely hit the first letter: safer, faster
                    continue
                if _stem(cand) == _stem(lw):                # plural/singular variants are not typos
                    continue
                d = osa(lw, cand, cap)
                if d <= cap and (best is None or (d, -self.counts[cand]) < best[0]):
                    best = ((d, -self.counts[cand]), cand)
        return best[1] if best else None

    def correct(self, query: str) -> tuple[str, list[tuple[str, str]]]:
        fixes = []

        def sub(m):
            new = self._fix(m.group())
            if new is None:
                return m.group()
            new = new.capitalize() if m.group()[0].isupper() else new
            fixes.append((m.group(), new))
            return new
        return _WORD.sub(sub, query), fixes

    def find_org(self, text: str) -> str | None:
        t = " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "
        return next((o for o in self.orgs if f" {o} " in t), None)
