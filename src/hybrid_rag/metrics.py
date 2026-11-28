"""Metrics: word error rate (Levenshtein over words), percentiles, normalisation."""
import re
import statistics

_TOK = re.compile(r"[a-z0-9$%]+(?:[.,/:\-][a-z0-9]+)*")


def normalize(text: str) -> list[str]:
    """lower-case words; markdown/punctuation ignored; numbers, $, %, 180/120, no-show kept intact."""
    return _TOK.findall(text.lower())


def wer(ref: list[str] | str, hyp: list[str] | str) -> dict:
    """Word error rate = (S + D + I) / N with a full edit-distance alignment."""
    r = normalize(ref) if isinstance(ref, str) else ref
    h = normalize(hyp) if isinstance(hyp, str) else hyp
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    i, j, S, D, I = n, m, 0, 0, 0
    while i or j:                                   # backtrace to split the errors
        if i and j and d[i][j] == d[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            S += r[i - 1] != h[j - 1]; i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1
    return {"wer": (S + D + I) / n if n else float(bool(m)), "S": S, "D": D, "I": I, "N": n}


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summary(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 2) if xs else 0, "p50": round(pct(xs, 50), 2),
            "p95": round(pct(xs, 95), 2), "min": round(min(xs), 2) if xs else 0, "max": round(max(xs), 2) if xs else 0}
