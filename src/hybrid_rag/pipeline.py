import threading
import time
from typing import Iterator

from .config import Config
from .generate import generate, sources
from .retrieve import Retriever
from .safety import triage

ESCALATE = ("I couldn't find this in our knowledge base. I'll connect you with a member of our "
            "support team who can help.")


class Agent:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.retriever = Retriever(self.cfg)
        self._lock = threading.Lock()          # serialise local retrieval across server threads

    def route(self, question: str, audience: str | None = "patient"):
        """-> (route, message|None, SearchResult|None). No LLM call."""
        if (msg := triage(question)):
            return "emergency", msg, None
        with self._lock:
            res = self.retriever.search(question, audience=audience)
        if not res.hits and not res.images:
            return "escalate", ESCALATE, res
        return "answer", None, res

    def stream(self, question: str, audience: str | None = "patient") -> Iterator[dict]:
        """route event -> token events -> done event (with end-to-end first-token latency)."""
        t0 = time.perf_counter()
        route, msg, res = self.route(question, audience)
        ret_ms = round((time.perf_counter() - t0) * 1000, 1)
        yield {"type": "route", "route": route, "retrieval_ms": ret_ms,
               "timings_ms": res.trace["timings_ms"] if res else {}, "sources": sources(res.hits) if res else [],
               "figures": [h.payload["title"] for h in res.images] if res else []}
        if route != "answer":
            yield {"type": "token", "text": msg}
            yield {"type": "done", "text": msg, "ttft_ms": 0.0, "total_ms": 0.0, "tokens": 0, "decode_tok_s": 0.0,
                   "e2e_first_token_ms": ret_ms, "retrieval_ms": ret_ms, "route": route}
            return
        for ev in generate(self.cfg, question, res.hits, res.images):
            if ev["type"] == "done":
                ev |= {"retrieval_ms": ret_ms, "e2e_first_token_ms": round(ret_ms + ev["ttft_ms"], 1), "route": route}
            yield ev

    def ask(self, question: str, audience: str | None = "patient") -> dict:
        route, msg, res = self.route(question, audience)
        if route != "answer":
            return {"answer": msg, "route": route, "result": res}
        done = next(e for e in generate(self.cfg, question, res.hits, res.images) if e["type"] == "done")
        return {"answer": done["text"], "route": route, "result": res, "stats": done}
