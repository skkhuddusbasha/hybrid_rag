"""Answer generation, streaming, with first-token latency measured at the source.

Providers
  openrouter (default)  any OpenAI-compatible endpoint. OpenRouter cloud by default; for a fully local LLM
                        set RAG_LLM_BASE_URL=http://localhost:11434/v1 (Ollama) and RAG_LLM_MODEL=<local model>.
                        Key comes from OPENROUTER_API_KEY (or RAG_LLM_API_KEY) - never from code or files.
  anthropic             Claude via the Anthropic SDK (non-streaming path, native citations).

`generate()` yields {"type":"token","text":..} events then one {"type":"done", ttft_ms, total_ms, tokens,
decode_tok_s, text}. TTFT = request sent -> first non-empty content delta.
"""
import base64
import mimetypes
import os
import time
from functools import lru_cache
from typing import Iterator

from .config import Config
from .retrieve import Hit

SYSTEM = """You are a healthcare support assistant for patients and staff of a care provider.
Rules:
- Answer ONLY from the numbered sources. If they do not contain the answer, say so and offer a human agent.
- You give administrative information, not diagnosis or personal medical advice; for symptoms or treatment
  decisions refer the user to their clinician, and for danger signs to emergency care.
- Quote doses, dates, fees and times exactly as written. Do not infer or round.
- Be brief: answer in one sentence, add a second only if essential. Cite sources like [1] after each fact.
- Never ask for or repeat personal identifiers."""


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f'[{i}] {h.payload["title"]} (v{h.payload["version"]}, {h.payload["section"] or "overview"})\n{h.payload["parent_text"]}'
        for i, h in enumerate(hits, 1))


def sources(hits: list[Hit]) -> list[dict]:
    return [{"n": i, "title": h.payload["title"], "section": h.payload["section"] or "overview",
             "score": round(h.score, 2)} for i, h in enumerate(hits, 1)]


def _image_parts(images: list[Hit]) -> list[dict]:
    parts = []
    for h in images:
        path = h.payload.get("image_path")
        if path:
            mt = mimetypes.guess_type(path)[0] or "image/png"
            parts += [{"type": "text", "text": f'Figure: {h.payload["title"]}. {h.payload["text"]}'},
                      {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{base64.b64encode(open(path, 'rb').read()).decode()}"}}]
    return parts


@lru_cache(maxsize=4)
def _client(base_url: str, key: str):
    """One pooled client per endpoint: keep-alive connections skip the TLS handshake on every request."""
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=key, timeout=90)


def _openai_stream(cfg: Config, question: str, hits, images) -> Iterator[dict]:
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("RAG_LLM_API_KEY") or ("local" if "localhost" in cfg.llm_base_url else None)
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY (or RAG_LLM_API_KEY) in the environment")
    client = _client(cfg.llm_base_url, key)
    content = [{"type": "text", "text": f"Sources:\n{build_context(hits)}\n\nQuestion: {question}"}, *_image_parts(images)]
    t0 = time.perf_counter()
    stream = client.chat.completions.create(
        model=cfg.llm_model, max_tokens=cfg.max_tokens, stream=True, stream_options={"include_usage": True},
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}])
    first, parts, usage, n_chunks = None, [], None, 0
    for ev in stream:
        if getattr(ev, "usage", None):
            usage = ev.usage
        if not ev.choices:
            continue
        txt = ev.choices[0].delta.content
        if txt:
            if first is None:
                first = time.perf_counter()
            n_chunks += 1
            parts.append(txt)
            yield {"type": "token", "text": txt}
    end = time.perf_counter()
    tokens = usage.completion_tokens if usage and usage.completion_tokens else n_chunks
    first = first or end
    yield {"type": "done", "text": "".join(parts), "ttft_ms": round((first - t0) * 1000, 1),
           "total_ms": round((end - t0) * 1000, 1), "tokens": tokens,
           "decode_tok_s": round(tokens / max(end - first, 1e-6), 1),     # billed completion tokens / visible streaming time: upper bound
           "words_per_s": round(len("".join(parts).split()) / max(end - first, 1e-6), 1),   # visible text only
           "prompt_tokens": getattr(usage, "prompt_tokens", None), "model": cfg.llm_model}


def _anthropic_once(cfg: Config, question: str, hits, images) -> Iterator[dict]:
    import anthropic
    t0 = time.perf_counter()
    msg = anthropic.Anthropic().messages.create(
        model=cfg.llm_model, max_tokens=cfg.max_tokens, system=SYSTEM,
        messages=[{"role": "user", "content": f"Sources:\n{build_context(hits)}\n\nQuestion: {question}"}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    dt = (time.perf_counter() - t0) * 1000
    yield {"type": "token", "text": text}
    yield {"type": "done", "text": text, "ttft_ms": round(dt, 1), "total_ms": round(dt, 1),
           "tokens": msg.usage.output_tokens, "decode_tok_s": 0.0, "prompt_tokens": msg.usage.input_tokens, "model": cfg.llm_model}


def generate(cfg: Config, question: str, hits: list[Hit], images: list[Hit] = ()) -> Iterator[dict]:
    return (_anthropic_once if cfg.llm_provider == "anthropic" else _openai_stream)(cfg, question, hits, images)
