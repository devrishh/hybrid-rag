"""Grounded answer generation with citations.

Works with any OpenAI-compatible chat endpoint (OpenAI, NVIDIA NIM, Groq, Together, Ollama)
or the Anthropic Messages API. Configure with env vars:

    LLM_PROVIDER=openai     LLM_BASE_URL=https://integrate.api.nvidia.com/v1   LLM_API_KEY=...   LLM_MODEL=...
    LLM_PROVIDER=anthropic  ANTHROPIC_API_KEY=...                               LLM_MODEL=claude-...

If the retriever's best evidence is weak we refuse instead of letting the model guess.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import httpx

SYSTEM = """You answer questions about the Python standard library using ONLY the numbered context passages.
Rules:
- Cite every claim with the passage id in square brackets, e.g. [json.dumps].
- If the passages do not contain the answer, reply exactly: I don't know based on the provided docs.
- Prefer a short code example when it helps. Keep answers under 150 words."""


@dataclass
class Answer:
    text: str
    citations: list[str]
    context_ids: list[str]
    refused: bool = False


def build_prompt(question: str, passages: list[tuple[str, str]]) -> str:
    ctx = "\n\n".join(f"[{pid}]\n{text[:1500]}" for pid, text in passages)
    return f"Context passages:\n\n{ctx}\n\nQuestion: {question}"


def extract_citations(text: str, allowed: list[str]) -> list[str]:
    """Keep only citations that point at passages we actually supplied (drops hallucinated ids)."""
    found = re.findall(r"\[([A-Za-z0-9_.]+)\]", text)
    seen, out = set(), []
    for f in found:
        if f in allowed and f not in seen:
            seen.add(f)
            out.append(f)
    return out


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 transport: httpx.BaseTransport | None = None):
        self.provider = provider or os.environ.get("LLM_PROVIDER", "openai")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        if self.provider == "anthropic":
            self.base_url = base_url or "https://api.anthropic.com/v1"
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        else:
            self.base_url = base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
            self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.http = httpx.Client(timeout=60, transport=transport)

    def complete(self, system: str, user: str) -> str:
        if self.provider == "anthropic":
            r = self.http.post(f"{self.base_url}/messages",
                               headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                               json={"model": self.model, "max_tokens": 600, "system": system,
                                     "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        r = self.http.post(f"{self.base_url.rstrip('/')}/chat/completions",
                           headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"model": self.model, "temperature": 0.1, "max_tokens": 600,
                                 "messages": [{"role": "system", "content": system},
                                              {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def answer(question: str, retriever, llm: LLM, k: int = 5, min_cos: float = 0.25) -> Answer:
    mode = "hybrid+rerank" if retriever.reranker else "hybrid"
    cands = retriever.search(question, k=k, mode=mode)
    ids = [retriever.chunks[c.idx].id for c in cands]
    # Weak-evidence guard. NB: RRF scores can't be used for this - they're rank-based, so the top
    # result always scores ~1/61 even for gibberish. Use the raw signals instead: no query term
    # appears anywhere (BM25 == 0) AND nothing is semantically close -> don't let the LLM improvise.
    if not cands or (max(c.bm25 for c in cands) == 0 and max(c.dense for c in cands) < min_cos):
        return Answer("I don't know based on the provided docs.", [], ids, refused=True)
    passages = [(retriever.chunks[c.idx].id, retriever.chunks[c.idx].full_text()) for c in cands]
    text = llm.complete(SYSTEM, build_prompt(question, passages))
    refused = text.strip().lower().startswith("i don't know")
    return Answer(text, extract_citations(text, ids), ids, refused)
