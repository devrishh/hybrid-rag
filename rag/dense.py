"""Dense retrieval: pluggable embedders + an exact cosine-similarity index.

Embedders
---------
* ``LSAEmbedder``   - TF-IDF -> truncated SVD (latent semantic analysis). Fully offline,
                      trains on your corpus in seconds. The default so the project runs anywhere.
* ``STEmbedder``    - any sentence-transformers model (e.g. BAAI/bge-small-en-v1.5).
                      ``pip install sentence-transformers``; downloads the model on first use.
* ``APIEmbedder``   - any OpenAI-compatible /embeddings endpoint (OpenAI, NVIDIA NIM, Together...).

The index is brute-force matrix multiplication. At <100k chunks that is faster and simpler
than an ANN library; swap in FAISS/HNSW past that point (see DESIGN.md).
"""
from __future__ import annotations

import os
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    name: str

    def fit(self, docs: list[str]) -> "Embedder": ...
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class LSAEmbedder:
    def __init__(self, dim: int = 256, seed: int = 0, min_df: int = 2):
        self.name = f"lsa-{dim}"
        self.dim, self.seed, self.min_df = dim, seed, min_df

    def fit(self, docs: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                     sublinear_tf=True, min_df=self.min_df)
        x = self.tfidf.fit_transform(docs)
        self.svd = TruncatedSVD(n_components=min(self.dim, x.shape[1] - 1), random_state=self.seed)
        self.svd.fit(x)
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        return _l2norm(self.svd.transform(self.tfidf.transform(texts)).astype(np.float32))


class STEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model)
        # bge models expect an instruction prefix on queries only
        self.query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in model else ""

    def fit(self, docs: list[str]) -> "STEmbedder":
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


class APIEmbedder:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        import httpx

        self.model = model or os.environ.get("EMBED_MODEL", "text-embedding-3-small")
        self.name = self.model
        self.base_url = (base_url or os.environ.get("EMBED_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("EMBED_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.http = httpx.Client(timeout=60)

    def fit(self, docs: list[str]) -> "APIEmbedder":
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 96):
            r = self.http.post(f"{self.base_url}/embeddings",
                               headers={"Authorization": f"Bearer {self.api_key}"},
                               json={"model": self.model, "input": texts[i:i + 96]})
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return _l2norm(np.asarray(out, dtype=np.float32))


def make_embedder(kind: str | None = None) -> Embedder:
    kind = kind or os.environ.get("EMBEDDER", "lsa")
    if kind == "lsa":
        return LSAEmbedder()
    if kind.startswith("st:"):
        return STEmbedder(kind[3:])
    if kind == "api":
        return APIEmbedder()
    raise ValueError(f"unknown embedder {kind!r} (use lsa | st:<model> | api)")


class DenseIndex:
    def __init__(self, embedder: Embedder, docs: list[str]):
        self.embedder = embedder.fit(docs)
        self.matrix = self.embedder.encode(docs)          # (n_docs, dim), rows L2-normalised

    def scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query], is_query=True)[0]
        return self.matrix @ q                             # cosine similarity

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        top = top[np.argsort(-s[top])]
        return [(int(i), float(s[i])) for i in top]
