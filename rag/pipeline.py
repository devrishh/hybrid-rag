"""The retrieval pipeline: BM25 + dense -> RRF -> (optional) rerank -> top-k."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25Index
from .corpus import Chunk, load_jsonl
from .dense import DenseIndex, Embedder, make_embedder
from .fusion import rrf
from .text import tokenize

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"
MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")


@dataclass
class Candidate:
    idx: int
    bm25: float = 0.0
    bm25_rank: int = 0          # 0 = not retrieved by this ranker
    dense: float = 0.0
    dense_rank: int = 0
    rrf: float = 0.0
    rerank: float | None = None
    debug: dict = field(default_factory=dict)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, pool: int = 50,
                 title_boost: int = 4, weights: tuple[float, float] = (1.0, 0.75)):
        self.chunks = chunks
        self.pool = pool
        self.weights = list(weights)            # RRF weights for (bm25, dense)
        texts = [c.full_text() for c in chunks]
        self.doc_tokens = [set(tokenize(t)) for t in texts]
        # Defaults (title_boost=4, weights=(1, .75)) were picked on the *dev* split; see eval/README.
        # BM25F-lite: repeat the identifier so "rmtree" / "makedirs" matches count for more than
        # an incidental mention deep inside some other function's docstring.
        id_text = [" ".join(c.id.split(".")) for c in chunks]
        self.bm25 = BM25Index([(i + " ") * title_boost + t for i, t in zip(id_text, texts)])
        self.dense = DenseIndex(embedder or make_embedder(), texts)
        self.reranker = None

    @classmethod
    def from_jsonl(cls, path: Path = DEFAULT_CORPUS, **kw) -> "HybridRetriever":
        return cls(load_jsonl(path), **kw)

    def with_reranker(self, reranker) -> "HybridRetriever":
        self.reranker = reranker.fit(self)
        return self

    def candidates(self, query: str, pool: int | None = None) -> list[Candidate]:
        pool = pool or self.pool
        bm = self.bm25.search(query, pool)
        de = self.dense.search(query, pool)
        cands: dict[int, Candidate] = {}
        for r, (i, s) in enumerate(bm, 1):
            cands.setdefault(i, Candidate(i)).__dict__.update(bm25=s, bm25_rank=r)
        for r, (i, s) in enumerate(de, 1):
            cands.setdefault(i, Candidate(i)).__dict__.update(dense=s, dense_rank=r)
        fused = rrf([[i for i, _ in bm], [i for i, _ in de]], weights=self.weights)
        for i, s in fused:
            cands[i].rrf = s
        return [cands[i] for i, _ in fused][:pool]

    def search(self, query: str, k: int = 10, mode: str = "hybrid+rerank") -> list[Candidate]:
        if mode == "bm25":
            return [Candidate(i, bm25=s, bm25_rank=r) for r, (i, s) in enumerate(self.bm25.search(query, k), 1)]
        if mode == "dense":
            return [Candidate(i, dense=s, dense_rank=r) for r, (i, s) in enumerate(self.dense.search(query, k), 1)]
        cands = self.candidates(query)
        if mode == "hybrid+rerank":
            if self.reranker is None:
                raise RuntimeError("no reranker attached; call .with_reranker(...) or use mode='hybrid'")
            cands = self.reranker.rerank(query, cands, self)
        elif mode != "hybrid":
            raise ValueError(f"mode must be one of {MODES}")
        return cands[:k]
