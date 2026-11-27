"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

RRF(d) = sum over rankers r of  1 / (k + rank_r(d))

Why RRF instead of adding scores: BM25 scores are unbounded and corpus-dependent,
cosine scores live in [-1, 1]. Adding them needs per-corpus normalisation that breaks
whenever the corpus changes. RRF only uses ranks, so it needs no tuning.
"""
from __future__ import annotations

from collections import defaultdict


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[tuple[int, float]]:
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] += w / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
