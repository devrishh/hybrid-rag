"""Okapi BM25, implemented from scratch with an inverted index.

score(q, d) = sum_t IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
IDF(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      # Lucene variant, never negative
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokenize


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(docs)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        # term -> list[(doc_idx, tf)]   (an inverted index: we only touch docs that contain a query term)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            tf = Counter(tokenize(doc))
            self.doc_len[i] = sum(tf.values())
            for term, count in tf.items():
                self.postings[term].append((i, count))
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.idf = {
            t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idx = np.fromiter((d for d, _ in postings), dtype=np.int64, count=len(postings))
            tf = np.fromiter((c for _, c in postings), dtype=np.float32, count=len(postings))
            scores[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        if k >= len(s):
            top = np.argsort(-s)
        else:
            top = np.argpartition(-s, k)[:k]
            top = top[np.argsort(-s[top])]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]
