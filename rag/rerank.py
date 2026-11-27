"""Second-stage rerankers. First stage (hybrid) is cheap and recall-oriented; the reranker
looks at only the top-N candidates and spends more effort on precision.

* ``LTRReranker``          - learning-to-rank on hand-built features, trained with *weak supervision*
                             (no human labels needed, see ``make_training_pairs``). Offline, ~1s to train.
* ``CrossEncoderReranker`` - a transformer that reads (query, passage) together. Best quality;
                             needs ``pip install sentence-transformers`` and a model download.
"""
from __future__ import annotations

import math
import random
import re
from typing import TYPE_CHECKING

import numpy as np

from .text import tokenize

if TYPE_CHECKING:
    from .pipeline import Candidate, HybridRetriever

FEATURES = [
    "bm25_norm", "bm25_rrank", "dense_cos", "dense_rrank", "rrf",
    "title_cov", "text_cov", "name_hit", "is_module", "depth", "log_len",
]


def featurize(query: str, cands: list["Candidate"], retriever: "HybridRetriever") -> np.ndarray:
    q = set(tokenize(query))
    max_bm25 = max((c.bm25 for c in cands), default=0.0) or 1.0
    rows = []
    for c in cands:
        chunk = retriever.chunks[c.idx]
        title_toks = set(tokenize(chunk.id))           # identifier tokens: "pathlib path mkdir"
        text_toks = retriever.doc_tokens[c.idx]
        last = chunk.id.rsplit(".", 1)[-1].lower()
        rows.append([
            c.bm25 / max_bm25,
            1.0 / c.bm25_rank if c.bm25_rank else 0.0,
            c.dense,
            1.0 / c.dense_rank if c.dense_rank else 0.0,
            c.rrf * 60,                                    # rescale to ~[0, 2]
            len(q & title_toks) / max(len(q), 1),
            len(q & text_toks) / max(len(q), 1),
            float(any(t in q for t in tokenize(last))),
            float(chunk.title.startswith("module ")),
            chunk.id.count("."),
            math.log1p(len(chunk.text)),
        ])
    return np.asarray(rows, dtype=np.float32)


_SENT = re.compile(r"(?<=[.!?])\s")


def make_training_pairs(retriever: "HybridRetriever", n: int = 900, pool: int = 30, seed: int = 0):
    """Weak supervision: the first sentence of a docstring is a decent "query" for that chunk.

    We hide the chunk's own identifier from the pseudo-query so the model can't learn a trivial
    "name appears in query" shortcut, then label the source chunk 1 and every other candidate 0.
    The hand-written eval set is NEVER used here (that would leak test data into training).
    """
    rng = random.Random(seed)
    idxs = rng.sample(range(len(retriever.chunks)), min(n, len(retriever.chunks)))
    X, y, groups = [], [], []
    for g, i in enumerate(idxs):
        chunk = retriever.chunks[i]
        first = _SENT.split(chunk.text.replace("\n", " "), 1)[0]
        name = chunk.id.rsplit(".", 1)[-1]
        query = re.sub(re.escape(name), " ", first, flags=re.I).strip()
        if len(tokenize(query)) < 3:
            continue
        cands = retriever.candidates(query, pool)
        if i not in {c.idx for c in cands}:
            continue                                       # first stage missed it: nothing to rerank
        X.append(featurize(query, cands, retriever))
        y.extend(int(c.idx == i) for c in cands)
        groups.extend([g] * len(cands))
    return np.vstack(X), np.asarray(y), np.asarray(groups)


class LTRReranker:
    name = "ltr"

    def __init__(self, model: str = "logreg"):
        self.model_kind = model

    def fit(self, retriever: "HybridRetriever", **kw) -> "LTRReranker":
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X, y, _ = make_training_pairs(retriever, **kw)
        if self.model_kind == "logreg":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        else:
            self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                        max_leaf_nodes=15, random_state=0)
        self.model.fit(X, y)
        self.n_train = len(y)
        return self

    def explain(self) -> dict[str, float]:
        """Standardised logistic-regression weights: which signals the reranker trusts."""
        if self.model_kind != "logreg":
            raise ValueError("explain() needs the logreg model")
        return {f: round(float(w), 3) for f, w in zip(FEATURES, self.model[-1].coef_[0])}

    def rerank(self, query: str, cands: list["Candidate"], retriever: "HybridRetriever") -> list["Candidate"]:
        if not cands:
            return cands
        p = self.model.predict_proba(featurize(query, cands, retriever))[:, 1]
        for c, s in zip(cands, p):
            c.rerank = float(s)
        return sorted(cands, key=lambda c: -c.rerank)


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self.name = model
        self.model = CrossEncoder(model)

    def fit(self, retriever, **kw):
        return self

    def rerank(self, query, cands, retriever):
        pairs = [(query, retriever.chunks[c.idx].full_text()[:2000]) for c in cands]
        for c, s in zip(cands, self.model.predict(pairs)):
            c.rerank = float(s)
        return sorted(cands, key=lambda c: -c.rerank)
