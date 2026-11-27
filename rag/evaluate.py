"""Offline retrieval evaluation against the hand-labelled set in eval/questions.jsonl.

Metrics (binary relevance, multiple relevant docs allowed per question):
  Recall@k  - fraction of a question's relevant chunks found in the top k (averaged over questions)
  Hit@k     - did at least one relevant chunk make the top k?
  MRR@10    - 1 / rank of the first relevant chunk (0 if none in top 10)
  nDCG@10   - rewards relevant chunks more the higher they appear, normalised to [0, 1]

Run:  python -m rag.evaluate            (writes eval/results.md)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .pipeline import MODES, HybridRetriever
from .rerank import LTRReranker

ROOT = Path(__file__).resolve().parent.parent


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def mrr(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for i, r in enumerate(ranked[:k], 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], 1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def load_questions(path: Path = ROOT / "eval" / "questions.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def evaluate(retriever: HybridRetriever, questions: list[dict], mode: str) -> dict:
    rows, per_q = [], []
    t0 = time.perf_counter()
    for q in questions:
        ranked = [retriever.chunks[c.idx].id for c in retriever.search(q["question"], k=10, mode=mode)]
        rel = set(q["relevant"])
        m = {"recall@5": recall_at_k(ranked, rel, 5), "recall@10": recall_at_k(ranked, rel, 10),
             "hit@1": hit_at_k(ranked, rel, 1), "hit@5": hit_at_k(ranked, rel, 5),
             "mrr@10": mrr(ranked, rel), "ndcg@10": ndcg(ranked, rel)}
        rows.append(m)
        per_q.append({"qid": q["qid"], "question": q["question"], "top3": ranked[:3], **m})
    ms = (time.perf_counter() - t0) * 1000 / len(questions)
    agg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return {"mode": mode, "latency_ms": ms, **agg, "per_question": per_q}


def paired_bootstrap(a: list[float], b: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) per question with a 95% bootstrap CI. Paired: same questions resampled for both."""
    import numpy as np
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def to_markdown(results: list[dict], meta: dict) -> str:
    cols = ["recall@5", "recall@10", "hit@1", "hit@5", "mrr@10", "ndcg@10", "latency_ms"]
    lines = [f"# Retrieval eval: `{meta['split']}` split ({meta['n_questions']} questions, {meta['n_chunks']} chunks)", "",
             f"Embedder: `{meta['embedder']}`  |  Reranker: `{meta['reranker']}`  |  first-stage pool: {meta['pool']}", "",
             "| mode | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in results:
        lines.append(f"| {r['mode']} | " + " | ".join(
            f"{r[c]:.1f}" if c == "latency_ms" else f"{r[c]:.3f}" for c in cols) + " |")
    best = results[-1]
    lines += ["", f"## Is `{best['mode']}` really better? Paired bootstrap, 95% CI of the difference", "",
              "| vs | metric | mean diff | 95% CI |", "|---|---|---|---|"]
    for base in results[:-1]:
        for metric in ("ndcg@10", "hit@5"):
            m, lo, hi = paired_bootstrap([q[metric] for q in base["per_question"]],
                                         [q[metric] for q in best["per_question"]])
            lines.append(f"| {base['mode']} | {metric} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ["", "_If the CI includes 0, the difference is not distinguishable from noise at this eval-set size._"]
    misses = [q for q in best["per_question"] if q["hit@5"] == 0]
    lines += ["", f"## Failures for `{best['mode']}` (no relevant chunk in top 5): {len(misses)}", ""]
    lines += [f"- **{q['question']}** -> got {', '.join(q['top3'])}" for q in misses]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=None, help="lsa | st:<model> | api  (default: $EMBEDDER or lsa)")
    ap.add_argument("--reranker", default="ltr", help="ltr (logistic regression) | ltr-gbdt | ce:<model>")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"],
                    help="report on this split. Tune on dev, report test. (default: test)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.md"))
    args = ap.parse_args()

    from .dense import make_embedder
    retriever = HybridRetriever.from_jsonl(embedder=make_embedder(args.embedder))
    if args.reranker.startswith("ce:"):
        from .rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(args.reranker[3:])
    else:
        reranker = LTRReranker("gbdt" if args.reranker == "ltr-gbdt" else "logreg")
    retriever.with_reranker(reranker)

    questions = [q for q in load_questions() if args.split == "all" or q["split"] == args.split]
    results = [evaluate(retriever, questions, m) for m in MODES]
    meta = {"n_questions": len(questions), "n_chunks": len(retriever.chunks), "pool": retriever.pool,
            "embedder": retriever.dense.embedder.name, "reranker": args.reranker, "split": args.split}
    md = to_markdown(results, meta)
    Path(args.out).write_text(md)
    Path(args.out).with_suffix(".json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    print(md)


if __name__ == "__main__":
    main()
