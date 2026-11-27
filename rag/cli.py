"""python -m rag.cli "how do I delete a folder recursively"  [--ask] [--mode hybrid]"""
from __future__ import annotations

import argparse

from .generate import LLM, answer
from .pipeline import MODES, HybridRetriever
from .rerank import LTRReranker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid+rerank", choices=MODES)
    ap.add_argument("--ask", action="store_true", help="generate a cited answer with the configured LLM")
    args = ap.parse_args()

    r = HybridRetriever.from_jsonl().with_reranker(LTRReranker())
    if args.ask:
        a = answer(args.query, r, LLM(), k=args.k)
        print(a.text, "\n\ncitations:", ", ".join(a.citations) or "-")
        return
    for n, c in enumerate(r.search(args.query, k=args.k, mode=args.mode), 1):
        ch = r.chunks[c.idx]
        first = ch.text.split("\n", 1)[0][:110]
        print(f"{n}. {ch.id:<40} bm25#{c.bm25_rank or '-':<3} dense#{c.dense_rank or '-':<3} | {first}")


if __name__ == "__main__":
    main()
