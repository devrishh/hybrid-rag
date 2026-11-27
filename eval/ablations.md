# Ablations (dev split only — these decided the defaults)

All numbers: dev split, 40 questions, LSA-256 dense, logistic-regression LTR reranker.

## Stemming
| stemmer | mode | nDCG@10 | MRR@10 | Hit@5 | Recall@10 |
|---|---|---|---|---|---|
| none | bm25 | 0.460 | 0.482 | 0.675 | 0.613 |
| none | hybrid | 0.449 | 0.434 | 0.625 | 0.654 |
| none | hybrid+rerank | 0.480 | 0.489 | 0.700 | 0.642 |
| light | bm25 | 0.485 | 0.518 | 0.700 | 0.617 |
| light | hybrid | 0.493 | 0.509 | 0.675 | 0.671 |
| light | hybrid+rerank | 0.520 | 0.537 | 0.700 | 0.692 |
| porter | bm25 | 0.517 | 0.499 | 0.750 | 0.706 |
| porter | hybrid | 0.513 | 0.499 | 0.750 | 0.721 |
| porter | hybrid+rerank | 0.538 | 0.533 | 0.775 | 0.742 |

**Decision:** Porter. Note that on the *test* split Porter did slightly worse for plain BM25 than the
light stemmer had — a reminder that with 40 questions per split, differences of ~0.03 are noise.
I did not switch back after seeing test numbers, because choosing based on test is overfitting to it.

## First-stage knobs (grid searched on dev)
- LSA dimension: 128 / 256 / 384 → 256 (best recall@10 into the reranker pool)
- identifier boost in BM25 (BM25F-lite): 0 / 2 / 4 → 4
- RRF weights (bm25, dense): (1,1) / (1,.75) / (1,.5) → (1,.75); LSA is the weaker ranker so it gets less weight
- Reranker: logistic regression vs gradient-boosted trees, 900 vs 2000 weak-label queries →
  logreg / 900. GBDT overfit the weak labels (dev nDCG fell from 0.509 to 0.481 when given more weak-label data;
  measured with the light stemmer, before the switch to Porter).
