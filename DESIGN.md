# Design notes & interview prep

Read this until you can explain every point without looking. An interviewer will pick one line of
your resume and dig in for 20 minutes; this is that conversation.

## Why these choices

**Why build BM25 instead of `rank_bm25`?** To show I understand it. Scoring is
`IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))`. `k1` caps how much repeated terms help (saturation),
`b` penalises long documents. I use the Lucene IDF `ln(1 + (N−df+0.5)/(df+0.5))` because the classic
form goes negative for terms in more than half the docs. The inverted index means a query only touches
docs that contain its terms, not all 2,097.

**Why hybrid at all?** BM25 is great at exact identifiers (`rmtree`, `makedirs`) and bad at paraphrase
("folder" vs "directory"). Dense retrieval is the reverse. Their errors are partly independent, so combining helps.

**Why RRF, not adding scores?** BM25 scores are unbounded and change with the corpus; cosine is in [−1, 1].
Adding them needs normalisation that breaks when the corpus changes. RRF uses ranks only:
`Σ w/(60 + rank)`. k=60 is the value from the original paper; it flattens the difference between rank 1 and rank 5.

**Why a reranker?** First stage is cheap and recall-oriented (top 50). The reranker spends more effort on
just those 50 for precision. Two-stage retrieval is the standard production pattern.

**How was the reranker trained without labels?** Weak supervision: take a docstring's first sentence,
delete the function's own name from it (so the model can't cheat by matching the name), and use it as a
pseudo-query whose correct answer is that chunk. ~900 queries × ~50 candidates = ~24k training rows.
The hand-written eval set is never used for training.

**What did the reranker learn?** Run `LTRReranker().fit(r).explain()`. The biggest weight is `text_cov`
(query-term coverage in the doc text). That's partly an artifact: pseudo-queries are sentences *from* the
doc, so coverage is unrealistically predictive. Real user queries paraphrase more. That's the main
limitation of this weak-labelling scheme, and why a cross-encoder or a few hundred real labels would help.

**Why logistic regression over gradient boosting?** On dev, GBDT got *worse* with more weak-label data
(it fit the artifacts above). Logreg is also interpretable: I can show which signal it trusts.

**Why a dev/test split and a bootstrap?** If you tune on the same questions you report, the number is
inflated. With 40 test questions, a 0.02 nDCG gap can be luck; the paired bootstrap resamples questions
to give a confidence interval on the *difference*.

**Why brute-force vector search instead of FAISS?** 2k × 256 floats is 2 MB; a matrix multiply takes ~1 ms.
An ANN index adds approximation error and complexity for no gain here. Switch at roughly 100k+ chunks (HNSW).

**Why one chunk per function?** API docs have natural boundaries, and it gives stable ids for labelling.
For long prose (PDFs) I'd use ~300–500-token windows with overlap and track the source section.

**How do you stop hallucinated answers?** (1) The prompt says answer only from context and say
"I don't know". (2) Citations are parsed and any id not in the retrieved set is dropped. (3) If no query term
matches anything (BM25 = 0) and nothing is semantically close, we refuse before calling the LLM.
Bug I hit: I first used the RRF score for (3), but RRF is rank-based, so the top hit always scores ~1/61,
even for gibberish. A test caught it.

## Questions to expect

1. Walk me through what happens to a query, end to end.
2. What do k1 and b do? What happens at b=0?
3. Your hybrid didn't significantly beat BM25. Why, and what would you try next?
   *(LSA is weak on paraphrase; try bge embeddings + cross-encoder; collect real queries; query rewriting.)*
4. How would you evaluate answer quality, not just retrieval? *(faithfulness: every claim supported by a cited
   passage; LLM-as-judge on a labelled sample; check judge agreement against your own labels.)*
5. How would this scale to 10M documents? *(Elasticsearch/OpenSearch for BM25, HNSW/IVF for vectors, sharding,
   caching frequent queries, precomputed embeddings in a batch job.)*
6. How would you update the index when docs change? *(stable chunk ids; upsert changed chunks; LSA would need a refit,
   which is one argument for a pretrained embedder.)*

## Ideas to extend it yourself (do at least one; it makes the project yours)
- Run the bge + cross-encoder experiment on your laptop and add the numbers to the README.
- Add 40 more questions from people you know: real phrasing beats yours.
- Point it at a different corpus (your college notes, FastAPI docs) via `load_jsonl`.
- Query rewriting with an LLM ("folder" → "directory") and measure whether it helps.
