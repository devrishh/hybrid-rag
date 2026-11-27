# hybrid-rag

Retrieval-augmented QA over the Python standard library docs, built to be **measured**, not demoed.

- **BM25 written from scratch** (inverted index, Lucene IDF, identifier boosting)
- **Dense retrieval** with pluggable embedders: offline LSA, any sentence-transformers model, or any OpenAI-compatible embeddings API
- **Reciprocal Rank Fusion** to combine them without score normalisation
- **Learning-to-rank reranker** trained with *weak supervision* (no human labels), plus an optional cross-encoder
- **A hand-labelled eval set** (80 questions, dev/test split) with Recall@k, MRR, nDCG and **paired bootstrap confidence intervals**
- Cited answer generation (any OpenAI-compatible LLM or Anthropic) that **drops hallucinated citations** and **refuses** when retrieval finds nothing
- FastAPI service + CLI, 15 tests, no network needed for tests

```
query ─┬─> BM25 (top 50) ──┐
       └─> dense (top 50) ─┴─> RRF fusion ─> LTR rerank ─> top-k ─> LLM w/ citations
```

## Results: held-out test split (40 questions, 2,097 chunks)

Defaults were tuned **only on the dev split** ([ablations](eval/ablations.md)); these are test numbers, run once.

| mode | Recall@5 | Hit@5 | MRR@10 | nDCG@10 | latency |
|---|---|---|---|---|---|
| BM25 | 0.629 | 0.675 | 0.463 | 0.509 | 0.2 ms |
| dense (LSA-256) | 0.454 | 0.500 | 0.296 | 0.344 | 1.3 ms |
| hybrid (RRF) | 0.596 | 0.675 | 0.442 | 0.482 | 1.6 ms |
| **hybrid + rerank** | **0.654** | **0.700** | **0.481** | **0.517** | 2.6 ms |

**Honest reading:** the full pipeline beats dense-only by +0.17 nDCG (95% CI [+0.09, +0.27]). Against tuned BM25 it is
ahead on every metric, but the CI includes zero, so I can't claim it's better at this eval size. The weak link is the
offline LSA embedder: on code-docs queries with vocabulary mismatch ("folder" vs "directory"), LSA isn't much of an
improvement on BM25. See [eval/results.md](eval/results.md) for the full table and every failure case.

**Next experiment:** swap in a real embedding model and a cross-encoder; the code already supports both:
```bash
pip install sentence-transformers
python -m rag.evaluate --embedder st:BAAI/bge-small-en-v1.5 --reranker ce:BAAI/bge-reranker-base
```

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 15 tests, ~8s, offline
python -m rag.evaluate --split test                   # reproduces the table above
python -m rag.cli "remove a directory and everything in it"
uvicorn rag.api:app --reload                          # http://127.0.0.1:8000/docs
```

Cited answers (optional). Any OpenAI-compatible endpoint works, e.g. NVIDIA NIM:
```bash
export LLM_BASE_URL=https://integrate.api.nvidia.com/v1 LLM_API_KEY=... LLM_MODEL=meta/llama-3.1-8b-instruct
python -m rag.cli "how do I pretty print json" --ask
```

## Layout

| file | what it does |
|---|---|
| `rag/corpus.py` | builds the corpus from stdlib docstrings (one chunk per function/class/method, stable ids) |
| `rag/text.py` | tokenizer for code docs: splits `snake_case`/`CamelCase`, keeps whole identifiers, Porter stemming |
| `rag/bm25.py` | BM25 with an inverted index, vectorised scoring |
| `rag/dense.py` | embedders (LSA / sentence-transformers / API) + exact cosine index |
| `rag/fusion.py` | weighted Reciprocal Rank Fusion |
| `rag/rerank.py` | weak-supervision LTR reranker (logistic regression, 11 features), cross-encoder option |
| `rag/evaluate.py` | metrics, paired bootstrap, markdown report |
| `rag/generate.py` | grounded generation, citation filtering, weak-evidence refusal |
| `rag/api.py`, `rag/cli.py` | FastAPI service and CLI |
| `eval/questions.jsonl` | 80 hand-written questions with labelled relevant chunk ids, `dev`/`test` split |

Design decisions and trade-offs: [DESIGN.md](DESIGN.md).
