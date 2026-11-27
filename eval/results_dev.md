# Retrieval eval: `dev` split (40 questions, 2097 chunks)

Embedder: `lsa-256`  |  Reranker: `ltr`  |  first-stage pool: 50

| mode | recall@5 | recall@10 | hit@1 | hit@5 | mrr@10 | ndcg@10 | latency_ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.592 | 0.706 | 0.300 | 0.750 | 0.499 | 0.517 | 0.2 |
| dense | 0.460 | 0.633 | 0.325 | 0.575 | 0.451 | 0.457 | 1.3 |
| hybrid | 0.596 | 0.721 | 0.325 | 0.750 | 0.499 | 0.513 | 1.6 |
| hybrid+rerank | 0.602 | 0.742 | 0.350 | 0.775 | 0.533 | 0.538 | 2.4 |

## Is `hybrid+rerank` really better? Paired bootstrap, 95% CI of the difference

| vs | metric | mean diff | 95% CI |
|---|---|---|---|
| bm25 | ndcg@10 | +0.021 | [-0.020, +0.063] |
| bm25 | hit@5 | +0.025 | [+0.000, +0.075] |
| dense | ndcg@10 | +0.081 | [+0.005, +0.167] |
| dense | hit@5 | +0.200 | [+0.050, +0.350] |
| hybrid | ndcg@10 | +0.025 | [-0.028, +0.080] |
| hybrid | hit@5 | +0.025 | [-0.050, +0.125] |

_If the CI includes 0, the difference is not distinguishable from noise at this eval-set size._

## Failures for `hybrid+rerank` (no relevant chunk in top 5): 9

- **dictionary that gives a default value for missing keys** -> got collections.OrderedDict.setdefault, weakref.WeakValueDictionary.get, json.dumps
- **all possible orderings of a list** -> got random.sample, random.Random.sample, difflib.get_close_matches
- **replace all matches of a regular expression** -> got fnmatch, re, glob.translate
- **pick a random element from a list** -> got random, random.Random.choices, random.choices
- **check if two floats are approximately equal** -> got math.sumprod, statistics, difflib.SequenceMatcher
- **show the differences between two lists of lines like a patch** -> got difflib, difflib.Differ, difflib.SequenceMatcher
- **download a web page with the standard library** -> got time.tzset, random.normalvariate, json
- **write a context manager using a generator function** -> got asyncio.Runner, contextlib.aclosing, contextlib.AbstractContextManager
- **handle Ctrl+C or a termination signal** -> got os.WIFSIGNALED, os.WTERMSIG, os.ttyname
