# Retrieval eval: `test` split (40 questions, 2097 chunks)

Embedder: `lsa-256`  |  Reranker: `ltr`  |  first-stage pool: 50

| mode | recall@5 | recall@10 | hit@1 | hit@5 | mrr@10 | ndcg@10 | latency_ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.629 | 0.688 | 0.300 | 0.675 | 0.463 | 0.509 | 0.2 |
| dense | 0.454 | 0.529 | 0.200 | 0.500 | 0.296 | 0.344 | 1.3 |
| hybrid | 0.596 | 0.675 | 0.300 | 0.675 | 0.442 | 0.482 | 1.6 |
| hybrid+rerank | 0.654 | 0.688 | 0.325 | 0.700 | 0.481 | 0.517 | 2.6 |

## Is `hybrid+rerank` really better? Paired bootstrap, 95% CI of the difference

| vs | metric | mean diff | 95% CI |
|---|---|---|---|
| bm25 | ndcg@10 | +0.009 | [-0.010, +0.027] |
| bm25 | hit@5 | +0.025 | [+0.000, +0.075] |
| dense | ndcg@10 | +0.173 | [+0.086, +0.269] |
| dense | hit@5 | +0.200 | [+0.075, +0.325] |
| hybrid | ndcg@10 | +0.035 | [-0.025, +0.097] |
| hybrid | hit@5 | +0.025 | [-0.050, +0.125] |

_If the CI includes 0, the difference is not distinguishable from noise at this eval-set size._

## Failures for `hybrid+rerank` (no relevant chunk in top 5): 12

- **double ended queue with fast appends and pops from both sides** -> got collections, socket.SocketType.shutdown, collections.deque.append
- **find every match of a regex in a string** -> got re, difflib.SequenceMatcher.find_longest_match, difflib.SequenceMatcher
- **generate a unique identifier** -> got uuid, threading.get_native_id, threading.get_ident
- **standard deviation of a sample** -> got statistics.NormalDist.samples, statistics, random.normalvariate
- **log messages to a file with timestamps** -> got logging.LogRecord.getMessage, logging.Formatter, logging.handlers.NTEventLogHandler.getMessageID
- **run a function in a background thread** -> got asyncio._get_running_loop, asyncio.get_running_loop, threading.Thread.is_alive
- **thread-safe queue between producer and consumer threads** -> got asyncio.Queue, queue, queue.Queue.join
- **run several coroutines concurrently and wait for all of them** -> got concurrent.futures.Executor.shutdown, concurrent.futures.ProcessPoolExecutor.shutdown, concurrent.futures.ThreadPoolExecutor.shutdown
- **insert many rows into sqlite efficiently** -> got sqlite3, sqlite3.Row.keys, sqlite3.Cursor.fetchall
- **open a TCP connection to a server** -> got asyncio.Server.close, socket, asyncio.AbstractServer.close
- **define a set of named constants** -> got socket, logging.setLoggerClass, re
- **which operating system is the program running on** -> got pathlib, platform.freedesktop_os_release, random.SystemRandom
