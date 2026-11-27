import json
import math

import httpx
import pytest

from rag.bm25 import BM25Index
from rag.corpus import Chunk
from rag.evaluate import mrr, ndcg, recall_at_k
from rag.fusion import rrf
from rag.generate import LLM, answer, extract_citations
from rag.pipeline import HybridRetriever
from rag.rerank import LTRReranker
from rag.text import tokenize


# ---------- tokenizer ----------
def test_tokenize_splits_identifiers_and_keeps_whole():
    toks = set(tokenize("NamedTemporaryFile make_archive"))
    assert {"namedtemporaryfile", "make_archive"} <= toks          # whole identifiers kept
    assert {"name", "temporari", "file", "make", "archiv"} <= toks  # parts, Porter-stemmed


def test_light_stemmer_never_over_cuts():
    from rag.text import _light
    assert _light("named") == "named" and _light("files") == "file" and _light("directories") == "directory"


def test_tokenize_drops_stopwords():
    assert "the" not in tokenize("the quick fox")


# ---------- BM25 ----------
def test_bm25_matches_hand_computed_score():
    docs = ["apple banana", "apple apple cherry", "banana cherry durian"]
    idx = BM25Index(docs, k1=1.2, b=0.75)
    n, df, tf, dl = 3, 2, 2, 3
    avgdl = (2 + 3 + 3) / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert idx.scores("apple")[1] == pytest.approx(expected, rel=1e-5)


def test_bm25_ranks_relevant_doc_first_and_skips_zero_scores():
    idx = BM25Index(["remove a directory tree", "open a file", "sleep for seconds"])
    hits = idx.search("directory remove", k=3)
    assert hits[0][0] == 0 and len(hits) == 1


# ---------- fusion ----------
def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    order = [d for d, _ in fused]
    assert order[0] == 1            # rank 1 + rank 2 beats rank 3 + rank 1
    assert set(order) == {1, 2, 3, 4}


def test_rrf_weights():
    fused = dict(rrf([[1], [2]], k=60, weights=[1.0, 0.5]))
    assert fused[1] == pytest.approx(2 * fused[2])


# ---------- metrics ----------
def test_metrics():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b"}
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert mrr(["x", "a"], rel) == 0.5
    assert ndcg(["a", "b"], rel) == pytest.approx(1.0)
    assert ndcg(["x", "y"], rel) == 0.0


# ---------- end-to-end on a toy corpus ----------
TOY = [
    Chunk("shutil.rmtree", "def shutil.rmtree(path)", "Recursively delete a directory tree."),
    Chunk("os.makedirs", "def os.makedirs(name)", "Super-mkdir; create a leaf directory and all intermediate ones."),
    Chunk("json.dumps", "def json.dumps(obj)", "Serialize obj to a JSON formatted str with optional indent."),
    Chunk("time.sleep", "def time.sleep(secs)", "Delay execution for a given number of seconds."),
    Chunk("random.choice", "def random.choice(seq)", "Choose a random element from a non-empty sequence."),
]


@pytest.fixture(scope="module")
def full():
    from rag.pipeline import DEFAULT_CORPUS
    return HybridRetriever.from_jsonl(DEFAULT_CORPUS).with_reranker(LTRReranker())


def test_toy_pipeline_all_modes():
    from rag.dense import LSAEmbedder
    r = HybridRetriever(TOY, embedder=LSAEmbedder(dim=4, min_df=1))
    for mode in ("bm25", "hybrid"):
        top = r.search("delete directory tree", k=3, mode=mode)
        assert r.chunks[top[0].idx].id == "shutil.rmtree", mode
    # 4-dim LSA on 5 docs is too small to demand rank 1; just require it in the top 2
    assert "shutil.rmtree" in {r.chunks[c.idx].id for c in r.search("delete directory tree", k=2, mode="dense")}


def test_full_corpus_finds_rmtree(full):
    ids = [full.chunks[c.idx].id for c in full.search("recursively delete a folder and its contents", k=5)]
    assert "shutil.rmtree" in ids


def test_reranker_is_interpretable(full):
    w = full.reranker.explain()
    assert set(w) >= {"bm25_norm", "dense_cos", "rrf"}


# ---------- generation (no network: mocked transport) ----------
def _mock_llm(reply: str) -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "Context passages" in body["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})
    return LLM(provider="openai", model="m", base_url="http://llm", api_key="k",
               transport=httpx.MockTransport(handler))


def test_answer_keeps_only_real_citations(full):
    a = answer("delete a directory tree", full,
               _mock_llm("Use shutil.rmtree(path) [shutil.rmtree]. Also [made.up.id]."))
    assert a.citations == ["shutil.rmtree"] and not a.refused


def test_answer_refuses_on_no_evidence(full):
    a = answer("zxqv blorp", full, _mock_llm("should not be called"))
    assert a.refused


def test_extract_citations_dedupes():
    assert extract_citations("[a] [b] [a] [c]", ["a", "b"]) == ["a", "b"]


# ---------- API ----------
def test_api_search():
    from fastapi.testclient import TestClient
    from rag.api import app
    with TestClient(app) as client:
        assert client.get("/health").json()["ok"]
        hits = client.get("/search", params={"q": "parse a JSON string", "k": 3}).json()
        assert len(hits) == 3 and any(h["id"].startswith("json.") for h in hits)
        assert client.get("/search", params={"q": "x y", "mode": "nope"}).status_code == 400
