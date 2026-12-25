"""Stage 6: hybrid retrieval (BM25 + dense) with an optional reranker.

    .venv/Scripts/python.exe -m src.retrieval
    USE_RERANK=1 .venv/Scripts/python.exe -m src.retrieval

BM25 matches exact terms, embeddings match meaning. Neither wins everywhere:
BM25 is better on model numbers and rare words, dense is better on paraphrases.
So run both and fuse.

Fusion uses RECIPROCAL RANK FUSION: each list contributes 1/(60 + rank), and the
scores are summed. It uses rank only, so it needs no normalisation between a
cosine similarity (0-1) and a BM25 score (unbounded) — that scale-freedom is why
RRF is the default in production systems.

The reranker is a cross-encoder: it reads the query and the document TOGETHER,
which the bi-encoder never does. Far more accurate, far too slow for 20,000
documents — so it runs on the top 30 candidates only.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# bge models are trained with this prefix on the QUERY side only, not documents.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60
CANDIDATES = 30
VECTOR_CACHE = "data/review_vectors.npz"

USE_RERANK = os.getenv("USE_RERANK", "0") == "1"
# bm25 | dense | hybrid — the ablation the README reports. Set per run:
#   SEARCH_MODE=dense python -m src.evaluate retrieval
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")

_token = re.compile(r"\w+")


def tokens(text: str) -> list[str]:
    return _token.findall(text.lower())


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def index():
    """Build once per process.

    Embeddings are cached to disk and keyed by review_id, so the ablation does
    not re-embed 20,000 reviews four times. The ids are checked on load: if the
    corpus changed, the cache is stale and gets rebuilt rather than silently
    returning vectors for the wrong reviews.
    """
    df = pd.read_parquet("data/reviews.parquet")
    embedder = SentenceTransformer(EMBED_MODEL, device=device())
    ids = df.review_id.to_numpy()

    vectors = None
    cache = Path(VECTOR_CACHE)
    if cache.exists():
        try:
            with np.load(cache) as data:
                if np.array_equal(data["ids"], ids) and \
                        data["vectors"].shape[0] == len(df):
                    vectors = data["vectors"]
                    print(f"loaded cached embeddings {vectors.shape} from {cache}")
        except (KeyError, OSError, ValueError) as error:
            print(f"ignoring unusable vector cache: {error}")

    if vectors is None:
        print(f"embedding {len(df):,} reviews on {device()}…")
        vectors = embedder.encode(df.text.tolist(), normalize_embeddings=True,
                                  batch_size=64, show_progress_bar=True)
        np.savez_compressed(cache, vectors=vectors, ids=ids)
        print(f"cached embeddings to {cache}")

    bm25 = BM25Okapi([tokens(t) for t in df.text])
    return df, embedder, vectors, bm25


@lru_cache(maxsize=1)
def reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, device=device())


def search(query: str, k: int = 8, mode: str | None = None) -> list[dict]:
    df, embedder, vectors, bm25 = index()
    mode = (mode or SEARCH_MODE).lower()

    if mode == "bm25":
        best = list(np.argsort(-bm25.get_scores(tokens(query)))[:CANDIDATES])
    elif mode == "dense":
        query_vec = embedder.encode(QUERY_PREFIX + query,
                                    normalize_embeddings=True)
        best = list(np.argsort(-(vectors @ query_vec))[:CANDIDATES])
    elif mode == "hybrid":
        query_vec = embedder.encode(QUERY_PREFIX + query,
                                    normalize_embeddings=True)
        dense = np.argsort(-(vectors @ query_vec))[:CANDIDATES]
        sparse = np.argsort(-bm25.get_scores(tokens(query)))[:CANDIDATES]

        fused: dict[int, float] = {}
        for ranking in (dense, sparse):
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:CANDIDATES]
    else:
        raise ValueError(f"unknown SEARCH_MODE {mode!r} — use bm25, dense or hybrid")
    if USE_RERANK:
        pairs = [(query, str(df.text.iloc[i])) for i in best]
        scores = reranker().predict(pairs, batch_size=32)
        best = [i for _, i in sorted(zip(scores, best), reverse=True)]

    return [{"review_id": int(df.review_id.iloc[i]),
             "rating": int(df.rating.iloc[i]),
             "date": str(df.date.iloc[i].date()),
             "text": str(df.text.iloc[i])[:800]} for i in best[:k]]


if __name__ == "__main__":
    print(f"mode: {SEARCH_MODE} | reranker: {'ON' if USE_RERANK else 'off'}")
    print("  SEARCH_MODE=bm25|dense|hybrid   USE_RERANK=1\n")

    for question in ["cable stopped working", "sound quality complaints",
                     "microphone picks up background noise",
                     "does it work with a mobile app?"]:
        print(f"Q: {question}")
        for hit in search(question, k=4):
            print(f"  [{hit['review_id']:>5}] {hit['rating']}* {hit['text'][:100]}")
        print()
