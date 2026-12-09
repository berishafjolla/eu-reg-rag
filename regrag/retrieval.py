"""Keyword (BM25), dense and hybrid retrieval."""
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .corpus import Passage

MODEL = "BAAI/bge-small-en-v1.5"
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [tokenize(t) for t in texts]
        self.n, self.k1 = len(docs), k1
        average = sum(map(len, docs)) / max(self.n, 1)
        self.norm = [k1 * (1 - b + b * len(d) / average) for d in docs]
        self.postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(tokenize(query)):
            hits = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.norm[i])
        return out


class Dense:
    """Cosine similarity over sentence embeddings, computed locally with ONNX."""

    def __init__(self, texts: list[str], cache: Path | None = None):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(MODEL)
        if cache and cache.exists():
            self.matrix = np.load(cache)
            if len(self.matrix) != len(texts):
                raise ValueError("The index does not match the passages. Run 'build' again.")
        else:
            self.matrix = self._unit(list(self.model.embed(texts, batch_size=16)))
            if cache:
                np.save(cache, self.matrix)

    @staticmethod
    def _unit(vectors) -> np.ndarray:
        m = np.asarray(vectors, dtype=np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self._unit(list(self.model.query_embed(query)))[0]


def fuse(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: combine rankings without comparing their raw scores."""
    total = np.zeros(len(rankings[0]))
    for order in rankings:
        total[order] += 1 / (k + 1 + np.arange(len(order)))
    return total


class Retriever:
    def __init__(self, passages: list[Passage], cache: Path | None = None, dense=None):
        texts = [p.search_text for p in passages]
        self.passages = passages
        self.bm25 = BM25(texts)
        self.dense = dense or Dense(texts, cache)

    def search(self, query: str, k: int = 6, mode: str = "hybrid") -> list[Passage]:
        if mode == "bm25":
            scores = self.bm25.scores(query)
        elif mode == "dense":
            scores = self.dense.scores(query)
        elif mode == "hybrid":
            parts = [self.bm25.scores(query), self.dense.scores(query)]
            scores = fuse([np.argsort(-s, kind="stable") for s in parts])
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return [self.passages[i] for i in np.argsort(-scores, kind="stable")[:k]]
