"""Lexical, dense, and hybrid retrieval with matched candidate budgets."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Callable, Iterable, Protocol, Sequence

from .models import Passage, SearchResult


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def corpus_fingerprint(passages: Sequence[Passage]) -> str:
    digest = hashlib.sha256()
    for passage in passages:
        digest.update(passage.passage_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(passage.text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[SearchResult]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, passages: Sequence[Passage], k1: float = 1.2, b: float = 0.75):
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(f"{p.title} {p.text}")) for p in passages]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency: Counter[str] = Counter()
        for tf in self.term_freqs:
            document_frequency.update(tf.keys())
        n = max(len(self.passages), 1)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def search(self, query: str, k: int) -> list[SearchResult]:
        query_terms = tokenize(query)
        scores: list[tuple[float, int]] = []
        for index, tf in enumerate(self.term_freqs):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / max(self.avg_length, 1))
            for term in query_terms:
                frequency = tf.get(term, 0)
                if frequency:
                    score += self.idf.get(term, 0.0) * (frequency * (self.k1 + 1)) / (frequency + norm)
            if score > 0:
                scores.append((score, index))
        top = heapq.nlargest(k, scores)
        return [
            SearchResult(self.passages[index], score, rank, self.name)
            for rank, (score, index) in enumerate(top, start=1)
        ]


class SQLiteBM25Retriever:
    """Disk-backed BM25 using SQLite FTS5 for 100K+ passage corpora."""

    name = "bm25_sqlite_fts5"

    def __init__(self, passages: Sequence[Passage], index_path: str | Path):
        self.passages = {passage.passage_id: passage for passage in passages}
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.index_path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS index_metadata(key TEXT PRIMARY KEY, value TEXT)")
        self.connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(passage_id UNINDEXED, title, text)"
        )
        fingerprint = corpus_fingerprint(passages)
        cached = self.connection.execute(
            "SELECT value FROM index_metadata WHERE key = 'corpus_fingerprint'"
        ).fetchone()
        if not cached or cached[0] != fingerprint:
            self.connection.execute("DELETE FROM passages_fts")
            self.connection.executemany(
                "INSERT INTO passages_fts(passage_id, title, text) VALUES (?, ?, ?)",
                [(passage.passage_id, passage.title, passage.text) for passage in passages],
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO index_metadata(key, value) VALUES ('corpus_fingerprint', ?)",
                (fingerprint,),
            )
            self.connection.commit()

    def search(self, query: str, k: int) -> list[SearchResult]:
        terms = tokenize(query)
        if not terms:
            return []
        fts_query = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
        rows = self.connection.execute(
            "SELECT passage_id, -bm25(passages_fts) AS score "
            "FROM passages_fts WHERE passages_fts MATCH ? ORDER BY score DESC LIMIT ?",
            (fts_query, k),
        ).fetchall()
        return [
            SearchResult(self.passages[passage_id], float(score), rank, self.name)
            for rank, (passage_id, score) in enumerate(rows, start=1)
        ]


class DenseRetriever:
    name = "dense"

    def __init__(self, passages: Sequence[Passage], embed: Callable[[list[str]], list[list[float]]]):
        self.passages = list(passages)
        self.embed = embed
        self.vectors = [_normalize(v) for v in embed([f"{p.title}. {p.text}" for p in passages])]

    def search(self, query: str, k: int) -> list[SearchResult]:
        query_vector = _normalize(self.embed([query])[0])
        scores = [(_dot(query_vector, vector), index) for index, vector in enumerate(self.vectors)]
        top = heapq.nlargest(k, scores)
        return [
            SearchResult(self.passages[index], score, rank, self.name)
            for rank, (score, index) in enumerate(top, start=1)
        ]


class FaissDenseRetriever:
    """FAISS inner-product index for normalized dense vectors."""

    name = "dense_faiss"

    def __init__(
        self,
        passages: Sequence[Passage],
        embed: Callable,
        index_path: str | Path | None = None,
    ):
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Install the 'knowledge' extra for FAISS retrieval") from exc
        self.faiss = faiss
        self.np = np
        self.passages = list(passages)
        self.embed = embed
        self.index_path = Path(index_path) if index_path else None
        fingerprint = corpus_fingerprint(passages)
        metadata_path = self.index_path.with_suffix(self.index_path.suffix + ".json") if self.index_path else None
        cached_metadata = json.loads(metadata_path.read_text()) if metadata_path and metadata_path.exists() else {}
        if self.index_path and self.index_path.exists() and cached_metadata.get("corpus_fingerprint") == fingerprint:
            self.index = faiss.read_index(str(self.index_path))
        else:
            vectors = np.asarray(embed([f"{p.title}. {p.text}" for p in passages]), dtype="float32")
            faiss.normalize_L2(vectors)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            if self.index_path:
                self.index_path.parent.mkdir(parents=True, exist_ok=True)
                faiss.write_index(self.index, str(self.index_path))
                metadata_path.write_text(json.dumps({
                    "corpus_fingerprint": fingerprint,
                    "passages": len(self.passages),
                    "dimensions": int(vectors.shape[1]),
                }, indent=2) + "\n")

    def search(self, query: str, k: int) -> list[SearchResult]:
        vector = self.np.asarray(self.embed([query]), dtype="float32")
        self.faiss.normalize_L2(vector)
        scores, indices = self.index.search(vector, min(k, len(self.passages)))
        return [
            SearchResult(self.passages[int(index)], float(score), rank, self.name)
            for rank, (score, index) in enumerate(zip(scores[0], indices[0]), start=1)
            if index >= 0
        ]


class Reranker(Protocol):
    def __call__(self, query: str, passages: list[Passage]) -> list[float]: ...


class HybridReranker:
    name = "hybrid_rerank"

    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        rerank: Reranker,
        *,
        candidate_k: int = 100,
        rrf_constant: int = 60,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.rerank = rerank
        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant

    def search(self, query: str, k: int) -> list[SearchResult]:
        fused: dict[str, float] = defaultdict(float)
        passages: dict[str, Passage] = {}
        for retriever in (self.bm25, self.dense):
            for result in retriever.search(query, self.candidate_k):
                passage_id = result.passage.passage_id
                passages[passage_id] = result.passage
                fused[passage_id] += 1.0 / (self.rrf_constant + result.rank)

        candidate_ids = [pid for pid, _ in sorted(fused.items(), key=lambda item: (-item[1], item[0]))]
        candidates = [passages[pid] for pid in candidate_ids]
        rerank_scores = self.rerank(query, candidates)
        if len(rerank_scores) != len(candidates):
            raise ValueError("Reranker must return one score per candidate")
        ranked = sorted(zip(rerank_scores, candidates), key=lambda item: (-item[0], item[1].passage_id))[:k]
        return [
            SearchResult(passage, float(score), rank, self.name, {"rrf_score": fused[passage.passage_id]})
            for rank, (score, passage) in enumerate(ranked, start=1)
        ]


class LexicalOverlapReranker:
    """Deterministic smoke reranker; not a benchmark-quality cross-encoder."""

    def __call__(self, query: str, passages: list[Passage]) -> list[float]:
        query_terms = set(tokenize(query))
        return [
            len(query_terms & set(tokenize(f"{passage.title} {passage.text}"))) / max(len(query_terms), 1)
            for passage in passages
        ]


def _normalize(vector: Iterable[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values] if norm else values


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Dense vectors must share a dimension")
    return sum(a * b for a, b in zip(left, right))
