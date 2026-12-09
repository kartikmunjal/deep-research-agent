"""Embedding and reranking adapters with optional heavyweight dependencies."""

from __future__ import annotations

import hashlib
import math

from .models import Passage
from .retrieval import tokenize


class HashingEmbedder:
    """Deterministic smoke embedder; never report as a dense benchmark."""

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in tokenize(text):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, "big") % self.dimensions
                sign = -1.0 if digest[0] & 1 else 1.0
                vector[bucket] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector] if norm else vector)
        return vectors


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 64,
        revision: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the 'knowledge' extra for dense retrieval") from exc
        self.model = SentenceTransformer(model_name, device=device, revision=revision)
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > self.batch_size,
        )
        return vectors


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 64,
        revision: str | None = None,
    ):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install the 'knowledge' extra for reranking") from exc
        self.model = CrossEncoder(model_name, device=device, revision=revision)
        self.batch_size = batch_size

    def __call__(self, query: str, passages: list[Passage]) -> list[float]:
        pairs = [(query, f"{passage.title}. {passage.text}") for passage in passages]
        return [float(score) for score in self.model.predict(pairs, batch_size=self.batch_size)]
