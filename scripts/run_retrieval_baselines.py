#!/usr/bin/env python3
"""Evaluate BM25, dense, and hybrid+rereanker retrieval arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.knowledge_architectures.corpus import read_jsonl
from src.knowledge_architectures.embeddings import (
    CrossEncoderReranker,
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from src.knowledge_architectures.metrics import aggregate, evaluate_retrieval
from src.knowledge_architectures.models import BenchmarkQuestion
from src.knowledge_architectures.retrieval import (
    BM25Retriever,
    DenseRetriever,
    FaissDenseRetriever,
    HybridReranker,
    LexicalOverlapReranker,
    SQLiteBM25Retriever,
)


def load_questions(path: Path) -> list[BenchmarkQuestion]:
    questions = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row["answers"] = tuple(row["answers"])
            row["gold_passage_ids"] = frozenset(row["gold_passage_ids"])
            row["gold_document_ids"] = frozenset(row["gold_document_ids"])
            questions.append(BenchmarkQuestion(**row))
    return questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eval/knowledge_architectures/results/baselines.json"))
    parser.add_argument("--dense-model", default="hashing-smoke")
    parser.add_argument("--dense-revision")
    parser.add_argument("--reranker-model", default="lexical-smoke")
    parser.add_argument("--reranker-revision")
    parser.add_argument("--device")
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--reranker-batch-size", type=int, default=64)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--max-k", type=int, default=20)
    parser.add_argument("--index-dir", type=Path, default=Path(".cache/knowledge_architectures"))
    args = parser.parse_args()

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    passages = list(read_jsonl(args.data_dir / "passages.jsonl"))
    questions = load_questions(args.data_dir / "questions.jsonl")

    if args.dense_model == "hashing-smoke":
        embedder = HashingEmbedder()
    else:
        embedder = SentenceTransformerEmbedder(
            args.dense_model,
            device=args.device,
            batch_size=args.embedding_batch_size,
            revision=args.dense_revision,
        )
    if args.reranker_model == "lexical-smoke":
        reranker = LexicalOverlapReranker()
    else:
        reranker = CrossEncoderReranker(
            args.reranker_model,
            device=args.device,
            batch_size=args.reranker_batch_size,
            revision=args.reranker_revision,
        )

    smoke_mode = args.dense_model == "hashing-smoke" or args.reranker_model == "lexical-smoke"
    if smoke_mode:
        bm25 = BM25Retriever(passages)
        dense = DenseRetriever(passages, embedder)
    else:
        bm25 = SQLiteBM25Retriever(passages, args.index_dir / "bm25.sqlite")
        dense = FaissDenseRetriever(passages, embedder, args.index_dir / "dense.faiss")
    arms = {
        "bm25": bm25,
        "dense": dense,
        "hybrid_rerank": HybridReranker(bm25, dense, reranker, candidate_k=args.candidate_k),
    }
    result = {
        "corpus_manifest": manifest,
        "dense_model": {"name": args.dense_model, "revision": args.dense_revision},
        "reranker_model": {"name": args.reranker_model, "revision": args.reranker_revision},
        "embedding_batch_size": args.embedding_batch_size,
        "reranker_batch_size": args.reranker_batch_size,
        "benchmark_claims_allowed": (
            bool(manifest.get("benchmark_claims_allowed"))
            and not smoke_mode
            and bool(args.dense_revision)
            and bool(args.reranker_revision)
        ),
        "arms": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, retriever in arms.items():
        started = time.perf_counter()
        ranked = [(question, retriever.search(question.question, args.max_k)) for question in questions]
        rows = [evaluate_retrieval(question, hits) for question, hits in ranked]
        elapsed = time.perf_counter() - started
        result["arms"][name] = {
            **aggregate(rows),
            "answer_exact_match": None,
            "answer_exact_match_status": "not_run_retrieval_only",
            "elapsed_seconds": elapsed,
            "mean_query_latency_ms": 1000 * elapsed / max(len(questions), 1),
            "candidate_k": args.candidate_k if name == "hybrid_rerank" else None,
            "final_k": args.max_k,
            "per_question": [
                {
                    "question_id": row.question_id,
                    "recall_at": {str(k): value for k, value in row.recall_at.items()},
                    "reciprocal_rank": row.reciprocal_rank,
                    "joint_document_recall": row.joint_document_recall,
                    "retrieved_passage_ids": [hit.passage.passage_id for _, hits in [ranked[row_index]] for hit in hits],
                }
                for row_index, row in enumerate(rows)
            ],
        }
        # Preserve completed arms if a later reranker arm is slow or fails.
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
