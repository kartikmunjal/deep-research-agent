"""Question-level retrieval metrics and aggregate summaries."""

from __future__ import annotations

from dataclasses import dataclass
import re
import string
from typing import Iterable

from .models import BenchmarkQuestion, SearchResult


@dataclass(frozen=True)
class QuestionMetrics:
    question_id: str
    recall_at: dict[int, float]
    reciprocal_rank: float
    joint_document_recall: float


def evaluate_retrieval(
    question: BenchmarkQuestion,
    results: list[SearchResult],
    ks: tuple[int, ...] = (1, 5, 10, 20),
) -> QuestionMetrics:
    ranked_passages = [result.passage.passage_id for result in results]
    ranked_documents = [result.passage.document_id for result in results]
    gold_passages = question.gold_passage_ids
    gold_documents = question.gold_document_ids

    recall_at = {
        k: len(gold_passages & set(ranked_passages[:k])) / max(len(gold_passages), 1)
        for k in ks
    }
    first_rank = next((rank for rank, pid in enumerate(ranked_passages, 1) if pid in gold_passages), None)
    reciprocal_rank = 1.0 / first_rank if first_rank else 0.0
    joint_document_recall = float(bool(gold_documents) and gold_documents.issubset(set(ranked_documents)))
    return QuestionMetrics(question.question_id, recall_at, reciprocal_rank, joint_document_recall)


def aggregate(metrics: Iterable[QuestionMetrics]) -> dict:
    rows = list(metrics)
    if not rows:
        return {"n": 0, "recall_at": {}, "mrr": 0.0, "joint_document_recall": 0.0}
    ks = sorted(rows[0].recall_at)
    return {
        "n": len(rows),
        "recall_at": {str(k): sum(row.recall_at[k] for row in rows) / len(rows) for k in ks},
        "mrr": sum(row.reciprocal_rank for row in rows) / len(rows),
        "joint_document_recall": sum(row.joint_document_recall for row in rows) / len(rows),
    }


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, answers: Iterable[str]) -> float:
    normalized = normalize_answer(prediction)
    return float(any(normalized == normalize_answer(answer) for answer in answers))
