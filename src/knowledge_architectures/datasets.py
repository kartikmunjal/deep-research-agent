"""Public benchmark adapters for knowledge-architecture experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .models import BenchmarkQuestion, Passage


def _context_parts(row: dict) -> tuple[list[str], list[list[str]]]:
    context = row.get("context", {})
    titles = context.get("title", []) if isinstance(context, dict) else []
    sentences = context.get("sentences", context.get("content", [])) if isinstance(context, dict) else []
    return titles, sentences


def build_passage_map(rows: Iterable[dict], dataset_name: str, corpus_scope: str) -> dict[tuple[str, str], Passage]:
    passage_by_key: dict[tuple[str, str], Passage] = {}
    for row in rows:
        titles, sentences = _context_parts(row)
        for title, paragraph_sentences in zip(titles, sentences):
            text = " ".join(paragraph_sentences)
            key = (title, text)
            if key not in passage_by_key:
                passage_id = f"{dataset_name}:{len(passage_by_key):08d}"
                passage_by_key[key] = Passage(
                    passage_id=passage_id,
                    document_id=f"wiki:{title}",
                    title=title,
                    text=text,
                    metadata={"corpus_scope": corpus_scope, "dataset": dataset_name},
                )
    return passage_by_key


def questions_from_rows(
    rows: Iterable[dict],
    passage_by_key: dict[tuple[str, str], Passage],
    *,
    corpus_scope: str,
) -> list[BenchmarkQuestion]:
    questions: list[BenchmarkQuestion] = []
    for row in rows:
        titles, sentences = _context_parts(row)
        title_to_ids: dict[str, list[str]] = defaultdict(list)
        for title, paragraph_sentences in zip(titles, sentences):
            key = (title, " ".join(paragraph_sentences))
            if key in passage_by_key:
                title_to_ids[title].append(passage_by_key[key].passage_id)

        supporting = row.get("supporting_facts", {})
        supporting_titles = supporting.get("title", []) if isinstance(supporting, dict) else []
        gold_ids = {
            passage_id
            for title in supporting_titles
            for passage_id in title_to_ids.get(title, [])
        }
        questions.append(
            BenchmarkQuestion(
                question_id=str(row.get("id", row.get("_id", len(questions)))),
                question=row["question"],
                answers=(str(row.get("answer", "")),),
                gold_passage_ids=frozenset(gold_ids),
                gold_document_ids=frozenset(f"wiki:{title}" for title in supporting_titles),
                category=str(row.get("type", "multi_hop")),
                metadata={"corpus_scope": corpus_scope},
            )
        )
    return questions


def hotpot_closed_context(rows: Iterable[dict]) -> tuple[list[Passage], list[BenchmarkQuestion]]:
    """Convert HotpotQA rows into a closed-context smoke benchmark.

    This corpus contains only paragraphs attached to selected questions. It is
    useful for deterministic plumbing tests but is not comparable to published
    full-wiki retrieval results.
    """
    rows = list(rows)
    passage_by_key = build_passage_map(rows, "hotpot", "closed_context_smoke")
    questions = questions_from_rows(rows, passage_by_key, corpus_scope="closed_context_smoke")
    return list(passage_by_key.values()), questions
