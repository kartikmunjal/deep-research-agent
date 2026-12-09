"""Typed records shared by corpus, retrieval, and evaluation code."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document_id: str
    title: str
    text: str
    section_path: tuple[str, ...] = ()
    source_revision: str | None = None
    start_char: int = 0
    end_char: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["section_path"] = list(self.section_path)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Passage":
        value = dict(value)
        value["section_path"] = tuple(value.get("section_path", ()))
        return cls(**value)


@dataclass(frozen=True)
class BenchmarkQuestion:
    question_id: str
    question: str
    answers: tuple[str, ...]
    gold_passage_ids: frozenset[str]
    gold_document_ids: frozenset[str]
    category: str = "multi_hop"
    answerable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    passage: Passage
    score: float
    rank: int
    retriever: str
    metadata: dict[str, Any] = field(default_factory=dict)
