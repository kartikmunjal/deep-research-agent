"""Deterministic corpus construction with content-addressed passages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

from .models import Passage


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_document(
    document_id: str,
    title: str,
    text: str,
    *,
    chunk_words: int = 120,
    overlap_words: int = 20,
    section_path: tuple[str, ...] = (),
    source_revision: str | None = None,
    metadata: dict | None = None,
) -> list[Passage]:
    if chunk_words <= 0 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Require chunk_words > overlap_words >= 0")

    words = text.split()
    step = chunk_words - overlap_words
    passages: list[Passage] = []
    for index, start in enumerate(range(0, len(words), step)):
        chunk = " ".join(words[start : start + chunk_words]).strip()
        if not chunk:
            continue
        digest = content_hash(chunk)[:16]
        passages.append(
            Passage(
                passage_id=f"{document_id}:{index}:{digest}",
                document_id=document_id,
                title=title,
                text=chunk,
                section_path=section_path,
                source_revision=source_revision,
                start_char=start,
                end_char=min(start + chunk_words, len(words)),
                metadata={**(metadata or {}), "content_sha256": content_hash(chunk)},
            )
        )
    return passages


def write_jsonl(passages: Iterable[Passage], output: str | Path) -> dict:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    digest = hashlib.sha256()
    with output.open("w", encoding="utf-8") as handle:
        for passage in passages:
            line = json.dumps(passage.to_dict(), sort_keys=True, ensure_ascii=False)
            handle.write(line + "\n")
            digest.update((line + "\n").encode("utf-8"))
            count += 1
    return {"path": str(output), "passages": count, "sha256": digest.hexdigest()}


def read_jsonl(path: str | Path) -> Iterator[Passage]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield Passage.from_dict(json.loads(line))
