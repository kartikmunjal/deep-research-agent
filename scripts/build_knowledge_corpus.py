#!/usr/bin/env python3
"""Build a pinned public passage corpus or a closed-context smoke fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.knowledge_architectures.corpus import write_jsonl
from src.knowledge_architectures.datasets import (
    build_passage_map,
    hotpot_closed_context,
    questions_from_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hotpot-smoke", "2wiki-open"], default="hotpot-smoke")
    parser.add_argument("--dataset", default="hotpot_qa")
    parser.add_argument("--config", default="distractor")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--revision", help="Pinned Hugging Face dataset revision; required for open corpus")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("data/knowledge_architectures/hotpot_smoke"))
    args = parser.parse_args()

    from datasets import load_dataset

    if args.mode == "hotpot-smoke":
        dataset = load_dataset(args.dataset, args.config, split=args.split, revision=args.revision)
        rows = dataset.select(range(min(args.limit, len(dataset)))) if args.limit else dataset
        passages, questions = hotpot_closed_context(rows)
        corpus_scope = "closed_context_smoke"
        corpus_splits = [args.split]
    else:
        if not args.revision:
            raise ValueError("--revision is required for 2wiki-open so the corpus is reproducible")
        dataset_name = "ohjoonhee/2WikiMultihopQA"
        corpus_splits = ["train", "validation", "test"]
        split_rows = {
            split: load_dataset(dataset_name, split=split, revision=args.revision)
            for split in corpus_splits
        }
        all_rows = (row for split in corpus_splits for row in split_rows[split])
        passage_map = build_passage_map(all_rows, "2wiki", "open_corpus_benchmark")
        passages = list(passage_map.values())
        question_rows = split_rows[args.split]
        if args.limit:
            question_rows = question_rows.select(range(min(args.limit, len(question_rows))))
        questions = questions_from_rows(
            question_rows,
            passage_map,
            corpus_scope="open_corpus_benchmark",
        )
        args.dataset = dataset_name
        args.config = "default"
        corpus_scope = "open_corpus_benchmark"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_manifest = write_jsonl(passages, args.output_dir / "passages.jsonl")
    with (args.output_dir / "questions.jsonl").open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(json.dumps({
                "question_id": question.question_id,
                "question": question.question,
                "answers": list(question.answers),
                "gold_passage_ids": sorted(question.gold_passage_ids),
                "gold_document_ids": sorted(question.gold_document_ids),
                "category": question.category,
                "answerable": question.answerable,
                "metadata": question.metadata,
            }, sort_keys=True) + "\n")
    manifest = {
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "corpus_splits": corpus_splits,
        "corpus_scope": corpus_scope,
        "questions_without_gold_passages": sum(not question.gold_passage_ids for question in questions),
        "benchmark_claims_allowed": (
            corpus_scope == "open_corpus_benchmark"
            and args.limit is None
            and 100_000 <= len(passages) <= 500_000
            and all(question.gold_passage_ids for question in questions)
        ),
        "questions": len(questions),
        **corpus_manifest,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
