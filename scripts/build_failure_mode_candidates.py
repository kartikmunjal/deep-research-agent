#!/usr/bin/env python3
"""Build a reproducible, unverified candidate pool for Phase 1 annotation.

This intentionally does not claim human labels. It samples public 2Wiki items
into strata that can be reviewed and corrected before use as an evaluation set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


MODES = ("multi_hop", "aggregation", "conflict_or_time", "unanswerable", "needle", "entity_ambiguity")


def stable_mode(row: dict, index: int) -> str:
    text = f"{row['question']} {row.get('answer', '')}".lower()
    if any(token in text for token in ("which of", "how many", "both", "combined", "total")):
        return "aggregation"
    if any(token in text for token in ("before", "after", "former", "later", "current", "known as")):
        return "conflict_or_time"
    if any(token in text for token in ("who", "which person", "which film", "which city")):
        return "entity_ambiguity"
    if index % 5 == 0:
        return "needle"
    return "multi_hop"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=360)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.questions.open(encoding="utf-8")]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    buckets = {mode: [] for mode in MODES}
    for index, row in enumerate(rows):
        buckets[stable_mode(row, index)].append(row)
    target = args.n // len(MODES)
    selected = []
    for mode in MODES:
        for row in buckets[mode][:target]:
            selected.append({
                "item_id": hashlib.sha256(str(row["question_id"]).encode()).hexdigest()[:16],
                "question_id": row["question_id"],
                "question": row["question"],
                "gold_answer": row["answers"][0],
                "gold_passage_ids": row["gold_passage_ids"],
                "gold_document_ids": row["gold_document_ids"],
                "candidate_mode": mode,
                "human_label": None,
                "answerable": None,
                "minimal_evidence_spans": [],
                "adjudication_note": "REQUIRES_HUMAN_VERIFICATION",
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "status": "candidate_pool_unverified",
        "source": "2WikiMultiHopQA",
        "seed": args.seed,
        "requested_n": args.n,
        "items": selected,
        "annotation_gate": "Do not score models until 100+ items are hand-verified and re-labeled after seven days.",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
