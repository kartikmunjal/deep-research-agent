#!/usr/bin/env python3
"""Evaluate answer-string presence in the ranked retrieved contexts.

This is a deterministic retrieval-conditioned diagnostic, not a generative QA score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def norm(value: str) -> str:
    return " ".join(value.lower().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--retrieval-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    passages = {p["passage_id"]: p for p in (json.loads(line) for line in (args.data_dir / "passages.jsonl").open(encoding="utf-8"))}
    questions = {q["question_id"]: q for q in (json.loads(line) for line in (args.data_dir / "questions.jsonl").open(encoding="utf-8"))}
    frozen = json.loads(args.retrieval_result.read_text(encoding="utf-8"))
    out = {"mode": "retrieval_conditioned_answer_string_presence", "claims_allowed": False, "arms": {}}
    for arm, payload in frozen["arms"].items():
        rows = []
        for item in payload["per_question"]:
            q = questions[item["question_id"]]
            answer = norm(str(q["answers"][0]))
            contexts = [norm(passages[pid]["text"]) for pid in item["retrieved_passage_ids"] if pid in passages]
            rows.append({"question_id": item["question_id"], "answer_found": any(answer and answer in c for c in contexts)})
        out["arms"][arm] = {"n": len(rows), "answer_string_presence": sum(r["answer_found"] for r in rows) / len(rows), "per_question": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
