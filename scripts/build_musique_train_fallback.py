#!/usr/bin/env python3
"""Predesignated fallback: rebuild train.jsonl with high question-title-overlap distractors.

Keeps dev_control and frozen_eval untouched. For unanswerable train items,
selects non-supporting distractors with highest question-title/lexical overlap
(and for answerable items, lowest overlap) so entity_title_hits no longer
separates answerable from unanswerable in train.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_musique_contrast import (
    K_TOTAL_PARAGRAPHS,
    MAX_SEQ_TOKENS,
    SPLIT_SEED,
    TOKENIZER_CACHE,
    format_record,
    load_tokenizer,
    sha256_file,
)
from scripts.run_shortcut_probe import extract_question_entities, norm_title, tokenize_content


def distractor_overlap_score(question: str, para: dict) -> tuple[int, int, float]:
    q_norm = norm_title(question)
    q_entities = extract_question_entities(question)
    q_tokens = tokenize_content(question)
    t_norm = norm_title(para["title"])
    title_hit = int(
        bool(t_norm)
        and (
            t_norm in q_norm
            or any(ent == t_norm or (len(ent) >= 4 and ent in t_norm) for ent in q_entities)
        )
    )
    t_tokens = tokenize_content(para["title"])
    p_tokens = tokenize_content(f"{para['title']} {para['paragraph_text']}")
    title_tok_overlap = len(q_tokens & t_tokens)
    body_overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
    return (title_hit, title_tok_overlap, body_overlap)


def select_fallback_paragraphs(row: dict, k_total: int = K_TOTAL_PARAGRAPHS) -> list[dict] | None:
    if len(row["paragraphs"]) < k_total:
        return None
    supp = [p for p in row["paragraphs"] if p["is_supporting"]]
    if len(supp) > k_total:
        return None
    dist = [p for p in row["paragraphs"] if not p["is_supporting"]]
    need = k_total - len(supp)

    seed_bytes = hashlib.sha256(
        f"{SPLIT_SEED}:{row['id']}:{int(bool(row['answerable']))}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    # Shuffle first to break ties deterministically
    dist_shuffled = list(dist)
    rng.shuffle(dist_shuffled)

    if row["answerable"]:
        chosen = supp + dist_shuffled[:need]
    else:
        # Prefer distractors with highest question-title overlap (without over-matching body tokens)
        dist_sorted = sorted(
            dist_shuffled,
            key=lambda p: distractor_overlap_score(row["question"], p)[:2],
            reverse=True,
        )
        chosen = supp + dist_sorted[:need]
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-train", type=Path, default=Path("data/musique_raw/musique_full_v1.0_train.jsonl"))
    parser.add_argument("--base-train", type=Path, default=Path("data/musique_contrast/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/musique_contrast/train_fallback.jsonl"))
    parser.add_argument("--manifest-out", type=Path, default=Path("eval/musique_contrast/train_fallback_manifest.json"))
    args = parser.parse_args()

    allowed_pair_ids = {
        json.loads(l)["pair_id"]
        for l in args.base_train.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    raw_by_id: dict[str, dict[bool, dict]] = defaultdict(dict)
    with args.raw_train.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in allowed_pair_ids:
                raw_by_id[r["id"]][r["answerable"]] = r

    tok, tmpl = load_tokenizer(TOKENIZER_CACHE)
    records = []
    dropped_gt1024 = 0
    for pid in sorted(raw_by_id):
        pair = raw_by_id[pid]
        if set(pair.keys()) != {True, False}:
            continue
        ct = select_fallback_paragraphs(pair[True])
        cf = select_fallback_paragraphs(pair[False])
        if ct is None or cf is None:
            continue
        ft = format_record(pair[True], ct, tok, tmpl)
        ff = format_record(pair[False], cf, tok, tmpl)
        if max(ft["total_tokens"], ff["total_tokens"]) > MAX_SEQ_TOKENS:
            dropped_gt1024 += 1
            continue
        records.extend((ft, ff))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")

    out_sha = sha256_file(args.out)
    summary = {
        "source_pair_ids": len(allowed_pair_ids),
        "fallback_pairs": len(records) // 2,
        "fallback_rows": len(records),
        "dropped_gt1024": dropped_gt1024,
        "sha256": out_sha,
    }
    args.manifest_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
