#!/usr/bin/env python3
"""Create blinded human-review items plus a separate answer key."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--candidates', type=Path, required=True)
    p.add_argument('--passages', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--n', type=int, default=120)
    p.add_argument('--seed', type=int, default=20261203)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    pool = json.loads(a.candidates.read_text())['items']; rng = random.Random(a.seed); rng.shuffle(pool)
    selected = pool[:a.n]
    passages = {p['passage_id']: p for p in (json.loads(x) for x in a.passages.open(encoding='utf-8'))}
    review, key = [], []
    for i, item in enumerate(selected, 1):
        review_id = f'HR{i:04d}'
        context = [{k: passages[pid][k] for k in ('passage_id', 'title', 'text')}
                   for pid in item['gold_passage_ids'] if pid in passages]
        review.append({'review_id': review_id, 'question': item['question'],
                       'candidate_mode': item['candidate_mode'], 'context': context,
                       'human_label': None, 'answerable': None,
                       'evidence_passage_ids': [], 'evidence_spans': [], 'notes': ''})
        key.append({'review_id': review_id, 'question_id': item['question_id'],
                    'gold_answer': item['gold_answer'],
                    'gold_passage_ids': item['gold_passage_ids']})
    (a.output_dir/'human_review_120.jsonl').write_text('\n'.join(json.dumps(x) for x in review)+'\n')
    (a.output_dir/'human_review_120.key.jsonl').write_text('\n'.join(json.dumps(x) for x in key)+'\n')
    (a.output_dir/'README.md').write_text('''# Human Review\n\nLabel `human_review_120.jsonl` while keeping the `.key.jsonl` file hidden. For each item, record `human_label` using `supported`, `unsupported`, `ambiguous`, or `unanswerable`; set `answerable`; identify evidence passage IDs and spans; and explain decisions in `notes`. Do not edit the key.\n''')

if __name__ == '__main__': main()
