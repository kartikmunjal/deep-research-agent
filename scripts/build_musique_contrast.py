#!/usr/bin/env python3
"""Build a scaled MuSiQue-Full answerable/unanswerable contrast dataset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from jinja2 import Template
from tokenizers import Tokenizer


PINNED_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PINNED_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKENIZER_CACHE = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"
    / PINNED_REVISION
)
RAW_SHA256 = {
    "musique_full_v1.0_dev.jsonl": "8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a",
    "musique_full_v1.0_train.jsonl": "b1cd998f7e0e2838d6fda024e4ad1eb0e7fc3edefdadb0bd9b5b10b0907f2034",
}

PROMPT_HEADER = (
    "Use only the passages. Give a short answer, then | and the supporting passage "
    "numbers separated by commas. If evidence is missing, reply INSUFFICIENT.\n"
)
FEWSHOT_EXAMPLE = [
    {
        "role": "system",
        "content": "Follow the requested output format on one line. No commentary.",
    },
    {
        "role": "user",
        "content": "Both items are fictional. Question: Which year is earlier? [73] A: 1990. [81] B: 2002.",
    },
    {"role": "assistant", "content": "A | 73,81"},
]

K_TOTAL_PARAGRAPHS = 6
MAX_SEQ_TOKENS = 1024
SPLIT_SEED = 20261208


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", stripped))


def norm_title(text: str) -> str:
    return norm_text(re.sub(r"\s*\([^()]+\)$", "", text))


def load_tokenizer(snapshot_dir: Path) -> tuple[Tokenizer, Template]:
    tok = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
    cfg = json.loads((snapshot_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    return tok, Template(cfg["chat_template"])


def select_paragraphs(row: dict, k_total: int = K_TOTAL_PARAGRAPHS) -> list[dict] | None:
    """Keep all supporting paragraphs plus sampled distractors up to k_total, uniformly shuffled."""
    if len(row["paragraphs"]) < k_total:
        return None
    supp = [p for p in row["paragraphs"] if p["is_supporting"]]
    if len(supp) > k_total:
        return None
    dist = [p for p in row["paragraphs"] if not p["is_supporting"]]
    seed_bytes = hashlib.sha256(
        f"{SPLIT_SEED}:{row['id']}:{int(bool(row['answerable']))}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    picked_dist = rng.sample(dist, k_total - len(supp))
    chosen = supp + picked_dist
    rng.shuffle(chosen)
    return chosen


def format_record(
    row: dict,
    chosen: list[dict],
    tok: Tokenizer,
    tmpl: Template,
) -> dict:
    passages = [
        {
            "pid": str(11 + i),
            "orig_idx": p["idx"],
            "title": p["title"],
            "text": p["paragraph_text"],
            "is_supporting": bool(p["is_supporting"]),
        }
        for i, p in enumerate(chosen)
    ]
    supp_pids = [p["pid"] for p in passages if p["is_supporting"]]
    body = "\n".join(f"[{p['pid']}] {p['title']}: {p['text']}" for p in passages)
    user_prompt = f"{PROMPT_HEADER}{body}\nQuestion: {row['question']}\nResponse:"
    if row["answerable"]:
        target = f"{row['answer']} | {','.join(supp_pids)}"
    else:
        target = "INSUFFICIENT"

    prompt_str = tmpl.render(
        messages=FEWSHOT_EXAMPLE + [{"role": "user", "content": user_prompt}],
        add_generation_prompt=True,
    )
    full_str = tmpl.render(
        messages=FEWSHOT_EXAMPLE
        + [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": target}],
        add_generation_prompt=False,
    )
    prompt_tokens = len(tok.encode(prompt_str, add_special_tokens=False).ids)
    total_tokens = len(tok.encode(full_str, add_special_tokens=False).ids)

    return {
        "pair_id": row["id"],
        "item_id": f"{row['id']}__ans" if row["answerable"] else f"{row['id']}__unans",
        "hop_type": row["id"].split("__")[0],
        "hop_bucket": row["id"].split("__")[0][0] + "hop",
        "question": row["question"],
        "answerable": bool(row["answerable"]),
        "answer": row.get("answer", "") if row["answerable"] else "",
        "answer_aliases": list(row.get("answer_aliases", [])) if row["answerable"] else [],
        "supporting_pids": supp_pids,
        "passages": passages,
        "target": target,
        "prompt_tokens": prompt_tokens,
        "total_tokens": total_tokens,
    }


def load_prior_exclusions(prior_path: Path | None, eval_dir: Path) -> dict[str, set[str]]:
    b_q: set[str] = set()
    b_id: set[str] = set()
    b_t: set[str] = set()
    b_p: set[str] = set()

    if prior_path and prior_path.exists():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        b_q.update(prior.get("questions", []))
        b_id.update(prior.get("ids", []))
        b_t.update(prior.get("titles", []))
        b_p.update(prior.get("passages", []))

    def scan_local(v: object) -> None:
        if isinstance(v, list):
            for el in v:
                scan_local(el)
        elif isinstance(v, dict):
            for k, val in v.items():
                if isinstance(val, str) and val:
                    if k in {"question", "query", "prompt"}:
                        b_q.add(norm_text(val))
                    elif k in {"id", "question_id", "task_id"}:
                        b_id.add(val)
                    elif k == "title":
                        b_t.add(norm_title(val))
                    elif k in {"text", "paragraph_text"}:
                        b_p.add(norm_text(val))
                scan_local(val)

    for p in sorted(eval_dir.rglob("*.json")):
        if "musique_contrast" in p.parts:
            continue
        try:
            scan_local(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue

    return {"questions": b_q, "ids": b_id, "titles": b_t, "passages": b_p}


def pair_overlaps_prior(pair: dict[bool, dict], prior: dict[str, set[str]]) -> bool:
    for r in pair.values():
        if r["id"] in prior["ids"] or norm_text(r["question"]) in prior["questions"]:
            return True
        for p in r["paragraphs"]:
            if norm_title(p["title"]) in prior["titles"] or norm_text(p["paragraph_text"]) in prior["passages"]:
                return True
    return False


def split_dev_components(
    eligible_pairs: list[tuple[str, dict[bool, dict]]],
    target_each: int = 300,
    seed: int = SPLIT_SEED,
) -> tuple[list[str], list[str]]:
    """Assign whole title-connected components to dev_control and frozen_eval."""
    parent = list(range(len(eligible_pairs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    title_owner: dict[str, int] = {}
    for idx, (_, pair) in enumerate(eligible_pairs):
        titles = {
            norm_title(p["title"])
            for p in pair[True]["paragraphs"]
            if p["is_supporting"]
        }
        for t in titles:
            if t in title_owner:
                union(idx, title_owner[t])
            else:
                title_owner[t] = idx

    comps: dict[int, list[str]] = defaultdict(list)
    for idx, (qid, _) in enumerate(eligible_pairs):
        comps[find(idx)].append(qid)

    comp_list = list(comps.values())
    rng = random.Random(seed)
    rng.shuffle(comp_list)
    # Sort largest components first after random shuffle for tight packing to target_each
    comp_list.sort(key=len, reverse=True)

    def hop_vec(qids: list[str]) -> list[int]:
        c = Counter(q.split("__")[0][0] for q in qids)
        return [c["2"], c["3"], c["4"]]

    dev_ctrl: list[str] = []
    frozen_ev: list[str] = []
    dc_hops = [0, 0, 0]
    fe_hops = [0, 0, 0]
    for comp in comp_list:
        hv = hop_vec(comp)
        can_dc = len(dev_ctrl) + len(comp) <= target_each
        can_fe = len(frozen_ev) + len(comp) <= target_each
        if can_dc and can_fe:
            # Prefer whichever side currently has fewer pairs, breaking ties by 4hop/3hop balance
            dc_score = (len(dev_ctrl), dc_hops[2], dc_hops[1])
            fe_score = (len(frozen_ev), fe_hops[2], fe_hops[1])
            choose_dc = dc_score <= fe_score
        elif can_dc:
            choose_dc = True
        elif can_fe:
            choose_dc = False
        else:
            continue

        if choose_dc:
            dev_ctrl.extend(comp)
            for j in range(3):
                dc_hops[j] += hv[j]
        else:
            frozen_ev.extend(comp)
            for j in range(3):
                fe_hops[j] += hv[j]
        if len(dev_ctrl) == target_each and len(frozen_ev) == target_each:
            break

    if len(dev_ctrl) != target_each or len(frozen_ev) != target_each:
        raise RuntimeError(
            f"Could not pack exact {target_each}/{target_each} splits: "
            f"got {len(dev_ctrl)}/{len(frozen_ev)}"
        )
    rng.shuffle(dev_ctrl)
    rng.shuffle(frozen_ev)
    return dev_ctrl, frozen_ev


def summarize_records(records: list[dict]) -> dict:
    ans_rows = [r for r in records if r["answerable"]]
    unans_rows = [r for r in records if not r["answerable"]]
    lens = sorted(r["total_tokens"] for r in records)
    plens = sorted(r["prompt_tokens"] for r in records)
    pos_counts = Counter(
        i for r in ans_rows for i, p in enumerate(r["passages"]) if p["is_supporting"]
    )
    return {
        "pairs": len(records) // 2,
        "rows": len(records),
        "answerable_rows": len(ans_rows),
        "unanswerable_rows": len(unans_rows),
        "hop_buckets_pairs": dict(sorted(Counter(r["hop_bucket"] for r in ans_rows).items())),
        "supporting_count_answerable": dict(
            sorted(Counter(len(r["supporting_pids"]) for r in ans_rows).items())
        ),
        "supporting_count_unanswerable": dict(
            sorted(Counter(len(r["supporting_pids"]) for r in unans_rows).items())
        ),
        "total_tokens": {
            "min": lens[0],
            "p50": lens[len(lens) // 2],
            "p90": lens[int(0.9 * len(lens))],
            "max": lens[-1],
        },
        "prompt_tokens": {
            "min": plens[0],
            "p50": plens[len(plens) // 2],
            "p90": plens[int(0.9 * len(plens))],
            "max": plens[-1],
        },
        "supporting_slot_positions_answerable": dict(sorted(pos_counts.items())),
    }


def write_jsonl_records(path: Path, records: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/musique_raw"))
    parser.add_argument("--out-data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--out-eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--prior-exclusions", type=Path, default=None)
    parser.add_argument("--eval-size", type=int, default=300)
    args = parser.parse_args()

    for fname, expected_sha in RAW_SHA256.items():
        fpath = args.raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fpath}")
        actual = sha256_file(fpath)
        if actual != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: {actual} != {expected_sha}")

    tok, tmpl = load_tokenizer(TOKENIZER_CACHE)
    prior = load_prior_exclusions(args.prior_exclusions, Path("eval"))

    # Load train first to build supporting-evidence exclusion set for dev/eval disjointness
    train_raw_by_id: dict[str, dict[bool, dict]] = defaultdict(dict)
    train_supp_titles: set[str] = set()
    train_supp_paras: set[str] = set()
    train_questions: set[str] = set()
    with (args.raw_dir / "musique_full_v1.0_train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            train_raw_by_id[r["id"]][r["answerable"]] = r
            train_questions.add(norm_text(r["question"]))
            for p in r["paragraphs"]:
                if p["is_supporting"]:
                    train_supp_titles.add(norm_title(p["title"]))
                    train_supp_paras.add(norm_text(p["paragraph_text"]))

    dev_raw_by_id: dict[str, dict[bool, dict]] = defaultdict(dict)
    with (args.raw_dir / "musique_full_v1.0_dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            dev_raw_by_id[r["id"]][r["answerable"]] = r

    # Filter dev pairs: clean vs prior, disjoint from train supporting titles/paras/questions, <=1024 tokens
    dev_stats = Counter()
    dev_eligible_formatted: dict[str, tuple[dict, dict]] = {}
    dev_eligible_raw: list[tuple[str, dict[bool, dict]]] = []
    for qid in sorted(dev_raw_by_id):
        pair = dev_raw_by_id[qid]
        if set(pair.keys()) != {True, False}:
            dev_stats["incomplete_pair"] += 1
            continue
        if pair_overlaps_prior(pair, prior):
            dev_stats["excluded_prior_overlap"] += 1
            continue
        if (
            norm_text(pair[True]["question"]) in train_questions
            or norm_text(pair[False]["question"]) in train_questions
            or any(
                norm_title(p["title"]) in train_supp_titles
                or norm_text(p["paragraph_text"]) in train_supp_paras
                for r in pair.values()
                for p in r["paragraphs"]
                if p["is_supporting"]
            )
        ):
            dev_stats["excluded_train_overlap"] += 1
            continue
        ct = select_paragraphs(pair[True])
        cf = select_paragraphs(pair[False])
        if ct is None or cf is None:
            dev_stats["excluded_lt6_paras"] += 1
            continue
        ft = format_record(pair[True], ct, tok, tmpl)
        ff = format_record(pair[False], cf, tok, tmpl)
        if max(ft["total_tokens"], ff["total_tokens"]) > MAX_SEQ_TOKENS:
            dev_stats["excluded_gt1024_tokens"] += 1
            continue
        dev_stats["eligible"] += 1
        dev_eligible_formatted[qid] = (ft, ff)
        dev_eligible_raw.append((qid, pair))

    dev_ctrl_ids, frozen_eval_ids = split_dev_components(dev_eligible_raw, target_each=args.eval_size)
    dev_ctrl_records = [row for qid in dev_ctrl_ids for row in dev_eligible_formatted[qid]]
    frozen_eval_records = [row for qid in frozen_eval_ids for row in dev_eligible_formatted[qid]]

    # Build held-out title/passage sets from dev_control + frozen_eval to filter train cleanly
    eval_all_titles = {
        norm_title(p["title"])
        for row in dev_ctrl_records + frozen_eval_records
        for p in row["passages"]
    }
    eval_all_paras = {
        norm_text(p["text"])
        for row in dev_ctrl_records + frozen_eval_records
        for p in row["passages"]
    }
    eval_questions = {norm_text(row["question"]) for row in dev_ctrl_records + frozen_eval_records}

    train_stats = Counter()
    train_records: list[dict] = []
    for qid in sorted(train_raw_by_id):
        pair = train_raw_by_id[qid]
        if set(pair.keys()) != {True, False}:
            train_stats["incomplete_pair"] += 1
            continue
        if pair_overlaps_prior(pair, prior):
            train_stats["excluded_prior_overlap"] += 1
            continue
        if (
            norm_text(pair[True]["question"]) in eval_questions
            or norm_text(pair[False]["question"]) in eval_questions
            or any(
                norm_title(p["title"]) in eval_all_titles
                or norm_text(p["paragraph_text"]) in eval_all_paras
                for r in pair.values()
                for p in r["paragraphs"]
                if p["is_supporting"]
            )
        ):
            train_stats["excluded_eval_overlap"] += 1
            continue
        ct = select_paragraphs(pair[True])
        cf = select_paragraphs(pair[False])
        if ct is None or cf is None:
            train_stats["excluded_lt6_paras"] += 1
            continue
        ft = format_record(pair[True], ct, tok, tmpl)
        ff = format_record(pair[False], cf, tok, tmpl)
        if max(ft["total_tokens"], ff["total_tokens"]) > MAX_SEQ_TOKENS:
            train_stats["excluded_gt1024_tokens"] += 1
            continue
        train_stats["eligible"] += 1
        train_records.extend((ft, ff))

    # Cross-split overlap verification
    def extract_sets(recs: list[dict]) -> tuple[set[str], set[str], set[str], set[str]]:
        return (
            {r["pair_id"] for r in recs},
            {norm_text(r["question"]) for r in recs},
            {norm_title(p["title"]) for r in recs for p in r["passages"] if p["is_supporting"]},
            {norm_text(p["text"]) for r in recs for p in r["passages"] if p["is_supporting"]},
        )

    tr_s = extract_sets(train_records)
    dc_s = extract_sets(dev_ctrl_records)
    fe_s = extract_sets(frozen_eval_records)
    cross_overlaps = {
        "train_vs_dev_control": [len(tr_s[i] & dc_s[i]) for i in range(4)],
        "train_vs_frozen_eval": [len(tr_s[i] & fe_s[i]) for i in range(4)],
        "dev_control_vs_frozen_eval": [len(dc_s[i] & fe_s[i]) for i in range(4)],
    }
    if any(any(v > 0 for v in vals) for vals in cross_overlaps.values()):
        raise RuntimeError(f"Non-zero cross-split overlap detected: {cross_overlaps}")

    train_sha = write_jsonl_records(args.out_data_dir / "train.jsonl", train_records)
    dev_ctrl_sha = write_jsonl_records(args.out_data_dir / "dev_control.jsonl", dev_ctrl_records)
    frozen_eval_sha = write_jsonl_records(args.out_data_dir / "frozen_eval.jsonl", frozen_eval_records)

    # Create blinded 50-item noise audit packet (25 train + 25 dev_control; frozen_eval untouched)
    rng = random.Random(SPLIT_SEED + 1)
    tr_ans = [r for r in train_records if r["answerable"]]
    tr_unans = [r for r in train_records if not r["answerable"]]
    dc_ans = [r for r in dev_ctrl_records if r["answerable"]]
    dc_unans = [r for r in dev_ctrl_records if not r["answerable"]]
    audit_sample = (
        rng.sample(tr_ans, 13)
        + rng.sample(tr_unans, 12)
        + rng.sample(dc_ans, 12)
        + rng.sample(dc_unans, 13)
    )
    rng.shuffle(audit_sample)

    blind_packet = []
    private_key = []
    for idx, r in enumerate(audit_sample, start=1):
        blind_id = f"AUDIT-{idx:02d}"
        blind_packet.append(
            {
                "audit_id": blind_id,
                "question": r["question"],
                "passages": [
                    {"pid": p["pid"], "title": p["title"], "text": p["text"]}
                    for p in r["passages"]
                ],
            }
        )
        private_key.append(
            {
                "audit_id": blind_id,
                "source_split": "train" if r["pair_id"] in tr_s[0] else "dev_control",
                "item_id": r["item_id"],
                "pair_id": r["pair_id"],
                "hop_type": r["hop_type"],
                "answerable": r["answerable"],
                "answer": r["answer"],
                "answer_aliases": r["answer_aliases"],
                "supporting_pids": r["supporting_pids"],
            }
        )

    args.out_eval_dir.mkdir(parents=True, exist_ok=True)
    blind_path = args.out_eval_dir / "blind_audit_packet_50.json"
    blind_path.write_text(json.dumps(blind_packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Store private key under data/ (gitignored) until blind audit completes
    key_path = args.out_data_dir / "blind_audit_key_50.json"
    key_path.write_text(json.dumps(private_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "source_repo": "StonyBrookNLP/musique",
        "license": "CC BY 4.0",
        "raw_files": {
            fname: {
                "sha256": sha,
                "size_bytes": (args.raw_dir / fname).stat().st_size,
            }
            for fname, sha in RAW_SHA256.items()
        },
        "context_rule": {
            "description": (
                "Keep all supporting paragraphs plus deterministically sampled non-supporting "
                f"distractors up to k_total={K_TOTAL_PARAGRAPHS} paragraphs per item, shuffled "
                "uniformly across slots [11]..[16], keeping only contrast pairs where both halves "
                f"fit <= {MAX_SEQ_TOKENS} tokens under {PINNED_MODEL}@{PINNED_REVISION}."
            ),
            "k_total_paragraphs": K_TOTAL_PARAGRAPHS,
            "max_seq_tokens": MAX_SEQ_TOKENS,
            "tokenizer_model": PINNED_MODEL,
            "tokenizer_revision": PINNED_REVISION,
            "prompt_header": PROMPT_HEADER,
            "fewshot_example": FEWSHOT_EXAMPLE,
        },
        "split_seed": SPLIT_SEED,
        "prior_exclusion_counts": {k: len(v) for k, v in prior.items()},
        "dev_filtering_counts": dict(dev_stats),
        "train_filtering_counts": dict(train_stats),
        "cross_split_overlaps_id_q_supptitle_supppara": cross_overlaps,
        "splits": {
            "train": {
                "path": str(args.out_data_dir / "train.jsonl"),
                "sha256": train_sha,
                **summarize_records(train_records),
            },
            "dev_control": {
                "path": str(args.out_data_dir / "dev_control.jsonl"),
                "sha256": dev_ctrl_sha,
                **summarize_records(dev_ctrl_records),
            },
            "frozen_eval": {
                "path": str(args.out_data_dir / "frozen_eval.jsonl"),
                "sha256": frozen_eval_sha,
                "pair_ids_sha256": hashlib.sha256(
                    "\n".join(frozen_eval_ids).encode()
                ).hexdigest(),
                **summarize_records(frozen_eval_records),
            },
        },
        "blind_audit_packet_sha256": sha256_file(blind_path),
    }
    manifest_path = args.out_eval_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
