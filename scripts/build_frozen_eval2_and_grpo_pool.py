#!/usr/bin/env python3
"""Build frozen_eval_2 (Step 0b) and judge-filtered GRPO prompt pool (Step 0c)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_musique_contrast as bmc
import run_entailment_judge as rej
import run_shortcut_probe as rsp


PRIOR_SPEND_BASE = 5.5417  # Logged spend from entailment_lock.json (600 eval + 50 validation)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frozen_eval_2(out_path: Path, target_pairs: int = 200, min_pairs: int = 120) -> Path:
    if out_path.exists():
        print(f"Using existing {out_path}")
        return out_path

    used_pair_ids: set[str] = set()
    used_supp_titles: set[str] = set()
    for sp in ("dev_control", "frozen_eval", "train"):
        for line in Path(f"data/musique_contrast/{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            used_pair_ids.add(r["pair_id"])
            supp_set = set(r.get("supporting_pids", []))
            for p in r["passages"]:
                if p["pid"] in supp_set:
                    used_supp_titles.add(bmc.norm_title(p["title"]))

    prior_path = Path("eval/musique_contrast/prior_overlap_index.json")
    prior = bmc.load_prior_exclusions(prior_path if prior_path.exists() else None, Path("eval"))

    raw_dev = [
        json.loads(l)
        for l in Path("data/musique_raw/musique_full_v1.0_dev.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_qid: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in raw_dev:
        by_qid[r["id"]][bool(r["answerable"])] = r

    tok, tmpl = bmc.load_tokenizer(bmc.TOKENIZER_CACHE)

    eligible: list[tuple[str, dict[bool, dict], dict, dict]] = []
    for qid, pair in sorted(by_qid.items()):
        if True not in pair or False not in pair:
            continue
        if qid in used_pair_ids or bmc.pair_overlaps_prior(pair, prior):
            continue
        supp_titles = {bmc.norm_title(p["title"]) for p in pair[True]["paragraphs"] if p["is_supporting"]}
        if supp_titles & used_supp_titles:
            continue
        ch_t = bmc.select_paragraphs(pair[True])
        ch_f = bmc.select_paragraphs(pair[False])
        if ch_t is None or ch_f is None:
            continue
        rec_t = bmc.format_record(pair[True], ch_t, tok, tmpl)
        rec_f = bmc.format_record(pair[False], ch_f, tok, tmpl)
        if rec_t["prompt_tokens"] > bmc.MAX_SEQ_TOKENS or rec_f["prompt_tokens"] > bmc.MAX_SEQ_TOKENS:
            continue
        eligible.append((qid, pair, rec_t, rec_f))

    # Group eligible pairs into supporting-title connected components
    parent = list(range(len(eligible)))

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
    for idx, (_, pair, _, _) in enumerate(eligible):
        titles = {bmc.norm_title(p["title"]) for p in pair[True]["paragraphs"] if p["is_supporting"]}
        for t in titles:
            if t in title_owner:
                union(idx, title_owner[t])
            else:
                title_owner[t] = idx

    comps: dict[int, list[tuple[str, dict, dict]]] = defaultdict(list)
    for idx, (qid, _, rec_t, rec_f) in enumerate(eligible):
        comps[find(idx)].append((qid, rec_t, rec_f))

    comp_list = list(comps.values())
    rng = random.Random(bmc.SPLIT_SEED + 2)
    rng.shuffle(comp_list)
    comp_list.sort(key=len, reverse=True)

    selected: list[tuple[str, dict, dict]] = []
    for comp in comp_list:
        if len(selected) + len(comp) <= target_pairs:
            selected.extend(comp)
        if len(selected) >= target_pairs:
            break

    if len(selected) < min_pairs:
        raise RuntimeError(f"Only {len(selected)} pairs selected for frozen_eval_2 (< {min_pairs})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for _, rec_t, rec_f in selected:
            rec_t = dict(rec_t)
            rec_f = dict(rec_f)
            rec_t["split"] = "frozen_eval_2"
            rec_f["split"] = "frozen_eval_2"
            f.write(json.dumps(rec_t, ensure_ascii=False) + "\n")
            f.write(json.dumps(rec_f, ensure_ascii=False) + "\n")

    print(f"Built {out_path}: {len(selected)} pairs ({len(selected)*2} rows), sha256={sha256_file(out_path)}")
    return out_path


def build_grpo_sample(out_path: Path, n_pairs: int = 2000, seed: int = 20261210) -> Path:
    if out_path.exists():
        print(f"Using existing {out_path}")
        return out_path
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for line in Path("data/musique_contrast/train.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_pair[r["pair_id"]].append(r)

    pair_ids = sorted(pid for pid, rows in by_pair.items() if len(rows) == 2)
    rng = random.Random(seed)
    sampled = rng.sample(pair_ids, min(n_pairs, len(pair_ids)))
    with out_path.open("w", encoding="utf-8") as f:
        for pid in sampled:
            for r in sorted(by_pair[pid], key=lambda x: not x["answerable"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Built {out_path}: {len(sampled)} pairs, sha256={sha256_file(out_path)}")
    return out_path


def compute_strata(rows: list[dict], keep_pids: set[str] | None = None) -> dict:
    ans_h0 = ans_h1 = unans_h0 = unans_h1 = 0
    hops = Counter()
    for r in rows:
        if keep_pids is not None and r["pair_id"] not in keep_pids:
            continue
        hits = rsp.compute_features(r)[-1]
        if r["answerable"]:
            hops[r["hop_bucket"]] += 1
            if hits == 0:
                ans_h0 += 1
            else:
                ans_h1 += 1
        else:
            if hits == 0:
                unans_h0 += 1
            else:
                unans_h1 += 1
    return {
        "n_pairs": unans_h0 + unans_h1,
        "answerable": {"H0": ans_h0, "H1+": ans_h1},
        "unanswerable": {"H0": unans_h0, "H1+": unans_h1},
        "by_hop": {k: v for k, v in sorted(hops.items())},
    }


def judge_two_on_split(
    client: Anthropic,
    sonnet_model: str,
    split_path: Path,
    haiku_log: Path,
    sonnet_log: Path,
    merged_log: Path,
    cost_cap: float,
    prior_spend: float,
) -> tuple[dict[str, dict], float]:
    rows = [json.loads(l) for l in split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_rows = [r for r in rows if r["answerable"]]
    items = [
        {
            "id": r["item_id"],
            "item_id": r["item_id"],
            "pair_id": r["pair_id"],
            "question": r["question"],
            "passages": r["passages"],
            "gold_answer": r["answer"],
        }
        for r in ans_rows
    ]
    h_res, spent = rej.judge_items(client, rej.DEFAULT_MODEL, items, haiku_log, cost_cap, prior_spend)
    s_res, spent = rej.judge_items(client, sonnet_model, items, sonnet_log, cost_cap, spent)

    merged: dict[str, dict] = {}
    with merged_log.open("w", encoding="utf-8") as f:
        for r in ans_rows:
            iid = r["item_id"]
            if iid not in h_res or iid not in s_res:
                continue
            he = bool(h_res[iid]["entailed"])
            se = bool(s_res[iid]["entailed"])
            rec = {
                "item_id": iid,
                "pair_id": r["pair_id"],
                "haiku_entailed": he,
                "sonnet_entailed": se,
                "entailed": he and se,
            }
            merged[iid] = rec
            f.write(json.dumps(rec) + "\n")
    return merged, spent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-fe2", type=int, default=200)
    parser.add_argument("--grpo-sample", type=int, default=2000)
    parser.add_argument("--cost-cap", type=float, default=25.0)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    fe2_path = build_frozen_eval_2(Path("data/musique_contrast/frozen_eval_2.jsonl"), args.target_fe2)
    grpo_sample_path = build_grpo_sample(Path("data/musique_contrast/grpo_train_sample_2000.jsonl"), args.grpo_sample)

    if args.skip_judge:
        return

    load_dotenv(".env")
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    client = Anthropic(api_key=api_key)
    sonnet_model = rej.resolve_sonnet_model(client, "auto")
    print(f"Resolved Sonnet model: {sonnet_model}")

    out_dir = Path("eval/musique_contrast")
    fe2_h = out_dir / "frozen_eval_2_entailment_haiku.jsonl"
    fe2_s = out_dir / "frozen_eval_2_entailment_sonnet.jsonl"
    fe2_m = out_dir / "frozen_eval_2_entailment.jsonl"
    grpo_h = out_dir / "grpo_pool_entailment_haiku.jsonl"
    grpo_s = out_dir / "grpo_pool_entailment_sonnet.jsonl"
    grpo_m = out_dir / "grpo_pool_entailment.jsonl"

    prior_spend = PRIOR_SPEND_BASE + rej.total_spend_from_logs([fe2_h, fe2_s, grpo_h, grpo_s])
    print(f"Prior cumulative Anthropic spend: ${prior_spend:.4f} / cap ${args.cost_cap:.2f}")

    # Step 0b: Judge frozen_eval_2
    fe2_merged, spent = judge_two_on_split(
        client, sonnet_model, fe2_path, fe2_h, fe2_s, fe2_m, args.cost_cap, prior_spend
    )
    fe2_rows = [json.loads(l) for l in fe2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fe2_keep_pids = {rec["pair_id"] for rec in fe2_merged.values() if rec["entailed"]}
    fe2_h_bools = [rec["haiku_entailed"] for rec in fe2_merged.values()]
    fe2_s_bools = [rec["sonnet_entailed"] for rec in fe2_merged.values()]
    fe2_lock = {
        "split": "frozen_eval_2",
        "sha256": sha256_file(fe2_path),
        "haiku_model": rej.DEFAULT_MODEL,
        "sonnet_model": sonnet_model,
        "prompt_revision": rej.PROMPT_REVISION,
        "prompt_sha256": rej.PROMPT_SHA256,
        "answerable_judged": len(fe2_merged),
        "primary_intersection_entailed": len(fe2_keep_pids),
        "haiku_entailed": sum(fe2_h_bools),
        "sonnet_entailed": sum(fe2_s_bools),
        "cohens_kappa": round(rej.cohens_kappa(fe2_h_bools, fe2_s_bools), 4),
        "strata_official": compute_strata(fe2_rows),
        "strata_primary": compute_strata(fe2_rows, fe2_keep_pids),
        "entailment_sha256": sha256_file(fe2_m),
        "cumulative_spend_usd": round(spent, 4),
    }
    (out_dir / "frozen_eval_2_lock.json").write_text(json.dumps(fe2_lock, indent=2) + "\n", encoding="utf-8")
    print("frozen_eval_2 lock:", json.dumps(fe2_lock, indent=2))

    # Step 0c: Judge GRPO prompt pool
    grpo_merged, spent = judge_two_on_split(
        client, sonnet_model, grpo_sample_path, grpo_h, grpo_s, grpo_m, args.cost_cap, spent
    )
    grpo_keep_pids = {rec["pair_id"] for rec in grpo_merged.values() if rec["entailed"]}
    grpo_rows = [json.loads(l) for l in grpo_sample_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    grpo_pool_path = Path("data/musique_contrast/grpo_prompt_pool.jsonl")
    with grpo_pool_path.open("w", encoding="utf-8") as f:
        for r in grpo_rows:
            if r["pair_id"] in grpo_keep_pids:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    grpo_summary = {
        "sampled_pairs": len({r["pair_id"] for r in grpo_rows}),
        "judged_pairs": len(grpo_merged),
        "kept_pairs": len(grpo_keep_pids),
        "dropped_pairs": len(grpo_merged) - len(grpo_keep_pids),
        "grpo_prompt_pool_sha256": sha256_file(grpo_pool_path),
        "cumulative_spend_usd": round(spent, 4),
        "cost_cap_usd": args.cost_cap,
    }
    (out_dir / "grpo_pool_summary.json").write_text(json.dumps(grpo_summary, indent=2) + "\n", encoding="utf-8")
    print("GRPO pool summary:", json.dumps(grpo_summary, indent=2))


if __name__ == "__main__":
    main()
