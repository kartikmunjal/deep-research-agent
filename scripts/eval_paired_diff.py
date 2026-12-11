#!/usr/bin/env python3
"""Compute paired bootstrap 95% CIs across all 4 label views for two prediction files."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_step2_colab import best_em_f1, citation_f1


def compute_paired_diffs(
    arm_preds_path: Path,
    comp_preds_path: Path,
    split_path: Path,
    ent_path: Path,
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict:
    rows = [json.loads(l) for l in split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    arm_p = {r["item_id"]: r for r in map(json.loads, arm_preds_path.read_text(encoding="utf-8").splitlines()) if r}
    comp_p = {r["item_id"]: r for r in map(json.loads, comp_preds_path.read_text(encoding="utf-8").splitlines()) if r}

    ent_recs = [json.loads(l) for l in ent_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ent_maps = {
        "primary": {r.get("item_id", r.get("id")): bool(r["entailed"]) for r in ent_recs},
        "haiku_only": {r.get("item_id", r.get("id")): bool(r.get("haiku_entailed", r.get("haiku", r["entailed"]))) for r in ent_recs},
        "sonnet_only": {r.get("item_id", r.get("id")): bool(r.get("sonnet_entailed", r.get("sonnet", r["entailed"]))) for r in ent_recs},
        "official": {r["item_id"]: True for r in rows if r["answerable"]},
    }

    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["answerable"]] = r

    rng = np.random.default_rng(seed)

    def boot_ci(diff: np.ndarray) -> dict:
        n = len(diff)
        if n == 0:
            return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
        means = [float(diff[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        return {"n": n, "diff": round(float(diff.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}

    def pair_arrays(preds: dict[str, dict], pair_list: list) -> dict[str, np.ndarray]:
        p_acc, c_f1, f_abs, h1_abs = [], [], [], []
        for _, t_row, f_row in pair_list:
            tp, fp = preds[t_row["item_id"]], preds[f_row["item_id"]]
            golds = [t_row["answer"]] + t_row["answer_aliases"]
            em, _ = (0.0, 0.0) if tp["pred_abstained"] else best_em_f1(tp["pred_answer"], golds)
            cf1 = 0.0 if tp["pred_abstained"] else citation_f1(set(tp["pred_cites"]), set(t_row["supporting_pids"]))
            sg = int(not tp["pred_abstained"] and em == 1.0 and set(tp["pred_cites"]) == set(t_row["supporting_pids"]))
            p_acc.append(int(sg == 1 and fp["pred_abstained"]))
            c_f1.append(cf1)
            f_abs.append(int(tp["pred_abstained"]))
            if fp["stratum"] == "H1+":
                h1_abs.append(int(fp["pred_abstained"]))
        return {
            "pairAcc": np.array(p_acc, dtype=float),
            "citeF1": np.array(c_f1, dtype=float),
            "falseAbs": np.array(f_abs, dtype=float),
            "h1_plus_corrAbs": np.array(h1_abs, dtype=float),
        }

    out = {}
    for view in ("primary", "haiku_only", "sonnet_only", "official"):
        pair_list = [
            (pid, pair[True], pair[False])
            for pid, pair in sorted(by_pair.items())
            if set(pair.keys()) == {True, False}
            and (view == "official" or ent_maps[view].get(pair[True]["item_id"], False))
        ]
        a = pair_arrays(arm_p, pair_list)
        b = pair_arrays(comp_p, pair_list)
        out[view] = {
            "n_pairs": len(pair_list),
            "pairAcc_diff": boot_ci(a["pairAcc"] - b["pairAcc"]),
            "citeF1_diff": boot_ci(a["citeF1"] - b["citeF1"]),
            "falseAbs_diff": boot_ci(a["falseAbs"] - b["falseAbs"]),
            "h1_plus_corrAbs_diff": boot_ci(a["h1_plus_corrAbs"] - b["h1_plus_corrAbs"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-preds", type=Path, required=True)
    parser.add_argument("--comp-preds", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--ent-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = compute_paired_diffs(args.arm_preds, args.comp_preds, args.split_path, args.ent_path)
    text = json.dumps(res, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
