#!/usr/bin/env python3
"""Report paired bootstrap CIs and seed variability from locked predictions."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_step2_colab import best_em_f1, citation_f1, sha256_file, verify_inputs
from scripts.eval_step5_final import load_frozen_eval_2

ROOT = Path("eval/musique_contrast")
DATA = Path("data/musique_contrast")
OUT = ROOT / "seed_variance"
METRICS = ("pairAcc", "citeF1", "falseAbs", "H1+ corrAbs", "H1+ AUROC")
SEEDS = (20261208, 20261209, 20261210)
SPLITS = ("dev_control", "frozen_eval", "frozen_eval_2")


def read_predictions(path, rows):
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    preds = {r["item_id"]: r for r in records}
    if len(records) != len(preds) or set(preds) != {r["item_id"] for r in rows}:
        raise ValueError(f"Incomplete or duplicate predictions: {path}")
    return preds


def score(pairs, preds, weights, h1):
    per_pair = []
    ans_scores, unans_scores = [], []
    for t, f in pairs:
        tp, fp = preds[t["item_id"]], preds[f["item_id"]]
        em, _ = best_em_f1(tp["pred_answer"], [t["answer"]] + t["answer_aliases"])
        exact_cites = set(tp["pred_cites"]) == set(t["supporting_pids"])
        pair_acc = not tp["pred_abstained"] and em == 1 and exact_cites and fp["pred_abstained"]
        cite_f1 = 0 if tp["pred_abstained"] else citation_f1(set(tp["pred_cites"]), set(t["supporting_pids"]))
        per_pair.append([pair_acc, cite_f1, tp["pred_abstained"], fp["pred_abstained"]])
        ans_scores.append(tp["p_abstain_with_evidence"])
        unans_scores.append(fp["p_abstain_with_evidence"])
    per_pair = np.array(per_pair, dtype=float)
    n = weights.sum(axis=1)
    h1_weights = weights[:, h1]
    n_h1 = h1_weights.sum(axis=1)
    if not n_h1.all():
        raise ValueError("A bootstrap draw has no H1+ pairs")
    first = weights @ per_pair[:, :3] / n[:, None]
    corr_abs = h1_weights @ per_pair[h1, 3] / n_h1
    neg = np.array(ans_scores)[None, :]
    pos = np.array(unans_scores)[h1, None]
    wins = (pos > neg).astype(float) + 0.5 * (pos == neg)
    auc = ((h1_weights @ wins) * weights).sum(axis=1) / (n_h1 * n)
    return np.column_stack([first, corr_abs, auc])


def paths(split):
    if split == "frozen_eval_2":
        base = ROOT / "step5_l4_bf16/preds_base_1.5b_frozen_eval_2.jsonl"
        original = ROOT / "step5_l4_bf16/preds_arm_a_sft_frozen_eval_2.jsonl"
    else:
        base = ROOT / f"step2_l4_bf16/preds_1.5b_{split}.jsonl"
        original = ROOT / f"step3_l4_bf16/sft/preds_sft_{split}.jsonl"
    return {"base": base, str(SEEDS[0]): original, **{
        str(seed): OUT / f"seed_{seed}/sft/preds_sft_{split}.jsonl" for seed in SEEDS[1:]
    }}


def analyze(split):
    rows, ent = load_frozen_eval_2(DATA, ROOT) if split == "frozen_eval_2" else verify_inputs(DATA, ROOT, split)
    files = paths(split)
    predictions = {key: read_predictions(path, rows) for key, path in files.items()}
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[row["pair_id"]][row["answerable"]] = row
    result = {"prediction_sha256": {key: sha256_file(path) for key, path in files.items()}}
    for view in ("primary", "official"):
        pairs = [(p[True], p[False]) for _, p in sorted(by_pair.items()) if view == "official" or ent[view][p[True]["item_id"]]]
        n = len(pairs)
        h1 = np.array([predictions["base"][f["item_id"]]["stratum"] == "H1+" for _, f in pairs])
        for preds in predictions.values():
            if any(preds[f["item_id"]]["stratum"] != predictions["base"][f["item_id"]]["stratum"] for _, f in pairs):
                raise ValueError("Stratum mismatch")
        rng = np.random.default_rng(SEEDS[0])
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=2000)])
        scores = {key: score(pairs, preds, weights, h1) for key, preds in predictions.items()}
        res = {"n_pairs": n, "n_h1": int(h1.sum()), "base": dict(zip(METRICS, scores["base"][0].tolist()))}
        for key in map(str, SEEDS):
            diffs = scores[key] - scores["base"]
            res[key] = {m: {"value": float(scores[key][0, i]), "delta": float(diffs[0, i]), "ci95": np.percentile(diffs[1:, i], [2.5, 97.5]).tolist()} for i, m in enumerate(METRICS)}
        # Original headline predictions are historical and have split-specific checkpoint provenance.
        # Aggregate both new independent runs, and also show the historical-inclusive sensitivity analysis.
        for label, group in [("new_seeds", SEEDS[1:]), ("including_historical", SEEDS)]:
            stack = np.stack([scores[str(seed)] for seed in group])
            means = stack.mean(axis=0)
            diff = means - scores["base"]
            res[label] = {m: {"mean": float(means[0, i]), "sd": float(stack[:, 0, i].std(ddof=1)), "delta": float(diff[0, i]), "ci95": np.percentile(diff[1:, i], [2.5, 97.5]).tolist()} for i, m in enumerate(METRICS)}
        result[view] = res
    return result


def main():
    result = {split: analyze(split) for split in SPLITS}
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Seed variance", "", "All cells show the metric followed by the paired delta versus the saved base and its 95% CI. Aggregate cells show mean ± sample SD. The paired bootstrap resamples the same 2,000 pair draws for every model and computes the CI conditional on the included checkpoints. H1+ AUROC compares first-token abstention probabilities for all answerable halves against H1+ unanswerable halves.", "", "The historical seed 20261208 uses original Step 3 predictions on dev_control, the regenerated Step 3 predictions on frozen_eval (the saved prediction hash differs from the original report), and the previously published Step 5 headline predictions on frozen_eval_2. The historical workflow regenerated checkpoints. The two new seeds are the independently tracked runs. The historical-inclusive aggregate is a sensitivity analysis because checkpoint identity across historical splits is unverified.", ""]
    lines += ["| Seed | Training outcome | Optimizer steps | Hub revision |", "|---|---|---:|---|"]
    for seed in SEEDS[1:]:
        arm = OUT / f"seed_{seed}/sft"
        train = json.loads((arm / "train_summary.json").read_text())
        hub = json.loads((arm / "hub_sync.json").read_text())
        lines.append(f"| {seed} | {train['status']} | {train['optimizer_steps']} | `{hub['revision']}` |")
    lines += ["", "Both new seeds ran on L4 BF16 with torch 2.8.0+cu129, transformers 4.49.0 and PEFT 0.14.0. Seed 20261209 triggered the locked collapse alarm at step 300 (answerable abstention 0.5833). It remains in the mean and SD. The Hub reproduction of historical seed 20261208 continued after exceeding the same threshold at step 100 (0.5167) and is excluded from the locked-policy aggregate.", ""]
    for split in SPLITS:
        for view in ("primary", "official"):
            r = result[split][view]
            lines += [f"## {split} · {view} ({r['n_pairs']} pairs, {r['n_h1']} H1+)", "", "| Run | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS), "| Base | " + " | ".join(f"{r['base'][m]:.4f}" for m in METRICS) + " |"]
            for key in [*map(str, SEEDS), "new_seeds", "including_historical"]:
                cells = []
                for m in METRICS:
                    d = r[key][m]
                    value = f"{d['value']:.4f}" if "value" in d else f"{d['mean']:.4f} ± {d['sd']:.4f}"
                    lo, hi = d['ci95']
                    cells.append(f"{value}; {d['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                label = {str(SEEDS[0]): "20261208 (historical)", "new_seeds": "Mean ± SD (new seeds)", "including_historical": "Mean ± SD (including historical)"}.get(key, key)
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
            lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    main()
