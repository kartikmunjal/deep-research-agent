#!/usr/bin/env python3
"""Reproduce MuSiQue contrast splits (if raw data present) and regenerate headline tables from saved artifacts (CPU only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_paired_diff import compute_paired_diffs
from scripts.eval_step2_colab import evaluate_predictions, sha256_file
from scripts.eval_step5_final import load_frozen_eval_2


def verify_or_rebuild_splits(rebuild: bool, data_dir: Path, eval_dir: Path) -> None:
    manifest = json.loads((eval_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    fe2_lock = json.loads((eval_dir / "frozen_eval_2_lock.json").read_text(encoding="utf-8"))

    if rebuild:
        raw_dev = Path("data/musique_raw/musique_full_v1.0_dev.jsonl")
        raw_train = Path("data/musique_raw/musique_full_v1.0_train.jsonl")
        if not (raw_dev.exists() and raw_train.exists()):
            raise FileNotFoundError("Raw MuSiQue files missing under data/musique_raw/ for --rebuild-splits")
        subprocess.run([sys.executable, "scripts/build_musique_contrast.py"], check=True)
        subprocess.run([sys.executable, "scripts/build_frozen_eval2_and_grpo_pool.py", "--skip-judge"], check=True)

    checks = [
        (data_dir / "dev_control.jsonl", manifest["splits"]["dev_control"]["sha256"]),
        (data_dir / "frozen_eval.jsonl", manifest["splits"]["frozen_eval"]["sha256"]),
        (data_dir / "frozen_eval_2.jsonl", fe2_lock["sha256"]),
    ]
    for path, expected in checks:
        if path.exists():
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
            print(f"[OK] {path} sha256={actual[:12]}...")
        else:
            print(f"[SKIP] {path} not present locally (gitignored raw/derived data); verifying saved reports.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-splits", action="store_true", help="Rebuild splits from data/musique_raw/ if present")
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    args = parser.parse_args()

    verify_or_rebuild_splits(args.rebuild_splits, args.data_dir, args.eval_dir)

    # Regenerate Step 4 reward table if dev_control & predictions exist locally
    dev_path = args.data_dir / "dev_control.jsonl"
    if dev_path.exists():
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/eval_step4_reward.py",
                    "--base-preds", str(args.eval_dir / "step2_l4_bf16/preds_1.5b_dev_control.jsonl"),
                    "--sft-preds", str(args.eval_dir / "step3_l4_bf16/sft/preds_sft_dev_control.jsonl"),
                    "--fallback-preds", str(args.eval_dir / "step3_l4_bf16/sft_fallback/preds_sft_fallback_dev_control.jsonl"),
                    "--out", tmp.name,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            reward_tbl = json.loads(Path(tmp.name).read_text(encoding="utf-8"))
        stored_tbl = json.loads((args.eval_dir / "step4_reward_table.json").read_text(encoding="utf-8"))
        assert reward_tbl["policies_dev_control_primary"] == stored_tbl["policies_dev_control_primary"], "Step 4 reward mismatch!"
        print("[OK] Step 4 reward table reproduced identically from saved dev_control predictions.")

    # Regenerate headline frozen_eval_2 & frozen_eval summary tables from saved reports/predictions
    fe2_path = args.data_dir / "frozen_eval_2.jsonl"
    if fe2_path.exists():
        fe2_rows, fe2_ent = load_frozen_eval_2(args.data_dir, args.eval_dir)
        for arm in ("base_1.5b", "arm_a_sft", "grpo"):
            preds = {
                r["item_id"]: r
                for r in map(json.loads, (args.eval_dir / f"step5_l4_bf16/preds_{arm}_frozen_eval_2.jsonl").read_text().splitlines())
                if r
            }
            stored = json.loads((args.eval_dir / f"step5_l4_bf16/step5_report_{arm}_frozen_eval_2.json").read_text())
            for view in ("primary", "haiku_only", "sonnet_only", "official"):
                recomp = evaluate_predictions(fe2_rows, preds, fe2_ent, subset_mode=view)
                assert recomp["overall"] == stored["results"][view]["overall"], f"Mismatch in {arm}/{view}"
        diff_arm_a = compute_paired_diffs(
            args.eval_dir / "step5_l4_bf16/preds_arm_a_sft_frozen_eval_2.jsonl",
            args.eval_dir / "step5_l4_bf16/preds_base_1.5b_frozen_eval_2.jsonl",
            fe2_path,
            args.eval_dir / "frozen_eval_2_entailment.jsonl",
        )
        stored_diff = json.loads((args.eval_dir / "step5_l4_bf16/paired_ci_arm_a_vs_base_frozen_eval_2.json").read_text())
        assert diff_arm_a == stored_diff, "Paired CI mismatch for arm_a vs base on frozen_eval_2"
        print("[OK] frozen_eval_2 metrics and paired CIs reproduced identically from saved predictions.")

    # Print headline table from stored JSON reports (works even in a fresh clone without data/)
    print("\n=== Headline Summary (frozen_eval_2, stored verified artifacts) ===")
    for arm in ("base_1.5b", "arm_a_sft", "grpo"):
        rep = json.loads((args.eval_dir / f"step5_l4_bf16/step5_report_{arm}_frozen_eval_2.json").read_text())
        for view in ("primary", "official"):
            o = rep["results"][view]["overall"]
            print(
                f"{arm:10s} | {view:8s} (N={o['n_pairs']:3d}) | "
                f"pairAcc={o['pair_level_accuracy']:.4f} | citeF1={o['citation_f1']:.4f} | "
                f"falseAbs={o['false_abstention_rate']:.4f} | H1+_corrAbs={o['H1_plus_unans']['correct_abstention_rate']:.4f}"
            )


if __name__ == "__main__":
    main()
