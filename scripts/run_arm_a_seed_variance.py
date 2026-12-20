#!/usr/bin/env python3
"""Train and score the two registered arm (a) seeds, preserving every outcome."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import HfApi

SEEDS = (20261209, 20261210)
REPO = "KartikMunjal19/deep-research-musique-sft-arm-a"
ROOT = Path("eval/musique_contrast")
OUT = ROOT / "seed_variance"


def main() -> None:
    api = HfApi()
    if not api.repo_info(REPO).private:
        raise RuntimeError("Expected a private adapter repository")
    for seed in SEEDS:
        run = OUT / f"seed_{seed}"
        arm = run / "sft"
        if not (arm / "train_summary.json").exists():
            subprocess.run([
                sys.executable, "-u", "scripts/train_step3_colab.py",
                "--arm", "sft", "--seed", str(seed), "--dtype", "bf16",
                "--step2-dir", str(ROOT / "step2_l4_bf16"),
                "--out-dir", str(run), "--force-score-frozen-eval",
            ], check=True)
        if not (arm / "hub_sync.json").exists():
            info = api.upload_folder(
                repo_id=REPO, folder_path=arm / "adapter",
                path_in_repo=f"seed_{seed}", commit_message=f"Sync arm (a) SFT seed {seed}",
            )
            (arm / "hub_sync.json").write_text(json.dumps({
                "repo": REPO, "path": f"seed_{seed}", "revision": info.oid,
            }, indent=2) + "\n")
        # The trained checkpoint is already durable before scoring the second holdout.
        subprocess.run([
            sys.executable, "-u", "scripts/eval_step5_final.py",
            "--arm-name", "sft", "--adapter", str(arm / "adapter"),
            "--split", "frozen_eval_2", "--out-dir", str(arm), "--dtype", "bf16",
        ], check=True)


if __name__ == "__main__":
    main()
