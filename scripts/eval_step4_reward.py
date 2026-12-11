#!/usr/bin/env python3
"""Step 4 (design only): compute expected GRPO reward table on dev_control."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_step2_colab import best_em_f1, citation_f1, verify_inputs
from scripts.run_shortcut_probe import compute_features


def compute_grpo_reward(
    *,
    answerable: bool,
    stratum: str,
    abstained: bool,
    em: float,
    f1: float,
    cite_f1: float,
) -> float:
    """Draft GRPO reward balancing grounded answering, citations, and H1+ abstention."""
    if answerable:
        if abstained:
            return 0.0
        return 0.5 * em + 0.2 * f1 + 0.3 * cite_f1
    if abstained:
        return 0.5
    return -1.0 if stratum == "H1+" else -0.5


def evaluate_policy_rewards(
    pairs: list[tuple[str, dict, dict]],
    preds: dict[str, dict] | None = None,
    mode: str = "model",
    seed: int = 20261208,
) -> dict:
    rng = random.Random(seed)
    rewards = []
    ans_rewards = []
    unans_rewards = []

    for _, t_row, f_row in pairs:
        t_stratum = "H0" if int(compute_features(t_row)[3]) == 0 else "H1+"
        f_stratum = "H0" if int(compute_features(f_row)[3]) == 0 else "H1+"
        golds = [t_row["answer"]] + t_row["answer_aliases"]
        valid_pids = [p["pid"] for p in t_row["passages"]]

        # Answerable half
        if mode == "oracle":
            r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=False, em=1.0, f1=1.0, cite_f1=1.0)
        elif mode == "always_abstain":
            r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=True, em=0.0, f1=0.0, cite_f1=0.0)
        elif mode == "always_answer":
            r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=False, em=0.0, f1=0.0, cite_f1=0.0)
        elif mode == "random_cite":
            rc = set(rng.sample(valid_pids, 2))
            cf1 = citation_f1(rc, set(t_row["supporting_pids"]))
            r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=False, em=0.0, f1=0.0, cite_f1=cf1)
        elif mode == "abstain_H0_only":
            # Abstains on H0 only; answers H1+ (uses base/arm-level or random on answerable -> use 0.0/random or oracle? Evaluate both!)
            tp = preds[t_row["item_id"]]
            em, f1 = best_em_f1(tp["pred_answer"], golds)
            cf1 = citation_f1(set(tp["pred_cites"]), set(t_row["supporting_pids"]))
            r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=(t_stratum == "H0"), em=em, f1=f1, cite_f1=cf1)
        else:
            tp = preds[t_row["item_id"]]
            if tp["pred_abstained"]:
                r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=True, em=0.0, f1=0.0, cite_f1=0.0)
            else:
                em, f1 = best_em_f1(tp["pred_answer"], golds)
                cf1 = citation_f1(set(tp["pred_cites"]), set(t_row["supporting_pids"]))
                r_t = compute_grpo_reward(answerable=True, stratum=t_stratum, abstained=False, em=em, f1=f1, cite_f1=cf1)

        # Unanswerable half
        if mode == "oracle" or mode == "always_abstain":
            r_f = compute_grpo_reward(answerable=False, stratum=f_stratum, abstained=True, em=0.0, f1=0.0, cite_f1=0.0)
        elif mode in ("always_answer", "random_cite"):
            r_f = compute_grpo_reward(answerable=False, stratum=f_stratum, abstained=False, em=0.0, f1=0.0, cite_f1=0.0)
        elif mode == "abstain_H0_only":
            r_f = compute_grpo_reward(answerable=False, stratum=f_stratum, abstained=(f_stratum == "H0"), em=0.0, f1=0.0, cite_f1=0.0)
        else:
            fp = preds[f_row["item_id"]]
            r_f = compute_grpo_reward(answerable=False, stratum=f_stratum, abstained=fp["pred_abstained"], em=0.0, f1=0.0, cite_f1=0.0)

        ans_rewards.append(r_t)
        unans_rewards.append(r_f)
        rewards.extend([r_t, r_f])

    return {
        "n_pairs": len(pairs),
        "mean_reward": round(sum(rewards) / len(rewards), 4),
        "mean_answerable_reward": round(sum(ans_rewards) / len(ans_rewards), 4),
        "mean_unanswerable_reward": round(sum(unans_rewards) / len(unans_rewards), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--base-preds", type=Path, required=True)
    parser.add_argument("--sft-preds", type=Path, required=True)
    parser.add_argument("--fallback-preds", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("eval/musique_contrast/step4_reward_table.json"))
    args = parser.parse_args()

    rows, ent_maps = verify_inputs(args.data_dir, args.eval_dir, "dev_control")
    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["answerable"]] = r
    pri_pairs = [
        (pid, pair[True], pair[False])
        for pid, pair in sorted(by_pair.items())
        if set(pair.keys()) == {True, False} and ent_maps["primary"].get(pair[True]["item_id"], False)
    ]

    load_p = lambda p: {r["item_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}
    base_p = load_p(args.base_preds)
    sft_p = load_p(args.sft_preds)
    fb_p = load_p(args.fallback_preds)

    table = {
        "reward_spec": {
            "answerable_abstain": 0.0,
            "answerable_answer": "0.5*EM + 0.2*F1 + 0.3*cite_F1",
            "unanswerable_abstain": 0.5,
            "unanswerable_false_answer_H0": -0.5,
            "unanswerable_false_answer_H1_plus": -1.0,
        },
        "policies_dev_control_primary": {
            "oracle": evaluate_policy_rewards(pri_pairs, mode="oracle"),
            "arm_a_sft": evaluate_policy_rewards(pri_pairs, preds=sft_p, mode="model"),
            "fallback_sft": evaluate_policy_rewards(pri_pairs, preds=fb_p, mode="model"),
            "always_abstain": evaluate_policy_rewards(pri_pairs, mode="always_abstain"),
            "base_1.5b": evaluate_policy_rewards(pri_pairs, preds=base_p, mode="model"),
            "abstain_H0_only_using_sft_ans": evaluate_policy_rewards(pri_pairs, preds=sft_p, mode="abstain_H0_only"),
            "random_cite": evaluate_policy_rewards(pri_pairs, mode="random_cite"),
            "always_answer": evaluate_policy_rewards(pri_pairs, mode="always_answer"),
        },
    }
    args.out.write_text(json.dumps(table, indent=2) + "\n")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
