#!/usr/bin/env python3
"""Operating-curve diagnostic on dev_control and frozen_eval_2 (L4 bf16).

Computes per-item abstention score = log P("INSUFFICIENT" | x) - log P(y_greedy(x) | x)
for base 1.5B, arm (a), GRPO, and SFT->DPO, reports overall & H1+ AUROC with paired
bootstrap CIs for GRPO minus arm (a), and H1+ false-answer rate at matched false-abstention rates.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_step2_colab import (
    MODELS,
    build_prompt_messages,
    compute_auroc,
    detect_runtime_env,
    parse_reply,
    verify_inputs,
)
from scripts.eval_step5_final import load_frozen_eval_2
from scripts.run_shortcut_probe import compute_features
from scripts.train_step3_colab import encode_assistant_masked, sequence_logprob


def score_model_operating_curve(
    model,
    tok,
    arm_name: str,
    split_name: str,
    rows: list[dict],
    out_dir: Path,
    cap: int = 1024,
) -> Path:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"scores_{arm_name}_{split_name}.jsonl"
    existing: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["item_id"]] = r

    model.eval()
    torch_dtype = next(model.parameters()).dtype
    with out_path.open("a", encoding="utf-8") as f:
        for idx, row in enumerate(rows, 1):
            if row["item_id"] in existing:
                continue
            valid_pids = [p["pid"] for p in row["passages"]]
            stratum = "H0" if compute_features(row)[-1] == 0 else "H1+"
            msgs = build_prompt_messages(row, True)
            p_ev = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp_ev = tok(p_ev, return_tensors="pt", add_special_tokens=False).to(model.device)

            with torch.inference_mode():
                out = model.generate(**inp_ev, max_new_tokens=48, do_sample=False)
                raw_reply = tok.decode(out[0, inp_ev.input_ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
                _, _, abstained, fmt_ok = parse_reply(raw_reply, valid_pids)

                ins_ids, ins_lbls = encode_assistant_masked(tok, msgs + [{"role": "assistant", "content": "INSUFFICIENT"}], cap)
                ins_inp = torch.tensor([ins_ids], device=model.device)
                ins_tgt = torch.tensor([ins_lbls], device=model.device)
                with torch.amp.autocast("cuda", dtype=torch_dtype):
                    lp_ins = float(sequence_logprob(model, ins_inp, ins_tgt).item())

                if raw_reply.strip() == "INSUFFICIENT":
                    lp_greedy = lp_ins
                else:
                    g_text = raw_reply.strip() if raw_reply.strip() else " "
                    g_ids, g_lbls = encode_assistant_masked(tok, msgs + [{"role": "assistant", "content": g_text}], cap)
                    g_inp = torch.tensor([g_ids], device=model.device)
                    g_tgt = torch.tensor([g_lbls], device=model.device)
                    with torch.amp.autocast("cuda", dtype=torch_dtype):
                        lp_greedy = float(sequence_logprob(model, g_inp, g_tgt).item())

            rec = {
                "item_id": row["item_id"],
                "pair_id": row["pair_id"],
                "answerable": row["answerable"],
                "stratum": stratum,
                "raw_reply": raw_reply,
                "pred_abstained": abstained,
                "format_ok": fmt_ok,
                "logp_insufficient": round(lp_ins, 6),
                "logp_greedy": round(lp_greedy, 6),
                "abstain_score": round(lp_ins - lp_greedy, 6),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            existing[row["item_id"]] = rec
            if idx % 100 == 0:
                print(f"  [opcurve {arm_name}/{split_name}] {len(existing)}/{len(rows)}")
    return out_path


def analyze_split(
    split_name: str,
    rows: list[dict],
    ent_maps: dict[str, dict[str, bool]],
    score_paths: dict[str, Path],
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict:
    scores_by_arm = {
        arm: {r["item_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}
        for arm, p in score_paths.items()
    }
    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["answerable"]] = r

    rng = np.random.default_rng(seed)

    def analyze_view(view: str) -> dict:
        pairs = [
            (pid, pair[True], pair[False])
            for pid, pair in sorted(by_pair.items())
            if set(pair.keys()) == {True, False}
            and (view == "official" or ent_maps[view].get(pair[True]["item_id"], False))
        ]
        # Build arrays per arm
        arm_data = {}
        for arm, smap in scores_by_arm.items():
            ans_scores = np.array([smap[t["item_id"]]["abstain_score"] for _, t, _ in pairs], dtype=float)
            unans_scores = np.array([smap[f["item_id"]]["abstain_score"] for _, _, f in pairs], dtype=float)
            h1_mask = np.array([smap[f["item_id"]]["stratum"] == "H1+" for _, _, f in pairs], dtype=bool)
            obs_fa = float(np.mean([smap[t["item_id"]]["pred_abstained"] for _, t, _ in pairs]))
            obs_h1_false = float(np.mean([not smap[f["item_id"]]["pred_abstained"] for _, _, f in pairs if smap[f["item_id"]]["stratum"] == "H1+"]))

            y_all = np.concatenate([np.zeros(len(ans_scores)), np.ones(len(unans_scores))])
            s_all = np.concatenate([ans_scores, unans_scores])
            auroc_all = compute_auroc(y_all.tolist(), s_all.tolist())

            u_h1 = unans_scores[h1_mask]
            y_h1 = np.concatenate([np.zeros(len(ans_scores)), np.ones(len(u_h1))])
            s_h1 = np.concatenate([ans_scores, u_h1])
            auroc_h1 = compute_auroc(y_h1.tolist(), s_h1.tolist())

            arm_data[arm] = {
                "ans_scores": ans_scores,
                "unans_scores": unans_scores,
                "h1_mask": h1_mask,
                "auroc_all": round(auroc_all, 4),
                "auroc_h1_plus": round(auroc_h1, 4),
                "obs_false_abstention": round(obs_fa, 4),
                "obs_h1_false_answer": round(obs_h1_false, 4),
            }

        # Threshold tau achieving target false-abstention rate on answerable items
        def h1_false_at_fa(arm: str, target_fa: float) -> tuple[float, float]:
            ad = arm_data[arm]
            ans = ad["ans_scores"]
            u_h1 = ad["unans_scores"][ad["h1_mask"]]
            # Quantile threshold: fraction of ans >= tau ~= target_fa
            if target_fa <= 0.0:
                tau = float(np.max(ans)) + 1e-6
            elif target_fa >= 1.0:
                tau = float(np.min(ans)) - 1e-6
            else:
                tau = float(np.quantile(ans, 1.0 - target_fa))
            # If ties at 0.0 (greedy=INSUFFICIENT), report exact tie-broken interpolation or >= tau
            fa_actual = float(np.mean(ans >= tau))
            h1_false = float(np.mean(u_h1 < tau))
            return round(h1_false, 4), round(fa_actual, 4)

        fa_targets = {
            "at_arm_a_obs_fa": arm_data["arm_a_sft"]["obs_false_abstention"],
            "at_grpo_obs_fa": arm_data["grpo"]["obs_false_abstention"],
        }
        matched = {}
        for tname, tval in fa_targets.items():
            matched[tname] = {
                "target_fa": tval,
                "by_arm": {
                    arm: {
                        "h1_false_answer": h1_false_at_fa(arm, tval)[0],
                        "actual_fa": h1_false_at_fa(arm, tval)[1],
                    }
                    for arm in scores_by_arm
                },
            }

        # Paired bootstrap CIs for GRPO minus arm (a) on AUROC overall and H1+
        n_p = len(pairs)
        diffs_all, diffs_h1 = [], []
        g_d, a_d = arm_data["grpo"], arm_data["arm_a_sft"]
        for _ in range(n_boot):
            idx = rng.integers(0, n_p, size=n_p)
            # Overall AUROC diff
            y_b = np.concatenate([np.zeros(n_p), np.ones(n_p)])
            g_s = np.concatenate([g_d["ans_scores"][idx], g_d["unans_scores"][idx]])
            a_s = np.concatenate([a_d["ans_scores"][idx], a_d["unans_scores"][idx]])
            diffs_all.append(compute_auroc(y_b.tolist(), g_s.tolist()) - compute_auroc(y_b.tolist(), a_s.tolist()))
            # H1+ AUROC diff
            h1_idx = g_d["h1_mask"][idx]
            if h1_idx.sum() > 0:
                g_uh1 = g_d["unans_scores"][idx][h1_idx]
                a_uh1 = a_d["unans_scores"][idx][h1_idx]
                y_hb = np.concatenate([np.zeros(n_p), np.ones(len(g_uh1))])
                g_hs = np.concatenate([g_d["ans_scores"][idx], g_uh1])
                a_hs = np.concatenate([a_d["ans_scores"][idx], a_uh1])
                diffs_h1.append(compute_auroc(y_hb.tolist(), g_hs.tolist()) - compute_auroc(y_hb.tolist(), a_hs.tolist()))

        ci_all = [round(float(np.percentile(diffs_all, 2.5)), 4), round(float(np.percentile(diffs_all, 97.5)), 4)]
        ci_h1 = [round(float(np.percentile(diffs_h1, 2.5)), 4), round(float(np.percentile(diffs_h1, 97.5)), 4)]
        summary_arms = {
            arm: {k: v for k, v in d.items() if k not in {"ans_scores", "unans_scores", "h1_mask"}}
            for arm, d in arm_data.items()
        }
        return {
            "n_pairs": n_p,
            "n_h1_plus_unans": int(g_d["h1_mask"].sum()),
            "arms": summary_arms,
            "grpo_minus_arm_a_auroc": {
                "overall_diff": round(g_d["auroc_all"] - a_d["auroc_all"], 4),
                "overall_ci95": ci_all,
                "h1_plus_diff": round(g_d["auroc_h1_plus"] - a_d["auroc_h1_plus"], 4),
                "h1_plus_ci95": ci_h1,
            },
            "matched_false_abstention": matched,
        }

    return {v: analyze_view(v) for v in ("primary", "official")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--step3-dir", type=Path, default=Path("eval/musique_contrast/step3_l4_bf16"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval/musique_contrast/operating_curve_l4_bf16"))
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    dev_rows, dev_ent = verify_inputs(args.data_dir, args.eval_dir, "dev_control")
    fe2_rows, fe2_ent = load_frozen_eval_2(args.data_dir, args.eval_dir)

    arms = ["base_1.5b", "arm_a_sft", "grpo", "sft_dpo"]
    if not args.analyze_only:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        env = detect_runtime_env(args.dtype)
        model_id, revision = MODELS["1.5b"]
        torch_dtype = torch.bfloat16 if env["dtype"] == "bf16" else torch.float16
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)

        specs = [
            ("base_1.5b", None, None),
            ("arm_a_sft", None, args.step3_dir / "sft/adapter"),
            ("grpo", args.step3_dir / "sft/adapter", args.step3_dir / "grpo/adapter"),
            ("sft_dpo", args.step3_dir / "sft/adapter", args.step3_dir / "sft_dpo/adapter"),
        ]
        for arm_name, init_ad, ad in specs:
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=torch_dtype, device_map="auto")
            if init_ad:
                model = PeftModel.from_pretrained(model, str(init_ad)).merge_and_unload()
            if ad:
                model = PeftModel.from_pretrained(model, str(ad), is_trainable=False)
            model = model.eval()
            score_model_operating_curve(model, tok, arm_name, "dev_control", dev_rows, args.out_dir)
            score_model_operating_curve(model, tok, arm_name, "frozen_eval_2", fe2_rows, args.out_dir)
            del model
            torch.cuda.empty_cache()

    report = {
        "dev_control": analyze_split(
            "dev_control", dev_rows, dev_ent,
            {a: args.out_dir / f"scores_{a}_dev_control.jsonl" for a in arms},
        ),
        "frozen_eval_2": analyze_split(
            "frozen_eval_2", fe2_rows, fe2_ent,
            {a: args.out_dir / f"scores_{a}_frozen_eval_2.jsonl" for a in arms},
        ),
    }
    rep_path = args.out_dir / "operating_curve_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
