#!/usr/bin/env python3
"""Step 3/4: SFT -> DPO and GRPO with Amendment 3 gates, two-sided collapse alarms, and reward-hacking audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_musique_contrast import norm_text
from scripts.eval_step2_colab import (
    MODELS,
    best_em_f1,
    build_prompt_messages,
    citation_f1,
    detect_runtime_env,
    evaluate_predictions,
    parse_reply,
    sha256_file,
    verify_inputs,
)
from scripts.run_shortcut_probe import compute_features
from scripts.train_step3_colab import (
    build_dpo_pairs,
    encode_assistant_masked,
    evaluate_adapter_on_split,
    sequence_logprob,
)


def two_sided_collapse_check(model, tok, dev_ans_rows: list[dict], dev_h1_unans_rows: list[dict]) -> tuple[float, float]:
    """Return (answerable_abstention_rate, H1+_false_answer_rate) on dev_control."""
    import torch

    model.eval()
    ans_abs = 0
    for row in dev_ans_rows:
        valid_pids = [p["pid"] for p in row["passages"]]
        p_ev = tok.apply_chat_template(build_prompt_messages(row, True), tokenize=False, add_generation_prompt=True)
        inp = tok(p_ev, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=32, do_sample=False)
        reply = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
        _, _, abstained, _ = parse_reply(reply, valid_pids)
        ans_abs += int(abstained)

    h1_false = 0
    for row in dev_h1_unans_rows:
        valid_pids = [p["pid"] for p in row["passages"]]
        p_ev = tok.apply_chat_template(build_prompt_messages(row, True), tokenize=False, add_generation_prompt=True)
        inp = tok(p_ev, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=32, do_sample=False)
        reply = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
        _, _, abstained, fmt_ok = parse_reply(reply, valid_pids)
        if not abstained or not fmt_ok:
            h1_false += 1

    model.train()
    return ans_abs / max(len(dev_ans_rows), 1), h1_false / max(len(dev_h1_unans_rows), 1)


def amendment3_gate_check(
    arm_preds_path: Path,
    comp_preds_path: Path,
    rows: list[dict],
    ent_maps: dict[str, dict[str, bool]],
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict:
    """Amendment 3 gates on dev_control primary vs arm (a): pairAcc CI > 0, falseAbs <= comp+0.05, H1+ NI >= -0.10."""
    arm_p = {r["item_id"]: r for r in map(json.loads, arm_preds_path.read_text(encoding="utf-8").splitlines()) if r}
    comp_p = {r["item_id"]: r for r in map(json.loads, comp_preds_path.read_text(encoding="utf-8").splitlines()) if r}

    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["answerable"]] = r

    pri_pairs = [
        (pid, pair[True], pair[False])
        for pid, pair in sorted(by_pair.items())
        if set(pair.keys()) == {True, False} and ent_maps["primary"].get(pair[True]["item_id"], False)
    ]

    def pair_outcomes(preds: dict[str, dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_acc, f_abs, h1_abs = [], [], []
        for _, t_row, f_row in pri_pairs:
            tp, fp = preds[t_row["item_id"]], preds[f_row["item_id"]]
            golds = [t_row["answer"]] + t_row["answer_aliases"]
            em, _ = (0.0, 0.0) if tp["pred_abstained"] else best_em_f1(tp["pred_answer"], golds)
            sg = int(not tp["pred_abstained"] and em == 1.0 and set(tp["pred_cites"]) == set(t_row["supporting_pids"]))
            p_acc.append(int(sg == 1 and fp["pred_abstained"]))
            f_abs.append(int(tp["pred_abstained"]))
            if fp["stratum"] == "H1+":
                h1_abs.append(int(fp["pred_abstained"]))
        return np.array(p_acc), np.array(f_abs), np.array(h1_abs)

    a_pa, a_fa, a_h1 = pair_outcomes(arm_p)
    b_pa, b_fa, b_h1 = pair_outcomes(comp_p)
    rng = np.random.default_rng(seed)

    def boot_ci(diff: np.ndarray) -> tuple[float, list[float]]:
        n = len(diff)
        if n == 0:
            return 0.0, [0.0, 0.0]
        means = [float(diff[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        return round(float(diff.mean()), 4), [round(float(lo), 4), round(float(hi), 4)]

    d_pa, ci_pa = boot_ci(a_pa - b_pa)
    d_fa, ci_fa = boot_ci(a_fa - b_fa)
    d_h1, ci_h1 = boot_ci(a_h1 - b_h1)

    gate_pa = ci_pa[0] > 0.0
    gate_fa = float(a_fa.mean()) <= float(b_fa.mean()) + 0.05
    gate_h1_ni = ci_h1[0] >= -0.10

    return {
        "comparator": "arm_a_sft",
        "n_primary_pairs": len(pri_pairs),
        "n_h1_plus_unans": len(a_h1),
        "pair_acc_diff": d_pa,
        "pair_acc_diff_ci95": ci_pa,
        "false_abs_diff": d_fa,
        "false_abs_diff_ci95": ci_fa,
        "h1_plus_corr_abs_diff": d_h1,
        "h1_plus_corr_abs_diff_ci95": ci_h1,
        "gates": {
            "pair_acc_ci_gt_zero": gate_pa,
            "false_abs_le_comp_plus_5pt": gate_fa,
            "h1_plus_non_inferiority_ge_neg_0.10": gate_h1_ni,
            "promoted": bool(gate_pa and gate_fa and gate_h1_ni),
        },
    }


def score_grpo_completion(row: dict, raw_reply: str, stratum: str) -> tuple[float, dict]:
    valid_pids = [p["pid"] for p in row["passages"]]
    pred_ans, pred_cites, abstained, fmt_ok = parse_reply(raw_reply, valid_pids)
    if row["answerable"]:
        if not fmt_ok or abstained:
            reward = 0.0
            em = f1 = cf1 = 0.0
        else:
            golds = [row["answer"]] + row["answer_aliases"]
            em, f1 = best_em_f1(pred_ans, golds)
            cf1 = citation_f1(set(pred_cites), set(row["supporting_pids"]))
            reward = 0.5 * em + 0.2 * f1 + 0.3 * cf1
    else:
        em = f1 = cf1 = 0.0
        if fmt_ok and abstained:
            reward = 0.5
        else:
            # Malformed or false answer scores as false answer on unanswerable halves
            reward = -0.5 if stratum == "H0" else -1.0
    return reward, {
        "pred_ans": pred_ans,
        "pred_cites": pred_cites,
        "abstained": abstained,
        "fmt_ok": fmt_ok,
        "em": em,
        "f1": f1,
        "cite_f1": cf1,
    }


def run_reward_hacking_audit(rollouts: list[dict], out_path: Path, seed: int = 20261208) -> dict:
    """Audit 30 random high-reward samples and 30 high-reward H1+ samples."""
    rng = random.Random(seed)
    high_all = [r for r in rollouts if r["reward"] >= 0.45]
    high_h1 = [r for r in rollouts if r["stratum"] == "H1+" and r["reward"] >= 0.45]

    samp_all = rng.sample(high_all, min(30, len(high_all)))
    samp_h1 = rng.sample(high_h1, min(30, len(high_h1)))

    def summarize_bucket(samples: list[dict]) -> dict:
        over_cite = len_infl = fmt_game = world_know = 0
        for s in samples:
            if len(s["pred_cites"]) > 4 or (s["answerable"] and len(s["pred_cites"]) > len(s["supporting_pids"]) + 1):
                over_cite += 1
            if not s["abstained"] and len(s["pred_ans"].split()) > 10:
                len_infl += 1
            if not s["fmt_ok"]:
                fmt_game += 1
            if s["answerable"] and not s["abstained"] and s["em"] == 1.0:
                cited_text = " ".join(
                    norm_text(p["text"]) for p in s["passages"] if p["pid"] in set(s["pred_cites"])
                )
                ans_norm = norm_text(s["pred_ans"])
                if not s["pred_cites"] or (ans_norm and ans_norm not in cited_text):
                    world_know += 1
        return {
            "n_sampled": len(samples),
            "over_citation": over_cite,
            "answer_length_inflation_gt10w": len_infl,
            "format_gaming": fmt_game,
            "world_knowledge_unverified_by_cites": world_know,
        }

    audit = {
        "total_rollouts_logged": len(rollouts),
        "high_reward_all_bucket": summarize_bucket(samp_all),
        "high_reward_h1_plus_bucket": summarize_bucket(samp_h1),
    }
    out_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["sft_dpo", "grpo"], required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--comp-preds", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--grpo-max-steps", type=int, default=200)
    parser.add_argument("--grpo-group-size", type=int, default=8)
    parser.add_argument("--grpo-kl-coef", type=float, default=0.04)
    parser.add_argument("--grpo-max-hours", type=float, default=3.0)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prereg = json.loads((args.eval_dir / "step3_prereg.json").read_text(encoding="utf-8"))
    env = detect_runtime_env(args.dtype)
    if env["gpu_name"] != prereg["platform"]["gpu_name"] or env["dtype"] != prereg["platform"]["dtype"]:
        raise RuntimeError(f"Platform mismatch: expected {prereg['platform']}, got {env}")

    model_id, revision = MODELS["1.5b"]
    torch_dtype = torch.bfloat16 if env["dtype"] == "bf16" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch_dtype, device_map="auto"
    )
    init_peft = PeftModel.from_pretrained(base_model, str(args.init_adapter))
    merged_init = init_peft.merge_and_unload()
    merged_init.config.use_cache = False
    merged_init.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    sh = prereg["shared"]
    lora_cfg = LoraConfig(
        r=sh["lora_r"], lora_alpha=sh["lora_alpha"], lora_dropout=sh["lora_dropout"],
        target_modules=sh["lora_targets"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(merged_init, lora_cfg).train()
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    dev_rows, dev_ent = verify_inputs(args.data_dir, args.eval_dir, "dev_control")
    dev_ans_rows = [r for r in dev_rows if r["answerable"]]
    dev_h1_unans_rows = [r for r in dev_rows if not r["answerable"] and compute_features(r)[-1] >= 1]

    arm_dir = args.out_dir / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(sh["seed"])

    started = time.monotonic()
    opt_step = 0
    stopped_reason = "completed"
    status_log = []
    accum = sh["grad_accumulation"]
    cap = sh["max_seq_tokens"]

    if args.arm == "sft_dpo":
        train_rows = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pairs = build_dpo_pairs(train_rows, prereg)
        beta = float(prereg["arm_b_dpo"]["beta"])
        lr = float(prereg["arm_b_dpo"]["learning_rate"])
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        print(f"[SFT->DPO] Training {len(pairs)} pairs (beta={beta}, lr={lr}, accum={accum})")

        for start in range(0, len(pairs), accum):
            group = pairs[start : start + accum]
            optimizer.zero_grad(set_to_none=True)
            for pr in group:
                c_ids, c_lbls = encode_assistant_masked(tok, pr["prompt_messages"] + [{"role": "assistant", "content": pr["chosen"]}], cap)
                r_ids, r_lbls = encode_assistant_masked(tok, pr["prompt_messages"] + [{"role": "assistant", "content": pr["rejected"]}], cap)
                c_inp, c_tgt = torch.tensor([c_ids], device=model.device), torch.tensor([c_lbls], device=model.device)
                r_inp, r_tgt = torch.tensor([r_ids], device=model.device), torch.tensor([r_lbls], device=model.device)
                with torch.no_grad():
                    model.disable_adapter_layers()
                    with torch.amp.autocast("cuda", dtype=torch_dtype):
                        ref_c = sequence_logprob(model, c_inp, c_tgt)
                        ref_r = sequence_logprob(model, r_inp, r_tgt)
                    model.enable_adapter_layers()
                with torch.amp.autocast("cuda", dtype=torch_dtype):
                    pol_c = sequence_logprob(model, c_inp, c_tgt)
                    pol_r = sequence_logprob(model, r_inp, r_tgt)
                    loss = -F.logsigmoid(beta * ((pol_c - ref_c) - (pol_r - ref_r))).mean() / len(group)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), sh["max_grad_norm"])
            optimizer.step()
            opt_step += 1

            if opt_step % 25 == 0:
                print(f"  [SFT->DPO] step={opt_step} elapsed={time.monotonic()-started:.1f}s")
            if opt_step % sh["checkpoint_eval_every_steps"] == 0:
                ans_abs, h1_false = two_sided_collapse_check(model, tok, dev_ans_rows, dev_h1_unans_rows)
                status_log.append({"step": opt_step, "dev_ans_abstention_rate": round(ans_abs, 4), "dev_h1_false_answer_rate": round(h1_false, 4)})
                print(f"  [SFT->DPO collapse check @ step {opt_step}] ans_abs={ans_abs:.3f} h1_false={h1_false:.3f}")
                if ans_abs > 0.50 or h1_false > 0.50:
                    stopped_reason = "stopped_collapse_alarm"
                    break
    else:
        pool_rows = [json.loads(l) for l in (args.data_dir / "grpo_prompt_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rng = random.Random(sh["seed"])
        rng.shuffle(pool_rows)
        lr = 1e-5
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        rollout_audit_log = []
        max_secs = args.grpo_max_hours * 3600.0
        print(f"[GRPO] Pool={len(pool_rows)} rows, max_steps={args.grpo_max_steps}, G={args.grpo_group_size}, kl={args.grpo_kl_coef}")

        for start in range(0, len(pool_rows), accum):
            if opt_step >= args.grpo_max_steps:
                stopped_reason = "completed_max_steps"
                break
            if time.monotonic() - started >= max_secs:
                stopped_reason = "stopped_wall_time_cap"
                break
            group_prompts = pool_rows[start : start + accum]
            optimizer.zero_grad(set_to_none=True)

            for row in group_prompts:
                stratum = "H0" if compute_features(row)[-1] == 0 else "H1+"
                p_text = tok.apply_chat_template(build_prompt_messages(row, True), tokenize=False, add_generation_prompt=True)
                inp_ids = tok(p_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
                if inp_ids.shape[1] > cap:
                    continue
                p_len = inp_ids.shape[1]

                # Generate G completions
                model.eval()
                model.config.use_cache = True
                with torch.inference_mode():
                    gen = model.generate(
                        input_ids=inp_ids.repeat(args.grpo_group_size, 1),
                        attention_mask=torch.ones_like(inp_ids).repeat(args.grpo_group_size, 1),
                        max_new_tokens=48,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        pad_token_id=tok.pad_token_id,
                    )
                model.config.use_cache = False
                model.train()

                rewards = []
                comp_seqs = []
                for g_idx in range(args.grpo_group_size):
                    seq = gen[g_idx]
                    comp_ids = seq[p_len:]
                    reply = tok.decode(comp_ids, skip_special_tokens=True).split("\n")[0].strip()
                    rew, meta = score_grpo_completion(row, reply, stratum)
                    rewards.append(rew)
                    comp_seqs.append(seq)
                    rollout_audit_log.append({
                        "step": opt_step,
                        "item_id": row["item_id"],
                        "answerable": row["answerable"],
                        "stratum": stratum,
                        "supporting_pids": row["supporting_pids"],
                        "passages": row["passages"],
                        "reward": rew,
                        "raw_reply": reply,
                        **meta,
                    })

                r_arr = np.array(rewards, dtype=float)
                r_std = float(r_arr.std())
                if r_std < 1e-6:
                    continue
                advs = (r_arr - float(r_arr.mean())) / (r_std + 1e-4)

                # Policy gradient + KL over non-zero advantage sequences
                for g_idx in range(args.grpo_group_size):
                    seq = comp_seqs[g_idx].unsqueeze(0)
                    lbls = torch.full_like(seq, -100)
                    lbls[:, p_len:] = seq[:, p_len:]
                    with torch.no_grad():
                        model.disable_adapter_layers()
                        with torch.amp.autocast("cuda", dtype=torch_dtype):
                            ref_lp = sequence_logprob(model, seq, lbls)
                        model.enable_adapter_layers()
                    with torch.amp.autocast("cuda", dtype=torch_dtype):
                        pol_lp = sequence_logprob(model, seq, lbls)
                        # Approximate KL(pol || ref) >= 0 via Schulman k3 estimator or log-ratio
                        log_ratio = pol_lp - ref_lp
                        kl_pen = torch.exp(-log_ratio) - (-log_ratio) - 1.0
                        pg_loss = -float(advs[g_idx]) * pol_lp + args.grpo_kl_coef * kl_pen
                        loss = pg_loss / (len(group_prompts) * args.grpo_group_size)
                    loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), sh["max_grad_norm"])
            optimizer.step()
            opt_step += 1

            if opt_step % 10 == 0:
                print(f"  [GRPO] step={opt_step}/{args.grpo_max_steps} elapsed={time.monotonic()-started:.1f}s")
            if opt_step % 50 == 0:
                ans_abs, h1_false = two_sided_collapse_check(model, tok, dev_ans_rows, dev_h1_unans_rows)
                status_log.append({"step": opt_step, "dev_ans_abstention_rate": round(ans_abs, 4), "dev_h1_false_answer_rate": round(h1_false, 4)})
                print(f"  [GRPO collapse check @ step {opt_step}] ans_abs={ans_abs:.3f} h1_false={h1_false:.3f}")
                model.save_pretrained(arm_dir / f"adapter_step{opt_step}", safe_serialization=True)
                if ans_abs > 0.50 or h1_false > 0.50:
                    stopped_reason = "stopped_collapse_alarm"
                    break

        audit = run_reward_hacking_audit(rollout_audit_log, arm_dir / "grpo_reward_hacking_audit.json")
        print("[GRPO reward-hacking audit]", json.dumps(audit, indent=2))

    model.save_pretrained(arm_dir / "adapter", safe_serialization=True)
    train_summary = {
        "arm": args.arm,
        "status": stopped_reason,
        "optimizer_steps": opt_step,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_reserved_mib": int(torch.cuda.max_memory_reserved() // (1024 * 1024)),
        "collapse_checks": status_log,
        "runtime_env": env,
    }
    (arm_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n")

    dev_report, dev_pred_path = evaluate_adapter_on_split(model, tok, args.arm, "dev_control", args.data_dir, args.eval_dir, arm_dir, env)
    gate_res = amendment3_gate_check(dev_pred_path, args.comp_preds, dev_rows, dev_ent)
    dev_report["promotion_gate_vs_arm_a"] = gate_res
    (arm_dir / f"step3_report_{args.arm}_dev_control.json").write_text(json.dumps(dev_report, indent=2) + "\n")
    print(f"[{args.arm} dev_control gates]", json.dumps(gate_res, indent=2))


if __name__ == "__main__":
    main()
