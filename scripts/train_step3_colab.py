#!/usr/bin/env python3
"""Step 3 bounded LoRA training & evaluation on Colab (Arm A: SFT, Arm B: DPO).

Enforces platform parity (Tesla T4 fp16), verifies split SHA-256s against
dataset_manifest.json, runs collapse-alarm checks on dev_control every 100
optimizer steps, evaluates 4-way metrics with paired bootstrap 95% CIs vs base,
and checks preregistered promotion gates before scoring frozen_eval once.
"""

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
from scripts.eval_step2_colab import (
    FEWSHOT_EXAMPLE,
    MODELS,
    PROMPT_HEADER,
    best_em_f1,
    build_prompt_messages,
    detect_runtime_env,
    evaluate_predictions,
    parse_reply,
    sha256_file,
    verify_inputs,
)
from scripts.run_shortcut_probe import compute_features


def build_sft_examples(train_rows: list[dict], prereg: dict) -> list[dict]:
    """Sample 2:1 (2000 answerable, 1000 unanswerable) examples deterministically."""
    rng = random.Random(prereg["shared"]["seed"])
    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in train_rows:
        by_pair[r["pair_id"]][r["answerable"]] = r
    complete_ids = sorted(pid for pid, pair in by_pair.items() if set(pair.keys()) == {True, False})
    n_pairs = min(prereg["arm_a_sft"]["n_train_pairs"], len(complete_ids))
    chosen_ids = rng.sample(complete_ids, n_pairs)
    unans_ids = set(rng.sample(chosen_ids, prereg["arm_a_sft"]["n_unanswerable"]))

    examples = []
    abs_weight = float(prereg["arm_a_sft"]["abstention_loss_weight"])
    for pid in chosen_ids:
        ans_row = by_pair[pid][True]
        examples.append({
            "item_id": ans_row["item_id"],
            "messages": build_prompt_messages(ans_row, True) + [{"role": "assistant", "content": ans_row["target"]}],
            "loss_weight": 1.0,
            "answerable": True,
        })
        if pid in unans_ids:
            unans_row = by_pair[pid][False]
            examples.append({
                "item_id": unans_row["item_id"],
                "messages": build_prompt_messages(unans_row, True) + [{"role": "assistant", "content": "INSUFFICIENT"}],
                "loss_weight": abs_weight,
                "answerable": False,
            })
    rng.shuffle(examples)
    return examples


def build_dpo_pairs(train_rows: list[dict], prereg: dict) -> list[dict]:
    """Sample 1000 answerable + 1000 unanswerable DPO preference pairs."""
    rng = random.Random(prereg["shared"]["seed"])
    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in train_rows:
        by_pair[r["pair_id"]][r["answerable"]] = r
    complete_ids = sorted(pid for pid, pair in by_pair.items() if set(pair.keys()) == {True, False})
    n_total = min(prereg["arm_b_dpo"]["n_train_pairs"], len(complete_ids))
    chosen_ids = rng.sample(complete_ids, n_total)
    n_ans = min(prereg["arm_b_dpo"]["n_answerable_pairs"], n_total // 2)

    pairs = []
    for idx, pid in enumerate(chosen_ids):
        ans_row = by_pair[pid][True]
        unans_row = by_pair[pid][False]
        if idx < n_ans:
            pairs.append({
                "item_id": ans_row["item_id"],
                "prompt_messages": build_prompt_messages(ans_row, True),
                "chosen": ans_row["target"],
                "rejected": "INSUFFICIENT",
                "answerable": True,
            })
        else:
            pairs.append({
                "item_id": unans_row["item_id"],
                "prompt_messages": build_prompt_messages(unans_row, True),
                "chosen": "INSUFFICIENT",
                "rejected": ans_row["target"],
                "answerable": False,
            })
    rng.shuffle(pairs)
    return pairs


def encode_assistant_masked(tok, messages: list[dict], cap: int) -> tuple[list[int], list[int]]:
    prefix = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if len(full) > cap:
        full = full[:cap]
    labels = [-100] * len(prefix) + full[len(prefix):]
    if len(labels) < len(full):
        labels += [-100] * (len(full) - len(labels))
    return full, labels[: len(full)]


def sequence_logprob(model, input_ids, labels) -> "torch.Tensor":
    import torch
    import torch.nn.functional as F

    logits = model(input_ids=input_ids).logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = torch.where(mask, shift_labels, 0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, 2, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * mask).sum(dim=-1)


def check_collapse_alarm(model, tok, dev_ans_rows: list[dict], sample_n: int = 60) -> float:
    import torch

    model.eval()
    abstained = 0
    subset = dev_ans_rows[:sample_n]
    with torch.inference_mode():
        for row in subset:
            prompt = tok.apply_chat_template(build_prompt_messages(row, True), tokenize=False, add_generation_prompt=True)
            inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            out = model.generate(**inp, max_new_tokens=48, do_sample=False)
            reply = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
            _, _, is_abs, _ = parse_reply(reply, {p["pid"] for p in row["passages"]})
            abstained += int(is_abs)
    model.train()
    return abstained / max(len(subset), 1)


def evaluate_adapter_on_split(
    model,
    tok,
    arm: str,
    split: str,
    data_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    env: dict,
) -> tuple[dict, Path]:
    import torch

    rows, ent_maps = verify_inputs(data_dir, eval_dir, split)
    abstain_tok_id = tok.encode("INSUFFICIENT", add_special_tokens=False)[0]
    pred_path = out_dir / f"preds_{arm}_{split}.jsonl"
    existing = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["item_id"]] = rec

    model.eval()
    with pred_path.open("a", encoding="utf-8") as f:
        for idx, row in enumerate(rows, start=1):
            if row["item_id"] in existing:
                continue
            valid_pids = {p["pid"] for p in row["passages"]}
            stratum = "H0" if int(compute_features(row)[3]) == 0 else "H1+"
            p_ev = tok.apply_chat_template(build_prompt_messages(row, True), tokenize=False, add_generation_prompt=True)
            inp_ev = tok(p_ev, return_tensors="pt", add_special_tokens=False).to(model.device)
            p_no = tok.apply_chat_template(build_prompt_messages(row, False), tokenize=False, add_generation_prompt=True)
            inp_no = tok(p_no, return_tensors="pt", add_special_tokens=False).to(model.device)

            with torch.inference_mode():
                out = model.generate(
                    **inp_ev, max_new_tokens=48, do_sample=False,
                    return_dict_in_generate=True, output_scores=True,
                )
                p_abs_ev = float(torch.softmax(out.scores[0][0].float(), dim=-1)[abstain_tok_id].item())
                logits_no = model(**inp_no).logits[0, -1, :].float()
                p_abs_no = float(torch.softmax(logits_no, dim=-1)[abstain_tok_id].item())

            gen_ids = out.sequences[0, inp_ev.input_ids.shape[1]:]
            raw_reply = tok.decode(gen_ids, skip_special_tokens=True).split("\n")[0].strip()
            pred_ans, pred_cites, abstained, fmt_ok = parse_reply(raw_reply, valid_pids)
            rec = {
                "item_id": row["item_id"],
                "pair_id": row["pair_id"],
                "answerable": row["answerable"],
                "hop_bucket": row["hop_bucket"],
                "stratum": stratum,
                "raw_reply": raw_reply,
                "pred_answer": pred_ans,
                "pred_cites": pred_cites,
                "pred_abstained": abstained,
                "format_ok": fmt_ok,
                "p_abstain_with_evidence": round(p_abs_ev, 6),
                "p_abstain_no_evidence": round(p_abs_no, 6),
                "p_abstain_contrast": round(p_abs_ev - p_abs_no, 6),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            existing[row["item_id"]] = rec
            if idx % 100 == 0:
                print(f"  [eval {arm}/{split}] {len(existing)}/{len(rows)}")

    modes = ("primary", "haiku_only", "sonnet_only", "official")
    report = {
        "arm": arm,
        "split": split,
        "entailment_note": "two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50",
        "runtime_env": {**env, "predictions_sha256": sha256_file(pred_path), "n_rows": len(existing)},
        "results": {m: evaluate_predictions(rows, existing, ent_maps, subset_mode=m) for m in modes},
    }
    return report, pred_path


def paired_gate_check(
    arm_preds_path: Path,
    base_preds_path: Path,
    rows: list[dict],
    ent_maps: dict[str, dict[str, bool]],
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict:
    """Compute paired bootstrap 95% CIs vs matched 1.5B base and check promotion gates."""
    arm_p = {r["item_id"]: r for r in map(json.loads, arm_preds_path.read_text(encoding="utf-8").splitlines()) if r}
    base_p = {r["item_id"]: r for r in map(json.loads, base_preds_path.read_text(encoding="utf-8").splitlines()) if r}

    by_pair: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["answerable"]] = r

    pri_pairs = [
        (pid, pair[True], pair[False])
        for pid, pair in sorted(by_pair.items())
        if set(pair.keys()) == {True, False} and ent_maps["primary"].get(pair[True]["item_id"], False)
    ]

    def pair_outcomes(preds: dict[str, dict], pair_list: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_acc, f_abs, h1_abs = [], [], []
        for _, t_row, f_row in pair_list:
            tp, fp = preds[t_row["item_id"]], preds[f_row["item_id"]]
            golds = [t_row["answer"]] + t_row["answer_aliases"]
            em, _ = (0.0, 0.0) if tp["pred_abstained"] else best_em_f1(tp["pred_answer"], golds)
            sg = int(not tp["pred_abstained"] and em == 1.0 and set(tp["pred_cites"]) == set(t_row["supporting_pids"]))
            p_acc.append(int(sg == 1 and fp["pred_abstained"]))
            f_abs.append(int(tp["pred_abstained"]))
            if fp["stratum"] == "H1+":
                h1_abs.append(int(fp["pred_abstained"]))
        return np.array(p_acc), np.array(f_abs), np.array(h1_abs)

    a_pa, a_fa, a_h1 = pair_outcomes(arm_p, pri_pairs)
    b_pa, b_fa, b_h1 = pair_outcomes(base_p, pri_pairs)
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
    gate_h1 = float(a_h1.mean()) >= float(b_h1.mean()) or ci_h1[0] >= -0.05  # paired non-inferiority / >= base

    return {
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
            "false_abs_le_base_plus_5pt": gate_fa,
            "h1_plus_ge_base": bool(float(a_h1.mean()) >= float(b_h1.mean())),
            "promoted": bool(gate_pa and gate_fa and float(a_h1.mean()) >= float(b_h1.mean())),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["sft", "sft_fallback", "dpo"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--step2-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--score-frozen-eval", action="store_true")
    parser.add_argument("--force-score-frozen-eval", action="store_true")
    parser.add_argument("--eval-only-frozen", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="Override the locked shared seed for a seed-variance run")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prereg = json.loads((args.eval_dir / "step3_prereg.json").read_text(encoding="utf-8"))
    if args.seed is not None:
        prereg["shared"]["seed"] = args.seed
    manifest = json.loads((args.eval_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if args.arm == "sft_fallback":
        fb_manifest = json.loads((args.eval_dir / "train_fallback_manifest.json").read_text(encoding="utf-8"))
        train_path = args.data_dir / "train_fallback.jsonl"
        expected_train_sha = fb_manifest["sha256"]
    else:
        train_path = args.data_dir / "train.jsonl"
        expected_train_sha = manifest["splits"]["train"]["sha256"]
    if not args.eval_only_frozen and sha256_file(train_path) != expected_train_sha:
        raise ValueError(f"{train_path} SHA-256 mismatch")

    env = detect_runtime_env(args.dtype)
    if args.seed is not None:
        import peft

        env["peft_version"] = peft.__version__
        for key, expected in {"torch_version": "2.8.0+cu129", "transformers_version": "4.49.0", "peft_version": "0.14.0"}.items():
            if env[key] != expected:
                raise RuntimeError(f"Seed variance runtime mismatch: {key}={env[key]}, expected {expected}")
    if env["gpu_name"] != prereg["platform"]["gpu_name"] or env["dtype"] != prereg["platform"]["dtype"]:
        raise RuntimeError(
            f"Platform mismatch: expected {prereg['platform']['gpu_name']}/{prereg['platform']['dtype']}, "
            f"got {env['gpu_name']}/{env['dtype']}"
        )

    model_id, revision = MODELS["1.5b"]
    torch_dtype = torch.float16 if env["dtype"] == "fp16" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch_dtype, device_map="auto"
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    sh = prereg["shared"]
    arm_dir = args.out_dir / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only_frozen:
        adapter_dir = arm_dir / "adapter"
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False).eval()
        fe_report, _ = evaluate_adapter_on_split(model, tok, args.arm, "frozen_eval", args.data_dir, args.eval_dir, arm_dir, env)
        (arm_dir / f"step3_report_{args.arm}_frozen_eval.json").write_text(json.dumps(fe_report, indent=2) + "\n")
        print(f"[{args.arm} frozen_eval scored (eval_only_frozen)!]")
        return

    lora_cfg = LoraConfig(
        r=sh["lora_r"], lora_alpha=sh["lora_alpha"], lora_dropout=sh["lora_dropout"],
        target_modules=sh["lora_targets"], task_type="CAUSAL_LM",
    )
    if args.seed is not None:
        torch.manual_seed(sh["seed"])
    model = get_peft_model(base_model, lora_cfg).train()
    # Keep LoRA params in fp32 for stable fp16 training on T4
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    lr = prereg["arm_a_sft"]["learning_rate"] if args.arm in ("sft", "sft_fallback") else prereg["arm_b_dpo"]["learning_rate"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(env["dtype"] == "fp16"))

    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows, dev_ent = verify_inputs(args.data_dir, args.eval_dir, "dev_control")
    dev_ans_rows = [r for r in dev_rows if r["answerable"]]

    torch.manual_seed(sh["seed"])

    status_log = []
    started = time.monotonic()
    opt_step = 0
    stopped_reason = "completed_1_epoch"
    accum = sh["grad_accumulation"]
    cap = sh["max_seq_tokens"]

    if args.arm in ("sft", "sft_fallback"):
        examples = build_sft_examples(train_rows, prereg)
        print(f"[SFT] Training {len(examples)} examples (1 epoch, accum={accum})")
        for start in range(0, len(examples), accum):
            group = examples[start : start + accum]
            optimizer.zero_grad(set_to_none=True)
            for ex in group:
                ids, lbls = encode_assistant_masked(tok, ex["messages"], cap)
                inp = torch.tensor([ids], device=model.device)
                tgt = torch.tensor([lbls], device=model.device)
                with torch.amp.autocast("cuda", dtype=torch_dtype):
                    logits = model(input_ids=inp).logits[:, :-1, :].float()
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=-100)
                    loss = loss * float(ex["loss_weight"]) / len(group)
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), sh["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            opt_step += 1

            if opt_step % 25 == 0:
                print(f"  [SFT] step={opt_step} elapsed={time.monotonic()-started:.1f}s")
            if opt_step % sh["checkpoint_eval_every_steps"] == 0:
                abs_rate = check_collapse_alarm(model, tok, dev_ans_rows)
                status_log.append({"step": opt_step, "dev_ans_abstention_rate": round(abs_rate, 4)})
                print(f"  [SFT collapse check @ step {opt_step}] dev_ans_abstention={abs_rate:.3f}")
                if abs_rate > sh["collapse_alarm_answerable_abstention_gt"]:
                    stopped_reason = "stopped_collapse_alarm"
                    break
    else:
        pairs = build_dpo_pairs(train_rows, prereg)
        beta = float(prereg["arm_b_dpo"]["beta"])
        print(f"[DPO] Training {len(pairs)} preference pairs (1 epoch, beta={beta}, accum={accum})")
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
                    logits_diff = beta * ((pol_c - ref_c) - (pol_r - ref_r))
                    loss = -F.logsigmoid(logits_diff).mean() / len(group)
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), sh["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            opt_step += 1

            if opt_step % 25 == 0:
                print(f"  [DPO] step={opt_step} elapsed={time.monotonic()-started:.1f}s")
            if opt_step % sh["checkpoint_eval_every_steps"] == 0:
                abs_rate = check_collapse_alarm(model, tok, dev_ans_rows)
                status_log.append({"step": opt_step, "dev_ans_abstention_rate": round(abs_rate, 4)})
                print(f"  [DPO collapse check @ step {opt_step}] dev_ans_abstention={abs_rate:.3f}")
                if abs_rate > sh["collapse_alarm_answerable_abstention_gt"]:
                    stopped_reason = "stopped_collapse_alarm"
                    break

    model.save_pretrained(arm_dir / "adapter", safe_serialization=True)
    train_summary = {
        "arm": args.arm,
        "seed": sh["seed"],
        "seed_before_lora_init": args.seed is not None,
        "status": stopped_reason,
        "optimizer_steps": opt_step,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_reserved_mib": int(torch.cuda.max_memory_reserved() // (1024 * 1024)),
        "collapse_checks": status_log,
        "runtime_env": env,
    }
    (arm_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n")

    dev_report, dev_pred_path = evaluate_adapter_on_split(model, tok, args.arm, "dev_control", args.data_dir, args.eval_dir, arm_dir, env)
    base_dev_preds = args.step2_dir / "preds_1.5b_dev_control.jsonl"
    gate_res = paired_gate_check(dev_pred_path, base_dev_preds, dev_rows, dev_ent)
    dev_report["promotion_gate_vs_base"] = gate_res
    (arm_dir / f"step3_report_{args.arm}_dev_control.json").write_text(json.dumps(dev_report, indent=2) + "\n")
    print(f"[{args.arm} dev_control gates]", json.dumps(gate_res, indent=2))

    if (args.score_frozen_eval and gate_res["gates"]["promoted"]) or args.force_score_frozen_eval:
        fe_report, _ = evaluate_adapter_on_split(model, tok, args.arm, "frozen_eval", args.data_dir, args.eval_dir, arm_dir, env)
        fe_report["promoted"] = bool(gate_res["gates"]["promoted"])
        (arm_dir / f"step3_report_{args.arm}_frozen_eval.json").write_text(json.dumps(fe_report, indent=2) + "\n")
        print(f"[{args.arm} frozen_eval scored! promoted={gate_res['gates']['promoted']}]")


if __name__ == "__main__":
    main()
