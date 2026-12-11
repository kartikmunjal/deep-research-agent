#!/usr/bin/env python3
"""Step 5: Score frozen_eval (descriptive for new arms) and frozen_eval_2 (headline set)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_paired_diff import compute_paired_diffs
from scripts.eval_step2_colab import (
    MODELS,
    build_prompt_messages,
    detect_runtime_env,
    evaluate_predictions,
    parse_reply,
    sha256_file,
)
from scripts.run_shortcut_probe import compute_features


def load_frozen_eval_2(data_dir: Path, eval_dir: Path) -> tuple[list[dict], dict[str, dict[str, bool]]]:
    lock = json.loads((eval_dir / "frozen_eval_2_lock.json").read_text(encoding="utf-8"))
    split_path = data_dir / "frozen_eval_2.jsonl"
    if sha256_file(split_path) != lock["sha256"]:
        raise ValueError("frozen_eval_2.jsonl SHA-256 mismatch")
    ent_path = eval_dir / "frozen_eval_2_entailment.jsonl"
    if sha256_file(ent_path) != lock["entailment_sha256"]:
        raise ValueError("frozen_eval_2_entailment.jsonl SHA-256 mismatch")

    rows = [json.loads(l) for l in split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ent_recs = [json.loads(l) for l in ent_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ent_maps = {
        "primary": {r["item_id"]: bool(r["entailed"]) for r in ent_recs},
        "haiku_only": {r["item_id"]: bool(r["haiku_entailed"]) for r in ent_recs},
        "sonnet_only": {r["item_id"]: bool(r["sonnet_entailed"]) for r in ent_recs},
    }
    return rows, ent_maps


def score_model_on_rows(
    model,
    tok,
    arm_name: str,
    split_name: str,
    rows: list[dict],
    ent_maps: dict[str, dict[str, bool]],
    out_dir: Path,
    env: dict,
) -> tuple[dict, Path]:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"preds_{arm_name}_{split_name}.jsonl"
    existing: dict[str, dict] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["item_id"]] = rec

    model.eval()
    abstain_tok_id = tok.encode("INSUFFICIENT", add_special_tokens=False)[0]
    with pred_path.open("a", encoding="utf-8") as f:
        for idx, row in enumerate(rows, 1):
            if row["item_id"] in existing:
                continue
            valid_pids = [p["pid"] for p in row["passages"]]
            stratum = "H0" if compute_features(row)[-1] == 0 else "H1+"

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
                print(f"  [eval {arm_name}/{split_name}] {len(existing)}/{len(rows)}")

    modes = ("primary", "haiku_only", "sonnet_only", "official")
    report = {
        "arm": arm_name,
        "split": split_name,
        "entailment_note": "two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50",
        "runtime_env": {**env, "predictions_sha256": sha256_file(pred_path), "n_rows": len(existing)},
        "results": {m: evaluate_predictions(rows, existing, ent_maps, subset_mode=m) for m in modes},
    }
    return report, pred_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--adapter", type=Path, default=None, help="Omit for base 1.5B")
    parser.add_argument("--init-adapter", type=Path, default=None, help="Optional base-merged adapter (for sft_dpo or grpo)")
    parser.add_argument("--split", choices=["frozen_eval", "frozen_eval_2"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.eval_step2_colab import verify_inputs

    env = detect_runtime_env(args.dtype)
    model_id, revision = MODELS["1.5b"]
    torch_dtype = torch.bfloat16 if env["dtype"] == "bf16" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch_dtype, device_map="auto"
    )
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, str(args.init_adapter)).merge_and_unload()
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model = model.eval()

    if args.split == "frozen_eval_2":
        rows, ent_maps = load_frozen_eval_2(args.data_dir, args.eval_dir)
    else:
        rows, ent_maps = verify_inputs(args.data_dir, args.eval_dir, "frozen_eval")

    report, pred_path = score_model_on_rows(
        model, tok, args.arm_name, args.split, rows, ent_maps, args.out_dir, env
    )
    rep_path = args.out_dir / f"step5_report_{args.arm_name}_{args.split}.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {rep_path} and {pred_path}")


if __name__ == "__main__":
    main()
