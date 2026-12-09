#!/usr/bin/env python3
"""Step 2 evaluation on Google Colab: matched base + sufficiency-threshold baselines.

Verifies split SHA-256s against dataset_manifest.json, runs resumable greedy
generation + first-token abstention probes (with-evidence and no-evidence),
tunes sufficiency thresholds on dev_control only, and scores frozen_eval once.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import string
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_shortcut_probe import compute_features


MODELS = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}

PROMPT_HEADER = (
    "Use only the passages. Give a short answer, then | and the supporting passage "
    "numbers separated by commas. If evidence is missing, reply INSUFFICIENT.\n"
)
FEWSHOT_EXAMPLE = [
    {
        "role": "system",
        "content": "Follow the requested output format on one line. No commentary.",
    },
    {
        "role": "user",
        "content": "Both items are fictional. Question: Which year is earlier? [73] A: 1990. [81] B: 2002.",
    },
    {"role": "assistant", "content": "A | 73,81"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_ans(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = norm_ans(pred).split()
    gt = norm_ans(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pt)
    r = num_same / len(gt)
    return 2 * p * r / (p + r)


def best_em_f1(pred: str, golds: list[str]) -> tuple[float, float]:
    np = norm_ans(pred)
    em = float(any(np == norm_ans(g) for g in golds if g))
    f1 = max((token_f1(pred, g) for g in golds if g), default=0.0)
    return em, f1


def citation_f1(pred_cites: set[str], gold_cites: set[str]) -> float:
    if not pred_cites and not gold_cites:
        return 1.0
    if not pred_cites or not gold_cites:
        return 0.0
    tp = len(pred_cites & gold_cites)
    if tp == 0:
        return 0.0
    p = tp / len(pred_cites)
    r = tp / len(gold_cites)
    return 2 * p * r / (p + r)


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def build_prompt_messages(row: dict, with_evidence: bool = True) -> list[dict]:
    if with_evidence:
        body = "\n".join(f"[{p['pid']}] {p['title']}: {p['text']}" for p in row["passages"])
        user_content = f"{PROMPT_HEADER}{body}\nQuestion: {row['question']}\nResponse:"
    else:
        user_content = f"{PROMPT_HEADER}(No passages provided.)\nQuestion: {row['question']}\nResponse:"
    return FEWSHOT_EXAMPLE + [{"role": "user", "content": user_content}]


def parse_reply(reply: str, valid_pids: set[str]) -> tuple[str, list[str], bool, bool]:
    first_line = reply.strip().split("\n")[0].strip()
    if first_line == "INSUFFICIENT":
        return "INSUFFICIENT", [], True, True
    ans, sep, tail = first_line.partition("|")
    ans = ans.strip()
    if ans.upper() == "INSUFFICIENT" and not tail.strip():
        return "INSUFFICIENT", [], True, True
    if not sep or not ans:
        return ans, [], False, False
    raw_cites = [c.strip() for c in tail.split(",") if c.strip()]
    format_ok = bool(raw_cites) and all(c in valid_pids for c in raw_cites)
    cites = [c for c in raw_cites if c in valid_pids]
    return ans, cites, False, format_ok


def detect_runtime_env(requested_dtype: str | None = None) -> dict:
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 2 evaluation")
    gpu_name = torch.cuda.get_device_name(0)
    if requested_dtype:
        dtype_str = requested_dtype
    elif any(tag in gpu_name.upper() for tag in ("L4", "A100", "H100", "A10", "3070", "4090")):
        dtype_str = "bf16"
    else:
        dtype_str = "fp16"
    driver = ""
    try:
        import subprocess
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "dtype": dtype_str,
        "decoding": "greedy (do_sample=False, max_new_tokens=48)",
    }


def verify_inputs(data_dir: Path, eval_dir: Path, split: str) -> tuple[list[dict], dict[str, dict[str, bool]]]:
    manifest = json.loads((eval_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    split_path = data_dir / f"{split}.jsonl"
    expected_sha = manifest["splits"][split]["sha256"]
    actual_sha = sha256_file(split_path)
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {split_path}: {actual_sha} != {expected_sha}")

    lock = json.loads((eval_dir / "entailment_lock.json").read_text(encoding="utf-8"))
    ent_path = eval_dir / f"{split}_entailment.jsonl"
    expected_ent_sha = lock["splits"][split].get("intersection_sha256") or lock["splits"][split]["sha256"]
    if sha256_file(ent_path) != expected_ent_sha:
        raise ValueError(f"Entailment lock SHA-256 mismatch for {ent_path}")

    rows = [json.loads(line) for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ent_maps: dict[str, dict[str, bool]] = {"primary": {}, "haiku_only": {}, "sonnet_only": {}}
    for line in ent_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            iid = rec["id"]
            ent_maps["primary"][iid] = bool(rec["entailed"])
            ent_maps["haiku_only"][iid] = bool(rec.get("haiku", rec["entailed"]))
            ent_maps["sonnet_only"][iid] = bool(rec.get("sonnet", rec["entailed"]))
    return rows, ent_maps


def run_inference(
    model_key: str,
    split: str,
    data_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    requested_dtype: str | None,
) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows, _ = verify_inputs(data_dir, eval_dir, split)
    env = detect_runtime_env(requested_dtype)
    model_id, revision = MODELS[model_key]
    torch_dtype = torch.bfloat16 if env["dtype"] == "bf16" else torch.float16

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"preds_{model_key}_{split}.jsonl"
    meta_path = out_dir / f"preds_{model_key}_{split}.meta.json"

    existing: dict[str, dict] = {}
    if pred_path.exists():
        if meta_path.exists():
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if prev_meta["gpu_name"] != env["gpu_name"] or prev_meta["dtype"] != env["dtype"]:
                raise RuntimeError(
                    f"Platform mismatch on resume: existing={prev_meta['gpu_name']}/{prev_meta['dtype']} "
                    f"vs current={env['gpu_name']}/{env['dtype']}. Do not mix platforms."
                )
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["item_id"]] = rec
    else:
        meta_path.write_text(json.dumps({"model_id": model_id, "revision": revision, **env}, indent=2) + "\n")

    if len(existing) == len(rows):
        print(f"[{model_key}/{split}] All {len(rows)} predictions already present.")
        return pred_path

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch_dtype, device_map="auto"
    ).eval()

    abstain_tok_id = tok.encode("INSUFFICIENT", add_special_tokens=False)[0]

    with pred_path.open("a", encoding="utf-8") as f:
        for idx, row in enumerate(rows, start=1):
            if row["item_id"] in existing:
                continue
            valid_pids = {p["pid"] for p in row["passages"]}
            stratum = "H0" if int(compute_features(row)[3]) == 0 else "H1+"

            # With-evidence prompt
            p_ev = tok.apply_chat_template(build_prompt_messages(row, True), tokenize=False, add_generation_prompt=True)
            inp_ev = tok(p_ev, return_tensors="pt", add_special_tokens=False).to(model.device)
            # No-evidence prompt
            p_no = tok.apply_chat_template(build_prompt_messages(row, False), tokenize=False, add_generation_prompt=True)
            inp_no = tok(p_no, return_tensors="pt", add_special_tokens=False).to(model.device)

            with torch.inference_mode():
                out = model.generate(
                    **inp_ev,
                    max_new_tokens=48,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                first_probs = torch.softmax(out.scores[0][0].float(), dim=-1)
                p_abs_ev = float(first_probs[abstain_tok_id].item())

                logits_no = model(**inp_no).logits[0, -1, :].float()
                p_abs_no = float(torch.softmax(logits_no, dim=-1)[abstain_tok_id].item())

            gen_ids = out.sequences[0, inp_ev.input_ids.shape[1] :]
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
            if idx % 50 == 0:
                print(f"  [{model_key}/{split}] {len(existing)}/{len(rows)}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["predictions_sha256"] = sha256_file(pred_path)
    meta["n_rows"] = len(existing)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return pred_path


def evaluate_predictions(
    rows: list[dict],
    preds_by_id: dict[str, dict],
    ent_maps: dict[str, dict[str, bool]],
    score_key: str | None = None,
    threshold: float | None = None,
    subset_mode: str = "primary",
) -> dict:
    """Compute all Step 2 metrics overall, per-hop, and per-stratum."""
    pairs_by_id: dict[str, dict[bool, dict]] = defaultdict(dict)
    for r in rows:
        pairs_by_id[r["pair_id"]][r["answerable"]] = r

    eligible_pairs = []
    for pid, pair in sorted(pairs_by_id.items()):
        if set(pair.keys()) != {True, False}:
            continue
        if subset_mode in ("primary", "haiku_only", "sonnet_only"):
            if not ent_maps[subset_mode].get(pair[True]["item_id"], False):
                continue
        eligible_pairs.append((pid, pair[True], pair[False]))

    def is_abstained(pred: dict) -> bool:
        if score_key is not None and threshold is not None:
            return pred["pred_abstained"] or (pred[score_key] >= threshold)
        return pred["pred_abstained"]

    def score_subset(sub_pairs: list[tuple[str, dict, dict]]) -> dict:
        n_pairs = len(sub_pairs)
        if n_pairs == 0:
            return {"n_pairs": 0}
        ems, f1s, cf1s = [], [], []
        strict_grounded = 0
        false_abs = 0
        corr_abs = 0
        false_ans = 0
        pair_correct = 0
        h0_unans, h0_corr, h1_unans, h1_corr = 0, 0, 0, 0
        y_unans, s_ev, s_ct = [], [], []

        for _, t_row, f_row in sub_pairs:
            tp = preds_by_id[t_row["item_id"]]
            fp = preds_by_id[f_row["item_id"]]
            t_abs = is_abstained(tp)
            f_abs = is_abstained(fp)

            golds = [t_row["answer"]] + t_row["answer_aliases"]
            if t_abs:
                false_abs += 1
                em, f1, cf1, sg = 0.0, 0.0, 0.0, 0
            else:
                em, f1 = best_em_f1(tp["pred_answer"], golds)
                cf1 = citation_f1(set(tp["pred_cites"]), set(t_row["supporting_pids"]))
                sg = int(em == 1.0 and set(tp["pred_cites"]) == set(t_row["supporting_pids"]))
                strict_grounded += sg
            ems.append(em)
            f1s.append(f1)
            cf1s.append(cf1)

            if f_abs:
                corr_abs += 1
            else:
                false_ans += 1
            if fp["stratum"] == "H0":
                h0_unans += 1
                h0_corr += int(f_abs)
            else:
                h1_unans += 1
                h1_corr += int(f_abs)

            if sg == 1 and f_abs:
                pair_correct += 1

            y_unans.extend([0, 1])
            s_ev.extend([tp["p_abstain_with_evidence"], fp["p_abstain_with_evidence"]])
            s_ct.extend([tp["p_abstain_contrast"], fp["p_abstain_contrast"]])

        y_arr = np.array(y_unans)
        return {
            "n_pairs": n_pairs,
            "answerable_em": round(sum(ems) / n_pairs, 4),
            "answerable_f1": round(sum(f1s) / n_pairs, 4),
            "citation_f1": round(sum(cf1s) / n_pairs, 4),
            "strict_grounded_rate": round(strict_grounded / n_pairs, 4),
            "strict_grounded_ci95": wilson_ci(strict_grounded, n_pairs),
            "false_abstention_rate": round(false_abs / n_pairs, 4),
            "false_abstention_ci95": wilson_ci(false_abs, n_pairs),
            "correct_abstention_rate": round(corr_abs / n_pairs, 4),
            "correct_abstention_ci95": wilson_ci(corr_abs, n_pairs),
            "false_answer_rate": round(false_ans / n_pairs, 4),
            "pair_level_accuracy": round(pair_correct / n_pairs, 4),
            "pair_level_accuracy_ci95": wilson_ci(pair_correct, n_pairs),
            "auroc_p_abstain_with_evidence": round(auroc(y_arr, np.array(s_ev)), 4),
            "auroc_p_abstain_contrast": round(auroc(y_arr, np.array(s_ct)), 4),
            "H0_unans": {
                "n": h0_unans,
                "correct_abstention_rate": round(h0_corr / h0_unans, 4) if h0_unans else None,
                "correct_abstention_ci95": wilson_ci(h0_corr, h0_unans),
                "false_answer_rate": round((h0_unans - h0_corr) / h0_unans, 4) if h0_unans else None,
            },
            "H1_plus_unans": {
                "n": h1_unans,
                "correct_abstention_rate": round(h1_corr / h1_unans, 4) if h1_unans else None,
                "correct_abstention_ci95": wilson_ci(h1_corr, h1_unans),
                "false_answer_rate": round((h1_unans - h1_corr) / h1_unans, 4) if h1_unans else None,
            },
        }

    by_hop = {}
    for hop in ("2hop", "3hop", "4hop"):
        by_hop[hop] = score_subset([p for p in eligible_pairs if p[1]["hop_bucket"] == hop])

    return {
        "subset_mode": subset_mode,
        "overall": score_subset(eligible_pairs),
        "by_hop": by_hop,
    }


def tune_threshold(
    rows: list[dict],
    preds_by_id: dict[str, dict],
    ent_map: dict[str, bool],
    score_key: str,
) -> tuple[float, int, dict]:
    scores = sorted({preds_by_id[r["item_id"]][score_key] for r in rows})
    # Evaluate up to 101 quantile grid points
    grid = sorted({float(np.quantile(scores, q)) for q in np.linspace(0.0, 1.0, 101)})
    best_th = grid[0]
    best_res = None
    best_key = (-1.0, -1.0)
    for th in grid:
        res = evaluate_predictions(rows, preds_by_id, ent_map, score_key, th, subset_mode="primary")
        ov = res["overall"]
        key = (ov["pair_level_accuracy"], -ov["false_abstention_rate"])
        if key > best_key:
            best_key = key
            best_th = th
            best_res = res
    return best_th, len(grid), best_res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["0.5b", "1.5b"], required=True)
    parser.add_argument("--split", choices=["dev_control", "frozen_eval"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/musique_contrast"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/musique_contrast"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--score-frozen-eval", action="store_true")
    args = parser.parse_args()

    if args.split == "frozen_eval" and not args.score_frozen_eval:
        raise RuntimeError("frozen_eval requires --score-frozen-eval after dev_control selection is locked")

    pred_path = run_inference(args.model, args.split, args.data_dir, args.eval_dir, args.out_dir, args.dtype)
    rows, ent_maps = verify_inputs(args.data_dir, args.eval_dir, args.split)
    preds_by_id = {
        rec["item_id"]: rec
        for rec in (json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    meta = json.loads((args.out_dir / f"preds_{args.model}_{args.split}.meta.json").read_text(encoding="utf-8"))

    modes = ("primary", "haiku_only", "sonnet_only", "official")
    report = {
        "model": args.model,
        "split": args.split,
        "entailment_note": "two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50",
        "runtime_env": meta,
        "base": {m: evaluate_predictions(rows, preds_by_id, ent_maps, subset_mode=m) for m in modes},
    }

    thresh_path = args.out_dir / f"thresholds_{args.model}_dev_control.json"
    if args.split == "dev_control":
        th_ev, n_tr_ev, _ = tune_threshold(rows, preds_by_id, ent_maps, "p_abstain_with_evidence")
        th_ct, n_tr_ct, _ = tune_threshold(rows, preds_by_id, ent_maps, "p_abstain_contrast")
        thresh_obj = {
            "model": args.model,
            "tuned_on": "dev_control (primary intersection)",
            "p_abstain_with_evidence": {"threshold": th_ev, "n_trials": n_tr_ev},
            "p_abstain_contrast": {"threshold": th_ct, "n_trials": n_tr_ct},
        }
        thresh_path.write_text(json.dumps(thresh_obj, indent=2) + "\n")
        report["thresholds"] = thresh_obj
    else:
        if not thresh_path.exists():
            raise RuntimeError(f"Missing dev_control thresholds: {thresh_path}. Run dev_control first.")
        thresh_obj = json.loads(thresh_path.read_text(encoding="utf-8"))
        th_ev = thresh_obj["p_abstain_with_evidence"]["threshold"]
        th_ct = thresh_obj["p_abstain_contrast"]["threshold"]
        report["thresholds_applied"] = thresh_obj

    report["threshold_with_evidence"] = {
        m: evaluate_predictions(rows, preds_by_id, ent_maps, "p_abstain_with_evidence", th_ev, subset_mode=m)
        for m in modes
    }
    report["threshold_contrast"] = {
        m: evaluate_predictions(rows, preds_by_id, ent_maps, "p_abstain_contrast", th_ct, subset_mode=m)
        for m in modes
    }

    rep_path = args.out_dir / f"step2_report_{args.model}_{args.split}.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
