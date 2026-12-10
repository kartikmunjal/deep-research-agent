"""Unit tests for Step 3 dataset builders and paired promotion gate logic."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.train_step3_colab import build_dpo_pairs, build_sft_examples, paired_gate_check


def _sample_train_rows(n_pairs: int = 6) -> list[dict]:
    rows = []
    for i in range(n_pairs):
        pid = f"2hop__p{i}"
        passages = [{"pid": str(11 + j), "title": f"T{j}", "text": f"Body {j}"} for j in range(6)]
        rows.append({
            "pair_id": pid, "item_id": f"{pid}__ans", "answerable": True,
            "hop_bucket": "2hop", "question": f"Q{i}?", "answer": f"Ans{i}",
            "answer_aliases": [], "supporting_pids": ["11", "12"],
            "passages": passages, "target": f"Ans{i} | 11,12",
        })
        rows.append({
            "pair_id": pid, "item_id": f"{pid}__unans", "answerable": False,
            "hop_bucket": "2hop", "question": f"Q{i}?", "answer": "",
            "answer_aliases": [], "supporting_pids": [],
            "passages": passages, "target": "INSUFFICIENT",
        })
    return rows


def test_build_sft_examples_2_to_1_ratio():
    prereg = json.loads(Path("eval/musique_contrast/step3_prereg.json").read_text())
    prereg["arm_a_sft"]["n_train_pairs"] = 6
    prereg["arm_a_sft"]["n_unanswerable"] = 3
    ex = build_sft_examples(_sample_train_rows(6), prereg)
    assert sum(1 for e in ex if e["answerable"]) == 6
    assert sum(1 for e in ex if not e["answerable"]) == 3
    assert all(e["loss_weight"] == 0.25 for e in ex if not e["answerable"])


def test_build_dpo_pairs_balanced():
    prereg = json.loads(Path("eval/musique_contrast/step3_prereg.json").read_text())
    prereg["arm_b_dpo"]["n_train_pairs"] = 6
    prereg["arm_b_dpo"]["n_answerable_pairs"] = 3
    pairs = build_dpo_pairs(_sample_train_rows(6), prereg)
    assert len(pairs) == 6
    assert sum(1 for p in pairs if p["answerable"]) == 3
    assert all(p["rejected"] == "INSUFFICIENT" for p in pairs if p["answerable"])
    assert all(p["chosen"] == "INSUFFICIENT" for p in pairs if not p["answerable"])


def test_paired_gate_check_promotion(tmp_path: Path):
    rows = _sample_train_rows(4)
    ent_maps = {"primary": {f"2hop__p{i}__ans": True for i in range(4)}}
    arm_preds = tmp_path / "arm.jsonl"
    base_preds = tmp_path / "base.jsonl"
    arm_lines, base_lines = [], []
    for i in range(4):
        arm_lines.append(json.dumps({
            "item_id": f"2hop__p{i}__ans", "pred_answer": f"Ans{i}", "pred_cites": ["11", "12"],
            "pred_abstained": False, "stratum": "H1+",
        }))
        arm_lines.append(json.dumps({
            "item_id": f"2hop__p{i}__unans", "pred_answer": "INSUFFICIENT", "pred_cites": [],
            "pred_abstained": True, "stratum": "H1+",
        }))
        base_lines.append(json.dumps({
            "item_id": f"2hop__p{i}__ans", "pred_answer": "INSUFFICIENT", "pred_cites": [],
            "pred_abstained": True, "stratum": "H1+",
        }))
        base_lines.append(json.dumps({
            "item_id": f"2hop__p{i}__unans", "pred_answer": "INSUFFICIENT", "pred_cites": [],
            "pred_abstained": True, "stratum": "H1+",
        }))
    arm_preds.write_text("\n".join(arm_lines) + "\n")
    base_preds.write_text("\n".join(base_lines) + "\n")
    res = paired_gate_check(arm_preds, base_preds, rows, ent_maps, n_boot=200)
    assert res["gates"]["promoted"] is True
    assert res["pair_acc_diff"] == 1.0
