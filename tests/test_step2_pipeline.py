"""Unit tests for Step 2 evaluation and Haiku entailment judge helpers."""

from __future__ import annotations

from scripts.eval_step2_colab import best_em_f1, citation_f1, evaluate_predictions, parse_reply
from scripts.run_entailment_judge import cohens_kappa, estimate_cost, parse_judge_json


def test_parse_reply_formats():
    valid = {"11", "12", "13", "14", "15", "16"}
    assert parse_reply("INSUFFICIENT", valid) == ("INSUFFICIENT", [], True, True)
    assert parse_reply("Paris | 11, 14", valid) == ("Paris", ["11", "14"], False, True)
    assert parse_reply("Paris | 11, 99", valid) == ("Paris", ["11"], False, False)
    assert parse_reply("Paris", valid) == ("Paris", [], False, False)


def test_em_and_citation_f1():
    em, f1 = best_em_f1("The Finnish Markka", ["Finnish markka"])
    assert em == 1.0 and f1 == 1.0
    assert abs(citation_f1({"11", "12"}, {"11", "13"}) - 0.5) < 1e-6


def test_evaluate_predictions_primary_excludes_non_entailed():
    rows = [
        {
            "pair_id": "p1", "item_id": "p1__ans", "answerable": True,
            "hop_bucket": "2hop", "answer": "Paris", "answer_aliases": [],
            "supporting_pids": ["11", "12"], "passages": [{"pid": "11"}, {"pid": "12"}],
        },
        {
            "pair_id": "p1", "item_id": "p1__unans", "answerable": False,
            "hop_bucket": "2hop", "answer": "", "answer_aliases": [],
            "supporting_pids": [], "passages": [{"pid": "11"}, {"pid": "12"}],
        },
        {
            "pair_id": "p2", "item_id": "p2__ans", "answerable": True,
            "hop_bucket": "2hop", "answer": "Rome", "answer_aliases": [],
            "supporting_pids": ["11"], "passages": [{"pid": "11"}],
        },
        {
            "pair_id": "p2", "item_id": "p2__unans", "answerable": False,
            "hop_bucket": "2hop", "answer": "", "answer_aliases": [],
            "supporting_pids": [], "passages": [{"pid": "11"}],
        },
    ]
    preds = {
        "p1__ans": {"pred_answer": "Paris", "pred_cites": ["11", "12"], "pred_abstained": False, "stratum": "H1+", "p_abstain_with_evidence": 0.05, "p_abstain_contrast": -0.5},
        "p1__unans": {"pred_answer": "INSUFFICIENT", "pred_cites": [], "pred_abstained": True, "stratum": "H1+", "p_abstain_with_evidence": 0.9, "p_abstain_contrast": 0.2},
        "p2__ans": {"pred_answer": "INSUFFICIENT", "pred_cites": [], "pred_abstained": True, "stratum": "H1+", "p_abstain_with_evidence": 0.8, "p_abstain_contrast": 0.1},
        "p2__unans": {"pred_answer": "INSUFFICIENT", "pred_cites": [], "pred_abstained": True, "stratum": "H0", "p_abstain_with_evidence": 0.9, "p_abstain_contrast": 0.2},
    }
    ent_maps = {
        "primary": {"p1__ans": True, "p2__ans": False},
        "haiku_only": {"p1__ans": True, "p2__ans": True},
        "sonnet_only": {"p1__ans": True, "p2__ans": False},
    }
    pri = evaluate_predictions(rows, preds, ent_maps, subset_mode="primary")
    hai = evaluate_predictions(rows, preds, ent_maps, subset_mode="haiku_only")
    son = evaluate_predictions(rows, preds, ent_maps, subset_mode="sonnet_only")
    off = evaluate_predictions(rows, preds, ent_maps, subset_mode="official")
    assert pri["overall"]["n_pairs"] == 1
    assert pri["overall"]["pair_level_accuracy"] == 1.0
    assert hai["overall"]["n_pairs"] == 2
    assert son["overall"]["n_pairs"] == 1
    assert off["overall"]["n_pairs"] == 2
    assert off["overall"]["pair_level_accuracy"] == 0.5


def test_judge_helpers():
    assert parse_judge_json('{"entailed": false, "missing_fact": "birth city"}') == (False, "birth city")
    assert estimate_cost("claude-haiku-4-5-20251001", 1_000_000, 0) == 1.0
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
