#!/usr/bin/env python3
"""Shortcut probe on dev_control: logistic regression predicting answerable vs unanswerable."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

import numpy as np


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "from", "as",
    "and", "or", "that", "which", "who", "whom", "whose", "what", "where",
    "when", "why", "how", "did", "do", "does", "had", "has", "have",
    "this", "these", "those", "it", "its", "into", "about", "than",
}


def tokenize_content(text: str) -> set[str]:
    text = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(c for c in text if not unicodedata.combining(c))
    tokens = re.findall(r"\w+", stripped)
    return {t for t in tokens if t not in STOPWORDS}


def norm_title(text: str) -> str:
    text = re.sub(r"\s*\([^()]+\)$", "", text)
    text = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", stripped))


def extract_question_entities(question: str) -> list[str]:
    """Extract capitalized entity spans and title-matched strings from the question."""
    # Capitalized sequences (skipping bare sentence-initial WH/aux word if single token)
    spans = re.findall(r"\b[A-Z][A-Za-z0-9'’-]*(?:\s+(?:of|the|de|la|del|da|and|&|[A-Z][A-Za-z0-9'’-]*))*\b", question)
    entities = []
    for i, sp in enumerate(spans):
        if i == 0 and sp.lower() in {"who", "what", "when", "where", "which", "why", "how", "in", "on", "at", "the", "a", "an"}:
            parts = sp.split()
            if len(parts) > 1:
                entities.append(" ".join(parts[1:]))
            continue
        entities.append(sp)
    return [norm_title(e) for e in entities if norm_title(e)]


def compute_features(row: dict) -> list[float]:
    q_tokens = tokenize_content(row["question"])
    q_norm = norm_title(row["question"])
    q_entities = extract_question_entities(row["question"])

    overlaps = []
    title_hits = 0
    for p in row["passages"]:
        p_tokens = tokenize_content(f"{p['title']} {p['text']}")
        denom = max(len(q_tokens), 1)
        overlaps.append(len(q_tokens & p_tokens) / denom)

        t_norm = norm_title(p["title"])
        if t_norm and (
            t_norm in q_norm
            or any(ent == t_norm or (len(ent) >= 4 and ent in t_norm) for ent in q_entities)
        ):
            title_hits += 1

    return [
        float(row["prompt_tokens"]),
        float(max(overlaps)),
        float(sum(overlaps) / len(overlaps)),
        float(title_hits),
    ]


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 300) -> np.ndarray:
    """Fit L2-regularized logistic regression (with bias column) via Newton-IRLS."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 0.0  # do not regularize intercept
    for _ in range(steps):
        z = np.clip(Xb @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xb.T @ (p - y) + reg @ w
        weights = p * (1.0 - p) + 1e-8
        H = (Xb.T * weights) @ Xb + reg
        step = np.linalg.solve(H, grad)
        w -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return w


def predict_logreg(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xb = np.hstack([np.ones((X.shape[0], 1)), X])
    z = np.clip(Xb @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y_true[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[sorted_y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/musique_contrast/dev_control.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("eval/musique_contrast/shortcut_probe_dev_control.json"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    X = np.array([compute_features(r) for r in rows], dtype=np.float64)
    y = np.array([1 if r["answerable"] else 0 for r in rows], dtype=np.float64)
    pair_ids = [r["pair_id"] for r in rows]

    unique_pairs = sorted(set(pair_ids))
    rng = np.random.default_rng(args.seed)
    shuffled_pairs = list(unique_pairs)
    rng.shuffle(shuffled_pairs)
    pair_to_fold = {pid: i % args.folds for i, pid in enumerate(shuffled_pairs)}
    fold_idx = np.array([pair_to_fold[pid] for pid in pair_ids])

    oof_preds = np.zeros(len(rows), dtype=np.float64)
    for k in range(args.folds):
        tr_mask = fold_idx != k
        va_mask = fold_idx == k
        mu = X[tr_mask].mean(axis=0)
        sd = np.where(X[tr_mask].std(axis=0) > 1e-8, X[tr_mask].std(axis=0), 1.0)
        X_tr = (X[tr_mask] - mu) / sd
        X_va = (X[va_mask] - mu) / sd
        w = fit_logreg(X_tr, y[tr_mask])
        oof_preds[va_mask] = predict_logreg(X_va, w)

    point_auroc = auroc(y, oof_preds)

    # Pair-clustered bootstrap CI
    pair_to_rows: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(pair_ids):
        pair_to_rows[pid].append(idx)
    pair_list = [pair_to_rows[pid] for pid in unique_pairs]
    boot_aurocs = []
    n_pairs = len(pair_list)
    for _ in range(args.bootstrap):
        sampled = rng.integers(0, n_pairs, size=n_pairs)
        idxs = [i for p_i in sampled for i in pair_list[p_i]]
        boot_aurocs.append(auroc(y[idxs], oof_preds[idxs]))
    ci_lo, ci_hi = np.percentile(boot_aurocs, [2.5, 97.5])

    # Individual feature AUROCs (descriptive)
    feat_names = ["prompt_tokens", "max_q_p_overlap", "mean_q_p_overlap", "entity_title_hits"]
    feat_aurocs = {name: round(auroc(y, X[:, j]), 4) for j, name in enumerate(feat_names)}

    report = {
        "split": str(args.input),
        "n_rows": len(rows),
        "n_pairs": len(unique_pairs),
        "n_trials": 1,
        "folds": args.folds,
        "features": feat_names,
        "oof_auroc": round(point_auroc, 4),
        "oof_auroc_bootstrap_95ci": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "gate_threshold": 0.65,
        "passed": bool(point_auroc <= 0.65),
        "single_feature_aurocs": feat_aurocs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
