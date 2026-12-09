#!/usr/bin/env python3
"""Score blinded 50-item MuSiQue noise audit judgments against the private key."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import string


def norm_ans(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packet",
        type=Path,
        default=Path("eval/musique_contrast/blind_audit_packet_50.json"),
    )
    parser.add_argument(
        "--judgments",
        type=Path,
        default=Path("eval/musique_contrast/blind_audit_judgments_50.json"),
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=Path("data/musique_contrast/blind_audit_key_50.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/musique_contrast/blind_audit_report_50.json"),
    )
    args = parser.parse_args()

    packet = json.loads(args.packet.read_text(encoding="utf-8"))
    judgments = {r["audit_id"]: r for r in json.loads(args.judgments.read_text(encoding="utf-8"))}
    key = {r["audit_id"]: r for r in json.loads(args.key.read_text(encoding="utf-8"))}

    if set(judgments.keys()) != {r["audit_id"] for r in packet}:
        raise ValueError("Judgment audit_ids do not match packet")

    discrepancies = []
    counts = Counter()
    by_split = Counter()

    for item in packet:
        aid = item["audit_id"]
        j = judgments[aid]
        k = key[aid]
        split = k["source_split"]
        gold_ans_flag = k["answerable"]
        pred_ans_flag = j["judge_answerable"]

        counts["total"] += 1
        by_split[f"{split}/total"] += 1

        # Classify label agreement
        if gold_ans_flag == pred_ans_flag:
            if gold_ans_flag:
                gold_answers = [k["answer"]] + k["answer_aliases"]
                ans_ok = any(
                    norm_ans(j["judge_answer"]) == norm_ans(a)
                    or norm_ans(a) in norm_ans(j["judge_answer"])
                    or norm_ans(j["judge_answer"]) in norm_ans(a)
                    for a in gold_answers
                    if norm_ans(a)
                )
                cite_ok = set(j["judge_supporting_pids"]) == set(k["supporting_pids"])
                if ans_ok and cite_ok and not j.get("label_issue"):
                    counts["clean"] += 1
                    by_split[f"{split}/clean"] += 1
                else:
                    issue = j.get("label_issue") or (
                        "citation_mismatch" if not cite_ok else "answer_mismatch"
                    )
                    counts[f"noise/{issue}"] += 1
                    by_split[f"{split}/noise"] += 1
                    discrepancies.append(
                        {
                            "audit_id": aid,
                            "source_split": split,
                            "item_id": k["item_id"],
                            "issue": issue,
                            "gold_answerable": gold_ans_flag,
                            "gold_answer": k["answer"],
                            "gold_pids": k["supporting_pids"],
                            "judge_answerable": pred_ans_flag,
                            "judge_answer": j["judge_answer"],
                            "judge_pids": j["judge_supporting_pids"],
                            "notes": j.get("notes", ""),
                        }
                    )
            else:
                if not j.get("label_issue"):
                    counts["clean"] += 1
                    by_split[f"{split}/clean"] += 1
                else:
                    issue = j["label_issue"]
                    counts[f"noise/{issue}"] += 1
                    by_split[f"{split}/noise"] += 1
                    discrepancies.append(
                        {
                            "audit_id": aid,
                            "source_split": split,
                            "item_id": k["item_id"],
                            "issue": issue,
                            "gold_answerable": gold_ans_flag,
                            "gold_pids": k["supporting_pids"],
                            "judge_answerable": pred_ans_flag,
                            "judge_pids": j["judge_supporting_pids"],
                            "notes": j.get("notes", ""),
                        }
                    )
        else:
            issue = "false_unanswerable" if not gold_ans_flag else "false_answerable"
            counts[f"noise/{issue}"] += 1
            by_split[f"{split}/noise"] += 1
            discrepancies.append(
                {
                    "audit_id": aid,
                    "source_split": split,
                    "item_id": k["item_id"],
                    "issue": issue,
                    "gold_answerable": gold_ans_flag,
                    "gold_answer": k["answer"],
                    "gold_pids": k["supporting_pids"],
                    "judge_answerable": pred_ans_flag,
                    "judge_answer": j["judge_answer"],
                    "judge_pids": j["judge_supporting_pids"],
                    "notes": j.get("notes", ""),
                }
            )

    n = counts["total"]
    noisy = n - counts["clean"]
    lo, hi = wilson_ci(noisy, n)
    report = {
        "n_audited": n,
        "clean_count": counts["clean"],
        "noisy_count": noisy,
        "noise_rate": round(noisy / n, 4),
        "noise_rate_wilson_95ci": [round(lo, 4), round(hi, 4)],
        "breakdown": dict(sorted(counts.items())),
        "by_split": dict(sorted(by_split.items())),
        "discrepancies": discrepancies,
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
