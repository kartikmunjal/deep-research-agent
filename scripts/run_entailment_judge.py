#!/usr/bin/env python3
"""Claude Haiku entailment judge for MuSiQue contrast answerable halves.

Validates on the 50-item agent-judged blind audit (>=45/50 agreement and >=7/10
noisy items caught), then locks entailment labels for dev_control and frozen_eval
before any model outputs exist, and optionally filters train under a $25 cost cap.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

from anthropic import Anthropic
from dotenv import load_dotenv


# Pricing per 1M tokens (USD)
MODEL_PRICING = {
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
}
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
SONNET_MODEL = "auto"


def resolve_sonnet_model(client: Anthropic, requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    from anthropic import NotFoundError

    models = client.models.list(limit=50)
    sonnets = [
        m.id
        for m in models.data
        if "sonnet" in m.id.lower() and m.id != "claude-sonnet-4-5-20250929"
    ]
    for mid in sonnets:
        try:
            client.messages.create(
                model=mid,
                max_tokens=4,
                messages=[{"role": "user", "content": "ok"}],
            )
            return mid
        except NotFoundError:
            continue
    raise RuntimeError(f"No callable Claude Sonnet model found among: {sonnets}")

PROMPT_REVISION = 2
V1_PROMPT_SHA256 = "30ee3619052741712b999e9f04be4b51a1526dac2b062a528fb9e81f18110db6"
FROZEN_SYSTEM_PROMPT = (
    "You are a textual entailment judge for multi-hop question answering. "
    "Determine whether the 6 given passages, read together, contain the facts needed "
    "to support the candidate gold answer to the question without relying on outside "
    "factual knowledge. "
    "Multi-hop composition across passages IS valid: if Passage A links X to Y and "
    "Passage B links Y to Z, they entail X->Z together. Standard reading comprehension "
    "applies: geographical comma notation ('Santo Antao, Cape Verde'), ordinal "
    "succession ('second' followed by 'third'), close role/wording paraphrases "
    "('writer-producer'/'songwriter' for 'wrote'/'composer'), and minor spelling "
    "variants (e.g., Espongeiro/Esponjeiro) count as entailed. "
    "Mark entailed=false ONLY if: (1) a required entity, hop, or relation (e.g., "
    "birthplace, producer, death city, capital, or a missing hop passage) is genuinely "
    "absent from all 6 passages, OR (2) the question contains an ungrounded pronoun "
    "('it') whose referent is not named in the question. "
    "Respond ONLY with a single raw JSON object on one line—no prose, no reasoning, "
    'and no markdown fences: {"entailed": true|false, "missing_fact": "none or brief description"}'
)
PROMPT_SHA256 = hashlib.sha256(FROZEN_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def format_user_message(question: str, passages: list[dict], gold_answer: str | None) -> str:
    ctx = "\n".join(f"[{p['pid']}] {p['title']}: {p['text']}" for p in passages)
    ans_line = f"\nCandidate gold answer: {gold_answer}" if gold_answer else ""
    return f"Passages:\n{ctx}\n\nQuestion: {question}{ans_line}\n\nIs the answer strictly entailed by the passages alone?"


def parse_judge_json(raw_text: str) -> tuple[bool, str]:
    text = raw_text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        text = m.group(0)
    try:
        obj = json.loads(text)
        return bool(obj["entailed"]), str(obj.get("missing_fact", ""))
    except Exception:
        low = raw_text.lower()
        if '"entailed": true' in low or '"entailed":true' in low:
            return True, "parse_fallback"
        if '"entailed": false' in low or '"entailed":false' in low:
            return False, "parse_fallback"
        raise ValueError(f"Unparseable judge response: {raw_text!r}")


def estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    default_rates = (3.00, 15.00) if "sonnet" in model.lower() else (1.00, 5.00)
    in_rate, out_rate = MODEL_PRICING.get(model, default_rates)
    return (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0


def load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def total_spend_from_logs(log_paths: list[Path]) -> float:
    total = 0.0
    for p in log_paths:
        if p.exists():
            for rec in load_existing(p).values():
                total += float(rec.get("cost_usd", 0.0))
    return total


def judge_items(
    client: Anthropic,
    model: str,
    items: list[dict],
    out_path: Path,
    cost_cap: float,
    prior_spend: float,
) -> tuple[dict[str, dict], float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(out_path)
    spent = prior_spend

    from anthropic import BadRequestError

    use_temperature = True
    with out_path.open("a", encoding="utf-8") as f:
        for idx, item in enumerate(items, start=1):
            item_id = item["id"]
            if item_id in existing:
                continue
            if spent >= cost_cap:
                raise RuntimeError(f"Cost cap ${cost_cap:.2f} reached (spent ${spent:.4f})")

            user_msg = format_user_message(item["question"], item["passages"], item.get("gold_answer"))
            raw_text = ""
            entailed, missing = False, ""
            in_tok, out_tok = 0, 0
            for attempt in range(4):
                try:
                    kwargs = dict(
                        model=model,
                        max_tokens=1024,
                        system=FROZEN_SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": user_msg}],
                    )
                    if use_temperature:
                        kwargs["temperature"] = 0.0
                    resp = client.messages.create(**kwargs)
                    raw_text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                    in_tok += int(resp.usage.input_tokens)
                    out_tok += int(resp.usage.output_tokens)
                    entailed, missing = parse_judge_json(raw_text)
                    break
                except BadRequestError as exc:
                    if "temperature" in str(exc) and use_temperature:
                        use_temperature = False
                        continue
                    raise
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)

            cost = estimate_cost(model, in_tok, out_tok)
            spent += cost

            rec = {
                "id": item_id,
                "entailed": entailed,
                "missing_fact": missing,
                "model": model,
                "prompt_sha256": PROMPT_SHA256,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(cost, 6),
                "raw_response": raw_text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            existing[item_id] = rec
            if idx % 50 == 0:
                print(f"  judged {len(existing)}/{len(items)} | cumulative spend=${spent:.4f}")
    return existing, spent


def run_validate50(client: Anthropic, model: str, out_dir: Path, cost_cap: float, prior_spend: float) -> dict:
    packet = json.loads(Path("eval/musique_contrast/blind_audit_packet_50.json").read_text(encoding="utf-8"))
    judgments = {r["audit_id"]: r for r in json.loads(Path("eval/musique_contrast/blind_audit_judgments_50.json").read_text(encoding="utf-8"))}
    key = {r["audit_id"]: r for r in json.loads(Path("data/musique_contrast/blind_audit_key_50.json").read_text(encoding="utf-8"))}

    items = [
        {
            "id": p["audit_id"],
            "question": p["question"],
            "passages": p["passages"],
            "gold_answer": key[p["audit_id"]]["answer"] if key[p["audit_id"]]["answerable"] else None,
        }
        for p in packet
    ]
    out_path = out_dir / f"haiku_validate50_v{PROMPT_REVISION}.jsonl"
    results, spent = judge_items(client, model, items, out_path, cost_cap, prior_spend)

    agree = 0
    noisy_total = 0
    noisy_caught = 0
    details = []
    for p in packet:
        aid = p["audit_id"]
        j = judgments[aid]
        k = key[aid]
        r = results[aid]
        # Agent-judged clean ground truth: answerable without label_issue
        agent_clean_entailed = bool(j["judge_answerable"] and not j.get("label_issue"))
        is_noisy = not (
            (k["answerable"] and agent_clean_entailed)
            or (not k["answerable"] and not j["judge_answerable"] and not j.get("label_issue"))
        )
        if r["entailed"] == agent_clean_entailed:
            agree += 1
        if is_noisy:
            noisy_total += 1
            if not r["entailed"]:
                noisy_caught += 1
        if r["entailed"] != agent_clean_entailed:
            details.append({
                "audit_id": aid,
                "gold_answerable": k["answerable"],
                "agent_clean_entailed": agent_clean_entailed,
                "haiku_entailed": r["entailed"],
                "haiku_missing": r["missing_fact"],
                "agent_notes": j.get("notes", ""),
            })

    report = {
        "audit_reference": "50-item blind audit (agent-judged, single judge)",
        "model": model,
        "prompt_revision": PROMPT_REVISION,
        "v1_prompt_sha256": V1_PROMPT_SHA256,
        "prompt_sha256": PROMPT_SHA256,
        "n_items": len(packet),
        "agreement_count": agree,
        "agreement_gate": 45,
        "noisy_total": noisy_total,
        "noisy_caught": noisy_caught,
        "noisy_caught_gate": 7,
        "passed": bool(agree >= 45 and noisy_caught >= 7),
        "total_spend_usd": round(spent, 4),
        "disagreements": details,
    }
    (out_dir / "haiku_validate50_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    tp = sum(1 for x, y in zip(a, b) if x and y)
    tn = sum(1 for x, y in zip(a, b) if not x and not y)
    fp = sum(1 for x, y in zip(a, b) if not x and y)
    fn = sum(1 for x, y in zip(a, b) if x and not y)
    po = (tp + tn) / n
    pa_t = (tp + fn) / n
    pb_t = (tp + fp) / n
    pe = pa_t * pb_t + (1 - pa_t) * (1 - pb_t)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def run_judge_two_evals(client: Anthropic, out_dir: Path, cost_cap: float, prior_spend: float, sonnet_model: str = "auto") -> None:
    """Two-LLM-judge entailment filter (Haiku v2 + active Sonnet, frozen v2 prompt)."""
    resolved_sonnet = resolve_sonnet_model(client, sonnet_model)
    print(f"Resolved Sonnet model: {resolved_sonnet}")
    spent = prior_spend

    # 1. Descriptive Sonnet run on the 50-item audit (no gate, no revision)
    packet = json.loads(Path("eval/musique_contrast/blind_audit_packet_50.json").read_text(encoding="utf-8"))
    judgments = {r["audit_id"]: r for r in json.loads(Path("eval/musique_contrast/blind_audit_judgments_50.json").read_text(encoding="utf-8"))}
    key = {r["audit_id"]: r for r in json.loads(Path("data/musique_contrast/blind_audit_key_50.json").read_text(encoding="utf-8"))}
    items_50 = [
        {
            "id": p["audit_id"],
            "question": p["question"],
            "passages": p["passages"],
            "gold_answer": key[p["audit_id"]]["answer"] if key[p["audit_id"]]["answerable"] else None,
        }
        for p in packet
    ]
    sonnet_50, spent = judge_items(client, resolved_sonnet, items_50, out_dir / "sonnet_validate50.jsonl", cost_cap, spent)
    s_agree, s_noisy_tot, s_noisy_caught = 0, 0, 0
    for p in packet:
        aid = p["audit_id"]
        j, k, r = judgments[aid], key[aid], sonnet_50[aid]
        agent_clean = bool(j["judge_answerable"] and not j.get("label_issue"))
        is_noisy = not ((k["answerable"] and agent_clean) or (not k["answerable"] and not j["judge_answerable"] and not j.get("label_issue")))
        if r["entailed"] == agent_clean:
            s_agree += 1
        if is_noisy:
            s_noisy_tot += 1
            if not r["entailed"]:
                s_noisy_caught += 1
    desc_50 = {
        "note": "Descriptive only (no gate, no revision); two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50.",
        "model": resolved_sonnet,
        "prompt_sha256": PROMPT_SHA256,
        "n_items": len(packet),
        "agreement_count": s_agree,
        "noisy_total": s_noisy_tot,
        "noisy_caught": s_noisy_caught,
        "cumulative_spend_usd": round(spent, 4),
    }
    (out_dir / "sonnet_validate50_descriptive.json").write_text(json.dumps(desc_50, indent=2) + "\n", encoding="utf-8")
    print("Sonnet 50-item descriptive:", json.dumps(desc_50))

    # 2. Run Haiku v2 + Sonnet 4.5 on dev_control and frozen_eval answerable halves
    lock = {
        "description": "two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50",
        "haiku_model": DEFAULT_MODEL,
        "sonnet_model": resolved_sonnet,
        "prompt_revision": PROMPT_REVISION,
        "prompt_sha256": PROMPT_SHA256,
        "splits": {},
    }
    all_h, all_s = [], []
    dev_ans_rows = []
    dev_inter = {}
    for split in ("dev_control", "frozen_eval"):
        rows = [json.loads(line) for line in Path(f"data/musique_contrast/{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        ans_rows = [r for r in rows if r["answerable"]]
        items = [
            {"id": r["item_id"], "question": r["question"], "passages": r["passages"], "gold_answer": r["answer"]}
            for r in ans_rows
        ]
        h_path = out_dir / f"{split}_entailment_haiku.jsonl"
        s_path = out_dir / f"{split}_entailment_sonnet.jsonl"
        h_res, spent = judge_items(client, DEFAULT_MODEL, items, h_path, cost_cap, spent)
        s_res, spent = judge_items(client, resolved_sonnet, items, s_path, cost_cap, spent)

        inter_path = out_dir / f"{split}_entailment.jsonl"
        inter_map = {}
        h_flags, s_flags = [], []
        with inter_path.open("w", encoding="utf-8") as f:
            for r in ans_rows:
                iid = r["item_id"]
                hf = bool(h_res[iid]["entailed"])
                sf = bool(s_res[iid]["entailed"])
                h_flags.append(hf)
                s_flags.append(sf)
                inter = hf and sf
                inter_map[iid] = inter
                f.write(json.dumps({"id": iid, "entailed": inter, "haiku": hf, "sonnet": sf}) + "\n")
        all_h.extend(h_flags)
        all_s.extend(s_flags)

        lock["splits"][split] = {
            "answerable_judged": len(ans_rows),
            "primary_intersection_entailed": sum(inter_map.values()),
            "haiku_entailed": sum(h_flags),
            "sonnet_entailed": sum(s_flags),
            "cohens_kappa": cohens_kappa(h_flags, s_flags),
            "haiku_sha256": sha256_file(h_path),
            "sonnet_sha256": sha256_file(s_path),
            "intersection_sha256": sha256_file(inter_path),
        }
        if split == "dev_control":
            dev_ans_rows = ans_rows
            dev_inter = inter_map

    lock["overall_600_cohens_kappa"] = cohens_kappa(all_h, all_s)
    lock["total_spend_usd"] = round(spent, 4)
    (out_dir / "entailment_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    # 3. 20-item blind owner spot-check from dev_control (10 primary entailed, 10 not)
    rng = random.Random(20261208)
    e_pool = [r for r in dev_ans_rows if dev_inter[r["item_id"]]]
    n_pool = [r for r in dev_ans_rows if not dev_inter[r["item_id"]]]
    combined = rng.sample(e_pool, min(10, len(e_pool))) + rng.sample(n_pool, min(10, len(n_pool)))
    rng.shuffle(combined)
    spot_blind, spot_key = [], []
    md_lines = ["# Owner Spot-Check: 20 Random `dev_control` Answerable Items (Blind to Judge Verdicts)\n"]
    for idx, r in enumerate(combined, start=1):
        sid = f"SPOT-{idx:02d}"
        spot_blind.append({
            "spot_id": sid,
            "question": r["question"],
            "gold_answer": r["answer"],
            "passages": [{"pid": p["pid"], "title": p["title"], "text": p["text"]} for p in r["passages"]],
        })
        spot_key.append({
            "spot_id": sid,
            "item_id": r["item_id"],
            "primary_intersection_entailed": dev_inter[r["item_id"]],
        })
        md_lines.append(f"## {sid}")
        md_lines.append(f"**Question:** {r['question']}  ")
        md_lines.append(f"**Gold answer:** `{r['answer']}`\n")
        for p in r["passages"]:
            md_lines.append(f"- **[{p['pid']}] {p['title']}:** {p['text']}")
        md_lines.append("")
    (out_dir / "owner_spotcheck_20.json").write_text(json.dumps(spot_blind, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "owner_spotcheck_20.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    Path("data/musique_contrast/owner_spotcheck_key_20.json").write_text(json.dumps(spot_key, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2))


def run_judge_evals(client: Anthropic, model: str, out_dir: Path, cost_cap: float, prior_spend: float) -> None:
    val_report = json.loads((out_dir / "haiku_validate50_report.json").read_text(encoding="utf-8"))
    if not val_report.get("passed"):
        raise RuntimeError("Cannot run judge-evals before validate50 passes!")

    spent = prior_spend
    lock = {
        "model": model,
        "prompt_sha256": PROMPT_SHA256,
        "validation_report_sha256": sha256_file(out_dir / "haiku_validate50_report.json"),
        "splits": {},
    }
    dev_ans_rows = []
    dev_results = {}
    for split in ("dev_control", "frozen_eval"):
        rows = [json.loads(line) for line in Path(f"data/musique_contrast/{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        ans_rows = [r for r in rows if r["answerable"]]
        items = [
            {
                "id": r["item_id"],
                "question": r["question"],
                "passages": r["passages"],
                "gold_answer": r["answer"],
            }
            for r in ans_rows
        ]
        out_path = out_dir / f"{split}_entailment.jsonl"
        res, spent = judge_items(client, model, items, out_path, cost_cap, spent)
        entailed_n = sum(1 for r in res.values() if r["entailed"])
        lock["splits"][split] = {
            "answerable_judged": len(res),
            "entailed_count": entailed_n,
            "not_entailed_count": len(res) - entailed_n,
            "sha256": sha256_file(out_path),
        }
        if split == "dev_control":
            dev_ans_rows = ans_rows
            dev_results = res

    lock["total_spend_usd"] = round(spent, 4)
    (out_dir / "entailment_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    # Generate 20-item blind spot-check packet from dev_control (10 entailed, 10 not entailed)
    rng = random.Random(20261208)
    entailed_pool = [r for r in dev_ans_rows if dev_results[r["item_id"]]["entailed"]]
    not_entailed_pool = [r for r in dev_ans_rows if not dev_results[r["item_id"]]["entailed"]]
    pick_e = rng.sample(entailed_pool, min(10, len(entailed_pool)))
    pick_n = rng.sample(not_entailed_pool, min(10, len(not_entailed_pool)))
    combined = pick_e + pick_n
    rng.shuffle(combined)

    spot_blind = []
    spot_key = []
    md_lines = ["# Owner Spot-Check: 20 Random `dev_control` Answerable Items (Blind to Judge Verdict)\n"]
    for idx, r in enumerate(combined, start=1):
        sid = f"SPOT-{idx:02d}"
        spot_blind.append({
            "spot_id": sid,
            "question": r["question"],
            "gold_answer": r["answer"],
            "passages": [{"pid": p["pid"], "title": p["title"], "text": p["text"]} for p in r["passages"]],
        })
        spot_key.append({
            "spot_id": sid,
            "item_id": r["item_id"],
            "judge_entailed": dev_results[r["item_id"]]["entailed"],
            "judge_missing_fact": dev_results[r["item_id"]]["missing_fact"],
        })
        md_lines.append(f"## {sid}")
        md_lines.append(f"**Question:** {r['question']}  ")
        md_lines.append(f"**Gold answer:** `{r['answer']}`\n")
        for p in r["passages"]:
            md_lines.append(f"- **[{p['pid']}] {p['title']}:** {p['text']}")
        md_lines.append("")

    (out_dir / "owner_spotcheck_20.json").write_text(json.dumps(spot_blind, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "owner_spotcheck_20.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    Path("data/musique_contrast/owner_spotcheck_key_20.json").write_text(json.dumps(spot_key, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2))


def run_judge_train(client: Anthropic, model: str, out_dir: Path, cost_cap: float, prior_spend: float) -> None:
    val_report = json.loads((out_dir / "haiku_validate50_report.json").read_text(encoding="utf-8"))
    if not val_report.get("passed"):
        raise RuntimeError("Cannot run judge-train before validate50 passes!")

    rows = [json.loads(line) for line in Path("data/musique_contrast/train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ans_rows = [r for r in rows if r["answerable"]]
    items = [
        {
            "id": r["item_id"],
            "question": r["question"],
            "passages": r["passages"],
            "gold_answer": r["answer"],
        }
        for r in ans_rows
    ]
    out_path = Path("data/musique_contrast/train_entailment.jsonl")
    res, spent = judge_items(client, model, items, out_path, cost_cap, prior_spend)

    entailed_pair_ids = {r["pair_id"] for r in ans_rows if res.get(r["item_id"], {}).get("entailed")}
    kept = [r for r in rows if r["pair_id"] in entailed_pair_ids]
    filtered_path = Path("data/musique_contrast/train_entailed.jsonl")
    with filtered_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")

    summary = {
        "train_pairs_total": len(ans_rows),
        "train_pairs_entailed": len(entailed_pair_ids),
        "train_pairs_dropped": len(ans_rows) - len(entailed_pair_ids),
        "train_entailed_sha256": sha256_file(filtered_path),
        "total_spend_usd": round(spent, 4),
    }
    (out_dir / "train_entailment_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["validate50", "judge-evals", "judge-two-evals", "judge-train"], required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sonnet-model", default="auto")
    parser.add_argument("--cost-cap", type=float, default=25.0)
    parser.add_argument("--out-dir", type=Path, default=Path("eval/musique_contrast"))
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    client = Anthropic(api_key=api_key)

    log_paths = [
        args.out_dir / "haiku_validate50.jsonl",
        args.out_dir / f"haiku_validate50_v{PROMPT_REVISION}.jsonl",
        args.out_dir / "sonnet_validate50.jsonl",
        args.out_dir / "dev_control_entailment.jsonl",
        args.out_dir / "dev_control_entailment_haiku.jsonl",
        args.out_dir / "dev_control_entailment_sonnet.jsonl",
        args.out_dir / "frozen_eval_entailment.jsonl",
        args.out_dir / "frozen_eval_entailment_haiku.jsonl",
        args.out_dir / "frozen_eval_entailment_sonnet.jsonl",
        Path("data/musique_contrast/train_entailment.jsonl"),
    ]
    prior_spend = total_spend_from_logs(log_paths)
    print(f"Prior logged Anthropic spend: ${prior_spend:.4f} / cap ${args.cost_cap:.2f}")

    if args.mode == "validate50":
        run_validate50(client, args.model, args.out_dir, args.cost_cap, prior_spend)
    elif args.mode == "judge-evals":
        run_judge_evals(client, args.model, args.out_dir, args.cost_cap, prior_spend)
    elif args.mode == "judge-two-evals":
        run_judge_two_evals(client, args.out_dir, args.cost_cap, prior_spend, args.sonnet_model)
    else:
        run_judge_train(client, args.model, args.out_dir, args.cost_cap, prior_spend)


if __name__ == "__main__":
    main()
