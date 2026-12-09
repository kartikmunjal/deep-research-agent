# Review and Status: Shortcut Probe Gate (Pre-Step 2)

Date: 2026-12-08  
Repo: `/Users/kartikmunjal/Downloads/deep-research-agent`  
Status: **STOPPED before Haiku entailment judge and Step 2 (shortcut probe failed `<= 0.65` gate).**

---

## 1. Current Pipeline Status

| Gate / Step | Status | Key Result / Artifact |
|---|---|---|
| Step 0: Park cohort & freeze prior sets | **Done** | [`PARKED.md`](PARKED.md) |
| Step 1: MuSiQue-Full contrast splits (`k_total=6, <=1024`) | **Built** | [`eval/musique_contrast/dataset_manifest.json`](eval/musique_contrast/dataset_manifest.json) |
| Step 1: Blind 50-item noise audit (agent-judged, single judge) | **Done** | `10/50 = 20.0%` noise (95% CI `[11.2%, 33.0%]`), [`blind_audit_report_50.json`](eval/musique_contrast/blind_audit_report_50.json) |
| **Shortcut probe on `dev_control`** | **FAILED (`> 0.65`)** | **OOF AUROC `0.7312` (95% CI `[0.7015, 0.7617]`)**, [`shortcut_probe_dev_control.json`](eval/musique_contrast/shortcut_probe_dev_control.json) |
| Haiku entailment judge (50-item validation + `dev_control`/`frozen_eval`) | **Paused** | `ANTHROPIC_API_KEY` verified; $0 spent |
| Step 2: Base + sufficiency baselines (`0.5B` & `1.5B`) | **Paused** | `norgate` RTX 3070 currently at `5,284 / 8,192 MiB`, `92%` util |

---

## 2. Shortcut Probe Results & Diagnosis

Ran 5-fold pair-grouped L2 logistic regression ([`scripts/run_shortcut_probe.py`](scripts/run_shortcut_probe.py)) on `dev_control` (`600` rows / `300` pairs, `N_trials = 1`, 2,000-resample pair-clustered bootstrap CI):

| Feature / Model | AUROC | 95% Bootstrap CI | Gate (`<= 0.65`) |
|---|---:|---|---|
| **Combined 4-feature logistic regression (OOF)** | **0.7312** | **`[0.7015, 0.7617]`** | **FAIL** |
| `prompt_tokens` | 0.5444 | — | — |
| `mean_q_p_overlap` | 0.5930 | — | — |
| `max_q_p_overlap` | 0.6156 | — | — |
| `entity_title_hits` | **0.6900** | — | — |

### Written Diagnosis
- `entity_title_hits` is `0` on **`34/300` (`11.3%`)** of `answerable` items vs **`121/300` (`40.3%`)** of `unanswerable` items.
- Breakdown of `entity_title_hits` on `dev_control` unanswerables by supporting-paragraph count (`n_supp`):
  - `n_supp = 0` (`71` items): `60/71` (`84.5%`) have `0` entity-title hits.
  - `n_supp = 1` (`146` items): `43/146` (`29.5%`) have `0` entity-title hits (`90/146` have `1` hit).
  - `n_supp >= 2` (`83` items): `18/83` (`21.7%`) have `0` entity-title hits.
- **Root cause:** In MuSiQue-Full, many unanswerable halves drop the **1st-hop** supporting paragraph (whose title matches the entity named in the question), whereas answerable halves always retain it. While missing a named entity's passage is a legitimate reason a question is unanswerable, it also exposes a surface cue (`entity_title_hits == 0 -> abstain`) that bypasses reading paragraph bodies.

---

## 3. One-Revision Options (Decision Requested)

Per the throughput rule (one revision max per failed gate):

1. **Option A — One revision to mitigate missing-title negatives, then re-probe:**
   - Filter out `n_supp == 0` unanswerables (where 84.5% have 0 title hits; `229/300` pairs in `dev_control` have `n_supp >= 1`, out of `819` clean dev pairs total) and/or prefer distractors with higher question-title overlap, rebuild `train`/`dev_control`/`frozen_eval` (verifying `300 + 300` component-disjoint packing), and re-run the shortcut probe once.
   - If the revised probe passes (`<= 0.65`), lock `k_total = 6` and proceed to the Haiku entailment judge and Step 2.
2. **Option B — Waive the `0.65` gate and stratify:**
   - Accept `AUROC = 0.7312` as an inherent property of MuSiQue-Full distractor negatives, lock `k_total = 6` as-is, and proceed immediately to the Haiku entailment judge and Step 2 while reporting `entity_title_hits == 0` vs `>= 1` strata separately.

*(Environment: `norgate` RTX 3070 is currently running your existing jobs at `92%` GPU utilization, `5,284 / 8,192 MiB` VRAM.)*
