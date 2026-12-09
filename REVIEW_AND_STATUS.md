# Review and Status: Entailment Judge Validation Gate

Date: 2026-12-08  
Repo: `/Users/kartikmunjal/Downloads/deep-research-agent`  
Status: **STOPPED before `judge-evals` and Step 2 (`validate50` failed twice: v1 `42/50`, v2 `43/50`).**

---

## 1. Current Pipeline Status

| Gate / Step | Status | Key Result / Artifact |
|---|---|---|
| Step 0: Park cohort & freeze prior sets | **Done** | [`PARKED.md`](PARKED.md) |
| Step 1: MuSiQue-Full contrast splits (`k_total=6, <=1024`) | **Locked** | [`eval/musique_contrast/dataset_manifest.json`](eval/musique_contrast/dataset_manifest.json) |
| Step 1: Option B amendment & `H0`/`H1+` strata | **Locked** | [`eval/musique_contrast/AMENDMENT_AND_PREREG.md`](eval/musique_contrast/AMENDMENT_AND_PREREG.md), [`strata_counts.json`](eval/musique_contrast/strata_counts.json) |
| **Haiku entailment judge `validate50` (`v1` & `v2`)** | **FAILED (`< 45/50`)** | **v1: `42/50` (`8/10` noisy); v2: `43/50` (`7/10` noisy); `$0.0759` spent** |
| `judge-evals` (`dev_control` + `frozen_eval`) | **Blocked** | Waiting on `validate50` decision |
| Step 2: Colab baselines (`0.5B` & `1.5B`) | **Blocked** | Waiting on `judge-evals` |

---

## 2. Entailment Judge Validation Results (`claude-haiku-4-5-20251001`)

Validated against the 50-item blind audit (*agent-judged, single judge*; [`blind_audit_report_50.json`](eval/musique_contrast/blind_audit_report_50.json)). Gate requires **`>= 45/50` agreement** AND **`>= 7/10` noisy items caught**, with at most **one** prompt revision.

| Run | Prompt SHA-256 | Agreement (gate `>= 45/50`) | Noisy Caught (gate `>= 7/10`) | Cumulative Spend | Result |
|---|---|---:|---:|---:|---|
| `v1` | `30ee3619052741712b999e9f04be4b51a1526dac2b062a528fb9e81f18110db6` | 42 / 50 (84.0%) | 8 / 10 | $0.0644 | **FAIL** |
| `v2` | `0fe65a732dc6bd33e0fcd6c8dedac3d06ce90c272bafbfd81a26052229bfa41f` | 43 / 50 (86.0%) | 7 / 10 | $0.0759 | **FAIL** |

### `v2` Disagreements (7 items)

- **4 false negatives on `agent_clean_entailed=true`:**
  1. `AUDIT-09`: Refused `[15]` (`86–91%` U.S. energy self-sufficiency) as establishing U.S. oil origin (`parse_fallback`).
  2. `AUDIT-15`: Refused `2nd Rebbe` (`[12]`) → `3rd Rebbe` (`[15]`) succession without an explicit `"succeeded"` sentence.
  3. `AUDIT-33`: Misread `"fictional work Doctor Fate exists in"` as requiring Doctor Fate itself to be a standalone work written by Alfred Gough.
  4. `AUDIT-47`: Refused `"songwriter ... changed and completed"` in `[15]` as `"composer"`.
- **3 false positives on noisy items:**
  5. `AUDIT-06`: Accepted `"Norwegian playwright"` (`[13]`) as entailing `"Norway"` citizenship.
  6. `AUDIT-31`: Used world knowledge (`"Havana cigars"` in `[11]` + `"Cuba"` in `[12]`) without a passage stating Havana is Cuba's capital.
  7. `AUDIT-49`: Accepted ungrounded pronoun `"it"` in the composed question.

---

## 3. Decision Options (Awaiting Your Sign-Off)

1. **Option 1 — Upgrade judge model for `dev_control` + `frozen_eval` only (skip `train`):**
   - Run `validate50` with **Claude Sonnet** (`claude-sonnet-4-5-20250929` or `claude-sonnet-4-20250514`) using the frozen `v2` prompt.
   - Estimated cost for `validate50` + `600` eval calls (`dev_control` + `frozen_eval`): ~**\$2.50–\$3.00** (well within the \$25 cap).
2. **Option 2 — Accept `v2` Haiku (`43/50`, `7/10`) and proceed:**
   - Waive the 2-item shortfall on `validate50` (noting `4` of `7` disagreements are borderline calls like `AUDIT-06`/`AUDIT-15`), unlock `judge-evals` on `dev_control` + `frozen_eval`, and spot-check the 20-item blind owner packet.
3. **Option 3 — Drop the entailment layer for Step 2:**
   - Evaluate Step 2 using official MuSiQue labels only (no judge filter).
