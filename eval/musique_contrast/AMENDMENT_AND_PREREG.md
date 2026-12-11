# Dated Amendment & Step 2/3 Preregistration

Date: 2026-12-08  
Status: **Locked prior to any Step 2 or Step 3 model outputs.**

---

## 1. Dated Amendment (Option B — Shortcut Probe Gate)

The `0.65` shortcut gate on `dev_control` was intended to catch features that predict the label without being evidence. On `dev_control` (`600` rows / `300` pairs, `N_trials = 1`), the 5-fold pair-grouped logistic regression probe ([`shortcut_probe_dev_control.json`](shortcut_probe_dev_control.json)) yielded:

- **Combined OOF AUROC:** `0.7312` (2,000-resample pair-clustered 95% bootstrap CI: `[0.7015, 0.7617]`)
- **Single-feature AUROCs:** `prompt_tokens = 0.5444`, `mean_q_p_overlap = 0.5930`, `max_q_p_overlap = 0.6156`, `entity_title_hits = 0.6900`.

**Amendment:** The dominant feature, `entity_title_hits`, is largely evidential: in multi-hop QA, a question whose named entity has no corresponding passage in the context is genuinely unanswerable. Length and lexical-overlap features are weak (`0.54–0.62`). The `0.7312` result is retained as-is (not silently waived), and the risk it identifies—a model abstaining only when the first-hop entity is missing—is mitigated by mandatory stratified reporting (`H0` vs `H1+`), a Step 3 `H1+` promotion guardrail, and a predesignated training-only fallback. **`k_total = 6` (`<= 1,024` tokens, uniform `[11]..[16]` slot shuffle) is locked for Steps 2–4.**

---

## 2. Pre-Registered Strata (`H0` vs `H1+`)

Defined identically on all splits before any model output exists ([`strata_counts.json`](strata_counts.json)):
- **`H0`:** `entity_title_hits == 0` (no question entity string matches any of the 6 passage titles).
- **`H1+`:** `entity_title_hits >= 1` (hard negatives / at least one question entity matches a passage title).

| Split | Answerable `H0` | Answerable `H1+` | Answerable Total | Unanswerable `H0` | Unanswerable `H1+` | Unanswerable Total |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 784 | 8,239 | 9,023 | 3,827 | 5,196 | 9,023 |
| `dev_control` | 34 | 266 | 300 | 121 | 179 | 300 |
| `frozen_eval` | 33 | 267 | 300 | 112 | 188 | 300 |

---

## 3. Entailment Layer & Primary vs. Secondary Endpoints

- **Entailment judge:** Claude Haiku (`temperature = 0`, frozen prompt, `$25` total cost cap) checks whether the 6-passage context contains every fact needed for the gold answer.
- **Validation gate:** Validated against the 50-item blind audit (*agent-judged, single judge*; [`blind_audit_report_50.json`](blind_audit_report_50.json)); must agree on `>= 45/50` and catch `>= 7/10` noisy items (at most one prompt revision).
- **Primary metrics:** Computed on **entailment-verified pairs** only (answerable half verified entailed by the judge AND unanswerable half official). Pairs whose answerable half fails the judge are excluded from primary metrics—never relabeled as `"abstain"`.
- **Secondary metrics:** Computed on all official pairs (`300` pairs in `dev_control`, `300` pairs in `frozen_eval`).
- **Training set (if judged under cap):** Drop pairs with a non-entailed answerable half and report remaining pair count.

---

## 4. Step 2 Protocol (Google Colab)

- **Compute & platform lock:** Run on Google Colab (`L4` or `A100` with `bf16`, or `T4` with `fp16` if `L4`/`A100` unavailable). Whichever GPU type and dtype is used in Step 2 becomes the locked platform for all Step 2 and Step 3 evaluations. Log GPU name, driver, CUDA, `torch`, `transformers`, and `dtype` in every result file.
- **Models:**
  - Primary candidate: `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`
  - Descriptive reference: `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Variants:** Matched base with explicit abstain option (`INSUFFICIENT`), plus base + sufficiency threshold (`score = first-token abstention probability`, and `with-evidence minus no-evidence` contrast). Thresholds and prompt choices are tuned on `dev_control` only.
- **Base selection:** Choose the Step 3 base from `dev_control` results only and record the choice before opening `frozen_eval` results. Score `frozen_eval` once.
- **Reporting:** Report overall, per-hop (`2hop`/`3hop`/`4hop`), and `H0`/`H1+` strata with `N`, `N_trials`, and 95% CIs (Wilson for rates, paired bootstrap for differences).

---

## 5. Step 3 Preregistered Gates, Guardrails & Fallback

- **Training arms (Colab, same GPU type/dtype, LoRA, 1 epoch, fixed seed, `CAP = 1,024` unless revised with approval):**
  - **(a) SFT:** `<answer> | <pids>` targets, `answerable:unanswerable = 2:1`, abstention-token loss down-weighted (exact weight locked in Step 3 config before launch).
  - **(b) DPO:** Contrast pairs preferring grounded answer over abstaining on answerable half, and abstaining over answering on unanswerable half.
- **Promotion gates (all required):**
  1. Primary pair-level accuracy beats the best Step 2 baseline with a paired 95% CI excluding zero.
  2. False abstentions do not exceed `base + 5` percentage points.
  3. **`H1+` guardrail:** Correct-abstention rate on `H1+` is not lower than the matched base's in a paired comparison on `dev_control`. Gains driven solely by `H0` are reported as shortcut-driven and do not qualify for promotion.
- **Collapse alarm:** If abstention on answerable `dev_control` exceeds `50%` at any eval checkpoint, stop that arm immediately and log it.
- **Predesignated fallback (not run now):** If Step 3 gains sit only in `H0`, the single allowed revision is a **training-only** rebuild selecting distractors with high question-title overlap so the `entity_title_hits` cue disappears in `train`, leaving `dev_control` and `frozen_eval` unchanged.

---

## 6. Dated Amendment 2 (2026-12-08 — Two-LLM-Judge Entailment Filter)

The `>= 45/50` `validate50` gate assumed a clean reference, but the 50-item blind audit is a single-agent judge (`agent-judged, single judge`) and several disagreements are arguable on the reference side (e.g., `AUDIT-06`, `AUDIT-15`). Haiku `v2` (`claude-haiku-4-5-20251001`) scored `43/50` agreement and caught `7/10` noisy items (`$0.0759` spend). Rather than tuning further on the same 50 items, the primary subset is made conservative by requiring two independent LLM judges to agree.

**Locked protocol:**
1. **Prompt frozen:** The `v2` prompt (SHA-256 `0fe65a732dc6bd33e0fcd6c8dedac3d06ce90c272bafbfd81a26052229bfa41f`) is frozen with no further edits.
2. **Two judges:** Run both `claude-haiku-4-5-20251001` (`v2`) and `claude-sonnet-4-5-20250929` (same frozen `v2` prompt) on all `300` answerable halves of `dev_control` and `300` answerable halves of `frozen_eval`. Also run Sonnet on the 50-item audit descriptively only (no gate, no revision).
3. **Primary subset:** Intersection—pairs where both Haiku and Sonnet mark the answerable half `entailed=true`. Labels lock before any model output exists.
4. **Four-way reporting:** Every Step 2 and Step 3 metric is reported four ways: `primary` (intersection), `haiku_only`, `sonnet_only`, and `official`. A conclusion counts only if its direction holds in both `primary` and `official`; otherwise it is reported as **label-sensitive**.
5. **Agreement & size:** Report `N` per split in the primary subset and Cohen's $\kappa$ between Haiku and Sonnet across the `600` items. If `frozen_eval` keeps `< 150` primary pairs, report it and continue without stopping.
6. **Wording:** Never describe this as a validated judge; refer to it as **"two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50"**.
7. **Cost cap:** `$25` total cap unchanged; all spend logged.

---

## 7. Step 3 Preregistration Lock (2026-12-09 — Locked Before Training)

See [`step3_prereg.json`](step3_prereg.json).
- **Base & Platform:** `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306` on `NVIDIA L4` (`bf16`, RunPod), `seed = 20261208`, `CAP = 1,024`, LoRA (`r=8, alpha=16, dropout=0, targets=[q_proj, v_proj]`), 1 epoch, `microbatch=1`, `grad_accumulation=8`, `max_grad_norm=1.0`.
- **Bounded 2-hour Colab sample:** Deterministically sample `2,000` contrast pairs from `train.jsonl` (`seed = 20261208`) so each arm finishes 1 epoch well within Colab's 2-hour single-run ceiling.
- **Arm (a) SFT:** `2,000` answerable + `1,000` unanswerable (`2:1` ratio, `3,000` examples), `lr = 1e-4`, **abstention-token loss weight = `0.25`** on unanswerable `INSUFFICIENT` targets.
- **Arm (b) DPO:** `1,000` answerable preference pairs (`chosen = <answer> | <pids>`, `rejected = INSUFFICIENT`) + `1,000` unanswerable preference pairs (`chosen = INSUFFICIENT`, `rejected = paired answerable target`), `beta = 0.1`, `lr = 5e-5`.
- **Collapse alarm:** Check `dev_control` answerable abstention rate every `100` optimizer steps; if `> 50%`, stop that arm immediately and log `stopped_collapse_alarm`.
- **Promotion gates:** (1) Primary pair-level accuracy beats `1.5B` base (`0.0000`) with paired 95% CI excluding zero; (2) False abstentions `<= base + 5` points; (3) `H1+` correct abstention not lower than `1.5B` base on `dev_control`; (4) Direction consistent across `primary` and `official`.

---

## 8. Dated Amendment 3 (2026-12-10 — Prospective Guardrail Amendment & `SFT -> DPO` / `GRPO` Sign-Off)

Applies prospectively to new arms (`SFT -> DPO` and `GRPO`) only. `arm (a)` SFT and `sft_fallback` keep their recorded **"not promoted"** status.

1. **Prospective `H1+` non-inferiority guardrail:** Replace the point-estimate `H1+` rule with non-inferiority: a new arm passes if the lower bound of the paired bootstrap 95% CI for `H1+` correct abstention minus the comparator (`arm (a)`) is `>= -0.10` (`n=94` makes a point-estimate rule a coin flip; `arm (a)`'s `-2`-item dev miss became `+6` points on `frozen_eval`).
2. **Gates for each new arm on `dev_control` `primary` (comparator = `arm (a)`):**
   - `pairAcc` better than `arm (a)` with paired 95% CI excluding zero;
   - `falseAbs <= arm (a) + 0.05`;
   - `H1+` non-inferiority (`CI_low >= -0.10`).
3. **Two-sided collapse alarms (checked at every eval checkpoint):** Stop the arm if `answerable abstention > 0.50` OR `H1+ false-answer rate > 0.50`.
4. **`SFT -> DPO`:** Initialize from `arm (a)` checkpoint, reference = `arm (a)` checkpoint, same contrast-pair construction as `arm (b)`, `beta = 0.1`, `~250` steps, `NVIDIA L4` (`bf16`).
5. **`GRPO`:** Initialize from `SFT -> DPO` if it passed gates, otherwise from `arm (a)`. Reward = Step 4 reward (`0.5*EM + 0.2*F1 + 0.3*cite_F1` on answered answerable, `0.0` on abstained answerable, `+0.5` on abstained unanswerable, `-0.5` on `H0` false answer, `-1.0` on `H1+` false answer) **plus** malformed/unparseable output scores as a false answer on unanswerable halves (`-0.5` `H0` / `-1.0` `H1+`) and `0.0` on answerable halves. Prompts from the two-judge-filtered `grpo_prompt_pool.jsonl`. LoRA, group size `8`, KL to initial policy, fixed seed, eval on `dev_control` every `50` steps with collapse alarms, caps `3` hours wall time and `$10` compute. Reward-hacking audit on `30` random high-reward samples and `30` high-reward `H1+` samples before reporting.
6. **Reserve set (`frozen_eval_2`):** `200` pairs, component-disjoint from `dev_control`, `frozen_eval`, and `train`, `k_total=6 / <=1024`, two-judge filtered, locked before any model output exists, scored once in Step 5.

---

## 9. Phase Closeout Operating-Curve Pre-Stated Rule (2026-12-11 — Written Before Computing)

For `base 1.5B`, `arm (a)`, `GRPO`, and `SFT -> DPO`, compute a per-item abstention score on `dev_control` and `frozen_eval_2`:
$$\text{score}(x) = \log P(\text{"INSUFFICIENT"} \mid x) - \log P(y_{\text{greedy}}(x) \mid x)$$
using the exact same prompt and greedy decoder as eval (`sequence_logprob` over the canonical `"INSUFFICIENT"` completion vs the model's greedy completion).
- **Metrics:** (1) AUROC for answerable-vs-unanswerable (overall and `H1+` only), with paired bootstrap 95% CIs for `GRPO` minus `arm (a)`; (2) `H1+` false-answer rate at matched false-abstention rates (at `arm (a)`'s observed false-abstention rate and at `GRPO`'s observed false-abstention rate).
- **Pre-stated reading:** If the `GRPO` minus `arm (a)` AUROC 95% CI includes zero and the two curves overlap at matched false-abstention rates, call it a **threshold shift, not better discrimination**.




