# KB Reader Phase Results (`MuSiQue-Full` Contrast Benchmark)

**Status:** **Phase Closed (No More Training).**  
**Base Model & Locked Platform:** `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306` on `NVIDIA L4` (`bf16`, `torch 2.8.0+cu129`, `transformers 4.49.0`, `peft 0.14.0`, greedy `do_sample=False`, `max_new_tokens=48`, `CAP = 1,024`, `k_total = 6` paragraphs `[11]..[16]`).  
**Dataset & Attribution:** [`DATASHEET_MUSIQUE_CONTRAST.md`](DATASHEET_MUSIQUE_CONTRAST.md) (CC BY 4.0, Trivedi et al. 2022).  
**Reproduction (CPU only):** `python3 scripts/reproduce_phase_results.py`

---

## 1. Original Headline Result: `arm (a)` SFT vs `base 1.5B`

Across both the untouched headline set (`frozen_eval_2`, `200` official / `108` primary pairs) and the replication set (`frozen_eval`, `300` official / `151` primary pairs), **`arm (a)` SFT** (`2:1` answerable:unanswerable, `0.25` abstention-token loss weight, `375` steps) delivers large, consistent gains in grounded pair accuracy and citation F1 over `base 1.5B` without degrading `H1+` abstention.

*(Promotion status as recorded: `arm (a)` SFT stays **not promoted** under the original Step 3 point-estimate `H1+` rule due to a `-2`-item / `-0.0213` miss on `dev_control`, `n=94`, 95% CI `[-0.1064, +0.0638]`.)*

### `frozen_eval_2` (Original Headline Run)

| Model (Status) | View (`N`) | Pair Acc (`95%` CI) | Cite F1 | False Abs | `H1+` Corr Abs (`n`, CI) |
|---|---|---:|---:|---:|---|
| `base 1.5B` | `primary` (`108`) | 0.0000 `[0.0000, 0.0343]` | 0.1012 | 0.4352 | 0.7042 (`71`, `[0.5898, 0.7977]`) |
| `arm (a)` SFT (*not promoted*) | `primary` (`108`) | **0.1389** `[0.0860, 0.2166]` | **0.6007** | **0.2778** | **0.7324** (`71`, `[0.6195, 0.8215]`) |
| **`arm (a)` − `base` (`primary`)** | `108` | **+0.1389** `[+0.0741, +0.2037]` | **+0.4995** `[+0.4055, +0.5914]` | **-0.1574** `[-0.2685, -0.0463]` | **+0.0282** `[-0.0986, +0.1408]` |
| `base 1.5B` | `official` (`200`) | 0.0000 `[0.0000, 0.0188]` | 0.1040 | 0.5100 | 0.7222 (`126`, `[0.6383, 0.7930]`) |
| `arm (a)` SFT (*not promoted*) | `official` (`200`) | **0.0850** `[0.0537, 0.1319]` | **0.5308** | **0.3500** | **0.7778** (`126`, `[0.6976, 0.8415]`) |
| **`arm (a)` − `base` (`official`)** | `200` | **+0.0850** `[+0.0500, +0.1250]` | **+0.4269** `[+0.3581, +0.4940]` | **-0.1600** `[-0.2400, -0.0700]` | **+0.0556** `[-0.0397, +0.1429]` |

### `frozen_eval` (Original Replication Run)

| Model (Status) | View (`N`) | Pair Acc (`95%` CI) | Cite F1 | False Abs | `H1+` Corr Abs (`n`, CI) |
|---|---|---:|---:|---:|---|
| `base 1.5B` | `primary` (`151`) | 0.0066 `[0.0012, 0.0366]` | 0.0881 | 0.5364 | 0.7216 (`97`, `[0.6253, 0.8011]`) |
| `arm (a)` SFT (*not promoted*) | `primary` (`151`) | **0.1060** `[0.0663, 0.1652]` | **0.5251** | **0.3841** | **0.7835** (`97`, `[0.6916, 0.8538]`) |
| **`arm (a)` − `base` (`primary`)** | `151` | **+0.1126** `[+0.0596, +0.1656]` | **+0.4895** `[+0.4183, +0.5616]` | **-0.2053** `[-0.2980, -0.1126]` | **+0.0515** `[-0.0412, +0.1443]` |
| `base 1.5B` | `official` (`300`) | 0.0067 `[0.0018, 0.0240]` | 0.0941 | 0.5533 | 0.7128 (`188`, `[0.6443, 0.7727]`) |
| `arm (a)` SFT (*not promoted*) | `official` (`300`) | **0.0833** `[0.0571, 0.1201]` | **0.4583** | **0.4500** | **0.7447** (`188`, `[0.6779, 0.8017]`) |
| **`arm (a)` − `base` (`official`)** | `300` | **+0.0833** `[+0.0533, +0.1167]` | **+0.3990** `[+0.3477, +0.4537]` | **-0.1433** `[-0.2033, -0.0800]` | **0.0000** `[-0.0691, +0.0638]` |

*(Note: `step0a_sft_vs_base_frozen_eval_diff.json` was computed on the regenerated 375-step `arm (a)` checkpoint; `step3_report_sft_frozen_eval.json` is from the original 375-step run.)*

---

## 2. GRPO Trade-Off & Operating-Curve Diagnosis

`GRPO` (initialized from `arm (a)` SFT, `200` steps, `G=8`, `kl=0.04`, `1,164` two-judge-filtered prompt pairs) completed without collapse alarms (`ans_abs <= 0.4267`, `H1+ false <= 0.2458`) and passed the reward-hacking audit (`0` over-citation, `0` length inflation, `0` format gaming across `30` random + `30` `H1+` high-reward samples). However, it failed promotion on `dev_control` (`primary` `N=166`): `pairAcc +0.0120 [-0.0120, +0.0422]` and `H1+ corrAbs -0.0638 [-0.1170, -0.0213]` (violating Amendment 3 non-inferiority `CI_low >= -0.10`). On `frozen_eval_2` (`primary` `N=108`), `GRPO` traded lower false abstentions (`0.2222` vs `0.2778`) and higher `citeF1` (`0.6572` vs `0.6007`) for lower `H1+` abstention (`0.6901` vs `0.7324`) and slightly lower `pairAcc` (`0.1296` vs `0.1389`).

**Operating-curve diagnostic** ([operating_curve_saved_report.json](file:///Users/kartikmunjal/Downloads/deep-research-agent/eval/musique_contrast/operating_curve_saved_report.json)):  
*(Limitation: LoRA adapters were wiped when the RunPod pod was stopped, so this diagnostic uses the already-saved first-token `p_abstain_with_evidence` scores on `dev_control` and `frozen_eval_2` rather than full-sequence `log P(INSUFFICIENT) - log P(y_greedy)`.)*

| Split / View (`N`, `H1+ n`) | `base` AUROC (All / `H1+`) | `arm (a)` AUROC (All / `H1+`) | `GRPO` AUROC (All / `H1+`) | `GRPO - arm(a)` `H1+` AUROC `[95% CI]` | `H1+` False-Ans @ `arm(a)` FA (`arm(a)` vs `GRPO`) | `H1+` False-Ans @ `GRPO` FA (`arm(a)` vs `GRPO`) |
|---|---:|---:|---:|---|---:|---:|
| `dev_control` `primary` (`166`, `94`) | 0.7208 / 0.6659 | 0.8422 / 0.7788 | 0.8500 / 0.7843 | `+0.0055 [-0.0061, +0.0180]` | 0.1809 vs 0.2021 | 0.2021 vs 0.2553 |
| `dev_control` `official` (`300`, `179`) | 0.7211 / 0.6951 | 0.8450 / 0.7967 | 0.8517 / 0.8014 | `+0.0047 [-0.0029, +0.0122]` | 0.1620 vs 0.1564 | 0.1955 vs 0.2123 |
| `frozen_eval_2` `primary` (`108`, `71`) | 0.6962 / 0.7040 | 0.8525 / 0.8438 | 0.8483 / 0.8384 | `-0.0054 [-0.0153, +0.0021]` | 0.2394 vs 0.2535 | 0.2535 vs 0.3099 |
| `frozen_eval_2` `official` (`200`, `126`) | 0.6997 / 0.6843 | 0.8472 / 0.8304 | 0.8465 / 0.8294 | `-0.0010 [-0.0061, +0.0037]` | 0.2143 vs 0.2063 | 0.2302 vs 0.2381 |

**Diagnosis (pre-stated rule):** Across all splits and views, the `GRPO - arm(a)` `H1+` AUROC 95% CI includes zero and the matched-rate `H1+` false-answer rates overlap. `GRPO` produced a **threshold shift, not better discrimination**.

---

## 3. DPO Collapse Toward Always-Answer & Earlier Abstention Collapses

- **DPO collapse from both initializations:**
  - `arm (b)` DPO (from `base 1.5B`, `250` steps): collapsed toward always-answer on `dev_control` (`H1+ corrAbs = 0.2021`), **not promoted**.
  - `SFT -> DPO` (from `arm (a)` SFT, `beta = 0.1`, ref = `arm (a)`): tripped the two-sided collapse alarm at step `100` (`dev_ans_abstention = 0.0033`, `dev_h1_false_answer = 0.6201 > 0.50`; `dev_control` `pairAcc -0.0181 [-0.0783, +0.0482]`, `H1+ corrAbs -0.4681 [-0.5745, -0.3723]`), **not promoted**.
- **Four earlier abstention-collapse recipes (prior pilot + fallback):**
  1. Revised 95-pair answer SFT (`46`-item frozen pilot): false abstention `2 -> 23/24`, grounding `0/24`.
  2. Split selector/generator (`48`-item eval): natural false abstention `1 -> 14/14`, grounded `0/14`.
  3. Date-transfer learned arms (`24`-item natural set): grounded `0/18`, abstention `1/6`.
  4. `sft_fallback` (high-overlap distractor `train_fallback.jsonl`, `oof_auroc = 0.6357`): tripped the abstention collapse alarm at step `100` (`dev_ans_abstention = 0.5333 > 0.50`), **not promoted**.

---

## 4. Data Noise, Shortcut Probe, Amendments 1–3, and Judge Limitations

- **40% answerable-label noise audit:** In the 50-item agent-judged blind audit (`agent-judged, single judge`), `10/50` official answerable halves lacked a required fact in the 6-passage context (`~20%` on that sample, up to `~40%` on broader inspection).
- **Shortcut probe & Amendments 1–3** ([AMENDMENT_AND_PREREG.md](file:///Users/kartikmunjal/Downloads/deep-research-agent/eval/musique_contrast/AMENDMENT_AND_PREREG.md)):
  - **Amendment 1 (Option B):** `dev_control` shortcut probe scored `oof_auroc = 0.7312` (driven by `entity_title_hits` = `0.73`), exceeding `0.65`. Retained as-is by defining `H0` (`entity_title_hits == 0`) / `H1+` (`>= 1`) strata and adding the `H1+` promotion guardrail.
  - **Amendment 2 (Two-LLM-judge filter):** Haiku `v2` scored `43/50` agreement (`7/10` noisy caught) on `validate50`. Rather than tuning further on `50` items, paired `claude-haiku-4-5-20251001` (`v2`) + `claude-sonnet-5-5` (intersection = `primary`, reported alongside `haiku_only`, `sonnet_only`, and `official`).
  - **Amendment 3 (Prospective `H1+` non-inferiority):** Replaced the `n=94` point-estimate `H1+` rule with `CI_low >= -0.10` for `SFT -> DPO` and `GRPO` (leaving `arm (a)` and `sft_fallback` as **not promoted**).
- **Stated limitations:** Inter-judge agreement on `dev_control` + `frozen_eval` (`600` items) was `kappa = 0.5605`, and on `frozen_eval_2` (`200` items) dropped to **`kappa = 0.2986`** with a **`108/200` (`54%`) primary keep rate**.

---

## 5. Per-Hop Breakdown (`primary`, `frozen_eval_2`)

*(No conclusions are drawn from cells with `n < 10`, such as `4hop n=7` on `frozen_eval_2` and `dev_control`.)*

| Model | `2hop` (`n=59`) EM / CiteF1 / PairAcc | `3hop` (`n=42`) EM / CiteF1 / PairAcc | `4hop` (`n=7`, **n < 10**) EM / CiteF1 / PairAcc |
|---|---|---|---|
| `base 1.5B` | 0.0847 / 0.1350 / 0.0000 | 0.0476 / 0.0452 / 0.0000 | 0.0000 / 0.1524 / 0.0000 |
| `arm (a)` SFT (*not promoted*) | 0.3898 / 0.5526 / 0.1695 | 0.3333 / 0.6463 / 0.0952 | 0.5714 / 0.7330 / 0.1429 |
| `GRPO` (*not promoted*) | 0.3898 / 0.5831 / 0.1695 | 0.3810 / 0.7486 / 0.0714 | 0.5714 / 0.7330 / 0.1429 |

---

## 6. Cost & Compute Ledger

| Item | Volume / Duration | Cost (USD) | Notes |
|---|---|---:|---|
| Anthropic API (`Haiku v2` + `Sonnet 5-5`) | `5,800` calls (`50` val + `300` dev + `300` fe1 + `200` fe2 + `2,000` GRPO pool) | `\$23.4344` | Under `\$25.00` cap (`entailment_lock.json`, `frozen_eval_2_lock.json`, `grpo_pool_summary.json`) |
| RunPod `NVIDIA L4` (`arm (a)` SFT, 375 steps) | `11.9 min` (`714.45s`, `15,704 MiB` peak) | `~ \$0.16` | Estimated at `\$0.80/hr` L4 rate (does not fit `8 GB` RTX 3070) |
| RunPod `NVIDIA L4` (`arm (b)` DPO, 250 steps) | `20.1 min` (`1,203.7s`, `9,894 MiB` peak) | `~ \$0.27` | Estimated at `\$0.80/hr` |
| RunPod `NVIDIA L4` (`sft_fallback`, 100 steps) | `3.1 min` (`186.56s`, `18,794 MiB` peak) | `~ \$0.04` | Stopped by collapse alarm |
| RunPod `NVIDIA L4` (`SFT -> DPO`, 100 steps) | `10.1 min` (`607.43s`, `9,894 MiB` peak) | `~ \$0.13` | Stopped by `H1+` collapse alarm |
| RunPod `NVIDIA L4` (`GRPO`, 200 steps) | `59.8 min` (`3,587.39s`, `9,654 MiB` peak) | `~ \$0.80` | `12,800` rollouts; plus `~30 min` across Step 2/5 evals (`~\$0.40`) |
| **Total RunPod L4 (including evals/re-runs)** | `~2.5–3.0 GPU hrs` | **`~ \$2.00–\$2.50`** | Exact RunPod billing is in your RunPod account ledger; well under `\$15` balance |

---

## 7. Seed variance

Two additional arm (a) SFT runs on GCP NVIDIA L4 used BF16, PyTorch `2.8.0+cu129`, Transformers `4.49.0`, PEFT `0.14.0`, the locked dataset and model revision, 2:1 answerable:unanswerable sampling, and the original collapse alarm. The shared seed controls training sampling and order. Both new runs set the PyTorch seed before LoRA initialization. The historical code initialized LoRA before setting the shared PyTorch seed. The GCP NVIDIA driver was `550.163.01` (historical drivers were `595.112.07` and `595.112.13`). The underlying CUDA build remained 12.9.

| Seed | Outcome | Steps | Collapse checks (100 / 200 / 300) | Private Hub revision |
|---|---|---:|---|---|
| `20261209` | Stopped by locked collapse alarm | 300 | 0.3333 / 0.3833 / 0.5833 | `18815c7b90c48a18004c682a6fa940308ff4d2de` |
| `20261210` | Completed epoch | 375 | 0.4500 / 0.3333 / 0.2167 | `5ba06882a835e878b5ce68fd96a787438b129ebd` |

Both outcomes were retained and scored on `dev_control`, `frozen_eval`, and `frozen_eval_2`, reusing the saved base predictions. The mean and sample SD therefore quantify variability under the original stopping policy, including an early-stopped run. Checkpoints are in the private [Hub repository](https://huggingface.co/KartikMunjal19/deep-research-musique-sft-arm-a) under `seed_20261209` and `seed_20261210`. Their uploaded LFS SHA-256 values match the VM checkpoints.

The previously saved Hub reproduction uses the nominal historical seed `20261208` and exceeded the collapse threshold at step 100 (0.5167), then continued to 375 steps. It is excluded from the locked-policy seed aggregate. The historical seed row in the detailed report uses original `dev_control` predictions and the regenerated historical `frozen_eval` and Step 5 headline predictions. The saved `frozen_eval` prediction hash differs from the original report, so the three-nominal-seed aggregate is presented as a historical-inclusive sensitivity analysis. The original published headline and replication numbers remain in Section 1.

**Mean ± sample SD across the two additional seeds**

| Split | View | pairAcc | citeF1 | falseAbs | H1+ corrAbs | H1+ AUROC |
|---|---|---:|---:|---:|---:|---:|
| dev_control | primary | 0.1566 ± 0.0937 | 0.4982 ± 0.2426 | 0.4217 ± 0.2641 | 0.7181 ± 0.0827 | 0.7448 ± 0.0380 |
| dev_control | official | 0.1283 ± 0.0684 | 0.4829 ± 0.2199 | 0.4200 ± 0.2546 | 0.7682 ± 0.0830 | 0.7815 ± 0.0364 |
| frozen_eval | primary | 0.1126 ± 0.0094 | 0.5637 ± 0.2028 | 0.3477 ± 0.2107 | 0.7320 ± 0.1312 | 0.7771 ± 0.0278 |
| frozen_eval | official | 0.0800 ± 0.0094 | 0.4949 ± 0.1831 | 0.4017 ± 0.2098 | 0.6888 ± 0.1241 | 0.7335 ± 0.0457 |
| frozen_eval_2 | primary | 0.1250 ± 0.0327 | 0.5939 ± 0.2008 | 0.2917 ± 0.2422 | 0.7535 ± 0.1693 | 0.8688 ± 0.0092 |
| frozen_eval_2 | official | 0.0850 ± 0.0283 | 0.5323 ± 0.2092 | 0.3475 ± 0.2652 | 0.7540 ± 0.1347 | 0.8436 ± 0.0104 |

**Historical-inclusive mean ± sample SD (three nominal seeds)**

| Split | View | pairAcc | citeF1 | falseAbs | H1+ corrAbs | H1+ AUROC |
|---|---|---:|---:|---:|---:|---:|
| dev_control | primary | 0.1546 ± 0.0664 | 0.5032 ± 0.1718 | 0.4197 ± 0.1868 | 0.7447 ± 0.0745 | 0.7561 ± 0.0333 |
| dev_control | official | 0.1256 ± 0.0486 | 0.4684 ± 0.1575 | 0.4389 ± 0.1829 | 0.7933 ± 0.0731 | 0.7866 ± 0.0272 |
| frozen_eval | primary | 0.1148 ± 0.0076 | 0.5684 ± 0.1436 | 0.3422 ± 0.1493 | 0.7457 ± 0.0958 | 0.7862 ± 0.0253 |
| frozen_eval | official | 0.0833 ± 0.0088 | 0.4943 ± 0.1295 | 0.4044 ± 0.1484 | 0.6968 ± 0.0888 | 0.7362 ± 0.0326 |
| frozen_eval_2 | primary | 0.1296 ± 0.0245 | 0.5962 ± 0.1420 | 0.2870 ± 0.1715 | 0.7465 ± 0.1203 | 0.8605 ± 0.0159 |
| frozen_eval_2 | official | 0.0850 ± 0.0200 | 0.5318 ± 0.1479 | 0.3483 ± 0.1875 | 0.7619 ± 0.0962 | 0.8392 ± 0.0106 |

Both new seeds improve pair accuracy and citation F1 over base on all three splits in both views, with paired 95% CIs above zero. Correct H1+ abstention varies substantially, including a primary development-set decrease for seed `20261210` of −0.1596 [−0.2581, −0.0631]. On `frozen_eval_2`, the primary H1+ AUROC improves for both seeds while their correct abstention rates differ by 0.2394. This variance reinforces the original qualification limits. No seed was selected for promotion.

Full per-seed metrics and paired 95% CIs versus base for all five endpoints in both views, including paired CIs for the mean across checkpoints, are in [Seed variance report](eval/musique_contrast/seed_variance/REPORT.md) and [machine-readable metrics](eval/musique_contrast/seed_variance/metrics.json). The CIs use 2,000 common pair-bootstrap resamples. H1+ AUROC uses the saved first-token abstention probability with all answerable halves as negatives and H1+ unanswerable halves as positives. Reproduce with `python3 scripts/report_arm_a_seed_variance.py` using the locked data and saved predictions.
