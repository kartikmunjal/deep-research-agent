# Datasheet: MuSiQue-Full Contrast Evaluation Sets (`dev_control`, `frozen_eval`, `frozen_eval_2`)

## 1. Attribution & License

- **Upstream source:** MuSiQue-Full (`stonybrooknlp/musique`), Trivedi et al. (2022), *"MuSiQue: Multihop Questions via Single-hop Question Composition"*, Transactions of the Association for Computational Linguistics (TACL).
- **License:** **CC BY 4.0** (inherited from MuSiQue). Any redistribution or derivative use must retain attribution to Trivedi et al. (2022).
- **Raw upstream files & SHA-256:**
  - `musique_full_v1.0_dev.jsonl`: `8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a`
  - `musique_full_v1.0_train.jsonl`: `b1cd998f7e0e2838d6fda024e4ad1eb0e7fc3edefdadb0bd9b5b10b0907f2034`

---

## 2. Construction Rule

Each evaluation split consists of matched **answerable / unanswerable contrast pairs** from MuSiQue-Full (`dev` split):
1. **Context budget (`k_total = 6`):** Keep all official supporting paragraphs (`2–4` for answerable halves; `0–3` for unanswerable halves) plus deterministically sampled distractor paragraphs from the same MuSiQue item up to `k_total = 6` paragraphs.
2. **Slot shuffle:** Uniformly shuffle the `6` paragraphs into passage IDs `[11]..[16]` (`seed = 20261208` + item hash) so supporting passages appear uniformly across all 6 slots.
3. **Token cap (`<= 1,024`):** Filter out any pair where either half exceeds `1,024` total tokens under `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775` chat template (`CAP = 1,024`).
4. **Component disjointness & overlap exclusion:** Supporting-paragraph titles (`norm_title`) form connected components; whole components are assigned without overlap across `train`, `dev_control`, `frozen_eval`, `frozen_eval_2`, and all prior repo evaluation sets (`eval/musique_contrast/prior_overlap_index.json`).
5. **Targets:** Answerable half target is `<gold_answer> | <sorted_supporting_pids>`; unanswerable half target is `INSUFFICIENT`.

---

## 3. Two-LLM-Judge Entailment Filter & Label Views

A 50-item agent-judged blind audit (`agent-judged, single judge`) found `10/50` (`20%`, up to `~40%` on broader audit) official answerable halves missing a required fact inside the 6-passage context. Rather than relabeling items, each answerable half is scored by **two independent LLM judges** using the frozen `v2` prompt (`PROMPT_SHA256 = 0fe65a732dc6bd33e0fcd6c8dedac3d06ce90c272bafbfd81a26052229bfa41f`):
- **Judge 1:** `claude-haiku-4-5-20251001` (`43/50` agreement with single-agent reference audit; `7/10` noisy items caught)
- **Judge 2:** `claude-sonnet-5-5` (`46/50` descriptive agreement on the 50-item audit)

Every evaluation reports **four label views**:
1. `primary`: Pairs where **both** Haiku and Sonnet mark the answerable half `entailed=true` (intersection).
2. `haiku_only`: Pairs where Haiku marks the answerable half `entailed=true`.
3. `sonnet_only`: Pairs where Sonnet marks the answerable half `entailed=true`.
4. `official`: All pairs with official MuSiQue labels.

*(Wording convention: "two-LLM-judge entailment filter; Haiku agreement with a single-agent reference audit 43/50".)*

---

## 4. Split Inventory, Hashes, and Strata

| Split | Pairs (Official) | Primary (Both Judges) | Haiku Only | Sonnet Only | Cohen's $\kappa$ | Dataset SHA-256 | Entailment Lock SHA-256 |
|---|---:|---:|---:|---:|---:|---|---|
| `dev_control` | 300 | 166 | 179 | 209 | 0.5959 | `4096dae797c0c27e2560debcbec38a6e7188eecc130a29d7395d5738ea2df65c` | `4316f5a77783a252d8c3c4eba4cc68085dde8321ece634e5f6bcfc0b82c6fd99` |
| `frozen_eval` | 300 | 151 | 160 | 211 | 0.5272 | `a7482172aafe3078ec935e9ca4fb0ade9ddaa171956205059381333f1e0c6983` | `eaddc324cd678d888287fdbdd6e0f0640377d44e5e1bea7288c57290c55116f3` |
| `frozen_eval_2` | 200 | 108 | 120 | 158 | 0.2986 | `714ed943dcb505735cc5078ac5c249ac572f2f9c53053f83b5d5332f40b83699` | `18ca36dbb0998a055114283bccf602899916c3ef1ec802fb56f0e8b5e8311cbc` |

### `H0` / `H1+` Strata & Hop Counts

`H0` = `entity_title_hits == 0` (no question entity matches a passage title); `H1+` = `entity_title_hits >= 1` (hard negatives for unanswerable halves).

| Split | View (`N`) | Ans `H0` / `H1+` | Unans `H0` / `H1+` | `2hop` / `3hop` / `4hop` |
|---|---|---:|---:|---:|
| `dev_control` | `official` (`300`) | 34 / 266 | 121 / 179 | 167 / 95 / 38 |
| `dev_control` | `primary` (`166`) | 15 / 151 | 72 / 94 | 111 / 48 / 7 |
| `frozen_eval` | `official` (`300`) | 33 / 267 | 112 / 188 | 149 / 105 / 46 |
| `frozen_eval` | `primary` (`151`) | 14 / 137 | 54 / 97 | 90 / 43 / 18 |
| `frozen_eval_2` | `official` (`200`) | 26 / 174 | 74 / 126 | 99 / 71 / 30 |
| `frozen_eval_2` | `primary` (`108`) | 13 / 95 | 37 / 71 | 59 / 42 / 7 |

---

## 5. Reproduction (No GPU Required)

Run from repository root:
```bash
python3 scripts/reproduce_phase_results.py
```
If raw MuSiQue files are present under `data/musique_raw/`, pass `--rebuild-splits` to deterministically regenerate `dev_control`, `frozen_eval`, and `frozen_eval_2` and verify their SHA-256 hashes before scoring saved predictions.
