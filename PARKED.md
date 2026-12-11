# Parked Workstreams and Frozen Artifacts

Date parked: 2026-12-08  
Status: **Frozen as-is; nothing deleted; untouched and unused for tuning.**

This file records workstreams parked before pivoting to the scaled MuSiQue contrast benchmark and reader qualification track.

## 1. Natural Date-Conflict Cohort and Transcription Reviews

- **Reason parked:** The 6-item archival date-conflict cohort does not satisfy any active roadmap phase requirement and remains under-populated relative to its target (2 same-event disagreement candidates and 4 control recipes drafted vs. 6 disagreements targeted; 0 admitted, 0 scored).
- **Windows storage location (`norgate`):** `C:\deep-research-agent-kb\artifacts\kb_natural_conflict_sources_v1` (564 files retained untouched).
- **Mac research scripts/notes mirror:** `/Users/kartikmunjal/Downloads/abc/deep_research_natural_conflict_*` (retained untouched).

### Frozen Review Artifacts (Verified on `norgate`)

| Item | Artifact | SHA-256 | Frozen State |
|---|---|---|---|
| Ruth review | `kb_natural_conflict_sources_v1/ruth_transcription_blind_v1.zip` | `5e1df7c8b8351c1db0f571f5a21ae7ae4cbea284bf82bc0bf2483d13d9bc6d14` | Blind transcription packet; unsubmitted / intake not run |
| Keaton review | `kb_natural_conflict_sources_v1/keaton_transcription_blind_v1.zip` | `d0fdf2eb5a96d6f4e554acaad26684779b312038215436e53eaad29405e7eb8a` | Blind transcription packet; unsubmitted / intake not run |
| Marx review | `kb_natural_conflict_sources_v1/marx_transcription_blind_v1.zip` | `41d4915307ef078b647cb5801172e87fa93ecced90170c11c91128e334631aec` | Blind transcription packet; unsubmitted / intake not run |
| Chevalier lock | `kb_natural_conflict_sources_v1/chevalier_transcription_lock_v1.json` | `d2e8a3f59547334a47d27e20e6150a9a6b94dbaef21925ffdb587a9dcf7d3fa5` | Transcription locked (`archive_sha256`: `7598246f8abfdd750c635f163c76f6b502c2b5f51c927f702b49e2a531f8b475`, `submission_sha256`: `f13bef1251288de192ac27a25e3ccd5c6c4f28e2f24faae52db329c2ab3a4db1`); lineage independence unresolved |

### Other Parked Cohort Leads & Unrun Scripts

- **Additional leads/locks retained untouched:** Lead Belly (record-disagreement lock only), Smith (death certificate has age, blank birth date; AI-attributed census submission excluded), Patton and Jefferson (census scans pinned; draft card scans missing), Morton, Berlin, Eliot, Armstrong, Oliver, Canary, The General.
- **Unrun pipeline scripts:** `deep_research_natural_conflict_candidate_packets.py`, `deep_research_natural_conflict_run.py`, `deep_research_natural_conflict_score_gate.py`.

## 2. Frozen Evaluation and Prior Sets (Untouched / Unused for Tuning)

All prior frozen evaluation sets, locks, predictions, and adapters remain untouched on `norgate` (`C:\deep-research-agent-kb\artifacts\`) and must not be modified or used for threshold/hyperparameter tuning:

- **46-item frozen pilot eval:** `kb_revised_sft_eval_v1/reviewer_handoff_v1` (packet SHA-256 `27a2c2251a5ff4ed6f0888b75f6958e278416d30e146370be21a2492061a86f1`; `kb_revised_answer_sft_pilot_v1_eager`).
- **142-packet multi-family holdout:** `kb_multi_family_holdout/reviewer_handoff_v1` (lock SHA-256 `77291ccf0caea1774604ae473b951d58dfb17ae7abdc1132840823fe8a8ca5fe`; predictions SHA-256 `53f6996d239aadcfc3dbb66932a8c99a6687a8a5ead4a92e64316cb58245e4ea`).
- **108-packet adjudicated natural transfer:** `natural_transfer_v1/disagreement_review_v1/reconciled_reference_v1.json` (SHA-256 `81228ecb54d0e84253c32985db346d92e8d2ea34388e0bb768d5ceaa8f94c7e0`).
- **Official IRCoT 500:** `ircot_processed_official_v1.zip` (`271fff07efb120a71739c89ab69ab10f4c00059e74b2f7b451a607158c364906`), `ircot_local_answer_em_cap512_v1.jsonl` (`503226bdb936f7fcfe72ecca755c43303ab7913b0fb39902e97e255cf28e8562`).
- **Split 48 supervision eval:** `kb_split_supervision_eval_v1` (baseline SHA-256 `217058496470a91be8fee30582ac87dfa31bd901dca3bf62945eb2c7af70a060`).
- **Prior date/event sets:** `kb_date_transfer_v1`, `kb_date_conflict_controls_v1`, `kb_event_attribution_review_v1`.
- **Feasibility / pending artifacts:** `kb_long_needle_dev_v1`, `kb_section_volcanic_v1/abstention_review_v1`, `bridge_split_dev_v1/blinded_evidence_v1`, and the pending 120-item delayed repeat.

---

## 3. Closed Phase: MuSiQue-Full Contrast KB Reader (2026-12-11)

- **Status:** **Phase closed; no further training.** All results, cost ledger, operating-curve diagnosis, and limitations are recorded in [`RESULTS_KB_READER.md`](RESULTS_KB_READER.md) and [`DATASHEET_MUSIQUE_CONTRAST.md`](DATASHEET_MUSIQUE_CONTRAST.md).
- **Frozen evaluation splits (untouched):** `dev_control` (`300` official / `166` primary), `frozen_eval` (`300` official / `151` primary), and `frozen_eval_2` (`200` official / `108` primary).
- **Recorded arm promotion statuses:** `arm (a)` SFT (*not promoted*), `arm (b)` DPO (*not promoted*), `sft_fallback` (*not promoted*, collapse alarm), `SFT -> DPO` (*not promoted*, `H1+` collapse alarm), `GRPO` (*not promoted*, threshold shift without better `H1+` discrimination).

