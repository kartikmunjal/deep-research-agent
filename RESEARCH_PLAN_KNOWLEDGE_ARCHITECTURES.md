# Knowledge Architecture and Tool-Use Learning

Status: preregistered design; no benchmark results are claimed until the phase
gates below are satisfied.

## Research question

How does the structure of a public knowledge source change what a research
agent can retrieve at matched cost, and can verifiable reinforcement learning
teach a small model to use that source more effectively?

The motivating product failure is generic: removing semantic search from a
developer knowledge tool can preserve keyword lookup while destroying the
ability to recover paraphrased or multi-hop evidence. All experiments in this
track use public corpora and redistributable annotations.

## Primary hypotheses

1. Dense retrieval improves paraphrase recall over BM25, while BM25 remains
   stronger for rare entities and exact strings.
2. Hybrid retrieval plus reranking improves multi-hop evidence recall over
   either retriever alone at the same final context budget.
3. Hierarchical or entity-linked indexes improve multi-hop answer accuracy over
   flat chunks at matched tool-call and retrieved-token budgets.
4. SFT on correctness-filtered traces improves tool syntax and citation
   behavior; GRPO adds value only if its gains survive a reward-hacking audit.
5. Full-history or unconstrained search policies can optimize proxy reward by
   over-searching or citing unread documents; cost and read-before-cite checks
   are therefore first-class evaluation metrics.

## Phase gates

| Phase | Weeks | Deliverable | Gate |
|---|---:|---|---|
| 0. Corpus and baselines | 1–2 | Public 100K–500K passage corpus; BM25, dense, hybrid+rereanker; Recall@k, MRR, answer EM | Within a few points of a published baseline on a standard multi-hop set; hypotheses frozen before comparison |
| 1. Failure-mode set | 3–5 | 300–500 questions spanning multi-hop, aggregation, conflict/time, abstention, long-document needles, and entity ambiguity | 100+ hand-verified; one-week self-relabel agreement >=0.90; any LLM judge validated against human labels; significant model differences on >=3 modes |
| 2. Information architectures | 6–8 | Flat, hierarchical, entity-linked, decomposed-query, single-shot, and iterative search under matched budgets | Paired confidence intervals with Holm correction; improvement over flat chunks or an explicit null result |
| 3. SFT and GRPO | 9–12 | Qwen2.5 0.5B–1.5B LoRA SFT, then GRPO with verifiable reward | Held-out preregistered comparison against prompted and SFT-only baselines; reward-hacking audit; RTX 3070 or <=$60 rental |
| 4. Release | 13–14 | Public eval set, datasheet, frozen artifacts, reproduction script | Fresh clone reproduces the headline table |

## Phase 0 protocol

### Corpus

- Primary benchmark: **2WikiMultiHopQA**, using the published retrieval-corpus
  construction that collects paragraphs from Wikipedia pages represented in
  the dataset (approximately 430K passages). This fits the preregistered
  100K–500K range and provides multi-hop answers plus supporting facts.
- HotpotQA distractor contexts remain a fast closed-context smoke fixture only;
  Hotpot full-wiki is approximately 5.2M passages and is outside this phase's
  intended scale.
- A pinned arXiv subset remains a later domain-transfer arm, not a substitute
  selected after seeing 2Wiki results.
- Store document IDs, source revision/date, title, section path, passage text,
  character offsets, and content hash.
- Publish build scripts and hashes rather than silently mutating the corpus.
- Freeze the dataset repository revision and split list in the corpus manifest.

### Retrieval arms

- `bm25`: lexical baseline.
- `dense`: normalized embedding cosine similarity.
- `hybrid_rerank`: reciprocal-rank fusion of BM25 and dense candidates,
  followed by a cross-encoder reranker.

The initial dense baseline is
`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`; the initial reranker is
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Both revisions are pinned in result
artifacts. MiniLM was selected before any quality result because the 430K
passage embedding run must fit the preregistered RTX 3070 compute budget.

The candidate pool, final `k`, and index corpus are fixed before evaluation.
Latency, retrieved tokens, and model/tool calls are recorded alongside quality.

### Metrics

- Evidence Recall@1, @5, @10, and @20.
- MRR of the first gold evidence passage.
- Joint evidence recall for questions requiring multiple supporting documents.
- Answer exact match using the benchmark's normalization rules.
- Query latency and retrieved-token count.

### Statistical analysis

- Report paired bootstrap 95% confidence intervals for arm differences.
- Use question-level paired resampling.
- Apply Holm correction to the family of architecture-vs-flat comparisons.
- Report effect sizes and nulls; do not select a metric after seeing results.

## Phase 1 annotation protocol

Each item records the answer, supporting document IDs, minimal evidence spans,
failure-mode label, answerability, temporal cutoff where relevant, and an
adjudication note. At least 100 items receive manual verification. The same
annotator re-labels a blinded sample after seven days; agreement is reported
with raw agreement and an appropriate chance-corrected statistic.

LLM judges are auxiliary only. A judge must be compared with the verified
human subset, including confusion matrices by failure mode, before judge-based
scores appear in a result table.

## Phase 2 budget matching

All architecture comparisons use the same maximum tool calls, retrieval
candidate count, reranker calls, final evidence tokens, and answer-model token
budget. Iterative agents may spend the budget adaptively but may not exceed it.

## Phase 3 reward

The initial verifiable reward is:

`R = answer_match + citation_correctness + abstention_correctness - tool_cost`

Each component is logged separately. The audit includes citing without reading,
fabricated document IDs, repeated/duplicate search, unnecessary tool calls,
answer leakage, verbosity exploits, and reward gains accompanied by worse
held-out exact match.

## Claim policy

Until a gate is met, README language describes infrastructure and hypotheses,
not model performance. Synthetic fixtures are smoke tests. Pilot-set results do
not become headline numbers. Null results remain results.
