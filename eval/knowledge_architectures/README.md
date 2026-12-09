# Knowledge Architecture Evaluation

This track measures how corpus and index structure affect retrieval and
agentic search. It is separate from GAIA and the legacy web-search harness.

## Evidence modes

- `closed_context_smoke`: passages are assembled from the contexts attached to
  selected benchmark questions. This validates plumbing only.
- `open_corpus_benchmark`: questions are retrieved against a pinned public
  corpus built independently of the evaluation questions. Only this mode may
  support benchmark claims.

The result artifact must set `benchmark_claims_allowed=true` before any metric
is copied into the project README. Hashing embeddings and lexical overlap
reranking are smoke components and always disable benchmark claims.

## Phase 0 quick start

```bash
python scripts/build_knowledge_corpus.py \
  --dataset hotpot_qa \
  --config distractor \
  --split validation \
  --limit 100 \
  --output-dir data/knowledge_architectures/hotpot_smoke

python scripts/run_retrieval_baselines.py \
  --data-dir data/knowledge_architectures/hotpot_smoke \
  --output eval/knowledge_architectures/results/hotpot_smoke.json
```

For the real arm, install `pip install -e '.[knowledge]'`, build a pinned
open-corpus passage file, and use explicit model names. Phase 0 uses the
published 2WikiMultiHopQA corpus construction (approximately 430K passages),
which fits the preregistered range:

```bash
python scripts/build_knowledge_corpus.py \
  --mode 2wiki-open \
  --split validation \
  --revision <PINNED_HF_COMMIT> \
  --output-dir data/knowledge_architectures/2wiki

python scripts/run_retrieval_baselines.py \
  --data-dir data/knowledge_architectures/2wiki \
  --dense-model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 \
  --dense-revision <PINNED_MODEL_COMMIT> \
  --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --reranker-revision <PINNED_MODEL_COMMIT> \
  --device cuda \
  --embedding-batch-size 128 \
  --reranker-batch-size 128 \
  --candidate-k 20 \
  --output eval/knowledge_architectures/results/2wiki_baselines.json
```

The exact model revisions must be recorded before the held-out run. These model
IDs are frozen engineering defaults selected before quality results; MiniLM is
used so the 430K-passage run stays within the RTX 3070 compute budget.

Large corpus, model, index, and checkpoint files belong on the Windows RTX
3070 host, not in this repository. Only manifests, per-question metrics, and
small reproducibility reports should be copied back.

On Windows, `scripts/run_2wiki_baseline.ps1` contains the pinned baseline
configuration. Launch it detached with redirected logs so an SSH disconnect
does not terminate indexing or evaluation.

## Required result fields

- corpus source, revision, hash, passage count, and `corpus_scope`
- query set split and hash
- retrieval model names and versions
- Recall@1/5/10/20, MRR, joint evidence recall, answer exact match
- per-question outputs for paired intervals
- latency, candidate count, final context tokens, and tool-call budget
- `benchmark_claims_allowed`

Answer exact match is evaluated after retrieval once an answer-producing model
is added. Phase 0 retrieval artifacts must not silently report retrieval-only
runs as end-to-end QA results.
