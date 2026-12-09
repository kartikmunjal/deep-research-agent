.PHONY: install install-dev install-knowledge demo eval eval-offline knowledge-smoke-corpus knowledge-smoke-baselines knowledge-2wiki-corpus knowledge-2wiki-baselines safety-data safety-dry-run safety-offline safety-v2-data safety-v2-dry-run safety-v3-data safety-v3-dry-run safety-v3-canary safety-v4-data safety-v4-dry-run compare-architectures summarize-latest summarize-live test

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

install-knowledge:
	$(PYTHON) -m pip install -e ".[dev,knowledge]"

demo:
	$(PYTHON) demo.py "$(QUESTION)"

eval:
	$(PYTHON) -m eval.harness

eval-offline:
	$(PYTHON) -m eval.harness --offline

knowledge-smoke-corpus:
	$(PYTHON) scripts/build_knowledge_corpus.py --limit 100 --output-dir data/knowledge_architectures/hotpot_smoke

knowledge-smoke-baselines:
	$(PYTHON) scripts/run_retrieval_baselines.py --data-dir data/knowledge_architectures/hotpot_smoke --output eval/knowledge_architectures/results/hotpot_smoke.json

knowledge-2wiki-corpus:
	@test -n "$(KNOWLEDGE_REVISION)" || (echo "Set KNOWLEDGE_REVISION to a pinned Hugging Face commit" && exit 1)
	$(PYTHON) scripts/build_knowledge_corpus.py --mode 2wiki-open --split validation --revision $(KNOWLEDGE_REVISION) --output-dir data/knowledge_architectures/2wiki

knowledge-2wiki-baselines:
	@test -n "$(DENSE_REVISION)" || (echo "Set DENSE_REVISION to a pinned model commit" && exit 1)
	@test -n "$(RERANKER_REVISION)" || (echo "Set RERANKER_REVISION to a pinned model commit" && exit 1)
	$(PYTHON) scripts/run_retrieval_baselines.py --data-dir data/knowledge_architectures/2wiki --dense-model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 --dense-revision $(DENSE_REVISION) --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker-revision $(RERANKER_REVISION) --device cuda --embedding-batch-size 128 --reranker-batch-size 128 --output eval/knowledge_architectures/results/2wiki_baselines.json

safety-data:
	$(PYTHON) scripts/build_safety_eval_dataset.py

safety-dry-run:
	$(PYTHON) -m eval.safety.harness --dry-run

safety-offline:
	$(PYTHON) -m eval.safety.harness --offline

safety-v2-data:
	$(PYTHON) scripts/build_safety_eval_v2_dataset.py

safety-v2-dry-run:
	$(PYTHON) -m eval.safety_v2.harness --dry-run

safety-v3-data:
	$(PYTHON) scripts/build_safety_eval_v3_dataset.py

safety-v3-dry-run:
	$(PYTHON) -m eval.safety_v3.harness --dry-run

safety-v3-canary:
	$(PYTHON) -m eval.safety_v3.canary_harness

safety-v4-data:
	$(PYTHON) scripts/build_safety_eval_v4_dataset.py

safety-v4-dry-run:
	$(PYTHON) -m eval.safety_v4.harness --dry-run

compare-architectures:
	$(PYTHON) scripts/compare_architectures.py --offline

summarize-latest:
	$(PYTHON) -m eval.summarize_results --latest

test:
	$(PYTHON) -m pytest -q


summarize-live:
	$(PYTHON) -m eval.summarize_results --latest --mode live_api --require-live
