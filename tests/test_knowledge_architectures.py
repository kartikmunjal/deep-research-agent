from src.knowledge_architectures.corpus import chunk_document
from src.knowledge_architectures.datasets import hotpot_closed_context
from src.knowledge_architectures.embeddings import HashingEmbedder
from src.knowledge_architectures.metrics import aggregate, evaluate_retrieval, exact_match
from src.knowledge_architectures.models import BenchmarkQuestion, Passage
from src.knowledge_architectures.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridReranker,
    LexicalOverlapReranker,
    SQLiteBM25Retriever,
)
from src.knowledge_architectures.statistics import holm_adjust, paired_bootstrap_ci


def _passages():
    return [
        Passage("p1", "d1", "Ada Lovelace", "Ada Lovelace wrote notes on the Analytical Engine."),
        Passage("p2", "d2", "Analytical Engine", "The Analytical Engine was designed by Charles Babbage."),
        Passage("p3", "d3", "Unrelated", "The Pacific Ocean is the largest ocean."),
    ]


def test_chunk_document_is_deterministic_and_overlapping():
    text = " ".join(f"word{i}" for i in range(20))
    first = chunk_document("doc", "Title", text, chunk_words=8, overlap_words=2)
    second = chunk_document("doc", "Title", text, chunk_words=8, overlap_words=2)
    assert [p.passage_id for p in first] == [p.passage_id for p in second]
    assert first[0].text.split()[-2:] == first[1].text.split()[:2]


def test_retrieval_arms_rank_relevant_passage():
    passages = _passages()
    bm25 = BM25Retriever(passages)
    dense = DenseRetriever(passages, HashingEmbedder(dimensions=128))
    hybrid = HybridReranker(bm25, dense, LexicalOverlapReranker(), candidate_k=3)
    for retriever in (bm25, dense, hybrid):
        results = retriever.search("Who wrote notes on the Analytical Engine?", 3)
        assert {result.passage.passage_id for result in results} >= {"p1"}
        assert [result.rank for result in results] == list(range(1, len(results) + 1))


def test_sqlite_bm25_scales_via_disk_index(tmp_path):
    index_path = tmp_path / "bm25.sqlite"
    retriever = SQLiteBM25Retriever(_passages(), index_path)
    results = retriever.search("Ada Analytical Engine", 2)
    assert results[0].passage.passage_id == "p1"

    changed = [Passage("new", "new-doc", "Fresh", "A uniquely retrievable quasar term.")]
    rebuilt = SQLiteBM25Retriever(changed, index_path)
    assert rebuilt.search("quasar", 1)[0].passage.passage_id == "new"


def test_metrics_include_joint_multihop_recall():
    passages = _passages()
    question = BenchmarkQuestion(
        "q1",
        "Who wrote notes on the machine designed by Charles Babbage?",
        ("Ada Lovelace",),
        frozenset({"p1", "p2"}),
        frozenset({"d1", "d2"}),
    )
    results = BM25Retriever(passages).search(question.question, 3)
    row = evaluate_retrieval(question, results, ks=(1, 3))
    summary = aggregate([row])
    assert summary["n"] == 1
    assert summary["recall_at"]["3"] == 1.0
    assert summary["joint_document_recall"] == 1.0
    assert exact_match("The Ada Lovelace!", question.answers) == 1.0


def test_hotpot_adapter_marks_closed_context_as_smoke():
    rows = [{
        "id": "q1",
        "question": "Who designed it?",
        "answer": "Charles Babbage",
        "context": {
            "title": ["Analytical Engine", "Other"],
            "sentences": [["Charles Babbage designed it."], ["Unrelated text."]],
        },
        "supporting_facts": {"title": ["Analytical Engine"], "sent_id": [0]},
    }]
    passages, questions = hotpot_closed_context(rows)
    assert len(passages) == 2
    assert questions[0].metadata["corpus_scope"] == "closed_context_smoke"
    assert questions[0].gold_passage_ids


def test_statistics_are_paired_and_holm_monotone():
    effect, lower, upper = paired_bootstrap_ci([1, 1, 0], [0, 0, 0], samples=500, seed=2)
    assert lower <= effect <= upper
    adjusted = holm_adjust([0.01, 0.03, 0.2])
    assert adjusted[0] <= adjusted[1] <= adjusted[2]
