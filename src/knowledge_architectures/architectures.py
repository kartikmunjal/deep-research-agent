"""Matched-budget architecture wrappers for Phase 2 retrieval experiments."""

from __future__ import annotations

from collections import defaultdict
from .models import Passage, SearchResult
from .retrieval import Retriever


class FlatChunks:
    name = "flat_chunks"
    def __init__(self, base: Retriever): self.base = base
    def search(self, query: str, k: int) -> list[SearchResult]: return self.base.search(query, k)


class HierarchicalSections:
    """Approximate hierarchy by promoting document/title diversity."""
    name = "hierarchical_sections"
    def __init__(self, base: Retriever): self.base = base
    def search(self, query: str, k: int) -> list[SearchResult]:
        candidates = self.base.search(query, max(k * 3, k))
        chosen, seen = [], set()
        for result in candidates:
            key = result.passage.document_id
            if key not in seen or len(chosen) < k // 2:
                chosen.append(result); seen.add(key)
            if len(chosen) == k: break
        return [SearchResult(r.passage, r.score, i, self.name, r.metadata) for i, r in enumerate(chosen, 1)]


class EntityLinked:
    """Expand the first retrieved document before filling remaining slots."""
    name = "entity_linked"
    def __init__(self, base: Retriever, passages: list[Passage]):
        self.base, self.by_doc = base, defaultdict(list)
        for passage in passages: self.by_doc[passage.document_id].append(passage)
    def search(self, query: str, k: int) -> list[SearchResult]:
        seeds = self.base.search(query, max(2, k // 2))
        expanded = []
        for seed in seeds:
            expanded.extend(self.by_doc[seed.passage.document_id][:2])
        seen = set(); output = []
        for passage in expanded + [r.passage for r in self.base.search(query, k)]:
            if passage.passage_id in seen: continue
            seen.add(passage.passage_id); output.append(SearchResult(passage, 0.0, len(output) + 1, self.name))
            if len(output) == k: break
        return output


class IterativeSearch:
    """Two retrieval calls under an explicit fixed call budget."""
    name = "iterative_search"
    def __init__(self, base: Retriever, calls: int = 2): self.base, self.calls = base, calls
    def search(self, query: str, k: int) -> list[SearchResult]:
        results = self.base.search(query, k)
        for _ in range(max(0, self.calls - 1)):
            terms = " ".join(r.passage.title for r in results[:2])
            results = self.base.search(f"{query} {terms}", k)
        return [SearchResult(r.passage, r.score, i, self.name, r.metadata) for i, r in enumerate(results, 1)]
