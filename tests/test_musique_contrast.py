"""Unit tests for MuSiQue contrast dataset builder helpers."""

from __future__ import annotations

from scripts.build_musique_contrast import (
    K_TOTAL_PARAGRAPHS,
    norm_text,
    norm_title,
    select_paragraphs,
    split_dev_components,
)


def _para(idx: int, title: str, supp: bool) -> dict:
    return {
        "idx": idx,
        "title": title,
        "paragraph_text": f"Text for {title} ({idx}).",
        "is_supporting": supp,
    }


def test_select_paragraphs_keeps_all_supporting_and_fixed_total():
    row = {
        "id": "2hop__1",
        "answerable": True,
        "paragraphs": [
            _para(0, "Dist0", False),
            _para(1, "Supp1", True),
            _para(2, "Dist2", False),
            _para(3, "Dist3", False),
            _para(4, "Supp4", True),
            _para(5, "Dist5", False),
            _para(6, "Dist6", False),
            _para(7, "Dist7", False),
        ],
    }
    chosen = select_paragraphs(row, k_total=K_TOTAL_PARAGRAPHS)
    assert chosen is not None
    assert len(chosen) == K_TOTAL_PARAGRAPHS
    assert {p["idx"] for p in chosen if p["is_supporting"]} == {1, 4}
    assert sum(p["is_supporting"] for p in chosen) == 2


def test_split_dev_components_rejects_impossible_target():
    eligible = []
    for i in range(6):
        title_a = f"Shared_{i // 2}"
        title_b = f"Unique_{i}"
        pair = {
            True: {
                "id": f"2hop__p{i}",
                "paragraphs": [
                    _para(0, title_a, True),
                    _para(1, title_b, True),
                ],
            },
            False: {
                "id": f"2hop__p{i}",
                "paragraphs": [_para(0, title_a, True)],
            },
        }
        eligible.append((f"2hop__p{i}", pair))

    import pytest
    with pytest.raises(RuntimeError):
        split_dev_components(eligible, target_each=3, seed=42)


def test_split_dev_components_exact_disjoint_packing():
    eligible = []
    # Two pairs share Shared_0, two share Shared_1, four are singletons
    groups = [
        ("Shared_0", "U0"),
        ("Shared_0", "U1"),
        ("Shared_1", "U2"),
        ("Shared_1", "U3"),
        ("Solo_0", "U4"),
        ("Solo_1", "U5"),
    ]
    for i, (ta, tb) in enumerate(groups):
        pair = {
            True: {
                "id": f"2hop__p{i}",
                "paragraphs": [_para(0, ta, True), _para(1, tb, True)],
            },
            False: {"id": f"2hop__p{i}", "paragraphs": []},
        }
        eligible.append((f"2hop__p{i}", pair))

    a_ids, b_ids = split_dev_components(eligible, target_each=3, seed=7)
    assert len(a_ids) == 3 and len(b_ids) == 3
    by_id = dict(eligible)
    a_titles = {
        norm_title(p["title"])
        for q in a_ids
        for p in by_id[q][True]["paragraphs"]
        if p["is_supporting"]
    }
    b_titles = {
        norm_title(p["title"])
        for q in b_ids
        for p in by_id[q][True]["paragraphs"]
        if p["is_supporting"]
    }
    assert a_titles.isdisjoint(b_titles)


def test_norm_helpers():
    assert norm_title("Foo (disambiguation)") == "foo"
    assert norm_text("Beyoncé's, Inc.") == "beyonce s inc"
