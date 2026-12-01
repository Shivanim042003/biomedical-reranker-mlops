import pytest
from src.metrics import hit_at_k, reciprocal_rank, recall_at_k, ndcg_at_k, evaluate

RANKED = ["d5", "d2", "d1", "d9", "d4"]
REL = {"d2": 1, "d9": 1}


def test_hit_at_k():
    assert hit_at_k(RANKED, REL, 1) == 0
    assert hit_at_k(RANKED, REL, 2) == 1
    assert hit_at_k(RANKED, REL, 3) == 1


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, REL) == 0.5
    assert reciprocal_rank(["d2", "d9"], REL) == 1.0


def test_reciprocal_rank_respects_cutoff():
    # first relevant doc is at position 4, outside the top 3
    assert reciprocal_rank(RANKED, {"d9": 1}, k=3) == 0.0


def test_recall_at_k():
    assert recall_at_k(RANKED, REL, 2) == 0.5
    assert recall_at_k(RANKED, REL, 5) == 1.0


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["d2", "d9", "d1"], REL, 3) == pytest.approx(1.0)


def test_ndcg_known_value():
    assert ndcg_at_k(RANKED, REL, 5) == pytest.approx(0.651, abs=1e-3)


def test_ndcg_rewards_higher_grade_first():
    graded = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], graded, 2) > ndcg_at_k(["b", "a"], graded, 2)


def test_nothing_relevant_found_scores_zero():
    assert hit_at_k(["x", "y"], REL, 2) == 0
    assert reciprocal_rank(["x", "y"], REL) == 0.0
    assert ndcg_at_k(["x", "y"], REL, 2) == 0.0


def test_empty_ranking_and_k_larger_than_list():
    assert hit_at_k([], REL, 5) == 0
    assert recall_at_k(["d2"], REL, 100) == 0.5


def test_query_with_no_relevant_docs_does_not_crash():
    assert recall_at_k(RANKED, {}, 5) == 0.0
    assert ndcg_at_k(RANKED, {}, 5) == 0.0


def test_evaluate_returns_per_query_scores_and_missing_query_is_zero():
    qrels = {"q1": REL, "q2": {"z": 1}}
    run = {"q1": RANKED}  # q2 missing from the run
    scores = evaluate(run, qrels, hit_at_k, 3)
    assert scores == {"q1": 1, "q2": 0}
