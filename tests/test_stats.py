import pytest
from src.stats import paired_bootstrap


def _scores(value, n=50):
    return {f"q{i}": value for i in range(n)}


def test_identical_systems_have_zero_gain_and_are_not_significant():
    r = paired_bootstrap(_scores(0.5), _scores(0.5))
    assert r["mean_gain"] == 0.0
    assert r["significant"] is False


def test_consistent_gain_is_significant():
    r = paired_bootstrap(_scores(0.6), _scores(0.5))
    assert r["mean_gain"] == pytest.approx(0.1)
    assert r["ci_low"] > 0
    assert r["significant"] is True


def test_noisy_gain_that_averages_to_zero_is_not_significant():
    a = {f"q{i}": (1.0 if i % 2 == 0 else 0.0) for i in range(50)}
    b = {f"q{i}": (0.0 if i % 2 == 0 else 1.0) for i in range(50)}
    r = paired_bootstrap(a, b)
    assert r["mean_gain"] == 0.0
    assert r["ci_low"] < 0 < r["ci_high"]
    assert r["significant"] is False


def test_same_seed_gives_same_result():
    a = {f"q{i}": (i % 7) / 10 for i in range(50)}
    b = {f"q{i}": (i % 5) / 10 for i in range(50)}
    assert paired_bootstrap(a, b, seed=1) == paired_bootstrap(a, b, seed=1)


def test_different_queries_raise_an_error():
    with pytest.raises(ValueError):
        paired_bootstrap({"q1": 1.0}, {"q2": 1.0})
