import numpy as np
import pytest

from nextcourse import evaluation as ev


def test_hit_positions_finds_first_match_and_misses():
    recs = np.array([[3, 1, 2], [0, 4, 5], [7, 8, 9]])
    targets = np.array([1, 5, 6])
    assert ev.hit_positions(recs, targets).tolist() == [1, 2, -1]


def test_hit_positions_ignores_invalid_slots():
    recs = np.array([[3, 1, 2]])
    valid = np.array([[True, False, True]])
    assert ev.hit_positions(recs, np.array([1]), valid).tolist() == [-1]


def test_unknown_target_never_hits():
    recs = np.array([[0, 1, 2]])
    assert ev.hit_positions(recs, np.array([-1])).tolist() == [-1]


def test_per_user_metrics_ndcg_values():
    hit, ndcg = ev.per_user_metrics(np.array([0, 1, 3, -1]))
    assert hit.tolist() == [1.0, 1.0, 1.0, 0.0]
    expected = [1.0, 1 / np.log2(3), 1 / np.log2(5), 0.0]
    assert ndcg == pytest.approx(expected)


def test_bootstrap_interval_is_reproducible_and_brackets_mean():
    values = np.random.default_rng(0).binomial(1, 0.3, 2000).astype(float)
    low, high = ev.bootstrap_interval(values, 500, seed=1)
    assert low < values.mean() < high
    assert (low, high) == ev.bootstrap_interval(values, 500, seed=1)


def test_bootstrap_interval_of_constant_is_a_point():
    low, high = ev.bootstrap_interval(np.ones(50), 100, seed=0)
    assert low == high == 1.0


def test_paired_permutation_identical_models():
    scores = np.random.default_rng(0).random(300)
    diff, p = ev.paired_permutation(scores, scores, 999, seed=0)
    assert diff == 0.0
    assert p == 1.0


def test_paired_permutation_reaches_its_floor():
    first = np.ones(500)
    second = np.zeros(500)
    diff, p = ev.paired_permutation(first, second, 999, seed=0)
    assert diff == 1.0
    assert p == pytest.approx(1 / 1000)


def test_paired_permutation_is_symmetric():
    rng = np.random.default_rng(3)
    first, second = rng.random(200), rng.random(200)
    d1, p1 = ev.paired_permutation(first, second, 499, seed=5)
    d2, p2 = ev.paired_permutation(second, first, 499, seed=5)
    assert d1 == pytest.approx(-d2)
    assert p1 == p2
    assert 0 < p1 <= 1


def test_catalog_coverage():
    recs = np.array([[0, 1], [1, 2]])
    assert ev.catalog_coverage(recs, 6) == pytest.approx(0.5)
