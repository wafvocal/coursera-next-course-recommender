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


def test_cluster_bootstrap_contains_difference_and_widens():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 25)
    shift = rng.normal(0, 0.3, 40)[clusters]
    a = (rng.random(1000) < 0.5 + shift.clip(-0.4, 0.4)).astype(float)
    b = (rng.random(1000) < 0.5).astype(float)
    diff, low, high = ev.cluster_bootstrap_difference(
        a, b, clusters, 500, 1)
    assert low <= diff <= high
    flat_low, flat_high = ev.bootstrap_interval(a - b, 500, 1)
    assert high - low > flat_high - flat_low


def test_cluster_sign_flip_floor_and_null():
    a = np.ones(200)
    b = np.zeros(200)
    clusters = np.arange(200) % 50
    _, p = ev.cluster_sign_flip(a, b, clusters, 999, 3)
    assert p == pytest.approx(1 / 1000)
    _, p_same = ev.cluster_sign_flip(a, a, clusters, 999, 3)
    assert p_same == 1.0


def test_holm_and_bh_known_values():
    p = [0.01, 0.04, 0.03]
    assert np.allclose(ev.holm(p), [0.03, 0.06, 0.06])
    assert np.allclose(ev.benjamini_hochberg(p), [0.03, 0.04, 0.04])


def test_compare_pairs_calls_identical_models_equivalent():
    rng = np.random.default_rng(5)
    hit = (rng.random(2000) < 0.3).astype(float)
    per_user = {"a": (hit, hit), "b": (hit.copy(), hit.copy())}
    table = ev.compare_pairs(per_user, [("a", "b")],
                                     np.arange(2000) % 100, 200, 199, 1)
    assert table.loc[0, "equivalent"]
    assert table.loc[0, "difference"] == 0


def test_snips_effective_sample_size():
    est, ess = ev.snips([1, 0, 1, 0], [1, 1, 1, 1])
    assert est == 0.5 and ess == 4
    _, ess_skew = ev.snips([1, 0], [9, 1])
    assert ess_skew < 2


def test_snips_cluster_difference_matches_point_and_brackets_it():
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 40, 2000)
    popularity = (clusters + 1).astype(float)
    a = rng.random(2000) < 0.4
    b = rng.random(2000) < 0.3
    diff, low, high = ev.snips_cluster_difference(
        a, b, popularity, clusters, 1.0, 500, 1)
    w = 1.0 / popularity
    expected = (w * (a.astype(float) - b)).sum() / w.sum()
    assert diff == pytest.approx(expected)
    assert low < diff < high


def test_snips_cluster_difference_of_identical_models_is_zero():
    clusters = np.repeat(np.arange(10), 5)
    hit = np.tile([1.0, 0.0, 1.0, 0.0, 0.0], 10)
    diff, low, high = ev.snips_cluster_difference(
        hit, hit, np.full(50, 3.0), clusters, 0.5, 100, 2)
    assert diff == low == high == 0.0


def test_wilson_interval_contains_rate_and_handles_extremes():
    low, high = ev.wilson_interval(np.array([1, 0, 1, 1]))
    assert low < 0.75 < high
    low, high = ev.wilson_interval(np.zeros(50))
    assert low == pytest.approx(0, abs=1e-12) and 0 < high < 0.1
    assert all(np.isnan(ev.wilson_interval(np.array([]))))


def test_group_intervals_follow_group_order():
    per_user = {"m": (np.array([1, 1, 0, 0, 0, 0]), np.zeros(6))}
    groups = np.array(["a", "a", "b", "b", "b", "b"])
    low, high = ev.group_intervals(per_user, groups, ["b", "a"])["m"]
    assert high[0] < high[1] and low[0] < low[1]


def test_balanced_average_weights_groups_equally():
    per_user = {"m": (np.array([1.0, 1.0, 1.0, 0.0]), np.zeros(4))}
    groups = np.array(["a", "a", "a", "b"])
    table = ev.balanced_average(per_user, groups)
    assert table.loc["m", "hit_rate"] == pytest.approx(0.75)
    assert table.loc["m", "balanced_hit_rate"] == pytest.approx(0.5)


def test_inverse_popularity_weights_favor_rare_targets():
    hit = np.array([1.0, 0.0, 0.0, 0.0])
    popularity = np.array([1, 100, 100, 100])
    table = ev.inverse_popularity_estimates({"m": (hit, hit)}, popularity,
                                            powers=(0.0, 1.0))
    assert table.loc["m", "power 0"] == pytest.approx(0.25)
    assert table.loc["m", "power 1"] == pytest.approx(100 / 103)
    assert table.attrs["ess"][0.0] == pytest.approx(4)


def test_debiased_samples_are_reproducible_and_skip_unknown_targets():
    rng = np.random.default_rng(0)
    hit = rng.integers(0, 2, 200).astype(float)
    popularity = rng.integers(1, 50, 200)
    popularity[:10] = 0
    per_user = {"m": (hit, hit)}
    first = ev.debiased_samples(per_user, popularity, 0.2, 3, 7)
    second = ev.debiased_samples(per_user, popularity, 0.2, 3, 7)
    assert first.equals(second)
    assert first.loc["m", "draw_low"] <= first.loc["m", "hit_rate"]
    assert first.loc["m", "hit_rate"] <= first.loc["m", "draw_high"]
