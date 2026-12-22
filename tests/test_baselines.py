import datetime as dt

import numpy as np
import pandas as pd
import pytest

from nextcourse import baselines as bl
from nextcourse import recommenders as rec


@pytest.fixture
def train():
    # u0: c0 -> c1, u1: c0 -> c2, u2: c0 -> c1 -> c3, u3: c3
    rows = [("u0", "c0", 1), ("u0", "c1", 5),
            ("u1", "c0", 2), ("u1", "c2", 6),
            ("u2", "c0", 3), ("u2", "c1", 7), ("u2", "c3", 9),
            ("u3", "c3", 8)]
    frame = pd.DataFrame(rows, columns=["reviewers", "course_id", "day"])
    frame["date"] = [dt.date(2020, 1, day) for day in frame["day"]]
    frame["rating"] = 5
    return frame.drop(columns="day")


@pytest.fixture
def inter(train):
    return rec.Interactions(train)


def test_recent_popularity_counts_only_the_window(inter, train):
    score = bl.recent_popularity_scorer(inter, train, days=3)
    # Dates 6 to 9 January: c2 once, c1 once, c3 twice
    assert score(np.array([0]))[0].tolist() == [0, 1, 1, 2]


def test_institution_popularity_ranks_known_institutions_first(inter):
    institutions = pd.Series({"c0": "A", "c1": "A", "c2": "B", "c3": "B"})
    score = bl.institution_popularity_scorer(inter, institutions)
    recs, _ = rec.top_k(score, inter, k=3, batch=4, rows=np.array([3]))
    # u3 knows B through c3, so c2 (B) comes before the more popular c0
    assert recs[0].tolist() == [2, 0, 1]


def test_transitions_count_consecutive_pairs(inter, train):
    score, counts = bl.transition_scorer(inter, train)
    assert counts[0].tolist() == [0, 2, 1, 0]
    assert counts[1].tolist() == [0, 0, 0, 1]
    # u0's latest course is c1, whose only successor is c3
    assert score(np.array([0]))[0].tolist() == [0, 0, 0, 1]


def test_popularity_exponent_spans_confidence_and_cosine(inter):
    _, conf = bl.popularity_knn_scorer(inter.binary, alpha=1.0)
    _, cos = bl.popularity_knn_scorer(inter.binary, alpha=0.5)
    # c0 is reviewed by 3 learners, c1 by 2, and they share 2
    assert conf[0, 1] == pytest.approx(2 / 3)
    assert conf[1, 0] == pytest.approx(2 / 2)
    assert cos[0, 1] == pytest.approx(2 / np.sqrt(6))
    assert np.allclose(cos, rec.item_cosine(inter.binary))


def test_shrinkage_lowers_every_similarity(inter):
    _, plain = bl.popularity_knn_scorer(inter.binary, 0.5)
    _, shrunk = bl.popularity_knn_scorer(inter.binary, 0.5, shrink=10)
    nonzero = plain > 0
    assert np.all(shrunk[nonzero] < plain[nonzero])


def test_rp3beta_has_zero_diagonal_and_penalizes_popularity(inter):
    _, plain = bl.rp3beta_scorer(inter.binary, alpha=1.0, beta=0.0)
    _, damped = bl.rp3beta_scorer(inter.binary, alpha=1.0, beta=1.0)
    assert np.all(np.diag(plain) == 0)
    popularity = inter.popularity
    assert np.allclose(damped, plain / popularity[None, :])


def test_ease_solves_the_ridge_problem(inter):
    reg = 2.0
    _, weights = bl.ease_scorer(inter.binary, reg)
    assert np.all(np.diag(weights) == 0)
    # Each column is a ridge regression of course j on the others
    x = inter.binary.toarray()
    for j in range(x.shape[1]):
        others = np.delete(np.arange(x.shape[1]), j)
        a = x[:, others]
        beta = np.linalg.solve(a.T @ a + reg * np.eye(len(others)),
                               a.T @ x[:, j])
        assert np.allclose(weights[others, j], beta)


def test_scorers_work_with_top_k(inter, train):
    institutions = pd.Series({"c0": "A", "c1": "A", "c2": "B", "c3": "B"})
    scorers = [
        bl.recent_popularity_scorer(inter, train, 30),
        bl.institution_popularity_scorer(inter, institutions),
        bl.transition_scorer(inter, train)[0],
        bl.popularity_knn_scorer(inter.binary, 0.75, 5)[0],
        bl.rp3beta_scorer(inter.binary, 0.5, 0.5)[0],
        bl.ease_scorer(inter.binary, 10)[0],
    ]
    for score in scorers:
        # u2 has 3 of the 4 courses, so one unseen slot is all there is
        recs, _ = rec.top_k(score, inter, k=1, batch=3)
        assert recs.shape == (4, 1)
        for row in range(4):
            assert not set(inter.binary[row].indices) & set(recs[row])


def test_markov_order_one_matches_transitions_ranking():
    import pandas as pd

    from nextcourse import recommenders as rec
    train = pd.DataFrame({
        "reviewers": ["u1", "u1", "u2", "u2", "u3", "u3"],
        "course_id": ["a", "b", "a", "b", "b", "c"],
        "date": pd.to_datetime(["2020-01-01", "2020-02-01"] * 3),
        "rating": [5] * 6,
    })
    inter = rec.Interactions(train)
    rows = np.arange(inter.shape[0])
    first = bl.markov_scorer(inter, train, 1, 1.0)(rows)
    plain = bl.transition_scorer(inter, train)[0](rows)
    assert np.array_equal(first > 0, plain > 0)
    deeper = bl.markov_scorer(inter, train, 2, 0.5)(rows)
    assert (deeper >= first - 1e-12).all()

