import numpy as np
import pandas as pd
import pytest

from nextcourse import recommenders as rec


@pytest.fixture
def inter():
    # Course c0 is reviewed by 3 learners, c1 by 2, c2 by 2, c3 by 1
    train = pd.DataFrame({
        "reviewers": ["u0", "u0", "u1", "u1", "u2", "u2", "u3"],
        "course_id": ["c0", "c1", "c0", "c2", "c0", "c1", "c3"],
        "rating": [5, 4, 5, 3, 4, 5, 2],
    })
    return rec.Interactions(train)


def test_interactions_shape_and_popularity(inter):
    assert inter.shape == (4, 4)
    assert inter.popularity.tolist() == [3, 2, 1, 1]
    assert inter.history_length().tolist() == [2, 2, 2, 1]


def test_popularity_rank_breaks_ties_by_column_order(inter):
    # c2 and c3 both have one learner; the stable sort keeps c2 first
    assert inter.pop_rank.tolist() == [0, 1, 2, 3]


def test_item_cosine_is_symmetric_with_zero_diagonal(inter):
    sim = rec.item_cosine(inter.binary)
    assert np.allclose(sim, sim.T)
    assert np.all(np.diag(sim) == 0)
    # c0 and c1 share two learners: 2 / sqrt(3 * 2)
    assert sim[0, 1] == pytest.approx(2 / np.sqrt(6))
    # c1 and c2 share no learner
    assert sim[1, 2] == 0


def test_keep_neighbors_keeps_largest_per_row():
    sim = np.array([[0.0, 0.9, 0.1, 0.5],
                    [0.9, 0.0, 0.2, 0.3],
                    [0.1, 0.2, 0.0, 0.4],
                    [0.5, 0.3, 0.4, 0.0]])
    pruned = rec.keep_neighbors(sim, 2)
    assert (pruned > 0).sum(axis=1).tolist() == [2, 2, 2, 2]
    assert pruned[0].tolist() == [0.0, 0.9, 0.0, 0.5]
    assert rec.keep_neighbors(sim, 0) is sim


def test_top_k_excludes_history_and_fills_by_popularity(inter):
    score = rec.popularity_scorer(inter)
    recs, _ = rec.top_k(score, inter, k=2, batch=2)
    # u3 has c3, so it gets the two most popular other courses
    assert recs[3].tolist() == [0, 1]
    # u0 has c0 and c1; c2 and c3 tie on popularity, c2 ranks higher
    assert recs[0].tolist() == [2, 3]
    for row in range(inter.shape[0]):
        seen = set(inter.binary[row].indices)
        assert not seen & set(recs[row].tolist())


def test_top_k_breaks_score_ties_by_popularity(inter):
    def flat(rows):
        return np.zeros((len(rows), inter.shape[1]))
    recs, scores = rec.top_k(flat, inter, k=2, batch=10, rows=np.array([3]))
    assert recs[0].tolist() == [0, 1]
    assert scores[0].tolist() == [0.0, 0.0]


def test_item_cf_scores_follow_similarity(inter):
    score, sim = rec.item_cf_scorer(inter.binary, neighbors=0)
    # u3 reviewed only c3, which shares no learner with any course
    assert np.all(score(np.array([3])) == 0)
    # u1 reviewed c0 and c2; c1 gets its similarity to c0
    assert score(np.array([1]))[0, 1] == pytest.approx(sim[0, 1])


def test_recommendations_are_deterministic(inter):
    score, _ = rec.item_cf_scorer(inter.binary, neighbors=0)
    first, _ = rec.top_k(score, inter, k=2, batch=1)
    second, _ = rec.top_k(score, inter, k=2, batch=4)
    assert np.array_equal(first, second)


def test_rule_scorer_takes_most_confident_applicable_rule(inter):
    rules = pd.DataFrame({
        "antecedent": [("c0",), ("c1",), ("c0", "c1")],
        "consequent": ["c2", "c2", "c3"],
        "confidence": [0.4, 0.7, 0.9],
    })
    scorer, applicable = rec.rule_scorer(rules, inter)
    score = scorer(np.arange(inter.shape[0]))
    users = list(inter.users)
    items = list(inter.items)
    u0, u1 = users.index("u0"), users.index("u1")
    c2, c3 = items.index("c2"), items.index("c3")
    # u0 holds c0 and c1: both rules for c2 apply, the larger wins
    assert score[u0, c2] == pytest.approx(0.7)
    assert score[u0, c3] == pytest.approx(0.9)
    # u1 holds c0 only: the two-course antecedent does not apply
    assert score[u1, c3] == 0
    assert 0 <= applicable <= 1
