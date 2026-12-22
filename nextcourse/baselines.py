"""Additional baselines for the next-course comparison.

Every function returns a scorer with the interface of
:mod:`nextcourse.recommenders`: ``score(rows)`` gives a dense block of
shape ``(len(rows), n_items)``, and :func:`recommenders.top_k` ranks
it with the shared filtering and popularity tie-break. All models
here run on the driver in NumPy and SciPy, which suits a catalog of a
few hundred courses.

The item-kNN scorer with a popularity exponent links the two models
that finish level in the main comparison. Its similarity is

    s_ij = c_ij / (n_i ** alpha * n_j ** (1 - alpha) + shrink)

for co-count ``c_ij`` and course popularities ``n_i`` (history course)
and ``n_j`` (candidate). With ``alpha = 1`` and no shrinkage it is the
confidence of the pair rule ``i -> j``; with ``alpha = 0.5`` it is the
cosine of item-based CF.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _co_counts(matrix):
    """Dense course-by-course co-count matrix with a zero diagonal."""
    binary = (matrix > 0).astype(np.float64)
    counts = (binary.T @ binary).toarray()
    np.fill_diagonal(counts, 0.0)
    return counts


def _product_scorer(matrix, weights):
    """Scorer that sums ``weights`` rows over each learner's history."""
    def score(rows):
        """History-weighted sums for the learners in ``rows``."""
        return np.asarray(matrix[rows] @ weights)
    return score


def recent_popularity_scorer(inter, train, days):
    """Popularity counted over the last ``days`` of the training data.

    Parameters
    ----------
    inter : recommenders.Interactions
    train : pandas.DataFrame
        Training table with ``course_id`` and ``date`` columns.
    days : int
        Window ending at the latest training date.
    """
    dates = pd.to_datetime(train["date"])
    recent = train[dates >= dates.max() - pd.Timedelta(days=days)]
    counts = recent["course_id"].value_counts()
    weights = counts.reindex(inter.items, fill_value=0).to_numpy(
        dtype=np.float64)

    def score(rows):
        """Recent counts repeated for the learners in ``rows``."""
        return np.broadcast_to(weights, (len(rows), inter.shape[1]))
    return score


def institution_popularity_scorer(inter, institutions):
    """Popular courses of the institutions a learner already knows.

    Courses from an institution in the learner's history come first,
    ordered by popularity; all other courses follow by popularity.

    Parameters
    ----------
    inter : recommenders.Interactions
    institutions : pandas.Series
        Institution of each course, indexed by ``course_id``.
    """
    labels = institutions.reindex(inter.items).fillna("").to_numpy()
    codes, names = pd.factorize(labels)
    member = sp.csr_matrix(
        (np.ones(len(codes)), (np.arange(len(codes)), codes)),
        shape=(len(codes), len(names)),
    )
    bonus = inter.popularity.max() + 1.0

    def score(rows):
        """Popularity plus a bonus for known institutions."""
        known = ((inter.binary[rows] @ member) > 0).astype(np.float64)
        same = (known @ member.T).toarray() > 0
        return inter.popularity[None, :] + bonus * same
    return score


def transition_scorer(inter, train):
    """First-order transitions from each learner's latest course.

    Training histories are ordered by date (course id breaks ties),
    and every consecutive pair ``a -> b`` adds one count. A learner's
    scores are the counts out of their most recent training course.

    Parameters
    ----------
    inter : recommenders.Interactions
    train : pandas.DataFrame
        Training table with ``reviewers``, ``course_id`` and ``date``.
    """
    ordered = train.sort_values(["reviewers", "date", "course_id"])
    cols = inter.item_index.get_indexer(ordered["course_id"])
    users = ordered["reviewers"].to_numpy()
    same_user = users[1:] == users[:-1]
    size = inter.shape[1]
    counts = sp.csr_matrix(
        (np.ones(same_user.sum()),
         (cols[:-1][same_user], cols[1:][same_user])),
        shape=(size, size),
    ).toarray()
    last = ordered.groupby("reviewers", sort=False)["course_id"].last()
    last_col = np.full(inter.shape[0], -1)
    last_col[inter.user_index.get_indexer(last.index)] = (
        inter.item_index.get_indexer(last.to_numpy()))

    def score(rows):
        """Transition counts out of each learner's latest course."""
        return counts[last_col[rows]]
    return score, counts


def markov_scorer(inter, train, order, decay):
    """Transitions out of each learner's last ``order`` courses.

    A sequential baseline in the spirit of a k-th order Markov chain,
    smoothed as a mixture of first-order chains. Transition counts are
    row-normalized into probabilities ``P(b | a)``; a learner's score
    for course ``b`` is ``sum_j decay ** j * P(b | c_j)`` over their
    latest courses ``c_0`` (most recent) to ``c_{order-1}``.

    Parameters
    ----------
    inter : recommenders.Interactions
    train : pandas.DataFrame
        Training table with ``reviewers``, ``course_id`` and ``date``.
    order : int
        How many recent courses contribute.
    decay : float
        Weight ratio between successive older courses, in (0, 1].
    """
    _, counts = transition_scorer(inter, train)
    totals = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, totals, out=np.zeros_like(counts),
                      where=totals > 0)
    ordered = train.sort_values(["reviewers", "date", "course_id"])
    ordered = ordered.assign(
        col=inter.item_index.get_indexer(ordered["course_id"]),
        back=ordered.groupby("reviewers").cumcount(ascending=False))
    recent = ordered[ordered["back"] < order]
    lastk = np.full((inter.shape[0], order), -1)
    lastk[inter.user_index.get_indexer(recent["reviewers"]),
          recent["back"].to_numpy()] = recent["col"].to_numpy()
    weights = decay ** np.arange(order)

    def score(rows):
        """Decayed transition probabilities from the latest courses."""
        block = np.zeros((len(rows), inter.shape[1]))
        for j in range(order):
            cols = lastk[rows, j]
            has = cols >= 0
            block[has] += weights[j] * probs[cols[has]]
        return block
    return score


def popularity_knn_scorer(matrix, alpha, shrink=0.0):
    """Item-kNN with a tunable popularity exponent and shrinkage.

    Parameters
    ----------
    matrix : scipy.sparse.csr_matrix
        Learner-by-course matrix; only its pattern is used.
    alpha : float
        Exponent on the history course's popularity, in [0, 1].
    shrink : float
        Added to the denominator; damps pairs with little support.

    Returns
    -------
    tuple
        ``(score, similarity)``.
    """
    counts = _co_counts(matrix)
    popularity = np.asarray((matrix > 0).sum(axis=0)).ravel()
    popularity = np.maximum(popularity.astype(np.float64), 1.0)
    denominator = (popularity[:, None] ** alpha
                   * popularity[None, :] ** (1.0 - alpha) + shrink)
    similarity = counts / denominator
    binary = (matrix > 0).astype(np.float64).tocsr()
    return _product_scorer(binary, similarity), similarity


def rp3beta_scorer(matrix, alpha, beta):
    """RP3beta random-walk similarity (Paudel et al., 2017).

    Transition probabilities learner -> course and course -> learner
    are raised to ``alpha``; the walk score of each candidate is
    divided by its popularity raised to ``beta``.

    Returns
    -------
    tuple
        ``(score, similarity)``.
    """
    binary = (matrix > 0).astype(np.float64).tocsr()
    user_degree = np.maximum(np.asarray(binary.sum(axis=1)).ravel(), 1.0)
    item_degree = np.maximum(np.asarray(binary.sum(axis=0)).ravel(), 1.0)
    user_to_item = sp.diags(1.0 / user_degree) @ binary
    item_to_user = sp.diags(1.0 / item_degree) @ binary.T.tocsr()
    user_to_item = user_to_item.power(alpha)
    item_to_user = item_to_user.power(alpha)
    similarity = (item_to_user @ user_to_item).toarray()
    similarity /= item_degree[None, :] ** beta
    np.fill_diagonal(similarity, 0.0)
    return _product_scorer(binary, similarity), similarity


def ease_scorer(matrix, reg):
    """EASE, a closed-form linear item model (Steck, 2019).

    ``B = I - P / diag(P)`` with ``P = (X'X + reg I)^-1``, and a zero
    diagonal, so a course never predicts itself.

    Returns
    -------
    tuple
        ``(score, weights)``.
    """
    binary = (matrix > 0).astype(np.float64).tocsr()
    gram = (binary.T @ binary).toarray()
    gram[np.diag_indices_from(gram)] += reg
    inverse = np.linalg.inv(gram)
    weights = -inverse / np.diag(inverse)[None, :]
    np.fill_diagonal(weights, 0.0)
    return _product_scorer(binary, weights), weights
