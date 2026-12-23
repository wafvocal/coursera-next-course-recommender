"""Ranking metrics, uncertainty estimates and paired tests.

Each learner contributes exactly one held-out course, so hit rate and
NDCG are computed per learner and then averaged. Keeping the
per-learner values makes the bootstrap and the paired tests possible.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def hit_positions(recs, target_cols, valid=None):
    """Rank position (0-based) of the target in each list, or -1.

    Parameters
    ----------
    recs : numpy.ndarray
        ``(n_users, k)`` course positions from ``top_k``.
    target_cols : numpy.ndarray
        Column position of each learner's held-out course, ``-1``
        when the course never appears in training (see
        :func:`nextcourse.study.target_rows`).
    valid : numpy.ndarray, optional
        Boolean ``(n_users, k)`` mask; positions marked ``False``
        (for example, popularity fill) do not count as hits.
    """
    match = recs == target_cols[:, None]
    if valid is not None:
        match &= valid
    found = match.any(axis=1)
    return np.where(found, match.argmax(axis=1), -1)


def per_user_metrics(positions):
    """Hit (0 or 1) and NDCG for each learner.

    With one relevant course, the ideal DCG is 1, so NDCG reduces to
    ``1 / log2(position + 2)`` for a hit at 0-based ``position`` and
    0 for a miss.
    """
    found = positions >= 0
    hit = found.astype(np.float64)
    ndcg = np.zeros(len(positions))
    ndcg[found] = 1.0 / np.log2(positions[found] + 2.0)
    return hit, ndcg


def bootstrap_interval(values, n_boot, seed, level=0.95):
    """Percentile bootstrap interval for a mean over learners.

    Returns
    -------
    tuple of float
        ``(low, high)``.
    """
    rng = np.random.default_rng(seed)
    size = len(values)
    means = np.empty(n_boot)
    for draw in range(n_boot):
        means[draw] = values[rng.integers(0, size, size)].mean()
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return low, high


def paired_permutation(first, second, n_perm, seed, chunk=250):
    """Two-sided paired randomization test on per-learner scores.

    Under the null hypothesis the two models are exchangeable for
    each learner, so the sign of each paired difference is flipped at
    random. The p-value includes the observed arrangement.

    Returns
    -------
    tuple of float
        ``(mean_difference, p_value)``.
    """
    diff = first - second
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, chunk):
        size = min(chunk, n_perm - start)
        # Each row flips the sign of every learner's difference
        signs = rng.choice((-1.0, 1.0), size=(size, len(diff)))
        extreme += int((np.abs(signs @ diff / len(diff)) >= observed).sum())
    return diff.mean(), (extreme + 1) / (n_perm + 1)


def summarize(per_user, n_boot, seed):
    """Table of hit rate and NDCG with bootstrap intervals.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.

    Returns
    -------
    pandas.DataFrame
        Indexed by model, sorted by hit rate.
    """
    rows = []
    for name, (hit, ndcg) in per_user.items():
        hit_low, hit_high = bootstrap_interval(hit, n_boot, seed)
        ndcg_low, ndcg_high = bootstrap_interval(ndcg, n_boot, seed)
        rows.append(
            {"model": name, "hit_rate": hit.mean(), "hr_low": hit_low,
             "hr_high": hit_high, "ndcg": ndcg.mean(),
             "ndcg_low": ndcg_low, "ndcg_high": ndcg_high}
        )
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values("hit_rate", ascending=False)


def catalog_coverage(recs, n_items):
    """Share of courses that appear in at least one list."""
    return len(np.unique(recs)) / n_items


def mean_popularity_percentile(recs, inter):
    """Average popularity percentile of recommended courses.

    100 is the most-reviewed course in training and 0 the least;
    values near 100 mean the model mostly repeats popular courses.
    """
    n_items = inter.shape[1]
    percentile = 100.0 * (1.0 - inter.pop_rank / max(n_items - 1, 1))
    return percentile[recs].mean()


def by_group(per_user, groups, order):
    """Hit rate per model within learner groups.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.
    groups : numpy.ndarray
        Group label for each learner.
    order : list
        Group labels in display order.

    Returns
    -------
    pandas.DataFrame
        Rows are groups (with a ``learners`` count), columns models.
    """
    labels = pd.Series(groups)
    table = pd.DataFrame(
        {name: pd.Series(hit).groupby(labels).mean()
         for name, (hit, _) in per_user.items()}
    ).reindex(order)
    table.insert(0, "learners", labels.value_counts().reindex(order))
    return table


def wilson_interval(hits, level=0.95):
    """Wilson score interval of a hit rate.

    Parameters
    ----------
    hits : numpy.ndarray
        Zeros and ones, one per learner.
    level : float
        Coverage of the interval.

    Returns
    -------
    tuple of float
        ``(low, high)``; ``(nan, nan)`` for an empty array.
    """
    hits = np.asarray(hits, dtype=float)
    n = len(hits)
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(0.5 + level / 2)
    rate = hits.mean()
    centre = (rate + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = (z / (1 + z ** 2 / n)) * np.sqrt(
        rate * (1 - rate) / n + z ** 2 / (4 * n ** 2))
    return float(centre - half), float(centre + half)


def group_intervals(per_user, groups, order, level=0.95):
    """Wilson intervals of the hit rate per model within learner groups.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.
    groups : numpy.ndarray
        Group label for each learner.
    order : list
        Group labels in display order.
    level : float
        Coverage of the intervals.

    Returns
    -------
    dict
        Model name to ``(low, high)`` arrays in ``order``.
    """
    groups = np.asarray(groups)
    result = {}
    for name, (hit, _) in per_user.items():
        hit = np.asarray(hit)
        bounds = [wilson_interval(hit[groups == label], level)
                  for label in order]
        result[name] = (np.array([low for low, _ in bounds]),
                        np.array([high for _, high in bounds]))
    return result


def debiased_samples(per_user, target_popularity, share, draws, seed):
    """Hit rate on test samples drawn against course popularity.

    Each draw keeps ``share`` of the evaluated learners, sampled
    without replacement with probability proportional to
    ``1 / n(target)``, the inverse of the training popularity of the
    learner's held-out course. Popular targets are thereby
    under-represented, which removes most of the advantage a model
    gains by recommending popular courses. Learners whose target never
    appears in training are left out.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays over the same learners.
    target_popularity : numpy.ndarray
        Training popularity of each learner's held-out course.
    share : float
    draws : int
    seed : int

    Returns
    -------
    pandas.DataFrame
        Indexed by model: mean hit rate and NDCG over the draws and the
        lowest and highest hit rate of a single draw. ``attrs`` holds
        the sample size, the mean training popularity of the sampled
        targets and the hit rate of every draw per model.
    """
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(target_popularity > 0)
    weights = 1.0 / target_popularity[eligible]
    weights = weights / weights.sum()
    size = int(round(share * len(eligible)))
    hits = {name: [] for name in per_user}
    gains = {name: [] for name in per_user}
    sampled_popularity = []
    for _ in range(draws):
        chosen = rng.choice(eligible, size=size, replace=False, p=weights)
        sampled_popularity.append(target_popularity[chosen].mean())
        for name, (hit, ndcg) in per_user.items():
            hits[name].append(hit[chosen].mean())
            gains[name].append(ndcg[chosen].mean())
    table = pd.DataFrame({
        "hit_rate": {name: np.mean(values) for name, values in hits.items()},
        "draw_low": {name: np.min(values) for name, values in hits.items()},
        "draw_high": {name: np.max(values) for name, values in hits.items()},
        "ndcg": {name: np.mean(values) for name, values in gains.items()},
    })
    table.attrs["sample_size"] = size
    table.attrs["mean_target_popularity"] = float(np.mean(sampled_popularity))
    table.attrs["draws"] = {name: np.array(values)
                            for name, values in hits.items()}
    return table.sort_values("hit_rate", ascending=False)


def balanced_average(per_user, groups):
    """Hit rate averaged with equal weight for every learner group.

    The usual hit rate weights each learner equally, so the largest
    group decides it. The balanced version first averages within each
    group and then averages the group means, so every group counts
    the same however many learners it holds.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.
    groups : numpy.ndarray
        Group label for each learner.

    Returns
    -------
    pandas.DataFrame
        Indexed by model with the learner-weighted and the
        group-balanced hit rate and NDCG.
    """
    labels = pd.Series(groups)
    rows = []
    for name, (hit, ndcg) in per_user.items():
        rows.append({
            "model": name,
            "hit_rate": hit.mean(),
            "balanced_hit_rate": pd.Series(hit).groupby(labels).mean().mean(),
            "ndcg": ndcg.mean(),
            "balanced_ndcg": pd.Series(ndcg).groupby(labels).mean().mean(),
        })
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values("balanced_hit_rate", ascending=False)


def _cluster_sums(diff, clusters):
    """Sum of paired differences and learner count per cluster."""
    codes, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=diff, minlength=len(codes))
    counts = np.bincount(index, minlength=len(codes)).astype(np.float64)
    return sums, counts


def cluster_bootstrap_difference(first, second, clusters, n_boot, seed,
                                 level=0.95):
    """Bootstrap interval for a mean paired difference, by cluster.

    Learners who share a held-out course are not independent: a model
    that ranks that course well hits for all of them. Resampling whole
    clusters (here, target courses) keeps that dependence, so the
    interval is wider than a learner-level bootstrap when it matters.

    Returns
    -------
    tuple of float
        ``(mean_difference, low, high)``.
    """
    diff = np.asarray(first, float) - np.asarray(second, float)
    sums, counts = _cluster_sums(diff, clusters)
    rng = np.random.default_rng(seed)
    n = len(sums)
    stats = np.empty(n_boot)
    for draw in range(n_boot):
        pick = rng.integers(0, n, n)
        stats[draw] = sums[pick].sum() / counts[pick].sum()
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(stats, [tail, 100.0 - tail])
    return diff.mean(), low, high


def cluster_sign_flip(first, second, clusters, n_perm, seed, chunk=250):
    """Paired sign-flip test that flips whole clusters together.

    Under the null hypothesis the two models are exchangeable within
    each cluster, so the summed difference of every cluster changes
    sign at random. The p-value includes the observed arrangement, so
    its floor is ``1 / (n_perm + 1)``.

    Returns
    -------
    tuple of float
        ``(mean_difference, p_value)``.
    """
    diff = np.asarray(first, float) - np.asarray(second, float)
    sums, _ = _cluster_sums(diff, clusters)
    observed = abs(sums.sum())
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, chunk):
        size = min(chunk, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(size, len(sums)))
        extreme += int((np.abs(signs @ sums) >= observed - 1e-12).sum())
    return diff.mean(), (extreme + 1) / (n_perm + 1)


def holm(pvalues):
    """Holm step-down adjusted p-values (family-wise error)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adjusted = np.empty(m)
    running = 1.0
    for rank, idx in enumerate(order):
        running = min(running, p[idx] * m / (m - rank))
        adjusted[idx] = running
    return adjusted


def compare_pairs(per_user, pairs, clusters, n_boot, n_perm, seed,
                  margin=0.01, metric=0):
    """Paired comparisons with cluster intervals, Holm and equivalence.

    For each ``(first, second)`` pair the table gives the mean
    difference in hit rate (``metric=0``) or NDCG (``metric=1``), its
    95% cluster bootstrap interval, the 90% interval used for
    equivalence, the cluster sign-flip p-value, the
    Holm-adjusted p-value over the pairs given, and a two one-sided
    tests (TOST) verdict: the models are called equivalent when the
    90% interval lies inside ``(-margin, margin)``.

    Returns
    -------
    pandas.DataFrame
    """
    rows = []
    for first, second in pairs:
        a, b = per_user[first][metric], per_user[second][metric]
        diff, low, high = cluster_bootstrap_difference(
            a, b, clusters, n_boot, seed)
        _, low90, high90 = cluster_bootstrap_difference(
            a, b, clusters, n_boot, seed, level=0.90)
        _, p = cluster_sign_flip(a, b, clusters, n_perm, seed)
        rows.append({"first": first, "second": second, "difference": diff,
                     "low": low, "high": high, "low90": low90,
                     "high90": high90, "p": p,
                     "equivalent": bool(-margin < low90 and high90 < margin)})
    table = pd.DataFrame(rows)
    table.insert(table.columns.get_loc("p") + 1, "p_holm", holm(table["p"]))
    return table


def snips(values, weights):
    """Self-normalized weighted mean and its effective sample size.

    Returns
    -------
    tuple of float
        ``(estimate, effective_sample_size)``, where the effective size
        is ``(sum w)^2 / sum w^2``.
    """
    w = np.asarray(weights, float)
    v = np.asarray(values, float)
    return float((w * v).sum() / w.sum()), float(w.sum() ** 2 / (w ** 2).sum())


def snips_cluster_difference(first, second, target_popularity, clusters,
                             power, n_boot, seed, level=0.95):
    """Cluster bootstrap interval for a difference of two SNIPS estimates.

    Both hit vectors are weighted by ``1 / n(target)^power`` over the
    learners whose target occurs in training. Whole target-course
    clusters are resampled, because the weights make each estimate
    rest on courses rather than on learners.

    Returns
    -------
    tuple of float
        ``(difference, low, high)``.
    """
    eligible = target_popularity > 0
    w = 1.0 / target_popularity[eligible] ** power
    diff = (np.asarray(first, float)[eligible]
            - np.asarray(second, float)[eligible])
    codes, index = np.unique(np.asarray(clusters)[eligible],
                             return_inverse=True)
    num = np.bincount(index, weights=w * diff, minlength=len(codes))
    den = np.bincount(index, weights=w, minlength=len(codes))
    rng = np.random.default_rng(seed)
    n = len(codes)
    stats = np.empty(n_boot)
    for draw in range(n_boot):
        pick = rng.integers(0, n, n)
        stats[draw] = num[pick].sum() / den[pick].sum()
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(stats, [tail, 100.0 - tail])
    return float(num.sum() / den.sum()), float(low), float(high)


def inverse_popularity_estimates(per_user, target_popularity,
                                 powers=(0.5, 1.0), clip=None):
    """Hit rate reweighted by ``1 / n(target)^power`` for every model.

    The direct estimator behind :func:`debiased_samples`, without the
    sampling noise. Several powers show how sensitive the order is to
    the weighting; ``clip`` caps the largest weights at that quantile.

    Returns
    -------
    pandas.DataFrame
        Models by power, with ``attrs["ess"]`` per power.
    """
    eligible = target_popularity > 0
    table, ess = {}, {}
    for power in powers:
        w = 1.0 / target_popularity[eligible] ** power
        if clip is not None:
            w = np.minimum(w, np.quantile(w, clip))
        column = {}
        for name, (hit, _) in per_user.items():
            column[name], ess[power] = snips(hit[eligible], w)
        table[f"power {power:g}"] = column
    frame = pd.DataFrame(table)
    frame.attrs["ess"] = ess
    return frame.sort_values(frame.columns[-1], ascending=False)
