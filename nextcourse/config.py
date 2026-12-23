"""Run settings for the next-course study.

Every tunable value in the notebook comes from :class:`Config`, so a
rerun with different settings never requires editing the code cells.
The data folder, the Spark master and the scratch folder are read
from environment variables and otherwise default to the ``data``
folder of the project, to local mode on all cores and to a private
temporary folder outside the project, so no processed data are written
next to the notebook.
"""

import os
import tempfile
from dataclasses import dataclass, field

DATA_ENV = "NEXTCOURSE_DATA"
MASTER_ENV = "NEXTCOURSE_MASTER"
WORK_ENV = "NEXTCOURSE_WORK"
DEFAULT_DATA_DIR = "data"
DEFAULT_MASTER = "local[*]"


def _data_dir():
    """Return the data folder from the environment or the default."""
    return os.environ.get(DATA_ENV, DEFAULT_DATA_DIR)


def _master():
    """Return the Spark master URL from the environment or the default."""
    return os.environ.get(MASTER_ENV, DEFAULT_MASTER)


def _work_dir():
    """Return a new scratch folder for this run.

    The folder is always created here, inside the folder named by the
    environment variable or else in the system temporary directory, and
    is readable only by the current user. The notebook deletes it at
    the end of the run and when the kernel exits, so an existing folder
    named by the variable is never removed.
    """
    parent = os.environ.get(WORK_ENV)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return tempfile.mkdtemp(prefix="nextcourse-", dir=parent or None)


@dataclass(frozen=True)
class Config:
    """Settings shared by every stage of the pipeline.

    Attributes
    ----------
    data_dir : str
        Folder holding ``Coursera_reviews.csv`` and
        ``Coursera_courses.csv``.
    master : str
        Spark master URL, for example ``local[*]``.
    work_dir : str
        Scratch folder for the staged Parquet tables, ALS checkpoints
        and the Spark log; always a new folder made for the run, and
        deleted when the run ends.
    cut : float
        Percentile of distinct courses per name above which a name
        is treated as shared (0.99 removes the top 1 percent).
    strict_cut : float
        Stricter percentile used for the sensitivity rerun.
    min_courses : int
        Fewest distinct courses a learner needs to stay in the study.
    k : int
        Length of every recommendation list.
    seed : int
        Seed for tie-breaking, ALS initialization and resampling.
    tune_share : float
        Share of learners, chosen by a seeded hash of the name, whose
        held-out course is used for tuning and never for testing.
    min_count : int
        Absolute support threshold of the reported itemsets, rules
        and sequences (RQ1) and of the rule reliability tests.
    min_conf : float
        Lowest confidence of the reported association rules.
    max_pattern_len : int
        Most courses in one sequential pattern returned by PrefixSpan.
    neighbors : tuple
        Candidate neighborhood sizes for item-based CF; ``0`` keeps
        every neighbor.
    grid_rank : int
        ALS rank used while the regularization and confidence
        settings are searched.
    ranks, regs, alphas : tuple
        Starting ALS grid; ``regs`` and ``alphas`` are extended past
        an edge when the best value lies on it, ``ranks`` is fixed.
        The coursework run stopped at rank 64, which was also the
        best; ranks 128 and 256 test whether larger ones help.
    rule_counts, rule_confs : tuple
        Starting grid of support counts and minimum confidences for
        the rule recommender; like the ALS axes, an axis is extended
        past an edge when the best value lies on it.
    knn_alphas, knn_shrinks : tuple
        Grid of the item-kNN baseline: popularity exponent of the
        history course (1 is rule confidence, 0.5 is cosine) and
        shrinkage.
    rp3_alphas, rp3_betas : tuple
        Grid of RP3beta: exponent on the transition probabilities and
        popularity penalty of the candidate.
    markov_orders, markov_decays : tuple
        Grid of the Markov baseline: number of recent courses and the
        weight ratio between successive older ones.
    ease_regs : tuple
        Starting L2 penalties of EASE, extended past an edge like the
        ALS axes.
    recent_days : tuple
        Windows, in days before the last training date, for recency
        popularity.
    max_extensions : int
        Most times one grid axis may be extended.
    als_iters : int
        ALS iterations per fit.
    check_seeds : tuple
        Extra ALS seeds for the initialization check.
    check_iters : int
        Iterations for the convergence check.
    n_boot : int
        Bootstrap resamples for confidence intervals.
    sesoi : float
        Smallest difference in hit rate or NDCG that matters, used
        as the equivalence margin of the clustered comparisons.
    n_leaders : int
        Models with the highest test hit rate whose pairs are shown
        in full in the table of clustered comparisons.
    snips_powers : tuple
        Powers of the inverse-popularity weights of the weighted
        estimates of hit rate.
    snips_clip : float
        Quantile at which the largest inverse-popularity weights are
        capped in the clipped estimate.
    n_perm : int
        Sign-flip permutations for the exploratory learner-level tests.
    confirm_boot, confirm_perm : int
        Cluster bootstrap resamples and cluster sign flips for the
        confirmatory family of all model pairs. They are larger than
        ``n_boot`` and ``n_perm`` so that the Monte Carlo error of a
        p-value near 0.05 after the Holm correction, and of an
        interval endpoint near the equivalence margin, is small.
    batch : int
        Learners scored per block when building top-k lists.
    display_count : int
        Fewest learners a rule must cover to appear in the rule tables
        of the notebook (mining still uses ``min_count``).
    rolling_quantiles : tuple
        Further cutoffs of the global time split, at which only the
        added baselines are retuned and scored.
    time_quantile : float
        Share of retained reviews that fall on or before the cutoff
        date of the global time split.
    strong_order : float
        Direction share above which a pair counts as strongly ordered.
    rule_alpha : float
        Family-wise error rate for the rule significance test.
    n_subsamples : int
        Random half-samples of learners for stability selection.
    stability_cut : float
        Lowest selection frequency of a stable rule.
    debias_share : float
        Share of test learners kept in each popularity-debiased
        test sample.
    debias_draws : int
        Number of popularity-debiased test samples.
    demo_seed : int
        Seed that draws the test learner whose item CF list the
        stand-alone recommender must reproduce.
    star_scale : tuple
        Lowest and highest star a review can give.
    top_course_share : float
        Share of the most-reviewed courses whose share of all reviews
        is reported as a measure of concentration.
    text_quantiles : tuple
        Quantiles of the number of words per review text that are
        reported.
    quantile_accuracy : int
        Accuracy of Spark's approximate percentiles; larger is more
        exact.
    constant_rater_courses : int
        Fewest courses a learner needs for the second share of
        learners who give every course the same star.
    history_edges : tuple
        Upper ends of the history-length bands; the last band holds
        every longer history, so ``(1, 2, 4)`` gives 1, 2, 3-4 and 5+.
    results_dir : str
        Folder for the saved per-learner results of the run.
    rescored_settings : int
        Best implicit ALS settings rescored on the evaluated learners.
    check_rules : int
        Single-antecedent rules whose p-values are cross-checked
        against SciPy's Fisher test.
    """

    data_dir: str = field(default_factory=_data_dir)
    master: str = field(default_factory=_master)
    work_dir: str = field(default_factory=_work_dir)
    cut: float = 0.99
    strict_cut: float = 0.95
    min_courses: int = 2
    k: int = 10
    seed: int = 42
    tune_share: float = 0.2
    min_count: int = 20
    min_conf: float = 0.05
    max_pattern_len: int = 3
    neighbors: tuple = (10, 20, 50, 0)
    grid_rank: int = 32
    ranks: tuple = (16, 32, 64, 128, 256)
    regs: tuple = (0.1, 1.0, 10.0, 100.0)
    alphas: tuple = (1.0, 10.0, 40.0)
    rule_counts: tuple = (5, 10, 20, 50)
    rule_confs: tuple = (0.01, 0.05, 0.1)
    knn_alphas: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    knn_shrinks: tuple = (0.0, 10.0, 50.0)
    rp3_alphas: tuple = (0.5, 1.0, 1.5)
    rp3_betas: tuple = (0.0, 0.25, 0.5, 0.75)
    markov_orders: tuple = (1, 2, 3, 5)
    markov_decays: tuple = (0.25, 0.5, 1.0)
    ease_regs: tuple = (10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0)
    recent_days: tuple = (90, 180, 365, 730)
    max_extensions: int = 2
    als_iters: int = 15
    check_seeds: tuple = (7, 2024)
    check_iters: int = 30
    n_boot: int = 1000
    n_perm: int = 5000
    confirm_boot: int = 10000
    confirm_perm: int = 100000
    sesoi: float = 0.01
    n_leaders: int = 6
    snips_powers: tuple = (0.5, 1.0)
    snips_clip: float = 0.99
    batch: int = 4096
    display_count: int = 50
    time_quantile: float = 0.8
    rolling_quantiles: tuple = (0.7, 0.9)
    strong_order: float = 0.8
    rule_alpha: float = 0.05
    n_subsamples: int = 100
    stability_cut: float = 0.9
    debias_share: float = 0.2
    debias_draws: int = 10
    demo_seed: int = 2026
    star_scale: tuple = (1, 5)
    top_course_share: float = 0.1
    text_quantiles: tuple = (0.5, 0.9)
    quantile_accuracy: int = 100000
    constant_rater_courses: int = 3
    history_edges: tuple = (1, 2, 4)
    results_dir: str = "results"
    rescored_settings: int = 3
    check_rules: int = 25
