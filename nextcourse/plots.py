"""Figures for the notebook, drawn with one shared style.

Each model keeps one color and one marker in every figure, looked up
by its name, so no model can be dropped or recolored by its position
in a list. Color marks the family of a model; the name itself is
always on an axis or beside the mark. Within- and cross-institution
scopes use dark and light grey, so they never borrow a model color.
Every function saves a PNG under ``figures/`` and returns the
matplotlib figure so the notebook displays it inline.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.patches import FancyBboxPatch, Rectangle

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e4e3df"
MUTED = "#a3a29c"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
# Families of models: rules, item CF, ALS, item graphs, sequences
BLUE, ORANGE, AQUA, VIOLET, YELLOW = (
    "#2a78d6", "#eb6834", "#1baf7a", "#6a4ce2", "#d99a00")
DARK_GREY = "#6f6e69"
# Within- and cross-institution scopes
SCOPE = {"within": "#3d3c39", "cross": "#bdbcb6"}
FULL_WIDTH = 9.0
LABEL_SIZE = 8.5
# Color, marker and whether the marker is filled, by model name
MODEL_STYLE = {
    "Association rules": (BLUE, "o", True),
    "Item CF, implicit": (ORANGE, "o", True),
    "Item CF, explicit": (ORANGE, "o", False),
    "Item CF, implicit, row-normalized": (ORANGE, "s", False),
    "ALS, implicit": (AQUA, "o", True),
    "ALS, explicit": (AQUA, "o", False),
    "Item kNN, tuned exponent": (VIOLET, "D", True),
    "RP3beta": (VIOLET, "D", False),
    "EASE": (VIOLET, "^", True),
    "Transitions from last course": (YELLOW, "s", True),
    "Markov, last k courses": (YELLOW, "s", False),
    "Popularity baseline": (MUTED, "o", True),
    "Recent popularity": (DARK_GREY, "s", True),
    "Institution popularity": (DARK_GREY, "s", False),
}


def use_style():
    """Apply the shared matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SOFT,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "font.size": 10,
        "hatch.color": SURFACE,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def model_style(name):
    """Color, marker and fill of a model; unknown names are grey."""
    return MODEL_STYLE.get(name, (INK_SOFT, "o", True))


def _save(fig, name, folder="figures"):
    """Save a figure as PNG and return it."""
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name + ".png"))
    return fig


def _bars(axis, labels, values, color=SERIES[0], width=0.6):
    """Draw thin vertical bars."""
    positions = np.arange(len(labels))
    axis.bar(positions, values, width=width, color=color)
    axis.set_xticks(positions, labels)
    axis.grid(axis="x", visible=False)
    return positions


def _value_labels(axis, positions, values, fmt):
    """Print each value above its bar."""
    for spot, value in zip(positions, values):
        axis.annotate(fmt.format(value), (spot, value), ha="center",
                      va="bottom", fontsize=LABEL_SIZE, color=INK_SOFT,
                      xytext=(0, 2), textcoords="offset points")


def _dot(axis, x, y, name, size=46, zorder=3):
    """One dot in the style of a model."""
    color, marker, filled = model_style(name)
    axis.scatter([x], [y], s=size, marker=marker, zorder=zorder,
                 facecolor=color if filled else SURFACE, edgecolor=color,
                 linewidth=1.6)


def _box(axis, x, y, width, height, title, body, face, edge):
    """A rounded box with a bold title line and a body."""
    axis.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=1.2",
        facecolor=face, edgecolor=edge, linewidth=1.4))
    axis.text(x + width / 2, y + height - 2.2, title, ha="center",
              va="top", fontsize=10, fontweight="bold", color=INK)
    axis.text(x + width / 2, y + height - 5.4, body, ha="center",
              va="top", fontsize=9, color=INK_SOFT, linespacing=1.35)


def _arrow(axis, start, end, dashed=False):
    """A straight arrow between two points of the diagram."""
    axis.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "-|>", "color": INK_SOFT, "linewidth": 1.3,
        "linestyle": "--" if dashed else "-", "shrinkA": 0, "shrinkB": 0})


def _line(axis, start, end, dashed=False):
    """A segment without an arrowhead, for the first leg of an elbow."""
    axis.plot([start[0], end[0]], [start[1], end[1]], color=INK_SOFT,
              linewidth=1.3, linestyle="--" if dashed else "-")


def pipeline(n_models, tune_share, name="fig01_pipeline"):
    """Overview of the study.

    The diagram is drawn before any data is read, so it holds no counts
    of the run; the tables of Section 5 give them.

    Parameters
    ----------
    n_models : int
        Number of recommenders compared.
    tune_share : float
        Share of learners used for tuning.
    """
    fig, axis = plt.subplots(figsize=(12, 10.4))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    axis.axis("off")
    zones = {
        "data": ("#f1f4f9", "#9fb3d1", "#1f3b63"),
        "description": ("#eff6f2", "#8fc1a6", "#1d5a3a"),
        "prediction": ("#fbf6ec", "#e0b86a", "#6e4a05"),
        "reliability": ("#f4f1f8", "#b8a7d6", "#3f2c66"),
    }

    def zone(x, y, width, height, key, title, sections):
        face, edge, ink = zones[key]
        axis.add_patch(FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0,rounding_size=1.5",
            facecolor=face, edgecolor=edge, linewidth=1.4))
        axis.text(x + 1.5, y + height - 1.5, title, ha="left", va="top",
                  fontsize=12, fontweight="bold", color=ink)
        axis.text(x + 1.5, y + height - 4.6, sections, ha="left",
                  va="top", fontsize=9, color=ink)
        return face, edge

    # Data preparation
    face, edge = zone(1, 79, 98, 20, "data", "Data preparation in Spark",
                      "Sections 3.1 to 3.2 and 5")
    data_boxes = [
        ("Raw files", "review file and\ncourse catalog"),
        ("Stage to Parquet", "one CSV pass with\nan explicit schema"),
        ("Remove duplicates", "then check nulls\nand ranges"),
        ("Drop shared names", "a repeated course or\nmore than the cap"),
        ("Keep learners", "with at least\ntwo courses"),
    ]
    for place, (title, body) in enumerate(data_boxes):
        _box(axis, 2.5 + 19.3 * place, 81, 17, 10.5, title, body,
             "#e3e9f3", edge)
        if place:
            _arrow(axis, (2.5 + 19.3 * place - 2.3, 86.2),
                   (2.5 + 19.3 * place, 86.2))

    # Split
    _box(axis, 30, 67.5, 40, 8, "Hold out each learner's latest new "
         "course", "the name filter never sees it", "white", INK_SOFT)
    _line(axis, (88.3, 81), (88.3, 71.5))
    _arrow(axis, (88.3, 71.5), (70, 71.5))
    split_boxes = [
        (2.5, 36, "Training histories", "every learner without\n"
                                        "the held-out course"),
        (58, 20, "Tuning learners", f"{tune_share:.0%} of learners"),
        (80, 18, "Evaluated learners", f"{1 - tune_share:.0%} of learners"),
    ]
    for x, width, title, body in split_boxes:
        _box(axis, x, 55, width, 9.5, title, body, "white", INK_SOFT)
        _arrow(axis, (50, 67.5), (x + width / 2, 64.5))

    # Description
    face, edge = zone(1, 21, 39, 32, "description", "(1) Description",
                      "Sections 6.1 to 6.2")
    _box(axis, 2.5, 34, 17, 10, "PrefixSpan", "courses in the order\n"
         "they were reviewed", "#dcece2", edge)
    _box(axis, 21.5, 34, 17, 10, "FP-Growth", "frequent sets\nof courses",
         "#dcece2", edge)
    _box(axis, 2.5, 22.5, 17, 10, "Direction share", "of each frequent\n"
         "course pair", "#dcece2", edge)
    _box(axis, 21.5, 22.5, 17, 10, "Association rules", "support,\n"
         "confidence, lift", "#dcece2", edge)
    _arrow(axis, (17, 34), (17, 32.5))
    _arrow(axis, (30, 34), (30, 32.5))
    for x in (17, 30):
        _arrow(axis, (x, 55), (x, 44))

    # Prediction
    face, edge = zone(42, 21, 57, 32, "prediction", "(2) Prediction",
                      "Sections 6.3 to 6.5")
    _box(axis, 43.5, 33, 17, 12, f"{n_models} recommenders",
         "popularity lists, rules,\nitem CF, ALS, item\ngraphs, sequences",
         "#f7e7c6", edge)
    _box(axis, 62.5, 34, 17, 10, "Choose settings", "best hit rate@10\n"
         "on tuning learners", "#f7e7c6", edge)
    _box(axis, 81, 34, 17, 10, "Score top-10 lists", "hit rate, NDCG,\n"
         "clustered tests", "#f7e7c6", edge)
    _box(axis, 81, 22.5, 17, 10, "Compare by group", "history length;\n"
         "known or new institution", "#f7e7c6", edge)
    _arrow(axis, (60.5, 39), (62.5, 39))
    _arrow(axis, (79.5, 39), (81, 39))
    _arrow(axis, (89.5, 34), (89.5, 32.5))
    _line(axis, (38.5, 60), (57, 60))
    _arrow(axis, (57, 60), (57, 45))
    _arrow(axis, (68, 55), (71, 44))
    _arrow(axis, (89, 55), (89.5, 44))
    _line(axis, (38.5, 27.5), (52, 27.5), dashed=True)
    _arrow(axis, (52, 27.5), (52, 33), dashed=True)
    axis.text(53, 25.5, "rules at the chosen thresholds (dashed)",
              fontsize=8.5, color=INK_SOFT, style="italic")

    # Reliability
    face, edge = zone(1, 1, 98, 18, "reliability", "(3) Reliability",
                      "Section 7")
    reliability_boxes = [
        ("Stricter identity cut", "95th-percentile cap;\n"
                                  "whole pipeline rerun"),
        ("Rule tests", "Fisher tests (Bonferroni),\nstability selection"),
        ("Imbalance views", "balanced groups,\npopularity weighting"),
        ("Global time split", "names filtered on reviews\n"
                              "before the cutoff"),
        ("Ablations", "model choices,\nseeds and iterations"),
    ]
    for place, (title, body) in enumerate(reliability_boxes):
        _box(axis, 2.5 + 19.3 * place, 2.5, 17, 9.5, title, body,
             "#e7e1f1", edge)
    _arrow(axis, (30, 22.5), (21.8 + 8.5, 12))
    _arrow(axis, (89.5, 22.5), (89.5, 12))
    fig.tight_layout()
    return _save(fig, name)


def data_profile(copies, ratings, yearly, course_counts, top_share):
    """Four-panel overview of the raw review log.

    Parameters
    ----------
    copies : pandas.DataFrame
        ``copies`` and ``rows`` from the duplicate profile.
    ratings : pandas.Series
        Review counts indexed by star rating.
    yearly : pandas.Series
        Review counts indexed by year.
    course_counts : numpy.ndarray
        Reviews per course.
    top_share : float
        Share of the most-reviewed courses marked on panel d.
    """
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 6.4))
    (top_left, top_right), (low_left, low_right) = axes

    positions = _bars(top_left, copies["copies"].astype(str),
                      copies["rows"] / 1e3)
    _value_labels(top_left, positions, copies["rows"], "{:,.0f}")
    top_left.set_title("a  Copies of each distinct review row")
    top_left.set_xlabel("copies in the raw file")
    top_left.set_ylabel("distinct rows (thousands)")

    share = 100 * ratings / ratings.sum()
    positions = _bars(top_right, ratings.index.astype(str), share)
    _value_labels(top_right, positions, share, "{:.1f}")
    top_right.set_title("b  Star ratings after deduplication")
    top_right.set_xlabel("stars")
    top_right.set_ylabel("share of reviews (%)")

    _bars(low_left, yearly.index.astype(str), yearly / 1e3)
    low_left.set_title("c  Reviews per year")
    low_left.set_xlabel("year of review")
    low_left.set_ylabel("reviews (thousands)")

    ordered = np.sort(course_counts)[::-1]
    cumulative = 100 * np.cumsum(ordered) / ordered.sum()
    course_share = 100 * np.arange(1, len(ordered) + 1) / len(ordered)
    low_right.plot(course_share, cumulative, color=SERIES[0])
    low_right.plot([0, 100], [0, 100], color=MUTED, linewidth=1)
    low_right.annotate("even spread", (62, 62), rotation=33,
                       fontsize=LABEL_SIZE, color=INK_SOFT,
                       xytext=(0, 4), textcoords="offset points")
    low_right.set_title("d  Concentration of reviews on courses")
    low_right.set_xlabel("courses, most reviewed first (%)")
    low_right.set_ylabel("cumulative share of reviews (%)")
    top_count = int(np.ceil(top_share * len(ordered)))
    held = cumulative[top_count - 1]
    low_right.scatter([100 * top_share], [held], s=36, color=SERIES[0],
                      zorder=3, edgecolor=SURFACE, linewidth=2)
    low_right.annotate(f"top {top_share:.0%} hold {held:.1f}%",
                       (100 * top_share, held),
                       xytext=(10, -18), textcoords="offset points",
                       fontsize=LABEL_SIZE, color=INK)
    fig.tight_layout()
    return _save(fig, "fig02_data_profile")


def shared_names(per_count, caps, min_names=20):
    """Names by course count and the share that review a course twice.

    Parameters
    ----------
    per_count : pandas.DataFrame
        Indexed by ``n_courses`` with columns ``names`` and
        ``repeat_share``.
    caps : dict
        Label to course-count cap, drawn as vertical lines.
    min_names : int
        Course counts with fewer names are drawn in grey, since their
        shares rest on a handful of names.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.6),
                                      sharex=True)
    left.plot(per_count.index, per_count["names"], color=SERIES[0],
              drawstyle="steps-mid")
    left.set_yscale("log")
    left.set_title("a  Reviewer names by distinct courses")
    left.set_xlabel("distinct courses reviewed under the name")
    left.set_ylabel("names (log scale)")

    share = 100 * per_count["repeat_share"]
    names = per_count["names"].to_numpy()
    low, high = zip(*[_wilson_share(rate, count) for rate, count in
                      zip(per_count["repeat_share"], names)])
    right.fill_between(per_count.index, 100 * np.array(low),
                       100 * np.array(high), color=SERIES[0], alpha=0.15,
                       linewidth=0)
    solid = names >= min_names
    right.plot(per_count.index[solid], share[solid], color=SERIES[0],
               marker="o", markersize=3.5, markeredgecolor=SURFACE,
               markeredgewidth=0.8)
    right.plot(per_count.index[~solid], share[~solid], color=MUTED,
               marker="o", markersize=3, linewidth=0)
    right.set_title("b  Names that review one course twice")
    right.set_xlabel("distinct courses reviewed under the name")
    right.set_ylabel("share of names (%)")
    for axis in (left, right):
        ordered = sorted(caps.items(), key=lambda item: item[1],
                         reverse=True)
        for place, (label, cap) in enumerate(ordered):
            axis.axvline(cap + 0.5, color=MUTED, linewidth=1)
            axis.annotate(f"{label} ({cap})", (cap + 0.5, 0.98 - 0.09 *
                                               place),
                          xycoords=("data", "axes fraction"), ha="left",
                          va="top", fontsize=LABEL_SIZE, color=INK_SOFT,
                          xytext=(3, 0), textcoords="offset points")
    fig.tight_layout()
    return _save(fig, "fig03_shared_names")


def _wilson_share(rate, count, z=1.96):
    """Wilson 95 percent interval of a share from its count."""
    if count == 0:
        return np.nan, np.nan
    centre = (rate + z ** 2 / (2 * count)) / (1 + z ** 2 / count)
    half = (z / (1 + z ** 2 / count)) * np.sqrt(
        rate * (1 - rate) / count + z ** 2 / (4 * count ** 2))
    return centre - half, centre + half


def history_lengths(lengths):
    """Distribution of training courses per retained learner."""
    values, counts = np.unique(lengths, return_counts=True)
    fig, axis = plt.subplots(figsize=(FULL_WIDTH, 3.2))
    share = 100 * counts / counts.sum()
    _bars(axis, values.astype(str), share)
    axis.set_xlabel("courses in the training history")
    axis.set_ylabel("share of learners (%)")
    axis.annotate(f"{share[0]:.1f}%", (0, share[0]), ha="center",
                  va="bottom", fontsize=LABEL_SIZE, color=INK_SOFT,
                  xytext=(0, 2), textcoords="offset points")
    fig.tight_layout()
    return _save(fig, "fig04_history_lengths")


def rule_lift(rules, n_baskets, correlation=None):
    """Lift against consequent support with the lift ceiling.

    For any rule, lift cannot exceed ``N / max(n_ante, n_cons)``, so
    rules about rarely reviewed courses can reach very high lift on
    a handful of learners.
    """
    fig, axis = plt.subplots(figsize=(FULL_WIDTH, 4.2))
    for scope, filled in (("cross", False), ("within", True)):
        part = rules[rules["scope"] == scope]
        color = SCOPE[scope]
        axis.scatter(part["n_cons"], part["lift"], s=14,
                     facecolor=color if filled else "none",
                     edgecolor=color, linewidth=0.8, alpha=0.7,
                     label=f"{scope}-institution ({len(part):,})")
    grid = np.logspace(np.log10(rules["n_cons"].min()),
                       np.log10(rules["n_cons"].max()), 100)
    axis.plot(grid, n_baskets / grid, color=MUTED, linewidth=1)
    axis.annotate(f"ceiling N / n(consequent), N = {n_baskets:,}",
                  (grid[8], n_baskets / grid[8]), xytext=(6, 0),
                  textcoords="offset points", fontsize=LABEL_SIZE,
                  color=INK_SOFT)
    axis.set_xscale("log")
    axis.set_yscale("log")
    plain = ticker.FuncFormatter(lambda value, _: f"{value:,.0f}")
    for scale_axis in (axis.xaxis, axis.yaxis):
        scale_axis.set_major_formatter(plain)
        scale_axis.set_minor_formatter(ticker.NullFormatter())
    axis.set_xlabel("learners who reviewed the predicted course")
    axis.set_ylabel("lift")
    if correlation is not None:
        axis.text(0.98, 0.95, f"Spearman rho = {correlation:.3f}",
                  transform=axis.transAxes, ha="right", va="top",
                  fontsize=LABEL_SIZE, color=INK_SOFT)
    axis.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, "fig05_rule_lift")


def order_strength(orders, strong=0.8):
    """Histogram of how one-sided the review order of each pair is."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.4), sharey=True)
    bins = np.linspace(0.5, 1.0, 11)
    for axis, letter, scope in zip(axes, "ab", ("within", "cross")):
        part = orders[orders["scope"] == scope]["dominant"]
        weights = np.full(len(part), 100.0 / max(len(part), 1))
        axis.hist(part, bins=bins, weights=weights, color=SCOPE[scope],
                  edgecolor=SURFACE, linewidth=1.5)
        axis.axvline(strong, color=INK_SOFT, linewidth=1)
        share = 100 * (part >= strong).mean() if len(part) else 0.0
        axis.annotate(f"{share:.1f}% at or above {strong:g}",
                      (strong, 0.95), xycoords=("data", "axes fraction"),
                      xytext=(-4, 0), textcoords="offset points",
                      ha="right", va="top", fontsize=LABEL_SIZE,
                      color=INK_SOFT)
        axis.set_title(f"{letter}  {scope.capitalize()}-institution pairs "
                       f"({len(part):,})")
        axis.set_xlabel("share of ordered learners in the main direction")
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of pairs (%)")
    fig.tight_layout()
    return _save(fig, "fig06_order_strength")


def model_comparison(summary, gaps, leader, name="fig08_model_comparison"):
    """Hit rate and NDCG of every model, and the gap to the leader.

    Parameters
    ----------
    summary : pandas.DataFrame
        Indexed by model, best first, with ``hit_rate``, ``hr_low``,
        ``hr_high``, ``ndcg``, ``ndcg_low`` and ``ndcg_high``.
    gaps : pandas.DataFrame
        Indexed by model, with ``difference``, ``low`` and ``high``:
        the leader's hit rate minus the model's, with a clustered
        95 percent interval.
    leader : str
        Model that the gaps are measured from.
    """
    ordered = summary.iloc[::-1]
    positions = np.arange(len(ordered))
    fig, axes = plt.subplots(
        1, 3, figsize=(FULL_WIDTH + 1.6, 0.4 * len(ordered) + 1.3),
        sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]})
    panels = (("hit_rate", "hr_low", "hr_high", "a  Hit rate@10"),
              ("ndcg", "ndcg_low", "ndcg_high", "b  NDCG@10"))
    for axis, (metric, low, high, title) in zip(axes, panels):
        for spot, model in zip(positions, ordered.index):
            color = model_style(model)[0]
            axis.hlines(spot, ordered.loc[model, low],
                        ordered.loc[model, high], color=color, linewidth=2)
            _dot(axis, ordered.loc[model, metric], spot, model, size=30)
        axis.set_title(title)
        axis.set_xlim(0, ordered[high].max() * 1.08)
        axis.grid(axis="y", visible=False)
    gap_axis = axes[2]
    gap_axis.axvline(0, color=INK_SOFT, linewidth=1)
    for spot, model in zip(positions, ordered.index):
        if model not in gaps.index:
            continue
        row = gaps.loc[model]
        color = model_style(model)[0]
        gap_axis.hlines(spot, row["low"], row["high"], color=color,
                        linewidth=2)
        _dot(gap_axis, row["difference"], spot, model, size=30)
    gap_axis.set_title(f"c  {leader} minus model")
    gap_axis.set_xlabel("hit-rate gap, clustered 95% interval")
    gap_axis.grid(axis="y", visible=False)
    axes[0].set_yticks(positions, ordered.index)
    for axis in axes[:2]:
        axis.set_xlabel("value with 95% interval over learners")
    fig.tight_layout()
    return _save(fig, name)


def hit_rate_by_group(table, models, intervals, xlabel, name):
    """Hit rate of selected models across learner groups.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows are groups with a ``learners`` column; columns are models.
    models : list
        Models to draw.
    intervals : dict
        Model name to ``(low, high)`` arrays in the order of ``table``.
    xlabel : str
        Label of the group axis.
    name : str
        File name of the figure.
    """
    fig, axis = plt.subplots(figsize=(FULL_WIDTH, 4.2))
    positions = np.arange(len(table))
    for model in models:
        color, marker, filled = model_style(model)
        values = table[model].to_numpy()
        low, high = intervals[model]
        axis.fill_between(positions, low, high, color=color, alpha=0.12,
                          linewidth=0)
        axis.plot(positions, values, color=color, marker=marker,
                  markersize=6, markerfacecolor=color if filled else SURFACE,
                  markeredgecolor=color, markeredgewidth=1.4, label=model)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    labels = [f"{group}\n(n={count:,})"
              for group, count in zip(table.index, table["learners"])]
    axis.set_xticks(positions, labels)
    axis.set_xlim(-0.3, len(table) - 0.7)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("hit rate@10 (95% interval)")
    fig.tight_layout()
    return _save(fig, name)


def tuning_heatmap(grid, rank, name="fig07_tuning"):
    """Validation hit rate of implicit ALS over the penalty and scale.

    Parameters
    ----------
    grid : pandas.DataFrame
        Tuning records with ``model``, ``rank``, ``reg``, ``alpha``
        and ``hit_rate``.
    rank : int
        Rank at which the penalty x scale search ran.
    """
    part = grid[(grid["model"] == "als_implicit") & (grid["rank"] == rank)]
    table = part.pivot_table(index="alpha", columns="reg",
                             values="hit_rate")
    others = grid[(grid["model"] == "als_implicit")
                  & (grid["rank"] != rank)].sort_values("rank")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(FULL_WIDTH + 1, 3.6),
        gridspec_kw={"width_ratios": [1.6, 1]}
    )
    values = table.to_numpy()
    image = left.imshow(values, cmap="Blues", aspect="auto",
                        vmin=np.nanmin(values) * 0.95)
    left.set_xticks(np.arange(table.shape[1]),
                    [f"{value:g}" for value in table.columns])
    left.set_yticks(np.arange(table.shape[0]),
                    [f"{value:g}" for value in table.index])
    left.grid(False)
    middle = np.nanmean(values)
    for (row, col), value in np.ndenumerate(values):
        if np.isnan(value):
            continue
        left.annotate(f"{value:.3f}", (col, row), ha="center",
                      va="center", fontsize=LABEL_SIZE,
                      color=SURFACE if value > middle else INK)
    best_row, best_col = np.unravel_index(np.nanargmax(values),
                                          values.shape)
    left.add_patch(Rectangle((best_col - 0.5, best_row - 0.5), 1, 1,
                             fill=False, edgecolor=INK, linewidth=1.8))
    left.set_title(f"a  Implicit ALS at rank {rank}")
    left.set_xlabel("penalty λ (regParam)")
    left.set_ylabel("confidence scale α")
    fig.colorbar(image, ax=left, fraction=0.046, pad=0.04,
                 label="validation hit rate")
    best_alpha, best_reg = others["alpha"].iloc[0], others["reg"].iloc[0]
    ranks = list(others["rank"].astype(int)) + [rank]
    scores = list(others["hit_rate"]) + [table.loc[best_alpha, best_reg]]
    order = np.argsort(ranks)
    right.plot(np.array(ranks)[order], np.array(scores)[order],
               color=SERIES[0], marker="o", markersize=5,
               markeredgecolor=SURFACE, markeredgewidth=1.5)
    right.set_xscale("log", base=2)
    right.set_xticks(sorted(ranks), [str(value) for value in sorted(ranks)])
    right.set_title(f"b  Rank at λ = {best_reg:g}, α = {best_alpha:g}")
    right.set_xlabel("rank (log scale)")
    right.set_ylabel("validation hit rate (axis not from 0)")
    fig.tight_layout()
    return _save(fig, name)


def rule_reliability(rules, name="fig10_rule_reliability"):
    """Share of rules passing each reliability criterion, by scope.

    Parameters
    ----------
    rules : pandas.DataFrame
        Columns ``scope`` and boolean columns ``associated``,
        ``productive``, ``stable``, ``survives_strict`` and
        ``reliable``.
    """
    criteria = [("associated", "associated\n(Fisher, vs. no\nantecedent)"),
                ("productive", "productive\n(Fisher, vs. every\nparent)"),
                ("stable", "stable in\nhalf-samples"),
                ("survives_strict", "kept at the\nstrict cut"),
                ("reliable", "all three:\nproductive,\nstable, kept")]
    fig, axis = plt.subplots(figsize=(FULL_WIDTH, 4.0))
    positions = np.array([0, 1, 2, 3, 4.4])
    width = 0.36
    for offset, scope in zip((-width / 2, width / 2), ("within", "cross")):
        part = rules[rules["scope"] == scope]
        shares = [100 * part[column].mean() for column, _ in criteria]
        axis.bar(positions + offset, shares, width=width * 0.92,
                 color=SCOPE[scope], hatch="///" if scope == "cross"
                 else None, label=f"{scope}-institution ({len(part):,})")
        _value_labels(axis, positions + offset, shares, "{:.0f}")
    axis.axvline(3.7, color=GRID, linewidth=1)
    axis.set_xticks(positions, [label for _, label in criteria])
    axis.set_ylabel("share of rules (%)")
    axis.set_ylim(0, 112)
    axis.grid(axis="x", visible=False)
    axis.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, name)


def _interval_panels(tables, order, xlabels, name, letters="abc"):
    """Small multiples with models on the y axis and 95% intervals.

    Parameters
    ----------
    tables : dict
        Panel title to a DataFrame indexed by model with ``value`` and,
        where known, ``low`` and ``high``.
    order : list
        Models from top to bottom.
    xlabels : dict
        Panel title to its x-axis label.
    name : str
        File name of the figure.
    """
    positions = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(
        1, len(tables), figsize=(FULL_WIDTH + 1.6, 0.38 * len(order) + 1.4),
        sharey=True)
    for axis, letter, (title, table) in zip(np.atleast_1d(axes), letters,
                                            tables.items()):
        for spot, model in zip(positions, order):
            if model not in table.index:
                continue
            row = table.loc[model]
            color = model_style(model)[0]
            if "low" in table and np.isfinite(row["low"]):
                axis.hlines(spot, row["low"], row["high"], color=color,
                            linewidth=2)
            _dot(axis, row["value"], spot, model, size=30)
        axis.set_title(f"{letter}  {title}")
        axis.set_xlabel(xlabels[title])
        axis.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(positions, order)
    fig.tight_layout()
    return _save(fig, name)


def evaluation_views(tables, order, name="fig11_evaluation_views"):
    """Hit rate of each model under several ways of averaging.

    Parameters
    ----------
    tables : dict
        View name to a DataFrame indexed by model with ``value`` and
        optional ``low`` and ``high``.
    order : list
        Models from top to bottom.
    """
    labels = {title: "hit rate@10" for title in tables}
    return _interval_panels(tables, order, labels, name)


def protocol_comparison(tables, order, name="fig12_protocols"):
    """Hit rate of each model under each evaluation protocol.

    Parameters
    ----------
    tables : dict
        Protocol name to a DataFrame indexed by model with ``value``,
        ``low`` and ``high``.
    order : list
        Models from top to bottom.
    """
    labels = {title: "hit rate@10 (95% interval)" for title in tables}
    return _interval_panels(tables, order, labels, name)
