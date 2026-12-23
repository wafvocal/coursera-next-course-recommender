"""End-to-end checks of the Spark stages on synthetic data."""

import numpy as np
import pytest
from pyspark.sql import functions as F

from nextcourse import preparation as prep
from nextcourse import recommenders as rec

pytestmark = pytest.mark.spark
SEED = 42


@pytest.fixture(scope="module")
def clean(spark, synthetic_data, tmp_path_factory):
    folder, _ = synthetic_data
    reviews, _ = prep.load_raw(spark, folder)
    staged = prep.stage_raw(
        reviews, str(tmp_path_factory.mktemp("staged") / "reviews"))
    return prep.deduplicate(staged).cache()


@pytest.fixture(scope="module")
def split(clean):
    names = prep.name_profile(clean)
    flagged, _ = prep.flag_shared_names(names, 0.99)
    learners = prep.select_learners(clean, flagged, 2)
    train, test = prep.split_latest(learners, SEED)
    return flagged, learners, train.toPandas(), test.toPandas()


def test_multiline_csv_parses_every_row(spark, synthetic_data):
    folder, info = synthetic_data
    reviews, courses = prep.load_raw(spark, folder)
    assert reviews.count() == info["written_rows"]
    assert courses.count() == info["n_courses"]
    assert reviews.filter(F.col("rating").isNull()).count() == 0


def test_deduplication_keeps_one_row_per_review(clean, synthetic_data):
    _, info = synthetic_data
    assert clean.count() == info["distinct_rows"]
    assert clean.filter(F.col("date").isNull()).count() == 0


def test_shared_names_are_flagged(split, synthetic_data):
    _, info = synthetic_data
    flagged = {row.reviewers for row in split[0].collect()}
    assert set(info["shared_names"]) <= flagged


def test_split_holds_out_one_latest_course_per_learner(split):
    _, learners, train, test = split
    assert test["reviewers"].is_unique
    assert set(test["reviewers"]) == set(train["reviewers"])
    assert len(train) + len(test) == learners.count()
    latest = train.groupby("reviewers")["date"].max()
    held_out = test.set_index("reviewers")["date"]
    assert (held_out >= latest.reindex(held_out.index)).all()
    pairs = set(zip(train["reviewers"], train["course_id"]))
    assert not pairs & set(zip(test["reviewers"], test["course_id"]))


def test_split_is_reproducible(clean, split):
    _, learners, _, test = split
    _, again = prep.split_latest(learners, SEED)
    again = again.toPandas().sort_values("reviewers")
    first = test.sort_values("reviewers")
    assert first["course_id"].tolist() == again["course_id"].tolist()


def test_tuning_group_is_stable_and_near_its_share(split):
    _, learners, _, _ = split
    names = learners.select("reviewers").distinct()
    flags = names.withColumn("tuning", prep.tuning_flag(SEED, 0.2))
    first = flags.toPandas().set_index("reviewers")["tuning"]
    second = flags.toPandas().set_index("reviewers")["tuning"]
    assert first.equals(second)
    assert 0.12 < first.mean() < 0.28


def test_global_time_split_never_trains_on_the_future(clean):
    cutoff = "2019-01-01"
    train, test = prep.split_global_time(clean, cutoff, SEED)
    train, test = train.toPandas(), test.toPandas()
    limit = np.datetime64(cutoff)
    assert (train["date"].astype("datetime64[ns]") <= limit).all()
    assert (test["date"].astype("datetime64[ns]") > limit).all()
    assert test["reviewers"].is_unique
    assert set(test["reviewers"]) <= set(train["reviewers"])


def test_fp_growth_matches_pyfim(spark, split):
    pytest.importorskip("fim")
    from nextcourse import mining

    _, _, train, _ = split
    baskets = mining.make_baskets(spark.createDataFrame(train))
    model, _ = mining.mine_itemsets(baskets, min_count=10, min_conf=0.05)
    itemsets = mining.itemsets_frame(model)
    spark_sets = dict(zip(itemsets["items"], itemsets["count"]))
    transactions = train.groupby("reviewers")["course_id"].apply(list)
    assert spark_sets == mining.pyfim_itemsets(transactions.tolist(), 10)


def test_als_is_reproducible_with_fixed_blocks(spark, split):
    _, _, train, _ = split
    inter = rec.Interactions(train)
    first = rec.fit_als(spark, inter, True, rank=4, reg=0.1, alpha=10.0,
                        iters=3, seed=1)
    second = rec.fit_als(spark, inter, True, rank=4, reg=0.1, alpha=10.0,
                         iters=3, seed=1)
    assert first[0].shape == (inter.shape[0], 4)
    assert first[1].shape == (inter.shape[1], 4)
    assert np.allclose(first[0], second[0])
    assert np.allclose(first[1], second[1])
    inter.release()


def test_identity_filter_ignores_the_held_out_course(clean):
    split = prep.filter_and_split(clean, 0.99, 2, SEED)
    test = split["test"].toPandas()
    # Changing every held-out review must not change who is kept
    shifted = clean.join(
        split["test"].select(*prep.KEY).withColumn("held", F.lit(True)),
        prep.KEY, "left",
    ).filter(F.col("held").isNull()).drop("held")
    names = {r.reviewers for r in split["flagged"].collect()}
    again = prep.flag_shared_names(prep.name_profile(shifted), 0.99)[0]
    assert names == {r.reviewers for r in again.collect()}
    assert test["reviewers"].is_unique
    train = split["train"].toPandas()
    assert not set(zip(train.reviewers, train.course_id)) & set(
        zip(test.reviewers, test.course_id))


def test_identity_cap_keeps_single_course_names(clean):
    split = prep.filter_and_split(clean, 0.99, 2, SEED)
    full_cap = prep.flag_shared_names(prep.name_profile(clean), 0.99)[1]
    # Holding out one review per learner can only lower course counts
    assert split["cap"] <= full_cap


def test_time_filter_sees_no_review_after_the_cutoff(clean):
    cutoff = clean.select(F.percentile_approx("date", 0.7)).first()[0]
    result = prep.filter_and_split_time(clean, cutoff.isoformat(), 0.99, 2,
                                        7)
    train, test = result["train"].toPandas(), result["test"].toPandas()
    assert (train["date"] <= cutoff).all()
    assert (test["date"] > cutoff).all()
    assert not test.duplicated("reviewers").any()
    # Every target is new to its learner and the learner has a history
    keys = set(zip(train["reviewers"], train["course_id"]))
    assert not any(key in keys for key in
                   zip(test["reviewers"], test["course_id"]))
    assert set(test["reviewers"]) <= set(train["reviewers"])
    # Adding reviews after the cutoff cannot change which names are kept
    early = clean.filter(F.col("date") <= cutoff)
    again = prep.filter_and_split_time(early, cutoff.isoformat(), 0.99, 2, 7)
    assert again["flagged"].count() == result["flagged"].count()
