import pytest

pytest.importorskip("fim")

from nextcourse import recommenders as rec  # noqa: E402
from nextcourse import study  # noqa: E402
from nextcourse.config import Config  # noqa: E402


@pytest.fixture
def setup(synthetic_data):
    import pandas as pd

    folder, _ = synthetic_data
    reviews = pd.read_csv(f"{folder}/Coursera_reviews.csv")
    courses = pd.read_csv(f"{folder}/Coursera_courses.csv")
    reviews = reviews.drop_duplicates(["reviewers", "course_id"])
    reviews["date"] = pd.to_datetime(reviews["date_reviews"],
                                     format="%b %d, %Y")
    reviews = reviews.sort_values(["reviewers", "date", "course_id"])
    counts = reviews.groupby("reviewers")["course_id"].transform("size")
    reviews = reviews[counts >= 2]
    latest = reviews.groupby("reviewers").tail(1)
    train = reviews.drop(latest.index)
    institutions = courses.set_index("course_id")["institution"]
    return rec.Interactions(train), train, institutions, latest


def test_every_baseline_is_tuned_and_scored(setup):
    inter, train, institutions, latest = setup
    cfg = Config(knn_alphas=(0.5, 1.0), knn_shrinks=(0.0,),
                 rp3_alphas=(1.0,), rp3_betas=(0.0, 0.5),
                 ease_regs=(10.0, 100.0), recent_days=(365,))
    tuned = study.tune_baselines(inter, train, institutions, latest, cfg)
    assert set(tuned["params"]) == set(study.BASELINES)
    assert tuned["params"]["recent"] == {"days": 365}
    assert isinstance(tuned["params"]["recent"]["days"], int)
    budget = study.tuning_budget(tuned["grid"])
    assert budget["knn"] == 2
    assert budget["institution"] == 1
    # EASE starts with 2 penalties and may extend past an edge twice
    assert 2 <= budget["ease"] <= 4
    scored = study.score_baselines(inter, train, institutions, latest,
                                   tuned["params"], cfg)
    assert set(scored["per_user"]) == set(study.BASELINES.values())
    hit, _ = scored["per_user"]["Institution popularity"]
    # Synthetic learners mostly stay in their institution's sequence
    assert hit.mean() > 0.5
