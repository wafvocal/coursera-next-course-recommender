import pandas as pd

from nextcourse import synth


def test_files_have_the_source_columns(tmp_path):
    synth.generate(tmp_path, n_learners=100, seed=0)
    reviews = pd.read_csv(tmp_path / "Coursera_reviews.csv")
    courses = pd.read_csv(tmp_path / "Coursera_courses.csv")
    assert reviews.columns.tolist() == synth.REVIEW_COLUMNS
    assert courses.columns.tolist() == synth.COURSE_COLUMNS


def test_reported_counts_match_the_file(tmp_path):
    info = synth.generate(tmp_path, n_learners=200, seed=1)
    reviews = pd.read_csv(tmp_path / "Coursera_reviews.csv")
    assert len(reviews) == info["written_rows"]
    assert len(reviews.drop_duplicates()) == info["distinct_rows"]
    assert info["written_rows"] > 2 * info["distinct_rows"]


def test_shared_names_review_a_course_twice(tmp_path):
    info = synth.generate(tmp_path, n_learners=200, n_shared=7, seed=2)
    reviews = pd.read_csv(tmp_path / "Coursera_reviews.csv")
    counts = reviews.drop_duplicates().groupby(
        ["reviewers", "course_id"]).size()
    repeated = sorted(counts[counts > 1].index.get_level_values(0))
    assert repeated == info["shared_names"]


def test_text_survives_quotes_and_line_breaks(tmp_path):
    synth.generate(tmp_path, n_learners=300, seed=3)
    text = pd.read_csv(tmp_path / "Coursera_reviews.csv")["reviews"]
    assert text.str.contains("\n").any()
    assert text.str.contains('"').any()
    assert set(text) <= set(synth.TEXTS)


def test_output_is_reproducible(tmp_path):
    synth.generate(tmp_path / "a", n_learners=100, seed=9)
    synth.generate(tmp_path / "b", n_learners=100, seed=9)
    first = (tmp_path / "a" / "Coursera_reviews.csv").read_bytes()
    second = (tmp_path / "b" / "Coursera_reviews.csv").read_bytes()
    assert first == second
