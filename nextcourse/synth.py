"""Synthetic review files with the layout and quirks of the real data.

The Kaggle files are large and must be downloaded, so tests and quick
runs use a small generated copy instead. The generator writes
``Coursera_reviews.csv`` and ``Coursera_courses.csv`` with the same
columns, date format and quoting as the originals, and it reproduces
the properties the pipeline has to handle:

- most review rows appear three times;
- review text contains commas, doubled quotes and line breaks;
- a few display names are shared by two learners, so they review
  one course twice;
- most learners follow their institution's course sequence, which
  gives the miners ordered rules to find.

Run ``python -m nextcourse.synth data/synthetic`` to write the files.
"""

import argparse
import csv
import datetime as dt
import os

import numpy as np

REVIEW_COLUMNS = ["reviews", "reviewers", "date_reviews", "rating",
                  "course_id"]
COURSE_COLUMNS = ["name", "institution", "course_url", "course_id"]
TEXTS = (
    "Great course, well structured.",
    'The lectures were clear and the "quizzes" helped a lot.',
    "Good content.\nThe assignments took longer than expected.",
    "Too basic for me, but well taught",
    "Excellent instructor; I would take the next course.",
)
STARS = (5, 4, 3, 2, 1)
STAR_SHARES = (0.78, 0.14, 0.04, 0.02, 0.02)


def _date_text(day):
    """Format a date like the source file, for example ``Mar 5, 2019``."""
    return f"{day.strftime('%b')} {day.day}, {day.year}"


def generate(out_dir, n_learners=2000, n_institutions=6, track_length=5,
             n_shared=20, triple_share=0.9, seed=0):
    """Write the two CSV files and return their expected properties.

    Parameters
    ----------
    out_dir : str
        Folder for ``Coursera_reviews.csv`` and ``Coursera_courses.csv``.
    n_learners : int
        Learners to simulate before shared names are added.
    n_institutions, track_length : int
        Each institution offers one sequence of ``track_length``
        courses.
    n_shared : int
        Names given to a second learner who reviews one of the same
        courses, so the name reviews that course twice.
    triple_share : float
        Share of distinct rows written three times; the rest are
        written once.
    seed : int
        Seed of the random generator; the output is identical for the
        same arguments.

    Returns
    -------
    dict
        ``distinct_rows``, ``written_rows``, ``n_courses`` and
        ``shared_names`` (the names that review a course twice).
    """
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)

    courses = []
    for inst in range(n_institutions):
        for step in range(track_length):
            course_id = f"inst{inst}-course{step + 1}"
            courses.append({
                "name": f"Course {step + 1} of Institution {inst}",
                "institution": f"Institution {inst}",
                "course_url": f"https://www.coursera.org/learn/{course_id}",
                "course_id": course_id,
            })
    course_ids = [row["course_id"] for row in courses]

    start = dt.date(2016, 1, 1)
    rows = []
    histories = {}
    for learner in range(n_learners):
        name = f"By Learner{learner:05d} {chr(65 + learner % 26)}"
        length = min(1 + rng.geometric(0.45), len(course_ids))
        if rng.random() < 0.8:
            # Follow the home institution's sequence from its start
            inst = rng.integers(n_institutions)
            path = [f"inst{inst}-course{step + 1}"
                    for step in range(min(length, track_length))]
        else:
            path = [str(c) for c in
                    rng.choice(course_ids, size=length, replace=False)]
        day = start + dt.timedelta(days=int(rng.integers(0, 1600)))
        for course_id in path:
            rows.append(_review(rng, name, course_id, day))
            day += dt.timedelta(days=int(rng.integers(0, 90)))
        histories[name] = path

    # A second person under an existing name reviews one of its courses
    names = list(histories)
    shared = [str(n) for n in
              rng.choice(names, size=n_shared, replace=False)]
    for name in shared:
        course_id = histories[name][0]
        day = start + dt.timedelta(days=int(rng.integers(0, 1600)))
        rows.append(_review(rng, name, course_id, day))

    written = []
    for row in rows:
        copies = 3 if rng.random() < triple_share else 1
        written.extend([row] * copies)
    order = rng.permutation(len(written))
    written = [written[pos] for pos in order]

    _write(os.path.join(out_dir, "Coursera_reviews.csv"), REVIEW_COLUMNS,
           written)
    _write(os.path.join(out_dir, "Coursera_courses.csv"), COURSE_COLUMNS,
           courses)
    return {
        "distinct_rows": len(set(tuple(row.values()) for row in rows)),
        "written_rows": len(written),
        "n_courses": len(courses),
        "shared_names": sorted(shared),
    }


def _review(rng, name, course_id, day):
    """One review row in the column order of the source file."""
    return {
        "reviews": TEXTS[rng.integers(len(TEXTS))],
        "reviewers": name,
        "date_reviews": _date_text(day),
        "rating": int(rng.choice(STARS, p=STAR_SHARES)),
        "course_id": course_id,
    }


def _write(path, columns, rows):
    """Write rows as CSV with doubled quotes, like the source files."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir")
    parser.add_argument("--learners", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    info = generate(args.out_dir, n_learners=args.learners, seed=args.seed)
    print(f"wrote {info['written_rows']} review rows "
          f"({info['distinct_rows']} distinct) and {info['n_courses']} "
          f"courses to {args.out_dir}")


if __name__ == "__main__":
    main()
