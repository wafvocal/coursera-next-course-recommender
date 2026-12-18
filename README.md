# Coursera Next-Course Recommender

[![CI](https://github.com/wafvocal/coursera-next-course-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/wafvocal/coursera-next-course-recommender/actions/workflows/ci.yml)

Can the courses that learners review together predict the next course they
take? This project mines 1.45 million Coursera reviews with Spark, compares
six recommenders on each learner's latest course, and tests how much of the
answer survives stricter checks on identity, popularity and time.

Built with PySpark 4.1 (FP-Growth, PrefixSpan, ALS), NumPy and SciPy
(item-based CF, metrics, statistical tests), PyFIM, pandas, Matplotlib.
The full report is in [`main.ipynb`](main.ipynb); [`main.html`](main.html)
shows it without Jupyter.

![Pipeline of the study](figures/fig01_pipeline.png)

## Results

Every model produces a top-10 list from the full catalog for 57,290
learners whose latest review is held out.

| Model | Hit rate@10 | NDCG@10 |
|---|---|---|
| Association rules (tuned) | 0.355 | 0.232 |
| Item-based CF, implicit | 0.343 | 0.238 |
| Implicit ALS | 0.326 | 0.222 |
| Popularity | 0.161 | 0.079 |

95% bootstrap intervals are about ±0.004 around each hit rate.

![Hit rate and NDCG of the six recommenders](figures/fig08_model_comparison.png)

What the numbers say:

- Rules and item-based CF are practically tied. The rules lead by 1.2
  points in hit rate, which is smaller than the 2.15-point bias that merged
  reviewer names could cause. Item-based CF ranks its hits higher and
  covers 99.8% of the catalog, against 44.8% for the rules.
- Most of the gap is popularity. The rules recommend courses at the
  95th popularity percentile. On test samples drawn against popularity
  they lose half of their hit rate, and item-based CF comes first.
- The next course is predictable mainly within an institution. When it
  comes from an institution the learner already knows, the personalized
  models hit 81 to 85% of the time. For the other 71.4% of learners, every
  model is within 3 points of popularity.
- Course combinations are reliable only inside an institution. Rules
  within one institution have a median confidence of 0.59 and mostly
  reproduce published specializations. Across institutions the median
  confidence is 0.10, and only 11 of 829 rules pass the significance,
  stability and identity tests.
- Star ratings add nothing. 78.5% of reviews give five stars, and
  models trained on ratings do no better than those trained on the bare
  fact of a review. Explicit ALS reproduces the popularity list.

## Data

[Course Reviews on Coursera](https://www.kaggle.com/datasets/imuhammad/course-reviews-on-coursera)
(Kaggle, 2020): two CSV files collected from public course pages.

- `Coursera_reviews.csv`: 1,454,711 rows of reviewer name, course,
  stars, date and review text.
- `Coursera_courses.csv`: 623 courses with their institution.

After cleaning, 519,947 distinct reviews remain under 287,808 names, for
604 courses, dated 7 August 2015 to 10 October 2020.

Two properties of the data drive most of the design:

- No learner IDs. Reviewers are identified only by a display name,
  often a first name and an initial, so one name can stand for several
  people. Names that review the same course
  twice, or more courses than 99% of names, are treated as shared and
  removed (5,828 names). 71,802 learners with at least two courses remain.
- Every row appears three times. 89.6% of distinct rows occur exactly
  three times in the raw file, so the data is deduplicated before anything
  else.

The data is not stored in this repository.

## Method

1. **Staging.** One Spark pass reads the CSVs with an explicit schema and
   writes Parquet, with a 64-bit hash per row for deduplication. Nulls and
   value ranges are checked.
2. **Split.** Each learner's latest review is the test target. 20% of
   learners, chosen by a seeded hash, are used only for tuning; results are
   reported on the other 80%.
3. **Patterns.** FP-Growth finds frequent course sets and association rules;
   PrefixSpan finds the order in which courses are reviewed. Spark's
   FP-Growth output is cross-checked against PyFIM.
4. **Recommenders.** Popularity, association rules, item-based CF (implicit
   and explicit) and ALS (implicit and explicit), all ranking the full
   catalog with one shared tie-break.
5. **Evaluation.** Hit rate@10 and NDCG@10 with bootstrap intervals, and
   paired sign-flip randomization tests between models.

## Robustness checks

| Check | What it tests | Outcome |
|---|---|---|
| Leakage audit | How far the held-out review leaks into training and the identity filter | Bounds a 2.15-point bias; covers the leads over popularity and ALS, not rules over item CF |
| Stricter identity cut (95th percentile) | Sensitivity to merged names | Hit rates move by at most 0.018; 96% of cross-institution rules disappear |
| Global time split | One calendar cutoff instead of per-learner holdout | Rules stay first (0.213); ALS overtakes item CF |
| Popularity-debiased samples | Accuracy on less popular targets | Rules fall from 1st to 5th |
| Group-balanced average | Equal weight per history length and institution group | Rules fall to 4th |
| Rule reliability | Fisher tests with Bonferroni correction, stability selection | 11 of 829 cross-institution rules hold |
| Ablations | Popularity fill, rating encoding, ALS confidence, seeds and iterations | Rules 0.352 without the fill; ALS within 0.002 across seeds |

## Limitations

- A review is not an enrollment. Its date can follow the start of a course
  by weeks, and 5.3% of targets share a date with a training review.
- The data ends in October 2020, and 52.2% of reviews are from 2020. Only
  learners with at least two reviews are evaluated.
- The time split uses a single cutoff, and learners were filtered on the
  full log, including reviews after the cutoff.
- Tuning budgets differ: rules got 14 settings, item-based CF 4, and the
  ALS rank stopped at 64, the edge of its grid.
- No model uses course content or review order, so moves to a new
  institution can only be reached through popularity.
- Spark ran in local mode on one server. Scoring after the split runs in
  NumPy on the driver, which suits about 600 courses but not a much larger
  catalog.

## Reproducing the results

Requirements: Python 3.12 and Java 17 or 21 for Spark. The Spark driver is
set to 4 GB of memory.

```bash
git clone https://github.com/wafvocal/coursera-next-course-recommender.git
cd coursera-next-course-recommender
pip install -r requirements.txt jupyterlab
pip install -e . --no-deps
```

Or build the Docker image, which includes Java and starts JupyterLab on
port 8888:

```bash
docker build -t nextcourse .
docker run --rm -p 8888:8888 -v "$PWD/data:/app/data" nextcourse
```

Download the two CSV files from the Kaggle page into `data/`, or with the
Kaggle CLI:

```bash
kaggle datasets download imuhammad/course-reviews-on-coursera -p data --unzip
```

Then open `main.ipynb` and run all cells. The reported run took 17.7
minutes on 4 Spark cores; tuning and the retuning for the time split take
about half of that.

Every threshold, grid and seed is in
[`nextcourse/config.py`](nextcourse/config.py). Three environment variables
override the defaults:

| Variable | Default | Purpose |
|---|---|---|
| `NEXTCOURSE_DATA` | `data` | Folder with the two CSV files |
| `NEXTCOURSE_MASTER` | `local[*]` | Spark master URL |
| `NEXTCOURSE_WORK` | new folder in the system temp directory | Staged Parquet tables and checkpoints, deleted at the end |

Seeds fix the splits, the tuning group and all resampling, and ALS uses a
fixed number of blocks, so the results do not depend on the number of
cores.

### Trying it without the Kaggle data

`nextcourse-synth` writes small files in the same layout, with the same
quirks (tripled rows, multi-line text, names shared by two learners):

```bash
nextcourse-synth data --learners 2000
```

The Spark tests run the pipeline stages on these files. The full notebook
has not been run on them yet, and its numbers would mean nothing.

## Tests

```bash
pip install pytest ruff
ruff check .
pytest
```

The 23 unit tests cover the metrics, the randomization test, ranking and
tie-breaking, and the data generator. The 9 Spark tests run the real
stages on synthetic data: CSV parsing, deduplication, the identity filter,
both splits, FP-Growth against PyFIM and ALS reproducibility. They are
skipped when no Java runtime is found. CI runs everything on each push
against the pinned versions, and again inside the Docker image.

## Repository layout

```
main.ipynb            report: question, method, results, discussion, references
main.html             the executed report as static HTML
nextcourse/
  config.py           all settings
  preparation.py      Spark session, staging, deduplication, identity filter, splits
  mining.py           FP-Growth, PrefixSpan, rule tests, stability selection
  recommenders.py     popularity, rules, item-based CF, ALS, top-k ranking
  evaluation.py       metrics, bootstrap, randomization tests, debiased samples
  study.py            tuning and scoring routines shared by the notebook
  checks.py           pass/fail tables run throughout the notebook
  synth.py            synthetic data in the Kaggle layout
  plots.py, timing.py figures and cell timings
tests/                unit tests and Spark tests on synthetic data
figures/              figures saved by the notebook
requirements.txt      package versions of the reported run
pyproject.toml        package metadata, ruff and pytest settings
Dockerfile            Python 3.12, Java 17 and the pinned packages
```

## Project history

This started as a lab for a Big Data and Cloud Computing course. The
submitted version is kept in
[BDCC-Lab-1](https://github.com/wafvocal/BDCC-Lab-1) and tagged here as
[`v0-coursework`](https://github.com/wafvocal/coursera-next-course-recommender/tree/v0-coursework).
Since then:

- claims the evidence did not support were corrected;
- the project runs from the public Kaggle data, or from synthetic data;
- the code is an installable package with unit and Spark tests, CI and a
  Docker image, and ALS results no longer depend on the machine.

Work in progress adds stronger baselines with equal tuning budgets,
time-based evaluation as the main protocol, and stricter statistics. The
commit history after the tag shows each step.
