# Coursera Next-Course Recommender

[![CI](https://github.com/wafvocal/coursera-next-course-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/wafvocal/coursera-next-course-recommender/actions/workflows/ci.yml)

Can the courses that learners review together predict the next course they
review? This project mines 1.45 million Coursera reviews with Spark, compares
thirteen recommenders on each learner's latest course, and checks how much of
the answer holds up once merged identities, popular courses and time are
accounted for.

In short: the best models find the next course for about 36% of learners,
against 16% for a list of popular courses. Most of that gain comes from
learners who stay with an institution they know, where a list of that
institution's most reviewed courses does almost as well. With a realistic
split by date, no model is shown to beat popularity once target courses are
treated as the sample.

Built with PySpark 4.1 (FP-Growth, PrefixSpan, ALS), NumPy and SciPy
(neighborhood models, EASE, metrics, statistical tests), PyFIM, pandas and
Matplotlib. The full report is in [`main.ipynb`](main.ipynb). To read it
without Jupyter, open it on
[nbviewer](https://nbviewer.org/github/wafvocal/coursera-next-course-recommender/blob/main/main.ipynb)
or download [`main.html`](main.html).

![Pipeline of the study](figures/fig01_pipeline.png)

## Results

Each model ranks the full catalog for 57,495 learners whose latest review is
held out. All settings were chosen on a separate 20% of learners.

| Model | Hit rate@10 | NDCG@10 |
|---|---|---|
| RP3beta | 0.364 | 0.243 |
| Item kNN, tuned popularity exponent | 0.364 | 0.242 |
| EASE | 0.362 | 0.237 |
| Association rules, tuned thresholds | 0.356 | 0.233 |
| Markov model over the last courses | 0.353 | 0.247 |
| Item-based CF, implicit | 0.344 | 0.238 |
| Implicit ALS | 0.335 | 0.229 |
| Institution popularity | 0.260 | 0.162 |
| Popularity | 0.162 | 0.079 |

The table leaves out four models that the report also covers: transitions
from the last course (0.344) and explicit item CF (0.343), which match
implicit item CF, and recent popularity (0.172) and explicit ALS (0.162),
which score close to popularity. Bootstrap intervals over learners are about
±0.004 around each hit rate.

What the results show:

- The six leading models cannot be ranked once target courses are treated
  as a sample. The clustered tests resample the 589 target courses and
  correct over all 78 pairs of models. On that basis no difference among the
  top six is significant, and RP3beta, item kNN and EASE are equivalent in
  hit rate within one percentage point. Nine of the ten models that use the
  learner's history score significantly above all three popularity lists;
  explicit ALS returns the popularity list itself. Over learners on
  this catalog, without clustering, RP3beta, kNN and EASE do score above the
  rules.
- The leaders depend on popular courses. On test samples drawn against
  popularity, implicit ALS and the item CF variants come first and cannot be
  separated, RP3beta, kNN and EASE fall to the middle, and the rules keep
  only half of their hit rate.
- Time matters as much as the model. With one calendar cutoff for everyone,
  the Markov model, kNN and RP3beta are tied at the top, the rules drop to
  sixth, and a list of recently popular courses scores above ALS and item CF.
  The margin over popularity shrinks from 17 to 20 points to 3 to 7, and with
  target courses as clusters no model is significantly above global
  popularity, though the leaders stay above institution popularity.
- The models predict a next course from a known institution well and a move
  to a new one poorly. When the next course comes from an institution the learner
  already knows, the leading models hit 81 to 85% of the time. Listing that
  institution's most reviewed courses already hits 84%, and no model is
  significantly better, though a gain of a few points cannot be ruled out. For the other 71.5% of learners, no model reaches
  18%, against 15% for popularity, and no difference is significant.
- Most reliable course combinations stay inside one institution. Rules within
  one institution mostly restate published specializations, with a median
  confidence of 0.59. Across institutions the median is 0.10, and only 11 of
  842 rules pass the significance, stability and identity tests.
- Star ratings add nothing detectable. 78.5% of reviews give five stars,
  item CF performs equivalently with and without them, and explicit ALS
  reduces to the popularity list.

![Hit rate under the three evaluation protocols](figures/fig12_protocols.png)

## Data

[Course Reviews on Coursera](https://www.kaggle.com/datasets/imuhammad/course-reviews-on-coursera)
(Kaggle, 2020) has two CSV files collected from public course pages:

- `Coursera_reviews.csv`: 1,454,711 rows of reviewer name, course, stars,
  date and review text
- `Coursera_courses.csv`: 623 courses with their institution

After cleaning, 519,947 distinct reviews remain under 287,808 names, for 604
courses dated 7 August 2015 to 10 October 2020. The data is not stored in
this repository; check the terms on the dataset page before reusing it. The
reviews carry reviewer display names, and the notebook prints counts only,
never a name.

Two quirks of the files shape the design. Most rows appear exactly three
times, so everything starts with deduplication. There are also no learner
IDs, only display names, so one name can stand for several people. A name
that reviews the same course twice, or more courses than 99% of names, is
treated as shared and removed. The filter looks at each name without its
held-out course, so whether a learner is kept never depends on the answer
the models must predict. It removes 5,568 names and leaves 72,062 learners
with at least two courses.

## Method

1. Staging: one Spark pass reads the CSVs with an explicit schema and
   writes Parquet with a 64-bit hash per row. Nulls, ranges and every later
   step are checked by pass/fail tables in the notebook.
2. Split: each learner's latest review is the target. A seeded hash sends
   20% of learners to tuning and reports results on the other 80%.
3. Patterns: FP-Growth finds frequent course sets and rules, cross-checked
   against PyFIM, and PrefixSpan finds the order in which courses are taken.
   Every reported rule is tested with Fisher's exact test at a Bonferroni
   level and with stability selection over 100 half-samples.
4. Recommenders: popularity, association rules, item-based CF and ALS
   (implicit and explicit each), plus recent and institution popularity, a
   last-course transition model, a Markov model, item kNN with a tuned
   popularity exponent, RP3beta and EASE. Each tunable model is searched
   coarse to fine on the tuning learners, with 4 to 16 settings per model.
5. Evaluation: hit rate@10 and NDCG@10 over the full catalog, with
   bootstrap intervals and sign-flip tests by target-course cluster, Holm
   correction and equivalence tests (TOST) at a margin of 0.01.

## What this means for a platform

- For a "more from this institution" panel, a list of the institution's most
  reviewed courses reaches 84% against 85% for the best model, a gap the
  clustered test does not separate from zero. The list needs no model to
  train, serve or monitor.
- If a model is used, RP3beta is a reasonable default. It needs one sparse
  matrix product and stays in the top three under every protocol, although
  the clustered tests do not separate it from the next five models.
- Co-reviews do not help discovery. For the 71.5% of learners whose next
  course comes from a new institution, no model differs significantly from
  popularity, so gains there would need other signals, such as course
  content.
- Offline estimates of the benefit should come from a split by date. There
  the margin over popularity is 3 to 7 points, not the 17 to 20 of the
  standard protocol, and a list of recently popular courses belongs among
  the baselines.
- Star ratings add nothing measurable to the ranking. All of these results
  are offline hit rates on reviews; an online test on enrollments would be
  needed before any of them is used to size a business case.

## Sensitivity checks

| Check | What it tests | Outcome |
|---|---|---|
| Leakage audit | Reviews after the target in training; names whose inclusion depends on the target | 29% of training rows postdate a target; the identity filter can shift a difference by at most about 0.005 |
| Stricter identity cut | Sensitivity to merged names | Hit rates move by at most 0.017; 96% of cross-institution rules disappear, and scaling the support to the smaller sample brings back only 3 |
| Global time split, three cutoffs | One calendar cutoff with retuning | Markov, kNN and RP3beta tied at the top; recent popularity above ALS and item CF; no model significantly above global popularity with courses as clusters |
| Popularity-debiased samples and weighting | Accuracy on less popular targets | ALS and row-normalized item CF lead; rules keep about half their hit rate |
| Group-balanced average | Equal weight per history length and institution group | Rules fall to ninth |
| Rule reliability | Fisher tests, stability, survival at the strict cut | 208 within-institution and 11 cross-institution rules hold |
| Ablations | Popularity fill, rating encoding, ALS confidence, seeds and iterations | No conclusion changes |

## Limitations

- A review is not an enrollment, and its date can trail the course by
  weeks. 5.3% of targets share a date with a training review.
- The data ends in October 2020, half of it from 2020, and only learners
  with at least two reviews are evaluated.
- With 589 target courses, the clustered 95% intervals of the gaps among the
  leaders reach 0.4 to 2 points on either side, so smaller gaps cannot be
  separated.
- The clustered tests cover every pair of models, but that family was chosen
  after an earlier run on the same data and was not registered in advance.
- No model uses course content, so moves to a new institution can only be
  reached through popularity.
- Spark ran in local mode on one machine. Scoring after the split runs in
  NumPy on the driver, which suits about 600 courses but not a much larger
  catalog.

## Reproducing the results

You need Python 3.12 and Java 17 or 21 for Spark. The reported run took
about four and a half hours on 16 cores under WSL2, most of it in ALS refits and
retuning for the time split.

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

Download the two CSV files from Kaggle into `data/`, for example with the
Kaggle CLI:

```bash
kaggle datasets download imuhammad/course-reviews-on-coursera -p data --unzip
```

Then open `main.ipynb` and run all cells, or run it headless with papermill
(`pip install papermill`): `papermill main.ipynb out.ipynb`. The run writes
the figures to `figures/` and the per-learner hits and NDCG of every model to
`results/per_learner.npz`, with no reviewer names, so new tests need no
rerun.

Every threshold, grid and seed is in
[`nextcourse/config.py`](nextcourse/config.py), and the report's appendices
give the reason for each value and design decision. Three environment
variables override the defaults:

| Variable | Default | Purpose |
|---|---|---|
| `NEXTCOURSE_DATA` | `data` | Folder with the two CSV files |
| `NEXTCOURSE_MASTER` | `local[*]` | Spark master URL |
| `NEXTCOURSE_WORK` | system temp directory | Folder in which the run makes its own scratch folder for staged tables and checkpoints; only that new folder is deleted |

Seeds fix the splits, the tuning group and all resampling. ALS uses a fixed
number of blocks, so its factors do not depend on the number of cores,
although a different BLAS build can change ALS results in the last digits.

### Trying it without the Kaggle data

`nextcourse-synth` writes small files in the same layout, with the same
quirks (tripled rows, multi-line text, names shared by two learners):

```bash
nextcourse-synth data --learners 2000
```

The Spark tests run the pipeline on these files. The numbers mean nothing,
but every stage runs.

## Tests

```bash
pip install pytest ruff
ruff check .
pytest
```

The 51 tests cover the metrics, the clustered and Holm-corrected tests,
SNIPS, ranking and tie-breaking, every baseline, and the data generator. The
Spark tests run the real stages on synthetic data: CSV parsing,
deduplication, the identity filter, the splits, FP-Growth against PyFIM and
ALS reproducibility. They are skipped when no Java runtime is found. CI runs
everything on each push against the pinned versions, and again inside the
Docker image.

## Repository layout

```
main.ipynb            report: question, method, results, discussion, references
main.html             the executed report as static HTML
nextcourse/
  config.py           all settings
  preparation.py      Spark session, staging, deduplication, identity filter, splits
  mining.py           FP-Growth, PrefixSpan, rule tests, stability selection
  recommenders.py     popularity, rules, item-based CF, ALS, top-k ranking
  baselines.py        recency, institution, transition, Markov, kNN, RP3beta, EASE
  evaluation.py       metrics, bootstrap, cluster tests, Holm, TOST, SNIPS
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
The lab compared six recommenders and concluded that association rules
predicted the next course best. This version adds seven stronger baselines
with comparable tuning, an identity filter that never sees the target,
clustered and corrected tests, debiased and time-based evaluation, and
tested, installable code. With those in place, the rules no longer come
first, and no single model leads under every protocol. The commit history
after the tag shows each step.
