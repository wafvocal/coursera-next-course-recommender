"""Loading, cleaning and splitting the review log with Spark.

All heavy steps run as Spark DataFrame transformations. Only small
aggregates and the final training and test tables (a few hundred
thousand rows) are collected to the driver.
"""

import os

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

REVIEW_SCHEMA = (
    "reviews STRING, reviewers STRING, date_reviews STRING, "
    "rating INT, course_id STRING"
)
COURSE_SCHEMA = (
    "name STRING, institution STRING, course_url STRING, course_id STRING"
)
DATE_FORMAT = "MMM d, yyyy"
KEY = ["reviewers", "course_id"]
# Every genuine reviewer name in the file starts with this byline
NAME_PREFIX = "By "
# Strings that pandas.read_csv treats as missing by default
PANDAS_NA_STRINGS = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
    "nan", "null",
)


def start_spark(app_name, master="local[*]", driver_memory="4g",
                partitions=None, checkpoint_dir=None, jvm_log=None):
    """Start a Spark session with settings sized to the machine.

    Parameters
    ----------
    app_name : str
        Name shown in the Spark UI.
    master : str
        Spark master URL; ``local[*]`` uses every local core.
    driver_memory : str
        JVM heap for the driver, for example ``"4g"``.
    partitions : int, optional
        Shuffle partitions; defaults to 8, which suits this data on one
        machine better than Spark's default of 200.
    checkpoint_dir : str, optional
        Folder for RDD checkpoints. ALS writes a checkpoint every 10
        iterations when one is set, which keeps the lineage of long
        fits short enough to serialize.
    jvm_log : str, optional
        File that receives the console output of the Java process, so
        start-up notices of the JVM do not appear in the notebook;
        errors still reach Python as exceptions.

    Returns
    -------
    pyspark.sql.SparkSession
    """
    partitions = partitions or 8
    saved = None
    if jvm_log:
        os.makedirs(os.path.dirname(jvm_log) or ".", exist_ok=True)
        saved = os.dup(2)
        log_handle = os.open(jvm_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.dup2(log_handle, 2)
        os.close(log_handle)
    try:
        spark = _build_session(app_name, master, driver_memory, partitions)
    finally:
        if saved is not None:
            os.dup2(saved, 2)
            os.close(saved)
    spark.sparkContext.setLogLevel("ERROR")
    if checkpoint_dir:
        spark.sparkContext.setCheckpointDir(checkpoint_dir)
    return spark


def _build_session(app_name, master, driver_memory, partitions):
    """Create the session; the JVM starts inside this call."""
    log_config = os.path.join(os.path.dirname(__file__),
                              "log4j2.properties")
    return (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.extraJavaOptions",
                f"-Dlog4j2.configurationFile=file:{log_config}")
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )


def load_raw(spark, data_dir):
    """Read both CSV files with explicit schemas.

    The review text contains commas, quotes and line breaks, so the
    reader is told that one record may span several lines and that a
    doubled quote escapes a quote inside a quoted field.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
    data_dir : str
        Folder holding the two CSV files.

    Returns
    -------
    tuple of pyspark.sql.DataFrame
        ``(reviews, courses)`` as read, with no cleaning applied.
    """
    reviews = spark.read.csv(
        os.path.join(data_dir, "Coursera_reviews.csv"),
        header=True,
        schema=REVIEW_SCHEMA,
        multiLine=True,
        quote='"',
        escape='"',
    )
    courses = spark.read.csv(
        os.path.join(data_dir, "Coursera_courses.csv"),
        header=True,
        schema=COURSE_SCHEMA,
    )
    return reviews, courses


def folder_bytes(path):
    """Total size in bytes of a file or of every file under a folder."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, files in os.walk(path) for name in files
    )


def stage_raw(reviews, path):
    """Write the review file once as Parquet with a row fingerprint.

    The CSV file can only be parsed by one task because a record may
    span several lines, so every pass over it is serial. This function
    reads it once, keeps the columns the study needs plus a 64-bit
    hash of all five original columns and three facts about the
    review text, and writes the result to Parquet. Later steps count,
    profile and deduplicate the Parquet copy in parallel without the
    text itself.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        Raw reviews from :func:`load_raw`.
    path : str
        Output folder for the Parquet copy.

    Returns
    -------
    pyspark.sql.DataFrame
        The staged table read back from ``path`` with columns
        ``row_hash``, ``reviewers``, ``course_id``, ``rating``,
        ``date_reviews``, ``text_null`` (the text is null),
        ``words`` (whitespace-separated words in the text, 0 when it
        is null or blank) and ``na_string`` (the text is one of the
        strings that pandas reads as missing by default).
    """
    fingerprint = F.xxhash64(*[F.col(name) for name in reviews.columns])
    stripped = F.trim(F.col("reviews"))
    # Words in the text; 0 when it is null or blank
    words = F.when(stripped.isNull() | (stripped == ""), 0).otherwise(
        F.size(F.split(stripped, r"\s+"))
    )
    (
        reviews.select(
            fingerprint.alias("row_hash"), "reviewers", "course_id",
            "rating", "date_reviews",
            F.col("reviews").isNull().alias("text_null"),
            words.alias("words"),
            F.col("reviews").isin(*PANDAS_NA_STRINGS).alias("na_string"),
        )
        .write.mode("overwrite").parquet(path)
    )
    return reviews.sparkSession.read.parquet(path)


def duplicate_profile(staged):
    """Count how many times each distinct review row appears.

    Parameters
    ----------
    staged : pyspark.sql.DataFrame
        Output of :func:`stage_raw`.

    Returns
    -------
    pandas.DataFrame
        Columns ``copies`` and ``rows``: the number of distinct rows
        that appear exactly ``copies`` times.
    """
    copies = staged.groupBy("row_hash").count()
    profile = (
        copies.groupBy(F.col("count").alias("copies"))
        .agg(F.count("*").alias("rows"))
        .orderBy("copies")
    )
    return profile.toPandas()


def deduplicate(staged):
    """Drop exact duplicate rows, parse dates and keep model columns.

    Two rows are duplicates when their fingerprints match, which for
    a 64-bit hash of 1.5 million rows means identical rows except
    with a probability below one in ten million.

    Parameters
    ----------
    staged : pyspark.sql.DataFrame
        Output of :func:`stage_raw`.

    Returns
    -------
    pyspark.sql.DataFrame
        Columns ``reviewers``, ``course_id``, ``rating`` and ``date``
        with one row per distinct original review.
    """
    return (
        staged.dropDuplicates(["row_hash"])
        .withColumn("date", F.to_date("date_reviews", DATE_FORMAT))
        .select("reviewers", "course_id", "rating", "date")
    )


def name_profile(reviews):
    """Summarize each reviewer name.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        Deduplicated reviews.

    Returns
    -------
    pyspark.sql.DataFrame
        One row per name with ``n_courses`` (distinct courses),
        ``n_reviews`` (rows) and ``repeat``, which is true when the
        name reviewed at least one course more than once.
    """
    return (
        reviews.groupBy("reviewers")
        .agg(
            F.countDistinct("course_id").alias("n_courses"),
            F.count("*").alias("n_reviews"),
        )
        .withColumn("repeat", F.col("n_reviews") > F.col("n_courses"))
    )


def flag_shared_names(names, cut):
    """Flag names that most likely merge several learners.

    A name is flagged when it reviewed one course more than once
    (one learner cannot do this, so the name belongs to at least two
    people) or when its course count lies above the ``cut``
    percentile of all names.

    Parameters
    ----------
    names : pyspark.sql.DataFrame
        Output of :func:`name_profile`.
    cut : float
        Percentile in (0, 1), for example 0.99.

    Returns
    -------
    tuple
        ``(flagged, cap)``: a one-column DataFrame of flagged names
        and the course-count cap. The quantile is exact
        (relative error 0).
    """
    cap = names.approxQuantile("n_courses", [cut], 0.0)[0]
    flagged = names.filter(
        F.col("repeat") | (F.col("n_courses") > cap)
    ).select("reviewers")
    return flagged, cap


def select_learners(reviews, flagged, min_courses):
    """Remove flagged names and keep learners with enough courses.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        Deduplicated reviews.
    flagged : pyspark.sql.DataFrame
        Names to remove; small enough to broadcast to every task.
    min_courses : int
        Fewest courses a learner must have reviewed.

    Returns
    -------
    pyspark.sql.DataFrame
        Reviews of the retained learners, one row per learner-course.
    """
    kept = reviews.join(F.broadcast(flagged), "reviewers", "left_anti")
    window = Window.partitionBy("reviewers")
    return (
        kept.withColumn("n_courses", F.count("*").over(window))
        .filter(F.col("n_courses") >= min_courses)
        .drop("n_courses")
    )


def _tie_key(seed):
    """Deterministic pseudo-random key for breaking same-day ties.

    ``F.rand`` is documented as non-deterministic in general, so the
    order of tied rows could change with partitioning. A seeded hash
    of the learner-course pair gives the same order on every run.
    """
    return F.xxhash64(*KEY, F.lit(seed))


def split_latest(reviews, seed):
    """Hold out each learner's most recent review.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        One row per learner-course with a ``date`` column.
    seed : int
        Seed for the tie-breaking hash.

    Returns
    -------
    tuple of pyspark.sql.DataFrame
        ``(train, test)``. ``test`` has exactly one row per learner;
        ``train`` holds the remaining rows.
    """
    window = Window.partitionBy("reviewers").orderBy(
        F.desc("date"), _tie_key(seed)
    )
    ranked = reviews.withColumn("recency", F.row_number().over(window))
    test = ranked.filter("recency = 1").drop("recency")
    train = ranked.filter("recency > 1").drop("recency")
    return train, test


def tuning_flag(seed, share):
    """Column that is true for the learners reserved for tuning.

    A seeded hash of the name, reduced modulo 10,000, places each
    learner in the tuning group with probability ``share``. The
    assignment depends only on the name, so it is identical in every
    split and every rerun.
    """
    bucket = F.pmod(F.xxhash64("reviewers", F.lit(seed)), F.lit(10000))
    return bucket < F.lit(int(round(share * 10000)))


def first_review_per_course(reviews, seed):
    """Keep each name's earliest review of every course.

    A repeated review of a course cannot be a new course to recommend,
    so the target of the split is the latest *new* course.
    """
    window = Window.partitionBy(*KEY).orderBy(F.asc("date"), _tie_key(seed))
    return (
        reviews.withColumn("visit", F.row_number().over(window))
        .filter("visit = 1").drop("visit")
    )


def filter_and_split(reviews, cut, min_courses, seed):
    """Identity filter that never sees the held-out course, then split.

    The target of each name is fixed first, as its latest new course.
    Names are then profiled on every review except those of the target
    course, so whether a name is kept cannot depend on its held-out
    review. Kept names with enough courses are split leave-latest-out,
    which returns the same targets.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        Deduplicated reviews.
    cut : float
        Percentile for the course-count cap.
    min_courses : int
        Fewest distinct courses a learner must have.
    seed : int
        Seed of the same-day tie-breaking hash.

    Returns
    -------
    dict
        ``flagged`` (DataFrame of names), ``cap``, ``learners``,
        ``train`` and ``test``.
    """
    collapsed = first_review_per_course(reviews, seed)
    # Only names that could become learners have a review held out.
    # A single-course name keeps its one review, so it still counts
    # towards the percentile, as in the profile of the whole log.
    window = Window.partitionBy("reviewers")
    multi = (
        collapsed.withColumn("n_courses", F.count("*").over(window))
        .filter(F.col("n_courses") >= min_courses)
        .drop("n_courses")
    )
    _, targets = split_latest(multi, seed)
    history = reviews.join(targets.select(*KEY), KEY, "left_anti")
    flagged, cap = flag_shared_names(name_profile(history), cut)
    learners = select_learners(collapsed, flagged, min_courses)
    train, test = split_latest(learners, seed)
    return {"flagged": flagged, "cap": cap, "learners": learners,
            "train": train, "test": test}


def split_global_time(reviews, cutoff, seed):
    """Split on one calendar date shared by all learners.

    Training data are all reviews on or before ``cutoff``. The target
    for each learner active on both sides of the cutoff is the first
    course reviewed after it. No training row is later than any
    target, which removes cross-learner leakage from the future.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        One row per learner-course with a ``date`` column.
    cutoff : str
        ISO date, for example ``"2020-06-30"``.
    seed : int
        Seed for the tie-breaking hash.

    Returns
    -------
    tuple of pyspark.sql.DataFrame
        ``(train, test)``.
    """
    limit = F.to_date(F.lit(cutoff))
    train = reviews.filter(F.col("date") <= limit)
    after = reviews.filter(F.col("date") > limit).join(
        train.select("reviewers").distinct(), "reviewers"
    )
    window = Window.partitionBy("reviewers").orderBy("date", _tie_key(seed))
    test = (
        after.withColumn("order", F.row_number().over(window))
        .filter("order = 1")
        .drop("order")
    )
    return train, test


def filter_and_split_time(reviews, cutoff, cut, min_courses, seed):
    """Identity filter and global time split that see no later review.

    Names are profiled and flagged on the reviews up to ``cutoff``
    only, so neither the filter nor the choice of learners depends on
    anything written after it. The target of each kept name with a
    course before the cutoff is its first new course after it. Training
    holds the reviews up to the cutoff of kept names that have
    ``min_courses`` courses by then or are evaluated; an evaluated
    learner's own history is known when the prediction is made.

    Parameters
    ----------
    reviews : pyspark.sql.DataFrame
        Deduplicated reviews.
    cutoff : str
        ISO date, for example ``"2020-06-30"``.
    cut : float
        Percentile for the course-count cap.
    min_courses : int
        Fewest courses up to the cutoff for a name that is not
        evaluated to enter training.
    seed : int
        Seed of the same-day tie-breaking hash.

    Returns
    -------
    dict
        ``flagged``, ``cap``, ``train`` and ``test``.
    """
    limit = F.to_date(F.lit(cutoff))
    before = reviews.filter(F.col("date") <= limit)
    flagged, cap = flag_shared_names(name_profile(before), cut)
    collapsed = first_review_per_course(reviews, seed).join(
        F.broadcast(flagged), "reviewers", "left_anti")
    history = collapsed.filter(F.col("date") <= limit)
    later = collapsed.filter(F.col("date") > limit).join(
        history.select("reviewers").distinct(), "reviewers", "left_semi")
    window = Window.partitionBy("reviewers").orderBy("date", _tie_key(seed))
    test = (
        later.withColumn("order", F.row_number().over(window))
        .filter("order = 1")
        .drop("order")
    )
    counted = history.withColumn(
        "n_courses", F.count("*").over(Window.partitionBy("reviewers")))
    evaluated = test.select("reviewers").distinct()
    train = (
        counted.filter(F.col("n_courses") >= min_courses)
        .unionByName(
            counted.filter(F.col("n_courses") < min_courses)
            .join(evaluated, "reviewers", "left_semi"))
        .drop("n_courses")
    )
    return {"flagged": flagged, "cap": cap, "train": train, "test": test}
