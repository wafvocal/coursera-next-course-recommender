"""Supporting code for the Coursera next-course study.

The package is split by stage so the main notebook stays readable:

``config``         run settings and their defaults
``preparation``    Spark loading, cleaning, identity filtering, splits
``mining``         FP-Growth, association rules and PrefixSpan
``recommenders``   popularity, item-based CF, ALS and rule scorers
``baselines``      recency, institution, transition, Markov, kNN,
                   RP3beta and EASE scorers
``evaluation``     ranking metrics, bootstrap intervals, paired tests
``checks``         sanity-check reporting used after each stage
``plots``          figure functions with one shared style
``study``          orchestration reused by the main run and reruns
``timing``         wall-clock time of every notebook cell
``synth``          small synthetic copy of the data for tests
"""

__all__ = [
    "config",
    "preparation",
    "mining",
    "recommenders",
    "baselines",
    "evaluation",
    "checks",
    "plots",
    "study",
    "timing",
    "synth",
]
