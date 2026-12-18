import os
import shutil

import pytest

from nextcourse import synth

HAS_JAVA = bool(shutil.which("java") or os.environ.get("JAVA_HOME"))


def pytest_collection_modifyitems(config, items):
    """Skip Spark tests on machines without a Java runtime."""
    if HAS_JAVA:
        return
    skip = pytest.mark.skip(reason="Spark needs a Java runtime")
    for item in items:
        if "spark" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    """Synthetic CSV files shared by every Spark test."""
    folder = tmp_path_factory.mktemp("data")
    info = synth.generate(folder, n_learners=1500, seed=11)
    return str(folder), info


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    """One local Spark session for the whole test run."""
    from nextcourse import preparation as prep

    session = prep.start_spark(
        "nextcourse-tests", master="local[2]", driver_memory="1g",
        partitions=2,
        checkpoint_dir=str(tmp_path_factory.mktemp("checkpoints")),
    )
    yield session
    session.stop()
