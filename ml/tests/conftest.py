"""Shared fixtures for the ml tests."""

import pytest


@pytest.fixture(scope="module")
def spark():
    """Small local SparkSession; the test is skipped when pyspark is not installed."""
    pyspark = pytest.importorskip("pyspark")
    builder = pyspark.sql.SparkSession.builder.master("local[1]").appName("ml-tests")
    session = builder.config("spark.sql.shuffle.partitions", 2).getOrCreate()
    yield session
    session.stop()
