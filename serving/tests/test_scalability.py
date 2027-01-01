"""Tests for serving.scalability."""

import pytest

from serving.scalability import resize, summarise, summarise_sizes


@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")
    session = pyspark.sql.SparkSession.builder.master("local[1]").appName("t").getOrCreate()
    yield session
    session.stop()


def test_summarise_speedup_and_efficiency():
    rows = summarise({4: [3.0, 2.0, 2.5], 1: [8.0, 7.5, 9.0]})
    assert [r["cores"] for r in rows] == [1, 4]
    assert rows[0]["speedup"] == 1.0 and rows[0]["efficiency"] == 1.0
    assert rows[1]["median_s"] == 2.5
    assert rows[1]["speedup"] == 3.2
    assert rows[1]["efficiency"] == 0.8


def test_summarise_sizes_throughput():
    rows = summarise_sizes({5: 500, 1: 100}, {5: [10.0, 9.0, 11.0], 1: [2.0]})
    assert [r["size"] for r in rows] == [1, 5]
    assert [r["rows_per_s"] for r in rows] == [50, 50]


@pytest.mark.spark
def test_resize_samples_and_copies(spark):
    df = spark.range(1000)
    assert 0 < resize(df, 0.5).count() < 1000
    assert resize(df, 1).count() == 1000
    copies = resize(df, 5)
    assert copies.columns == ["id"]
    assert copies.count() == 5000 and copies.distinct().count() == 1000
