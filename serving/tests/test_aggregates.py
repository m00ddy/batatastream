"""Tests for serving.aggregates on tiny hand-made curated rows (local Spark)."""

from datetime import datetime
from pathlib import Path

import pytest

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")
    builder = pyspark.sql.SparkSession.builder.master("local[1]").appName("t")
    session = builder.config("spark.sql.shuffle.partitions", 2).getOrCreate()
    yield session
    session.stop()


def _curated(spark, rows):
    """rows: (source, label, is_attack), padded out to the full PROMPT_SCHEMA."""
    from common.schema import PROMPT_SCHEMA

    ts = datetime(2026, 12, 8)
    full = [
        (f"id{i}", "text", lbl, atk, False, src == "qualifire", src, "x", None, None, ts)
        for i, (src, lbl, atk) in enumerate(rows)
    ]
    return spark.createDataFrame(full, PROMPT_SCHEMA)


def test_label_source_counts(spark):
    from serving.aggregates import label_source_counts

    curated = _curated(
        spark,
        [
            ("wildjailbreak", "jailbreak", True),
            ("wildjailbreak", "jailbreak", True),
            ("wildjailbreak", "benign", False),
            ("jayavibhav", "prompt_injection", True),
            ("qualifire", None, True),
        ],
    )
    got = {(r.source, r.label, r.is_attack): r.n for r in label_source_counts(curated).collect()}
    assert got == {
        ("wildjailbreak", "jailbreak", True): 2,
        ("wildjailbreak", "benign", False): 1,
        ("jayavibhav", "prompt_injection", True): 1,
        ("qualifire", None, True): 1,
    }


def test_columns_match_sql_table(spark):
    from serving.aggregates import TABLE, label_source_counts

    sql = (Path(__file__).parents[1] / "sql" / "tables.sql").read_text()
    assert f"CREATE TABLE IF NOT EXISTS {TABLE}" in sql
    for column in label_source_counts(_curated(spark, [("jbb", "benign", False)])).columns:
        assert f"    {column} " in sql
