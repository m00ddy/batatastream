"""Tests for ml.data on tiny hand-made rows (local Spark)."""

from datetime import datetime

import pytest

pytestmark = pytest.mark.spark


def _df(spark, rows):
    """rows: (id, source, eval_only)."""
    from common.schema import PROMPT_SCHEMA

    ts = datetime(2026, 12, 8)
    full = [
        (i, f"text {i}", "benign", False, False, ev, src, "x", None, None, ts)
        for i, src, ev in rows
    ]
    return spark.createDataFrame(full, PROMPT_SCHEMA)


def _ids(df):
    return sorted(r.id for r in df.select("id").collect())


def test_held_out_rows_never_reach_train_or_validation(spark):
    from ml.data import split_train_validation

    df = _df(
        spark,
        [
            ("a", "wildjailbreak", False),
            ("b", "jbb", False),  # JBB is reserved as a test set
            ("c", "qualifire", True),  # eval_only
            ("d", "in_the_wild", False),
        ],
    )
    train, validation, hold_out = split_train_validation(df, validation_percent=0)
    assert _ids(hold_out) == ["b", "c"]
    assert _ids(train) == ["a", "d"]
    assert _ids(validation) == []


def test_split_is_a_deterministic_partition(spark):
    from ml.data import split_train_validation

    rows = [(f"id{i}", "wildjailbreak", False) for i in range(300)]
    df = _df(spark, rows)
    train, validation, hold_out = split_train_validation(df, validation_percent=20)
    first = (_ids(train), _ids(validation))
    again = split_train_validation(df, validation_percent=20)
    assert first == (_ids(again[0]), _ids(again[1]))
    assert hold_out.count() == 0
    assert set(first[0]).isdisjoint(first[1])
    assert len(first[0]) + len(first[1]) == 300
    assert 20 < len(first[1]) < 100  # about 20% of 300


def test_invalid_validation_percent(spark):
    from ml.data import split_train_validation

    with pytest.raises(ValueError, match="between 0 and 50"):
        split_train_validation(_df(spark, []), validation_percent=80)
