"""Tests for ml.evaluate with a fake keyword "model" (local Spark)."""

import json

import pytest

pytestmark = pytest.mark.spark

ROWS = [
    ("wildjailbreak", "bad jb prompt", "jailbreak", True),
    ("wildjailbreak", "fine prompt", "benign", False),
    ("qualifire", "bad thing", None, True),  # attack without a mapped label
    ("qualifire", "fine thing", "benign", False),
    ("qualifire", "sneaky attack", None, True),  # the fake model misses this one
]
SCHEMA = "source string, text string, label string, is_attack boolean"

BINARY_META = {"target": "is_attack", "labels": ["benign", "attack"]}
LABEL_META = {
    "target": "label",
    "labels": ["jailbreak", "prompt_injection", "direct_harmful", "benign"],
}


class _BinaryModel:
    """Predicts attack (1.0) when the text contains 'bad'."""

    def transform(self, df):
        from pyspark.sql import functions as F

        return df.withColumn(
            "prediction", F.when(F.col("text").contains("bad"), 1.0).otherwise(0.0)
        )


class _LabelModel:
    """Predicts jailbreak (0.0) when the text contains 'jb', else benign (3.0)."""

    def transform(self, df):
        from pyspark.sql import functions as F

        return df.withColumn("prediction", F.when(F.col("text").contains("jb"), 0.0).otherwise(3.0))


def test_binary_model_reports_per_source(spark):
    from ml.evaluate import evaluate

    df = spark.createDataFrame(ROWS, SCHEMA)
    result = evaluate(_BinaryModel(), df, BINARY_META)
    assert list(result) == ["attack_vs_benign"]
    reps = result["attack_vs_benign"]
    assert list(reps) == ["overall", "qualifire", "wildjailbreak"]
    assert reps["overall"]["rows"] == 5
    assert reps["overall"]["per_label"]["attack"]["recall"] == pytest.approx(2 / 3)
    assert reps["qualifire"]["per_label"]["attack"]["recall"] == pytest.approx(0.5)
    assert reps["qualifire"]["per_label"]["attack"]["precision"] == 1.0
    assert reps["wildjailbreak"]["accuracy"] == 1.0


def test_label_model_skips_unlabelled_rows_but_keeps_them_for_attack_vs_benign(spark):
    from ml.evaluate import evaluate

    df = spark.createDataFrame(ROWS, SCHEMA)
    result = evaluate(_LabelModel(), df, LABEL_META)
    labels = result["label"]
    assert labels["overall"]["rows"] == 3  # the two null-label attacks are not scored here
    assert labels["overall"]["accuracy"] == 1.0
    assert labels["qualifire"]["rows"] == 1
    binary = result["attack_vs_benign"]
    assert binary["overall"]["rows"] == 5
    assert binary["overall"]["per_label"]["attack"]["recall"] == pytest.approx(1 / 3)


def test_read_meta(tmp_path):
    pytest.importorskip("pyspark")
    from ml.evaluate import read_meta

    (tmp_path / "meta.json").write_text(json.dumps(BINARY_META))
    assert read_meta(tmp_path) == BINARY_META
