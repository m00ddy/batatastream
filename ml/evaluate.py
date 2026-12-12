"""Evaluate a saved model: metrics per label and per source, plus attack vs benign.

The report is computed on two groups of curated rows that a model never trains on:

* ``validation``: the hash slice that ``ml.data.split_train_validation`` keeps out of training;
* ``hold_out``: the rows reserved for testing (the Qualifire benchmark and JBB-Behaviors).

Every table is broken down by ``source``, because a high overall score can hide a model that
only learned the style of one dataset. The "attack_vs_benign" tables work for any model and
include rows without a mapped label (Qualifire attacks), using ``is_attack``.

Usage::

    python -m ml.evaluate --model models/baseline
    python -m ml.evaluate --model models/baseline --json report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ml import metrics
from ml.data import load_curated, split_train_validation

ATTACK = "attack"
BENIGN = "benign"
BINARY_LABELS = [BENIGN, ATTACK]


def read_meta(model_dir: str | Path) -> dict:
    """Read ``meta.json`` written next to a model: its ``target`` and class ``labels``."""
    return json.loads((Path(model_dir) / "meta.json").read_text())


def add_names(scored: DataFrame, meta: dict) -> DataFrame:
    """Add readable ``true_name``, ``pred_name``, ``true_bin`` and ``pred_bin`` columns.

    ``prediction`` is the class index of the model (an index into ``meta["labels"]``).
    """
    names = F.array(*[F.lit(label) for label in meta["labels"]])
    pred_name = F.element_at(names, F.col("prediction").cast("int") + 1)
    true_bin = F.when(F.col("is_attack"), ATTACK).otherwise(BENIGN)
    scored = scored.withColumn("pred_name", pred_name).withColumn("true_bin", true_bin)
    if meta["target"] == "label":
        pred_bin = F.when(F.col("pred_name") != BENIGN, ATTACK).otherwise(BENIGN)
        return scored.withColumn("true_name", F.col("label")).withColumn("pred_bin", pred_bin)
    return scored.withColumn("true_name", F.col("true_bin")).withColumn(
        "pred_bin", F.col("pred_name")
    )


def confusion_by_source(scored: DataFrame, true_col: str, pred_col: str) -> dict[str, dict]:
    """``source -> {(true, predicted): rows}``; rows without a true label are skipped.

    The grouped result has at most sources x labels x labels rows, so collecting it is cheap.
    """
    grouped = scored.where(F.col(true_col).isNotNull()).groupBy("source", true_col, pred_col)
    by_source: dict[str, dict] = {}
    for row in grouped.count().collect():
        by_source.setdefault(row["source"], {})[(row[true_col], row[pred_col])] = row["count"]
    return by_source


def reports(by_source: dict[str, dict], labels: list[str]) -> dict[str, dict]:
    """An ``overall`` report followed by one report per source."""
    out = {"overall": metrics.report(metrics.merge(by_source), labels)}
    out.update({source: metrics.report(c, labels) for source, c in sorted(by_source.items())})
    return out


def evaluate(model, df: DataFrame, meta: dict) -> dict[str, dict]:
    """Score ``df`` with ``model`` and build the reports.

    Returns ``{"attack_vs_benign": {...}}`` and, for a 4-class model, also ``{"label": {...}}``.
    """
    scored = add_names(model.transform(df), meta)
    result = {
        "attack_vs_benign": reports(
            confusion_by_source(scored, "true_bin", "pred_bin"), BINARY_LABELS
        )
    }
    if meta["target"] == "label":
        by_source = confusion_by_source(scored, "true_name", "pred_name")
        result["label"] = reports(by_source, meta["labels"])
    return result


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Evaluate a saved model on curated data.")
    parser.add_argument("--model", required=True, help="model folder written by ml.train")
    parser.add_argument("--data", help="curated folder (default: the curated zone)")
    parser.add_argument("--validation-percent", type=int, default=10, help="same as ml.train")
    parser.add_argument("--json", help="also write the reports to this file")
    args = parser.parse_args(argv)

    spark = SparkSession.builder.appName("ml-evaluate").getOrCreate()
    try:
        meta = read_meta(args.model)
        model = PipelineModel.load(args.model)
        _, validation, hold_out = split_train_validation(
            load_curated(spark, args.data), args.validation_percent
        )
        results = {
            "validation": evaluate(model, validation, meta),
            "hold_out": evaluate(model, hold_out, meta),
        }
    finally:
        spark.stop()

    for group, result in results.items():
        for kind, reps in result.items():
            if reps["overall"]["rows"]:
                print(metrics.markdown(f"{group}: {kind}", reps))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
