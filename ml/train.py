"""Train a baseline model: TF-IDF features and logistic regression on the curated zone.

Two targets are supported:

* ``is_attack``: attack or benign (binary);
* ``label``: jailbreak, prompt_injection, direct_harmful or benign (4 classes). Rows without a
  label (the Qualifire attacks) are left out of this target.

Rows that a model must never see (``eval_only`` rows and JBB-Behaviors) and the validation
slice are excluded, see ``ml.data``. Classes are weighted by the inverse of their frequency.

The saved folder is a Spark ``PipelineModel`` plus a ``meta.json`` with the target and class
labels. Spark ML can load it again for batch scoring and for the streaming job.

Usage::

    python -m ml.train --target is_attack --model-dir models/baseline_binary
    python -m ml.train --target label --model-dir models/baseline_label
"""

from __future__ import annotations

import argparse
import json
from itertools import chain
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from ml.data import LABELS, load_curated, split_train_validation
from ml.features import DEFAULT_NUM_FEATURES, build_pipeline
from ml.weights import class_weights

BINARY_LABELS = ["benign", "attack"]
TARGET_LABELS = {"is_attack": BINARY_LABELS, "label": LABELS}


def _lookup(key: Column, mapping: dict) -> Column:
    """Look ``key`` up in a small Python dictionary, inside Spark."""
    pairs = chain.from_iterable((F.lit(k), F.lit(v)) for k, v in mapping.items())
    return F.create_map(*pairs)[key]


def add_target(df: DataFrame, target: str) -> DataFrame:
    """Add ``y``: the class index of ``target`` (an index into ``TARGET_LABELS[target]``)."""
    if target == "is_attack":
        return df.withColumn("y", F.col("is_attack").cast("double"))
    if target == "label":
        index = {label: float(i) for i, label in enumerate(LABELS)}
        labelled = df.where(F.col("label").isNotNull())
        return labelled.withColumn("y", _lookup(F.col("label"), index))
    raise ValueError(f"unknown target {target!r}, expected one of {sorted(TARGET_LABELS)}")


def train_model(
    train: DataFrame, target: str, num_features: int = DEFAULT_NUM_FEATURES, min_doc_freq: int = 3
) -> tuple[PipelineModel, dict]:
    """Fit features and a logistic regression; return the model and its ``meta`` dictionary."""
    data = add_target(train, target).cache()
    labels = TARGET_LABELS[target]
    counts = {row["y"]: row["count"] for row in data.groupBy("y").count().collect()}
    weights = class_weights(counts)
    data = data.withColumn("w", _lookup(F.col("y"), weights))
    classifier = LogisticRegression(
        featuresCol="features",
        labelCol="y",
        weightCol="w",
        regParam=1e-5,
        maxIter=50,
    )
    pipeline = build_pipeline(classifier, num_features=num_features, min_doc_freq=min_doc_freq)
    model = pipeline.fit(data)
    meta = {
        "target": target,
        "labels": labels,
        "num_features": num_features,
        "train_rows_per_class": {labels[int(i)]: n for i, n in sorted(counts.items())},
    }
    return model, meta


def save_model(model: PipelineModel, meta: dict, model_dir: str | Path) -> None:
    """Write the ``PipelineModel`` and ``meta.json`` into ``model_dir``."""
    model.write().overwrite().save(str(model_dir))
    (Path(model_dir) / "meta.json").write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train a baseline model on the curated zone.")
    parser.add_argument("--target", choices=sorted(TARGET_LABELS), default="is_attack")
    parser.add_argument("--model-dir", required=True, help="where to save the model")
    parser.add_argument("--data", help="curated folder (default: the curated zone)")
    parser.add_argument("--validation-percent", type=int, default=10, help="same as ml.evaluate")
    parser.add_argument("--num-features", type=int, default=DEFAULT_NUM_FEATURES)
    parser.add_argument("--sample-frac", type=float, default=1.0, help="train on a sample (0 to 1)")
    args = parser.parse_args(argv)
    if not 0 < args.sample_frac <= 1:
        parser.error("--sample-frac must be in (0, 1]")

    spark = SparkSession.builder.appName("ml-train").getOrCreate()
    try:
        train, _, _ = split_train_validation(
            load_curated(spark, args.data), args.validation_percent
        )
        if args.sample_frac < 1:
            train = train.sample(fraction=args.sample_frac, seed=7)
        model, meta = train_model(train, args.target, args.num_features)
        save_model(model, meta, args.model_dir)
        print(json.dumps(meta, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
