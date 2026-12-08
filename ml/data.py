"""Read the curated zone and decide which rows may be used for training.

The curated zone is written by ``ingest/`` (see ``common/schema.py``). This module only
reads it; it never changes the data contract.

Rows split into three groups:

* **train**: everything that is not held out, minus a small validation slice;
* **validation**: a deterministic hash slice of the training rows (in-distribution check);
* **hold-out**: rows a model must never see: ``eval_only`` rows (the Qualifire benchmark)
  and the JBB-Behaviors rows, which the team plan reserves as a test set even though the
  shared schema does not flag them.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from common.labels import Label, Source
from common.paths import zone_path

# Sources that are never trained on, on top of the rows flagged ``eval_only``.
HELD_OUT_SOURCES: tuple[str, ...] = (Source.JBB.value,)

LABELS: list[str] = [label.value for label in Label]


def load_curated(spark: SparkSession, path: str | Path | None = None) -> DataFrame:
    """Read the curated Parquet zone (``source`` is a partition column)."""
    return spark.read.parquet(str(path or zone_path("curated")))


def is_held_out() -> Column:
    """True for rows a model must never train on."""
    return F.col("eval_only") | F.col("source").isin(*HELD_OUT_SOURCES)


def hash_bucket(num_buckets: int = 100) -> Column:
    """Stable bucket in ``[0, num_buckets)`` derived from the row id (same on every run)."""
    return F.pmod(F.hash("id"), F.lit(num_buckets))


def split_train_validation(
    df: DataFrame, validation_percent: int = 10
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Split into ``(train, validation, hold_out)``.

    Args:
        df: curated rows.
        validation_percent: share of the non-held-out rows kept for validation (0 to 50).

    The split depends only on ``id``, so it is reproducible and needs no seed.
    """
    if not 0 <= validation_percent <= 50:
        raise ValueError("validation_percent must be between 0 and 50")
    hold_out = df.where(is_held_out())
    usable = df.where(~is_held_out())
    in_validation = hash_bucket() < validation_percent
    return usable.where(~in_validation), usable.where(in_validation), hold_out
