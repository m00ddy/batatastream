"""Summary table the dashboard reads, built from the curated zone.

One small table, ``label_source_counts`` (source, label, is_attack, n), is enough for the
three dashboard views that work before streaming exists: malicious share, attack types,
and label x source. Until B's model predictions exist, these counts describe the dataset
labels, not predictions.

Output for now: Parquet under ``$BATATA_DATA_DIR/serving/``. Loading it into Postgres for
Grafana (``serving/sql/tables.sql``) comes once the Postgres service and driver are agreed.

Usage::

    python -m serving.aggregates
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from common.paths import data_dir, zone_path

TABLE = "label_source_counts"


def label_source_counts(curated: DataFrame) -> DataFrame:
    """Count rows per (source, label, is_attack). ``label`` stays null where the source has none."""
    return curated.groupBy("source", "label", "is_attack").agg(F.count("*").alias("n"))


def output_path() -> Path:
    """Where the summary table is written."""
    return data_dir() / "serving" / TABLE


def main() -> None:
    """Read the curated zone and write the summary table as Parquet."""
    spark = SparkSession.builder.appName("batatastream-aggregates").getOrCreate()
    curated = spark.read.parquet(str(zone_path("curated")))
    label_source_counts(curated).write.mode("overwrite").parquet(str(output_path()))
    spark.stop()


if __name__ == "__main__":
    main()
