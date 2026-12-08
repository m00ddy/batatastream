"""Summary table for the dashboard, built from the curated zone."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from common.paths import data_dir, zone_path

TABLE = "label_source_counts"


def label_source_counts(curated: DataFrame) -> DataFrame:
    """Count rows per source, label and is_attack."""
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
