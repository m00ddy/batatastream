"""Load the attack clusters found by ml/ into Postgres."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession

from serving.load import JDBC_PACKAGE, write_table

TABLE = "clusters"
SCHEMA = (
    "cluster int, size bigint, top_terms string, main_label string, "
    "main_label_share double, real_user_heavy boolean"
)


def cluster_rows(summary: dict) -> list[tuple]:
    """One row per cluster, with its most common label."""
    rows = []
    for c in summary["clusters"]:
        label, share = max(c["label_share"].items(), key=lambda item: item[1])
        terms = ", ".join(c["top_terms"])
        rows.append((c["cluster"], c["size"], terms, label, share, c["real_user_heavy"]))
    return rows


def main(argv: list[str] | None = None) -> None:
    """Copy a clusters.json file into Postgres."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="clusters.json written by ml.cluster")
    args = parser.parse_args(argv)
    rows = cluster_rows(json.loads(Path(args.path).read_text()))
    spark = (
        SparkSession.builder.appName("batatastream-clusters")
        .config("spark.jars.packages", JDBC_PACKAGE)
        .getOrCreate()
    )
    write_table(spark.createDataFrame(rows, SCHEMA), TABLE)
    spark.stop()


if __name__ == "__main__":
    main()
