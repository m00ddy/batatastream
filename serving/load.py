"""Load the serving summary table from Parquet into Postgres."""

from __future__ import annotations

import os

from pyspark.sql import DataFrame, SparkSession

from serving.aggregates import TABLE, output_path

JDBC_PACKAGE = "org.postgresql:postgresql:42.7.4"


def jdbc_options() -> dict[str, str]:
    """Postgres connection settings from the environment."""
    return {
        "url": os.environ.get("POSTGRES_URL") or "jdbc:postgresql://localhost:5432/batatastream",
        "user": os.environ.get("POSTGRES_USER") or "batata",
        "password": os.environ["POSTGRES_PASSWORD"],
        "driver": "org.postgresql.Driver",
    }


def write_table(df: DataFrame, table: str) -> None:
    """Replace the rows of an existing Postgres table, keeping its definition."""
    df.write.format("jdbc").options(**jdbc_options(), dbtable=table, truncate="true").mode(
        "overwrite"
    ).save()


def main() -> None:
    """Copy the summary table into Postgres."""
    spark = (
        SparkSession.builder.appName("batatastream-load")
        .config("spark.jars.packages", JDBC_PACKAGE)
        .getOrCreate()
    )
    write_table(spark.read.parquet(str(output_path())), TABLE)
    spark.stop()


if __name__ == "__main__":
    main()
