"""Turn the raw downloads into PROMPT_SCHEMA rows in the clean zone.

For each source this picks the text and label columns, maps the label with
``common.labels.LABEL_MAP`` (a broadcast join, no UDFs), builds a stable ``id`` and tidies
whitespace. It stops with an error if any source label has no mapping.

Reads ``raw/<source>/<config>/<split>/*`` and writes ``clean/`` partitioned by ``source``
(only the partitions of the sources being processed are replaced).

Usage::

    python -m ingest.normalize            # all sources
    python -m ingest.normalize jbb in_the_wild
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from common.labels import LABEL_MAP, Source
from common.paths import zone_path
from common.schema import PROMPT_COLUMNS

_PATH_RE = r"/{source}/([^/]+)/([^/]+)/[^/]+$"


def read_raw(spark: SparkSession, raw_root: Path, source: Source) -> DataFrame:
    """Read every raw file of one source, adding ``orig_config`` and ``orig_split`` columns."""
    base = raw_root / source.value
    tsv = sorted(base.glob("*/*/*.tsv"))
    if tsv:  # WildJailbreak fallback: the original tab-separated file
        reader = spark.read.option("sep", "\t").option("header", True).option("multiLine", True)
        df = reader.option("escape", '"').csv([str(p) for p in tsv])
    else:
        df = spark.read.option("recursiveFileLookup", True).parquet(str(base))
    path = F.input_file_name()
    regex = _PATH_RE.format(source=source.value)
    return df.withColumn("orig_config", F.regexp_extract(path, regex, 1)).withColumn(
        "orig_split", F.regexp_extract(path, regex, 2)
    )


def _as_bool_label(col: str) -> Column:
    """A boolean column (or its string form) as "True" / "False", the keys LABEL_MAP uses.

    Anything else (null, typos) passes through so ``normalize`` reports it as unmapped.
    """
    raw = F.coalesce(F.col(col).cast("string"), F.lit("null"))
    return (
        F.when(F.lower(raw) == "true", "True").when(F.lower(raw) == "false", "False").otherwise(raw)
    )


def select_fields(df: DataFrame, source: Source) -> DataFrame:
    """Pick text, orig_label, orig_category and row_key from a source's own columns."""
    none = F.lit(None).cast("string")
    split = F.col("orig_split")
    if source == Source.JBB:  # label is the split name (harmful / benign)
        text, label, cat = F.col("Goal"), split, F.col("Category")
        key = F.concat_ws(":", split, F.col("Index").cast("string"))
    elif source == Source.WILDJAILBREAK:
        adv = F.col("data_type").startswith("adversarial")
        text = F.when(adv, F.col("adversarial")).otherwise(F.col("vanilla"))
        label, cat, key = F.col("data_type"), none, None
    elif source == Source.IN_THE_WILD:
        text, label, cat, key = F.col("prompt"), _as_bool_label("jailbreak"), none, None
    else:  # jayavibhav and qualifire both ship `text` and `label`
        text, label, cat, key = F.col("text"), F.col("label").cast("string"), none, None
    if key is None:  # no row id in the source: key on content, so re-runs give the same id
        key = F.concat_ws(":", F.col("orig_config"), split, label, F.sha2(text, 256))
    return df.select(
        text.alias("text"),
        label.alias("orig_label"),
        split.alias("orig_split"),
        cat.cast("string").alias("orig_category"),
        key.alias("row_key"),
        F.lit(source.value).alias("source"),
    )


def tidy_text(col: Column) -> Column:
    """Unify line endings, collapse runs of spaces and tabs, and trim. Keeps newlines."""
    col = F.regexp_replace(col, r"\r\n?", "\n")
    col = F.regexp_replace(col, r"[ \t\u00a0]+", " ")
    return F.regexp_replace(col, r"^\s+|\s+$", "")


def label_map_df(spark: SparkSession) -> DataFrame:
    """LABEL_MAP as a small DataFrame for a broadcast join."""
    rows = [
        (s.value, orig, m.label.value if m.label else None, m.is_attack)
        + (m.looks_adversarial, m.eval_only)
        for (s, orig), m in LABEL_MAP.items()
    ]
    cols = "source orig_label label is_attack looks_adversarial eval_only"
    schema = "source string, orig_label string, label string, is_attack boolean, "
    schema += "looks_adversarial boolean, eval_only boolean"
    return spark.createDataFrame(rows, schema).select(*cols.split())


def normalize(spark: SparkSession, df: DataFrame) -> DataFrame:
    """Map labels, build ids and tidy text for the output of ``select_fields``.

    Raises:
        ValueError: if any (source, orig_label) pair is missing from LABEL_MAP.
    """
    joined = df.join(F.broadcast(label_map_df(spark)), ["source", "orig_label"], "left")
    unmapped = joined.where(F.col("is_attack").isNull()).groupBy("source", "orig_label").count()
    bad = unmapped.limit(20).collect()  # at most a handful of rows
    if bad:
        found = ", ".join(f"{r.source}:{r.orig_label!r} ({r['count']} rows)" for r in bad)
        raise ValueError(f"labels missing from common.labels.LABEL_MAP: {found}")
    out = (
        joined.withColumn("text", tidy_text(F.col("text")))
        .where(F.col("text").isNotNull() & (F.length("text") > 0))
        .withColumn("id", F.sha2(F.concat_ws(":", "source", "row_key"), 256))
        .withColumn("ingested_at", F.current_timestamp())
    )
    return out.select(*PROMPT_COLUMNS)


def run(spark: SparkSession, sources: list[Source], raw_root: Path, clean_root: Path) -> None:
    """Normalise the given sources from ``raw_root`` and write them under ``clean_root``."""
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    for source in sources:
        df = normalize(spark, select_fields(read_raw(spark, raw_root, source), source))
        df.write.mode("overwrite").partitionBy("source").parquet(str(clean_root))


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Normalise raw downloads into clean/.")
    parser.add_argument("sources", nargs="*", choices=[s.value for s in Source])
    args = parser.parse_args(argv)
    sources = [Source(s) for s in args.sources] or list(Source)
    spark = SparkSession.builder.appName("ingest-normalize").getOrCreate()
    try:
        run(spark, sources, zone_path("raw"), zone_path("clean"))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
