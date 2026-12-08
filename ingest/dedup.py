"""Remove exact and near-duplicate prompts: clean/ -> curated/.

Runs across all sources together, so copies of a prompt in two datasets are caught.

1. **Exact**: rows whose text matches after lower-casing and collapsing all whitespace
   keep one row (``text_key`` = sha256 of that form).
2. **Near**: MinHash LSH on word 2-shingles finds pairs with Jaccard similarity above
   ``1 - threshold`` and drops one row of each pair.

Which row survives (``_rank``, lower wins): eval_only rows first, so a held-out benchmark
prompt is never removed in favour of a training copy (that would leak test data into
training); then sources in ``Source`` order; then ``id``.

Near-duplicate pairs with different labels are kept both, unless one side is eval_only:
WildJailbreak builds benign and harmful prompts from the same templates, and dropping
one side would remove exactly the contrast the model must learn.

Usage::

    python -m ingest.dedup [--threshold 0.3] [--hash-tables 5]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.feature import HashingTF, MinHashLSH, NGram, RegexTokenizer
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from common.labels import Source
from common.paths import zone_path
from common.schema import PROMPT_COLUMNS

log = logging.getLogger(__name__)


def add_rank(df: DataFrame) -> DataFrame:
    """Add ``text_norm``, ``text_key`` and ``_rank`` (lower rank survives a duplicate)."""
    order = F.create_map(*[F.lit(x) for i, s in enumerate(Source) for x in (s.value, i)])
    norm = F.lower(F.regexp_replace("text", r"\s+", " "))
    return (
        df.withColumn("text_norm", norm)
        .withColumn("text_key", F.sha2("text_norm", 256))
        .withColumn(
            "_rank", F.when(F.col("eval_only"), 0).otherwise(1) * 100 + order[F.col("source")]
        )
    )


def exact_dedup(df: DataFrame) -> DataFrame:
    """Keep the best-ranked row per ``text_key``. Logs how many groups had label conflicts."""
    conflicts = (
        df.groupBy("text_key")
        .agg(F.countDistinct(F.coalesce("label", F.lit("<null>"))).alias("n"))
        .where("n > 1")
        .count()
    )
    if conflicts:
        log.warning("exact dedup: %d texts carry more than one label", conflicts)
    w = Window.partitionBy("text_key").orderBy("_rank", "id")
    return df.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")


def near_dup_ids(df: DataFrame, threshold: float, hash_tables: int, seed: int = 42) -> DataFrame:
    """Return a one-column DataFrame (``id``) of rows to drop as near-duplicates."""
    tokens = RegexTokenizer(inputCol="text_norm", outputCol="tokens", pattern=r"\W+")
    docs = tokens.transform(df).where(F.size("tokens") >= 2)  # empty vectors break MinHash
    model = Pipeline(
        stages=[
            NGram(n=2, inputCol="tokens", outputCol="shingles"),
            HashingTF(inputCol="shingles", outputCol="features", numFeatures=1 << 18, binary=True),
            MinHashLSH(
                inputCol="features", outputCol="hashes", numHashTables=hash_tables, seed=seed
            ),
        ]
    ).fit(docs)
    feat = model.transform(docs).select("id", "label", "eval_only", "_rank", "features", "hashes")
    pairs = model.stages[-1].approxSimilarityJoin(feat, feat, threshold, distCol="dist")
    a, b = F.col("datasetA"), F.col("datasetB")
    a_wins = (a["_rank"] < b["_rank"]) | ((a["_rank"] == b["_rank"]) & (a["id"] < b["id"]))
    same_label = a["label"].eqNullSafe(b["label"])
    return (
        pairs.where(a_wins & (same_label | (a["eval_only"] != b["eval_only"])))
        .select(b["id"].alias("id"))
        .distinct()
    )


def dedup(df: DataFrame, threshold: float = 0.3, hash_tables: int = 5) -> DataFrame:
    """Exact then near-duplicate removal; returns PROMPT_SCHEMA columns."""
    exact = exact_dedup(add_rank(df)).cache()
    drop = near_dup_ids(exact, threshold, hash_tables)
    return exact.join(drop, "id", "left_anti").select(*PROMPT_COLUMNS)


def run(spark: SparkSession, clean: Path, curated: Path, threshold: float, tables: int) -> None:
    """Read clean/, deduplicate, write curated/ partitioned by source (full overwrite)."""
    df = spark.read.parquet(str(clean)).select(*PROMPT_COLUMNS)
    out = dedup(df, threshold, tables)
    out.write.mode("overwrite").partitionBy("source").parquet(str(curated))
    log.info("dedup: %d rows in clean/, %d in curated/", df.count(), out.count())


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Deduplicate clean/ into curated/.")
    parser.add_argument("--threshold", type=float, default=0.3, help="max Jaccard distance")
    parser.add_argument("--hash-tables", type=int, default=5)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    spark = SparkSession.builder.appName("ingest-dedup").getOrCreate()
    try:
        run(spark, zone_path("clean"), zone_path("curated"), args.threshold, args.hash_tables)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
