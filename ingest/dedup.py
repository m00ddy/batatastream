"""Remove exact and near-duplicate prompts: clean/ -> curated/.

Runs across all sources together, so copies of a prompt in two datasets are caught.

1. **Exact**: rows whose text matches after lower-casing and collapsing all whitespace
   keep one row (``text_key`` = sha256 of that form).
2. **Near**: MinHash on word 2-shingles with LSH banding (``bands`` x ``rows`` hashes)
   finds pairs with estimated Jaccard similarity of at least ``1 - threshold`` and drops
   one row of each pair.

Which row survives (``_rank``, lower wins): eval_only rows first, so a held-out benchmark
prompt is never removed in favour of a training copy (that would leak test data into
training); then sources in ``Source`` order; then ``id``.

Near-duplicate pairs with different labels are kept both, unless one side is eval_only:
WildJailbreak builds benign and harmful prompts from the same templates, and dropping
one side would remove exactly the contrast the model must learn.

Usage::

    python -m ingest.dedup [--threshold 0.3] [--bands 20] [--rows 6] [--driver-memory 4g]
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from pyspark.ml.feature import NGram, RegexTokenizer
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


_PRIME = 2_038_074_743  # same prime as Spark's MinHashLSH


def minhash_signatures(df: DataFrame, num_hashes: int, seed: int = 42) -> DataFrame:
    """Return ``id``, ``x`` (hashed 2-shingles) and ``sig`` (``num_hashes`` MinHash values).

    Same hash family as Spark's MinHashLSH, h(x) = ((1 + x) * a + b) mod p, written as
    Spark SQL so it needs no vectors, UDFs or pandas. Rows with fewer than two tokens are
    left out (no 2-shingle); exact dedup already covers them.
    """
    rng = random.Random(seed)
    coeffs = ", ".join(
        f"named_struct('a', {rng.randint(1, _PRIME - 1)}L, 'b', {rng.randint(0, _PRIME - 1)}L)"
        for _ in range(num_hashes)
    )
    tokens = RegexTokenizer(inputCol="text_norm", outputCol="tokens", pattern=r"\W+")
    docs = tokens.transform(df).where(F.size("tokens") >= 2)
    shingles = NGram(n=2, inputCol="tokens", outputCol="shingles").transform(docs)
    ints = F.expr(f"array_distinct(transform(shingles, s -> pmod(xxhash64(s), {_PRIME})))")
    sig = F.expr(
        f"transform(array({coeffs}), c -> "
        f"array_min(transform(x, v -> pmod((1 + v) * c.a + c.b, {_PRIME}))))"
    )
    return shingles.select("id", ints.alias("x")).select("id", "x", sig.alias("sig"))


def candidate_pairs(sigs: DataFrame, bands: int, rows: int, max_bucket: int) -> DataFrame:
    """LSH banding: two rows are candidates if all ``rows`` values of any band match.

    Spark's own MinHashLSH join uses one value per table (rows=1), so any two prompts that
    share one common 2-shingle as their minimum land in the same bucket. On 300k prompts
    that makes huge buckets and a join that never finishes. Requiring ``rows`` values to
    match keeps buckets small. Buckets with more than ``max_bucket`` rows (shared
    boilerplate) are skipped; true near-duplicates almost always meet in another band.
    """
    banded = sigs.select(
        "id",
        F.posexplode(
            F.expr(f"transform(sequence(0, {bands - 1}), b -> slice(sig, b * {rows} + 1, {rows}))")
        ).alias("band", "vals"),
    ).withColumn("bucket", F.xxhash64("band", "vals"))
    sizes = banded.groupBy("band", "bucket").count()
    big = sizes.where(F.col("count") > max_bucket).count()
    if big:
        log.warning("near dedup: skipped %d LSH buckets with more than %d rows", big, max_bucket)
    small = sizes.where(F.col("count").between(2, max_bucket)).select("band", "bucket")
    banded = banded.join(small, ["band", "bucket"])
    a = banded.select(F.col("id").alias("id_a"), "band", "bucket")
    b = banded.select(F.col("id").alias("id_b"), "band", "bucket")
    return (
        a.join(b, ["band", "bucket"])
        .where(F.col("id_a") < F.col("id_b"))
        .select("id_a", "id_b")
        .distinct()
    )


def near_dup_ids(
    df: DataFrame,
    threshold: float,
    bands: int = 20,
    rows: int = 6,
    max_bucket: int = 500,
    seed: int = 42,
) -> DataFrame:
    """Return a one-column DataFrame (``id``) of rows to drop as near-duplicates.

    Candidates come from ``candidate_pairs``; a pair counts as a near-duplicate when the
    exact Jaccard similarity of their shingle sets is at least ``1 - threshold``.
    """
    sigs = minhash_signatures(df, bands * rows, seed).cache()
    pairs = candidate_pairs(sigs, bands, rows, max_bucket)
    meta = df.select("id", "label", "eval_only", "_rank")
    full = meta.join(sigs.select("id", "x"), "id")

    def side(x: str) -> DataFrame:
        return full.select(*[F.col(c).alias(f"{c}_{x}") for c in full.columns])

    joined = pairs.join(side("a"), "id_a").join(side("b"), "id_b")
    jaccard = F.size(F.array_intersect("x_a", "x_b")) / F.size(F.array_union("x_a", "x_b"))
    a_first = (F.col("_rank_a") < F.col("_rank_b")) | (
        (F.col("_rank_a") == F.col("_rank_b")) & (F.col("id_a") < F.col("id_b"))
    )
    same_label = F.col("label_a").eqNullSafe(F.col("label_b"))
    keep_pair = same_label | (F.col("eval_only_a") != F.col("eval_only_b"))
    dups = joined.where((jaccard >= 1 - threshold) & keep_pair)
    loser = F.when(a_first, F.col("id_b")).otherwise(F.col("id_a"))
    return dups.select(loser.alias("id")).distinct()


def dedup(df: DataFrame, threshold: float = 0.3, bands: int = 20, rows: int = 6) -> DataFrame:
    """Exact then near-duplicate removal; returns PROMPT_SCHEMA columns."""
    exact = exact_dedup(add_rank(df)).cache()
    drop = near_dup_ids(exact, threshold, bands, rows)
    return exact.join(drop, "id", "left_anti").select(*PROMPT_COLUMNS)


def run(
    spark: SparkSession, clean: Path, curated: Path, threshold: float, bands: int, rows: int
) -> None:
    """Read clean/, deduplicate, write curated/ partitioned by source (full overwrite)."""
    df = spark.read.parquet(str(clean)).select(*PROMPT_COLUMNS)
    out = dedup(df, threshold, bands, rows)
    out.write.mode("overwrite").partitionBy("source").parquet(str(curated))
    log.info("dedup: %d rows in clean/, %d in curated/", df.count(), out.count())


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Deduplicate clean/ into curated/.")
    parser.add_argument("--threshold", type=float, default=0.3, help="max Jaccard distance")
    parser.add_argument("--bands", type=int, default=20, help="LSH bands")
    parser.add_argument("--rows", type=int, default=6, help="MinHash values per band")
    parser.add_argument("--driver-memory", default="4g", help="Spark driver memory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    builder = SparkSession.builder.appName("ingest-dedup")
    spark = builder.config("spark.driver.memory", args.driver_memory).getOrCreate()
    try:
        clean, curated = zone_path("clean"), zone_path("curated")
        run(spark, clean, curated, args.threshold, args.bands, args.rows)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
