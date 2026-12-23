"""Cluster the attack prompts of the curated zone to see which kinds of attack exist.

Only rows with ``is_attack`` are used, from a fixed-seed sample. Each prompt becomes an
L2-normalised TF-IDF vector over a real vocabulary (``CountVectorizer``, not hashing, so the
top terms of a cluster can be read back from its centroid) and KMeans groups the vectors.

For every cluster the summary has its size, top terms, share per label, share per source
and the share of ``in_the_wild`` rows (prompts written by real users). A cluster is marked
"real-user heavy" when that share is at least twice the share in the whole sample and the
cluster has at least ``MIN_CLUSTER_SIZE`` rows (tiny clusters give noisy shares).

Usage::

    python -m ml.cluster --k 10 --max-rows 100000 --out-dir ~/work/results/cluster
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.feature import (
    IDF,
    CountVectorizer,
    CountVectorizerModel,
    Normalizer,
    RegexTokenizer,
    SQLTransformer,
    StopWordsRemover,
)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from common.labels import Source
from ml.data import load_curated
from ml.features import DEFAULT_MAX_CHARS

SEED = 7
REAL_USER_FACTOR = 2.0
MIN_CLUSTER_SIZE = 100
UNLABELLED = "unlabelled"


def sample_attacks(df: DataFrame, max_rows: int, seed: int = SEED) -> DataFrame:
    """Attack rows, at most ``max_rows`` of them, picked at random with a fixed seed.

    The fraction is ``max_rows / total``, so every source is sampled in proportion; the final
    ``limit`` is only a cap and trims a few rows at most.
    """
    attacks = df.where(F.col("is_attack"))
    total = attacks.count()
    if total > max_rows:
        attacks = attacks.sample(fraction=max_rows / total, seed=seed).limit(max_rows)
    return attacks


def build_cluster_pipeline(
    k: int,
    vocab_size: int = 20000,
    min_df: int = 5,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Pipeline:
    """Tokenizer, stop words, vocabulary counts, IDF, normalisation and KMeans."""
    return Pipeline(
        stages=[
            SQLTransformer(
                statement=f"SELECT *, substring(text, 1, {int(max_chars)}) AS head FROM __THIS__"
            ),
            RegexTokenizer(inputCol="head", outputCol="tokens", pattern=r"(?U)\W+"),
            StopWordsRemover(inputCol="tokens", outputCol="terms"),
            CountVectorizer(inputCol="terms", outputCol="tf", vocabSize=vocab_size, minDF=min_df),
            IDF(inputCol="tf", outputCol="tfidf"),
            Normalizer(inputCol="tfidf", outputCol="normalized"),
            KMeans(k=k, seed=SEED, featuresCol="normalized", predictionCol="cluster"),
        ]
    )


def top_terms(model: PipelineModel, top_n: int = 10) -> list[list[str]]:
    """Highest weighted terms of each centroid, mapped through the vocabulary."""
    vocabulary = next(s for s in model.stages if isinstance(s, CountVectorizerModel)).vocabulary
    kmeans = next(s for s in model.stages if isinstance(s, KMeansModel))
    result = []
    for centre in kmeans.clusterCenters():
        best = np.argsort(centre)[::-1][:top_n]
        result.append([vocabulary[i] for i in best if centre[i] > 0])
    return result


def is_real_user_heavy(share: float, overall_share: float, factor: float = REAL_USER_FACTOR):
    """True when ``share`` of real-user rows is at least ``factor`` times the overall share."""
    return overall_share > 0 and share >= factor * overall_share


def _shares(counts: dict[int, dict[str, int]], sizes: dict[int, int], cid: int) -> dict:
    return {k: round(n / sizes[cid], 4) for k, n in sorted(counts[cid].items())}


def describe_clusters(
    model: PipelineModel,
    predictions: DataFrame,
    top_n: int = 10,
    min_size: int = MIN_CLUSTER_SIZE,
) -> dict:
    """Summary of the clusters: size, top terms, label / source shares, real-user flag.

    A cluster is flagged ``real_user_heavy`` only if it has at least ``min_size`` rows.
    """
    keyed = predictions.withColumn("label", F.coalesce(F.col("label"), F.lit(UNLABELLED)))
    sizes = {r["cluster"]: r["count"] for r in keyed.groupBy("cluster").count().collect()}
    by_label: dict[int, dict[str, int]] = defaultdict(dict)
    by_source: dict[int, dict[str, int]] = defaultdict(dict)
    for r in keyed.groupBy("cluster", "label").count().collect():
        by_label[r["cluster"]][r["label"]] = r["count"]
    for r in keyed.groupBy("cluster", "source").count().collect():
        by_source[r["cluster"]][r["source"]] = r["count"]

    wild = Source.IN_THE_WILD.value
    rows = sum(sizes.values())
    overall = sum(c.get(wild, 0) for c in by_source.values()) / rows if rows else 0.0
    terms = top_terms(model, top_n)
    clusters = []
    for cid in sorted(sizes):
        wild_share = by_source[cid].get(wild, 0) / sizes[cid]
        clusters.append(
            {
                "cluster": cid,
                "size": sizes[cid],
                "top_terms": terms[cid],
                "label_share": _shares(by_label, sizes, cid),
                "source_share": _shares(by_source, sizes, cid),
                "in_the_wild_share": round(wild_share, 4),
                "real_user_heavy": sizes[cid] >= min_size
                and is_real_user_heavy(wild_share, overall),
            }
        )
    return {"rows": rows, "in_the_wild_share": round(overall, 4), "clusters": clusters}


def format_summary(summary: dict) -> str:
    """Short text version of ``describe_clusters`` for the console."""
    lines = [f"rows={summary['rows']}  in_the_wild_share={summary['in_the_wild_share']}"]
    for c in summary["clusters"]:
        flag = "  [real-user heavy]" if c["real_user_heavy"] else ""
        lines.append(
            f"cluster {c['cluster']}: n={c['size']} in_the_wild={c['in_the_wild_share']}{flag}"
        )
        lines.append(f"  terms:   {', '.join(c['top_terms'])}")
        lines.append(f"  labels:  {c['label_share']}")
        lines.append(f"  sources: {c['source_share']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Cluster the attack prompts of the curated zone.")
    parser.add_argument("--k", type=int, default=10, help="number of clusters")
    parser.add_argument("--max-rows", type=int, default=100000, help="sample size (at most)")
    parser.add_argument("--out-dir", required=True, help="where to write clusters.json")
    parser.add_argument("--data", help="curated folder (default: the curated zone)")
    args = parser.parse_args(argv)
    if args.k < 2 or args.max_rows < 1:
        parser.error("--k must be at least 2 and --max-rows at least 1")

    out_dir = Path(args.out_dir).expanduser()
    spark = SparkSession.builder.appName("ml-cluster").getOrCreate()
    try:
        data = sample_attacks(load_curated(spark, args.data), args.max_rows).cache()
        model = build_cluster_pipeline(args.k).fit(data)
        predictions = model.transform(data).select("id", "label", "source", "cluster").cache()
        summary = describe_clusters(model, predictions)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "clusters.json").write_text(json.dumps(summary, indent=2))
        predictions.select("id", "cluster").write.mode("overwrite").parquet(
            str(out_dir / "assignments")
        )
        print(format_summary(summary))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
