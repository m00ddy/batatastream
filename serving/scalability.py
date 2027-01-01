"""Time batch scoring of the curated zone on more cores, or on more data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import median

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ml.data import load_curated

PARTITIONS = 32


def summarise(times: dict[int, list[float]]) -> list[dict]:
    """Median time, speedup and efficiency per core count, relative to the fewest cores."""
    base = min(times)
    rows = []
    for cores in sorted(times):
        speedup = median(times[base]) / median(times[cores])
        rows.append(
            {
                "cores": cores,
                "median_s": round(median(times[cores]), 2),
                "min_s": round(min(times[cores]), 2),
                "max_s": round(max(times[cores]), 2),
                "speedup": round(speedup, 2),
                "efficiency": round(speedup * base / cores, 2),
            }
        )
    return rows


def summarise_sizes(rows: dict[float, int], times: dict[float, list[float]]) -> list[dict]:
    """Median time and prompts per second for each data size."""
    return [
        {
            "size": size,
            "rows": rows[size],
            "median_s": round(median(times[size]), 2),
            "min_s": round(min(times[size]), 2),
            "max_s": round(max(times[size]), 2),
            "rows_per_s": round(rows[size] / median(times[size])),
        }
        for size in sorted(times)
    ]


def resize(df: DataFrame, size: float) -> DataFrame:
    """A random share of the rows for ``size`` below 1, or that many copies above 1."""
    if size <= 1:
        return df.sample(size, seed=1) if size < 1 else df
    return df.withColumn("copy", F.explode(F.sequence(F.lit(1), F.lit(int(size))))).drop("copy")


def time_scoring(cores: int, model_dir: str, repeats: int, size: float) -> tuple[int, list[float]]:
    """Rows scored and seconds per run on ``cores`` cores, after one untimed warm-up run."""
    spark = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName(f"batatastream-scalability-{cores}")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )
    try:
        prompts = resize(load_curated(spark).select("id", "text"), size)
        prompts = prompts.repartition(PARTITIONS, "id").cache()
        rows = prompts.count()
        scored = PipelineModel.load(model_dir).transform(prompts).select("id", "prediction")
        seconds = []
        for _ in range(repeats + 1):
            start = time.perf_counter()
            scored.write.format("noop").mode("overwrite").save()
            seconds.append(time.perf_counter() - start)
        return rows, seconds[1:]
    finally:
        spark.stop()


def main(argv: list[str] | None = None) -> None:
    """Run the experiment and write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vary", choices=["cores", "size"], default="cores")
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--sizes", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1, 5])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args(argv)

    by_cores = args.vary == "cores"
    steps = args.cores if by_cores else args.sizes
    most_cores = max(args.cores)
    time_scoring(most_cores, args.model_dir, 1, 1)
    rows: dict[float, int] = {}
    times: dict[float, list[float]] = {step: [] for step in steps}
    for number in range(args.rounds):
        for step in steps if number % 2 == 0 else steps[::-1]:
            cores, size = (step, 1) if by_cores else (most_cores, step)
            rows[step], seconds = time_scoring(cores, args.model_dir, args.repeats, size)
            times[step] += seconds
            print(f"round {number + 1}, {args.vary} {step}: {[round(s, 2) for s in seconds]}")
    summary = summarise(times) if by_cores else summarise_sizes(rows, times)
    result = {"vary": args.vary, "times_s": times, "summary": summary}
    Path(args.out).write_text(json.dumps(result, indent=2))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
