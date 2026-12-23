"""Score prompts from Kafka with the ml/ model and write the results to Postgres."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from common.paths import data_dir
from common.stream import PROMPTS_TOPIC, from_kafka, kafka_bootstrap
from serving.load import JDBC_PACKAGE, jdbc_options

KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3"
PREDICTIONS = "predictions"
COUNTS = "prediction_counts"
WINDOW = "1 minute"
WATERMARK = "30 seconds"
TRIGGER = "5 seconds"


def model_labels(model_dir: str | Path) -> list[str]:
    """Class names of a saved model, in prediction-index order."""
    return json.loads((Path(model_dir) / "meta.json").read_text())["labels"]


def predicted_label(labels: list[str]) -> Column:
    """The class name for the model's numeric prediction."""
    return F.array(*[F.lit(name) for name in labels])[F.col("prediction").cast("int")]


def score(messages: DataFrame, model: PipelineModel, labels: list[str]) -> DataFrame:
    """One row per prompt with its true and predicted labels; the text is not kept."""
    return model.transform(messages).select(
        "id",
        "source",
        "label",
        "is_attack",
        predicted_label(labels).alias("predicted_label"),
        "event_time",
        "kafka_ts",
    )


def window_counts(scored: DataFrame) -> DataFrame:
    """Predicted prompts per label in one-minute event-time windows."""
    return (
        scored.withWatermark("event_time", WATERMARK)
        .groupBy(F.window("event_time", WINDOW), "predicted_label")
        .count()
        .select(
            F.col("window.start").alias("window_start"),
            F.col("window.end").alias("window_end"),
            "predicted_label",
            F.col("count").alias("n"),
        )
    )


def append_to(table: str):
    """A foreachBatch function that appends each micro-batch to a Postgres table."""

    def write(batch: DataFrame, _batch_id: int) -> None:
        batch.write.format("jdbc").options(**jdbc_options(), dbtable=table).mode("append").save()

    return write


def main(argv: list[str] | None = None) -> None:
    """Run the streaming job until it is stopped."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args(argv)

    spark = (
        SparkSession.builder.appName("batatastream-stream")
        .config("spark.jars.packages", f"{KAFKA_PACKAGE},{JDBC_PACKAGE}")
        .config("spark.sql.shuffle.partitions", 8)
        .getOrCreate()
    )
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap())
        .option("subscribe", PROMPTS_TOPIC)
        .option("startingOffsets", "earliest")
        .load()
    )
    model = PipelineModel.load(args.model_dir)
    scored = score(from_kafka(raw), model, model_labels(args.model_dir))
    checkpoints = data_dir() / "checkpoints"
    for name, df in ((PREDICTIONS, scored), (COUNTS, window_counts(scored))):
        (
            df.writeStream.queryName(name)
            .outputMode("append")
            .trigger(processingTime=TRIGGER)
            .option("checkpointLocation", str(checkpoints / name))
            .foreachBatch(append_to(name))
            .start()
        )
    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
