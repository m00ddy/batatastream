"""Kafka topic and message format shared by the replay producer and the streaming consumer.

``ingest/`` writes prompts to the ``prompts`` topic; ``serving/`` reads them, scores them with
the ``ml/`` model and feeds the dashboard. Both sides use only the names and helpers here, so
the format is defined once. The design and its reasons are in ``docs/kafka-design.md``.

One message is one prompt, JSON in UTF-8, with the prompt ``id`` as the Kafka key (so a
re-sent prompt lands in the same partition). Rules:

* field names and types match ``common.schema.PROMPT_SCHEMA``, plus ``schema_version`` and
  ``event_time``;
* ``event_time`` is the time the producer sent the message, ISO 8601 with a UTC offset;
* missing values are JSON ``null``, never empty strings;
* ``label`` and ``is_attack`` are ground truth for monitoring (live accuracy). They must
  never be model input; the ml/ pipeline reads only ``text``;
* new fields may be added as nullable; renaming or retyping a field needs a team PR and a
  higher ``SCHEMA_VERSION``.

Changing anything in this file changes a shared interface: agree with the whole team first.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

PROMPTS_TOPIC = "prompts"
# More partitions than the most cores the scalability experiment uses (1/2/4/8), so every
# core gets a partition. Partitions can be added later but never removed.
PROMPTS_PARTITIONS = 8
SCHEMA_VERSION = 1
DEFAULT_BOOTSTRAP = "localhost:9092"

# ISO 8601 with milliseconds and offset, e.g. 2026-12-13T10:00:00.123Z or ...+02:00.
TIMESTAMP_FORMAT = "yyyy-MM-dd'T'HH:mm:ss.SSSXXX"

MESSAGE_SCHEMA = StructType(
    [
        StructField("schema_version", IntegerType(), nullable=False),
        # Same as PROMPT_SCHEMA.id; also the Kafka key.
        StructField("id", StringType(), nullable=False),
        StructField("text", StringType(), nullable=False),
        # A common.labels.Source value.
        StructField("source", StringType(), nullable=False),
        # Ground truth for monitoring only, never model input (see module docstring).
        StructField("label", StringType(), nullable=True),
        StructField("is_attack", BooleanType(), nullable=True),
        # When the producer sent the message; the column windows and watermarks use.
        StructField("event_time", TimestampType(), nullable=False),
    ]
)

MESSAGE_COLUMNS: list[str] = MESSAGE_SCHEMA.fieldNames()
TRUTH_COLUMNS: tuple[str, ...] = ("label", "is_attack")
# Columns from_kafka() adds next to the message fields.
KAFKA_COLUMNS: tuple[str, ...] = ("kafka_ts", "partition", "offset")


def kafka_bootstrap() -> str:
    """Kafka bootstrap servers from ``KAFKA_BOOTSTRAP`` (default ``localhost:9092``)."""
    return os.environ.get("KAFKA_BOOTSTRAP") or DEFAULT_BOOTSTRAP


def encode_message(row: Mapping[str, Any], event_time: datetime) -> tuple[bytes, bytes]:
    """Kafka key and value for one prompt, for a plain Python producer.

    Args:
        row: a mapping with at least ``id``, ``text`` and ``source`` (a curated
            ``Row.asDict()`` works); ``label`` and ``is_attack`` may be missing or None.
            Other keys are ignored.
        event_time: send time; must be timezone aware.

    Raises:
        ValueError: if ``event_time`` has no timezone, or a required field is missing.
    """
    if event_time.tzinfo is None or event_time.utcoffset() is None:
        raise ValueError("event_time must be timezone aware, e.g. datetime.now(UTC)")
    missing = [k for k in ("id", "text", "source") if not row.get(k)]
    if missing:
        raise ValueError(f"message is missing required fields: {missing}")
    msg = {
        "schema_version": SCHEMA_VERSION,
        "id": row["id"],
        "text": row["text"],
        "source": str(row["source"]),
        "label": None if row.get("label") is None else str(row["label"]),
        "is_attack": row.get("is_attack"),
        "event_time": event_time.isoformat(timespec="milliseconds"),
    }
    value = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
    return row["id"].encode(), value.encode()


def to_kafka(df: DataFrame, event_time: Column | None = None) -> DataFrame:
    """``key`` and ``value`` columns for Spark's Kafka sink, from curated-style rows.

    Args:
        df: rows with ``id``, ``text``, ``source``, ``label`` and ``is_attack``.
        event_time: the send-time column; default ``current_timestamp()``.
    """
    fields = [
        F.lit(SCHEMA_VERSION).alias("schema_version"),
        *[F.col(c) for c in MESSAGE_COLUMNS[1:-1]],
        (F.current_timestamp() if event_time is None else event_time).alias("event_time"),
    ]
    # ignoreNullFields=false: write "label": null instead of leaving the key out.
    options = {"timestampFormat": TIMESTAMP_FORMAT, "ignoreNullFields": "false"}
    value = F.to_json(F.struct(*fields), options)
    return df.select(F.col("id").alias("key"), value.alias("value"))


def from_kafka(raw: DataFrame, drop_invalid: bool = True) -> DataFrame:
    """Parse rows from Spark's Kafka source into message columns.

    Returns ``MESSAGE_COLUMNS`` followed by ``kafka_ts`` (the broker record timestamp,
    useful to measure latency against ``event_time``), ``partition`` and ``offset``.

    Args:
        raw: the DataFrame from ``spark.readStream.format("kafka")`` (or ``read``).
        drop_invalid: drop messages that are not JSON or lack ``id``, ``text`` or
            ``event_time``. Set False to inspect them instead.
    """
    parsed = raw.select(
        F.from_json(
            F.col("value").cast("string"), MESSAGE_SCHEMA, {"timestampFormat": TIMESTAMP_FORMAT}
        ).alias("m"),
        F.col("timestamp").alias("kafka_ts"),
        F.col("partition"),
        F.col("offset"),
    ).select("m.*", *KAFKA_COLUMNS)
    if drop_invalid:
        parsed = parsed.where(
            F.col("id").isNotNull() & F.col("text").isNotNull() & F.col("event_time").isNotNull()
        )
    return parsed
