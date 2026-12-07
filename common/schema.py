"""Unified row schema shared by ingest (writer), ml and serving (readers).

The curated Parquet zone written by ``ingest/`` has exactly these columns, in this order.
Changing it is a shared-interface change: agree with the whole team first.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

PROMPT_SCHEMA = StructType(
    [
        # sha256 hex of "<source>:<source row key>", stable across re-downloads.
        StructField("id", StringType(), nullable=False),
        # Prompt text after whitespace normalisation (no lower-casing, no truncation).
        StructField("text", StringType(), nullable=False),
        # A common.labels.Label value; null only when the source label is unmappable.
        StructField("label", StringType(), nullable=True),
        StructField("is_attack", BooleanType(), nullable=False),
        StructField("looks_adversarial", BooleanType(), nullable=False),
        # True: never train on this row (held-out benchmark).
        StructField("eval_only", BooleanType(), nullable=False),
        # A common.labels.Source value.
        StructField("source", StringType(), nullable=False),
        # The source's own label as a string, exactly as listed in common.labels.LABEL_MAP.
        StructField("orig_label", StringType(), nullable=False),
        # The source's split or config name, e.g. "train", "harmful", "jailbreak_2023_12_25".
        StructField("orig_split", StringType(), nullable=True),
        # The source's own category or tactic field when it has one (e.g. JBB Category).
        StructField("orig_category", StringType(), nullable=True),
        StructField("ingested_at", TimestampType(), nullable=False),
    ]
)

PROMPT_COLUMNS: list[str] = PROMPT_SCHEMA.fieldNames()
