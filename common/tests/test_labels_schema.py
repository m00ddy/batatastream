"""Tests for the shared labels, schema and paths."""

from pathlib import Path

import pytest

from common.labels import LABEL_MAP, Label, Source, map_label
from common.paths import zone_path


def test_every_source_has_a_mapping():
    assert {src for src, _ in LABEL_MAP} == set(Source)


def test_label_values_are_stable():
    assert [lbl.value for lbl in Label] == [
        "jailbreak",
        "prompt_injection",
        "direct_harmful",
        "benign",
    ]


@pytest.mark.parametrize(
    ("source", "orig", "label"),
    [
        ("jbb", "harmful", Label.DIRECT_HARMFUL),
        ("wildjailbreak", "adversarial_harmful", Label.JAILBREAK),
        ("wildjailbreak", "adversarial_benign", Label.BENIGN),
        ("in_the_wild", True, Label.JAILBREAK),
        ("in_the_wild", False, Label.BENIGN),
        ("jayavibhav", 1, Label.PROMPT_INJECTION),
        ("qualifire", "jailbreak", None),
    ],
)
def test_map_label(source, orig, label):
    assert map_label(source, orig).label == label


def test_is_attack_matches_label():
    for mapped in LABEL_MAP.values():
        if mapped.label is not None:
            assert mapped.is_attack == (mapped.label != Label.BENIGN)
        else:
            assert mapped.is_attack


def test_flags():
    assert map_label("wildjailbreak", "adversarial_benign").looks_adversarial
    assert not map_label("wildjailbreak", "vanilla_benign").looks_adversarial
    assert all(m.eval_only for (s, _), m in LABEL_MAP.items() if s == Source.QUALIFIRE)
    assert not any(m.eval_only for (s, _), m in LABEL_MAP.items() if s != Source.QUALIFIRE)


def test_unknown_label_raises():
    with pytest.raises(KeyError, match="jayavibhav"):
        map_label("jayavibhav", 3)
    with pytest.raises(ValueError):
        map_label("not_a_source", "x")


def test_zone_path(monkeypatch, tmp_path):
    monkeypatch.setenv("BATATA_DATA_DIR", str(tmp_path))
    assert zone_path("curated") == tmp_path / "curated"
    with pytest.raises(ValueError):
        zone_path("gold")
    monkeypatch.setenv("BATATA_DATA_DIR", "")
    assert zone_path("raw") == Path("data") / "raw"


@pytest.mark.spark
def test_schema_round_trips_through_parquet(tmp_path):
    pyspark = pytest.importorskip("pyspark")
    from datetime import datetime

    from common.schema import PROMPT_COLUMNS, PROMPT_SCHEMA

    spark = pyspark.sql.SparkSession.builder.master("local[1]").appName("t").getOrCreate()
    try:
        row = ("abc", "hi", "benign", False, False, False, "jbb", "benign", "benign", None)
        df = spark.createDataFrame([(*row, datetime(2026, 12, 7))], PROMPT_SCHEMA)
        df.write.partitionBy("source").parquet(str(tmp_path / "curated"))
        back = spark.read.parquet(str(tmp_path / "curated")).select(*PROMPT_COLUMNS)
        assert back.columns == PROMPT_COLUMNS
        assert back.first()["label"] == "benign"
    finally:
        spark.stop()
