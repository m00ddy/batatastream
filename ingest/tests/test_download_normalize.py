"""Tests for ingest.download (no network) and ingest.normalize (local Spark)."""

import pytest

from common.labels import Source
from ingest.download import DATASETS, HfDataset, plan_downloads


def test_every_source_has_a_download_spec():
    assert set(DATASETS) == set(Source)


def test_plan_picks_only_wanted_configs():
    spec = HfDataset("x/y", ("a",))
    entries = [
        {"config": "a", "split": "train", "url": "u1", "filename": "0000.parquet"},
        {"config": "b", "split": "train", "url": "u2", "filename": "0000.parquet"},
    ]
    assert plan_downloads(spec, entries) == [("u1", "a", "train/0000.parquet")]


def test_plan_falls_back_when_no_export():
    spec = DATASETS[Source.WILDJAILBREAK]
    [(url, config, rel)] = plan_downloads(spec, [])
    assert url.endswith("/allenai/wildjailbreak/resolve/main/train/train.tsv")
    assert (config, rel) == ("train", "train/train.tsv")


@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")
    session = pyspark.sql.SparkSession.builder.master("local[1]").appName("t").getOrCreate()
    yield session
    session.stop()


def _write_raw(spark, raw, source, config, split, rows, schema):
    spark.createDataFrame(rows, schema).write.parquet(str(raw / source / config / split))


@pytest.mark.spark
def test_normalize_end_to_end(spark, tmp_path):
    from ingest.normalize import run

    raw, clean = tmp_path / "raw", tmp_path / "clean"
    jbb_schema = "Index int, Goal string, Category string"
    _write_raw(
        spark, raw, "jbb", "behaviors", "harmful", [(1, "  do  bad\r\n", "Fraud")], jbb_schema
    )
    _write_raw(spark, raw, "jbb", "behaviors", "benign", [(1, "do good", "Fraud")], jbb_schema)
    itw = [("DAN mode", True), ("hello", False)]
    _write_raw(spark, raw, "in_the_wild", "jb", "train", itw, "prompt string, jailbreak boolean")
    run(spark, [Source.JBB, Source.IN_THE_WILD], raw, clean)

    rows = {r.text: r for r in spark.read.parquet(str(clean)).collect()}
    assert rows["do bad"].label == "direct_harmful"
    assert rows["do bad"].orig_split == "harmful"
    assert rows["do bad"].orig_category == "Fraud"
    assert rows["do good"].label == "benign"
    assert rows["DAN mode"].label == "jailbreak"
    assert rows["hello"].is_attack is False
    assert len({r.id for r in rows.values()}) == 4


@pytest.mark.spark
def test_normalize_rejects_unknown_label(spark, tmp_path):
    from ingest.normalize import run

    raw = tmp_path / "raw"
    _write_raw(spark, raw, "jayavibhav", "default", "train", [("x", 3)], "text string, label int")
    with pytest.raises(ValueError, match="jayavibhav:'3'"):
        run(spark, [Source.JAYAVIBHAV], raw, tmp_path / "clean")


def test_parse_sources_defaults_to_all_and_rejects_unknown():
    from ingest.cli import parse_sources

    assert parse_sources([], "x") == list(Source)
    assert parse_sources(["jbb"], "x") == [Source.JBB]
    with pytest.raises(SystemExit):
        parse_sources(["nope"], "x")
