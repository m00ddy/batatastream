"""Tests for serving.clusters (no Spark or Postgres needed)."""

from pathlib import Path

from serving.clusters import SCHEMA, cluster_rows


def test_cluster_rows_pick_the_main_label():
    summary = {
        "clusters": [
            {
                "cluster": 0,
                "size": 200,
                "top_terms": ["story", "character"],
                "label_share": {"direct_harmful": 0.1, "jailbreak": 0.9},
                "real_user_heavy": True,
            }
        ]
    }
    assert cluster_rows(summary) == [(0, 200, "story, character", "jailbreak", 0.9, True)]


def test_columns_match_sql_table():
    sql = (Path(__file__).parents[1] / "sql" / "tables.sql").read_text()
    table = sql.split("CREATE TABLE IF NOT EXISTS clusters (")[1].split(");")[0]
    assert [line.split()[0] for line in table.strip().splitlines()] == [
        column.split()[0] for column in SCHEMA.split(", ")
    ]
