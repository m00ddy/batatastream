"""Sanity checks for the Grafana dashboard and datasource files (no Grafana needed)."""

import json
from pathlib import Path

GRAFANA = Path(__file__).parents[1] / "grafana"
TABLES = ("label_source_counts", "clusters", "prediction_counts", "predictions")
DASHBOARD = json.loads((GRAFANA / "dashboards" / "batatastream.json").read_text())


def test_dashboard_has_the_six_views():
    titles = [p["title"] for p in DASHBOARD["panels"]]
    assert len(titles) == 6
    assert [t.split(".")[0] for t in titles] == ["1", "2", "3", "4", "5", "6"]


def test_sql_panels_use_the_provisioned_datasource_and_table():
    datasource = (GRAFANA / "provisioning" / "datasources" / "postgres.yml").read_text()
    sql_panels = [p for p in DASHBOARD["panels"] if p.get("targets")]
    assert len(sql_panels) == 6
    for panel in sql_panels:
        assert f"uid: {panel['datasource']['uid']}" in datasource
        sql = panel["targets"][0]["rawSql"]
        assert any(f"FROM {t} " in f"{sql} " for t in TABLES), sql
