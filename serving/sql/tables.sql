-- Postgres tables the Grafana dashboard reads. Columns match serving/aggregates.py.

CREATE TABLE IF NOT EXISTS label_source_counts (
    source    TEXT    NOT NULL,  -- common.labels.Source value
    label     TEXT,              -- common.labels.Label value; null = attack without a label (Qualifire)
    is_attack BOOLEAN NOT NULL,
    n         BIGINT  NOT NULL   -- number of prompts
);
