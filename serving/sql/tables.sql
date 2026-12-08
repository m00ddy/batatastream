CREATE TABLE IF NOT EXISTS label_source_counts (
    source    TEXT    NOT NULL,
    label     TEXT,
    is_attack BOOLEAN NOT NULL,
    n         BIGINT  NOT NULL
);
