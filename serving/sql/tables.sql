CREATE TABLE IF NOT EXISTS label_source_counts (
    source    TEXT    NOT NULL,
    label     TEXT,
    is_attack BOOLEAN NOT NULL,
    n         BIGINT  NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id              TEXT        NOT NULL,
    source          TEXT        NOT NULL,
    label           TEXT,
    is_attack       BOOLEAN,
    predicted_label TEXT,
    event_time      TIMESTAMPTZ NOT NULL,
    kafka_ts        TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS prediction_counts (
    window_start    TIMESTAMPTZ NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL,
    predicted_label TEXT,
    n               BIGINT      NOT NULL
);
