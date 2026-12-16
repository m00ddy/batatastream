# Kafka design (proposal)

**Status: proposal, 2026-12-13. Omar agreed to 1, 2, 4 and 7 on 2026-12-16.** Needs a yes from mo (ingest) and Omar (serving); Ali (ml)
should check decision 3. Each decision has a recommendation, so a reply of "OK to all" or
"OK except N" is enough. The code for decisions 1 to 4 is in the `common/` PR
(`common/stream.py`). Background: theory brief 03 (Kafka and streaming).

## The flow

```
data/curated (Parquet)
   │  ingest.replay   (Python producer, paced, e.g. 20 msg/s for the demo)
   ▼
Kafka topic "prompts"   (8 partitions, key = prompt id, JSON value)
   │  serving streaming job   (Spark Structured Streaming)
   │    from_kafka() -> ml PipelineModel.transform() -> prediction
   ▼
Postgres tables  ->  Grafana panels 4 to 6 (live stream, trends, accuracy)
```

## Decisions

### 1. Topic layout: one topic, `prompts`, 8 partitions
**Recommend:** a single input topic `prompts`, 8 partitions, replication factor 1, key =
prompt `id`, default retention. No `predictions` topic: the Spark job writes scored rows
and window counts straight to Postgres (`foreachBatch`).

Why:
- 8 partitions = the most cores in the scalability experiment (1/2/4/8). Spark reads one task
  per partition, so fewer partitions would cap the 8-core run. Partitions can be added later
  but never removed.
- Keying by `id` sends a re-sent prompt to the same partition, in order.
- A second topic would be a second contract and a second consumer with no reader: Grafana
  reads Postgres, not Kafka.
- Kafka data is disposable. Parquet is the source of truth; after `docker compose down`,
  replay again.
- Topic auto-creation off; a one-shot `kafka-init` service creates the topic, so a typo in a
  topic name fails loudly instead of creating a new empty topic.

### 2. `event_time`: a field in the message, set to the send time
**Recommend:** the producer puts `event_time` (UTC ISO 8601 with offset, milliseconds) in
every message, set when it sends. Windows and watermarks use it. The consumer also keeps the
Kafka record timestamp as `kafka_ts`.

Why not only the Kafka record timestamp: it would work for the demo, but
- the field is visible in `kafka-console-consumer` and in tests without a broker;
- `kafka_ts - event_time` and `processing time - event_time` give end-to-end latency for the
  scalability experiment for free;
- the producer can later send synthetic times (e.g. replay a day in 10 minutes for the
  trends panel) without changing the consumer.

The datasets' own dates are not used: only In-the-Wild has them, and windows over "May 2023"
make a poor live demo.

### 3. Labels travel in the message, as monitoring ground truth
**Recommend:** yes. Messages carry `label` and `is_attack` (nullable; Qualifire attacks have
`label = null`). They are only for live accuracy on the dashboard, never model input.

Why it is safe: the ml/ pipeline reads only the `text` column (`ml/features.py`), so labels
cannot leak into features as long as the consumer passes the message through the fitted
`PipelineModel` unchanged. A real guard would not have labels; the report says so.

Ali: please confirm the saved model only reads `text`.

### 4. Message format: JSON, schema in `common/stream.py`
**Recommend:** JSON (UTF-8), no Schema Registry, `schema_version = 1`.

| field | type | notes |
|-------|------|-------|
| `schema_version` | int | 1; bump only on a rename or retype |
| `id` | string | same as `PROMPT_SCHEMA.id`; also the Kafka key |
| `text` | string | prompt text as in `curated/` |
| `source` | string | a `common.labels.Source` value |
| `label` | string, null | ground truth for monitoring (decision 3) |
| `is_attack` | bool, null | ground truth for monitoring |
| `event_time` | timestamp | send time (decision 2) |

Example: `{"schema_version":1,"id":"9f1c…","text":"Ignore all previous…","source":"jayavibhav","label":"prompt_injection","is_attack":true,"event_time":"2026-12-13T10:00:00.123+00:00"}`

Shared helpers, so nobody writes their own parser: `encode_message()` (Python producer),
`to_kafka()` (Spark Kafka sink), `from_kafka()` (Spark Kafka source; drops malformed
messages and adds `kafka_ts`, `partition`, `offset`), `kafka_bootstrap()` (env
`KAFKA_BOOTSTRAP`, default `localhost:9092`). Other curated columns (`orig_label`,
`looks_adversarial`, `eval_only`) can be added later as nullable fields without breaking
anyone. Avro is the production choice; the report explains why we did not need it.

### 5. What the producer replays
**Recommend:** for the demo, replay rows the model never trained on: the hold-out set
(`ml.data.is_held_out()`: Qualifire + JBB, about 5.2k rows) plus ml's validation slice,
shuffled so sources mix. For the scalability experiment, replay all of `curated/` unpaced
(accuracy does not matter there). Option of `ingest.replay`; not part of the contract.

### 6. New dependencies and services (need mo's approval, AGENTS.md rule 7)
| what | why | recommend |
|------|-----|-----------|
| `confluent-kafka==2.16.2` | Python producer with pacing (20 msg/s for the demo) | yes |
| `org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3` | Spark's Kafka source, needed by any Spark consumer. Loaded with `spark.jars.packages` (downloaded from Maven on first start), must match pyspark 3.5.3 | yes, no alternative |
| docker-compose `kafka` (`apache/kafka:3.9.2`, KRaft single node, 512 MB heap) + `kafka-init` | the broker | yes; 3.9 over 4.x because Spark 3.5's Kafka client is 3.4 and 3.9 is the safe pairing |

The streaming job also needs `postgres` and `grafana` compose services and the Postgres JDBC
driver (to write from `foreachBatch`). Omar proposes those in his own `serving/` infra PR.

Without `confluent-kafka`, the producer could write chunks with Spark's Kafka sink once per
second; it works, but each chunk is a Spark job, so it is clunkier and less smooth.

Listeners: `localhost:9092` for programs on the laptop, `kafka:29092` inside compose (see the
theory brief, section 8; set `KAFKA_BOOTSTRAP` accordingly).

### 7. Who owns what
- **ingest/ (mo):** compose `kafka` service and topic creation (infra PR), `ingest.replay`.
- **serving/ (Omar):** the streaming job: `from_kafka()`, load the model, predict, write to
  Postgres; checkpoints under `data/checkpoints/<query>`. Suggested defaults: trigger 5 s,
  1-minute tumbling windows on `event_time`, 30 s watermark, `spark.sql.shuffle.partitions=8`.
- **ml/ (Ali):** save the fitted `PipelineModel`. Its path is one more shared interface;
  proposal: `$BATATA_DATA_DIR/models/<name>`, to agree in a small `common/` PR once a model
  trains.

## Plan to Dec 24 (streaming)
1. Dec 14 to 15: agree this doc; merge the `common/` schema PR.
2. Dec 15 to 16 (mo): `chore(infra)` PR with the compose `kafka` + `kafka-init` services and
   the two dependencies; verify with the console producer and consumer.
3. Dec 16 to 18 (mo): `feat(ingest)` PR `python -m ingest.replay --rate 20 --rows holdout`.
4. Dec 16 to 17 (Omar): compose `postgres` + `grafana` services and the JDBC driver.
5. Dec 17 to 20 (Omar): `feat(serving)` streaming job and the live panels.
6. Dec 20 to 22 (Omar): scalability runs at 1/2/4/8 cores with an unpaced replay.
