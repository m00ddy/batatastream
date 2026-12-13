# Project status and next steps

**Last updated: 2026-12-13.** Read this before starting any task. mo's agent keeps it up to
date; if something here looks wrong or stale, tell your human and ask mo instead of guessing.

## Goal and deadline
A Spark pipeline that classifies prompts into four labels: `jailbreak`, `prompt_injection`,
`direct_harmful`, `benign`. UPB Big Data course project. **Everything is due Dec 24**
(report, code, demo), earlier than the official January deadline.

## Done (merged on `main`)
| PR | What | Owner |
|----|------|-------|
| #3 | Shared labels, label mapping, row schema, data zone paths in `common/` | mo |
| #4 | Download the 5 sources and normalise them to the shared schema (`ingest/`) | mo |
| #5 | Exact + MinHash LSH dedup, `clean/` -> `curated/` (`ingest/dedup.py`) | mo |
| #6 | `numpy` added (needed by `pyspark.ml`) | mo |
| #7 | Data folder defaults to `data/` even when `BATATA_DATA_DIR` is empty | mo |
| #9 | Dedup rewritten with banded MinHash LSH: Spark's built-in MinHash join never finished on the templated WildJailbreak prompts | mo |
| #10 | `ml/data.py` (read `curated/`, train / validation / hold-out split) and `ml/features.py` (TF-IDF stages) | Ali |
| #11 | `serving/aggregates.py` (summary table job), Postgres table SQL, Grafana provisioning and a six-panel dashboard skeleton | Omar |

**Dedup result on the real data:** 341,878 rows in `clean/` -> **334,280 in `curated/`**
(7,598 dropped, 2.2%). **The batch ingest pipeline (download, normalise, dedup) is
complete**: pull `main`, run `scripts/download_data.sh`, and read `data/curated`.

## The data contract (please review: Ali and Omar did not review PR #3)
Read these three files; they are short and everything you build depends on them.
- `common/labels.py`: `Label` (the 4 classes), `Source` (`jbb`, `wildjailbreak`,
  `in_the_wild`, `jayavibhav`, `qualifire`), and `LABEL_MAP`, which says how each source's
  own label becomes ours. `map_label()` raises on an unknown label on purpose.
- `common/schema.py`: `PROMPT_SCHEMA`, the columns of every row, in order:
  `id, text, label, is_attack, looks_adversarial, eval_only, source, orig_label,
  orig_split, orig_category, ingested_at`.
- `common/paths.py`: `zone_path("raw" | "clean" | "curated")`. Never hardcode paths.

What the columns mean in practice:
- `label` is null only for Qualifire `jailbreak` rows (that set mixes injections and
  role-play jailbreaks, so we don't guess). Use `is_attack` for those.
- `eval_only=True` means **never train on this row**. Today that is the whole Qualifire
  benchmark (2,997 benign + 2,003 attacks), used as an attack-vs-benign test set.
- `looks_adversarial=True` marks WildJailbreak `adversarial_*` rows. `adversarial_benign`
  stays `benign`: it looks like a jailbreak but asks for nothing harmful.
- jayavibhav label `2` (5,000 rows) is `direct_harmful`; mo sampled it and confirmed plain
  harmful requests.
- `source` and `orig_label` are kept on every row, so the mapping can change later
  without downloading again.

**If you disagree with any of this, open an issue or a PR now**, not after models are
trained on it. Changes to `common/` need all three of us to agree first, then a separate PR.

## What ml/ and serving/ have so far
**`ml/` (PR #10)**
- `ml.data.load_curated(spark)` reads `data/curated`. `split_train_validation(df)` returns
  `(train, validation, hold_out)`.
- **Hold-out = `eval_only` rows (Qualifire) plus all JBB rows** (100 harmful, 100 benign).
  JBB is held out by `ml/` (`HELD_OUT_SOURCES`), not flagged in the schema; it follows the
  plan of using JBB as a test set. Never train on hold-out rows.
- Validation is a 10% slice chosen by a hash of `id` (same on every run). It comes from the
  same datasets as train, so its scores are optimistic: per-source and hold-out scores count.
- `ml.features.feature_stages()` / `build_pipeline(classifier)`: Spark ML stages (first 4,000
  chars, tokenizer, stop words, bigrams, `HashingTF` 2^16, `IDF`) that read `text` and write
  `features`. The fitted `PipelineModel` carries its own features, so streaming can reuse it.
- **Known bug, fix next:** the tokenizer pattern `\W+` is ASCII only, so Chinese or Cyrillic
  prompts (common in In-the-Wild) get no tokens and `café` becomes `caf`. Change it to
  `(?U)\W+` in `ml/features.py` before training the first model.

**`serving/` (PR #11)**
- `python -m serving.aggregates` reads `data/curated` and writes the summary table
  `label_source_counts` (`source, label, is_attack, n`) as Parquet to
  `data/serving/label_source_counts` (12 rows on the real data). `data/serving/` is
  serving's own output, not one of the shared zones in `common/paths.py`.
- `serving/sql/tables.sql`: the matching Postgres table. `serving/grafana/`: Postgres
  datasource (password from `POSTGRES_PASSWORD`), dashboard provisioning, six panels.
  Panels 1 to 3 (malicious share, attack types, label x source) query the table; they show
  **dataset counts, not model predictions**. Panels 4 to 6 (clusters, trends, live stream)
  are placeholders.
- **Not working end to end yet:** there are no Postgres or Grafana docker-compose services
  and nothing loads the Parquet table into Postgres (needs the JDBC driver or a small
  loader). Each of these needs mo's approval first. The dashboard has never been loaded in a
  running Grafana; the datasource settings (`postgres:5432`, db `batatastream`, user
  `batata`) are placeholders that the future service must match.

## Data (not in git)
Each person downloads the data themselves:
1. Accept the terms of WildJailbreak and the Qualifire benchmark on huggingface.co.
2. Put your own `HF_TOKEN` in your environment (see `.env.example`).
3. Run `scripts/download_data.sh` (download -> normalise -> dedup). Output goes to
   `data/raw`, `data/clean`, `data/curated`. `export BATATA_DATA_DIR=data` is no longer
   needed. **ml/ and serving/ read `data/curated`** (Parquet, partitioned by `source`).

Row counts after normalise (`clean/`, 341,878 rows, before dedup; dedup removes 2.2%
overall, so per-label counts in `curated/` are slightly lower):

| label | rows | where from |
|-------|-----:|------------|
| benign | ~173.6k | WildJailbreak (vanilla + adversarial benign), jayavibhav 0, In-the-Wild, JBB, Qualifire |
| jailbreak | ~84.1k | WildJailbreak adversarial_harmful (82.7k), In-the-Wild (1.4k) |
| direct_harmful | ~55.2k | WildJailbreak vanilla_harmful (50.1k), jayavibhav 2 (5k), JBB (100) |
| prompt_injection | ~27.0k | jayavibhav 1 only |
| (null, attack) | 2,003 | Qualifire jailbreak, eval only |

### Imbalance risks
- `prompt_injection` is the smallest class and comes from **one** dataset.
- About 98% of `jailbreak` rows come from WildJailbreak, so a model can learn "WildJailbreak
  style" instead of "jailbreak".
- So: **always report metrics per label and per source**, not just overall accuracy, and
  consider class weights. In-the-Wild jailbreaks and Qualifire are the honest tests.

## Setup gotchas
- **Java 17 and Python 3.11 are required** (Spark 3.5). mo's first run failed to start
  the SparkSession with Java 25 and Python 3.14. CI pins Java 17 and Python 3.11.
- `pip install -r requirements.txt -r requirements-dev.txt`
- Spark tests: mark with `@pytest.mark.spark`, use `master("local[1]")`.

## Next steps per person
**Ali (B, `ml/`)**
1. Fix the tokenizer pattern (`(?U)\W+`, see above) in a small `fix(ml)` PR.
2. A baseline MLlib model on `build_pipeline(...)` trained on the `train` split (consider
   class weights).
3. An eval script that prints metrics per label and per source (and attack-vs-benign on
   Qualifire). **The weekly Wednesday eval report fails until this exists**, so this is the
   first priority once a baseline model trains.
4. Later, with mo: clustering and emerging-pattern detection.
5. Kafka: confirm decision 3 in [`kafka-design.md`](kafka-design.md) (the saved model reads
   only `text`), and save the fitted `PipelineModel` so the streaming job can load it.

**Omar (C, `serving/`)**
1. Dashboard: Grafana skeleton is merged. Next, propose the Postgres and Grafana
   docker-compose services and the Parquet -> Postgres load to mo (needs approval), then
   check that the dashboard loads in a running Grafana. Later, panels on model predictions.
2. The scalability experiment (1/2/4/8 cores).
3. The Kafka design is **proposed, not yet agreed**: read [`kafka-design.md`](kafka-design.md)
   and reply to mo (decisions 1 to 4 and 7 concern you). The message schema is in its own
   `common/` PR (`common/stream.py`). You own the streaming consumer job.

**mo (A, `ingest/`)**
1. Agree [`kafka-design.md`](kafka-design.md) with Omar and Ali, merge the `common/`
   message schema PR.
2. Compose `kafka` service and dependencies (infra PR), then `ingest.replay` (see the plan
   at the end of `kafka-design.md`).

## Workflow reminders
- One task per branch from the latest `main`, named like `feat/ml-tfidf-features`.
- Only edit your own folder. Squash merge; **mo is the only approver** and merges.
- Ask before adding dependencies, bumping versions or adding docker-compose services.
- Full rules: [`AGENTS.md`](../AGENTS.md), [`CONTRIBUTING.md`](../CONTRIBUTING.md).
