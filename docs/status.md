# Project status and next steps

**Last updated: 2026-12-08.** Read this before starting any task. mo's agent keeps it up to
date; if something here looks wrong or stale, tell your human and ask mo instead of guessing.

## Goal and deadline
A Spark pipeline that classifies prompts into four labels: `jailbreak`, `prompt_injection`,
`direct_harmful`, `benign`. UPB Big Data course project. **Everything is due Dec 24**
(report, code, demo), earlier than the official January deadline.

## Done (merged on `main`, except #9)
| PR | What | Owner |
|----|------|-------|
| #3 | Shared labels, label mapping, row schema, data zone paths in `common/` | mo |
| #4 | Download the 5 sources and normalise them to the shared schema (`ingest/`) | mo |
| #5 | Exact + MinHash LSH dedup, `clean/` -> `curated/` (`ingest/dedup.py`) | mo |
| #6 | `numpy` added (needed by `pyspark.ml`) | mo |
| #7 | Data folder defaults to `data/` even when `BATATA_DATA_DIR` is empty | mo |
| #9 | Dedup rewritten with banded MinHash LSH: Spark's built-in MinHash join never finished on the templated WildJailbreak prompts (open, CI green, mo is merging) | mo |

**Dedup result on the real data:** 341,878 rows in `clean/` -> **334,280 in `curated/`**
(7,598 dropped, 2.2%). `data/curated` is ready to use. You need PR #9 on `main` for
`scripts/download_data.sh` to finish the dedup step on the full data.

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
1. Features (e.g. TF-IDF, n-grams) and MLlib models trained on `data/curated`, excluding
   `eval_only` rows from training.
2. An eval script that prints metrics per label and per source (and attack-vs-benign on
   Qualifire). **The weekly Wednesday eval report fails until this exists**, so this is the
   first priority once a baseline model trains.
3. Later, with mo: clustering and emerging-pattern detection.

**Omar (C, `serving/`)**
1. Dashboard (Streamlit or Grafana) and the scalability experiment (1/2/4/8 cores).
2. The Kafka design is **still open**; nothing is decided yet. Proposals to discuss with
   mo: topic `prompts` with 6 to 8 partitions, JSON messages, how `event_time` is set
   (send time vs Kafka record timestamp), whether labels travel in the message. Adding
   `confluent-kafka` (or any dependency or docker-compose service) needs mo's approval.

**mo (A, `ingest/`)**
1. Merge PR #9 (dedup fix). Dedup on the real data is done.
2. Decide the Kafka design with Omar (message schema goes in `common/` via its own PR).
3. Streaming ingest (replay producer into Kafka).

## Workflow reminders
- One task per branch from the latest `main`, named like `feat/ml-tfidf-features`.
- Only edit your own folder. Squash merge; **mo is the only approver** and merges.
- Ask before adding dependencies, bumping versions or adding docker-compose services.
- Full rules: [`AGENTS.md`](../AGENTS.md), [`CONTRIBUTING.md`](../CONTRIBUTING.md).
