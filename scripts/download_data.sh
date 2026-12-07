#!/usr/bin/env bash
# Download source datasets into $BATATA_DATA_DIR/raw, normalise into clean/, dedup into curated/.
# Needs HF_TOKEN for the gated sets (WildJailbreak, Qualifire); accept their terms on
# huggingface.co first. Usage: scripts/download_data.sh [source ...]
set -euo pipefail
cd "$(dirname "$0")/.."
python -m ingest.download "$@"
python -m ingest.normalize "$@"
python -m ingest.dedup
