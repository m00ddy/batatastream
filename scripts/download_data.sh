#!/usr/bin/env bash
# Download all source datasets into $BATATA_DATA_DIR/raw, then normalise them into clean/.
# Needs HF_TOKEN for the gated sets (WildJailbreak, Qualifire); accept their terms on
# huggingface.co first. Usage: scripts/download_data.sh [source ...]
set -euo pipefail
cd "$(dirname "$0")/.."
python -m ingest.download "$@"
python -m ingest.normalize "$@"
