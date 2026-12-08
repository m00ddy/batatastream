"""Where the Parquet zones live. Every folder reads paths from here, never hardcoded.

Layout under ``$BATATA_DATA_DIR`` (default ``./data``, which git ignores)::

    raw/<source>/          downloaded files as-is (whatever format the source ships)
    clean/                 PROMPT_SCHEMA rows after normalising and cleaning, before dedup
    curated/               PROMPT_SCHEMA rows after exact and near-duplicate removal,
                           partitioned by ``source``; this is what ml/ and serving/ read
"""

from __future__ import annotations

import os
from pathlib import Path

ZONES = ("raw", "clean", "curated")


def data_dir() -> Path:
    """Root data folder, from the ``BATATA_DATA_DIR`` env var (default ``./data``).

    An empty value counts as unset: ``.env.example`` ships ``BATATA_DATA_DIR=``, and
    ``Path("")`` would put the zones in the current folder, outside the git-ignored ``data/``.
    """
    return Path(os.environ.get("BATATA_DATA_DIR") or "data")


def zone_path(zone: str) -> Path:
    """Path of one zone (``raw``, ``clean`` or ``curated``)."""
    if zone not in ZONES:
        raise ValueError(f"unknown zone {zone!r}, expected one of {ZONES}")
    return data_dir() / zone
