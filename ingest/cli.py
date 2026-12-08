"""Small command line helpers shared by the ingest entry points."""

from __future__ import annotations

import argparse

from common.labels import Source


def parse_sources(argv: list[str] | None, description: str) -> list[Source]:
    """Parse optional source names; no names means every source.

    Uses ``type=Source`` instead of ``choices``: on Python 3.11, ``nargs="*"`` with
    ``choices`` rejects an empty list, so running without arguments failed.
    """
    parser = argparse.ArgumentParser(description=description)
    names = ", ".join(s.value for s in Source)
    parser.add_argument("sources", nargs="*", type=Source, metavar="SOURCE", help=names)
    return parser.parse_args(argv).sources or list(Source)
