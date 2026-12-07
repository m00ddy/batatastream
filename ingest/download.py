"""Download the five source datasets from Hugging Face into the raw zone.

Uses only the standard library: the Hugging Face dataset viewer already serves every
public or gated dataset as Parquet, so we list those files and fetch them as-is.

Layout written: ``raw/<source>/<config>/<split>/<NNNN>.parquet`` (WildJailbreak, whose
Parquet export may be missing, falls back to its original TSV file).

Gated datasets (WildJailbreak, Qualifire) need ``HF_TOKEN`` in the environment and the
terms accepted once on each dataset page while logged in.

Usage::

    python -m ingest.download            # all sources
    python -m ingest.download jbb qualifire
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from common.labels import Source
from common.paths import zone_path

log = logging.getLogger(__name__)

VIEWER_API = "https://datasets-server.huggingface.co/parquet?dataset="
HUB = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class HfDataset:
    """Which Hugging Face repo and configs to fetch for one source."""

    repo: str
    configs: tuple[str, ...] = ()  # empty: every config the repo has
    # (config, split, path in the repo): used when the viewer has no Parquet export.
    fallback_files: tuple[tuple[str, str, str], ...] = field(default=())


DATASETS: dict[Source, HfDataset] = {
    Source.JBB: HfDataset("JailbreakBench/JBB-Behaviors", ("behaviors",)),
    Source.WILDJAILBREAK: HfDataset(
        "allenai/wildjailbreak", ("train",), (("train", "train", "train/train.tsv"),)
    ),
    Source.IN_THE_WILD: HfDataset(
        "TrustAIRLab/in-the-wild-jailbreak-prompts",
        ("jailbreak_2023_12_25", "regular_2023_12_25"),
    ),
    Source.JAYAVIBHAV: HfDataset("jayavibhav/prompt-injection-safety"),
    Source.QUALIFIRE: HfDataset("rogue-security/prompt-injections-benchmark"),
}


def _get(url: str, token: str | None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=120)


def list_parquet_files(repo: str, token: str | None) -> list[dict]:
    """Return the viewer's Parquet file entries (dicts with config, split, url, filename)."""
    with _get(VIEWER_API + urllib.parse.quote(repo, safe=""), token) as resp:
        body = json.load(resp)
    if body.get("partial"):
        log.warning("%s: Parquet export is partial (dataset over 5 GB)", repo)
    return body.get("parquet_files", [])


def plan_downloads(spec: HfDataset, entries: list[dict]) -> list[tuple[str, str, str]]:
    """Pick (url, config, split/filename) for the configs we want.

    Falls back to ``spec.fallback_files`` when the export has none of our configs.
    """
    picked = [
        (e["url"], e["config"], f"{e['split']}/{e['filename']}")
        for e in entries
        if not spec.configs or e["config"] in spec.configs
    ]
    if picked:
        return picked
    return [
        (f"{HUB}/{spec.repo}/resolve/main/{path}", cfg, f"{split}/{Path(path).name}")
        for cfg, split, path in spec.fallback_files
    ]


def download_source(source: Source, raw_root: Path, token: str | None) -> list[Path]:
    """Download one source into ``raw_root/<source>/``; skip files that already exist."""
    spec = DATASETS[source]
    try:
        entries = list_parquet_files(spec.repo, token)
    except urllib.error.HTTPError as err:
        log.warning("%s: viewer API returned %s, trying fallback files", spec.repo, err.code)
        entries = []
    plan = plan_downloads(spec, entries)
    if not plan:
        raise RuntimeError(f"{spec.repo}: nothing to download for configs {spec.configs}")
    written = []
    for url, config, rel in plan:
        dest = raw_root / source.value / config / rel
        if dest.exists():
            log.info("skip %s (exists)", dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with _get(url, token) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.rename(dest)
            log.info("wrote %s", dest)
        written.append(dest)
    return written


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Download source datasets to the raw zone.")
    parser.add_argument("sources", nargs="*", choices=[s.value for s in Source])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    token = os.environ.get("HF_TOKEN") or None
    for name in args.sources or [s.value for s in Source]:
        download_source(Source(name), zone_path("raw"), token)


if __name__ == "__main__":
    main()
