#!/usr/bin/env python3
"""
Reorganize HMI Stokes FITS files by year.

Given an `output_dir` containing downloaded HMI Stokes files (possibly nested
under timestamp folders), this script finds I/Q/U/V FITS files and moves them
into year folders:

    output_dir/
      2022/
        hmi.S_720s.20220101_000000_TAI.3.I0.fits
        hmi.S_720s.20220101_000000_TAI.3.Q0.fits
        ...
      2023/
      2024/

Usage:
    python -m hmi.group_by_year --output_dir data/hmi
    python -m hmi.group_by_year --output_dir data/hmi --dry_run
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

SEGMENTS = {"I", "Q", "U", "V"}

# Example filenames:
# hmi.s_720s.20220121_000000_TAI.3.I0.fits
# hmi.s_720s.20220121_000000_TAI.3.Q5.fits
#                            ^ year captured from timestamp
HMI_NAME_RE = re.compile(
    r"\.([12]\d{3})\d{4}_\d{6}_TAI\.(?:\d+\.)?([IQUV])[0-5]\.fits$",
    re.IGNORECASE,
)


def parse_year_and_segment(file_name: str) -> tuple[str, str] | tuple[None, None]:
    """Extract (year, segment) from HMI Stokes filename, else (None, None)."""
    match = HMI_NAME_RE.search(file_name)
    if not match:
        return None, None
    year, seg = match.group(1), match.group(2).upper()
    if seg not in SEGMENTS:
        return None, None
    return year, seg


def unique_destination(path: Path) -> Path:
    """Return a non-conflicting destination path if `path` already exists."""
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    idx = 1
    while True:
        candidate = parent / f"{stem}__dup{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def group_by_year(output_dir: Path, dry_run: bool = False) -> None:
    """Move I/Q/U/V FITS files under `output_dir` into year folders."""
    output_dir = output_dir.resolve()
    if not output_dir.exists() or not output_dir.is_dir():
        raise NotADirectoryError(f"Invalid output_dir: {output_dir}")

    moved = 0
    skipped = 0

    # Collect first, then move. This avoids walk-state issues while moving files.
    candidates: list[Path] = []
    for root, _, files in os.walk(output_dir):
        root_path = Path(root)

        # Do not scan already-grouped year folders as source locations.
        # This prevents reprocessing if script is run multiple times.
        if root_path.parent == output_dir and re.fullmatch(r"[12]\d{3}", root_path.name):
            continue

        for fname in files:
            if not fname.lower().endswith(".fits"):
                continue
            year, seg = parse_year_and_segment(fname)
            if year is None or seg is None:
                continue
            candidates.append(root_path / fname)

    for src in candidates:
        year, _ = parse_year_and_segment(src.name)
        if year is None:
            skipped += 1
            continue

        year_dir = output_dir / year
        dst = year_dir / src.name

        # Skip if already in correct year folder
        if src.parent == year_dir:
            skipped += 1
            continue

        if not dry_run:
            year_dir.mkdir(parents=True, exist_ok=True)
            dst = unique_destination(dst)
            shutil.move(str(src), str(dst))

        moved += 1

    # Leave unrelated directories intact, including empty ones.
    if not dry_run:
        for folder in {src.parent for src in candidates}:
            if re.fullmatch(r"\d{8}_\d{6}", folder.name) and not any(folder.iterdir()):
                folder.rmdir()

    action = "Would move" if dry_run else "Moved"
    print(f"{action} {moved} FITS files into year folders under: {output_dir}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Group HMI Stokes I/Q/U/V FITS files by year under output_dir"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Root directory containing downloaded HMI Stokes FITS files",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Preview actions without moving files",
    )
    args = parser.parse_args()

    group_by_year(Path(args.output_dir), dry_run=args.dry_run)
