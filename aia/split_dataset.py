"""
Preprocess V2 Dataset: Split train/val/test data

This script splits both disk and polar scans into training, validation, and test sets.
V2 dataset structure: base_dir/YYYYMMDD_HHMMSS.fits/YYYYMMDD_HHMMSS/YYYYMMDD_HHMMSS_paired.npz

Data split:
- Test:  All of 2016 and 2024
- Val:   First half of 2015 (<=201506) + Second half of 2017 (>201706)
         + First half of 2023 (<=202306)
- Excluded: Second half of 2015 + First half of 2017 + Second half of 2023
- Train: All remaining years

Output: Three .npy files containing lists of paths to each sample's subfolder.
"""

import argparse
from pathlib import Path

import numpy as np

from common.files import atomic_path


def split_for_month(month):
    """Keep a six-month gap between validation and the held-out test years."""
    year = month // 100
    if year in (2016, 2024):
        return 'TEST'
    if 201501 <= month <= 201506 or 201707 <= month <= 201712 or 202301 <= month <= 202306:
        return 'VAL'
    if year in (2015, 2017, 2023):
        return None
    return 'TRAIN'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--disk_dir', type=Path, required=True)
    parser.add_argument('--pole_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()

    splits = {"TRAIN": [], "VAL": [], "TEST": []}
    # Keep disk samples before polar samples to preserve legacy sample indices.
    for root in (args.disk_dir, args.pole_dir):
        for folder in sorted(root.resolve().iterdir()):
            if not folder.is_dir() or not folder.name[:6].isdigit():
                continue
            split = split_for_month(int(folder.name[:6]))
            if split is None:
                continue
            for scan in sorted(folder.iterdir()):
                if scan.is_dir() and not scan.name.startswith('.') and any(scan.glob('*_paired.npz')):
                    splits[split].append(str(scan))

    for split, paths in splits.items():
        with atomic_path(args.output_dir / f"{split}_DATA.npy") as temporary:
            np.save(temporary, np.asarray(paths, dtype=str))
        print(f"{split} {len(paths)}")


if __name__ == "__main__":
    main()
