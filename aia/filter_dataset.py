"""Filter paired scans and save the rectangular region available for training crops."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from common.files import atomic_path

# These observations were excluded from the published MAGiDiff split.
EXCLUDED = (
    "20170715_155424.fits/20170715_163600",
    "20170715_155424.fits/20170715_162400",
    "20180427_071005.fits/20180427_073600",
)
BORDER = 107


def valid_region(directory, size):
    if any(identifier in directory for identifier in EXCLUDED):
        return None
    files = list(Path(directory).glob("*_paired.npz"))
    if len(files) != 1:
        return None
    with np.load(files[0]) as sample:
        aia = sample["aia_data"]
        if np.max(aia) < 20 or np.isnan(aia).any():
            return None
        height, width = sample["hinode_data"].shape[:2]

    if min(height, width) < size + 2 * BORDER:
        return None
    # The loader expects row and column bounds with exclusive upper endpoints.
    return BORDER, BORDER, height - BORDER, width - BORDER


def filter_split(source, destination, size):
    folders = []
    regions = []
    for directory in np.load(source):
        try:
            region = valid_region(directory, size)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            print(f"Skipping {directory} ({error})")
            continue
        if region is not None:
            folders.append(directory)
            regions.append(region)

    with atomic_path(destination) as temporary:
        np.savez(temporary, DATA=np.asarray(folders, dtype=str),
                 REGION=np.asarray(regions, dtype=np.int64).reshape(-1, 4))
    print(f"{destination.name} contains {len(folders)} scans")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--crop_size", type=int, default=256)
    args = parser.parse_args()
    if args.crop_size < 1:
        parser.error("--crop_size must be positive")
    for split in ("TRAIN", "VAL", "TEST"):
        filter_split(args.input_dir / f"{split}_DATA.npy",
                     args.output_dir / f"{split}_DATA.npz", args.crop_size)


if __name__ == "__main__":
    main()
