"""Check AIA exports using the same completeness test as the paired data builder."""

import argparse
from collections import Counter
import json
from pathlib import Path

from aia.preprocess import find_aia_cache


def check_aia_cache_completeness(aia_download_dir, timestamp_json=None):
    root = Path(aia_download_dir)
    if not root.is_dir():
        raise FileNotFoundError(root)

    complete = set()
    incomplete = []
    counts = Counter()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        for scan in sorted(folder.iterdir()):
            if not scan.is_dir() or scan.name.startswith("."):
                continue
            key = f"{folder.name}/{scan.name}"
            if find_aia_cache(folder.name, scan.name, root):
                complete.add(key)
                counts[scan.name[:4]] += 1
            else:
                incomplete.append(key)

    print(f"Complete scans {len(complete)}, incomplete or empty {len(incomplete)}")
    for year, count in sorted(counts.items()):
        print(f"{year}  {count} complete")
    for key in incomplete[:20]:
        print(f"Incomplete  {key}")

    if timestamp_json:
        with open(timestamp_json) as stream:
            records = json.load(stream)["timestamps"]
        expected = {f"{t['fits_folder']}/{t['subfolder']}" for t in records}
        missing = expected - complete
        print(f"Expected {len(expected)}, missing {len(missing)}, extra {len(complete - expected)}")
        for key in sorted(missing)[:20]:
            print(f"Missing  {key}")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aia_download_dir", required=True)
    parser.add_argument("--timestamp_json", help="List produced by aia.generate_download_list")
    args = parser.parse_args()
    check_aia_cache_completeness(args.aia_download_dir, args.timestamp_json)


if __name__ == "__main__":
    main()
