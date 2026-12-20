"""Select the original MAGiDiff observations from locally filtered manifests."""

import argparse
from pathlib import Path

import numpy as np

from common.files import atomic_path


REFERENCES = Path(__file__).resolve().parents[1] / "helpers" / "splits"
# AIA includes disk/pole, raster and scan. GOES includes the satellite folder.
PATH_PARTS = {"aia": 3, "stereo": 1, "goes": 2}


def select_split(dataset, split, candidates, reference):
    paths = candidates["DATA"]
    if paths.ndim != 1 or paths.dtype.kind != "U":
        raise ValueError(f"{split} DATA must be a one-dimensional list of paths")
    positions = {}
    for index, path in enumerate(paths):
        name = "/".join(Path(path).parts[-PATH_PARTS[dataset]:])
        if name in positions:
            raise ValueError(f"{split} has duplicate observation {name}")
        positions[name] = index

    expected = reference[split].tolist()
    missing = [name for name in expected if name not in positions]
    if missing:
        raise ValueError(
            f"{split} is missing {len(missing)} of {len(expected)} reference observations. "
            f"First missing paths: {', '.join(missing[:5])}. "
            "Check the pair folders and filtering log."
        )

    order = [positions[name] for name in expected]
    selected = {"DATA": paths[order]}
    for path in selected["DATA"]:
        pair = Path(path)
        if dataset == "aia":
            pair = pair / f"{pair.name}_paired.npz"
        if not pair.is_file():
            raise ValueError(f"{split} cannot find {pair}. Rebuild the candidate lists after moving data.")
    if dataset == "aia":
        regions = candidates["REGION"]
        if regions.shape != (len(paths), 4):
            raise ValueError(f"{split} has an unexpected REGION shape {regions.shape}")
        regions = regions[order]
        original = reference[f"{split}_REGION"]
        changed = np.flatnonzero(np.any(regions != original, axis=1))
        if changed.size:
            raise ValueError(f"{split} crop bounds differ for {expected[changed[0]]}")
        selected["REGION"] = regions
    print(f"{split} matched {len(order)} observations, excluded {len(paths) - len(order)} extra")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PATH_PARTS, required=True)
    parser.add_argument("--input_dir", type=Path, required=True, help="Filtered candidate lists")
    parser.add_argument("--output_dir", type=Path, required=True, help="Reproduced lists")
    args = parser.parse_args()
    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Use a separate output folder to preserve the candidate lists")

    # Check all three splits before publishing any of them.
    outputs = {}
    try:
        with np.load(REFERENCES / f"{args.dataset}.npz") as reference:
            for split in ("TRAIN", "VAL", "TEST"):
                filename = f"{split}_DATA.npz"
                with np.load(args.input_dir / filename) as candidates:
                    outputs[filename] = select_split(args.dataset, split, candidates, reference)
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"No lists written. {error}") from error

    for filename, arrays in outputs.items():
        with atomic_path(args.output_dir / filename) as temporary:
            np.savez(temporary, **arrays)
    print(f"Saved all three lists in {args.output_dir}")


if __name__ == "__main__":
    main()
