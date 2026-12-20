"""Estimate separate G16 and G18 log1p statistics from paired SUVI observations."""

import os
import argparse
import numpy as np
import h5py
from glob import glob

from common.files import atomic_path


WAVELENGTHS = [94, 131, 171, 195, 304]
N_CHANNELS = len(WAVELENGTHS)


def compute_norm_params(h5_files):
    """
    Compute per-channel log1p mean and std from a list of SUVI HDF5 files.

    Uses Welford's online algorithm with batch updates for speed.
    Only on-disk valid pixels (train_mask > 0) are included.
    """
    n = np.zeros(N_CHANNELS, dtype=np.int64)
    mean = np.zeros(N_CHANNELS, dtype=np.float64)
    M2 = np.zeros(N_CHANNELS, dtype=np.float64)

    for idx, h5_path in enumerate(h5_files):
        try:
            with h5py.File(h5_path, 'r') as f:
                suvi_cube = f['suvi_cube'][:]     # (5, H, W)
                train_mask = f['train_mask'][:]   # (H, W)

            valid = train_mask > 0

            for ch in range(N_CHANNELS):
                pixels = suvi_cube[ch][valid]
                pixels = pixels[np.isfinite(pixels)]
                pixels = np.maximum(pixels, 0.0)
                pixels = np.log1p(pixels)

                count = len(pixels)
                if count == 0:
                    continue

                # Welford batch update
                batch_mean = pixels.mean()
                batch_var = pixels.var()
                delta = batch_mean - mean[ch]
                new_n = n[ch] + count
                mean[ch] += delta * count / new_n
                M2[ch] += batch_var * count + delta ** 2 * n[ch] * count / new_n
                n[ch] = new_n

        except Exception as e:
            print(f"  [WARN] Error processing {os.path.basename(h5_path)}: {e}")
            continue

        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(h5_files)} files...")

    if np.any(n < 2):
        raise ValueError("Need two or more valid pixels per SUVI channel")
    std = np.sqrt(M2 / (n - 1))

    print(f"\n  Normalization parameters (log1p space):")
    for ch in range(N_CHANNELS):
        print(
            f"    {WAVELENGTHS[ch]:4d} A: "
            f"mean={mean[ch]:.4f}, std={std[ch]:.4f}, n={n[ch]}"
        )

    return mean.astype(np.float32), std.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-satellite SUVI log1p normalization parameters"
    )
    parser.add_argument(
        "--h5_dir", type=str, required=True,
        help="Root directory with *_suvi_hmi.h5 files (searches recursively)",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Destination for SUVI_norm_params_log1p_g16.npz and g18.npz",
    )
    parser.add_argument(
        "--reference_year", type=int, default=None,
        help="Use only samples from this year (optional)",
    )
    parser.add_argument(
        "--max_samples", type=int, default=750,
        help="Max number of files per satellite to use (default: 750)",
    )
    parser.add_argument(
        "--satellite", type=str, default=None, choices=["g16", "g18"],
        help="Compute for a single satellite only (default: both)",
    )
    args = parser.parse_args()

    # --- Discover files recursively ---
    all_h5 = sorted(glob(os.path.join(args.h5_dir, '**', '*_suvi_hmi.h5'),
                         recursive=True))
    if not all_h5:
        raise FileNotFoundError(
            f"No *_suvi_hmi.h5 files found in {args.h5_dir} (recursive)")
    print(f"Found {len(all_h5)} HDF5 files total")

    # The HDF5 satellite attribute survives moves and renamed data directories.
    sat_files = {}
    for path in all_h5:
        with h5py.File(path) as sample:
            sat = sample.attrs.get("satellite", os.path.basename(os.path.dirname(path)))
        if sat not in ("g16", "g18"):
            raise ValueError(f"Unknown satellite {sat} in {path}")
        sat_files.setdefault(sat, []).append(path)

    # Filter to requested satellite(s)
    if args.satellite:
        sat_files = {k: v for k, v in sat_files.items() if k == args.satellite}

    if not sat_files:
        raise ValueError(f"No files for {args.satellite} in {args.h5_dir}")
    for sat in sorted(sat_files):
        print(f"\n{'='*60}")
        print(f"  Satellite: {sat} ({len(sat_files[sat])} files)")
        print(f"{'='*60}")

        files = sat_files[sat]

        # Filter by year
        if args.reference_year is not None:
            year_str = str(args.reference_year)
            files = [f for f in files
                     if os.path.basename(f).startswith(year_str)]
            print(f"  After year filter ({args.reference_year}): {len(files)}")

        # Subsample
        if args.max_samples and len(files) > args.max_samples:
            idx = np.linspace(0, len(files) - 1, args.max_samples, dtype=int)
            files = [files[i] for i in idx]
            print(f"  Subsampled to {len(files)} files")

        if not files:
            raise ValueError(f"No files for {sat} in the requested year")
        mean, std = compute_norm_params(files)

        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir,
                                f"SUVI_norm_params_log1p_{sat}.npz")
        with atomic_path(out_path) as temporary:
            np.savez(temporary, mean=mean, std=std)
        print(f"  Wrote: {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
