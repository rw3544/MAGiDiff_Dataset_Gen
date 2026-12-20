"""Split reprojected EUVI or SUVI observations and filter for valid crop centres."""

import argparse
import os
import re
import numpy as np
import h5py
from glob import glob
from scipy.ndimage import minimum_filter, maximum_filter

from common.files import atomic_path


# Instrument-specific HDF5 dataset name for the EUV cube
EUV_KEYS = {
    "suvi":   "suvi_cube",
    "stereo": "stereo_cube",
}

# Glob patterns to discover files
H5_PATTERNS = {
    "suvi":   "*_suvi_hmi.h5",
    "stereo": "*_stereo_hmi.h5",
}

# Regex patterns to extract (year, month) from filenames
TIMESTAMP_RE = {
    "suvi":   re.compile(r"(\d{4})(\d{2})\d{2}_\d{6}_suvi_hmi\.h5$"),
    "stereo": re.compile(r"(\d{4})(\d{2})\d{2}_\d{6}_stereo_hmi\.h5$"),
}


def parse_year_month(h5_path, instrument):
    """Extract (year, month) ints from an HDF5 filename, or (None, None)."""
    m = TIMESTAMP_RE[instrument].search(os.path.basename(h5_path))
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def split_files(h5_files, instrument, val_years, test_years,
                val_months=None, test_months=None, discard_gap=False):
    """
    Assign each HDF5 path to train / val / test.

    Priority: test > val > train.
    Months outside the validation window stay in training. Months outside
    the test window go to validation unless discard_gap is enabled.
    """
    splits = {"TRAIN": [], "VAL": [], "TEST": []}
    discarded = []

    for f in h5_files:
        year, month = parse_year_month(f, instrument)
        if year is None:
            print(f"  [WARN] Cannot parse timestamp: {os.path.basename(f)}")
            continue

        if year in test_years:
            if test_months and month not in test_months:
                if discard_gap:
                    discarded.append(f)
                else:
                    splits["VAL"].append(f)
            else:
                splits["TEST"].append(f)
        elif year in val_years:
            if val_months and month not in val_months:
                splits["TRAIN"].append(f)
            else:
                splits["VAL"].append(f)
        else:
            splits["TRAIN"].append(f)

    return splits, discarded


def compute_safe_crop_mask(train_mask, reproj_boundary, crop_size):
    """Compute the mask of pixels that can serve as valid crop centres.

    A pixel is a valid centre when:
      1. The full crop_size x crop_size window around it lies within the
         eroded train_mask (so the crop is entirely on-disk with finite
         magnetogram).
      2. The crop window does not overlap any reproj_boundary pixel (the
         HMI far-side gap).

    Parameters
    ----------
    train_mask : ndarray (H, W), uint8 or bool
        1 where on-disk AND all magnetogram components are finite.
    reproj_boundary : ndarray (H, W), uint8 or bool
        1 where on-disk EUV but HMI is NaN (far-side gap).
    crop_size : int
        Side length of the square training crop (e.g. 256).

    Returns
    -------
    safe_mask : ndarray of bool (H, W)
        True at every pixel that is a valid crop centre.
    """
    eroded = minimum_filter(
        train_mask.astype(np.float32), size=crop_size,
        mode='constant', cval=0.0
    ) > 0

    exclusion = maximum_filter(
        reproj_boundary.astype(np.float32), size=crop_size
    ) > 0

    safe_mask = eroded & ~exclusion
    return safe_mask


def filter_h5(h5_path, euv_key, crop_size, check_quality):
    """
    Validate a single reprojected HDF5 file.

    Uses downsampled maps (train_mask_ds, reproj_boundary_ds) for fast
    crop-centre validation, avoiding full-resolution reads.

    Returns True on success or False on rejection.
    """
    try:
        f = h5py.File(h5_path, 'r')
    except Exception as e:
        print(f"  [SKIP] Cannot load {h5_path}: {e}")
        return False

    try:
        # Prefer downsampled maps (fast); fall back to full-res if absent
        if 'train_mask_ds' in f:
            train_mask = f['train_mask_ds'][:]
            reproj_boundary = f['reproj_boundary_ds'][:]
            ds_factor = int(f.attrs.get('ds_factor', 4))
            eff_crop_size = max(1, crop_size // ds_factor)
        else:
            train_mask = f['train_mask'][:]
            reproj_boundary = f['reproj_boundary'][:]
            eff_crop_size = crop_size

        safe_mask = compute_safe_crop_mask(train_mask, reproj_boundary, eff_crop_size)
        if not safe_mask.any():
            print(f"  [SKIP] No valid crop centres in {os.path.basename(h5_path)} "
                  f"(crop_size={crop_size})")
            return False

        if check_quality:
            if euv_key not in f:
                print(f"  [SKIP] Missing EUV key '{euv_key}' in {os.path.basename(h5_path)}")
                return False
            # Read only a small central crop to check quality (avoid full read)
            dset = f[euv_key]
            C, H, W = dset.shape
            cy, cx = H // 2, W // 2
            s = min(256, H, W)
            euv_patch = dset[:, cy - s//2:cy + s//2, cx - s//2:cx + s//2]
            if np.isnan(euv_patch).any():
                print(f"  [SKIP] NaN in central EUV patch of {os.path.basename(h5_path)}")
                return False
            if euv_patch.size > 0 and np.max(euv_patch) < 1.0:
                print(f"  [SKIP] All-zero EUV data in {os.path.basename(h5_path)}")
                return False
    except (KeyError, ValueError, OSError) as error:
        print(f"Skipping invalid sample {h5_path} ({error})")
        return False
    finally:
        f.close()

    return True


def filter_and_save(file_list, output_path, euv_key, crop_size, check_quality, split_name):
    """Filter a list of HDF5 paths, save valid ones to a manifest."""
    valid_paths = []
    for h5_path in file_list:
        if filter_h5(h5_path, euv_key, crop_size, check_quality):
            valid_paths.append(os.path.realpath(h5_path))

    print(f"  {split_name}: {len(valid_paths)}/{len(file_list)} passed filtering")
    with atomic_path(output_path) as temporary:
        np.savez(temporary, DATA=np.asarray(valid_paths, dtype=str))
    print(f"  Saved: {output_path}")
    return len(valid_paths)


def main():
    parser = argparse.ArgumentParser(
        description="Split + filter reprojected HDF5 files → TRAIN/VAL/TEST manifest .npz"
    )
    parser.add_argument(
        "--h5_dir", type=str, required=True,
        help="Directory containing reprojected *_{instrument}_hmi.h5 files",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for TRAIN_DATA.npz / VAL_DATA.npz / TEST_DATA.npz",
    )
    parser.add_argument(
        "--instrument", type=str, required=True,
        choices=["suvi", "stereo"],
        help="Instrument type: 'suvi' or 'stereo'",
    )
    parser.add_argument(
        "--val_years", type=int, nargs="+", default=[2024],
        help="Years assigned to validation (default: 2024)",
    )
    parser.add_argument(
        "--test_years", type=int, nargs="+", default=[2025],
        help="Years assigned to test (default: 2025)",
    )
    parser.add_argument(
        "--val_months", type=int, nargs="*", default=None,
        help="Optional: months within val_years for val. "
             "Other months go to train.",
    )
    parser.add_argument(
        "--test_months", type=int, nargs="*", default=None,
        help="Optional: months within test_years for test. "
             "Others go to val (or discarded with --discard_gap).",
    )
    parser.add_argument(
        "--discard_gap", action="store_true",
        help="Discard months outside the test window in test years.",
    )
    parser.add_argument(
        "--crop_size", type=int, default=256,
        help="Training crop size; samples with no valid crop centres are "
             "rejected (default: 256)",
    )
    parser.add_argument(
        "--no_quality_check", action="store_true",
        help="Skip NaN and all-zero EUV checks (faster)",
    )
    args = parser.parse_args()

    if args.crop_size < 1:
        parser.error("--crop_size must be positive")
    if any(m not in range(1, 13) for m in (args.val_months or []) + (args.test_months or [])):
        parser.error("Months must be between 1 and 12")
    instrument = args.instrument
    check_quality = not args.no_quality_check
    val_years  = set(args.val_years)
    test_years = set(args.test_years)
    val_months  = set(args.val_months)  if args.val_months  else None
    test_months = set(args.test_months) if args.test_months else None

    # --- Discover files ---
    pattern = H5_PATTERNS[instrument]
    h5_files = sorted(glob(os.path.join(args.h5_dir, pattern)))
    # A combined GOES split can include files in separate satellite directories.
    if instrument == "suvi":
        for satellite in ("g16", "g18"):
            h5_files.extend(sorted(glob(os.path.join(args.h5_dir, satellite, pattern))))
    if not h5_files:
        raise FileNotFoundError(f"No {pattern} files found in {args.h5_dir}")

    print(f"Found {len(h5_files)} {pattern} files in {args.h5_dir}")
    print(f"Settings: instrument={instrument}, crop_size={args.crop_size}, "
          f"check_quality={check_quality}")
    print(f"  val_years={sorted(val_years)}, test_years={sorted(test_years)}")
    if val_months:
        print(f"  val_months={sorted(val_months)}")
    if test_months:
        print(f"  test_months={sorted(test_months)}")
    if args.discard_gap:
        print(f"  discard_gap: ON")

    # --- Split by year/month ---
    splits, discarded = split_files(
        h5_files, instrument, val_years, test_years,
        val_months=val_months, test_months=test_months,
        discard_gap=args.discard_gap,
    )

    print(f"\nSplit summary:")
    for k in ("TRAIN", "VAL", "TEST"):
        print(f"  {k}: {len(splits[k])}")
    print(f"  discarded: {len(discarded)}")

    # --- Filter and save each split ---
    euv_key = EUV_KEYS[instrument]
    os.makedirs(args.output_dir, exist_ok=True)

    for split_name in ("TRAIN", "VAL", "TEST"):
        output_path = os.path.join(args.output_dir, f"{split_name}_DATA.npz")
        print(f"\n{'='*60}")
        print(f"Processing {split_name} ({len(splits[split_name])} files) ...")
        print(f"{'='*60}")
        filter_and_save(
            splits[split_name], output_path, euv_key,
            args.crop_size, check_quality, split_name,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
