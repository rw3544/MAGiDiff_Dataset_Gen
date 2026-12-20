#!/usr/bin/env python3
"""
Compute per-timestamp quantile breakpoints from paired STEREO/AIA data.

For each calibration timestamp where both STEREO and AIA data exist,
computes the quantile breakpoints of log1p(max(0, x)) for on-disk pixels
independently for each channel pair:
    STEREO 171 <-> AIA 171
    STEREO 195 <-> AIA 193
    STEREO 304 <-> AIA 304

Output: raw_quantile_tables.npz

Usage:
    python -m stereo.cross_calibration.compute_quantiles \
        --timestamps data/calibration/calibration_timestamps.json \
        --stereo-dir /path/to/stereo_calibration_data \
        --aia-dir /path/to/aia_calibration_data \
        --output data/calibration/raw_quantile_tables.npz
"""

import argparse
from common.files import atomic_path
import json
import os
import warnings

import numpy as np
import sunpy.map


# Channel pairing: (STEREO wavelength, AIA wavelength, AIA NPZ key)
CHANNEL_PAIRS = [
    (171, 171, "aia_171"),
    (195, 193, "aia_193"),
    (304, 304, "aia_304"),
]

def compute_on_disk_mask_from_fits(fits_path):
    """Compute on-disk boolean mask from a FITS file using WCS metadata.

    Returns
    -------
    data : np.ndarray
        Image data.
    mask : np.ndarray (bool)
        True for on-disk pixels.
    """
    smap = sunpy.map.Map(fits_path)
    data = smap.data.astype(np.float32)

    # Compute radial distance from disk center in arcsec
    H, W = data.shape
    cx = smap.reference_pixel.x.value  # CRPIX (0-indexed)
    cy = smap.reference_pixel.y.value
    sx = smap.scale.axis1.value  # arcsec/pixel
    sy = smap.scale.axis2.value
    rsun = smap.rsun_obs.to("arcsec").value

    yy, xx = np.mgrid[0:H, 0:W]
    rho = np.sqrt(((xx - cx) * sx) ** 2 + ((yy - cy) * sy) ** 2) / rsun
    mask = rho < 1.0

    return data, mask


def compute_on_disk_mask_aia(data):
    """Simple on-disk mask for AIA 4096x4096 full-disk images.

    AIA images are centered and have a known plate scale.
    The solar radius is approximately 960 arcsec, plate scale ~0.6 arcsec/pix.
    """
    H, W = data.shape
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    # AIA plate scale: ~0.6 arcsec/pix, solar radius ~960 arcsec => ~1600 pixels
    # But the image was flipped 180° in processing, so center is still center
    yy, xx = np.mgrid[0:H, 0:W]
    r_pix = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    # Conservative radius: ~1550 pixels ensures we stay within the disk
    # even when apparent solar radius is smallest (~940" / 0.6"/px ≈ 1567px).
    # Excludes noisy limb pixels, which improves quantile stability.
    mask = (r_pix < 1550) & np.isfinite(data) & (data > 0)
    return mask


def compute_quantiles_for_timestamp(ts_str, aia_dir, stereo_mapping,
                                     n_quantiles=100, level1_dir=None):
    """Compute quantile breakpoints for a single timestamp.

    Parameters
    ----------
    ts_str : str
        Timestamp in YYYYMMDD_HHMMSS format.
    level1_dir : str, optional
        Directory containing calibrated SECCHI files.
    aia_dir : str
        Directory containing AIA NPZ files.
    stereo_mapping : dict
        Mapping from timestamp to {wavelength: fits_path}.
    n_quantiles : int
        Number of quantile intervals (101 breakpoints for n_quantiles=100).

    Returns
    -------
    stereo_q : np.ndarray (3, n_quantiles+1)
        STEREO log1p quantile breakpoints per channel.
    aia_q : np.ndarray (3, n_quantiles+1)
        AIA log1p quantile breakpoints per channel.
    """
    quantile_levels = np.linspace(0, 1, n_quantiles + 1)
    stereo_q = np.zeros((3, n_quantiles + 1), dtype=np.float32)
    aia_q = np.zeros((3, n_quantiles + 1), dtype=np.float32)

    # Load AIA NPZ
    aia_npz_path = os.path.join(aia_dir, f"aia_{ts_str}.npz")
    if not os.path.exists(aia_npz_path):
        return None, None
    with np.load(aia_npz_path) as aia_data:
        for ch_idx, (stereo_wav, aia_wav, aia_key) in enumerate(CHANNEL_PAIRS):
            # --- STEREO ---
            stereo_fits_path = stereo_mapping.get(ts_str, {}).get(str(stereo_wav))
            if stereo_fits_path is None:
                return None, None

            try:
                if level1_dir:
                    from stereo.preprocess import resolve_mapped_file

                    stereo_fits_path = resolve_mapped_file(stereo_fits_path, stereo_wav, level1_dir)
                stereo_data, stereo_mask = compute_on_disk_mask_from_fits(stereo_fits_path)
            except Exception as e:
                warnings.warn(f"[{ts_str}] Failed to load STEREO {stereo_wav}Å: {e}")
                return None, None

            stereo_ondisk = stereo_data[stereo_mask]
            if not stereo_ondisk.size:
                return None, None
            stereo_log1p = np.log1p(np.maximum(stereo_ondisk, 0))
            stereo_q[ch_idx] = np.quantile(stereo_log1p, quantile_levels)

            # --- AIA ---
            if aia_key not in aia_data:
                return None, None
            aia_img = aia_data[aia_key]
            aia_mask = compute_on_disk_mask_aia(aia_img)
            aia_ondisk = aia_img[aia_mask]
            if not aia_ondisk.size:
                return None, None
            aia_log1p = np.log1p(np.maximum(aia_ondisk, 0))
            aia_q[ch_idx] = np.quantile(aia_log1p, quantile_levels)

    return stereo_q, aia_q


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-timestamp quantile tables from paired STEREO/AIA data"
    )
    parser.add_argument("--timestamps",
                        default="data/calibration/calibration_timestamps.json")
    parser.add_argument("--stereo-dir", required=True,
                        help="Directory with STEREO FITS (+ stereo_calibration_mapping.json)")
    parser.add_argument("--level1-dir", help="Resolve the mapped EUVI filenames under the SECCHI output root")
    parser.add_argument("--aia-dir", required=True,
                        help="Directory with AIA NPZ files")
    parser.add_argument("--n-quantiles", type=int, default=100,
                        help="Number of quantile intervals")
    parser.add_argument("--output",
                        default="data/calibration/raw_quantile_tables.npz")
    args = parser.parse_args()

    with open(args.timestamps) as f:
        timestamps = json.load(f)

    # Load STEREO mapping
    stereo_mapping_path = os.path.join(args.stereo_dir,
                                        "stereo_calibration_mapping.json")
    if os.path.exists(stereo_mapping_path):
        with open(stereo_mapping_path) as f:
            stereo_mapping = json.load(f)
    else:
        raise FileNotFoundError(stereo_mapping_path)

    quantile_levels = np.linspace(0, 1, args.n_quantiles + 1)
    all_timestamps = []
    all_stereo_q = []
    all_aia_q = []

    n_total = len(timestamps)
    n_done = 0
    n_fail = 0

    for i, ts_str in enumerate(timestamps):
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{n_total}] Processing {ts_str} ... "
                  f"({n_done} done, {n_fail} failed)")

        sq, aq = compute_quantiles_for_timestamp(
            ts_str, args.aia_dir, stereo_mapping, args.n_quantiles, args.level1_dir,
        )

        if sq is not None and aq is not None:
            all_timestamps.append(ts_str)
            all_stereo_q.append(sq)
            all_aia_q.append(aq)
            n_done += 1
        else:
            n_fail += 1

    if n_done == 0:
        raise SystemExit("No valid timestamp pairs found")

    # Stack and save
    all_stereo_q = np.stack(all_stereo_q, axis=0)  # (N, 3, 101)
    all_aia_q = np.stack(all_aia_q, axis=0)          # (N, 3, 101)

    with atomic_path(args.output) as temporary:
        np.savez_compressed(
            temporary,
            timestamps=np.array(all_timestamps),
            quantile_levels=quantile_levels,
            stereo_quantiles=all_stereo_q,
            aia_quantiles=all_aia_q,
            channel_pairs=np.array([
                ["STEREO_171", "AIA_171"],
                ["STEREO_195", "AIA_193"],
                ["STEREO_304", "AIA_304"],
            ]),
        )

    print(f"\nDone: {n_done}/{n_total} timestamps processed ({n_fail} failed)")
    print(f"Output shape: stereo_quantiles={all_stereo_q.shape}, "
          f"aia_quantiles={all_aia_q.shape}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
