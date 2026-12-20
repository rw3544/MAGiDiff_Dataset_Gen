"""Build a stack of co-registered EUV channels for each entry in the download CSV."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def bilinear_upsample_div32(img, scale_factor):
    """
    Bilinearly upsample a numpy/torch array (C, H, W) or (H, W) while
    ensuring the output height/width are divisible by 32.

    Returns:
        upsampled array, (new_h, new_w)
    """
    is_numpy = isinstance(img, np.ndarray)
    if is_numpy:
        img = torch.from_numpy(img)

    if img.ndim == 2:
        img = img.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        unbatch = True
        squeeze_channel = True
    elif img.ndim == 3:
        img = img.unsqueeze(0)  # [1,C,H,W]
        unbatch = True
        squeeze_channel = False
    else:
        unbatch = False
        squeeze_channel = False

    orig_h, orig_w = img.shape[2], img.shape[3]
    new_h = int(orig_h * scale_factor)
    new_w = int(orig_w * scale_factor)
    new_h = ((new_h + 31) // 32) * 32
    new_w = ((new_w + 31) // 32) * 32

    upsampled = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)

    if unbatch:
        upsampled = upsampled.squeeze(0)
    if squeeze_channel:
        upsampled = upsampled.squeeze(0)

    if is_numpy:
        upsampled = upsampled.cpu().numpy()

    return upsampled, (new_h, new_w)


def update_wcs_header_for_upsample(header, scale_y, scale_x):
    """
    Update WCS for an upsample by (scale_y, scale_x) that preserves pixel-center alignment.

    Correct for FITS pixel-center convention:
      CRPIX_new = (CRPIX_old - 0.5) * scale + 0.5

    Correct for rotation/shear (FITS standard: CD = diag(CDELT) @ PC):
      CD_new = CD_old @ inv(diag(scale_x, scale_y))
    """
    w = WCS(header)

    sx, sy = float(scale_x), float(scale_y)

    # --- CRPIX: center-aware
    w.wcs.crpix[0] = (w.wcs.crpix[0] - 0.5) * sx + 0.5
    w.wcs.crpix[1] = (w.wcs.crpix[1] - 0.5) * sy + 0.5

    # --- Linear part: handle 2D and 3D WCS consistently.
    # Build full CD matrix: CD = diag(CDELT) @ PC  (FITS WCS standard).
    # Modify only celestial 2x2 block, preserve other axes.
    pc_full = w.wcs.get_pc()
    cdelt_full = np.array(w.wcs.cdelt, dtype=float)
    n_axes = cdelt_full.size
    M_full = np.diag(cdelt_full) @ pc_full

    S_inv_2d = np.diag([1.0 / sx, 1.0 / sy])
    M_xy = M_full[:2, :2] @ S_inv_2d

    # Decompose back into diag(CDELT) @ PC using row norms.
    # Row j of CD = CDELT[j] * PC[j, :], so |CDELT[j]| = ||row j||.
    row_norms = np.array([
        np.hypot(M_xy[0, 0], M_xy[0, 1]),
        np.hypot(M_xy[1, 0], M_xy[1, 1]),
    ])
    eps = np.finfo(float).eps
    row_norms = np.where(row_norms == 0.0, eps, row_norms)

    signs = np.sign(cdelt_full[:2])
    signs[signs == 0.0] = 1.0
    cdelt_full[:2] = signs * row_norms

    M_full[:2, :2] = M_xy
    pc_new_full = np.zeros((n_axes, n_axes), dtype=float)
    for axis_idx in range(n_axes):
        pc_new_full[axis_idx, :] = M_full[axis_idx, :] / cdelt_full[axis_idx]

    w.wcs.cdelt = cdelt_full
    w.wcs.pc = pc_new_full

    updated = w.to_header(relax=True)

    # to_header() converts CUNIT from arcsec to deg and CRVAL/CDELT accordingly.
    # Restore the original units and reference values from the input header.
    for k in ("CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2"):
        if k in header:
            updated[k] = header[k]
    # Restore CDELT in original units (arcsec) — recompute from the updated
    # degree values that to_header() wrote.
    for i, k in enumerate(("CDELT1", "CDELT2")):
        if k in header:
            # to_header() wrote cdelt in degrees; convert back to original unit
            orig_unit = str(header.get(f"CUNIT{i+1}", "deg")).strip().lower()
            if orig_unit == "arcsec":
                updated[k] = updated[k] * 3600.0
            # else: already in the right unit (deg)

    # Update NAXIS sizes if present
    if "NAXIS1" in header:
        updated["NAXIS1"] = int(round(header["NAXIS1"] * sx))
    if "NAXIS2" in header:
        updated["NAXIS2"] = int(round(header["NAXIS2"] * sy))
    if "NAXIS" in header:
        updated["NAXIS"] = header["NAXIS"]

    # If you truly have a 3rd axis WCS and did NOT resample it, keep it verbatim
    for k in ("CTYPE3","CUNIT3","CRVAL3","CDELT3","CRPIX3","NAXIS3",
              "CD3_3","PC3_3","PC1_3","PC2_3","PC3_1","PC3_2"):
        if k in header:
            updated[k] = header[k]

    # Preserve solar observer metadata that WCS.to_header() drops or
    # overwrites.  Use unconditional overwrite so the original values win.
    for k in ("HGLN_OBS", "HGLT_OBS", "DSUN_OBS", "RSUN_OBS", "RSUN_REF",
              "CRLN_OBS", "CRLT_OBS", "DATE-OBS", "DATE_OBS",
              "TELESCOP", "INSTRUME", "DETECTOR", "OBSRVTRY", "WAVELNTH", "WAVEUNIT"):
        if k in header:
            updated[k] = header[k]

    return updated


def _worker(process_timestamp, instrument, timestamp, entry, args):
    destination = Path(args.output_dir) / f"{timestamp}_{instrument}_cube_upsampled.fits"
    lock = destination.with_suffix(".lock")
    try:
        lock.mkdir()
    except FileExistsError:
        return
    try:
        if not destination.exists():
            process_timestamp(timestamp, args.data_dir, args.output_dir, entry, args.scale_factor)
    finally:
        lock.rmdir()


def build_cubes(instrument, scale_factor, process_timestamp):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True, help="Folder containing timestamp_to_file_mapping.csv")
    parser.add_argument("--output_dir", required=True, help="Destination for the upsampled FITS cubes")
    parser.add_argument("--scale_factor", type=float, default=scale_factor,
                        help="Bilinear upsampling factor (default %(default)s)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.scale_factor <= 0:
        parser.error("Workers and scale factor must be positive")

    table = pd.read_csv(Path(args.data_dir) / "timestamp_to_file_mapping.csv", dtype={"t_ref": str})
    table = table.set_index("t_ref", verify_integrity=True).sort_index()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(_worker, process_timestamp, instrument, timestamp, row.to_dict(), args): timestamp
            for timestamp, row in table.iterrows()
        }
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                print(f"Failed {jobs[job]} ({error})")
                failures += 1
    if failures:
        raise SystemExit(f"{failures} of {len(jobs)} cubes failed")
