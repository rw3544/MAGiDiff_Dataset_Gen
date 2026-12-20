"""Match SuperSynthIA component files and transform them to a solar image grid."""

import argparse
from datetime import timedelta
import os
import re

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
from sunpy.map import Map
from sunpy.map.header_helper import make_fitswcs_header


# Default maximum allowed time difference (seconds) between EUV cube and
# the matched HMI magnetogram.  Pairs that exceed this are skipped.
DEFAULT_MAX_DT_SEC = 15 * 60   # 15 minutes


def strip_3d_wcs(header):
    """Drop 3rd-axis WCS cards so SunPy treats the header as 2D."""
    header2d = header.copy()
    for key in (
        "NAXIS3",
        "CTYPE3",
        "CUNIT3",
        "CRVAL3",
        "CDELT3",
        "CRPIX3",
        "CD3_3",
        "PC3_3",
        "PC1_3",
        "PC2_3",
        "PC3_1",
        "PC3_2",
    ):
        if key in header2d:
            del header2d[key]
    header2d["NAXIS"] = 2
    return header2d


def make_reprojection_header(target_map):
    """
    Build a clean 2D helioprojective WCS header from a SunPy Map.

    Using make_fitswcs_header guarantees all solar observer metadata
    (HGLN_OBS, HGLT_OBS, DSUN_OBS, DATE-OBS, etc.) are correctly
    embedded, which is required for cross-observer reprojection
    (e.g., HMI/SDO -> STEREO grid).
    """
    observer = target_map.observer_coordinate
    shape = target_map.data.shape

    header = make_fitswcs_header(
        shape,
        SkyCoord(
            0 * u.arcsec,
            0 * u.arcsec,
            obstime=target_map.date,
            observer=observer,
            frame="helioprojective",
        ),
        reference_pixel=np.hstack([target_map.reference_pixel[0], target_map.reference_pixel[1]]),
        scale=u.Quantity(target_map.scale),
        rotation_matrix=target_map.wcs.wcs.get_pc(),
        instrument=target_map.instrument,
        wavelength=target_map.wavelength,
    )
    return header


def infer_component_name(path):
    fname = os.path.basename(path)
    match = re.search(r"\.(Br|Bp|Bt)\.fits$", fname, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()
    stem, _ = os.path.splitext(fname)
    return stem


def _candidate_hmi_path(comp_dir, candidate_dt, component):
    """Build the expected HMI filename for *candidate_dt* and check existence."""
    ts_str = candidate_dt.strftime("%Y%m%d_%H%M%S")
    fname = f"hmi.s_720s.{ts_str}_TAI.{component}.fits"
    path = os.path.join(comp_dir, fname)
    if os.path.isfile(path):
        return path
    return None


def find_nearest_hmi_file_direct(comp_dir, target_dt, component, max_dt_sec=DEFAULT_MAX_DT_SEC):
    """Look up the nearest HMI file by constructing candidate filenames.

    For the hourly selection used here, check the two nearest hour
    boundaries (floor & ceil).  Returns ``(path, delta_seconds)`` for the
    closest match within *max_dt_sec*, or ``(None, None)`` if no match.
    """
    floor_dt = target_dt.replace(minute=0, second=0, microsecond=0)
    ceil_dt = floor_dt + timedelta(hours=1)

    candidates = []
    for cand_dt in (floor_dt, ceil_dt):
        path = _candidate_hmi_path(comp_dir, cand_dt, component)
        if path is not None:
            delta = abs((cand_dt - target_dt).total_seconds())
            candidates.append((path, delta))

    if not candidates:
        return None, None

    best_path, best_delta = min(candidates, key=lambda x: x[1])
    if best_delta >= max_dt_sec:
        return None, best_delta
    return best_path, best_delta


def _finite_percentile_limits(data, p_low=1.0, p_high=99.0):
    finite = np.isfinite(data)
    if not np.any(finite):
        return 0.0, 1.0
    vals = data[finite]
    return tuple(np.percentile(vals, [p_low, p_high]))


def plot_reprojection_triptych(
    hmi_original_data,
    euv_data,
    hmi_reprojected_data,
    component_name,
    output_plot_path,
    dpi,
    instrument,
    individual_paths=None,
):
    import copy
    import matplotlib.pyplot as plt

    # Only the original HMI image needs a 180-degree rotation for display.
    hmi_original_disp = hmi_original_data[::-1, ::-1]

    # Symmetric limits from both low and high percentiles of both datasets
    orig_lo, orig_hi = _finite_percentile_limits(hmi_original_disp, 1.0, 99.0)
    repr_lo, repr_hi = _finite_percentile_limits(hmi_reprojected_data, 1.0, 99.0)
    hmi_abs_p99 = max(abs(orig_lo), abs(orig_hi), abs(repr_lo), abs(repr_hi))
    if hmi_abs_p99 == 0:
        hmi_abs_p99 = 1.0

    euv_vmin, euv_vmax = _finite_percentile_limits(euv_data, 1.0, 99.0)
    if euv_vmin == euv_vmax:
        euv_vmax = euv_vmin + 1.0

    # NaN shown as gray so missing data is clearly visible
    hmi_cmap = copy.copy(plt.cm.RdBu_r)
    hmi_cmap.set_bad(color="0.5")
    euv_cmap = copy.copy(plt.cm.plasma)
    euv_cmap.set_bad(color="0.5")

    # --- Save individual PNGs ---
    if individual_paths is not None:
        plt.imsave(
            individual_paths["hmi_original"],
            hmi_original_disp,
            vmin=-hmi_abs_p99, vmax=hmi_abs_p99,
            cmap=hmi_cmap,
        )
        plt.imsave(
            individual_paths["euv"],
            euv_data,
            vmin=euv_vmin, vmax=euv_vmax,
            cmap=euv_cmap,
        )
        plt.imsave(
            individual_paths["hmi_reprojected"],
            hmi_reprojected_data,
            vmin=-hmi_abs_p99, vmax=hmi_abs_p99,
            cmap=hmi_cmap,
        )

    # --- Triptych plot ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    im0 = axes[0].imshow(
        hmi_original_disp,
        interpolation="none",
        cmap=hmi_cmap,
        vmin=-hmi_abs_p99,
        vmax=hmi_abs_p99,
    )
    axes[0].set_title(f"Original HMI {component_name}")
    axes[0].set_xlabel("X [pix]")
    axes[0].set_ylabel("Y [pix]")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        euv_data,
        interpolation="none",
        cmap=euv_cmap,
        vmin=euv_vmin,
        vmax=euv_vmax,
    )
    axes[1].set_title(f"{instrument.upper()} 171 Å")
    axes[1].set_xlabel("X [pix]")
    axes[1].set_ylabel("Y [pix]")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(
        hmi_reprojected_data,
        interpolation="none",
        cmap=hmi_cmap,
        vmin=-hmi_abs_p99,
        vmax=hmi_abs_p99,
    )
    axes[2].set_title(f"Reprojected HMI {component_name}")
    axes[2].set_xlabel("X [pix]")
    axes[2].set_ylabel("Y [pix]")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.savefig(output_plot_path, dpi=dpi)
    plt.close(fig)


def reproject_one(hmi_path, target_header, algorithm, verbose=True, *, return_map=False):
    """Reproject one HMI component to the target grid.

    Set return_map to retain the source FITS metadata alongside the projection.
    """
    src_map = Map(hmi_path)
    if algorithm == "nearest-neighbor":
        reproj = src_map.reproject_to(target_header, algorithm="interpolation", order="nearest-neighbor")
    else:
        reproj = src_map.reproject_to(target_header, algorithm=algorithm)

    out_data = reproj.data.astype(np.float32, copy=False)

    n_total = out_data.size
    n_finite = np.count_nonzero(np.isfinite(out_data))
    comp = infer_component_name(hmi_path)
    if verbose:
        print(f"  {comp}: {n_finite}/{n_total} finite pixels ({100 * n_finite / n_total:.1f}%)")
        if n_finite > 0:
            finite_vals = out_data[np.isfinite(out_data)]
            print(f"    range: [{finite_vals.min():.2f}, {finite_vals.max():.2f}], "
                  f"mean: {finite_vals.mean():.2f}")
    if n_finite == 0:
        print(f"    WARNING: no finite pixels in reprojected {comp}!")

    return (src_map if return_map else src_map.data), out_data


def make_parser(instrument, *, batch=False):
    parser = argparse.ArgumentParser(description=f"Project magnetograms onto {instrument} cubes")
    if batch:
        parser.add_argument("--cube-dir", required=True)
        parser.add_argument("--hmi-base-dir", "--hmi-base-dirs", nargs="+", required=True,
                            help="SuperSynthIA root or per-year directories, e.g. SYIA_2022 SYIA_2023")
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--lock-timeout", type=float, default=60.0,
                            help="Reclaim locks older than this many minutes, or 0 to disable")
        parser.add_argument("--retry-failed", action="store_true")
        parser.add_argument("--dry-run", action="store_true")
    else:
        parser.add_argument("--cube-fits", required=True)
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--hmi-files", nargs=3, help="Explicit Br, Bp and Bt FITS paths")
        source.add_argument("--hmi-base-dir", help="SuperSynthIA component root")
    parser.add_argument("--hmi-dir-br", default="spDisambig_Br")
    parser.add_argument("--hmi-dir-bp", default="spDisambig_Bp")
    parser.add_argument("--hmi-dir-bt", default="spDisambig_Bt")
    parser.add_argument("--output-dir", required=True)
    if instrument == "suvi":
        parser.add_argument("--satellite", choices=["g16", "g18"], default="g16")
        parser.add_argument("--max-dt-sec", type=int, default=DEFAULT_MAX_DT_SEC,
                            help="Maximum time difference in seconds")
    else:
        parser.add_argument("--max-dt", type=float, default=DEFAULT_MAX_DT_SEC / 60,
                            help="Maximum time difference in minutes")
    parser.add_argument("--algorithm", default="interpolation",
                        choices=["interpolation", "nearest-neighbor", "adaptive"])
    parser.add_argument("--plot", action="store_true", help="Save reprojection diagnostics")
    parser.add_argument("--plot-dir", help="Defaults to the plots subdirectory of --output-dir")
    parser.add_argument("--plot-format", default="png", choices=["png", "pdf", "jpg"])
    parser.add_argument("--plot-dpi", type=int, default=300)
    parser.add_argument("--mu-threshold", type=float, default=0.0,
                        help="Minimum cosine of the heliocentric angle for the training mask")
    parser.add_argument("--field-scale", type=float, default=50.0,
                        help="Characteristic magnetic field for sampling weights, in gauss")
    parser.add_argument("--limb-margin", type=int, default=4,
                        help="Erode the on-disk mask by this many pixels for boundary detection")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(instrument=instrument)
    return parser
