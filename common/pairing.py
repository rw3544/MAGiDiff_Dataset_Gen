"""Pair one EUVI or SUVI cube with the three magnetic field components."""

from datetime import datetime
from pathlib import Path
import re

import numpy as np
from astropy.io import fits
from sunpy.map import Map

from common.geometry import (
    compute_latitude_map,
    compute_mu_map,
    compute_reproj_boundary_mask,
    compute_sample_weight,
)
from common.hdf5_utils import save_reprojected_h5
from common.reprojection import (
    find_nearest_hmi_file_direct,
    infer_component_name,
    make_parser,
    make_reprojection_header,
    plot_reprojection_triptych,
    reproject_one,
    strip_3d_wcs,
)

COMPONENTS = ("Bp", "Bt", "Br")
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
# Both instruments align to 171 Å, at different positions in their channel stacks.
WAVELENGTHS = {"stereo": (171, 195, 304), "suvi": (94, 131, 171, 195, 304)}


def output_path(output_dir, cube_fits):
    stem = Path(cube_fits).name.removesuffix("_cube_upsampled.fits")
    return Path(output_dir) / f"{stem}_hmi.h5"


def load_cube_target(path, instrument):
    """Read the 171 Å reference WCS, the full intensity cube and the disk mask."""
    extension = f"{instrument.upper()}_CUBE"
    wavelengths = WAVELENGTHS[instrument]
    with fits.open(path) as hdus:
        image = hdus[extension] if extension in hdus else hdus[1]
        if image.data is None or image.data.ndim != 3 or image.data.shape[0] != len(wavelengths):
            raise ValueError(f"Expected {len(wavelengths)} channels in {extension} in {path}")
        cube = image.data.astype(np.float32)
        target_map = Map(cube[wavelengths.index(171)], strip_3d_wcs(image.header))
        mask = None
        if "ON_DISK_MASK" in hdus and hdus["ON_DISK_MASK"].data is not None:
            mask = hdus["ON_DISK_MASK"].data.astype(np.uint8)
    return target_map, cube, mask


def component_paths(args, timestamp):
    """Match all components or skip the observation if an automatic match is missing."""
    if args.hmi_files:
        paths = {infer_component_name(path): path for path in args.hmi_files}
        if set(paths) != set(COMPONENTS):
            raise ValueError("--hmi-files requires exactly one Bp, Bt and Br FITS file")
        return paths

    when = datetime.strptime(timestamp, TIMESTAMP_FORMAT)
    max_seconds = args.max_dt_sec if args.instrument == "suvi" else args.max_dt * 60
    paths = {}
    for comp in COMPONENTS:
        folder = Path(args.hmi_base_dir) / getattr(args, f"hmi_dir_{comp.lower()}")
        path, _ = find_nearest_hmi_file_direct(folder, when, comp, max_seconds)
        if path is None:
            return None
        paths[comp] = path
    return paths


def _parse_optional_time(value, fmt=TIMESTAMP_FORMAT):
    """Explicit input paths may not carry a usable time label."""
    try:
        return datetime.strptime(value, fmt)
    except ValueError:
        return None


def _hmi_record_time(path, meta):
    """Use the actual HMI record time, including for renamed or linked FITS files."""
    record = str(meta.get("T_REC", ""))
    if record.endswith("_TAI"):
        when = _parse_optional_time(record[:19], "%Y.%m.%d_%H:%M:%S")
        if when is not None:
            return when
    match = re.search(r"(\d{8}_\d{6})_TAI\.", Path(path).name, re.IGNORECASE)
    return _parse_optional_time(match.group(1)) if match else None


def _match_attrs(timestamp, times):
    """Keep the matcher's absolute time difference, without a UTC/TAI conversion."""
    when = _parse_optional_time(timestamp)
    stamps = [t.strftime(TIMESTAMP_FORMAT) if t else "" for t in times]
    deltas = [abs((t - when).total_seconds()) if t and when else np.nan for t in times]
    if len(set(times)) == 1:
        return {"hmi_timestamp": stamps[0], "time_difference_seconds": deltas[0]}
    # Explicit inputs or a wide match window can mix times. Preserve Bp, Bt, Br order.
    return {
        "hmi_timestamp": np.asarray(stamps, dtype="S15"),
        "time_difference_seconds": np.asarray(deltas),
    }


def plot_component(args, timestamp, component, original, target, projected):
    folder = Path(args.plot_dir or Path(args.output_dir) / "plots")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{timestamp}_hmi_{component}"
    suffix = args.plot_format
    panels = {
        "hmi_original": folder / f"{stem}_original.{suffix}",
        "euv": folder / f"{timestamp}_{args.instrument}_euv.{suffix}",
        "hmi_reprojected": folder / f"{stem}_reprojected.{suffix}",
    }
    plot_reprojection_triptych(
        original, target, projected, component,
        folder / f"{stem}_reprojection_triptych.{suffix}",
        args.plot_dpi, args.instrument, individual_paths=panels,
    )


def process_single_cube(args, verbose=True):
    """Return the output path on success, or None when no HMI match is available."""
    instrument = args.instrument
    out = output_path(args.output_dir, args.cube_fits)
    if out.is_file() and not args.overwrite:
        return out
    if not Path(args.cube_fits).is_file():
        raise FileNotFoundError(args.cube_fits)
    timestamp = Path(args.cube_fits).name.removesuffix(f"_{instrument}_cube_upsampled.fits")
    paths = component_paths(args, timestamp)
    if paths is None:
        return None

    target, cube, disk = load_cube_target(args.cube_fits, instrument)
    header = make_reprojection_header(target)
    slices = []
    hmi_times = []
    for comp in COMPONENTS:
        source, projected = reproject_one(paths[comp], header, args.algorithm,
                                          verbose=verbose, return_map=True)
        hmi_times.append(_hmi_record_time(paths[comp], source.meta))
        if args.plot:
            plot_component(args, timestamp, comp, source.data, target.data, projected)
        slices.append(projected)

    magnetogram = np.stack(slices, axis=0)
    # HMI Bt has the opposite sign to the Hinode training target.
    magnetogram[1] *= -1
    mu = compute_mu_map(target)
    valid = np.all(np.isfinite(magnetogram), axis=0)
    if disk is not None:
        valid &= disk > 0
    if args.mu_threshold > 0:
        valid &= mu >= args.mu_threshold
    train_mask = valid.astype(np.uint8)

    # Use the exact reprojection header for the latitude channel.
    latitude = compute_latitude_map(Map(target.data, header))
    boundary = compute_reproj_boundary_mask(
        magnetogram, mu, on_disk_mask=disk, limb_margin=args.limb_margin,
    )
    _, weights = compute_sample_weight(magnetogram, mu, train_mask, field_scale=args.field_scale)
    attrs = _match_attrs(timestamp, hmi_times)
    if instrument == "suvi":
        attrs["satellite"] = args.satellite
    save_reprojected_h5(
        out, euv_key=f"{instrument}_cube", euv_cube=cube, magnetogram_cube=magnetogram,
        train_mask=train_mask, latitude=latitude, sample_weight=weights,
        reproj_boundary=boundary, timestamp=timestamp, target_map=target,
        extra_attrs=attrs,
    )
    return out


def run_single(instrument):
    args = make_parser(instrument).parse_args()
    result = process_single_cube(args)
    if result is None:
        raise SystemExit(f"No matching HMI components for {args.cube_fits}")
    print(result)
