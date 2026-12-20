"""Align the instrument channels to the 171 A grid and save an upsampled FITS cube."""

import os

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits import Header
import numpy as np
from sunpy.coordinates.screens import SphericalScreen
from sunpy.map import Map
from sunpy.map.header_helper import make_fitswcs_header
from sunpy.map.maputils import all_coordinates_from_map, coordinate_is_on_solar_disk

from common.cubes import bilinear_upsample_div32, build_cubes, update_wcs_header_for_upsample
from common.files import atomic_path


CHANNELS = {
    "094": 94,
    "131": 131,
    "171": 171,
    "195": 195,
    "304": 304,
}

# Channel order in the output cube (indices 0-4)
CHANNEL_ORDER = [94, 131, 171, 195, 304]

# Reference channel for WCS alignment
REF_CHANNEL = 171

# Upsample factor: SUVI ~2.5 arcsec/pixel → AIA ~0.6 arcsec/pixel
DEFAULT_SCALE_FACTOR = 4.17


def resolve_suvi_file(file_path, wav, data_dir):
    """
    Resolve a SUVI FITS file path from the CSV mapping.

    Tries the path as-is, then looks in {wav}_raw/ subdirectory.
    """
    if os.path.exists(file_path):
        return file_path

    # Try relative to data_dir
    if not os.path.isabs(file_path):
        candidate = os.path.join(data_dir, file_path)
        if os.path.exists(candidate):
            return candidate

    # Try in {wav}_raw/ subdirectory
    fname = os.path.basename(file_path)
    for folder_name in [f"{wav:03d}_raw", str(wav)]:
        candidate = os.path.join(data_dir, folder_name, fname)
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        f"SUVI file for {wav}Å not found. Tried: {file_path}, "
        f"{data_dir}/{wav:03d}_raw/{fname}"
    )


def process_timestamp(ts_name, data_dir, out_dir, entry, scale_factor=DEFAULT_SCALE_FACTOR):
    """
    Process a single SUVI timestamp into an upsampled cube FITS.

    Args:
        ts_name: timestamp string (e.g., "20220101_120000")
        data_dir: base directory with {WAV}_raw/ subdirectories
        out_dir: output directory for upsampled FITS
        entry: pandas Series or dict with file{WAV} columns
        scale_factor: upsample factor (default ~4.17)
    """
    # Load all channel maps
    maps = {}
    for wav in CHANNEL_ORDER:
        file_path = entry[f"file{wav:03d}"]
        resolved_path = resolve_suvi_file(file_path, wav, data_dir)
        maps[wav] = Map(resolved_path)

    # Use 171 Å as reference
    ref_map = maps[REF_CHANNEL]
    coords = all_coordinates_from_map(ref_map)
    on_disk_mask = coordinate_is_on_solar_disk(coords)

    # Reproject other channels onto 171 grid
    for wav in CHANNEL_ORDER:
        if wav == REF_CHANNEL:
            continue
        with SphericalScreen(ref_map.observer_coordinate, only_off_disk=True):
            maps[wav] = maps[wav].reproject_to(ref_map.wcs)

    # Stack into (5, H, W) cube in order: 94, 131, 171, 195, 304
    cube_data = np.stack([maps[wav].data for wav in CHANNEL_ORDER], axis=0)

    shape = cube_data.shape  # (5, ny, nx)
    cdelt1, cdelt2 = ref_map.wcs.wcs.cdelt
    scale = (u.Quantity([cdelt1, cdelt2], u.deg).to(u.arcsec) / u.pixel)

    # Build 3D WCS header
    header3d = make_fitswcs_header(
        (shape[2], shape[1]),
        SkyCoord(
            0 * u.arcsec, 0 * u.arcsec,
            obstime=ref_map.date,
            observer=ref_map.observer_coordinate,
            frame="helioprojective",
        ),
        scale=scale,
        reference_pixel=np.hstack([ref_map.reference_pixel[0], ref_map.reference_pixel[1]]),
        rotation_matrix=ref_map.wcs.wcs.get_pc(),
        projection_code=ref_map.wcs.wcs.ctype[0][-3:],
        instrument=ref_map.instrument,
        wavelength=ref_map.wavelength,
    )
    header3d.update({
        "NAXIS": 3,
        "NAXIS3": 5,
        "CTYPE3": "WAVELNTH",
        "CRVAL3": 94.0,     # First channel wavelength
        "CDELT3": 1.0,      # Irregular spacing (stored as custom keywords below)
        "CRPIX3": 1.0,
        "CUNIT3": "Angstrom",
        # Store actual wavelengths as custom keywords
        "WAV0": 94,
        "WAV1": 131,
        "WAV2": 171,
        "WAV3": 195,
        "WAV4": 304,
    })

    # Upsample cube and mask
    upsampled_cube, (new_h, new_w) = bilinear_upsample_div32(
        cube_data.astype(np.float32), scale_factor=scale_factor
    )
    upsampled_mask, _ = bilinear_upsample_div32(
        on_disk_mask.astype(np.float32), scale_factor=scale_factor
    )
    upsampled_mask = (upsampled_mask > 0.5).astype(np.uint8)

    scale_y = new_h / shape[1]
    scale_x = new_w / shape[2]

    fits_header = update_wcs_header_for_upsample(
        Header(header3d), scale_y=scale_y, scale_x=scale_x
    )

    # Save FITS
    primary_hdu = fits.PrimaryHDU()
    cube_hdu = fits.CompImageHDU(
        data=upsampled_cube,
        header=fits_header,
        name="SUVI_CUBE",
        compression_type="RICE_1",
    )
    mask_hdu = fits.CompImageHDU(
        data=upsampled_mask.astype(np.uint8),
        header=fits.Header({"EXTNAME": "ON_DISK_MASK"}),
        name="ON_DISK_MASK",
        compression_type="RICE_1",
    )

    out_file = os.path.join(out_dir, f"{ts_name}_suvi_cube_upsampled.fits")
    with atomic_path(out_file) as temporary:
        fits.HDUList([primary_hdu, cube_hdu, mask_hdu]).writeto(temporary)
    print(f"Wrote: {out_file}")


if __name__ == "__main__":
    build_cubes("suvi", DEFAULT_SCALE_FACTOR, process_timestamp)
