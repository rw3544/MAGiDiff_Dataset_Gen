"""Align the instrument channels to the 171 A grid and save an upsampled FITS cube."""

import os
import re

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
    "171": 171,
    "195": 195,
    "304": 304,
}


def resolve_mapped_file(proc_path, wav, data_dir):
    """
    Resolve a CSV-mapped STEREO file path against the current dataset layout.

    The CSV records raw download filenames (e.g. 20220101_080545_n4euA.fts).
    This function converts to the Level-1 name (e.g. 20220101_080545_14euA.fts)
    and searches candidate folders:
      - <data_dir>/<wav>_raw/
      - <data_dir>/<wav>/
    """
    folder, fname = os.path.split(proc_path)

    # Raw filename pattern: YYYYMMDD_HHMMSS_[sn]<…>[aA].fts
    pat = re.compile(r"^(\d{8}_\d{6})_[sn](.+)[aA]\.fts$")
    m = pat.match(fname)
    if not m:
        raise ValueError(f"Filename {fname} does not match expected raw pattern")

    # Convert to Level-1 name: leading [sn]→1, trailing a→A
    lv1_fname = f"{m.group(1)}_1{m.group(2)}A.fts"

    parent_name = os.path.basename(folder)
    candidate_folders = []
    for cand in [
        os.path.join(data_dir, parent_name),
        os.path.join(data_dir, f"{wav}_raw"),
        os.path.join(data_dir, str(wav)),
    ]:
        if cand not in candidate_folders:
            candidate_folders.append(cand)

    attempted = []
    for cand_folder in candidate_folders:
        cand_path = os.path.join(cand_folder, lv1_fname)
        attempted.append(cand_path)
        if os.path.exists(cand_path):
            return cand_path

    raise FileNotFoundError(
        f"Mapped file for {wav}Å not found. Tried: {', '.join(attempted)}"
    )


def process_timestamp(ts_name, data_dir, out_dir, entry, scale_factor=2.67):
    maps = {}
    for sub, wav in CHANNELS.items():
        proc_path = entry[f"file{wav}"]
        resolved_path = resolve_mapped_file(proc_path, wav, data_dir)
        maps[wav] = Map(resolved_path)

    ref_map = maps[171]
    coords = all_coordinates_from_map(ref_map)
    on_disk_mask = coordinate_is_on_solar_disk(coords)

    for wav in (195, 304):
        with SphericalScreen(ref_map.observer_coordinate, only_off_disk=True):
            maps[wav] = maps[wav].reproject_to(ref_map.wcs)

    cube_data = np.stack([
        ref_map.data,
        maps[195].data,
        maps[304].data,
    ], axis=0)

    shape = cube_data.shape  # (3, ny, nx)
    cdelt1, cdelt2 = ref_map.wcs.wcs.cdelt
    scale = (u.Quantity([cdelt1, cdelt2], u.deg).to(u.arcsec) / u.pixel)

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
        "NAXIS3": 3,
        "CTYPE3": "WAVELNTH",
        "CRVAL3": 171.0,
        "CDELT3": 24.0,
        "CRPIX3": 1.0,
        "CUNIT3": "Angstrom",
    })

    # Upsample cube and mask
    upsampled_cube, (new_h, new_w) = bilinear_upsample_div32(cube_data, scale_factor=scale_factor)
    upsampled_mask, _ = bilinear_upsample_div32(on_disk_mask.astype(np.float32), scale_factor=scale_factor)
    upsampled_mask = (upsampled_mask > 0.5).astype(np.uint8)

    scale_y = new_h / shape[1]
    scale_x = new_w / shape[2]

    fits_header = update_wcs_header_for_upsample(Header(header3d), scale_y=scale_y, scale_x=scale_x)

    primary_hdu = fits.PrimaryHDU()
    cube_hdu = fits.CompImageHDU(
        data=upsampled_cube,
        header=fits_header,
        name="STEREO_CUBE",
        compression_type="RICE_1",
    )
    mask_hdu = fits.CompImageHDU(
        data=upsampled_mask.astype(np.uint8),
        header=fits.Header({"EXTNAME": "ON_DISK_MASK"}),
        name="ON_DISK_MASK",
        compression_type="RICE_1",
    )

    out_file = os.path.join(out_dir, f"{ts_name}_stereo_cube_upsampled.fits")
    with atomic_path(out_file) as temporary:
        fits.HDUList([primary_hdu, cube_hdu, mask_hdu]).writeto(temporary)


if __name__ == "__main__":
    build_cubes("stereo", 2.67, process_timestamp)
