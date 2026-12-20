"""Write one crop-aligned HDF5 sample per observation."""

import astropy.units as u
import h5py
import numpy as np

from common.files import atomic_path


# Default crop size for HDF5 chunk alignment
DEFAULT_CROP_SIZE = 256
# Default downsample factor for crop-selection maps
DEFAULT_DS_FACTOR = 4


def downsample_for_crop_selection(train_mask, reproj_boundary, sample_weight,
                                  ds_factor=DEFAULT_DS_FACTOR):
    """Create downsampled versions of crop-selection arrays.

    At training time, the crop centre is sampled from these small maps
    (~688×688 for a 2752×2752 image with ds_factor=4) and then scaled up,
    avoiding the need to load and filter the full-resolution arrays.

    Downsampling strategies (all conservative):
      - train_mask:      minimum_filter → 1 only if the entire block is valid
      - reproj_boundary: maximum_filter → 1 if *any* pixel in the block is boundary
      - sample_weight:   uniform_filter → block-average (smooth importance)

    Parameters
    ----------
    train_mask : ndarray (H, W), uint8
    reproj_boundary : ndarray (H, W), uint8
    sample_weight : ndarray (H, W), float32
    ds_factor : int

    Returns
    -------
    train_mask_ds, reproj_boundary_ds, sample_weight_ds
    """
    from scipy.ndimage import minimum_filter, maximum_filter, uniform_filter

    tm_ds = (minimum_filter(
        train_mask.astype(np.float32), size=ds_factor
    )[::ds_factor, ::ds_factor] > 0.5).astype(np.uint8)

    rb_ds = (maximum_filter(
        reproj_boundary.astype(np.float32), size=ds_factor
    )[::ds_factor, ::ds_factor] > 0).astype(np.uint8)

    sw_ds = uniform_filter(
        sample_weight.astype(np.float64), size=ds_factor
    )[::ds_factor, ::ds_factor].astype(np.float32)

    return tm_ds, rb_ds, sw_ds


def save_reprojected_h5(out_path, euv_key, euv_cube, magnetogram_cube,
                        train_mask, latitude, sample_weight, reproj_boundary,
                        timestamp, target_map, crop_size=DEFAULT_CROP_SIZE,
                        ds_factor=DEFAULT_DS_FACTOR, extra_attrs=None):
    """Save reprojected data as chunked HDF5 for efficient crop reads.

    Large spatial arrays are stored in (C, crop_size, crop_size)-aligned
    chunks with gzip-1 compression, so reading a single training crop
    only decompresses 1–4 chunks per array instead of the full image.

    Also stores 4×-downsampled versions of crop-selection arrays so the
    training dataloader can pick a crop centre from a downsampled map instead
    of the full-resolution map.

    Parameters
    ----------
    out_path : str
        Output .h5 file path.
    euv_key : str
        Dataset name for the EUV cube (e.g. 'stereo_cube', 'suvi_cube', 'eui_cube').
    euv_cube : ndarray (C, H, W) float32
    magnetogram_cube : ndarray (3, H, W) float32
    train_mask : ndarray (H, W) uint8
    latitude : ndarray (H, W) float32
    sample_weight : ndarray (H, W) float32
    reproj_boundary : ndarray (H, W) uint8
    timestamp : str
    target_map : sunpy.map.Map
        Used to extract WCS scalars for optional mu_map recomputation.
    crop_size : int
        Chunk alignment size (should match training crop size).
    ds_factor : int
        Downsample factor for crop-selection maps.
    extra_attrs : dict or None
        Additional attributes such as HMI match times and the SUVI satellite.
    """
    C_euv = euv_cube.shape[0]

    # Downsample crop-selection arrays
    tm_ds, rb_ds, sw_ds = downsample_for_crop_selection(
        train_mask, reproj_boundary, sample_weight, ds_factor=ds_factor,
    )

    with atomic_path(out_path) as temporary, h5py.File(temporary, "w") as f:
        # ── Chunked datasets (random-crop-aligned, gzip-1 for fast decompress)
        f.create_dataset(euv_key, data=euv_cube,
                         chunks=(C_euv, crop_size, crop_size),
                         compression='gzip', compression_opts=1)
        f.create_dataset('magnetogram', data=magnetogram_cube,
                         chunks=(3, crop_size, crop_size),
                         compression='gzip', compression_opts=1)
        f.create_dataset('latitude', data=latitude,
                         chunks=(crop_size, crop_size),
                         compression='gzip', compression_opts=1)

        # ── Full-res datasets (always loaded whole; gzip for compact storage)
        f.create_dataset('train_mask', data=train_mask, compression='gzip')
        f.create_dataset('reproj_boundary', data=reproj_boundary, compression='gzip')
        f.create_dataset('sample_weight', data=sample_weight, compression='gzip')

        # ── Downsampled crop-selection maps
        f.create_dataset('train_mask_ds', data=tm_ds, compression='gzip')
        f.create_dataset('reproj_boundary_ds', data=rb_ds, compression='gzip')
        f.create_dataset('sample_weight_ds', data=sw_ds, compression='gzip')

        # ── Scalar attributes
        f.attrs['timestamp'] = timestamp
        f.attrs['ds_factor'] = ds_factor
        # WCS scalars for recomputing mu_map on-the-fly if needed
        f.attrs['ref_pixel_x'] = float(target_map.reference_pixel[0].value)
        f.attrs['ref_pixel_y'] = float(target_map.reference_pixel[1].value)
        f.attrs['scale_x'] = float(abs(target_map.scale[0].to(u.arcsec / u.pix).value))
        f.attrs['scale_y'] = float(abs(target_map.scale[1].to(u.arcsec / u.pix).value))
        f.attrs['rsun_obs_arcsec'] = float(target_map.rsun_obs.to(u.arcsec).value)

        if extra_attrs:
            for k, v in extra_attrs.items():
                f.attrs[k] = v
