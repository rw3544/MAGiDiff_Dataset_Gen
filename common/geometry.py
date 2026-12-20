"""Solar coordinates and sampling masks shared by the EUVI and SUVI pipelines."""

import astropy.units as u
import numpy as np


def compute_latitude_map(ref_map):
    """Compute heliographic Stonyhurst latitude (in degrees) for each pixel.

    Parameters
    ----------
    ref_map : sunpy.map.Map
        Map whose WCS defines the pixel grid.

    Returns
    -------
    latitude : ndarray of float32, shape (H, W)
        Heliographic latitude in degrees.  NaN where the coordinate
        transform is undefined (off-disk pixels).
    """

    ny, nx = ref_map.data.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    pixel_coords = ref_map.pixel_to_world(xx * u.pix, yy * u.pix)
    hgs = pixel_coords.transform_to("heliographic_stonyhurst")
    latitude = hgs.lat.to(u.deg).value.astype(np.float32)
    return latitude


def compute_mu_map(target_map):
    """Compute mu = cos(heliocentric angle) for every pixel.

    mu = 1 at disk center, 0 at the limb, 0 off-disk.

    Parameters
    ----------
    target_map : sunpy.map.Map
        Map whose WCS defines the pixel grid.

    Returns
    -------
    mu : ndarray of float32, shape (H, W)
        Cosine of the heliocentric angle.
    """
    ny, nx = target_map.data.shape
    ref_pix = target_map.reference_pixel  # (x, y) Quantity in pix
    cx, cy = ref_pix[0].value, ref_pix[1].value
    sx = abs(target_map.scale[0].to(u.arcsec / u.pix).value)
    sy = abs(target_map.scale[1].to(u.arcsec / u.pix).value)

    yy, xx = np.mgrid[0:ny, 0:nx]
    angular_dist = np.sqrt(((xx - cx) * sx) ** 2 + ((yy - cy) * sy) ** 2)

    rsun_arcsec = target_map.rsun_obs.to(u.arcsec).value
    rho_frac = angular_dist / rsun_arcsec  # 0 at center, 1 at limb
    mu = np.sqrt(np.clip(1.0 - rho_frac ** 2, 0.0, 1.0)).astype(np.float32)
    return mu


def compute_sample_weight(magnetogram_cube, mu_map, train_mask, field_scale=50.0):
    r"""Build an importance-sampling weight map for random crop selection.

    The weight combines two factors:

    1. **Limb penalty** -- mu (cosine of heliocentric angle) naturally
       down-weights near-limb pixels where reprojected magnetogram
       values are unreliable due to foreshortening.
    2. **Active-region boost** -- total unsigned field strength
       |B| = sqrt(Br² + Bp² + Bt²) up-weights active regions so
       they are sampled more often than the dominant quiet-sun background.

    Formula::

        sample_weight = mu * (1 + |B| / field_scale) * train_mask

    The output is **not** normalized (no division by sum) so the
    training code can choose its own normalization / temperature.

    Parameters
    ----------
    magnetogram_cube : ndarray, shape (3, H, W)
        Reprojected magnetogram in (Bp, Bt, Br) order.
    mu_map : ndarray, shape (H, W)
        Continuous mu values (0-1).
    train_mask : ndarray, shape (H, W)
        Binary mask -- 1 where pixel is valid for training.
    field_scale : float
        Characteristic field strength (Gauss) that controls how
        aggressively active regions are boosted.  Smaller values
        give more contrast between quiet sun and active regions.
        Typical quiet-sun |B| ~ 5-20 G, network ~ 50-100 G,
        active regions ~ 500-3000 G.
        Default: 50.0 G.

    Returns
    -------
    field_strength : ndarray of float32, shape (H, W)
        Total unsigned field strength |B| = sqrt(Bp² + Bt² + Br²).
    sample_weight : ndarray of float32, shape (H, W)
        Importance weight for each pixel.  Zero off-disk / outside
        train_mask.
    """
    # |B| = sqrt(Bp^2 + Bt^2 + Br^2); NaN-safe via nansum
    field_strength = np.sqrt(
        np.nansum(magnetogram_cube ** 2, axis=0)
    ).astype(np.float32)

    mask_f = train_mask.astype(np.float32)
    sample_weight = (mu_map * (1.0 + field_strength / field_scale) * mask_f).astype(np.float32)

    return field_strength, sample_weight


def compute_reproj_boundary_mask(magnetogram_cube, mu_map, on_disk_mask=None,
                                 mu_disk_threshold=0.01, limb_margin=4):
    """Identify pixels on the STEREO disk that lack valid magnetogram data.

    These pixels sit on the far side of the Sun as seen from Earth (SDO/HMI),
    so they are visible in STEREO EUV but have no reprojected magnetogram.
    A 256×256 random crop centred on the *boundary* of this region would
    contain a mix of valid and NaN magnetogram pixels -- problematic for
    training.  The returned mask can be dilated at dataset-load time by
    ``compute_safe_crop_mask`` to define a crop-centre exclusion zone.

    Parameters
    ----------
    magnetogram_cube : ndarray, shape (3, H, W)
        Reprojected magnetogram in (Bp, Bt, Br) order.
    mu_map : ndarray, shape (H, W)
        Cosine of heliocentric angle (0-1).  Used to determine which
        pixels are on the STEREO solar disk when ``on_disk_mask`` is
        not available.
    on_disk_mask : ndarray or None, shape (H, W)
        Explicit on-disk mask from the STEREO FITS (1 = on-disk).
        If None, the disk is approximated as mu > ``mu_disk_threshold``.
    mu_disk_threshold : float
        Fallback threshold on mu_map to define the disk edge when
        ``on_disk_mask`` is None.  Default 0.01.
    limb_margin : int
        Number of pixels to erode the on-disk mask inward before
        computing the boundary.  This removes false-positive boundary
        pixels caused by a slight WCS mismatch between the STEREO EUV
        limb and the reprojected HMI magnetogram limb (typically a few
        pixels wide).  Without this, a thin ring of spurious boundary
        pixels encircles the true limb, and the downstream crop-exclusion
        dilation (``compute_safe_crop_mask``) would exclude the
        entire limb region from training.
        Set to 0 to disable (original behaviour).  Default: 4.

    Returns
    -------
    reproj_boundary : ndarray of uint8, shape (H, W)
        1 where the pixel is well inside the STEREO disk (after erosion)
        but at least one magnetogram component is non-finite (NaN/Inf);
        0 elsewhere.
    """
    from scipy.ndimage import binary_erosion

    if on_disk_mask is not None:
        on_disk = on_disk_mask.astype(bool)
    else:
        on_disk = mu_map > mu_disk_threshold

    # Erode the on-disk mask inward to ignore the thin limb ring where
    # the STEREO EUV and reprojected HMI limbs don't perfectly coincide.
    if limb_margin > 0:
        on_disk_interior = binary_erosion(on_disk, iterations=limb_margin)
    else:
        on_disk_interior = on_disk

    all_finite = np.all(np.isfinite(magnetogram_cube), axis=0)  # (H, W)
    reproj_boundary = (on_disk_interior & ~all_finite).astype(np.uint8)
    return reproj_boundary


def recompute_mu_map_from_attrs(h5_attrs, shape):
    """Recompute mu = cos(heliocentric angle) from stored WCS scalars.

    Parameters
    ----------
    h5_attrs : dict-like
        Must contain: ref_pixel_x, ref_pixel_y, scale_x, scale_y,
        rsun_obs_arcsec.
    shape : tuple (H, W)

    Returns
    -------
    mu : ndarray float32 (H, W)
    """
    H, W = shape
    cx = float(h5_attrs['ref_pixel_x'])
    cy = float(h5_attrs['ref_pixel_y'])
    sx = float(h5_attrs['scale_x'])
    sy = float(h5_attrs['scale_y'])
    rsun = float(h5_attrs['rsun_obs_arcsec'])
    yy, xx = np.mgrid[0:H, 0:W]
    rho = np.sqrt(((xx - cx) * sx) ** 2 + ((yy - cy) * sy) ** 2) / rsun
    return np.sqrt(np.clip(1.0 - rho ** 2, 0.0, 1.0)).astype(np.float32)
