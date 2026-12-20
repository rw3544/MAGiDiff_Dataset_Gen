"""Match a Hinode raster to its HMI reference and nine co-registered AIA channels."""

import os
from datetime import datetime

import astropy.units as u
import astropy.wcs.utils
import numpy as np
import scipy.ndimage
import sunpy.map

from aia.calibration.aia_calibration import degradation_v10


AIA_WAVELENGTHS = ['94','131','171','193','211','304','335','1600','1700']


def aiaFilenameToTime(fn):
    return fn.split(".")[2]


def aiaFilenameToWL(fn):
    return fn.split(".")[3]


def selectFullAIASet(files):
    files = [fn for fn in files if fn.endswith("image_lev1.fits") and fn.count(".") >= 5]
    files.sort(key=aiaFilenameToTime)
    middle = len(files)//2

    grabbed = {wl: None for wl in AIA_WAVELENGTHS}

    if len(files) == 0:
        return grabbed

    delta = 0
    while ((middle-delta) >= 0) or ((middle+delta) <= len(files)-1):

        toTry = []

        if middle-delta >= 0:
            toTry.append(middle-delta)
        if middle+delta <= len(files)-1:
            toTry.append(middle+delta)

        for ind in toTry:
            wl = aiaFilenameToWL(files[ind])
            if wl in grabbed and grabbed[wl] is None:
                grabbed[wl] = files[ind]

        delta += 1

    return grabbed


def fitAffine(XYXPYP):
    """
    Given a Nx4 matrix of [x,y,x',y'], fit an affine transformation
    between the points via least-squares
    """
    N = XYXPYP.shape[0]
    A = np.zeros((2*N,6))
    b = np.zeros((2*N,1))
    for i in range(N):
        #design
        A[2*i,:3] = XYXPYP[i,0], XYXPYP[i,1], 1
        A[2*i+1,3:] = XYXPYP[i,0], XYXPYP[i,1], 1
        #target
        b[2*i,0] = XYXPYP[i,2]; b[2*i+1,0] = XYXPYP[i,3]
    model,_,_,_ = np.linalg.lstsq(A,b,rcond=None)
    return model


def rawAlignTo(HMI, AIA):
    """It's a lot more foolproof to use WCS to get the transformed pixels then fit"""

    X, Y = np.meshgrid(np.arange(0,4096,4), np.arange(0,4096,4))
    Xp, Yp = astropy.wcs.utils.pixel_to_pixel(HMI.wcs, AIA.wcs, X, Y)

    # WCS uses (x, y), while scipy.ndimage indexes (row, column).
    XYXPYP = np.hstack([Y.reshape(-1,1), X.reshape(-1,1), Yp.reshape(-1,1), Xp.reshape(-1,1)])
    k = ~np.any(np.isnan(XYXPYP),axis=1)
    XYXPYP = XYXPYP[k,:]

    A = fitAffine(XYXPYP)
    A = np.vstack([A.reshape(2,3), np.array([[0,0,1]])])

    AIAD = scipy.ndimage.affine_transform(AIA.data,A,output_shape=HMI.data.shape)
    return AIAD, A[0,0]


def parse_timestamp(timestamp_str):
    """
    Parse timestamp string.
    Expected format: YYYYMMDD_HHMMSS or YYYYMMDD_HHMM
    Returns: datetime object
    """
    # Remove .fits extension if present
    timestamp_str = os.path.splitext(timestamp_str)[0]

    # Try different timestamp formats
    for fmt in ["%Y%m%d_%H%M%S", "%Y%m%d_%H%M"]:
        try:
            return datetime.strptime(timestamp_str, fmt)
        except ValueError:
            continue

    raise ValueError(f"Could not parse timestamp from: {timestamp_str}")


def find_corresponding_hmi_data(fits_folder_name, subfolder_name, hmi_base_pre2022, hmi_base_post2022):
    """
    Find corresponding HMI file based on fits folder and subfolder names.
    Structure: hmi_base/YYYYMMDD_HHMMSS.fits/YYYYMMDD_HHMMSS/YYYYMMDD_HHMMSS_hmiObs.npz

    Args:
        fits_folder_name: name of .fits folder (e.g., "20190630_190650.fits")
        subfolder_name: name of subfolder (e.g., "20190630_190650")
        hmi_base_pre2022: path to HMI data before 2022
        hmi_base_post2022: path to HMI data after 2022

    Returns:
        (hmi_file_path, hmi_folder_path) or (None, None) if not found
    """
    try:
        timestamp = parse_timestamp(subfolder_name)
    except ValueError:
        return None, None

    # Determine which base to use
    if timestamp.year < 2022:
        hmi_base = hmi_base_pre2022
    else:
        hmi_base = hmi_base_post2022

    if not os.path.exists(hmi_base):
        return None, None

    # Construct path: hmi_base/fits_folder/subfolder/subfolder_hmiObs.npz
    fits_folder_path = os.path.join(hmi_base, fits_folder_name)
    if not os.path.exists(fits_folder_path):
        return None, None

    subfolder_path = os.path.join(fits_folder_path, subfolder_name)
    if not os.path.exists(subfolder_path):
        return None, None

    # Look for hmiObs.npz file
    hmi_file = os.path.join(subfolder_path, f"{subfolder_name}_hmiObs.npz")
    if os.path.exists(hmi_file):
        return hmi_file, subfolder_path

    return None, None


def extract_HMI_header_from_hmi(hmi_file_path):
    """Keep the original WCS, heliographic grid and crop metadata."""
    with np.load(hmi_file_path) as data:
        return {key: data[key] for key in data.files if key != "hmiStokes"}


def find_aia_cache(fits_folder_name, subfolder_name, aia_download_dir):
    """
    Find AIA cache directory for given timestamp.

    Args:
        fits_folder_name: name of .fits folder (e.g., "20190630_190650.fits")
        subfolder_name: name of subfolder (e.g., "20190630_190650")
        aia_download_dir: base directory with AIA cache

    Returns:
        path to AIA FITS directory or None
    """
    fits_folder_path = os.path.join(aia_download_dir, fits_folder_name)
    if not os.path.exists(fits_folder_path):
        return None

    aia_target_dir = os.path.join(fits_folder_path, subfolder_name)
    if not os.path.exists(aia_target_dir):
        return None

    # A complete export has seven EUV image/spike pairs and two UV images.
    for entry in sorted(os.scandir(aia_target_dir), key=lambda item: item.name):
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        files = [f for f in os.listdir(entry.path) if f.endswith(".fits")]
        if len(files) >= 16 and all(selectFullAIASet(files).values()):
            return entry.path
    return None


def process_aia_with_hmi(aia_dir, hmi_reference_file, HMI_header, corr_table):
    """Calibrate AIA on the HMI grid, then crop to the Hinode footprint."""
    if not os.path.exists(aia_dir):
        return None

    aia_files = os.listdir(aia_dir)
    aia_data_pack = selectFullAIASet(aia_files)

    # Check if all 9 wavelengths are present
    for wl in AIA_WAVELENGTHS:
        if aia_data_pack[wl] is None:
            print(f"Missing AIA wavelength {wl} in {aia_dir}")
            return None

    # Load HMI reference for alignment
    if hmi_reference_file.endswith('.fits'):
        HMI = sunpy.map.Map(hmi_reference_file)
    else:
        # Try to find a HMI FITS file in the same directory
        hmi_dir = os.path.dirname(hmi_reference_file)
        hmi_fits_files = [f for f in os.listdir(hmi_dir) if f.endswith('.fits')]
        if hmi_fits_files:
            HMI = sunpy.map.Map(os.path.join(hmi_dir, hmi_fits_files[0]))
        else:
            print(f"No HMI FITS reference found for alignment")
            return None

    # Process each wavelength
    Ws = []
    for wl in AIA_WAVELENGTHS:
        aia_file_path = os.path.join(aia_dir, aia_data_pack[wl])
        AIA = sunpy.map.Map(aia_file_path)

        # Apply degradation correction
        d = degradation_v10(AIA.wavelength, AIA.date, correction_table=corr_table)
        exposure = AIA.exposure_time

        # Align to HMI coordinate system
        AIAWarp, _ = rawAlignTo(HMI, AIA)
        AIAWarp = AIAWarp[::-1, ::-1] / (float(d) * (float(exposure / u.s)))

        Ws.append(AIAWarp[:, :, None])

    # Stack wavelengths
    aia_stack = np.dstack(Ws).astype(np.float32)

    # HMI corners are inclusive (x, y) coordinates. NumPy slices are (row, column).
    cornersUse = HMI_header['cornersUse']
    aia_stack_crop = aia_stack[cornersUse[1]:(cornersUse[3]+1), cornersUse[0]:(cornersUse[2]+1), :]

    return aia_stack_crop


def load_hinode_data(hinode_subfolder_path):
    """
    Load Hinode flow data from subfolder.

    Args:
        hinode_subfolder_path: path to Hinode subfolder

    Returns:
        tuple of (hinode_data, hinode_header) or (None, None) if not found/error
    """
    if not os.path.exists(hinode_subfolder_path):
        return None, None

    # Look for npz file in subfolder
    hinode_files = [f for f in os.listdir(hinode_subfolder_path) if f.endswith('flowedSPDisambig.npz')]
    if not hinode_files:
        return None, None

    if len(hinode_files) > 1:
        print(f"Warning: Multiple hinode npz files found in {hinode_subfolder_path}, using first one")

    hinode_file_path = os.path.join(hinode_subfolder_path, hinode_files[0])
    with np.load(hinode_file_path) as data:
        header = {key: data[key] for key in data.files if key != 'spInversion'}
        return data['spInversion'], header


def check_hinode_subfolder_exists(flow_base_dir, fits_folder_name, subfolder_name):
    """
    Check if Hinode subfolder exists and contains npz files.

    Args:
        flow_base_dir: base directory containing Hinode flow data
        fits_folder_name: name of .fits folder
        subfolder_name: name of subfolder

    Returns:
        True if exists and has npz files, False otherwise
    """
    hinode_subfolder_path = os.path.join(flow_base_dir, fits_folder_name, subfolder_name)

    if not os.path.exists(hinode_subfolder_path):
        return False

    # Check for npz files
    npz_files = [f for f in os.listdir(hinode_subfolder_path) if f.endswith('flowedSPDisambig.npz')]
    return len(npz_files) > 0
