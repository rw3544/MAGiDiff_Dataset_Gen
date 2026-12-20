"""Pair cached AIA exposures with pre-aligned Hinode and HMI observations."""

import argparse
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from tqdm import tqdm

from aia.calibration.aia_calibration import calibration_metadata, load_v10_table
from aia.preprocess import (
    extract_HMI_header_from_hmi,
    find_aia_cache,
    find_corresponding_hmi_data,
    load_hinode_data,
    process_aia_with_hmi,
)
from common.files import atomic_path


def process_single_scan_from_cache(fits_folder_name, subfolder_name, flow_base_dir,
                                    hmi_base_pre2022, hmi_base_post2022,
                                    aia_download_dir, output_dir, data_type='disk', remove_cached_fits=False):
    """
    Process a single scan using cached AIA data.

    Args:
        fits_folder_name: name of .fits folder
        subfolder_name: name of subfolder
        flow_base_dir: base directory containing Hinode flow data
        hmi_base_pre2022: HMI data directory before 2022
        hmi_base_post2022: HMI data directory after 2022
        aia_download_dir: base directory with AIA cache
        output_dir: base directory to save output npz files
        data_type: 'disk' or 'pole'
        remove_cached_fits: remove the downloaded exposures after a successful write

    Returns:
        status message or None if successful
    """
    scan_id = f"{fits_folder_name}/{subfolder_name}"

    # Create output directory
    output_fits_folder = os.path.join(output_dir, fits_folder_name)
    output_subfolder = os.path.join(output_fits_folder, subfolder_name)
    os.makedirs(output_subfolder, exist_ok=True)
    output_file = os.path.join(output_subfolder, f"{subfolder_name}_paired.npz")
    lock_file = os.path.join(output_subfolder, f"{subfolder_name}_paired.lock")
    try:
        os.mkdir(lock_file)
    except FileExistsError:
        # Only one worker may replace a lock left by an interrupted job.
        cutoff = time.time() - 2 * 60 * 60
        retry_lock = lock_file + ".retry"
        try:
            if os.path.isdir(retry_lock) and os.path.getmtime(retry_lock) <= cutoff:
                os.rmdir(retry_lock)
            os.mkdir(retry_lock)
        except (FileExistsError, FileNotFoundError):
            return None
        try:
            if not os.path.isdir(lock_file) or os.path.getmtime(lock_file) > cutoff:
                os.rmdir(retry_lock)
                return None
            os.replace(retry_lock, lock_file)
        except OSError as error:
            os.rmdir(retry_lock)
            return f"{scan_id}: {error}"

    lock_stat = os.stat(lock_file)
    try:
        if os.path.exists(output_file):
            return None
        # Step 1: Find AIA cache
        aia_dir = find_aia_cache(fits_folder_name, subfolder_name, aia_download_dir)
        if aia_dir is None:
            return f"{scan_id}: No AIA cache found"

        # Step 2: Find corresponding HMI file
        hmi_file, _ = find_corresponding_hmi_data(
            fits_folder_name, subfolder_name, hmi_base_pre2022, hmi_base_post2022
        )

        if hmi_file is None:
            return f"{scan_id}: No matching HMI file found"

        # Step 3: Extract crop information from HMI
        HMI_header = extract_HMI_header_from_hmi(hmi_file)

        # Step 4: Process and align AIA with HMI
        aia_processed = process_aia_with_hmi(
            aia_dir, hmi_file, HMI_header, load_v10_table()
        )

        if aia_processed is None:
            return f"{scan_id}: Failed to process AIA data"

        # Step 5: Load Hinode flow data
        hinode_subfolder_path = os.path.join(flow_base_dir, fits_folder_name, subfolder_name)
        hinode_data, hinode_header = load_hinode_data(hinode_subfolder_path)

        if hinode_data is None:
            return f"{scan_id}: No Hinode npz file found"

        hmi_file_parts = hmi_file.split(os.sep)
        hmi_file_relative = os.path.join(*hmi_file_parts[-4:])

        # Step 6: Save paired data with same structure
        save_dict = {
            'aia_data': aia_processed,
            'fits_folder': fits_folder_name,
            'subfolder': subfolder_name,
            'hmi_file': hmi_file_relative,
            'hmi_header': HMI_header,
            'data_type': data_type,
            'hinode_data': hinode_data,
            'hinode_header': hinode_header
        }

        # Save as compressed npz
        if not os.path.isdir(lock_file) or not os.path.samestat(lock_stat, os.stat(lock_file)):
            return None  # A newer worker took over this scan.
        save_dict.update(calibration_metadata())
        with atomic_path(output_file) as temporary:
            np.savez_compressed(temporary, **save_dict)

        if remove_cached_fits:
            # Only remove downloads for the selected observation, never sibling directories.
            for exposure in Path(aia_dir).glob("*.fits"):
                exposure.unlink()
        return None
    except Exception as error:
        return f"{scan_id}: {error}"
    finally:
        if os.path.isdir(lock_file) and os.path.samestat(lock_stat, os.stat(lock_file)):
            os.rmdir(lock_file)


def build_dataset_from_cache(flow_base_dir, hmi_base_pre2022, hmi_base_post2022,
                              aia_download_dir, output_dir, data_type='disk', nproc=1, remove_cached_fits=False):
    """
    Build dataset from cached AIA data.
    Scans AIA cache directory and processes all available timestamps.

    Args:
        flow_base_dir: base directory containing Hinode flow data
        hmi_base_pre2022: HMI data directory before 2022
        hmi_base_post2022: HMI data directory after 2022
        aia_download_dir: base directory with AIA cache
        output_dir: base directory to save output npz files
        data_type: 'disk' or 'pole'
        nproc: number of processes for parallel processing (default: 1)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get correction table for AIA degradation
    load_v10_table()

    print("Scanning AIA cache directory...")

    # Scan AIA cache directory to find available timestamps
    scan_pairs = []

    if not os.path.exists(aia_download_dir):
        raise ValueError(f"AIA download directory does not exist: {aia_download_dir}")

    fits_folders = sorted([f for f in os.listdir(aia_download_dir)
                          if not f.startswith('.') and os.path.isdir(os.path.join(aia_download_dir, f))])

    for fits_folder in tqdm(fits_folders, desc="Scanning AIA cache"):
        fits_folder_path = os.path.join(aia_download_dir, fits_folder)
        subfolders = sorted([s for s in os.listdir(fits_folder_path)
                            if not s.startswith('.') and os.path.isdir(os.path.join(fits_folder_path, s))])

        for subfolder in subfolders:
            # Check if AIA cache exists and is complete
            aia_dir = find_aia_cache(fits_folder, subfolder, aia_download_dir)
            if aia_dir is not None:
                scan_pairs.append((fits_folder, subfolder))

    print(f"Found {len(scan_pairs)} timestamps with AIA cache")
    print(f"Data type: {data_type}")
    print(f"Using {nproc} processes")
    print(f"Flow base directory: {flow_base_dir}")
    print(f"HMI base pre-2022: {hmi_base_pre2022}")
    print(f"HMI base post-2022: {hmi_base_post2022}")
    print(f"AIA cache directory: {aia_download_dir}")
    print(f"Output directory: {output_dir}")
    print()

    tasks = [
        (folder, scan, flow_base_dir, hmi_base_pre2022, hmi_base_post2022,
         aia_download_dir, output_dir, data_type, remove_cached_fits)
        for folder, scan in scan_pairs
    ]
    if nproc == 1:
        results = [process_single_scan_from_cache(*task) for task in tqdm(tasks)]
    else:
        with multiprocessing.Pool(processes=nproc) as pool:
            results = pool.starmap(process_single_scan_from_cache, tasks)
    failed_scans = [message for message in results if message is not None]

    # Summary
    print("\n" + "="*80)
    print("Processing complete!")
    print(f"Total scans: {len(scan_pairs)}")
    print(f"Successful: {len(scan_pairs) - len(failed_scans)}")
    print(f"Failed: {len(failed_scans)}")

    if failed_scans:
        print("\nFailed scans:")
        for msg in failed_scans[:20]:  # Show first 20
            print(f"  - {msg}")
        if len(failed_scans) > 20:
            print(f"  ... and {len(failed_scans) - 20} more")


    return failed_scans


def main():
    parser = argparse.ArgumentParser(
        description="Step 3: Build dataset from cached AIA data"
    )

    parser.add_argument(
        '--flow_base_dir',
        type=str,
        required=True,
        help='Base directory containing Hinode flow data'
    )

    parser.add_argument(
        '--hmi_base_pre2022',
        type=str,
        required=True,
        help='HMI data directory for data before 2022'
    )

    parser.add_argument(
        '--hmi_base_post2022',
        type=str,
        required=True,
        help='HMI data directory for data after 2022'
    )

    parser.add_argument(
        '--aia_download_dir',
        type=str,
        required=True,
        help='Directory with cached AIA data'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save output npz files'
    )

    parser.add_argument(
        '--data_type',
        type=str,
        choices=['disk', 'pole'],
        default='disk',
        help='Type of data to process (disk or pole)'
    )

    parser.add_argument(
        '--nproc',
        type=int,
        default=1,
        help='Number of processes for parallel processing (default: 1)'
    )

    parser.add_argument(
        "--remove_cached_fits", action="store_true",
        help="Delete the selected scan's downloaded FITS files after writing its NPZ",
    )
    args = parser.parse_args()

    if args.nproc < 1:
        parser.error("--nproc must be positive")
    failed = build_dataset_from_cache(
        flow_base_dir=args.flow_base_dir,
        hmi_base_pre2022=args.hmi_base_pre2022,
        hmi_base_post2022=args.hmi_base_post2022,
        aia_download_dir=args.aia_download_dir,
        output_dir=args.output_dir,
        data_type=args.data_type,
        nproc=args.nproc,
        remove_cached_fits=args.remove_cached_fits
    )


    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
