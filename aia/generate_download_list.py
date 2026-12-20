'''
Step 1: Scan Hinode data and generate a list of timestamps that need AIA data.
This runs on the main machine that has access to Hinode and HMI data.
Output: A JSON file with list of timestamps to download.
'''

import os
import json
import argparse
from tqdm import tqdm

from common.files import atomic_path

from aia.preprocess import (
    check_hinode_subfolder_exists,
    find_corresponding_hmi_data,
    parse_timestamp,
)


def check_hmi_exists(fits_folder_name, subfolder_name, hmi_base_pre2022, hmi_base_post2022):
    """
    Check if corresponding HMI file exists.
    Returns True if HMI data exists, False otherwise.
    """
    hmi_file, _ = find_corresponding_hmi_data(fits_folder_name, subfolder_name, hmi_base_pre2022, hmi_base_post2022)
    return hmi_file is not None


def scan_hinode_and_generate_list(flow_base_dir, hmi_base_pre2022, hmi_base_post2022,
                                   output_json, years=None, exclude_processed_dir=None):
    """
    Scan Hinode directory structure and generate a list of timestamps that need AIA data.
    Only includes timestamps that have corresponding HMI data.

    Args:
        flow_base_dir: base directory containing Hinode flow data
        hmi_base_pre2022: HMI data directory before 2022
        hmi_base_post2022: HMI data directory after 2022
        output_json: path to output JSON file with timestamp list
        years: list of years to process (e.g., [2019, 2020]). If None, process all years.
        exclude_processed_dir: directory containing already processed npz files to exclude
    """
    if not os.path.exists(flow_base_dir):
        raise ValueError(f"Flow base directory does not exist: {flow_base_dir}")

    # Build set of already processed timestamps if exclude directory is provided
    processed_timestamps = set()
    if exclude_processed_dir and os.path.exists(exclude_processed_dir):
        print(f"Scanning for already processed files in: {exclude_processed_dir}")
        fits_folders_processed = [f for f in os.listdir(exclude_processed_dir)
                                 if not f.startswith('.') and os.path.isdir(os.path.join(exclude_processed_dir, f))]

        for fits_folder in fits_folders_processed:
            fits_folder_path = os.path.join(exclude_processed_dir, fits_folder)
            subfolders = [s for s in os.listdir(fits_folder_path)
                         if not s.startswith('.') and os.path.isdir(os.path.join(fits_folder_path, s))]

            for subfolder in subfolders:
                subfolder_path = os.path.join(fits_folder_path, subfolder)
                # Check if the paired npz file exists
                npz_file = os.path.join(subfolder_path, f"{subfolder}_paired.npz")
                if os.path.exists(npz_file):
                    processed_timestamps.add((fits_folder, subfolder))

        print(f"Found {len(processed_timestamps)} already processed timestamps to exclude")

    # Collect all (fits_folder, subfolder) pairs that need AIA data
    timestamp_list = []

    fits_folders = sorted([f for f in os.listdir(flow_base_dir)
                          if not f.startswith('.') and os.path.isdir(os.path.join(flow_base_dir, f))])

    print(f"Scanning {len(fits_folders)} fits folders...")

    for fits_folder in tqdm(fits_folders, desc="Processing fits folders"):
        fits_folder_path = os.path.join(flow_base_dir, fits_folder)
        subfolders = sorted([s for s in os.listdir(fits_folder_path)
                            if not s.startswith('.') and os.path.isdir(os.path.join(fits_folder_path, s))])

        for subfolder in subfolders:
            # Skip if already processed
            if (fits_folder, subfolder) in processed_timestamps:
                continue

            # Check if subfolder contains Hinode npz files
            if not check_hinode_subfolder_exists(flow_base_dir, fits_folder, subfolder):
                continue

            # Check if corresponding HMI data exists
            if not check_hmi_exists(fits_folder, subfolder, hmi_base_pre2022, hmi_base_post2022):
                continue

            # Parse timestamp for filtering
            try:
                dt = parse_timestamp(subfolder)
            except ValueError:
                continue

            # Filter by years if specified
            if years is not None and dt.year not in set(years):
                continue

            timestamp_list.append({
                'fits_folder': fits_folder,
                'subfolder': subfolder,
                'timestamp': dt.strftime("%Y%m%d_%H%M%S"),
                'year': dt.year
            })

    # Sort by timestamp
    timestamp_list.sort(key=lambda x: x['timestamp'])

    # Save to JSON
    output_data = {
        'total_count': len(timestamp_list),
        'years_included': sorted(list(set(x['year'] for x in timestamp_list))) if timestamp_list else [],
        'timestamps': timestamp_list
    }

    with atomic_path(output_json) as temporary, open(temporary, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nScan complete!")
    print(f"Total timestamps to download: {len(timestamp_list)}")
    print(f"Years included: {output_data['years_included']}")
    print(f"Saved to: {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description="Step 1: Scan Hinode data and generate AIA download list"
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
        '--output_json',
        type=str,
        required=True,
        help='Path to output JSON file with timestamp list'
    )

    parser.add_argument(
        '--years',
        type=int,
        nargs='+',
        default=None,
        help='List of years to process (e.g., 2019 2020 2021). If not specified, all years will be processed.'
    )

    parser.add_argument(
        '--exclude_processed_dir',
        type=str,
        default=None,
        help='Directory containing already processed npz files. Timestamps with existing *_paired.npz files will be excluded from the download list.'
    )

    args = parser.parse_args()

    scan_hinode_and_generate_list(
        flow_base_dir=args.flow_base_dir,
        hmi_base_pre2022=args.hmi_base_pre2022,
        hmi_base_post2022=args.hmi_base_post2022,
        output_json=args.output_json,
        years=args.years,
        exclude_processed_dir=args.exclude_processed_dir
    )


if __name__ == "__main__":
    main()
