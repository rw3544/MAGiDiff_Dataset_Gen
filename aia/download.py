'''
Step 2: Download AIA data based on timestamp list.
This runs on download machines (does not need access to Hinode/HMI data).
Can be run in parallel on multiple machines with different subsets of the timestamp list.
'''

import os
import argparse
import json
import multiprocessing
import random
import tempfile
import time
from datetime import timedelta

import drms
from dateutil import parser as date_parser
from tqdm import tqdm

from aia.preprocess import find_aia_cache, parse_timestamp
from common.files import atomic_path


class EmailManager:
    """Thread-safe email manager for distributing emails across processes"""
    def __init__(self, emails):
        self.email_queue = multiprocessing.Queue()
        for email in emails:
            self.email_queue.put(email)

    def get_email(self):
        """Get an available email from the queue (blocking)"""
        return self.email_queue.get()

    def return_email(self, email):
        """Return an email to the queue"""
        self.email_queue.put(email)


# Global email manager
global_email_manager = None


def init_pool(email_manager):
    """Initialize global variables for multiprocessing pool"""
    global global_email_manager
    global_email_manager = email_manager


def download_aia_batch_drms(timestamp_batch, aia_download_dir, jsoc_email, process_id=None):
    """
    Download AIA data for a batch of timestamps using DRMS comma-separated queries.
    More efficient than downloading one at a time.

    Args:
        timestamp_batch: list of timestamp dicts with 'fits_folder' and 'subfolder'
        aia_download_dir: base directory to download AIA data
        jsoc_email: JSOC email for downloading
        process_id: process ID for logging (optional)

    Returns:
        list of status dicts
    """
    results = []

    # Filter out already downloaded timestamps
    timestamps_to_download = []
    for ts_info in timestamp_batch:
        fits_folder_name = ts_info['fits_folder']
        subfolder_name = ts_info['subfolder']
        scan_id = f"{fits_folder_name}/{subfolder_name}"

        cached = find_aia_cache(fits_folder_name, subfolder_name, aia_download_dir)
        if cached:
            results.append({"scan_id": scan_id, "status": "already_exists", "path": cached})
            continue
        timestamps_to_download.append(ts_info)

    if not timestamps_to_download:
        return results

    try:
        # Add small random delay to stagger export requests across processes
        if process_id is not None:
            time.sleep(random.uniform(0.5, 2.0))

        # Parse all timestamps
        parsed_timestamps = []
        for ts_info in timestamps_to_download:
            try:
                dt = parse_timestamp(ts_info['subfolder'])
                parsed_timestamps.append((ts_info['fits_folder'], ts_info['subfolder'], dt))
            except ValueError as e:
                results.append({
                    'scan_id': f"{ts_info['fits_folder']}/{ts_info['subfolder']}",
                    'status': 'error',
                    'error': f"Failed to parse timestamp: {e}"
                })

        if not parsed_timestamps:
            return results

        # Create DRMS client
        client = drms.Client(email=jsoc_email)

        # Format timestamps for JSOC query: YYYY.MM.DD_HH:MM:SS
        time_list = ', '.join([dt.strftime('%Y.%m.%d_%H:%M:%S') for _, _, dt in parsed_timestamps])

        # Query for EUV and UV wavelengths
        euv_query = f'aia.lev1_euv_12s[{time_list}]'
        uv_query = f'aia.lev1_uv_24s[{time_list}]'

        if process_id is not None:
            print(f"Process {process_id}: Querying JSOC for {len(parsed_timestamps)} timestamps...")

        # Query to check availability and get metadata
        try:
            euv_header, euv_segment = client.query(euv_query, key='T_REC,WAVELNTH,QUALITY', seg='image')
            uv_header, uv_segment = client.query(uv_query, key='T_REC,WAVELNTH,QUALITY', seg='image')
        except Exception as e:
            print(f"Process {process_id}: Query failed: {e}")
            for ts_info in timestamps_to_download:
                results.append({
                    'scan_id': f"{ts_info['fits_folder']}/{ts_info['subfolder']}",
                    'status': 'error',
                    'error': f"Query failed: {e}"
                })
            return results

        # Group EUV timestamps
        euv_timestamps = {}
        for _, row in euv_header.iterrows():
            t_rec = row['T_REC']
            if t_rec not in euv_timestamps:
                euv_timestamps[t_rec] = set()
            euv_timestamps[t_rec].add(row['WAVELNTH'])

        # Group UV timestamps
        uv_timestamps = {}
        for _, row in uv_header.iterrows():
            t_rec = row['T_REC']
            if t_rec not in uv_timestamps:
                uv_timestamps[t_rec] = set()
            uv_timestamps[t_rec].add(row['WAVELNTH'])

        # Match UV timestamps to nearest EUV timestamps (within 3 minutes)
        # Parse all timestamps as timezone-naive for consistent comparison
        timestamp_channels = {}
        tolerance = 180  # 3 minutes in seconds

        for euv_t_rec, euv_wavelengths in euv_timestamps.items():
            # Parse EUV timestamp and strip timezone
            euv_dt = date_parser.parse(euv_t_rec).replace(tzinfo=None)

            # Find matching UV timestamp within tolerance
            matched_uv_wavelengths = set()
            for uv_t_rec, uv_wavelengths in uv_timestamps.items():
                uv_dt = date_parser.parse(uv_t_rec).replace(tzinfo=None)
                time_diff = abs((euv_dt - uv_dt).total_seconds())

                if time_diff <= tolerance:
                    matched_uv_wavelengths.update(uv_wavelengths)

            timestamp_channels[euv_t_rec] = {
                'euv': euv_wavelengths,
                'uv': matched_uv_wavelengths
            }

        # Filter timestamp_channels to only those with all 9 channels (7 EUV + 2 UV)
        # Convert to timezone-naive datetimes for comparison
        valid_t_recs = {
            t_rec: date_parser.parse(t_rec).replace(tzinfo=None)
            for t_rec, channels in timestamp_channels.items()
            if len(channels['euv']) == 7 and len(channels['uv']) == 2
        }

        # Map parsed timestamps to their closest valid T_REC (within tolerance)
        valid_parsed_timestamps = []
        timestamps_needing_search = []  # Timestamps that didn't find all channels

        for fits_folder_name, subfolder_name, dt in parsed_timestamps:
            # Find closest valid T_REC match
            best_match = None
            min_time_diff = float('inf')

            for t_rec, t_rec_dt in valid_t_recs.items():
                time_diff = abs((dt - t_rec_dt).total_seconds())
                if time_diff < min_time_diff and time_diff <= tolerance:
                    min_time_diff = time_diff
                    best_match = t_rec

            if best_match:
                valid_parsed_timestamps.append((fits_folder_name, subfolder_name, dt))
            else:
                # Mark for backward search
                timestamps_needing_search.append((fits_folder_name, subfolder_name, dt))

        # For timestamps that didn't find all channels, try backward search
        if timestamps_needing_search:
            if process_id is not None:
                print(f"Process {process_id}: Trying backward search for {len(timestamps_needing_search)} incomplete timestamps...")

            for fits_folder_name, subfolder_name, dt in timestamps_needing_search:
                found_all_channels = False

                # Try backward by 12s intervals (up to 5 attempts)
                for attempt in range(1, 6):
                    offset_seconds = attempt * 12
                    query_dt = dt - timedelta(seconds=offset_seconds)
                    query_time = query_dt.strftime('%Y.%m.%d_%H:%M:%S')

                    try:
                        # Query both EUV and UV
                        euv_query_retry = f'aia.lev1_euv_12s[{query_time}]'
                        uv_query_retry = f'aia.lev1_uv_24s[{query_time}]'

                        euv_header_retry, _ = client.query(euv_query_retry, key='T_REC,WAVELNTH,QUALITY', seg='image')
                        uv_header_retry, _ = client.query(uv_query_retry, key='T_REC,WAVELNTH,QUALITY', seg='image')

                        # Check if we have all 9 wavelengths
                        euv_wavelengths_retry = set(euv_header_retry['WAVELNTH'].unique())
                        uv_wavelengths_retry = set(uv_header_retry['WAVELNTH'].unique())

                        if len(euv_wavelengths_retry) == 7 and len(uv_wavelengths_retry) == 2:
                            # Found all channels!
                            valid_parsed_timestamps.append((fits_folder_name, subfolder_name, query_dt))
                            found_all_channels = True
                            if process_id is not None:
                                print(f"Process {process_id}: Found all channels for {subfolder_name} at offset -{offset_seconds}s")
                            break
                    except Exception:
                        pass  # Try next offset

                if not found_all_channels:
                    results.append({
                        "scan_id": f"{fits_folder_name}/{subfolder_name}",
                        "status": "incomplete_channels",
                    })
                    if process_id is not None:
                        print(f"Process {process_id}: Timestamp {subfolder_name} does not have all 9 AIA channels even after backward search")

        if not valid_parsed_timestamps:
            if process_id is not None:
                print(f"Process {process_id}: No valid timestamps with complete AIA channels")
            return results

        if process_id is not None:
            print(f"Process {process_id}: Found {len(valid_parsed_timestamps)} timestamps with all 9 AIA channels")

        # Re-query with only valid timestamps
        time_list_valid = ', '.join([dt.strftime('%Y.%m.%d_%H:%M:%S') for _, _, dt in valid_parsed_timestamps])
        euv_query_valid = f'aia.lev1_euv_12s[{time_list_valid}]'
        uv_query_valid = f'aia.lev1_uv_24s[{time_list_valid}]'

        # Export and download
        if process_id is not None:
            print(f"Process {process_id}: Exporting data...")
        euv_export = client.export(euv_query_valid, method='url', protocol='fits')
        euv_export.wait()

        # Add delay between export requests to avoid overwhelming JSOC
        time.sleep(1.5)

        uv_export = client.export(uv_query_valid, method='url', protocol='fits')
        uv_export.wait()

        # Create directories
        for fits_folder_name, subfolder_name, dt in valid_parsed_timestamps:
            fits_folder_path = os.path.join(aia_download_dir, fits_folder_name)
            aia_target_dir = os.path.join(fits_folder_path, subfolder_name)
            ts_str = dt.strftime("%Y%m%d_%H%M")
            aia_fits_dir = os.path.join(aia_target_dir, ts_str)
            os.makedirs(aia_fits_dir, exist_ok=True)

        # Isolate simultaneous DRMS exports so workers cannot remove each other's files.
        with tempfile.TemporaryDirectory(dir=aia_download_dir) as temp_download_dir:
            for export in (euv_export, uv_export):
                if not export.has_succeeded():
                    raise RuntimeError(f"JSOC export failed with status {export.status}")
                for file_path in export.download(temp_download_dir).download:
                    filename = os.path.basename(file_path)
                    file_dt = date_parser.parse(filename.split('.')[2]).replace(tzinfo=None)
                    folder, scan, dt = min(
                        valid_parsed_timestamps,
                        key=lambda item: abs(item[2] - file_dt),
                    )
                    if abs((dt - file_dt).total_seconds()) <= tolerance:
                        directory = os.path.join(aia_download_dir, folder, scan, dt.strftime("%Y%m%d_%H%M"))
                        os.replace(file_path, os.path.join(directory, filename))

        # Add successful results
        for fits_folder_name, subfolder_name, dt in valid_parsed_timestamps:
            ts_str = dt.strftime("%Y%m%d_%H%M")
            aia_fits_dir = os.path.join(aia_download_dir, fits_folder_name, subfolder_name, ts_str)
            fits_files = [f for f in os.listdir(aia_fits_dir) if f.endswith('.fits')]
            results.append({
                'scan_id': f"{fits_folder_name}/{subfolder_name}",
                'status': 'success' if find_aia_cache(fits_folder_name, subfolder_name, aia_download_dir) else 'download_incomplete',
                'path': aia_fits_dir,
                'files_downloaded': len(fits_files)
            })

        return results

    except Exception as e:
        import traceback
        traceback.print_exc()
        # Mark all as failed
        for ts_info in timestamps_to_download:
            scan_id = f"{ts_info['fits_folder']}/{ts_info['subfolder']}"
            if not any(r['scan_id'] == scan_id for r in results):
                results.append({
                    'scan_id': scan_id,
                    'status': 'error',
                    'error': str(e)
                })
        return results


def download_batch(timestamp_batch, aia_download_dir, process_id=None):
    """
    Download AIA data for a batch of timestamps using DRMS batch query.

    Args:
        timestamp_batch: list of timestamp dicts
        aia_download_dir: base directory to download AIA data
        process_id: process ID for logging (optional)

    Returns:
        list of status dicts
    """
    # Get email from manager
    jsoc_email = global_email_manager.get_email()

    if process_id is not None:
        print(f"Process {process_id}: Starting batch of {len(timestamp_batch)} timestamps")

    try:
        results = download_aia_batch_drms(timestamp_batch, aia_download_dir, jsoc_email, process_id)
    finally:
        # Always return email
        global_email_manager.return_email(jsoc_email)
        if process_id is not None:
            print(f"Process {process_id}: Batch finished")

    return results


def download_aia_from_list(timestamp_json, aia_download_dir, jsoc_emails,
                           nproc=None, batch_size=50, start_idx=None, end_idx=None):
    """
    Download AIA data based on timestamp list JSON.

    Args:
        timestamp_json: path to JSON file with timestamp list
        aia_download_dir: base directory to download AIA data
        jsoc_emails: list of JSOC account emails
        nproc: number of processes (defaults to number of emails)
        batch_size: number of timestamps per batch (default: 50)
        start_idx: starting index in timestamp list (for splitting across machines)
        end_idx: ending index in timestamp list (for splitting across machines)
    """
    # Load timestamp list
    with open(timestamp_json, 'r') as f:
        data = json.load(f)

    timestamp_list = data['timestamps']

    # Apply index filtering
    if start_idx is not None or end_idx is not None:
        timestamp_list = timestamp_list[start_idx:end_idx]
        print(f"Processing subset: indices {start_idx} to {end_idx} ({len(timestamp_list)} timestamps)")

    # Handle email list and process count
    if isinstance(jsoc_emails, str):
        jsoc_emails = [jsoc_emails]

    if nproc is None:
        nproc = len(jsoc_emails)

    print(f"Total timestamps to download: {len(timestamp_list)}")
    print(f"Using {nproc} processes with {len(jsoc_emails)} unique emails")
    print(f"Batch size: {batch_size}")
    print(f"AIA download directory: {aia_download_dir}")

    # Create output directory
    os.makedirs(aia_download_dir, exist_ok=True)

    # Create batches
    timestamp_batches = []
    for i in range(0, len(timestamp_list), batch_size):
        timestamp_batches.append(timestamp_list[i:i+batch_size])

    print(f"Split into {len(timestamp_batches)} batches\n")

    all_results = []

    if nproc == 1:
        # Sequential processing
        print("Processing sequentially...")
        email_manager = EmailManager(jsoc_emails)
        global global_email_manager
        global_email_manager = email_manager

        for batch_idx, batch in enumerate(tqdm(timestamp_batches, desc="Processing batches")):
            batch_results = download_batch(batch, aia_download_dir, process_id=0)
            all_results.extend(batch_results)
    else:
        # Parallel processing
        print("Processing in parallel...")
        email_manager = EmailManager(jsoc_emails)

        pool_args = [
            (batch, aia_download_dir, idx % nproc)
            for idx, batch in enumerate(timestamp_batches)
        ]

        with multiprocessing.Pool(
            processes=nproc,
            initializer=init_pool,
            initargs=(email_manager,)
        ) as pool:
            batch_results = pool.starmap(download_batch, pool_args)

        # Flatten results
        for batch_result in batch_results:
            all_results.extend(batch_result)

    # Summarize results
    success_count = sum(1 for r in all_results if r['status'] == 'success')
    already_exists_count = sum(1 for r in all_results if r['status'] == 'already_exists')
    error_count = sum(1 for r in all_results if r['status'] == 'error')
    incomplete_count = sum(1 for r in all_results if r['status'] in ['incomplete_channels', 'download_incomplete'])

    print("\n" + "="*80)
    print("Download complete!")
    print(f"Total timestamps: {len(all_results)}")
    print(f"Successfully downloaded: {success_count}")
    print(f"Already existed: {already_exists_count}")
    print(f"Incomplete channels: {incomplete_count}")
    print(f"Errors: {error_count}")

    # Save results log
    log_file = os.path.splitext(timestamp_json)[0] + "_download_log.json"
    with atomic_path(log_file) as temporary, open(temporary, "w") as f:
        json.dump({
            'summary': {
                'total': len(all_results),
                'success': success_count,
                'already_exists': already_exists_count,
                'incomplete': incomplete_count,
                'errors': error_count
            },
            'results': all_results
        }, f, indent=2)

    print(f"Detailed log saved to: {log_file}")

    return error_count + incomplete_count


def main():
    parser = argparse.ArgumentParser(
        description="Step 2: Download AIA data from timestamp list"
    )

    parser.add_argument(
        '--timestamp_json',
        type=str,
        required=True,
        help='Path to JSON file with timestamp list (from step 1)'
    )

    parser.add_argument(
        '--aia_download_dir',
        type=str,
        required=True,
        help='Directory to download/cache AIA data'
    )

    parser.add_argument(
        '--jsoc_emails',
        type=str,
        nargs='+',
        required=True,
        help='JSOC account email(s) for downloading AIA data'
    )

    parser.add_argument(
        '--nproc',
        type=int,
        default=None,
        help='Number of processes (defaults to number of emails)'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=50,
        help='Number of timestamps per batch (default: 50)'
    )

    parser.add_argument(
        '--start_idx',
        type=int,
        default=None,
        help='Starting index in timestamp list (for splitting across machines)'
    )

    parser.add_argument(
        '--end_idx',
        type=int,
        default=None,
        help='Ending index in timestamp list (for splitting across machines)'
    )

    args = parser.parse_args()

    if args.batch_size < 1 or (args.nproc is not None and args.nproc < 1):
        parser.error("Batch size and worker count must be positive")
    failures = download_aia_from_list(
        timestamp_json=args.timestamp_json,
        aia_download_dir=args.aia_download_dir,
        jsoc_emails=args.jsoc_emails,
        nproc=args.nproc,
        batch_size=args.batch_size,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )


    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
