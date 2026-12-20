"""
Download HMI Stokes vector (hmi.S_720s) from JSOC using DRMS.

Downloads full-disk Stokes I, Q, U, V data at a specified cadence
over a date range. Single-process sequential download to avoid
JSOC dropping connections. Features:
  - Chunked date ranges to avoid JSOC export limits
  - Resume capability (skips already downloaded timestamps)
  - Retry with backoff on failure

Example usage:
    python -m hmi.download_stokes \
        --output_dir ./data/stokes \
        --jsoc_email you@example.org \
        --start_date 2022-01-01 \
        --end_date 2022-02-01 \
        --cadence 4h \
        --chunk_days 45

The query used is:
    hmi.S_720s[2022.01.01_00:00:00-2024.12.31_23:59:59@4h]{I0..I5,Q0..Q5,U0..U5,V0..V5}
"""

import os
import argparse
import time
import random
from tempfile import TemporaryDirectory
import re
from datetime import datetime, timedelta
from tqdm import tqdm

import drms


STOKES_BASES = ['I', 'Q', 'U', 'V']
STOKES_SEGMENTS = [f'{base}{i}' for base in STOKES_BASES for i in range(6)]
EXPORT_BATCH_SIZE = 100


def t_rec_to_jsoc_time(t_rec):
    """Convert JSOC T_REC (possibly with timezone suffix) to query time token."""
    return str(t_rec).split('_TAI')[0].split('_UTC')[0]


def normalize_fits_duplicate_suffix(fname):
    """Collapse duplicate suffixes: '*.fits.1' -> '*.fits', '*.fits.gz.2' -> '*.fits.gz'."""
    return re.sub(r'(\.fits(?:\.gz)?)\.\d+$', r'\1', fname, flags=re.IGNORECASE)


def has_complete_stokes(directory, ts_dir_name):
    """True if all Stokes segment FITS files for this timestamp are present.

    This accepts minor filename variations (e.g. case differences, extra tokens,
    .fits.gz) as long as timestamp + segment are represented in the filename.
    """
    if not os.path.isdir(directory):
        return False

    try:
        files = [f for f in os.listdir(directory) if f.lower().endswith(('.fits', '.fits.gz'))]
    except Exception:
        return False

    if not files:
        return False

    # Require all 24 expected segment tokens: I0..I5, Q0..Q5, U0..U5, V0..V5.
    found_segments = set()
    ts_upper = ts_dir_name.upper()

    for fname in files:
        up = fname.upper()

        # Ensure this file belongs to this timestamp directory.
        if ts_upper not in up:
            continue

        # Parse dot-delimited tokens to find segment names like I0, Q3, V5.
        for part in fname.split('.'):
            seg = part.upper()
            if seg in STOKES_SEGMENTS:
                found_segments.add(seg)

    return all(seg in found_segments for seg in STOKES_SEGMENTS)


def download_chunk(start_dt, end_dt, output_dir, jsoc_email,
                   cadence_str='4h', max_retries=3):
    """
    Download one date-range chunk of hmi.S_720s data.

    Args:
        start_dt: start datetime
        end_dt: end datetime
        output_dir: base output directory
        jsoc_email: JSOC registered email
        cadence_str: cadence string for JSOC (e.g. '4h', '1h', '12m')
        max_retries: number of retries on failure

    Returns:
        dict with status info
    """
    tag = "Main"

    start_str = start_dt.strftime('%Y.%m.%d_%H:%M:%S')
    end_str = end_dt.strftime('%Y.%m.%d_%H:%M:%S')
    query = f'hmi.S_720s[{start_str}-{end_str}@{cadence_str}]'

    chunk_label = f"{start_dt.strftime('%Y%m%d')}-{end_dt.strftime('%Y%m%d')}"
    print(f"[{tag}] Query range: {start_str} -> {end_str}")
    print(f"[{tag}] Query: {query}")

    for attempt in range(1, max_retries + 1):
        try:
            client = drms.Client(email=jsoc_email)

            # --- Query to check record count ---------------------------------
            print(f"[{tag}] Querying metadata (attempt {attempt}/{max_retries})...")
            print(f"[{tag}] Sending metadata query to JSOC now: {query}")
            keys, segments = client.query(
                query,
                key='T_REC,QUALITY',
                seg=','.join(STOKES_SEGMENTS),
            )

            if keys is None or len(keys) == 0:
                print(f"[{tag}] No records found for chunk {chunk_label}")
                return {'chunk': chunk_label, 'status': 'no_records', 'count': 0}

            n_records = len(keys)
            print(f"[{tag}] Found {n_records} records for chunk {chunk_label}")

            # --- Check which timestamps are already downloaded ----------------
            timestamps_to_download = []
            already_have = 0
            for _, row in keys.iterrows():
                t_rec = row['T_REC']  # e.g. "2022.01.01_00:00:00_TAI"
                ts_dir_name = datetime.strptime(
                    t_rec_to_jsoc_time(t_rec), "%Y.%m.%d_%H:%M:%S"
                ).strftime("%Y%m%d_%H%M%S")
                ts_dir = os.path.join(output_dir, ts_dir_name)
                if has_complete_stokes(ts_dir, ts_dir_name):
                    already_have += 1
                else:
                    timestamps_to_download.append(t_rec_to_jsoc_time(t_rec))

            if already_have > 0:
                print(f"[{tag}] Skipping {already_have} already-downloaded timestamps")

            if not timestamps_to_download:
                print(f"[{tag}] All {n_records} timestamps already downloaded for {chunk_label}")
                return {
                    'chunk': chunk_label, 'status': 'already_exists',
                    'count': n_records, 'skipped': already_have
                }

            # --- Export only missing timestamps -------------------------------
            print(f"[{tag}] Exporting {len(timestamps_to_download)} missing timestamps...")

            downloaded_count = 0
            for batch_idx in range(0, len(timestamps_to_download), EXPORT_BATCH_SIZE):
                batch_timestamps = timestamps_to_download[batch_idx:batch_idx + EXPORT_BATCH_SIZE]
                batch_timestamps = list(dict.fromkeys(batch_timestamps))
                time_list = ', '.join(batch_timestamps)
                recordset = f'hmi.S_720s[{time_list}]'

                print(
                    f"[{tag}] Export batch "
                    f"{batch_idx // EXPORT_BATCH_SIZE + 1}/"
                    f"{(len(timestamps_to_download) - 1) // EXPORT_BATCH_SIZE + 1} "
                    f"({len(batch_timestamps)} timestamps)"
                )
                print(f"[{tag}] Sending export request to JSOC now: {recordset}")

                export_request = client.export(recordset, method='url', protocol='fits')
                export_request.wait()

                if not export_request.has_succeeded():
                    raise RuntimeError(
                        f"Export failed (status={export_request.status})"
                    )

                # Only clean up files created by this export. Preserve existing observations.
                with TemporaryDirectory(dir=output_dir) as temporary:
                    for path in export_request.download(temporary).download:
                        name = normalize_fits_duplicate_suffix(os.path.basename(path))
                        stamp = re.search(r"\.(\d{8}_\d{6})_TAI\.", name, re.IGNORECASE)
                        if stamp is None:
                            raise ValueError(f"Unexpected Stokes filename {name}")
                        folder = os.path.join(output_dir, stamp[1])
                        os.makedirs(folder, exist_ok=True)
                        target = os.path.join(folder, name)
                        if not os.path.exists(target):
                            os.replace(path, target)
                            downloaded_count += 1

                for timestamp in batch_timestamps:
                    stamp = datetime.strptime(timestamp, "%Y.%m.%d_%H:%M:%S").strftime("%Y%m%d_%H%M%S")
                    if not has_complete_stokes(os.path.join(output_dir, stamp), stamp):
                        raise RuntimeError(f"Incomplete Stokes export for {stamp}")

            print(f"[{tag}] Chunk {chunk_label} done — {downloaded_count} files organised")
            return {
                'chunk': chunk_label, 'status': 'success',
                'count': n_records, 'downloaded_files': downloaded_count,
                'skipped': already_have
            }

        except Exception as e:
            print(f"[{tag}] Attempt {attempt} failed for {chunk_label}: {e}")
            if attempt < max_retries:
                wait = 10 * attempt + random.uniform(0, 5)
                print(f"[{tag}] Retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                import traceback
                traceback.print_exc()
                return {
                    'chunk': chunk_label, 'status': 'error',
                    'error': str(e)
                }


# ---------------------------------------------------------------------------
# Date-range chunking
# ---------------------------------------------------------------------------

def generate_chunks(start_dt, end_dt, chunk_days):
    """Split [start_dt, end_dt] into sub-ranges of chunk_days length."""
    chunks = []
    cur = start_dt
    if chunk_days < 1 or start_dt > end_dt:
        raise ValueError("Expected a positive chunk length and an ordered date range")
    # Query endpoints are inclusive. Keep successive chunks aligned to midnight.
    while cur <= end_dt:
        chunk_end = min(cur + timedelta(days=chunk_days) - timedelta(seconds=1), end_dt)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(seconds=1)
    return chunks


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def download_hmi_stokes(output_dir, jsoc_email, start_date, end_date,
                        cadence='4h', chunk_days=30):
    """
    Download hmi.S_720s Stokes I/Q/U/V over a date range.
    Single-process sequential download.

    Args:
        output_dir: directory to store downloaded FITS files
        jsoc_email: JSOC registered email
        start_date: start date string 'YYYY-MM-DD'
        end_date: end date string 'YYYY-MM-DD'
        cadence: JSOC cadence string (default '4h')
        chunk_days: days per chunk for JSOC exports
    """
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d').replace(
        hour=23, minute=59, second=59
    )

    os.makedirs(output_dir, exist_ok=True)

    chunks = generate_chunks(start_dt, end_dt, chunk_days)

    print("=" * 70)
    print("HMI Stokes Vector (hmi.S_720s) Downloader")
    print("=" * 70)
    print(f"  Date range : {start_dt.strftime('%Y-%m-%d')} → {end_dt.strftime('%Y-%m-%d')}")
    print(f"  Cadence    : {cadence}")
    print(f"  Output dir : {output_dir}")
    print(f"  Chunks     : {len(chunks)} (≤{chunk_days} days each)")
    print("=" * 70 + "\n")

    all_results = []

    for idx, (c_start, c_end) in enumerate(tqdm(chunks, desc="Chunks")):
        print(
            f"\n[Main] Chunk {idx + 1}/{len(chunks)} range: "
            f"{c_start.strftime('%Y.%m.%d_%H:%M:%S')} -> "
            f"{c_end.strftime('%Y.%m.%d_%H:%M:%S')}"
        )
        result = download_chunk(
            c_start, c_end, output_dir, jsoc_email,
            cadence_str=cadence,
        )
        all_results.append(result)
        # Brief pause between chunks to be gentle on JSOC
        if idx < len(chunks) - 1:
            time.sleep(2)

    # --- Summary ---
    success = sum(1 for r in all_results if r['status'] == 'success')
    exists  = sum(1 for r in all_results if r['status'] == 'already_exists')
    errors  = sum(1 for r in all_results if r['status'] == 'error')
    no_rec  = sum(1 for r in all_results if r['status'] == 'no_records')

    print("\n" + "=" * 70)
    print("Download Summary")
    print("=" * 70)
    print(f"  Total chunks      : {len(all_results)}")
    print(f"  Success           : {success}")
    print(f"  Already existed   : {exists}")
    print(f"  No records        : {no_rec}")
    print(f"  Errors            : {errors}")
    print("=" * 70)

    if errors:
        print("\nFailed chunks:")
        for r in all_results:
            if r['status'] == 'error':
                print(f"  {r['chunk']}: {r.get('error', 'unknown')}")

    # Verify final counts
    total_dirs = 0
    complete_dirs = 0
    if os.path.isdir(output_dir):
        for d in os.listdir(output_dir):
            dp = os.path.join(output_dir, d)
            if os.path.isdir(dp) and not d.startswith('_'):
                total_dirs += 1
                if has_complete_stokes(dp, d):
                    complete_dirs += 1

    print(f"\nOn-disk verification:")
    print(f"  Timestamp directories      : {total_dirs}")
    print(f"  Complete (≥{len(STOKES_SEGMENTS)} FITS files) : {complete_dirs}")
    print(f"  Incomplete                 : {total_dirs - complete_dirs}")
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Download HMI Stokes vector (hmi.S_720s) from JSOC"
    )
    parser.add_argument(
        '--output_dir', type=str, required=True,
        help='Directory to store downloaded FITS files'
    )
    parser.add_argument(
        '--jsoc_email', type=str, required=True,
        help='JSOC registered email for data export'
    )
    parser.add_argument(
        '--start_date', type=str, default='2022-01-01',
        help='Start date YYYY-MM-DD (default: 2022-01-01)'
    )
    parser.add_argument(
        '--end_date', type=str, default='2024-12-31',
        help='End date YYYY-MM-DD (default: 2024-12-31)'
    )
    parser.add_argument(
        '--cadence', type=str, default='4h',
        help='Cadence string for JSOC query (default: 4h)'
    )
    parser.add_argument(
        '--chunk_days', type=int, default=30,
        help='Days per export chunk (default: 30). Smaller values '
             'are safer against JSOC timeouts.'
    )

    args = parser.parse_args()

    errors = download_hmi_stokes(
        output_dir=args.output_dir,
        jsoc_email=args.jsoc_email,
        start_date=args.start_date,
        end_date=args.end_date,
        cadence=args.cadence,
        chunk_days=args.chunk_days,
    )
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
