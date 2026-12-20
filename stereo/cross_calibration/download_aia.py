#!/usr/bin/env python3
"""
Download paired AIA data for calibration timestamps using DRMS batch queries.

For each batch of timestamps, builds a single JSOC query for each wavelength
(171, 193, 304 Å), exports and downloads in one request, then applies aiapy
degradation correction + exposure normalization and saves as NPZ per timestamp.

Usage:
    python -m stereo.cross_calibration.download_aia \
        --timestamps data/calibration/calibration_timestamps.json \
        --output-dir /path/to/aia_calibration_data \
        --jsoc-email you@example.org \
        --batch-size 50
"""

import argparse
from common.files import atomic_path
import json
import os
import queue
import shutil
import tempfile
import sys
import threading
import time
import warnings
from datetime import datetime

import astropy.units as u
import drms
import numpy as np
import sunpy.map
from dateutil import parser as date_parser

from aiapy.calibrate import degradation
from aiapy.calibrate.utils import get_correction_table


# AIA wavelengths to download (paired with STEREO 171, 195, 304)
AIA_WAVELENGTHS = [171, 193, 304]


def get_correction_table_cached(cache_path=None):
    """Load the JSOC correction table, caching to avoid repeated downloads."""
    if cache_path and os.path.exists(cache_path):
        import pickle
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    table = get_correction_table("JSOC")

    if cache_path:
        import pickle
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with atomic_path(cache_path) as temporary, open(temporary, "wb") as f:
            pickle.dump(table, f)
    return table


def process_aia_fits(fits_path, corr_table):
    """Load AIA FITS, apply degradation correction and exposure normalization.

    Use the original JSOC table for the cross-calibration observations.
    """
    aia_map = sunpy.map.Map(fits_path)
    data = aia_map.data.astype(np.float64)

    # Degradation correction
    factor = degradation(aia_map.wavelength, aia_map.date, correction_table=corr_table)
    d = float(np.asarray(factor.value).item())

    # Exposure normalization
    exposure = float(aia_map.exposure_time / u.s)
    if exposure <= 0:
        warnings.warn(f"Invalid exposure time {exposure}s for {fits_path}")
        exposure = 1.0

    # Rotate into the same orientation as paired AIA samples.
    corrected = data[::-1, ::-1] / (d * exposure)

    return corrected.astype(np.float32)


def download_batch(ts_batch, output_dir, jsoc_email, tmp_base, batch_id):
    """Download AIA FITS files for a batch of timestamps.

    Returns
    -------
    dict or None
        {wav: [fits_paths]}, parsed timestamps, and tmp dir info,
        or None on failure.
    """
    # Filter to timestamps not yet done
    todo = []
    for ts_str in ts_batch:
        npz_path = os.path.join(output_dir, f"aia_{ts_str}.npz")
        if not os.path.exists(npz_path):
            todo.append(ts_str)

    if not todo:
        return None

    # Parse timestamps to JSOC format
    parsed = []
    for ts_str in todo:
        dt = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
        parsed.append((ts_str, dt))

    time_list = ", ".join(dt.strftime("%Y.%m.%d_%H:%M:%S")
                          for _, dt in parsed)

    client = drms.Client(email=jsoc_email)

    # Use batch-specific tmp dir to avoid conflicts with concurrent processing
    os.makedirs(tmp_base, exist_ok=True)
    batch_tmp = tempfile.mkdtemp(prefix=f"dl_batch_{batch_id}_", dir=tmp_base)
    try:
        files = export_channels(client, time_list, batch_tmp)
    except Exception:
        shutil.rmtree(batch_tmp, ignore_errors=True)
        raise
    if files is None:
        shutil.rmtree(batch_tmp, ignore_errors=True)
        return None
    return {"wav_files": files, "parsed": parsed, "batch_tmp": batch_tmp}


def export_channels(client, time_list, batch_tmp):
    wav_files = {}
    for wav in AIA_WAVELENGTHS:
        query_str = f"aia.lev1_euv_12s[{time_list}][{wav}]"

        try:
            header, segment = client.query(
                query_str, key="T_REC,WAVELNTH", seg="image",
            )

            if header is None or len(header) == 0:
                print(f"    No records for {wav}Å")
                return None

            export = client.export(query_str, method="url", protocol="fits")
            export.wait()

            if not export.has_succeeded():
                print(f"    Export failed for {wav}Å")
                return None

            wav_dir = os.path.join(batch_tmp, f"batch_{wav}")
            os.makedirs(wav_dir, exist_ok=True)
            export.download(wav_dir)

            wav_files[wav] = [
                os.path.join(wav_dir, f)
                for f in os.listdir(wav_dir)
                if f.endswith(".fits") and "spikes" not in f
            ]

        except Exception as e:
            print(f"    Error downloading {wav}Å batch: {e}")
            return None

        time.sleep(1.5)

    return wav_files


def process_batch(dl_result, output_dir, corr_table):
    """Process downloaded FITS files into NPZ.

    Returns
    -------
    int, int
        (n_success, n_fail) counts.
    """
    wav_files = dl_result["wav_files"]
    parsed = dl_result["parsed"]

    n_success = 0
    n_fail = 0

    for ts_str, target_dt in parsed:
        npz_path = os.path.join(output_dir, f"aia_{ts_str}.npz")
        channels = {}
        all_ok = True

        for wav in AIA_WAVELENGTHS:
            files = wav_files.get(wav, [])
            if not files:
                all_ok = False
                break

            best_file = None
            min_diff = float("inf")

            for fpath in files:
                fname = os.path.basename(fpath)
                try:
                    parts = fname.split(".")
                    if len(parts) >= 3:
                        file_dt = date_parser.parse(
                            parts[2]).replace(tzinfo=None)
                        diff = abs((file_dt - target_dt).total_seconds())
                        if diff < min_diff:
                            min_diff = diff
                            best_file = fpath
                except Exception:
                    continue

            if best_file is None or min_diff > 120:
                print(f"    [{ts_str}] No matching {wav}Å file "
                      f"(best diff: {min_diff:.0f}s)")
                all_ok = False
                break

            try:
                corrected = process_aia_fits(best_file, corr_table)
                channels[f"aia_{wav}"] = corrected
            except Exception as e:
                print(f"    [{ts_str}] Error processing {wav}Å: {e}")
                all_ok = False
                break

        if all_ok and len(channels) == len(AIA_WAVELENGTHS):
            with atomic_path(npz_path) as temporary:
                np.savez_compressed(temporary, **channels)
            n_success += 1
        else:
            n_fail += 1

    return n_success, n_fail


def processing_worker(process_queue, output_dir, corr_table, results):
    """Background worker that processes batches from the queue."""
    while True:
        item = process_queue.get()
        if item is None:  # Poison pill = shutdown
            process_queue.task_done()
            break
        batch_idx, dl_result = item
        try:
            n_success, n_fail = process_batch(dl_result, output_dir, corr_table)
            print(f"  [Process batch {batch_idx}] {n_success} success, {n_fail} fail")
            sys.stdout.flush()
            results.append((n_success, n_fail))
        except Exception as e:
            print(f"  [Process batch {batch_idx}] Error: {e}")
            sys.stdout.flush()
            n_todo = len(dl_result["parsed"])
            results.append((0, n_todo))
        finally:
            shutil.rmtree(dl_result["batch_tmp"], ignore_errors=True)
            process_queue.task_done()


def main():
    parser = argparse.ArgumentParser(
        description="Download paired AIA data for calibration (DRMS batch)"
    )
    parser.add_argument("--timestamps",
                        default="data/calibration/calibration_timestamps.json",
                        help="Path to calibration timestamps JSON")
    parser.add_argument("--output-dir", required=True,
                        help="Base directory for output NPZ files")
    parser.add_argument("--jsoc-email", required=True,
                        help="JSOC notification email for data export")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Number of timestamps per DRMS batch query")
    parser.add_argument("--corr-table-cache",
                        default="data/calibration/aia_corr_table.pkl",
                        help="Cache path for AIA correction table")
    args = parser.parse_args()

    with open(args.timestamps) as f:
        timestamps = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    # Count already done
    todo = [ts for ts in timestamps
            if not os.path.exists(
                os.path.join(args.output_dir, f"aia_{ts}.npz"))]
    n_skip = len(timestamps) - len(todo)
    if n_skip > 0:
        print(f"Skipping {n_skip} already downloaded, {len(todo)} remaining")

    if not todo:
        print("All timestamps already downloaded.")
        return

    # Load correction table once
    print("Loading AIA degradation correction table ...")
    corr_table = get_correction_table_cached(args.corr_table_cache)

    # Pipeline: download in main thread, process in background thread
    n_batches = (len(todo) + args.batch_size - 1) // args.batch_size
    tmp_base = os.path.join(args.output_dir, "tmp_fits")

    process_queue = queue.Queue(maxsize=2)
    results = []  # list of (n_success, n_fail) filled by worker

    worker = threading.Thread(
        target=processing_worker,
        args=(process_queue, args.output_dir, corr_table, results),
        daemon=True,
    )
    worker.start()

    n_download_fail = 0
    for batch_idx in range(n_batches):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(todo))
        batch = todo[start:end]

        print(f"\n[Download batch {batch_idx+1}/{n_batches}] "
              f"Timestamps {start+1}-{end} of {len(todo)} ...")
        sys.stdout.flush()

        dl_result = download_batch(
            batch, args.output_dir, args.jsoc_email, tmp_base, batch_idx,
        )

        if dl_result is None:
            print(f"  [Download batch {batch_idx+1}] skipped or failed")
            n_download_fail += len(batch)
        else:
            # Hand off to background processing thread
            process_queue.put((batch_idx + 1, dl_result))

        if batch_idx < n_batches - 1:
            time.sleep(2)

    # Signal worker to stop and wait for all processing to finish
    process_queue.put(None)
    worker.join()

    total_success = sum(s for s, _ in results)
    total_fail = sum(f for _, f in results) + n_download_fail

    print(f"\nDone: {total_success} downloaded, {n_skip} skipped, "
          f"{total_fail} failed")
    if total_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
