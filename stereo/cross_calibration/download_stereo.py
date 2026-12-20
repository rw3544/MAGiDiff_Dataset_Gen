#!/usr/bin/env python3
"""
Download STEREO-A Level 0.5 EUVI data for calibration timestamps.

For each timestamp in calibration_timestamps.json, queries VSO for
STEREO-A EUVI at 171, 195, 304 Å within a tolerance window and
downloads the closest match.

Downloaded files are raw Level 0.5 — run secchi_prep (GDL/SolarSoft)
to calibrate to Level 1 before computing quantiles.

Usage:
    python -m stereo.cross_calibration.download_stereo \
        --timestamps data/calibration/calibration_timestamps.json \
        --output-dir /path/to/stereo_calibration_data \
        --jsoc-email you@example.org
"""

import argparse
from common.files import atomic_path
import json
import os
import time
from datetime import datetime, timedelta

import astropy.units as u
from sunpy.net import Fido, attrs as a


WAVELENGTHS = [171, 195, 304]


def download_for_timestamp(ts_str, output_dir, tolerance_min=10,
                            max_conn=4, delay=0.5):
    """Download STEREO-A EUVI FITS for a single timestamp.

    Parameters
    ----------
    ts_str : str
        Timestamp in YYYYMMDD_HHMMSS format.
    output_dir : str
        Base output directory. Files saved to {output_dir}/{wavelength}_raw/.
    tolerance_min : float
        Search window half-width in minutes.
    max_conn : int
        Max concurrent download connections.
    delay : float
        Delay between downloads in seconds.

    Returns
    -------
    dict or None
        {171: path, 195: path, 304: path} if all channels found, else None.
    """
    target_dt = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
    tol = timedelta(minutes=tolerance_min)
    t_start = target_dt - tol
    t_end = target_dt + tol

    result = {}
    for wav in WAVELENGTHS:
        wav_dir = os.path.join(output_dir, f"{wav}_raw")
        os.makedirs(wav_dir, exist_ok=True)

        try:
            search = Fido.search(
                a.Time(t_start, t_end),
                a.Source("STEREO_A"),
                a.Instrument("EUVI"),
                a.Wavelength(wav * u.angstrom, wav * u.angstrom),
            )

            if len(search) == 0 or len(search[0]) == 0:
                print(f"  [{ts_str}] No {wav}Å data found")
                return None

            # Pick the closest to target time
            table = search[0]
            times = table['Start Time'].to_datetime()
            diffs = [abs((t - target_dt).total_seconds()) for t in times]
            best_idx = diffs.index(min(diffs))

            fetched = Fido.fetch(
                table[best_idx:best_idx + 1],
                path=os.path.join(wav_dir, "{file}"),
                max_conn=max_conn,
                overwrite=False,
                progress=False,
            )

            if fetched:
                result[wav] = os.path.abspath(fetched[0])
            else:
                print(f"  [{ts_str}] Failed to fetch {wav}Å")
                return None

            if delay > 0:
                time.sleep(delay)

        except Exception as e:
            print(f"  [{ts_str}] Error fetching {wav}Å: {e}")
            return None

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Download STEREO-A EUVI data for calibration timestamps"
    )
    parser.add_argument("--timestamps",
                        default="data/calibration/calibration_timestamps.json",
                        help="Path to calibration timestamps JSON")
    parser.add_argument("--output-dir", required=True,
                        help="Base directory for downloaded FITS files")
    parser.add_argument("--tolerance-min", type=float, default=10,
                        help="Search window half-width in minutes")
    parser.add_argument("--max-conn", type=int, default=4,
                        help="Max concurrent download connections")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay between downloads in seconds")
    parser.add_argument("--resume", action="store_true",
                        help="Skip timestamps that already have a mapping entry")
    args = parser.parse_args()

    with open(args.timestamps) as f:
        timestamps = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    # Track which timestamps succeeded
    mapping_file = os.path.join(args.output_dir, "stereo_calibration_mapping.json")
    if args.resume and os.path.exists(mapping_file):
        with open(mapping_file) as f:
            mapping = json.load(f)
    else:
        mapping = {}

    n_total = len(timestamps)
    n_done = 0
    n_skip = 0
    n_fail = 0

    for i, ts_str in enumerate(timestamps):
        if ts_str in mapping:
            n_skip += 1
            continue

        print(f"[{i+1}/{n_total}] Downloading STEREO for {ts_str} ...")
        result = download_for_timestamp(
            ts_str, args.output_dir,
            tolerance_min=args.tolerance_min,
            max_conn=args.max_conn,
            delay=args.delay,
        )

        if result is not None:
            mapping[ts_str] = {str(k): v for k, v in result.items()}
            n_done += 1
        else:
            n_fail += 1

        # Save mapping periodically
        if (i + 1) % 10 == 0 or i == n_total - 1:
            with atomic_path(mapping_file) as temporary, open(temporary, "w") as f:
                json.dump(mapping, f, indent=2)

    # Final save
    with atomic_path(mapping_file) as temporary, open(temporary, "w") as f:
        json.dump(mapping, f, indent=2)

    print(f"\nDone: {n_done} downloaded, {n_skip} skipped, {n_fail} failed")
    print(f"Mapping saved to: {mapping_file}")


if __name__ == "__main__":
    main()
