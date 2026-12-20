#!/usr/bin/env python3
"""
Download GOES SUVI Level-2 composite images from NOAA NCEI archive.

Supports GOES-16 and GOES-18.
Downloads 5 EUV channels (94, 131, 171, 195, 304 Å) and aligns
them temporally into quintuplets at a configurable cadence.

Data source:
    https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/
    goes/goes{16,18}/l2/data/suvi-l2-ci{WAV}/YYYY/MM/DD/

Example usage:
    python -m goes.download --satellite g16 --start_date 2022-01-01 --end_date 2022-12-31 \
        --cadence_min 240 --output_dir /path/to/output

    python -m goes.download --satellite both --start_date 2022-01-01 --end_date 2024-12-31 \
        --cadence_min 240 --output_dir /path/to/output
"""

import os
import re
import argparse
from common.files import atomic_path
import requests
import datetime
import time
from html.parser import HTMLParser

import pandas as pd


# ── Configuration ────────────────────────────────────────────────────────

NCEI_BASE = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"

WAVELENGTHS = (94, 131, 171, 195, 304)

WAV_CODES = {
    94:  "ci094",
    131: "ci131",
    171: "ci171",
    195: "ci195",
    304: "ci304",
}

SATELLITE_NAMES = {
    "g16": "goes16",
    "g18": "goes18",
}

# Regex to parse SUVI L2 composite filenames
# Example: dr_suvi-l2-ci171_g16_s20220101T000400Z_e20220101T001200Z_v1-0-2.fits
SUVI_FNAME_RE = re.compile(
    r"dr_suvi-l2-(?P<product>ci\d{3})_(?P<sat>g\d{2})"
    r"_s(?P<start>\d{8}T\d{6}Z)"
    r"_e(?P<end>\d{8}T\d{6}Z)"
    r"_v[\d\-]+\.fits"
)


# ── HTML directory listing parser ────────────────────────────────────────

class NCEILinkParser(HTMLParser):
    """Extract .fits file links from an NCEI directory listing page."""

    def __init__(self):
        super().__init__()
        self.fits_files = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for attr_name, attr_val in attrs:
                if attr_name == "href" and attr_val and attr_val.endswith(".fits"):
                    self.fits_files.append(attr_val)


def list_fits_files(url, session=None, max_retries=3):
    """List .fits files in an NCEI directory listing URL."""
    sess = session or requests.Session()
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=60)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            parser = NCEILinkParser()
            parser.feed(resp.text)
            return parser.fits_files
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"[WARN] Failed to list {url}: {e}")
                return []


def parse_suvi_filename(fname):
    """Parse a SUVI L2 filename. Returns dict with keys: product, sat, start_dt, end_dt, mid_dt."""
    m = SUVI_FNAME_RE.match(fname)
    if not m:
        return None
    start_dt = datetime.datetime.strptime(m.group("start"), "%Y%m%dT%H%M%SZ")
    end_dt = datetime.datetime.strptime(m.group("end"), "%Y%m%dT%H%M%SZ")
    mid_dt = start_dt + (end_dt - start_dt) / 2
    return {
        "product": m.group("product"),
        "satellite": m.group("sat"),
        "start_dt": start_dt,
        "end_dt": end_dt,
        "mid_dt": mid_dt,
        "filename": fname,
    }


# ── Discovery: list available files per day per channel ──────────────────

def discover_day_files(satellite, wav, date, session=None):
    """
    List all SUVI L2 FITS files for a given satellite, wavelength, and date.

    Returns list of dicts with parsed metadata.
    """
    sat_name = SATELLITE_NAMES[satellite]
    wav_code = WAV_CODES[wav]
    url = (
        f"{NCEI_BASE}/{sat_name}/l2/data/suvi-l2-{wav_code}/"
        f"{date.year:04d}/{date.month:02d}/{date.day:02d}/"
    )

    fnames = list_fits_files(url, session=session)
    parsed = []
    for fname in fnames:
        info = parse_suvi_filename(fname)
        if info is not None:
            info["url"] = url + fname
            info["wavelength"] = wav
            parsed.append(info)
    return parsed


def discover_month_files(satellite, wavelengths, year, month, session=None, *, start_date, end_date):
    """
    Discover all L2 files for a given satellite, list of wavelengths,
    and month (year, month).

    Returns dict: {wavelength: [file_info_dicts]} sorted by mid_dt.
    """
    import calendar
    n_days = calendar.monthrange(year, month)[1]
    result = {wav: [] for wav in wavelengths}

    for day in range(1, n_days + 1):
        date = datetime.date(year, month, day)
        # Only query the requested days in the first and last month.
        if not start_date <= date <= end_date:
            continue
        for wav in wavelengths:
            files = discover_day_files(satellite, wav, date, session=session)
            result[wav].extend(files)

    # Sort by mid_dt
    for wav in wavelengths:
        result[wav].sort(key=lambda x: x["mid_dt"])

    return result


# ── Temporal alignment ───────────────────────────────────────────────────

def align_quintuplets(file_lists, wavelengths, tolerance_min=10):
    """
    Align multi-channel observations into quintuplets using merge_asof.

    Args:
        file_lists: dict {wavelength: [file_info_dicts]}
        wavelengths: tuple of wavelengths (reference is 171)
        tolerance_min: max allowed misalignment in minutes

    Returns:
        DataFrame with columns: t_ref, t094, t131, t171, t195, t304,
                                file094, file131, file171, file195, file304,
                                url094, url131, url171, url195, url304
    """
    tol = pd.Timedelta(minutes=tolerance_min)

    # Build per-channel DataFrames
    dfs = {}
    for wav in wavelengths:
        records = file_lists.get(wav, [])
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        df = df.rename(columns={"mid_dt": f"t{wav:03d}"})
        df[f"file{wav:03d}"] = df["filename"]
        df[f"url{wav:03d}"] = df["url"]
        # Keep only needed columns
        df = df[[f"t{wav:03d}", f"file{wav:03d}", f"url{wav:03d}"]].copy()
        df = df.sort_values(f"t{wav:03d}").reset_index(drop=True)
        dfs[wav] = df

    # Use 171 as reference channel
    ref_wav = 171
    aligned = dfs[ref_wav].copy()

    for wav in wavelengths:
        if wav == ref_wav:
            continue
        aligned = pd.merge_asof(
            aligned.sort_values(f"t{ref_wav:03d}"),
            dfs[wav].sort_values(f"t{wav:03d}"),
            left_on=f"t{ref_wav:03d}",
            right_on=f"t{wav:03d}",
            tolerance=tol,
            direction="nearest",
        )

    # Drop rows with any missing channel
    aligned = aligned.dropna(axis=0).reset_index(drop=True)
    return aligned


def sample_cadence(aligned_df, ref_col, cadence_min):
    """Subsample aligned quintuplets at a uniform cadence."""
    if aligned_df.empty:
        return aligned_df

    t_min = aligned_df[ref_col].min()
    t_max = aligned_df[ref_col].max()
    grid = pd.date_range(t_min, t_max, freq=f"{cadence_min}min")
    half = pd.Timedelta(minutes=cadence_min / 2)

    selected = []
    for t in grid:
        diffs = (aligned_df[ref_col] - t).abs()
        idx = diffs.idxmin()
        if diffs.loc[idx] <= half:
            selected.append(aligned_df.loc[idx])

    if not selected:
        return pd.DataFrame()
    return pd.DataFrame(selected).reset_index(drop=True)


# ── Download ─────────────────────────────────────────────────────────────

def download_file(url, dest_path, session=None, max_retries=3):
    """Download a single file with retry."""
    if os.path.exists(dest_path):
        return dest_path

    sess = session or requests.Session()
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=120, stream=True)
            resp.raise_for_status()
            with atomic_path(dest_path) as temporary, open(temporary, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
            return dest_path
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"[ERROR] Failed to download {url}: {e}")
                return None


def download_quintuplets(sample_df, base_dir, satellite, wavelengths,
                         session=None):
    """
    Download all FITS files for the sampled quintuplets.

    Saves to: base_dir/{WAV}_raw/{filename}
    Updates sample_df with local file paths.
    Creates/appends timestamp_to_file_mapping.csv.
    """
    mapping_file = os.path.join(base_dir, "timestamp_to_file_mapping.csv")
    if os.path.exists(mapping_file):
        existing_df = pd.read_csv(mapping_file)
        existing_trefs = set(existing_df["t_ref"])
    else:
        existing_df = pd.DataFrame()
        existing_trefs = set()

    mapping = []

    for _, row in sample_df.iterrows():
        t_ref = row["t171"].strftime("%Y%m%d_%H%M%S")
        if t_ref in existing_trefs:
            print(f"[INFO] Skipping already-mapped quintuplet {t_ref}")
            continue

        entry = {
            "t_ref": t_ref,
            "satellite": satellite,
        }
        for wav in wavelengths:
            entry[f"t{wav:03d}"] = row[f"t{wav:03d}"].isoformat()

        # Download each channel
        all_ok = True
        for wav in wavelengths:
            url = row[f"url{wav:03d}"]
            fname = row[f"file{wav:03d}"]
            chan_dir = os.path.join(base_dir, f"{wav:03d}_raw")
            os.makedirs(chan_dir, exist_ok=True)
            dest_path = os.path.join(chan_dir, fname)

            result = download_file(url, dest_path, session=session)
            if result:
                entry[f"file{wav:03d}"] = result
            else:
                entry[f"file{wav:03d}"] = None
                all_ok = False

        if all_ok:
            mapping.append(entry)
            existing_trefs.add(t_ref)
        else:
            print(f"[WARN] Incomplete quintuplet {t_ref}, skipping")

    # Save mapping
    new_df = pd.DataFrame(mapping)
    if not existing_df.empty and not new_df.empty:
        map_df = pd.concat([existing_df, new_df], ignore_index=True)
    elif not new_df.empty:
        map_df = new_df
    else:
        map_df = existing_df

    if not map_df.empty:
        with atomic_path(mapping_file) as temporary:
            map_df.to_csv(temporary, index=False)
        print(f"[INFO] Mapping table written to {mapping_file} ({len(map_df)} entries)")

    return map_df


# ── Main ─────────────────────────────────────────────────────────────────
"""
Usage Examples:

1. Download GOES-16 data for all of 2022 at 4-hour cadence:
    python -m goes.download --satellite g16 --start_date 2022-01-01 --end_date 2022-12-31 \
         --cadence_min 240 --output_dir ./suvi_data

2. Download both GOES-16 and GOES-18 for a specific month:
    python -m goes.download --satellite both --start_date 2023-06-01 --end_date 2023-06-30 \
         --cadence_min 240 --output_dir ./suvi_data

3. Download with tighter temporal tolerance (5 min) and higher cadence (hourly):
    python -m goes.download --satellite g18 --start_date 2024-01-01 --end_date 2024-01-31 \
         --cadence_min 60 --tolerance_min 5 --output_dir ./suvi_data

4. Download a 7-day period with default settings:
    python -m goes.download --satellite g16 --start_date 2023-03-15 --end_date 2023-03-21 \
         --output_dir ./suvi_data
"""

def main():
    parser = argparse.ArgumentParser(
        description="Download GOES SUVI Level-2 composite images from NOAA NCEI"
    )
    parser.add_argument(
        "--satellite", type=str, default="g16",
        choices=["g16", "g18", "both"],
        help="Which GOES satellite(s) to download from (default: g16)"
    )
    parser.add_argument(
        "--start_date", type=datetime.date.fromisoformat, required=True,
        help="Start date YYYY-MM-DD"
    )
    parser.add_argument(
        "--end_date", type=datetime.date.fromisoformat, required=True,
        help="End date YYYY-MM-DD"
    )
    parser.add_argument(
        "--cadence_min", type=int, default=240,
        help="Desired output cadence in minutes (default: 240 = 4 hours)"
    )
    parser.add_argument(
        "--tolerance_min", type=int, default=10,
        help="Max allowed cross-channel temporal misalignment in minutes (default: 10)"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Base output directory for downloaded FITS files"
    )
    args = parser.parse_args()

    if args.start_date > args.end_date:
        parser.error("The start date must be on or before the end date")
    if args.cadence_min <= 0 or args.tolerance_min < 0:
        parser.error("Cadence must be positive and tolerance must be nonnegative")

    satellites = ["g16", "g18"] if args.satellite == "both" else [args.satellite]

    for sat in satellites:
        print(f"\n{'='*70}")
        print(f"Downloading SUVI L2 for {sat.upper()}: {args.start_date} → {args.end_date}")
        print(f"  Cadence: {args.cadence_min} min | Tolerance: {args.tolerance_min} min")
        print(f"{'='*70}\n")

        sat_dir = os.path.join(args.output_dir, sat)
        os.makedirs(sat_dir, exist_ok=True)

        with requests.Session() as session:
            for month in pd.period_range(args.start_date, args.end_date, freq="M"):
                files = discover_month_files(
                    sat, WAVELENGTHS, month.year, month.month, session=session,
                    start_date=args.start_date, end_date=args.end_date,
                )
                aligned = align_quintuplets(files, WAVELENGTHS, args.tolerance_min)
                sampled = sample_cadence(aligned, "t171", args.cadence_min)
                print(f"{sat} {month}  {len(aligned)} aligned, {len(sampled)} selected")
                if not sampled.empty:
                    download_quintuplets(sampled, sat_dir, sat, WAVELENGTHS, session=session)

    print(f"\n{'='*70}")
    print("Download complete.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
