#!/usr/bin/env python3
"""
Generate calibration timestamps for STEREO-to-AIA quantile mapping.

With --validate, the approach is data-driven:
  1. For each month, bulk-query VSO for all STEREO EUVI triplets (171/195/304)
  2. Confirm AIA was operational that month (12s cadence = always available)
  3. Evenly sample N triplets from what STEREO actually observed
  4. Output the real STEREO observation times

Without --validate, generates evenly spaced candidate timestamps (fast, offline).

Output: calibration_timestamps.json — list of "YYYYMMDD_HHMMSS" strings.

Usage:
    python -m stereo.cross_calibration.sample_timestamps \
        --start 2011-01 --end 2025-12 --per-month 10 \
        --validate --jsoc-email you@example.org
"""

import argparse
from common.files import atomic_path
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# STEREO-A superior conjunction: spacecraft behind the Sun, data unreliable
CONJUNCTION_START = datetime(2014, 9, 1)
CONJUNCTION_END = datetime(2015, 12, 1)

STEREO_WAVELENGTHS = [171, 195, 304]
AIA_WAVELENGTHS = [171, 193, 304]


def iter_months(start_year, start_month, end_year, end_month):
    """Yield (year, month) tuples, skipping conjunction period."""
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        if month == 12:
            next_year, next_month = year + 1, 1
        else:
            next_year, next_month = year, month + 1

        month_start = datetime(year, month, 1)
        if not (month_start >= CONJUNCTION_START and month_start < CONJUNCTION_END):
            yield year, month

        year, month = next_year, next_month


def generate_candidates(start_year, start_month, end_year, end_month,
                         per_month=10, hour=0):
    """Generate evenly spaced candidate timestamps, skipping conjunction."""
    timestamps = []

    for year, month in iter_months(start_year, start_month, end_year, end_month):
        if month == 12:
            next_year, next_month = year + 1, 1
        else:
            next_year, next_month = year, month + 1

        month_start = datetime(year, month, 1, hour, 0, 0)
        month_end = datetime(next_year, next_month, 1) - timedelta(seconds=1)

        days_in_month = (month_end - month_start).days + 1
        if per_month >= days_in_month:
            step = 1
        else:
            step = days_in_month / (per_month + 1)

        for i in range(1, per_month + 1):
            day = int(round(i * step))
            day = min(day, days_in_month)
            ts = datetime(year, month, day, hour, 0, 0)
            if CONJUNCTION_START <= ts < CONJUNCTION_END:
                continue
            timestamps.append(ts)

    return timestamps


def _query_stereo_week(week_start, week_end):
    """Query VSO for STEREO EUVI triplets in a single week.

    Returns a DataFrame with columns [t171, t195, t304], or None on failure.
    Querying in weekly chunks avoids VSO result-count limits that silently
    truncate monthly queries.
    """
    from sunpy.net import Fido, attrs as a
    from astropy.table import unique
    import astropy.units as u

    searches = []
    for wav in STEREO_WAVELENGTHS:
        try:
            resp = Fido.search(
                a.Time(week_start, week_end),
                a.Source("STEREO_A"),
                a.Instrument("EUVI"),
                a.Wavelength(wav * u.angstrom, wav * u.angstrom),
            )
            searches.append(resp)
        except Exception as e:
            print(f"    STEREO query error ({wav}Å, "
                  f"{week_start:%Y-%m-%d}–{week_end:%Y-%m-%d}): {e}")
            return None

    dfs = []
    for resp, wav in zip(searches, STEREO_WAVELENGTHS):
        if len(resp) == 0 or len(resp[0]) == 0:
            return None
        table = resp[0]
        table = unique(table, keys=['Start Time', 'Instrument', 'Wavelength'])
        dt = table['Start Time'].to_datetime()
        dfs.append(pd.DataFrame({f"t{wav}": dt}))

    tol = pd.Timedelta(minutes=5)
    df_aligned = dfs[0]
    for df_next in dfs[1:]:
        df_aligned = pd.merge_asof(
            df_aligned.sort_values(df_aligned.columns[0]),
            df_next.sort_values(df_next.columns[0]),
            left_on=df_aligned.columns[0],
            right_on=df_next.columns[0],
            tolerance=tol,
            direction='nearest',
        )
    df_aligned = df_aligned.dropna(axis=0).reset_index(drop=True)
    return df_aligned


def bulk_query_stereo_month(month_start, month_end):
    """Query VSO for all STEREO EUVI triplets in a month.

    Queries week-by-week to avoid VSO result-count limits that silently
    truncate large queries.

    Returns a DataFrame of timestamps where all 3 wavelengths are available
    within 5 minutes of each other, with columns [t171, t195, t304].
    """
    chunks = []
    week_start = month_start
    while week_start < month_end:
        week_end = min(week_start + timedelta(days=7), month_end)
        df_chunk = _query_stereo_week(week_start, week_end)
        if df_chunk is not None and len(df_chunk) > 0:
            chunks.append(df_chunk)
        week_start = week_end

    if not chunks:
        return None

    df_all = pd.concat(chunks, ignore_index=True)
    df_all = df_all.sort_values('t171').reset_index(drop=True)
    return df_all


def check_aia_month_coverage(month_start, month_end, jsoc_email):
    """Check that AIA has data for all 3 channels in this month.

    AIA has 12s cadence — if operational at all, data exists within seconds
    of any timestamp. We just confirm the instrument was active.

    Uses jsoc.PrimeKey for wavelength to avoid conflict with a.Wavelength
    when querying aia.lev1_euv_12s (which has WAVELNTH as a prime key).
    """
    from sunpy.net import Fido, attrs as a
    import astropy.units as u

    for wav in AIA_WAVELENGTHS:
        try:
            resp = Fido.search(
                a.Time(month_start, month_end),
                a.jsoc.Series("aia.lev1_euv_12s"),
                a.jsoc.PrimeKey("WAVELNTH", str(wav)),
                a.jsoc.Notify(jsoc_email),
                a.Sample(1 * u.day),
            )
            if len(resp) == 0 or len(resp[0]) == 0:
                return False
        except Exception as e:
            print(f"    AIA query error ({wav}Å): {e}")
            return False

    return True


def sample_evenly(stereo_df, n):
    """Evenly sample n triplets from STEREO aligned observations.

    Divides the month into n equal time bins and picks the observation
    closest to each bin center, ensuring uniform temporal coverage.

    Returns list of datetime objects (the t171 times of selected triplets).
    """
    n_available = len(stereo_df)
    if n_available == 0:
        return []
    if n_available <= n:
        return [pd.Timestamp(t).to_pydatetime()
                for t in stereo_df['t171']]

    t_series = pd.to_datetime(stereo_df['t171'])
    t_min, t_max = t_series.min(), t_series.max()
    # n equal time bins, sample closest to each bin center
    bin_centers = pd.date_range(t_min, t_max, periods=2 * n + 1)[1::2]

    used = set()
    times = []
    t_epoch = np.array([ts.value for ts in t_series])  # int64 nanoseconds
    for center in bin_centers:
        center_ns = center.value
        diffs = np.abs(t_epoch.astype(np.float64) - np.float64(center_ns))
        # Exclude already-picked indices to avoid duplicates
        for u in used:
            diffs[u] = np.inf
        idx = int(np.argmin(diffs))
        used.add(idx)
        times.append(pd.Timestamp(t_series.iloc[idx]).to_pydatetime())
    return times


def _process_one_month(year, month, per_month, jsoc_email):
    """Process a single month: query STEREO, check AIA, sample.

    Returns (year, month, sampled_times, status_msg).
    """
    month_start = datetime(year, month, 1)
    if month == 12:
        month_end = datetime(year + 1, 1, 1) - timedelta(seconds=1)
    else:
        month_end = datetime(year, month + 1, 1) - timedelta(seconds=1)

    # 1. Get all STEREO triplets for the month
    stereo_df = bulk_query_stereo_month(month_start, month_end)
    if stereo_df is None or len(stereo_df) == 0:
        return (year, month, [], "no STEREO triplets")

    # 2. Check AIA coverage
    aia_ok = check_aia_month_coverage(month_start, month_end, jsoc_email)
    if not aia_ok:
        return (year, month, [],
                f"{len(stereo_df)} STEREO triplets, no AIA coverage")

    # 3. Evenly sample from available STEREO triplets
    sampled = sample_evenly(stereo_df, per_month)
    return (year, month, sampled,
            f"{len(stereo_df)} STEREO triplets -> sampled {len(sampled)}")


def validate_and_sample(start_year, start_month, end_year, end_month,
                        per_month, jsoc_email, workers=6, resume_file=None):
    """Data-driven timestamp generation with parallel monthly queries.

    For each month (in parallel):
      1. Bulk query STEREO for all aligned triplets
      2. Confirm AIA coverage exists for the month
      3. Evenly sample per_month triplets from available data
      4. Output actual STEREO observation times
    """
    months = list(iter_months(start_year, start_month, end_year, end_month))

    # Load resume state
    if resume_file and os.path.exists(resume_file):
        with open(resume_file) as f:
            state = json.load(f)
        validated = [datetime.strptime(s, "%Y%m%d_%H%M%S")
                     for s in state.get("validated", [])]
        checked_months = set(tuple(m) for m in state.get("checked_months", []))
        print(f"Resuming: {len(checked_months)} months checked, "
              f"{len(validated)} validated so far")
    else:
        validated = []
        checked_months = set()

    # Filter to months not yet checked
    todo = [(y, m) for y, m in months if (y, m) not in checked_months]
    n_total = len(months)
    n_todo = len(todo)
    print(f"{n_todo} months to process ({n_total} total, "
          f"{n_total - n_todo} already done), using {workers} workers")

    import sys
    lock = threading.Lock()
    n_done = [0]  # mutable counter for progress
    results = {}  # keyed by (year, month)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_month = {}
        for year, month in todo:
            fut = executor.submit(
                _process_one_month, year, month, per_month, jsoc_email
            )
            future_to_month[fut] = (year, month)

        for fut in as_completed(future_to_month):
            year, month, sampled, msg = fut.result()
            with lock:
                n_done[0] += 1
                results[(year, month)] = sampled
                # Incremental progress: add to validated + save
                validated.extend(sampled)
                checked_months.add((year, month))
                print(f"  [{n_done[0]}/{n_todo}] {year}-{month:02d}: {msg}")
                sys.stdout.flush()
                if n_done[0] % 10 == 0:
                    _save_resume(resume_file, validated, checked_months)

    _save_resume(resume_file, validated, checked_months)

    # Sort final output chronologically
    validated.sort()

    print(f"\nDone: {len(validated)} total timestamps across {n_total} months")
    return validated


def _save_resume(resume_file, validated, checked_months):
    """Save validation progress to disk."""
    if not resume_file:
        return
    with atomic_path(resume_file) as temporary, open(temporary, "w") as f:
        json.dump({
            "validated": [dt.strftime("%Y%m%d_%H%M%S") for dt in validated],
            "checked_months": [list(m) for m in checked_months],
        }, f)


def main():
    parser = argparse.ArgumentParser(
        description="Generate calibration timestamps for STEREO-AIA quantile mapping"
    )
    parser.add_argument("--start", default="2011-01",
                        help="Start month (YYYY-MM)")
    parser.add_argument("--end", default="2025-12",
                        help="End month (YYYY-MM)")
    parser.add_argument("--per-month", type=int, default=10,
                        help="Number of timestamps to sample per month")
    parser.add_argument("--hour", type=int, default=0,
                        help="Hour of day for candidate timestamps (no-validate mode)")
    parser.add_argument("--validate", action="store_true",
                        help="Query VSO/JSOC to find real observation times")
    parser.add_argument("--jsoc-email", default=None,
                        help="JSOC email (required if --validate)")
    parser.add_argument("--workers", type=int, default=6,
                        help="Number of parallel workers for monthly queries")
    parser.add_argument("--output",
                        default="data/calibration/calibration_timestamps.json",
                        help="Output JSON file path")
    args = parser.parse_args()

    if args.validate and not args.jsoc_email:
        parser.error("--jsoc-email is required when using --validate")

    start_year, start_month = map(int, args.start.split("-"))
    end_year, end_month = map(int, args.end.split("-"))

    if args.validate:
        resume_file = args.output.replace(".json", "_validation_progress.json")
        timestamps = validate_and_sample(
            start_year, start_month, end_year, end_month,
            per_month=args.per_month,
            jsoc_email=args.jsoc_email,
            workers=args.workers,
            resume_file=resume_file,
        )
    else:
        timestamps = generate_candidates(
            start_year, start_month, end_year, end_month,
            per_month=args.per_month, hour=args.hour,
        )
        print(f"Generated {len(timestamps)} candidate timestamps (no validation)")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with atomic_path(args.output) as temporary, open(temporary, "w") as f:
        json.dump([dt.strftime("%Y%m%d_%H%M%S") for dt in timestamps],
                  f, indent=2)

    n_months = (end_year - start_year) * 12 + (end_month - start_month) + 1
    print(f"\n{len(timestamps)} calibration timestamps "
          f"across {n_months} months ({args.start} to {args.end})")
    print(f"Skipped conjunction period: "
          f"{CONJUNCTION_START.strftime('%Y-%m')} to "
          f"{CONJUNCTION_END.strftime('%Y-%m')}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
