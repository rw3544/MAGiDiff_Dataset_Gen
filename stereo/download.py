"""Download cadence-matched STEREO-A EUVI triplets and record their file paths."""

import argparse
from common.files import atomic_path
from sunpy.net import Fido, attrs as a
from astropy.table import unique
import pandas as pd
import astropy.units as u
import datetime
import os
import time
import traceback


def get_euvi_triplets(start, end,
                      wavelengths=(171, 195, 304),
                      cadence_min=20,
                      tolerance_min=5,
                      search_cadence=None,
                      source="STEREO_A",
                      instrument="EUVI"):
    """
    Retrieve times where all specified EUVI channels are observed
    within a given tolerance, then sample them at a rough cadence.

    Args:
        start (datetime.datetime): Start of interval.
        end (datetime.datetime):   End of interval.
        wavelengths (tuple of int): Angstrom channels to fetch.
        cadence_min (float):       Desired output cadence in minutes.
        tolerance_min (float):     Max allowed misalignment in minutes.
        source (str):              Fido.Source name (e.g. "STEREO_A").
        instrument (str):          Fido.Instrument name (e.g. "EUVI").

    Returns:
        pandas.DataFrame: Columns ['t{wav}'] for each wav in wavelengths,
                          sampled roughly every `cadence_min` minutes.
    """
    # 1. Build Wavelength attrs and perform bulk searches
    w_attrs = [a.Wavelength(wav*u.angstrom, wav*u.angstrom) for wav in wavelengths]

    if search_cadence is not None:
        searches = [
            Fido.search(a.Time(start, end),
                        a.Source(source),
                        a.Instrument(instrument),
                        a.Sample(search_cadence*u.minute),
                        w)
            for w in w_attrs
        ]
    else:
        searches = [
            Fido.search(a.Time(start, end),
                        a.Source(source),
                        a.Instrument(instrument),
                        w)
            for w in w_attrs
        ]

    # 2. Helper: dedupe on (Start Time, Instrument, Wavelength) then extract times
    def df_times(resp, col_name, time_key='Start Time'):
        if len(resp) == 0 or len(resp[0]) == 0:
            raise ValueError(f"No search results for {col_name}")
        table = resp[0]  # first provider
        table = unique(table, keys=['Start Time', 'Instrument', 'Wavelength'])
        dt = table[time_key].to_datetime()
        return pd.DataFrame({col_name: dt})

    # Build DataFrames for each channel
    dfs = [
        df_times(resp, f"t{wav}")
        for resp, wav in zip(searches, wavelengths)
    ]

    # 3. Align pairwise using merge_asof within tolerance
    tol = pd.Timedelta(minutes=tolerance_min)
    df_aligned = dfs[0]
    for df_next in dfs[1:]:
        df_aligned = pd.merge_asof(
            df_aligned.sort_values(df_aligned.columns[0]),
            df_next.sort_values(df_next.columns[0]),
            left_on=df_aligned.columns[0],
            right_on=df_next.columns[0],
            tolerance=tol,
            direction='nearest'
        )
    df_aligned = df_aligned.dropna(axis=0)

    # 4. Sample to uniform cadence
    def sample_cadence(aligned, start, end, cad_min):
        grid = pd.date_range(start, end, freq=f"{cad_min}min")
        out = []
        key = aligned.columns[0]
        half = pd.Timedelta(minutes=cad_min/2)
        for t in grid:
            idx = (aligned[key] - t).abs().idxmin()
            if abs(aligned.loc[idx, key] - t) <= half:
                out.append(aligned.loc[idx])
        return pd.DataFrame(out).reset_index(drop=True)

    if df_aligned.empty:
        return df_aligned, searches
    final_df = sample_cadence(df_aligned, start, end, cadence_min)
    return final_df, searches


def download_euvi_data(sample_df, responses,
                        base_dir="stereo_data",
                        tol_seconds=2,
                        max_conn=4,
                        overwrite='skip',
                        delay_seconds=0.5):
    """
    Fetch each channel's files for times in sample_df:
      - sample_df columns: ['t171','t195','t304']
      - responses: list of UnifiedResponse in same order [171,195,304]
    """
    os.makedirs(base_dir, exist_ok=True)
    mapping_file = os.path.join(base_dir, "timestamp_to_file_mapping.csv")
    if os.path.exists(mapping_file):
        existing_df = pd.read_csv(mapping_file)
        existing_df = existing_df.dropna(subset=['file171', 'file195', 'file304'])
        existing_trefs = set(existing_df['t_ref'])
    else:
        existing_df = pd.DataFrame()
        existing_trefs = set()
    mapping = []

    # 1. Build lookup tables: keep both the Astropy table and a pandas view
    tables = {}
    for resp, wl in zip(responses, (171,195,304)):
        astro_tab = resp[0]
        # drop any multi‐dimensional columns before to_pandas()
        names = [n for n in astro_tab.colnames if astro_tab[n].ndim == 1]
        df_tab = astro_tab[names].to_pandas()
        df_tab['DT'] = pd.to_datetime(df_tab['Start Time'])
        tables[wl] = (astro_tab, df_tab)

    # 2. Loop over each filtered sample
    for _, row in sample_df.iterrows():
        try:
            # Use the 171Å time just for folder naming
            t_ref_folder = row['t171']
            ts_str = t_ref_folder.strftime("%Y%m%d_%H%M%S")
            if ts_str in existing_trefs:
                print(f"[INFO] Skipping already-mapped triplet {ts_str}")
                continue
            entry = {
                't_ref':   ts_str,
                't171':    row['t171'].isoformat(),
                't195':    row['t195'].isoformat(),
                't304':    row['t304'].isoformat(),
                'file171': None,
                'file195': None,
                'file304': None,
            }


            # 3. Now per‐wavelength, use its own reference time
            for wl in (171,195,304):
                try:
                    astro_tab, df_tab = tables[wl]
                    t_ref = row[f"t{wl}"]
                    tol = pd.Timedelta(seconds=tol_seconds)
                    mask = (df_tab['DT'] >= t_ref - tol) & (df_tab['DT'] <= t_ref + tol)
                    candidates = df_tab[mask]
                    if candidates.empty:
                        print(f"[WARN] No {wl}Å match for {ts_str}")
                        continue

                    # pick the closest
                    idx = (candidates['DT'] - t_ref).abs().idxmin()
                    # grab that single Astropy row by index
                    single_row = astro_tab[idx:idx+1]

                    chan_dir = os.path.join(base_dir, f"{wl}_raw")
                    os.makedirs(chan_dir, exist_ok=True)
                    fetched = Fido.fetch(
                        single_row,
                        path=os.path.join(chan_dir, "{file}"),
                        max_conn=max_conn,
                        overwrite=overwrite,
                        progress=False
                    )

                    if fetched:
                        entry[f'file{wl}'] = fetched[0]

                    # polite delay to avoid stressing the server
                    if delay_seconds > 0:
                        time.sleep(delay_seconds)


                except Exception as e:
                    print(f"[ERROR] Error processing {wl}Å for {ts_str}: {e}")

            # Incomplete observations must remain eligible for a retry.
            if all(entry[f"file{wl}"] for wl in (171, 195, 304)):
                mapping.append(entry)
                existing_trefs.add(ts_str)
        except Exception as e:
            print(f"[ERROR] Error processing sample row: {e}")

    new_df = pd.DataFrame(mapping)
    if not existing_df.empty:
        map_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        map_df = new_df
    if not map_df.empty:
        with atomic_path(mapping_file) as temporary:
            map_df.to_csv(temporary, index=False)
    return map_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start_date", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--end_date", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cadence_min", type=int, default=240)
    parser.add_argument("--tolerance_min", type=float, default=5)
    parser.add_argument("--search_cadence", type=int, default=10, help="Search cadence in minutes")
    args = parser.parse_args()
    if args.start_date > args.end_date:
        parser.error("The start date must be on or before the end date")
    if args.cadence_min <= 0 or args.search_cadence <= 0 or args.tolerance_min < 0:
        parser.error("Cadences must be positive and tolerance must be nonnegative")
    os.makedirs(args.output_dir, exist_ok=True)

    # Limit each VSO search to one calendar month, including both endpoints.
    start = datetime.datetime.combine(args.start_date, datetime.time.min)
    end = datetime.datetime.combine(args.end_date, datetime.time(23, 59, 59))
    while start <= end:
        next_month = (start.replace(day=1) + datetime.timedelta(days=32)).replace(day=1)
        stop = min(end, next_month - datetime.timedelta(seconds=1))
        try:
            samples, responses = get_euvi_triplets(
                start, stop, cadence_min=args.cadence_min,
                tolerance_min=args.tolerance_min, search_cadence=args.search_cadence,
            )
            if not samples.empty:
                download_euvi_data(samples, responses, args.output_dir)
        except Exception as exc:
            print(f"[ERROR] Error processing {start:%Y-%m}: {exc}", flush=True)
            traceback.print_exc()
        start = next_month


if __name__ == "__main__":
    main()
