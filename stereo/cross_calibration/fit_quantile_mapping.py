#!/usr/bin/env python3
"""
Aggregate per-timestamp quantiles into time-binned mapping tables.

Reads raw_quantile_tables.npz (from step 03) and produces a compact
quantile mapping file suitable for use during training.

Algorithm:
1. Assign each timestamp to a semi-annual bin (YYYY-H1 or YYYY-H2).
2. Within each bin, take the median of per-timestamp quantile values.
3. Optionally smooth across adjacent bins with a rolling median.
4. Enforce monotonicity on breakpoints.

Output: data/calibration/stereo_quantile_mapping.npz

Usage:
    python -m stereo.cross_calibration.fit_quantile_mapping \
        --input data/calibration/raw_quantile_tables.npz \
        --output data/calibration/stereo_quantile_mapping.npz \
        --smoothing-window 3
"""

import argparse
from common.files import atomic_path
import os
from datetime import datetime

import numpy as np


def timestamp_to_half_year(ts_str):
    """Convert YYYYMMDD_HHMMSS to YYYY-H1 or YYYY-H2 string."""
    year = ts_str[:4]
    month = int(ts_str[4:6])
    half = "H1" if month <= 6 else "H2"
    return f"{year}-{half}"


def half_year_to_epoch(hy_str):
    """Convert YYYY-H1 or YYYY-H2 to epoch seconds (start of half-year)."""
    year_str, half = hy_str.split("-")
    year = int(year_str)
    month = 1 if half == "H1" else 7
    return datetime(year, month, 1).timestamp()


def next_half_year_epoch(hy_str):
    """Get epoch seconds for the start of the next half-year."""
    year_str, half = hy_str.split("-")
    year = int(year_str)
    if half == "H1":
        return datetime(year, 7, 1).timestamp()
    else:
        return datetime(year + 1, 1, 1).timestamp()


def rolling_median(arr, window):
    """Apply rolling median along axis 0 with edge padding.

    Parameters
    ----------
    arr : np.ndarray (T, ...)
        Array to smooth along first axis.
    window : int
        Window size (must be odd).

    Returns
    -------
    np.ndarray
        Smoothed array, same shape as input.
    """
    if window <= 1:
        return arr.copy()

    half = window // 2
    T = arr.shape[0]
    result = np.empty_like(arr)

    for i in range(T):
        lo = max(0, i - half)
        hi = min(T, i + half + 1)
        result[i] = np.median(arr[lo:hi], axis=0)

    return result


def enforce_monotonicity(breakpoints):
    """Enforce monotonicity along the quantile axis (last axis).

    Uses cumulative maximum to ensure breakpoints are non-decreasing.
    """
    return np.maximum.accumulate(breakpoints, axis=-1)


def main():
    parser = argparse.ArgumentParser(
        description="Fit time-binned quantile mapping from raw quantile tables"
    )
    parser.add_argument("--input",
                        default="data/calibration/raw_quantile_tables.npz")
    parser.add_argument("--output",
                        default="data/calibration/stereo_quantile_mapping.npz")
    parser.add_argument("--smoothing-window", type=int, default=3,
                        help="Rolling median window size (0 or 1 to disable)")
    parser.add_argument("--plot-dir",
                        default="data/calibration/qmap_plots",
                        help="Directory for diagnostic plots (empty to skip)")
    args = parser.parse_args()

    # Load raw quantile tables
    data = np.load(args.input, allow_pickle=True)
    timestamps = data['timestamps']
    quantile_levels = data['quantile_levels']
    stereo_quantiles = data['stereo_quantiles']  # (N, 3, 101)
    aia_quantiles = data['aia_quantiles']          # (N, 3, 101)

    N = len(timestamps)
    print(f"Loaded {N} timestamp entries")
    print(f"  Quantile levels: {len(quantile_levels)} breakpoints")
    print(f"  Channels: 3 (STEREO 171/195/304 <-> AIA 171/193/304)")

    # Assign to semi-annual bins
    bins = [timestamp_to_half_year(ts) for ts in timestamps]
    unique_bins = sorted(set(bins))
    print(f"  Spanning {len(unique_bins)} unique half-year bins: "
          f"{unique_bins[0]} to {unique_bins[-1]}")

    # Generate full semi-annual range (fill gaps)
    start_year = int(unique_bins[0].split("-")[0])
    start_half = unique_bins[0].split("-")[1]
    end_year = int(unique_bins[-1].split("-")[0])
    end_half = unique_bins[-1].split("-")[1]

    all_bins = []
    y, h = start_year, (1 if start_half == "H1" else 2)
    end_y, end_h = end_year, (1 if end_half == "H1" else 2)
    while (y, h) <= (end_y, end_h):
        all_bins.append(f"{y:04d}-H{h}")
        if h == 1:
            h = 2
        else:
            y += 1
            h = 1

    T = len(all_bins)
    n_q = len(quantile_levels)
    stereo_bp = np.zeros((T, 3, n_q), dtype=np.float32)
    aia_bp = np.zeros((T, 3, n_q), dtype=np.float32)
    counts = np.zeros(T, dtype=int)

    # Bin string -> index
    bin_to_idx = {b: i for i, b in enumerate(all_bins)}

    # Aggregate: median within each semi-annual bin
    for i in range(N):
        b_str = bins[i]
        idx = bin_to_idx[b_str]
        counts[idx] += 1

    # Collect per-bin values then take median
    for t_idx, b_str in enumerate(all_bins):
        bin_mask = np.array([bins[i] == b_str for i in range(N)])
        if bin_mask.sum() == 0:
            continue
        stereo_bp[t_idx] = np.median(stereo_quantiles[bin_mask], axis=0)
        aia_bp[t_idx] = np.median(aia_quantiles[bin_mask], axis=0)

    # Fill empty bins by interpolating from nearest non-empty neighbors
    empty_mask = counts == 0
    n_empty = empty_mask.sum()
    if n_empty > 0:
        print(f"  Filling {n_empty} empty bins by nearest-neighbor interpolation")
        non_empty_indices = np.where(~empty_mask)[0]
        for t_idx in np.where(empty_mask)[0]:
            # Find nearest non-empty bin
            dists = np.abs(non_empty_indices - t_idx)
            nearest = non_empty_indices[np.argmin(dists)]
            stereo_bp[t_idx] = stereo_bp[nearest]
            aia_bp[t_idx] = aia_bp[nearest]

    # Smooth across time bins
    if args.smoothing_window > 1:
        print(f"  Applying rolling median smoothing (window={args.smoothing_window})")
        for ch in range(3):
            stereo_bp[:, ch, :] = rolling_median(stereo_bp[:, ch, :],
                                                  args.smoothing_window)
            aia_bp[:, ch, :] = rolling_median(aia_bp[:, ch, :],
                                               args.smoothing_window)

    # Enforce monotonicity
    stereo_bp = enforce_monotonicity(stereo_bp)
    aia_bp = enforce_monotonicity(aia_bp)

    # Compute epoch timestamps for bin boundaries
    time_bin_starts = np.array([half_year_to_epoch(b) for b in all_bins])
    time_bin_ends = np.array([next_half_year_epoch(b) for b in all_bins])

    # Save
    with atomic_path(args.output) as temporary:
        np.savez_compressed(
            temporary,
            time_bin_labels=np.array(all_bins),
            time_bin_starts=time_bin_starts,
            time_bin_ends=time_bin_ends,
            quantile_levels=quantile_levels,
            stereo_breakpoints=stereo_bp,
            aia_breakpoints=aia_bp,
            samples_per_bin=counts,
            channel_names=np.array(["171", "195_to_193", "304"]),
        )

    print(f"\nOutput: {args.output}")
    print(f"  Time bins: {T} half-year bins ({all_bins[0]} to {all_bins[-1]})")
    print(f"  Shape: stereo_breakpoints={stereo_bp.shape}, "
          f"aia_breakpoints={aia_bp.shape}")
    print(f"  Samples per bin: min={counts[counts > 0].min()}, "
          f"max={counts.max()}, median={np.median(counts[counts > 0]):.0f}")

    # Diagnostic plots
    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)
        _make_diagnostic_plots(all_bins, quantile_levels,
                                stereo_bp, aia_bp, counts, args.plot_dir)
        print(f"  Diagnostic plots saved to: {args.plot_dir}")


def _make_diagnostic_plots(bins, quantile_levels, stereo_bp, aia_bp,
                            counts, plot_dir):
    """Generate diagnostic plots for the quantile mapping."""
    import matplotlib.pyplot as plt

    channel_labels = ["171Å", "195→193Å", "304Å"]

    # 1. Samples per bin over time
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.bar(range(len(bins)), counts, width=1.0, color='steelblue')
    ax.set_xlabel("Half-year bin")
    ax.set_ylabel("# calibration samples")
    ax.set_title("Calibration samples per semi-annual bin")
    tick_indices = list(range(0, len(bins), 2))
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([bins[i] for i in tick_indices], rotation=45, ha='right')
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "samples_per_bin.png"), dpi=150)
    plt.close(fig)

    # 2. QQ-style mapping curves for selected time bins
    # Pick 4 evenly spaced bins that have data
    non_empty = np.where(counts > 0)[0]
    if len(non_empty) >= 4:
        sample_indices = non_empty[np.linspace(0, len(non_empty) - 1, 4).astype(int)]
    else:
        sample_indices = non_empty

    fig, axes = plt.subplots(len(sample_indices), 3,
                              figsize=(12, 3 * len(sample_indices)))
    if len(sample_indices) == 1:
        axes = axes[np.newaxis, :]

    for row, t_idx in enumerate(sample_indices):
        for ch in range(3):
            ax = axes[row, ch]
            ax.plot(stereo_bp[t_idx, ch], aia_bp[t_idx, ch], 'b-', linewidth=1)
            # Add y=x reference
            lo = min(stereo_bp[t_idx, ch, 0], aia_bp[t_idx, ch, 0])
            hi = max(stereo_bp[t_idx, ch, -1], aia_bp[t_idx, ch, -1])
            ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.3, linewidth=0.5)
            ax.set_xlabel(f"STEREO {channel_labels[ch]} log1p")
            ax.set_ylabel(f"AIA log1p")
            if ch == 0:
                ax.set_ylabel(f"{bins[t_idx]}\nAIA log1p")
            ax.set_title(channel_labels[ch] if row == 0 else "")
            ax.set_aspect('equal')

    fig.suptitle("Quantile mapping curves (STEREO → AIA)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "mapping_curves.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. Temporal evolution of median quantile (50th percentile)
    mid_idx = len(quantile_levels) // 2  # 50th percentile
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for ch in range(3):
        ax = axes[ch]
        ax.plot(stereo_bp[:, ch, mid_idx], label="STEREO", alpha=0.8)
        ax.plot(aia_bp[:, ch, mid_idx], label="AIA", alpha=0.8)
        ax.set_ylabel(f"{channel_labels[ch]}\nMedian log1p")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    tick_indices = list(range(0, len(bins), 2))
    axes[-1].set_xticks(tick_indices)
    axes[-1].set_xticklabels([bins[i] for i in tick_indices],
                              rotation=45, ha='right')
    fig.suptitle("Temporal evolution of median (50th percentile) log1p values")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "temporal_evolution.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    main()
