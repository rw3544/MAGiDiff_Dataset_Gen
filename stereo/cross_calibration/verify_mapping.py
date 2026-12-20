#!/usr/bin/env python3
"""
Verify quantile mapping quality by comparing distributions before/after.

For selected timestamps, applies the quantile mapping and compares:
1. Histograms: STEREO original vs mapped vs AIA ground truth
2. QQ plots: before and after mapping (after should be ~y=x)
3. Cohen's d: distribution distance before and after

Usage:
    python -m stereo.cross_calibration.verify_mapping \
        --mapping data/calibration/stereo_quantile_mapping.npz \
        --raw-quantiles data/calibration/raw_quantile_tables.npz \
        --n-samples 8 \
        --output-dir data/calibration/verification_plots
"""

import argparse
import os

import numpy as np


CHANNEL_LABELS = ["171Å", "195→193Å", "304Å"]


def cohens_d(x, y):
    """Compute Cohen's d between two samples."""
    nx, ny = len(x), len(y)
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_std = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return (mx - my) / pooled_std


def wasserstein_1d(x, y):
    """Compute 1D Wasserstein distance (earth mover's distance)."""
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    # Resample to same length
    n = min(len(x_sorted), len(y_sorted), 10000)
    x_q = np.quantile(x_sorted, np.linspace(0, 1, n))
    y_q = np.quantile(y_sorted, np.linspace(0, 1, n))
    return np.mean(np.abs(x_q - y_q))


def apply_quantile_mapping(stereo_quantiles, mapping_stereo_bp, mapping_aia_bp):
    """Apply piecewise-linear quantile mapping to STEREO quantile values.

    Parameters
    ----------
    stereo_quantiles : np.ndarray (3, 101)
        STEREO log1p quantile breakpoints for one timestamp.
    mapping_stereo_bp : np.ndarray (3, 101)
        STEREO breakpoints from the mapping table (x-axis).
    mapping_aia_bp : np.ndarray (3, 101)
        AIA breakpoints from the mapping table (y-axis).

    Returns
    -------
    np.ndarray (3, 101)
        Mapped STEREO quantiles in AIA log1p space.
    """
    mapped = np.zeros_like(stereo_quantiles)
    for ch in range(3):
        xp = mapping_stereo_bp[ch]
        fp = mapping_aia_bp[ch]
        mapped[ch] = np.interp(stereo_quantiles[ch], xp, fp)
    return mapped


def find_time_bin(ts_str, time_bin_labels):
    """Find the time bin index for a timestamp."""
    year = ts_str[:4]
    month = int(ts_str[4:6])
    half = "H1" if month <= 6 else "H2"
    target = f"{year}-{half}"
    for i, label in enumerate(time_bin_labels):
        if label == target:
            return i
    # Nearest bin: convert labels to comparable (year, half) tuples
    def _label_to_ord(label):
        y, h = label.split("-")
        return int(y) * 2 + (0 if h == "H1" else 1)
    ts_ord = int(year) * 2 + (0 if half == "H1" else 1)
    diffs = [abs(ts_ord - _label_to_ord(l)) for l in time_bin_labels]
    return np.argmin(diffs)


def main():
    parser = argparse.ArgumentParser(
        description="Verify quantile mapping quality"
    )
    parser.add_argument("--mapping",
                        default="data/calibration/stereo_quantile_mapping.npz")
    parser.add_argument("--raw-quantiles",
                        default="data/calibration/raw_quantile_tables.npz")
    parser.add_argument("--n-samples", type=int, default=8,
                        help="Number of timestamps to verify")
    parser.add_argument("--output-dir",
                        default="data/calibration/verification_plots")
    args = parser.parse_args()

    # Load mapping
    mapping = np.load(args.mapping, allow_pickle=True)
    time_bin_labels = mapping['time_bin_labels']
    stereo_bp = mapping['stereo_breakpoints']  # (T, 3, 101)
    aia_bp = mapping['aia_breakpoints']          # (T, 3, 101)

    # Load raw quantiles
    raw = np.load(args.raw_quantiles, allow_pickle=True)
    timestamps = raw['timestamps']
    quantile_levels = raw['quantile_levels']
    stereo_q = raw['stereo_quantiles']  # (N, 3, 101)
    aia_q = raw['aia_quantiles']        # (N, 3, 101)

    N = len(timestamps)
    print(f"Loaded {N} raw timestamp entries, {len(time_bin_labels)} time bins")

    # Select evenly spaced samples
    indices = np.linspace(0, N - 1, min(args.n_samples, N)).astype(int)
    indices = np.unique(indices)

    os.makedirs(args.output_dir, exist_ok=True)

    # Compute statistics
    print(f"\n{'Timestamp':<20} {'Channel':<12} "
          f"{'d_before':>10} {'d_after':>10} "
          f"{'W_before':>10} {'W_after':>10}")
    print("-" * 82)

    all_d_before = []
    all_d_after = []

    import matplotlib.pyplot as plt

    for sample_idx in indices:
        ts_str = str(timestamps[sample_idx])
        t_bin = find_time_bin(ts_str, time_bin_labels)

        # Apply mapping
        mapped_q = apply_quantile_mapping(
            stereo_q[sample_idx],
            stereo_bp[t_bin],
            aia_bp[t_bin],
        )

        for ch in range(3):
            # Use quantile values as proxy for distribution samples
            s_before = stereo_q[sample_idx, ch]
            s_after = mapped_q[ch]
            a_ref = aia_q[sample_idx, ch]

            d_before = cohens_d(s_before, a_ref)
            d_after = cohens_d(s_after, a_ref)
            w_before = wasserstein_1d(s_before, a_ref)
            w_after = wasserstein_1d(s_after, a_ref)

            all_d_before.append(abs(d_before))
            all_d_after.append(abs(d_after))

            print(f"{ts_str:<20} {CHANNEL_LABELS[ch]:<12} "
                  f"{d_before:>10.3f} {d_after:>10.3f} "
                  f"{w_before:>10.3f} {w_after:>10.3f}")

        # Plot QQ for this timestamp
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))

        for ch in range(3):
            s_before = stereo_q[sample_idx, ch]
            s_after = mapped_q[ch]
            a_ref = aia_q[sample_idx, ch]

            # Before mapping
            ax = axes[0, ch]
            ax.plot(a_ref, s_before, 'r.-', markersize=2, linewidth=0.5)
            lo = min(a_ref.min(), s_before.min())
            hi = max(a_ref.max(), s_before.max())
            ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.3)
            ax.set_xlabel("AIA log1p quantiles")
            ax.set_ylabel("STEREO log1p quantiles")
            ax.set_title(f"{CHANNEL_LABELS[ch]} — Before")
            ax.set_aspect('equal')

            # After mapping
            ax = axes[1, ch]
            ax.plot(a_ref, s_after, 'b.-', markersize=2, linewidth=0.5)
            lo = min(a_ref.min(), s_after.min())
            hi = max(a_ref.max(), s_after.max())
            ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.3)
            ax.set_xlabel("AIA log1p quantiles")
            ax.set_ylabel("Mapped STEREO log1p quantiles")
            ax.set_title(f"{CHANNEL_LABELS[ch]} — After")
            ax.set_aspect('equal')

        fig.suptitle(f"QQ plots: {ts_str} (bin: {time_bin_labels[t_bin]})")
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, f"qq_{ts_str}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

    # Summary
    print(f"\n{'='*82}")
    print(f"Summary across {len(all_d_before)} (timestamp, channel) pairs:")
    print(f"  |Cohen's d| before: mean={np.mean(all_d_before):.3f}, "
          f"max={np.max(all_d_before):.3f}")
    print(f"  |Cohen's d| after:  mean={np.mean(all_d_after):.3f}, "
          f"max={np.max(all_d_after):.3f}")
    print(f"  Reduction: {(1 - np.mean(all_d_after)/np.mean(all_d_before))*100:.1f}%")
    print(f"\nPlots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
