"""Reproducible AIA calibration for MAGiDiff preprocessing (offline V10)."""

from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

AIAPY_VERSION = "0.12.0"
CALIBRATION_VERSION = 10
TABLE_PATH = Path(__file__).resolve().parent / "aia_V10_20201119_190000_response_table.txt"
TABLE_SHA256 = "0a3f2db39d05c44185f6fdeec928089fb55d1ce1e0a805145050c6356cbc6e98"


def require_runtime():
    """Reject other aiapy versions before preprocessing starts."""
    try:
        installed = version("aiapy")
    except PackageNotFoundError:
        installed = "not installed"
    if installed != AIAPY_VERSION:
        raise RuntimeError(
            f"MAGiDiff preprocessing requires aiapy=={AIAPY_VERSION}; found {installed}. "
            "Activate the dedicated environment: conda activate MAGiDiff-preprocess"
        )


@lru_cache(maxsize=1)
def _pinned_table():
    from aiapy.calibrate.utils import get_correction_table

    digest = sha256(TABLE_PATH.read_bytes()).hexdigest()
    if digest != TABLE_SHA256:
        raise RuntimeError(f"Pinned AIA V10 table checksum mismatch: {TABLE_PATH}")
    table = get_correction_table(TABLE_PATH)
    if set(table["VER_NUM"]) != {CALIBRATION_VERSION}:
        raise RuntimeError("Pinned AIA correction table must contain only V10 rows.")
    return table


def load_v10_table():
    """Validate runtime and local bytes, then return an independent table copy."""
    require_runtime()
    return _pinned_table().copy()


def degradation_v10(channel, obstime, *, correction_table):
    """Return a scalar divisor; reject substituted or mutated correction tables."""
    require_runtime()
    import numpy as np
    from aiapy.calibrate import degradation

    pinned = _pinned_table()
    if (correction_table is None
            or correction_table.colnames != pinned.colnames
            or len(correction_table) != len(pinned)
            or any(not np.all(correction_table[name] == pinned[name]) for name in pinned.colnames)):
        raise RuntimeError("Use load_v10_table(); the supplied table is not the pinned V10 table.")
    result = degradation(
        channel, obstime, correction_table=correction_table,
        calibration_version=CALIBRATION_VERSION,
    )
    factor = float(np.asarray(result.value).item())
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f"Invalid V10 degradation factor {factor} for {channel} at {obstime}")
    return factor


def calibration_metadata():
    """Plain NPZ fields record the calibration used without requiring pickle."""
    load_v10_table()
    return {
        "aia_calibration_version": CALIBRATION_VERSION,
        "aia_calibration_table": TABLE_PATH.name,
        "aia_calibration_sha256": TABLE_SHA256,
        "aia_aiapy_version": AIAPY_VERSION,
    }


if __name__ == "__main__":
    print(calibration_metadata())
