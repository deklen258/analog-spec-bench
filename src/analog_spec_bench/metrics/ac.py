"""AC small-signal frequency response metric extraction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _logf_interp(freq: np.ndarray, values: np.ndarray, target_freq: float) -> float:
    log_f = np.log10(freq)
    return float(np.interp(math.log10(target_freq), log_f, values))


def extract_ac_metrics(
    freq: np.ndarray,
    response: np.ndarray,
    *,
    ref_freq_hz: float = 1000.0,
    band_min_hz: float | None = None,
    band_max_hz: float | None = None,
    dropoff_db: float = -3.0,
) -> dict[str, Any]:
    """Extract gain, passband flatness, peaking, phase, and cutoff bandwidths from AC sweep data."""
    f = np.asarray(freq, dtype=np.float64).real
    resp = np.asarray(response)
    if f.ndim != 1 or len(f) < 2:
        raise ValueError("AC frequency array must be 1D with at least 2 points.")
    if len(resp) != len(f):
        raise ValueError("AC response length must match frequency length.")

    # Filter strictly positive frequencies and sort ascending
    valid = f > 0.0
    f = f[valid]
    resp = resp[valid]
    if len(f) < 2:
        raise ValueError("AC frequency array must contain at least 2 strictly positive frequency points.")
    order = np.argsort(f)
    f = f[order]
    resp = resp[order]

    mag = np.abs(resp).astype(np.float64)
    mag_safe = np.maximum(mag, 1e-300)
    phase_unwrapped_deg = np.degrees(np.unwrap(np.angle(resp)))

    ref_f = float(np.clip(ref_freq_hz, f[0], f[-1]))
    gain_ref = _logf_interp(f, mag_safe, ref_f)
    gain_ref_db = 20.0 * math.log10(max(gain_ref, 1e-300))
    rel_db = 20.0 * np.log10(mag_safe / max(gain_ref, 1e-300))
    raw_phase_ref = _logf_interp(f, phase_unwrapped_deg, ref_f)
    # Normalize interpolated phase cleanly into (-180, 180]
    phase_at_ref_deg = ((raw_phase_ref + 180.0) % 360.0) - 180.0
    if phase_at_ref_deg == -180.0:
        phase_at_ref_deg = 180.0

    b_min = float(band_min_hz) if band_min_hz is not None else float(f[0])
    b_max = float(band_max_hz) if band_max_hz is not None else float(f[-1])
    band_mask = (f >= b_min) & (f <= b_max)
    if not np.any(band_mask):
        raise ValueError(f"No AC frequency points fall inside band [{b_min}, {b_max}] Hz.")

    flatness_pp_db = float(np.max(rel_db[band_mask]) - np.min(rel_db[band_mask]))
    peaking_db = float(np.max(rel_db))

    # High-side cutoff (first downward crossing of dropoff_db above ref_f)
    bw_high_hz: float | None = None
    hi_idx = np.where(f >= ref_f)[0]
    for k in range(len(hi_idx) - 1):
        i0, i1 = int(hi_idx[k]), int(hi_idx[k + 1])
        y0, y1 = float(rel_db[i0]), float(rel_db[i1])
        if y0 >= dropoff_db and y1 <= dropoff_db and y1 < y0:
            frac = (dropoff_db - y0) / (y1 - y0)
            bw_high_hz = float(f[i0] * ((f[i1] / f[i0]) ** frac))
            break

    # Low-side cutoff (last upward crossing of dropoff_db below ref_f)
    bw_low_hz: float | None = None
    lo_idx = np.where(f <= ref_f)[0]
    for k in range(len(lo_idx) - 1, 0, -1):
        i0, i1 = int(lo_idx[k - 1]), int(lo_idx[k])
        y0, y1 = float(rel_db[i0]), float(rel_db[i1])
        if y0 <= dropoff_db and y1 >= dropoff_db and y1 > y0:
            frac = (dropoff_db - y0) / (y1 - y0)
            bw_low_hz = float(f[i0] * ((f[i1] / f[i0]) ** frac))
            break

    return {
        "ref_freq_hz": ref_f,
        "gain_ref": gain_ref,
        "gain_ref_db": gain_ref_db,
        "flatness_pp_db": flatness_pp_db,
        "peaking_db": peaking_db,
        "bw_3db_hz": bw_high_hz,
        "bw_3db_khz": (bw_high_hz / 1e3) if bw_high_hz is not None else None,
        "low_cutoff_hz": bw_low_hz,
        "phase_at_ref_deg": phase_at_ref_deg,
    }
