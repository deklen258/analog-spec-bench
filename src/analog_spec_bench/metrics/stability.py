"""Tian bidirectional loop-gain stability analysis (crossover, phase & gain margin)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_tian_loop_gain(
    vy1: np.ndarray,
    i1: np.ndarray,
    vy2: np.ndarray,
    i2: np.ndarray,
) -> np.ndarray:
    """Compute exact loaded loop gain ``T(s)`` via Michael Tian's (2001) bidirectional method.

    Step 1: voltage injection ``V_inj = 1``, ``I_inj = 0`` -> ``(vy1, i1)``.
    Step 2: current injection ``V_inj = 0``, ``I_inj = 1`` -> ``(vy2, i2)``.
    """
    v1 = np.asarray(vy1, dtype=np.complex128)
    c1 = np.asarray(i1, dtype=np.complex128)
    v2 = np.asarray(vy2, dtype=np.complex128)
    c2 = np.asarray(i2, dtype=np.complex128)
    if v1.ndim != 1 or not (v1.shape == c1.shape == v2.shape == c2.shape):
        raise ValueError(
            "Tian loop gain inputs (vy1, i1, vy2, i2) must be 1D arrays with identical length."
        )

    denom = 2.0 * (c1 * v2 - v1 * c2) - v1 - c2
    # Guard against exact division by zero at singular frequencies
    denom_safe = np.where(np.abs(denom) < 1e-30, 1e-30 + 0j, denom)
    inner = 1.0 - 1.0 / denom_safe
    inner_safe = np.where(np.abs(inner) < 1e-30, 1e-30 + 0j, inner)
    return -1.0 / inner_safe


def extract_stability_metrics(freq: np.ndarray, loop_gain: np.ndarray) -> dict[str, Any]:
    """Extract DC loop gain, unity-gain crossover frequency, phase margin, and gain margin."""
    f = np.asarray(freq, dtype=np.float64).real
    t_s = np.asarray(loop_gain, dtype=np.complex128)
    if f.ndim != 1 or len(f) < 2 or len(t_s) != len(f):
        raise ValueError("Frequency and loop_gain arrays must be 1D with matching length >= 2.")

    valid = f > 0.0
    f = f[valid]
    t_s = t_s[valid]
    if len(f) < 2:
        raise ValueError("Frequency array must contain at least 2 strictly positive frequency points.")
    order = np.argsort(f)
    f = f[order]
    t_s = t_s[order]

    mag = np.maximum(np.abs(t_s), 1e-300)
    mag_db = 20.0 * np.log10(mag)

    # Unwrap phase starting from low frequency so unstable loops yield negative PM cleanly.
    # If the sweep starts already rolled off past -180 deg, np.angle() wraps the initial point
    # into (+90, +180]; shift down by 360 deg when both phase and gain are decreasing at f[0].
    phase_rad = np.unwrap(np.angle(t_s))
    phase_deg = np.degrees(phase_rad)
    probe_end = min(len(phase_deg) - 1, 5)
    if phase_deg[0] > 90.0 and phase_deg[probe_end] < phase_deg[0] and mag_db[probe_end] <= mag_db[0]:
        phase_deg = phase_deg - 360.0

    dc_gain_db = float(mag_db[0])

    # Find first downward unity-gain crossover (mag_db crossing 0 dB from >=0 to <=0)
    crossover_hz: float | None = None
    phase_margin_deg: float | None = None
    for i in range(len(f) - 1):
        if mag_db[i] >= 0.0 and mag_db[i + 1] <= 0.0 and mag_db[i + 1] < mag_db[i]:
            frac = (0.0 - mag_db[i]) / (mag_db[i + 1] - mag_db[i])
            crossover_hz = float(f[i] * ((f[i + 1] / f[i]) ** frac))
            ph_xo = float(phase_deg[i] * (1.0 - frac) + phase_deg[i + 1] * frac)
            phase_margin_deg = 180.0 + ph_xo
            break

    # Find gain margin where unwrapped phase crosses -180 deg downward
    gain_margin_db: float | None = None
    phase_180_hz: float | None = None
    for i in range(len(f) - 1):
        if phase_deg[i] >= -180.0 and phase_deg[i + 1] <= -180.0 and phase_deg[i + 1] < phase_deg[i]:
            frac = (-180.0 - phase_deg[i]) / (phase_deg[i + 1] - phase_deg[i])
            phase_180_hz = float(f[i] * ((f[i + 1] / f[i]) ** frac))
            mag_at_180_db = float(mag_db[i] * (1.0 - frac) + mag_db[i + 1] * frac)
            gain_margin_db = -mag_at_180_db
            break

    return {
        "dc_loop_gain_db": dc_gain_db,
        "crossover_hz": crossover_hz,
        "crossover_mhz": (crossover_hz / 1e6) if crossover_hz is not None else None,
        "phase_margin_deg": phase_margin_deg,
        "gain_margin_db": gain_margin_db,
        "phase_180_hz": phase_180_hz,
    }
