"""Transient step-response metric extraction (overshoot, rise time, settling time)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _first_crossing_time(t: np.ndarray, y: np.ndarray, threshold: float, rising: bool) -> float | None:
    for i in range(len(t) - 1):
        y0, y1 = float(y[i]), float(y[i + 1])
        if rising and y0 <= threshold <= y1 and y1 != y0:
            frac = (threshold - y0) / (y1 - y0)
            return float(t[i] + frac * (t[i + 1] - t[i]))
        if (not rising) and y0 >= threshold >= y1 and y1 != y0:
            frac = (threshold - y0) / (y1 - y0)
            return float(t[i] + frac * (t[i + 1] - t[i]))
    return None


def extract_step_metrics(
    time: np.ndarray,
    signal: np.ndarray,
    *,
    step_start_s: float | None = None,
    settle_eval_s: float | None = None,
    settling_band_pct: float = 1.0,
) -> dict[str, Any]:
    """Extract final value, peak, overshoot/undershoot %, 10-90% rise time, and settling time."""
    t = np.asarray(time, dtype=np.float64).real
    y = np.asarray(signal, dtype=np.float64).real
    if t.ndim != 1 or len(t) < 2 or len(y) != len(t):
        raise ValueError("Transient time and signal arrays must be 1D with matching length >= 2.")

    order = np.argsort(t)
    t = t[order]
    y = y[order]

    t_start = float(step_start_s) if step_start_s is not None else float(t[0])
    t_eval = float(settle_eval_s) if settle_eval_s is not None else float(t[-1])
    if t_eval <= t_start:
        raise ValueError(f"settle_eval_s ({t_eval}) must be greater than step_start_s ({t_start}).")
    if float(settling_band_pct) < 0.0:
        raise ValueError(f"settling_band_pct ({settling_band_pct}) must be >= 0.")

    pre_mask = t <= t_start
    v_initial = float(np.median(y[pre_mask])) if np.any(pre_mask) else float(y[0])
    v_final = float(np.interp(t_eval, t, y))

    win_mask = (t >= t_start) & (t <= t_eval)
    if np.count_nonzero(win_mask) < 2:
        raise ValueError(f"Insufficient transient samples in window [{t_start}, {t_eval}] s.")

    t_w = t[win_mask]
    y_w = y[win_mask]
    delta = v_final - v_initial

    if abs(delta) < 1e-15:
        return {
            "v_initial": v_initial,
            "v_final": v_final,
            "v_peak": v_final,
            "step_amplitude": 0.0,
            "overshoot_pct": 0.0,
            "undershoot_pct": 0.0,
            "rise_time_10_90_s": None,
            "settling_time_s": 0.0,
        }

    rising = delta > 0.0
    amp = abs(delta)
    if rising:
        v_peak = float(np.max(y_w))
        v_min = float(np.min(y_w))
        overshoot_pct = max(0.0, (v_peak - v_final) / amp * 100.0)
        undershoot_pct = max(0.0, (v_initial - v_min) / amp * 100.0)
    else:
        v_peak = float(np.min(y_w))
        v_max = float(np.max(y_w))
        overshoot_pct = max(0.0, (v_final - v_peak) / amp * 100.0)
        undershoot_pct = max(0.0, (v_max - v_initial) / amp * 100.0)

    lvl_10 = v_initial + 0.1 * delta
    lvl_90 = v_initial + 0.9 * delta
    t10 = _first_crossing_time(t_w, y_w, lvl_10, rising=rising)
    t90 = _first_crossing_time(t_w, y_w, lvl_90, rising=rising)
    rise_time = (t90 - t10) if (t10 is not None and t90 is not None and t90 >= t10) else None

    # Settling time: last sample outside +/- settling_band_pct% of step amplitude around v_final
    tol = amp * (float(settling_band_pct) / 100.0)
    outside = np.where(np.abs(y_w - v_final) > tol)[0]
    if len(outside) == 0:
        settling_time: float | None = 0.0
    else:
        last_out = int(outside[-1])
        if last_out >= len(t_w) - 1:
            settling_time = None  # Did not settle within evaluation window
        else:
            settling_time = float(t_w[last_out + 1] - t_start)

    return {
        "v_initial": v_initial,
        "v_final": v_final,
        "v_peak": v_peak,
        "step_amplitude": amp,
        "overshoot_pct": float(overshoot_pct),
        "undershoot_pct": float(undershoot_pct),
        "rise_time_10_90_s": rise_time,
        "settling_time_s": settling_time,
    }
