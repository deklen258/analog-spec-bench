"""DC transfer slope, saturation/linearity ceiling, and output current headroom metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def extract_dc_linearity_metrics(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_rel_error_pct: float = 0.5,
    linear_fit_frac: float = 0.10,
    min_x_for_check: float | None = None,
    current: np.ndarray | None = None,
    current_limit_a: float | None = None,
) -> dict[str, Any]:
    """Extract small-signal DC gain slope, linear saturation ceiling, and optional current limit."""
    xv = np.asarray(x, dtype=np.float64).real
    yv = np.asarray(y, dtype=np.float64).real
    if xv.ndim != 1 or len(xv) < 3 or len(yv) != len(xv):
        raise ValueError("DC sweep x and y arrays must be 1D with matching length >= 3.")

    order = np.argsort(xv)
    xv = xv[order]
    yv = yv[order]
    if current is not None:
        iv_raw = np.asarray(current, dtype=np.float64).real
        if iv_raw.ndim != 1 or len(iv_raw) != len(xv):
            raise ValueError("DC sweep current array must be 1D with the same length as x.")
        iv: np.ndarray | None = iv_raw[order]
    else:
        iv = None

    # Fit linear slope across the initial low-level segment (at least 3 points)
    n_fit = max(3, min(len(xv), int(round(len(xv) * float(linear_fit_frac)))))
    coeffs = np.polyfit(xv[:n_fit], yv[:n_fit], 1)
    slope = float(coeffs[0])
    offset = float(coeffs[1])

    y_ideal = slope * xv + offset
    denom = np.maximum(np.abs(slope * (xv - xv[0])), 1e-12)
    rel_err_pct = np.abs(yv - y_ideal) / denom * 100.0

    check_min = (
        float(min_x_for_check)
        if min_x_for_check is not None
        else float(xv[0] + 0.02 * (xv[-1] - xv[0]))
    )
    bad = np.where((xv >= check_min) & (rel_err_pct > float(max_rel_error_pct)))[0]
    sat_idx = int(bad[0] - 1) if len(bad) > 0 else (len(xv) - 1)
    sat_idx = max(0, sat_idx)

    linear_checked_mask = (xv >= check_min) & (np.arange(len(xv)) <= sat_idx)
    max_lin_err_pct = float(np.max(rel_err_pct[linear_checked_mask])) if np.any(linear_checked_mask) else 0.0

    metrics: dict[str, Any] = {
        "slope": slope,
        "abs_slope": abs(slope),
        "offset": offset,
        "linear_ceiling_x": float(xv[sat_idx]),
        "linear_ceiling_y": float(yv[sat_idx]),
        "max_abs_y": float(np.max(np.abs(yv))),
        "max_rel_error_pct_in_linear_region": max_lin_err_pct,
    }

    if iv is not None:
        abs_i = np.abs(iv)
        metrics["max_abs_current_a"] = float(np.max(abs_i))
        clim = float(current_limit_a) if current_limit_a is not None else None
        if clim is not None and clim > 0.0:
            crossed = np.where(abs_i >= clim)[0]
            metrics["x_at_current_limit"] = float(xv[crossed[0]]) if len(crossed) > 0 else None
            metrics["y_at_current_limit"] = float(yv[crossed[0]]) if len(crossed) > 0 else None

    return metrics
