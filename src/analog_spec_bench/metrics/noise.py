"""Noise spectral density, integrated RMS noise, photodetector NEP, and RIN metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

Q_ELECTRON = 1.602176634e-19


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # pragma: no cover - NumPy < 2.0 fallback


def format_freq_token(freq_hz: float) -> str:
    """Format a frequency value into a deterministic metric suffix (e.g. ``1kHz``, ``10Hz``)."""
    val = float(freq_hz)
    if val >= 1e6 and abs(val / 1e6 - round(val / 1e6, 3)) < 1e-9:
        scaled, unit = val / 1e6, "MHz"
    elif val >= 1e3 and abs(val / 1e3 - round(val / 1e3, 3)) < 1e-9:
        scaled, unit = val / 1e3, "kHz"
    else:
        scaled, unit = val, "Hz"
    num_str = f"{scaled:g}"
    return f"{num_str}{unit}"


def extract_noise_metrics(
    freq: np.ndarray,
    inoise: np.ndarray,
    onoise: np.ndarray | None = None,
    *,
    spot_freqs_hz: Sequence[float] | None = None,
    band_min_hz: float | None = None,
    band_max_hz: float | None = None,
    responsivity_a_per_w: float | None = None,
    photocurrent_a: float | None = None,
    ref_freq_hz: float = 1000.0,
) -> dict[str, Any]:
    """Extract spot/integrated noise, photodetector NEP, and shot-noise-limited RIN metrics."""
    f = np.asarray(freq, dtype=np.float64).real
    iin = np.asarray(inoise, dtype=np.float64).real
    if f.ndim != 1 or len(f) < 2 or len(iin) != len(f):
        raise ValueError("Noise frequency and inoise arrays must be 1D with matching length >= 2.")

    order = np.argsort(f)
    f = f[order]
    iin = np.abs(iin[order])
    if onoise is not None:
        von_raw = np.asarray(onoise, dtype=np.float64).real
        if von_raw.ndim != 1 or len(von_raw) != len(f):
            raise ValueError("Noise onoise array must be 1D with the same length as frequency.")
        von: np.ndarray | None = np.abs(von_raw[order])
    else:
        von = None

    b_min = float(band_min_hz) if band_min_hz is not None else float(f[0])
    b_max = float(band_max_hz) if band_max_hz is not None else float(f[-1])
    band_mask = (f >= b_min) & (f <= b_max)
    if np.count_nonzero(band_mask) < 2:
        raise ValueError(f"Need at least 2 noise frequency points in band [{b_min}, {b_max}] Hz.")

    f_band = f[band_mask]
    iin_band = iin[band_mask]
    df_band = float(f_band[-1] - f_band[0])
    inoise_rms_band = math.sqrt(max(0.0, _trapz(iin_band**2, f_band)))
    inoise_avg_band = inoise_rms_band / math.sqrt(df_band) if df_band > 0 else float(iin_band[0])

    metrics: dict[str, Any] = {
        "band_min_hz": b_min,
        "band_max_hz": b_max,
        "inoise_rms_band": inoise_rms_band,
        "inoise_avg_band": inoise_avg_band,
        "inoise_band_max": float(np.max(iin_band)),
        "inoise_band_min": float(np.min(iin_band)),
    }

    if von is not None:
        von_band = von[band_mask]
        onoise_rms_band = math.sqrt(max(0.0, _trapz(von_band**2, f_band)))
        metrics["onoise_rms_band"] = onoise_rms_band
        metrics["onoise_avg_band"] = onoise_rms_band / math.sqrt(df_band) if df_band > 0 else float(von_band[0])

    log_f = np.log10(np.maximum(f, 1e-300))
    ref_f = float(np.clip(ref_freq_hz, f[0], f[-1]))
    log_ref_f = math.log10(max(ref_f, 1e-300))
    iin_ref = float(np.interp(log_ref_f, log_f, iin))
    metrics["inoise_ref"] = iin_ref
    if von is not None:
        metrics["onoise_ref"] = float(np.interp(log_ref_f, log_f, von))

    resp_val = float(responsivity_a_per_w) if responsivity_a_per_w is not None else None
    iph_val = float(photocurrent_a) if photocurrent_a is not None else None

    freqs_to_sample = list(spot_freqs_hz) if spot_freqs_hz is not None else []
    for sf in freqs_to_sample:
        sf_val = float(sf)
        if sf_val <= 0.0 or sf_val < f[0] or sf_val > f[-1]:
            continue
        tok = format_freq_token(sf_val)
        log_sf = math.log10(sf_val)
        i_spot = float(np.interp(log_sf, log_f, iin))
        metrics[f"inoise_at_{tok}"] = i_spot
        if von is not None:
            metrics[f"onoise_at_{tok}"] = float(np.interp(log_sf, log_f, von))
        if resp_val is not None and resp_val > 0.0:
            metrics[f"nep_at_{tok}"] = i_spot / resp_val

    if resp_val is not None and resp_val > 0.0:
        metrics["responsivity_a_per_w"] = resp_val
        metrics["nep_ref"] = iin_ref / resp_val
        metrics["nep_band_max"] = float(np.max(iin_band) / resp_val)
        metrics["nep_avg_band"] = inoise_avg_band / resp_val

    if iph_val is not None and iph_val > 0.0:
        i_shot = math.sqrt(2.0 * Q_ELECTRON * iph_val)
        i_tot_ref = math.hypot(i_shot, iin_ref)
        i_tot_band = math.hypot(i_shot, inoise_avg_band)
        metrics["photocurrent_a"] = iph_val
        metrics["i_shot_a_per_rthz"] = i_shot
        metrics["shot_to_dark_margin_db"] = (
            20.0 * math.log10(i_shot / iin_ref) if iin_ref > 0.0 else float("inf")
        )
        metrics["shot_only_rin"] = i_shot / iph_val
        metrics["total_rin_ref"] = i_tot_ref / iph_val
        metrics["total_rin_band_avg"] = i_tot_band / iph_val

    return metrics
