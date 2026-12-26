"""Seed-reproducible analytical Monte Carlo tolerance & yield analysis engine."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any

import numpy as np

K_BOLTZMANN = 1.380649e-23


def _model_rc_lowpass(params: dict[str, float]) -> dict[str, float]:
    """Built-in analytical first-order RC low-pass filter model."""
    r = float(params["R"])
    c = float(params["C"])
    t_k = float(params.get("T_K", 300.15))
    fc = 1.0 / (2.0 * math.pi * r * c)
    # Integrated output thermal noise Vrms = sqrt(k*T/C)
    v_rms = math.sqrt(K_BOLTZMANN * t_k / c)
    return {
        "bw_3db_hz": fc,
        "output_noise_rms_v": v_rms,
        "tau_s": r * c,
    }


def _model_tia_single_stage(params: dict[str, float]) -> dict[str, float]:
    """Built-in analytical single-stage photodetector TIA model (bandwidth, flatness, NEP)."""
    rf = float(params["Rf"])
    cf = float(params["Cf"])
    cd = float(params.get("Cd", 3.0e-12))
    rsh = float(params.get("Rsh", 2.0e9))
    gbw = float(params.get("GBW", 11.0e6))
    en_op = float(params.get("en_op", 5.1e-9))
    in_op = float(params.get("in_op", 0.8e-15))
    resp = float(params.get("responsivity", 0.72))
    t_k = float(params.get("T_K", 300.15))
    f_ref = float(params.get("f_ref", 1000.0))

    # Closed-loop feedback pole & Butterworth-like loop crossover estimate
    f_fb = 1.0 / (2.0 * math.pi * rf * cf)
    f_loop = math.sqrt(gbw / (2.0 * math.pi * rf * max(cd + cf, 1e-15)))
    bw_est = min(f_fb, f_loop)

    # Input-referred current noise density at f_ref
    i2_rf = 4.0 * K_BOLTZMANN * t_k / rf
    i2_rsh = 4.0 * K_BOLTZMANN * t_k / rsh
    i2_op = in_op**2
    y_in = math.hypot(1.0 / rf + 1.0 / rsh, 2.0 * math.pi * f_ref * (cd + cf))
    i2_en = (en_op * y_in) ** 2
    i_in = math.sqrt(i2_rf + i2_rsh + i2_op + i2_en)
    nep = i_in / resp

    return {
        "dc_gain_ohm": rf,
        "bw_3db_hz": bw_est,
        "inoise_ref_a_per_rthz": i_in,
        "nep_ref_w_per_rthz": nep,
    }


BUILTIN_MODELS: dict[str, Callable[[dict[str, float]], dict[str, float]]] = {
    "rc_lowpass": _model_rc_lowpass,
    "tia_single_stage": _model_tia_single_stage,
}


def resolve_model_callable(model_ref: str | Callable[[dict[str, float]], dict[str, float]]) -> Callable[[dict[str, float]], dict[str, float]]:
    if callable(model_ref):
        return model_ref
    if model_ref in BUILTIN_MODELS:
        return BUILTIN_MODELS[model_ref]
    if ":" in model_ref:
        mod_name, func_name = model_ref.split(":", 1)
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, func_name)
        if callable(fn):
            return fn
    raise ValueError(
        f"Unknown Monte Carlo model {model_ref!r}. "
        f"Use one of {sorted(BUILTIN_MODELS)} or 'module.path:function'."
    )


def _sample_distribution(rng: np.random.Generator, spec: dict[str, Any], n: int) -> np.ndarray:
    dist = str(spec.get("dist", "uniform")).strip().lower()
    if dist == "const":
        return np.full(n, float(spec["value"]), dtype=np.float64)
    if dist == "uniform":
        if "low" in spec and "high" in spec:
            lo, hi = float(spec["low"]), float(spec["high"])
            if lo > hi:
                raise ValueError(f"Uniform distribution requires low <= high: {spec}")
        elif "nominal" in spec and "tol_pct" in spec:
            nom = float(spec["nominal"])
            tol_pct = float(spec["tol_pct"])
            if tol_pct < 0.0:
                raise ValueError(f"Uniform distribution requires tol_pct >= 0: {spec}")
            frac = tol_pct / 100.0
            a, b = nom * (1.0 - frac), nom * (1.0 + frac)
            lo, hi = min(a, b), max(a, b)
        else:
            raise ValueError(f"Uniform distribution requires (low, high) or (nominal, tol_pct): {spec}")
        return rng.uniform(lo, hi, size=n)
    if dist in ("normal", "gaussian"):
        mean = float(spec.get("mean", spec.get("nominal", 0.0)))
        if "std" in spec:
            std = float(spec["std"])
        elif "tol_pct" in spec:
            tol_pct = float(spec["tol_pct"])
            if tol_pct < 0.0:
                raise ValueError(f"Normal distribution requires tol_pct >= 0: {spec}")
            # Treat tol_pct as 3-sigma bound
            std = abs(mean) * (tol_pct / 100.0) / 3.0
        else:
            raise ValueError(f"Normal distribution requires 'std' or 'tol_pct': {spec}")
        if std < 0.0:
            raise ValueError(f"Normal distribution requires std >= 0: {spec}")
        if "min" in spec and "max" in spec and float(spec["min"]) > float(spec["max"]):
            raise ValueError(f"Normal distribution requires min <= max: {spec}")
        arr = rng.normal(mean, std, size=n)
        if "min" in spec:
            arr = np.maximum(arr, float(spec["min"]))
        if "max" in spec:
            arr = np.minimum(arr, float(spec["max"]))
        return arr
    raise ValueError(f"Unsupported distribution type {dist!r}; expected 'uniform', 'normal', or 'const'.")


def run_monte_carlo(
    model: str | Callable[[dict[str, float]], dict[str, float]],
    distributions: dict[str, dict[str, Any]],
    *,
    trials: int = 1000,
    seed: int = 42,
    trial_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute ``trials`` randomized evaluations and compute per-metric stats and joint yield %."""
    n = int(trials)
    if n < 1:
        raise ValueError("Monte Carlo 'trials' must be >= 1.")

    model_fn = resolve_model_callable(model)
    rng = np.random.default_rng(int(seed))
    samples = {name: _sample_distribution(rng, dspec, n) for name, dspec in distributions.items()}

    outputs: dict[str, list[float]] = {}
    for i in range(n):
        trial_in = {k: float(arr[i]) for k, arr in samples.items()}
        res = model_fn(trial_in)
        for mk, mv in res.items():
            outputs.setdefault(mk, []).append(float(mv))

    summary: dict[str, Any] = {"trials": n, "seed": int(seed)}
    arrays = {mk: np.asarray(vals, dtype=np.float64) for mk, vals in outputs.items()}
    for mk, arr in arrays.items():
        summary[f"{mk}_min"] = float(np.min(arr))
        summary[f"{mk}_mean"] = float(np.mean(arr))
        summary[f"{mk}_std"] = float(np.std(arr))
        summary[f"{mk}_p05"] = float(np.percentile(arr, 5))
        summary[f"{mk}_p95"] = float(np.percentile(arr, 95))
        summary[f"{mk}_max"] = float(np.max(arr))

    # Evaluate trial-level spec pass/fail masks for yield calculation
    if trial_specs:
        joint_pass = np.ones(n, dtype=bool)
        for sp in trial_specs:
            mk = str(sp["metric"])
            if mk not in arrays:
                raise KeyError(f"Monte Carlo trial_spec metric {mk!r} not returned by model.")
            arr = arrays[mk]
            mask = np.ones(n, dtype=bool)
            if sp.get("min") is not None:
                mask &= arr >= float(sp["min"])
            if sp.get("max") is not None:
                mask &= arr <= float(sp["max"])
            yield_pct = float(np.mean(mask) * 100.0)
            summary[f"yield_{mk}_pct"] = yield_pct
            joint_pass &= mask
        summary["yield_combined_pct"] = float(np.mean(joint_pass) * 100.0)

    return summary
