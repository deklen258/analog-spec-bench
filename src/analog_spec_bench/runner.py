"""Regression bench orchestration runner."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .backends import SpiceBackend, create_backend
from .evaluator import SpecCheckResult, evaluate_spec
from .metrics import (
    compute_tian_loop_gain,
    extract_ac_metrics,
    extract_dc_linearity_metrics,
    extract_noise_metrics,
    extract_stability_metrics,
    extract_step_metrics,
    run_monte_carlo,
)
from .raw_reader import RawData, split_stepped_blocks
from .schema import BenchConfig, CaseConfig


@dataclass
class CaseResult:
    """Execution results, extracted metrics, traces, and spec checks for one case."""

    case_id: str
    analysis: str
    description: str
    status: str  # "PASS" | "FAIL" | "WARN" | "ERROR"
    elapsed_seconds: float
    metrics: dict[str, Any] = field(default_factory=dict)
    step_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    checks: list[SpecCheckResult] = field(default_factory=list)
    error: str | None = None
    traces: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "analysis": self.analysis,
            "description": self.description,
            "status": self.status,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "metrics": self.metrics,
            "step_metrics": self.step_metrics,
            "checks": [c.to_dict() for c in self.checks],
            "error": self.error,
        }


@dataclass
class BenchResult:
    """Aggregated regression result across all cases in a :class:`BenchConfig`."""

    bench_name: str
    bench_version: str
    backend: str
    timestamp_utc: str
    elapsed_seconds: float
    cases: list[CaseResult]

    @property
    def all_checks(self) -> list[SpecCheckResult]:
        out: list[SpecCheckResult] = []
        for c in self.cases:
            out.extend(c.checks)
        return out

    @property
    def passed_checks(self) -> int:
        return sum(1 for c in self.all_checks if c.status == "PASS")

    @property
    def failed_checks(self) -> int:
        return sum(1 for c in self.all_checks if c.status in ("FAIL", "ERROR"))

    @property
    def warned_checks(self) -> int:
        return sum(1 for c in self.all_checks if c.status == "WARN")

    @property
    def errored_cases(self) -> int:
        return sum(1 for c in self.cases if c.error is not None)

    @property
    def passed(self) -> bool:
        return self.failed_checks == 0 and self.errored_cases == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bench_name": self.bench_name,
            "bench_version": self.bench_version,
            "backend": self.backend,
            "timestamp_utc": self.timestamp_utc,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "passed": self.passed,
            "summary": {
                "total_cases": len(self.cases),
                "errored_cases": self.errored_cases,
                "total_checks": len(self.all_checks),
                "passed_checks": self.passed_checks,
                "failed_checks": self.failed_checks,
                "warned_checks": self.warned_checks,
            },
            "cases": [c.to_dict() for c in self.cases],
        }


def _resolve_step_labels(case: CaseConfig, n_blocks: int, log_steps: list[dict[str, Any]]) -> list[str]:
    if case.step_labels and len(case.step_labels) == n_blocks:
        return list(case.step_labels)
    if log_steps and len(log_steps) == n_blocks:
        return [",".join(f"{k}={v}" for k, v in st.items()) for st in log_steps]
    return [f"step_{i}" for i in range(n_blocks)]


def _pick_noise_var(raw: RawData, explicit: str | None, candidates: tuple[str, ...]) -> int | None:
    if explicit:
        return raw.var_index(explicit)
    for cand in candidates:
        try:
            return raw.var_index(cand)
        except KeyError:
            continue
    return None


def _run_single_case(
    case: CaseConfig,
    backend: SpiceBackend,
    bench_settings: dict[str, Any],
) -> CaseResult:
    t0 = time.perf_counter()
    p = dict(case.params)

    try:
        # Pure analytical Monte Carlo case does not require SPICE execution
        if case.analysis == "monte_carlo":
            if "model" not in p:
                raise ValueError(f"Monte Carlo case {case.id!r} requires params['model'].")
            mc_res = run_monte_carlo(
                model=p["model"],
                distributions=p.get("distributions") or {},
                trials=int(p.get("trials", 1000)),
                seed=int(p.get("seed", 42)),
                trial_specs=p.get("trial_specs"),
            )
            checks = [evaluate_spec(case.id, rule, mc_res) for rule in case.specs]
            status = _aggregate_case_status(checks, error=None)
            return CaseResult(
                case_id=case.id,
                analysis=case.analysis,
                description=case.description,
                status=status,
                elapsed_seconds=time.perf_counter() - t0,
                metrics=mc_res,
                checks=checks,
            )

        sim = backend.run_case(case)
        metrics: dict[str, Any] = {}
        step_metrics: dict[str, dict[str, Any]] = {}
        traces: dict[str, Any] = {}

        if case.analysis == "meas_log":
            metrics = dict(sim.log.scalar_meas)
            if sim.log.stepped_meas:
                n_steps = max(len(v) for v in sim.log.stepped_meas.values())
                labels = _resolve_step_labels(case, n_steps, sim.log.steps)
                for i, lbl in enumerate(labels):
                    step_metrics[lbl] = {
                        k: vals[i] for k, vals in sim.log.stepped_meas.items() if i < len(vals)
                    }

        elif case.analysis == "ac":
            assert sim.raw is not None
            sig_name = case.signal or p.get("signal")
            if not sig_name:
                raise ValueError(f"AC case {case.id!r} requires 'signal' (e.g. 'V(out)').")
            idx_sig = sim.raw.var_index(sig_name)
            idx_in = sim.raw.var_index(p["input_signal"]) if p.get("input_signal") else None

            blocks = split_stepped_blocks(sim.raw)
            if len(blocks) == 1:
                blk = blocks[0]
                freq = blk[:, 0].real
                resp = blk[:, idx_sig] / blk[:, idx_in] if idx_in is not None else blk[:, idx_sig]
                metrics = extract_ac_metrics(
                    freq,
                    resp,
                    ref_freq_hz=float(p.get("ref_freq_hz", 1000.0)),
                    band_min_hz=p.get("band_min_hz"),
                    band_max_hz=p.get("band_max_hz"),
                    dropoff_db=float(p.get("dropoff_db", -3.0)),
                )
                traces = {"kind": "ac", "curves": {"nominal": (freq, resp, metrics["gain_ref"])}}
            else:
                labels = _resolve_step_labels(case, len(blocks), sim.log.steps)
                curves: dict[str, Any] = {}
                for lbl, blk in zip(labels, blocks):
                    freq = blk[:, 0].real
                    resp = blk[:, idx_sig] / blk[:, idx_in] if idx_in is not None else blk[:, idx_sig]
                    m = extract_ac_metrics(
                        freq,
                        resp,
                        ref_freq_hz=float(p.get("ref_freq_hz", 1000.0)),
                        band_min_hz=p.get("band_min_hz"),
                        band_max_hz=p.get("band_max_hz"),
                        dropoff_db=float(p.get("dropoff_db", -3.0)),
                    )
                    step_metrics[lbl] = m
                    curves[lbl] = (freq, resp, m["gain_ref"])
                traces = {"kind": "ac", "curves": curves}

        elif case.analysis == "noise":
            assert sim.raw is not None
            idx_in = _pick_noise_var(
                sim.raw,
                case.signal or p.get("inoise_signal"),
                ("i(inoise)", "v(inoise)", "inoise_spectrum"),
            )
            if idx_in is None:
                raise ValueError(
                    f"Noise case {case.id!r}: could not find input noise variable in {sim.raw.variables}."
                )
            idx_on = _pick_noise_var(
                sim.raw,
                p.get("onoise_signal"),
                ("v(onoise)", "onoise_spectrum"),
            )
            resp_a_per_w = p.get("responsivity_a_per_w", bench_settings.get("responsivity_a_per_w"))
            blocks = split_stepped_blocks(sim.raw)

            def _eval_noise_blk(blk: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
                f_arr = blk[:, 0].real
                iin_arr = blk[:, idx_in].real
                on_arr = blk[:, idx_on].real if idx_on is not None else None
                m = extract_noise_metrics(
                    f_arr,
                    iin_arr,
                    on_arr,
                    spot_freqs_hz=p.get("spot_freqs_hz"),
                    band_min_hz=p.get("band_min_hz"),
                    band_max_hz=p.get("band_max_hz"),
                    responsivity_a_per_w=resp_a_per_w,
                    photocurrent_a=p.get("photocurrent_a"),
                    ref_freq_hz=float(p.get("ref_freq_hz", 1000.0)),
                )
                return m, f_arr, iin_arr

            if len(blocks) == 1:
                metrics, f_arr, iin_arr = _eval_noise_blk(blocks[0])
                traces = {"kind": "noise", "curves": {"nominal": (f_arr, iin_arr)}, "responsivity": resp_a_per_w}
            else:
                labels = _resolve_step_labels(case, len(blocks), sim.log.steps)
                curves = {}
                for lbl, blk in zip(labels, blocks):
                    m, f_arr, iin_arr = _eval_noise_blk(blk)
                    step_metrics[lbl] = m
                    curves[lbl] = (f_arr, iin_arr)
                traces = {"kind": "noise", "curves": curves, "responsivity": resp_a_per_w}

        elif case.analysis == "tian_loop_gain":
            assert sim.raw is not None
            v_sig = str(p.get("voltage_signal", case.signal or "V(n_s1)"))
            i_sig = str(p.get("current_signal", "I(V_inj)"))
            idx_v = sim.raw.var_index(v_sig)
            idx_i = sim.raw.var_index(i_sig)
            blocks = split_stepped_blocks(sim.raw)
            if len(blocks) < 2 or (len(blocks) % 2) != 0:
                raise ValueError(
                    f"Tian loop gain case {case.id!r} requires an even number of stepped blocks >= 2 "
                    f"(pairs of V_inj=1 and I_inj=1), found {len(blocks)}."
                )
            n_pairs = len(blocks) // 2
            if n_pairs == 1:
                f_arr = blocks[0][:, 0].real
                t_s = compute_tian_loop_gain(
                    blocks[0][:, idx_v],
                    blocks[0][:, idx_i],
                    blocks[1][:, idx_v],
                    blocks[1][:, idx_i],
                )
                metrics = extract_stability_metrics(f_arr, t_s)
                traces = {"kind": "loop_gain", "curves": {"nominal": (f_arr, t_s)}}
            else:
                labels = _resolve_step_labels(case, n_pairs, [])
                curves = {}
                for k, lbl in enumerate(labels):
                    b0, b1 = blocks[2 * k], blocks[2 * k + 1]
                    f_arr = b0[:, 0].real
                    t_s = compute_tian_loop_gain(b0[:, idx_v], b0[:, idx_i], b1[:, idx_v], b1[:, idx_i])
                    step_metrics[lbl] = extract_stability_metrics(f_arr, t_s)
                    curves[lbl] = (f_arr, t_s)
                traces = {"kind": "loop_gain", "curves": curves}

        elif case.analysis == "transient_step":
            assert sim.raw is not None
            sig_name = case.signal or p.get("signal")
            if not sig_name:
                raise ValueError(f"Transient step case {case.id!r} requires 'signal'.")
            idx_sig = sim.raw.var_index(sig_name)
            blocks = split_stepped_blocks(sim.raw)
            if len(blocks) == 1:
                t_arr = blocks[0][:, 0].real
                y_arr = blocks[0][:, idx_sig].real
                metrics = extract_step_metrics(
                    t_arr,
                    y_arr,
                    step_start_s=p.get("step_start_s"),
                    settle_eval_s=p.get("settle_eval_s"),
                    settling_band_pct=float(p.get("settling_band_pct", 1.0)),
                )
                traces = {"kind": "transient_step", "curves": {"nominal": (t_arr, y_arr)}}
            else:
                labels = _resolve_step_labels(case, len(blocks), sim.log.steps)
                curves = {}
                for lbl, blk in zip(labels, blocks):
                    t_arr = blk[:, 0].real
                    y_arr = blk[:, idx_sig].real
                    step_metrics[lbl] = extract_step_metrics(
                        t_arr,
                        y_arr,
                        step_start_s=p.get("step_start_s"),
                        settle_eval_s=p.get("settle_eval_s"),
                        settling_band_pct=float(p.get("settling_band_pct", 1.0)),
                    )
                    curves[lbl] = (t_arr, y_arr)
                traces = {"kind": "transient_step", "curves": curves}

        elif case.analysis == "dc_linearity":
            assert sim.raw is not None
            sig_name = case.signal or p.get("signal")
            if not sig_name:
                raise ValueError(f"DC linearity case {case.id!r} requires 'signal'.")
            idx_sig = sim.raw.var_index(sig_name)
            idx_cur = sim.raw.var_index(p["current_signal"]) if p.get("current_signal") else None
            blocks = split_stepped_blocks(sim.raw)
            if len(blocks) == 1:
                x_arr = blocks[0][:, 0].real
                y_arr = blocks[0][:, idx_sig].real
                i_arr = blocks[0][:, idx_cur].real if idx_cur is not None else None
                metrics = extract_dc_linearity_metrics(
                    x_arr,
                    y_arr,
                    max_rel_error_pct=float(p.get("max_rel_error_pct", 0.5)),
                    linear_fit_frac=float(p.get("linear_fit_frac", 0.10)),
                    min_x_for_check=p.get("min_x_for_check"),
                    current=i_arr,
                    current_limit_a=p.get("current_limit_a"),
                )
                traces = {"kind": "dc_linearity", "curves": {"nominal": (x_arr, y_arr)}}
            else:
                labels = _resolve_step_labels(case, len(blocks), sim.log.steps)
                curves = {}
                for lbl, blk in zip(labels, blocks):
                    x_arr = blk[:, 0].real
                    y_arr = blk[:, idx_sig].real
                    i_arr = blk[:, idx_cur].real if idx_cur is not None else None
                    step_metrics[lbl] = extract_dc_linearity_metrics(
                        x_arr,
                        y_arr,
                        max_rel_error_pct=float(p.get("max_rel_error_pct", 0.5)),
                        linear_fit_frac=float(p.get("linear_fit_frac", 0.10)),
                        min_x_for_check=p.get("min_x_for_check"),
                        current=i_arr,
                        current_limit_a=p.get("current_limit_a"),
                    )
                    curves[lbl] = (x_arr, y_arr)
                traces = {"kind": "dc_linearity", "curves": curves}

        else:
            raise ValueError(f"Unsupported analysis type: {case.analysis!r}")

        checks = _evaluate_case_specs(case, metrics, step_metrics)
        status = _aggregate_case_status(checks, error=None)
        return CaseResult(
            case_id=case.id,
            analysis=case.analysis,
            description=case.description,
            status=status,
            elapsed_seconds=time.perf_counter() - t0,
            metrics=metrics,
            step_metrics=step_metrics,
            checks=checks,
            traces=traces,
        )
    except Exception as exc:  # noqa: BLE001
        return CaseResult(
            case_id=case.id,
            analysis=case.analysis,
            description=case.description,
            status="ERROR",
            elapsed_seconds=time.perf_counter() - t0,
            error=str(exc),
        )


def _evaluate_case_specs(
    case: CaseConfig,
    metrics: dict[str, Any],
    step_metrics: dict[str, dict[str, Any]],
) -> list[SpecCheckResult]:
    checks: list[SpecCheckResult] = []
    for rule in case.specs:
        if step_metrics:
            if rule.step in (None, "*"):
                for lbl, sm in step_metrics.items():
                    checks.append(evaluate_spec(case.id, rule, sm, step_label=lbl))
            elif rule.step in step_metrics:
                checks.append(evaluate_spec(case.id, rule, step_metrics[rule.step], step_label=rule.step))
            else:
                checks.append(
                    SpecCheckResult(
                        case_id=case.id,
                        step_label=rule.step,
                        metric=rule.metric,
                        label=rule.display_label,
                        value=None,
                        lower_limit=rule.min_val,
                        upper_limit=rule.max_val,
                        unit=rule.unit,
                        margin=None,
                        status="ERROR",
                        message=f"Requested step {rule.step!r} not found in {list(step_metrics.keys())}.",
                    )
                )
        else:
            checks.append(evaluate_spec(case.id, rule, metrics))
    return checks


def _aggregate_case_status(checks: list[SpecCheckResult], error: str | None) -> str:
    if error is not None:
        return "ERROR"
    if any(c.status == "ERROR" for c in checks):
        return "ERROR"
    if any(c.status == "FAIL" for c in checks):
        return "FAIL"
    if any(c.status == "WARN" for c in checks):
        return "WARN"
    return "PASS"


def run_bench(
    config: BenchConfig,
    *,
    backend: SpiceBackend | None = None,
    backend_override: str | None = None,
    case_filter: set[str] | None = None,
) -> BenchResult:
    """Execute all (or selected) verification cases in ``config`` and return a :class:`BenchResult`."""
    t0 = time.perf_counter()
    backend_name = (backend_override or config.backend).strip().lower()
    owns_backend = backend is None
    active_backend = backend if backend is not None else create_backend(backend_name, config.settings)

    try:
        if case_filter is not None:
            known_ids = {c.id for c in config.cases}
            unknown_ids = sorted(case_filter - known_ids)
            if unknown_ids:
                raise ValueError(
                    f"Unknown case ID(s) in filter: {', '.join(unknown_ids)}. "
                    f"Available cases: {', '.join(c.id for c in config.cases)}"
                )

        selected_cases = [
            c for c in config.cases if (case_filter is None or c.id in case_filter)
        ]
        results = [_run_single_case(case, active_backend, config.settings) for case in selected_cases]
    finally:
        if owns_backend:
            active_backend.close()

    return BenchResult(
        bench_name=config.name,
        bench_version=config.version,
        backend=active_backend.name,
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        elapsed_seconds=time.perf_counter() - t0,
        cases=results,
    )
