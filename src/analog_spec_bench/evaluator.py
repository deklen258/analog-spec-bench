"""Specification rule assertion and engineering margin evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .schema import SpecRule


@dataclass(frozen=True)
class SpecCheckResult:
    """Result of evaluating one :class:`SpecRule` against a measured metric."""

    case_id: str
    step_label: str | None
    metric: str
    label: str
    value: float | None
    lower_limit: float | None
    upper_limit: float | None
    unit: str
    margin: float | None
    status: str  # "PASS" | "FAIL" | "WARN" | "ERROR"
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "step_label": self.step_label,
            "metric": self.metric,
            "label": self.label,
            "value": self.value,
            "lower_limit": self.lower_limit,
            "upper_limit": self.upper_limit,
            "unit": self.unit,
            "margin": self.margin,
            "status": self.status,
            "message": self.message,
        }

    def format_limit(self) -> str:
        lo, hi = self.lower_limit, self.upper_limit
        if lo is not None and hi is not None:
            return f"[{lo:.4g}, {hi:.4g}]"
        if lo is not None:
            return f">= {lo:.4g}"
        if hi is not None:
            return f"<= {hi:.4g}"
        return "n/a"


def _effective_bounds(rule: SpecRule) -> tuple[float | None, float | None]:
    lo = rule.min_val
    hi = rule.max_val
    if rule.target is not None:
        tols: list[float] = []
        if rule.abs_tol is not None:
            tols.append(rule.abs_tol)
        if rule.rel_tol_pct is not None:
            tols.append(abs(rule.target) * (rule.rel_tol_pct / 100.0))
        tol = min(tols) if tols else 0.0
        t_lo = rule.target - tol
        t_hi = rule.target + tol
        lo = t_lo if lo is None else max(lo, t_lo)
        hi = t_hi if hi is None else min(hi, t_hi)
    return lo, hi


def _lookup_metric(metrics: dict[str, Any], key: str) -> Any:
    if key in metrics:
        return metrics[key]
    # SPICE simulators (both LTspice and ngspice) lowercase `.meas` names in .log output;
    # fall back to a unique case-insensitive match when exact lookup misses.
    key_low = key.lower()
    matches = [v for k, v in metrics.items() if k.lower() == key_low]
    if len(matches) == 1:
        return matches[0]
    return None


def evaluate_spec(
    case_id: str,
    rule: SpecRule,
    metrics: dict[str, Any],
    *,
    step_label: str | None = None,
) -> SpecCheckResult:
    """Evaluate a single :class:`SpecRule` against an extracted metrics dictionary."""
    lo, hi = _effective_bounds(rule)
    raw_val = _lookup_metric(metrics, rule.metric)

    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return SpecCheckResult(
            case_id=case_id,
            step_label=step_label,
            metric=rule.metric,
            label=rule.display_label,
            value=None,
            lower_limit=lo,
            upper_limit=hi,
            unit=rule.unit,
            margin=None,
            status="ERROR",
            message=f"Metric {rule.metric!r} is missing or non-numeric (got {raw_val!r}).",
        )

    val = float(raw_val)
    if not math.isfinite(val):
        return SpecCheckResult(
            case_id=case_id,
            step_label=step_label,
            metric=rule.metric,
            label=rule.display_label,
            value=None,
            lower_limit=lo,
            upper_limit=hi,
            unit=rule.unit,
            margin=None,
            status="ERROR",
            message=f"Metric {rule.metric!r} is non-finite ({raw_val!r}).",
        )

    margins: list[float] = []
    violations: list[str] = []
    if lo is not None:
        margins.append(val - lo)
        if val < lo:
            violations.append(f"value {val:.6g} < min {lo:.6g}")
    if hi is not None:
        margins.append(hi - val)
        if val > hi:
            violations.append(f"value {val:.6g} > max {hi:.6g}")

    margin = min(margins) if margins else None
    if not violations:
        return SpecCheckResult(
            case_id=case_id,
            step_label=step_label,
            metric=rule.metric,
            label=rule.display_label,
            value=val,
            lower_limit=lo,
            upper_limit=hi,
            unit=rule.unit,
            margin=margin,
            status="PASS",
            message="",
        )

    status = "WARN" if rule.severity == "warn" else "FAIL"
    return SpecCheckResult(
        case_id=case_id,
        step_label=step_label,
        metric=rule.metric,
        label=rule.display_label,
        value=val,
        lower_limit=lo,
        upper_limit=hi,
        unit=rule.unit,
        margin=margin,
        status=status,
        message="; ".join(violations),
    )
