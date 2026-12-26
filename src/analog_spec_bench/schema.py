"""Declarative bench specification schema and YAML/JSON/TOML loader."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_BACKENDS = ("ltspice", "ngspice", "multisim", "prerecorded")
VALID_ANALYSES = (
    "ac",
    "noise",
    "tian_loop_gain",
    "transient_step",
    "dc_linearity",
    "meas_log",
    "monte_carlo",
)


class SchemaError(ValueError):
    """Raised when a declarative bench specification file is malformed."""


@dataclass(frozen=True)
class SpecRule:
    """A single engineering specification check on an extracted metric."""

    metric: str
    label: str = ""
    min_val: float | None = None
    max_val: float | None = None
    target: float | None = None
    abs_tol: float | None = None
    rel_tol_pct: float | None = None
    unit: str = ""
    step: str | None = None  # None (default/single), "*" (all steps), or exact step label
    severity: str = "error"  # "error" | "warn"

    @property
    def display_label(self) -> str:
        return self.label or self.metric


@dataclass(frozen=True)
class CaseConfig:
    """A single simulation or analytical verification case inside a bench."""

    id: str
    analysis: str
    description: str = ""
    netlist: Path | None = None
    raw_file: Path | None = None
    log_file: Path | None = None
    signal: str | None = None
    step_labels: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    specs: list[SpecRule] = field(default_factory=list)


@dataclass(frozen=True)
class BenchConfig:
    """Top-level declarative analog regression bench specification."""

    name: str
    version: str
    backend: str
    base_dir: Path
    cases: list[CaseConfig]
    settings: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None


def _opt_finite_float(raw: Any, field_name: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise SchemaError(f"Field {field_name!r} must be a number, got {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        # PyYAML 1.1 parses unsigned scientific notation like "1.0e7" as str; accept valid numeric strings.
        s = raw.strip()
        try:
            val = float(s)
        except ValueError as exc:
            raise SchemaError(f"Field {field_name!r} must be a number, got {raw!r}") from exc
    else:
        raise SchemaError(f"Field {field_name!r} must be a number, got {raw!r}")
    if not math.isfinite(val):
        raise SchemaError(f"Field {field_name!r} must be finite, got {raw!r}")
    return val


def _parse_spec_rule(raw: Any, case_id: str, idx: int) -> SpecRule:
    if not isinstance(raw, dict):
        raise SchemaError(f"Case {case_id!r} spec #{idx} must be a mapping.")
    metric = raw.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        raise SchemaError(f"Case {case_id!r} spec #{idx} requires non-empty string 'metric'.")

    min_val = _opt_finite_float(raw.get("min"), f"{case_id}.specs[{idx}].min")
    max_val = _opt_finite_float(raw.get("max"), f"{case_id}.specs[{idx}].max")
    target = _opt_finite_float(raw.get("target"), f"{case_id}.specs[{idx}].target")
    abs_tol = _opt_finite_float(raw.get("abs_tol"), f"{case_id}.specs[{idx}].abs_tol")
    rel_tol_pct = _opt_finite_float(raw.get("rel_tol_pct"), f"{case_id}.specs[{idx}].rel_tol_pct")

    if min_val is not None and max_val is not None and min_val > max_val:
        raise SchemaError(f"Case {case_id!r} spec {metric!r}: min ({min_val}) > max ({max_val}).")
    if target is not None and abs_tol is None and rel_tol_pct is None:
        raise SchemaError(
            f"Case {case_id!r} spec {metric!r}: 'target' requires 'abs_tol' or 'rel_tol_pct'."
        )
    if abs_tol is not None and abs_tol < 0:
        raise SchemaError(f"Case {case_id!r} spec {metric!r}: 'abs_tol' must be >= 0.")
    if rel_tol_pct is not None and rel_tol_pct < 0:
        raise SchemaError(f"Case {case_id!r} spec {metric!r}: 'rel_tol_pct' must be >= 0.")
    if min_val is None and max_val is None and target is None:
        raise SchemaError(
            f"Case {case_id!r} spec {metric!r}: must specify at least one of 'min', 'max', or 'target'."
        )

    severity = str(raw.get("severity", "error")).lower()
    if severity not in ("error", "warn"):
        raise SchemaError(f"Case {case_id!r} spec {metric!r}: severity must be 'error' or 'warn'.")

    step_raw = raw.get("step")
    step = None if step_raw is None else str(step_raw)

    return SpecRule(
        metric=metric.strip(),
        label=str(raw.get("label", "")).strip(),
        min_val=min_val,
        max_val=max_val,
        target=target,
        abs_tol=abs_tol,
        rel_tol_pct=rel_tol_pct,
        unit=str(raw.get("unit", "")).strip(),
        step=step,
        severity=severity,
    )


def _resolve_opt_path(raw: Any, base_dir: Path) -> Path | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s)
    return p if p.is_absolute() else (base_dir / p).resolve()


def parse_bench_dict(data: Any, base_dir: Path, source_path: Path | None = None) -> BenchConfig:
    """Validate and construct a :class:`BenchConfig` from a parsed dictionary."""
    if not isinstance(data, dict):
        raise SchemaError("Top-level bench specification must be a mapping/object.")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SchemaError("Bench specification requires a non-empty string 'name'.")

    version = str(data.get("version", "1.0")).strip()
    backend = str(data.get("backend", "ltspice")).strip().lower()
    if backend not in VALID_BACKENDS:
        raise SchemaError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}.")

    settings = data.get("settings") or {}
    if not isinstance(settings, dict):
        raise SchemaError("'settings' must be a mapping.")

    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise SchemaError("Bench specification must contain a non-empty list of 'cases'.")

    cases: list[CaseConfig] = []
    seen_ids: set[str] = set()
    for idx, rc in enumerate(raw_cases):
        if not isinstance(rc, dict):
            raise SchemaError(f"Case #{idx} must be a mapping.")
        cid = rc.get("id")
        if not isinstance(cid, str) or not cid.strip():
            raise SchemaError(f"Case #{idx} requires a non-empty string 'id'.")
        cid = cid.strip()
        if cid in seen_ids:
            raise SchemaError(f"Duplicate case id: {cid!r}")
        seen_ids.add(cid)

        analysis = str(rc.get("analysis", "")).strip().lower()
        if analysis not in VALID_ANALYSES:
            raise SchemaError(
                f"Case {cid!r} has unsupported analysis {analysis!r}; expected one of {VALID_ANALYSES}."
            )

        netlist = _resolve_opt_path(rc.get("netlist"), base_dir)
        raw_file = _resolve_opt_path(rc.get("raw_file"), base_dir)
        log_file = _resolve_opt_path(rc.get("log_file"), base_dir)

        if analysis != "monte_carlo":
            if backend == "prerecorded":
                if raw_file is None and log_file is None and netlist is None:
                    raise SchemaError(
                        f"Case {cid!r} with 'prerecorded' backend requires 'raw_file', 'log_file', or 'netlist'."
                    )
            else:
                if netlist is None:
                    raise SchemaError(f"Case {cid!r} requires 'netlist' for backend {backend!r}.")

        params = rc.get("params") or {}
        if not isinstance(params, dict):
            raise SchemaError(f"Case {cid!r}: 'params' must be a mapping.")

        step_labels_raw = rc.get("step_labels") or []
        if not isinstance(step_labels_raw, list):
            raise SchemaError(f"Case {cid!r}: 'step_labels' must be a list of strings.")
        step_labels = [str(s) for s in step_labels_raw]

        raw_specs = rc.get("specs") or []
        if not isinstance(raw_specs, list):
            raise SchemaError(f"Case {cid!r}: 'specs' must be a list.")
        specs = [_parse_spec_rule(sr, cid, s_idx) for s_idx, sr in enumerate(raw_specs)]

        signal_raw = rc.get("signal")
        signal = None if signal_raw is None else str(signal_raw).strip()

        cases.append(
            CaseConfig(
                id=cid,
                analysis=analysis,
                description=str(rc.get("description", "")).strip(),
                netlist=netlist,
                raw_file=raw_file,
                log_file=log_file,
                signal=signal,
                step_labels=step_labels,
                params=dict(params),
                specs=specs,
            )
        )

    return BenchConfig(
        name=name.strip(),
        version=version,
        backend=backend,
        base_dir=base_dir.resolve(),
        cases=cases,
        settings=dict(settings),
        source_path=source_path.resolve() if source_path is not None else None,
    )


def load_bench_config(path: str | Path) -> BenchConfig:
    """Load and validate a bench spec file (YAML, JSON, or TOML)."""
    spec_path = Path(path).resolve()
    if not spec_path.is_file():
        raise FileNotFoundError(f"Bench spec file not found: {spec_path}")

    suffix = spec_path.suffix.lower()
    raw_text = spec_path.read_text(encoding="utf-8")

    if suffix in (".yaml", ".yml"):
        try:
            data = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise SchemaError(f"Failed to parse YAML bench file {spec_path}: {exc}") from exc
    elif suffix == ".json":
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"Failed to parse JSON bench file {spec_path}: {exc}") from exc
    elif suffix == ".toml":
        try:
            import tomllib  # Python 3.11+
        except ModuleNotFoundError as exc:  # pragma: no cover - Python 3.10 fallback
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ModuleNotFoundError:
                raise SchemaError("TOML specs on Python 3.10 require installing 'tomli'.") from exc
        try:
            data = tomllib.loads(raw_text)
        except ValueError as exc:
            raise SchemaError(f"Failed to parse TOML bench file {spec_path}: {exc}") from exc
    else:
        raise SchemaError(f"Unsupported bench file extension {suffix!r}; use .yaml, .yml, .json, or .toml.")

    return parse_bench_dict(data, base_dir=spec_path.parent, source_path=spec_path)
