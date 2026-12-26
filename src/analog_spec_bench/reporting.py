"""JSON, Markdown, CSV, JUnit XML, and optional Matplotlib plot exporters."""

from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .runner import BenchResult, CaseResult


def _fmt_num(val: float | None, unit: str = "") -> str:
    if val is None:
        return "n/a"
    s = f"{val:.4g}"
    return f"{s} {unit}".strip()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _md_escape(text: str) -> str:
    return text.replace("|", r"\|").replace("\n", " ")


def export_json_report(result: BenchResult, path: str | Path) -> Path:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_json(result.to_dict())
    out.write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out


def export_markdown_report(result: BenchResult, path: str | Path) -> Path:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    overall = "PASS" if result.passed else "FAIL"
    lines: list[str] = [
        f"# Analog Spec Bench Report: {result.bench_name}",
        "",
        f"- **Overall Status**: `{overall}`",
        f"- **Version**: `{result.bench_version}` | **Backend**: `{result.backend}`",
        f"- **Timestamp (UTC)**: `{result.timestamp_utc}` | **Duration**: `{result.elapsed_seconds:.2f} s`",
        (
            f"- **Summary**: {len(result.cases)} cases ({result.errored_cases} errors) | "
            f"{result.passed_checks}/{len(result.all_checks)} checks passed "
            f"({result.failed_checks} failed, {result.warned_checks} warnings)"
        ),
        "",
        "## Specification Matrix",
        "",
        "| Case | Step | Spec | Measured | Limit | Margin | Status |",
        "|---|---|---|---|---|---|---|",
    ]

    for case in result.cases:
        if case.error:
            lines.append(f"| `{case.case_id}` | - | *(execution error)* | - | - | - | `ERROR` |")
            continue
        if not case.checks:
            lines.append(f"| `{case.case_id}` | - | *(info only)* | - | - | - | `PASS` |")
            continue
        for chk in case.checks:
            step_col = f"`{_md_escape(chk.step_label)}`" if chk.step_label else "-"
            measured = _md_escape(_fmt_num(chk.value, chk.unit))
            limit = _md_escape(f"{chk.format_limit()} {chk.unit}".strip())
            margin = _md_escape(_fmt_num(chk.margin, chk.unit))
            lines.append(
                f"| `{_md_escape(chk.case_id)}` | {step_col} | {_md_escape(chk.label)} (`{_md_escape(chk.metric)}`) | "
                f"{measured} | {limit} | {margin} | `{chk.status}` |"
            )

    # Include error details if any
    errors = [c for c in result.cases if c.error]
    failed_chks = [c for c in result.all_checks if c.status in ("FAIL", "ERROR", "WARN")]
    if errors or failed_chks:
        lines.extend(["", "## Diagnostics & Violations", ""])
        for c in errors:
            lines.append(f"- **Case `{c.case_id}` ERROR**: {c.error}")
        for chk in failed_chks:
            step_str = f"[{chk.step_label}] " if chk.step_label else ""
            lines.append(
                f"- **{chk.status}** `{chk.case_id}` {step_str}`{chk.metric}`: {chk.message}"
            )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_csv_summary(result: BenchResult, path: str | Path) -> Path:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "case_id",
                "step_label",
                "metric",
                "label",
                "value",
                "lower_limit",
                "upper_limit",
                "unit",
                "margin",
                "status",
                "message",
            ]
        )
        for chk in result.all_checks:
            w.writerow(
                [
                    chk.case_id,
                    chk.step_label or "",
                    chk.metric,
                    chk.label,
                    "" if chk.value is None else f"{chk.value:.8g}",
                    "" if chk.lower_limit is None else f"{chk.lower_limit:.8g}",
                    "" if chk.upper_limit is None else f"{chk.upper_limit:.8g}",
                    chk.unit,
                    "" if chk.margin is None else f"{chk.margin:.8g}",
                    chk.status,
                    chk.message,
                ]
            )
    return out


def export_junit_xml(result: BenchResult, path: str | Path) -> Path:
    """Export CI-compatible JUnit XML test report."""
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    suites = ET.Element("testsuites", name=result.bench_name)
    total_tests = len(result.all_checks) + result.errored_cases
    total_failures = sum(1 for c in result.all_checks if c.status == "FAIL")
    total_errors = result.errored_cases + sum(1 for c in result.all_checks if c.status == "ERROR")

    suite = ET.SubElement(
        suites,
        "testsuite",
        name=result.bench_name,
        tests=str(total_tests),
        failures=str(total_failures),
        errors=str(total_errors),
        time=f"{result.elapsed_seconds:.4f}",
    )

    for case in result.cases:
        if case.error:
            tc = ET.SubElement(
                suite,
                "testcase",
                classname=case.case_id,
                name=f"{case.case_id}.execution",
                time=f"{case.elapsed_seconds:.4f}",
            )
            err = ET.SubElement(tc, "error", message="Case execution failed")
            err.text = case.error
            continue

        for chk in case.checks:
            name_suffix = f"[{chk.step_label}]" if chk.step_label else ""
            tc = ET.SubElement(
                suite,
                "testcase",
                classname=case.case_id,
                name=f"{chk.metric}{name_suffix}",
                time=f"{case.elapsed_seconds / max(len(case.checks), 1):.4f}",
            )
            if chk.status == "FAIL":
                fail = ET.SubElement(tc, "failure", message=chk.message or "Spec violation")
                fail.text = (
                    f"{chk.label}: measured={_fmt_num(chk.value, chk.unit)}, "
                    f"limit={chk.format_limit()} {chk.unit}, margin={_fmt_num(chk.margin, chk.unit)}"
                )
            elif chk.status == "ERROR":
                err = ET.SubElement(tc, "error", message=chk.message or "Metric evaluation error")
                err.text = chk.message
            elif chk.status == "WARN":
                out_el = ET.SubElement(tc, "system-out")
                out_el.text = f"WARNING: {chk.message}"

    tree = ET.ElementTree(suites)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:  # pragma: no cover
        pass
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def _plot_case_panel(ax: Any, case: CaseResult) -> None:
    tr = case.traces
    kind = tr.get("kind")
    curves: dict[str, Any] = tr.get("curves") or {}
    badge = f"[{case.status}]"
    ax.set_title(f"{case.case_id} ({case.analysis}) {badge}", fontsize=10, fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.5)

    if kind == "ac":
        for lbl, (freq, resp, gain_ref) in curves.items():
            mag = np.maximum(np.abs(resp), 1e-300)
            rel_db = 20.0 * np.log10(mag / max(float(gain_ref), 1e-300))
            ax.semilogx(freq, rel_db, lw=1.8, label=lbl)
        ax.axhline(-3.0, color="#666666", ls="--", lw=0.9, alpha=0.7)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Relative Gain (dB)")
        ax.legend(fontsize=8, loc="best")

    elif kind == "noise":
        resp = tr.get("responsivity")
        for lbl, (freq, iin) in curves.items():
            iin_pos = np.maximum(np.asarray(iin, dtype=np.float64), 1e-300)
            if resp and float(resp) > 0:
                ax.loglog(freq, iin_pos / float(resp), lw=1.8, label=f"{lbl} NEP")
            else:
                ax.loglog(freq, iin_pos, lw=1.8, label=lbl)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("NEP (W/rtHz)" if resp else "Input Noise Density")
        ax.legend(fontsize=8, loc="best")

    elif kind == "loop_gain":
        ax_ph = ax.twinx()
        for lbl, (freq, t_s) in curves.items():
            mag_db = 20.0 * np.log10(np.maximum(np.abs(t_s), 1e-300))
            ph_deg = np.degrees(np.unwrap(np.angle(t_s)))
            ax.semilogx(freq, mag_db, lw=1.8, label=f"{lbl} |T| dB")
            ax_ph.semilogx(freq, ph_deg, lw=1.2, ls="--", alpha=0.8, label=f"{lbl} Phase (deg)")
        ax.axhline(0.0, color="#333333", ls=":", lw=0.9)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("|T(s)| (dB)")
        ax_ph.set_ylabel("Phase (deg)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_ph.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    elif kind == "transient_step":
        max_t = max(float(np.max(t_arr)) for t_arr, _ in curves.values())
        scale = 1e6 if max_t < 1e-3 else (1e3 if max_t < 1.0 else 1.0)
        unit = "us" if scale == 1e6 else ("ms" if scale == 1e3 else "s")
        for lbl, (t_arr, y_arr) in curves.items():
            ax.plot(t_arr * scale, y_arr, lw=1.8, label=lbl)
        ax.set_xlabel(f"Time ({unit})")
        ax.set_ylabel("Amplitude")
        ax.legend(fontsize=8, loc="best")

    elif kind == "dc_linearity":
        for lbl, (x_arr, y_arr) in curves.items():
            ax.plot(x_arr, y_arr, lw=1.8, label=lbl)
        ax.set_xlabel("Sweep Input")
        ax.set_ylabel("Output")
        ax.legend(fontsize=8, loc="best")


def export_verification_plot(result: BenchResult, path: str | Path) -> Path | None:
    """Generate a multi-panel PNG engineering verification figure (requires matplotlib)."""
    plot_cases = [c for c in result.cases if c.traces.get("curves")]
    if not plot_cases:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Generating plots requires matplotlib. Install with: pip install 'analog-spec-bench[plot]'"
        ) from exc

    n = len(plot_cases)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0 * ncols, 4.4 * nrows), dpi=180)
    axes_flat = list(np.atleast_1d(axes).ravel())

    for ax, case in zip(axes_flat, plot_cases):
        _plot_case_panel(ax, case)
    for ax in axes_flat[n:]:
        ax.axis("off")

    status_word = "PASS" if result.passed else "FAIL"
    fig.suptitle(
        f"{result.bench_name} ({result.backend}) — {status_word} "
        f"[{result.passed_checks}/{len(result.all_checks)} specs]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
