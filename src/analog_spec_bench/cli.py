"""Command-line interface for ``analog-spec-bench`` (``asb``)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Any

from .backends import (
    find_ltspice_executable,
    find_multisim_mcp_command,
    find_ngspice_executable,
)
from .raw_reader import RawFormatError, read_raw_file, split_stepped_blocks
from .reporting import (
    export_csv_summary,
    export_json_report,
    export_junit_xml,
    export_markdown_report,
    export_verification_plot,
)
from .runner import run_bench
from .schema import VALID_BACKENDS, SchemaError, load_bench_config

CLI_VERSION = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analog-spec-bench",
        description="Declarative analog circuit & TIA SPICE regression verification framework.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {CLI_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Execute a declarative bench specification and verify specs.")
    p_run.add_argument("bench_file", help="Path to bench.yaml / bench.json / bench.toml.")
    p_run.add_argument(
        "--backend",
        choices=list(VALID_BACKENDS),
        default=None,
        help="Override simulator backend declared in the bench file.",
    )
    p_run.add_argument(
        "--case",
        action="append",
        dest="cases",
        default=None,
        help="Run only specified case ID(s) (may be repeated).",
    )
    p_run.add_argument(
        "--out-dir",
        default=None,
        help="Write default report.json, report.md, junit.xml, and summary.csv into this directory.",
    )
    p_run.add_argument("--json", dest="json_out", default=None, help="Explicit JSON report path.")
    p_run.add_argument("--markdown", dest="md_out", default=None, help="Explicit Markdown report path.")
    p_run.add_argument("--junit", dest="junit_out", default=None, help="Explicit JUnit XML report path.")
    p_run.add_argument("--csv", dest="csv_out", default=None, help="Explicit CSV summary path.")
    p_run.add_argument("--plot", dest="plot_out", default=None, help="Optional PNG verification plot path.")

    p_val = sub.add_parser("validate", help="Validate a bench specification file without running simulations.")
    p_val.add_argument("bench_file", help="Path to bench.yaml / bench.json / bench.toml.")
    p_val.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_raw = sub.add_parser("inspect-raw", help="Inspect a binary LTspice or ASCII SPICE .raw file.")
    p_raw.add_argument("raw_file", help="Path to .raw file.")
    p_raw.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_doc = sub.add_parser("doctor", help="Check installed Python dependencies and SPICE backends.")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        lt_exe = find_ltspice_executable()
        ng_exe = find_ngspice_executable()
        ms_cmd = find_multisim_mcp_command()
        has_mpl = importlib.util.find_spec("matplotlib") is not None
        report: dict[str, Any] = {
            "version": CLI_VERSION,
            "platform": platform.system(),
            "python_version": platform.python_version(),
            "ltspice_found": lt_exe is not None,
            "ltspice_exe": lt_exe,
            "ngspice_found": ng_exe is not None,
            "ngspice_exe": ng_exe,
            "multisim_mcp_found": ms_cmd is not None,
            "multisim_mcp_cmd": ms_cmd,
            "matplotlib_available": has_mpl,
        }
        if args.as_json:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(f"analog-spec-bench {CLI_VERSION} environment check")
            print(f"  Platform     : {report['platform']} (Python {report['python_version']})")
            print(f"  LTspice      : {'OK (' + lt_exe + ')' if lt_exe else 'NOT FOUND (set LTSPICE_EXE)'}")
            print(f"  ngspice      : {'OK (' + ng_exe + ')' if ng_exe else 'NOT FOUND (set NGSPICE_EXE)'}")
            print(
                f"  multisim-mcp : {'OK (' + ' '.join(ms_cmd) + ')' if ms_cmd else 'NOT FOUND (install multisim-mcp or set MULTISIM_MCP_CMD)'}"
            )
            print(f"  Matplotlib   : {'OK' if has_mpl else 'NOT INSTALLED (optional for --plot)'}")
        return 0

    if args.command == "validate":
        try:
            cfg = load_bench_config(args.bench_file)
        except (FileNotFoundError, SchemaError, ValueError) as exc:
            print(f"Validation failed: {exc}", file=sys.stderr)
            return 2
        payload = {
            "valid": True,
            "name": cfg.name,
            "version": cfg.version,
            "backend": cfg.backend,
            "cases": len(cfg.cases),
            "specs": sum(len(c.specs) for c in cfg.cases),
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(
                f"VALID: {cfg.name} v{cfg.version} (backend={cfg.backend}, "
                f"{len(cfg.cases)} cases, {payload['specs']} specs)"
            )
        return 0

    if args.command == "inspect-raw":
        try:
            raw = read_raw_file(args.raw_file)
            blocks = split_stepped_blocks(raw)
        except (FileNotFoundError, RawFormatError, ValueError, OSError) as exc:
            print(f"Failed to inspect raw file: {exc}", file=sys.stderr)
            return 2
        info = {
            "file": str(Path(args.raw_file).resolve()),
            "title": raw.title,
            "plotname": raw.plotname,
            "flags": raw.flags,
            "is_complex": raw.is_complex,
            "n_points": int(raw.data.shape[0]),
            "n_variables": len(raw.variables),
            "n_steps": len(blocks),
            "variables": raw.variables,
        }
        if args.as_json:
            print(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(f"Title     : {info['title']}")
            print(f"Plotname  : {info['plotname']} ({'complex' if info['is_complex'] else 'real'})")
            print(f"Shape     : {info['n_points']} points x {info['n_variables']} vars ({info['n_steps']} step(s))")
            print(f"Variables : {', '.join(info['variables'])}")
        return 0

    if args.command == "run":
        try:
            cfg = load_bench_config(args.bench_file)
        except (FileNotFoundError, SchemaError, ValueError) as exc:
            print(f"Config error: {exc}", file=sys.stderr)
            return 2

        case_filter = set(args.cases) if args.cases else None
        try:
            result = run_bench(cfg, backend_override=args.backend, case_filter=case_filter)
        except ValueError as exc:
            print(f"Run configuration error: {exc}", file=sys.stderr)
            return 2

        out_dir = Path(args.out_dir).resolve() if args.out_dir else None
        json_path = Path(args.json_out) if args.json_out else (out_dir / "report.json" if out_dir else None)
        md_path = Path(args.md_out) if args.md_out else (out_dir / "report.md" if out_dir else None)
        junit_path = Path(args.junit_out) if args.junit_out else (out_dir / "junit.xml" if out_dir else None)
        csv_path = Path(args.csv_out) if args.csv_out else (out_dir / "summary.csv" if out_dir else None)
        plot_path = Path(args.plot_out) if args.plot_out else None

        if json_path:
            export_json_report(result, json_path)
        if md_path:
            export_markdown_report(result, md_path)
        if junit_path:
            export_junit_xml(result, junit_path)
        if csv_path:
            export_csv_summary(result, csv_path)
        if plot_path:
            try:
                export_verification_plot(result, plot_path)
            except ImportError as exc:
                print(f"Plot export failed: {exc}", file=sys.stderr)
                return 2

        status_word = "PASS" if result.passed else "FAIL"
        print(
            f"[{status_word}] {result.bench_name} ({result.backend}) — "
            f"{result.passed_checks}/{len(result.all_checks)} checks passed, "
            f"{result.failed_checks} failed, {result.warned_checks} warnings, "
            f"{result.errored_cases} case errors ({result.elapsed_seconds:.2f}s)"
        )
        for case in result.cases:
            if case.error:
                print(f"  [ERROR] {case.case_id}: {case.error}")
            else:
                for chk in case.checks:
                    step_tag = f"[{chk.step_label}] " if chk.step_label else ""
                    val_str = "n/a" if chk.value is None else f"{chk.value:.4g}"
                    print(
                        f"  [{chk.status:5s}] {case.case_id} {step_tag}{chk.metric}: "
                        f"{val_str} {chk.unit} (limit {chk.format_limit()} {chk.unit})".rstrip()
                    )
        return 0 if result.passed else 1

    return 2
