"""Declarative analog circuit & TIA SPICE regression verification framework."""

from .evaluator import SpecCheckResult, evaluate_spec
from .raw_reader import RawData, parse_ltspice_log, read_raw_file, split_stepped_blocks
from .reporting import (
    export_csv_summary,
    export_json_report,
    export_junit_xml,
    export_markdown_report,
    export_verification_plot,
)
from .runner import BenchResult, CaseResult, run_bench
from .schema import BenchConfig, CaseConfig, SpecRule, load_bench_config

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BenchConfig",
    "BenchResult",
    "CaseConfig",
    "CaseResult",
    "RawData",
    "SpecCheckResult",
    "SpecRule",
    "evaluate_spec",
    "export_csv_summary",
    "export_json_report",
    "export_junit_xml",
    "export_markdown_report",
    "export_verification_plot",
    "load_bench_config",
    "parse_ltspice_log",
    "read_raw_file",
    "run_bench",
    "split_stepped_blocks",
]
