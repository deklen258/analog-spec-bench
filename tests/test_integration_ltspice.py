"""Live LTspice end-to-end integration tests on the bundled RC and TIA example benches.

Automatically skipped on headless CI environments where LTspice is not installed.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from analog_spec_bench.backends import find_ltspice_executable
from analog_spec_bench.runner import run_bench
from analog_spec_bench.schema import load_bench_config

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_ltspice_executable() is not None, "LTspice not installed in this environment")
class TestLiveLTspiceIntegration(unittest.TestCase):
    def _run_example_in_tempdir(self, example_name: str) -> None:
        src = EXAMPLES_DIR / example_name
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / example_name
            shutil.copytree(src, dst)
            cfg = load_bench_config(dst / "bench.yaml")
            res = run_bench(cfg)
            failures = [
                f"{c.case_id}:{chk.metric}({chk.step_label})={chk.value} [{chk.status}: {chk.message}]"
                for c in res.cases
                for chk in c.checks
                if chk.status != "PASS"
            ]
            errors = [f"{c.case_id}: {c.error}" for c in res.cases if c.error]
            self.assertTrue(
                res.passed,
                f"Live LTspice bench {example_name!r} failed. errors={errors}, failures={failures}",
            )
            for c in res.cases:
                if c.analysis == "dc_linearity" and c.metrics:
                    self.assertLessEqual(
                        c.metrics["max_rel_error_pct_in_linear_region"],
                        0.5,
                        f"DC linear-region error blown up in {c.case_id}: {c.metrics}",
                    )

    def test_rc_filter_bench_live_ltspice(self) -> None:
        self._run_example_in_tempdir("rc_filter_bench")

    def test_tia_photodetector_bench_live_ltspice(self) -> None:
        self._run_example_in_tempdir("tia_photodetector_bench")


if __name__ == "__main__":
    unittest.main()
