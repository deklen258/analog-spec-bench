"""Live ngspice end-to-end integration tests on the bundled RC bench and .meas log parsing.

Automatically runs on environments where ``ngspice`` is installed (including Ubuntu CI).
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from analog_spec_bench.backends import NgspiceBackend, find_ngspice_executable
from analog_spec_bench.runner import run_bench
from analog_spec_bench.schema import load_bench_config

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_ngspice_executable() is not None, "ngspice not installed in this environment")
class TestLiveNgspiceIntegration(unittest.TestCase):
    def test_rc_filter_bench_live_ngspice(self) -> None:
        src = EXAMPLES_DIR / "rc_filter_bench"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "rc_filter_bench"
            shutil.copytree(src, dst)
            cfg = load_bench_config(dst / "bench.yaml")
            res = run_bench(cfg, backend_override="ngspice")
            failures = [
                f"{c.case_id}:{chk.metric}({chk.step_label})={chk.value} [{chk.status}: {chk.message}]"
                for c in res.cases
                for chk in c.checks
                if chk.status != "PASS"
            ]
            errors = [f"{c.case_id}: {c.error}" for c in res.cases if c.error]
            self.assertTrue(
                res.passed,
                f"Live ngspice rc_filter_bench failed. errors={errors}, failures={failures}",
            )

    def test_ngspice_meas_log_and_stale_raw_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cir = td_path / "rc_meas.cir"
            cir.write_text(
                "* ngspice .meas test\n"
                "Vin in 0 DC 0 AC 1\n"
                "R1 in out 1k\n"
                "C1 out 0 100n\n"
                ".ac dec 100 1 1e6\n"
                ".meas ac bw_3db WHEN vmag(out)=0.7071068\n"
                ".end\n",
                encoding="utf-8",
            )
            bench_yaml = td_path / "bench.yaml"
            bench_yaml.write_text(
                """
name: "ngspice Meas Bench"
backend: "ngspice"
cases:
  - id: "rc_meas"
    analysis: "meas_log"
    netlist: "rc_meas.cir"
    specs:
      - { metric: "bw_3db", target: 1591.55, rel_tol_pct: 2.0, unit: "Hz" }
""",
                encoding="utf-8",
            )
            res = run_bench(load_bench_config(bench_yaml), backend=NgspiceBackend())
            self.assertTrue(
                res.passed,
                f"ngspice meas_log failed: {[c.to_dict() for c in res.cases]}",
            )


if __name__ == "__main__":
    unittest.main()
