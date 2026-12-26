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
                ".meas ac BW_3dB WHEN vm(out)=0.7071068\n"
                ".meas ac bw_vdb WHEN vdb(out)=-3.0103\n"
                ".meas ac peak_mag MAX vm(out) FROM=1 TO=1e6\n"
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
      - { metric: "BW_3dB", target: 1591.55, rel_tol_pct: 2.0, unit: "Hz" }
      - { metric: "bw_vdb", target: 1591.55, rel_tol_pct: 2.0, unit: "Hz" }
      - { metric: "peak_mag", target: 1.0, abs_tol: 0.01, unit: "V/V" }
""",
                encoding="utf-8",
            )
            res = run_bench(load_bench_config(bench_yaml), backend=NgspiceBackend())
            log_file = cir.with_suffix(".log")
            log_excerpt = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else "<no log>"
            self.assertTrue(
                res.passed,
                f"ngspice meas_log failed: {[c.to_dict() for c in res.cases]}\nLOG:\n{log_excerpt}",
            )
            # Confirm no temporary shadow netlist files were left behind in the netlist directory
            leftover = [p.name for p in td_path.glob(".*_asb_*.cir")]
            self.assertEqual(leftover, [])

            # Verify stale .raw is deleted before a failing run (cannot false-pass on old .raw)
            bad_cir = td_path / "broken.cir"
            bad_cir.write_text("* broken netlist\nR1 n1 0 INVALID_VALUE\n.ac dec 10 1 100\n.end\n", encoding="utf-8")
            stale_raw = bad_cir.with_suffix(".raw")
            stale_raw.write_text(
                "Title: Stale\nFlags: complex\nNo. Variables: 2\nNo. Points: 2\n"
                "Variables:\n\t0\tfrequency\tfrequency\n\t1\tV(out)\tvoltage\n"
                "Values:\n 0\t10.0,0.0\n\t1.0,0.0\n 1\t100.0,0.0\n\t1.0,0.0\n",
                encoding="utf-8",
            )
            bad_yaml = td_path / "bad.yaml"
            bad_yaml.write_text(
                """
name: "Broken Netlist Stale Check"
backend: "ngspice"
cases:
  - id: "bad_ac"
    analysis: "ac"
    netlist: "broken.cir"
    signal: "V(out)"
    specs:
      - { metric: "gain_ref", min: 0.5 }
""",
                encoding="utf-8",
            )
            bad_res = run_bench(load_bench_config(bad_yaml), backend=NgspiceBackend())
            self.assertFalse(bad_res.passed)
            self.assertIsNotNone(bad_res.cases[0].error)


if __name__ == "__main__":
    unittest.main()
