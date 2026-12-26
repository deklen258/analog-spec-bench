"""CLI tests for `analog-spec-bench` (doctor, validate, inspect-raw, run exit codes)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analog_spec_bench.cli import main


class TestCli(unittest.TestCase):
    def test_doctor_and_validate(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        info = json.loads(buf.getvalue())
        self.assertIn("ltspice_found", info)

        repo_root = Path(__file__).resolve().parents[1]
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["validate", str(repo_root / "examples" / "tia_photodetector_bench" / "bench.yaml"), "--json"])
        self.assertEqual(rc2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["valid"])

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc_bad = main(["validate", str(repo_root / "nonexistent_bench.yaml")])
        self.assertEqual(rc_bad, 2)

        with tempfile.TemporaryDirectory() as td:
            malformed = Path(td) / "malformed.yaml"
            malformed.write_text("name: [unclosed\n  oops: 1\n", encoding="utf-8")
            err_buf2 = io.StringIO()
            with redirect_stderr(err_buf2):
                rc_malformed = main(["validate", str(malformed)])
            self.assertEqual(rc_malformed, 2)
            self.assertIn("Validation failed", err_buf2.getvalue())

    def test_run_exit_codes_and_inspect_raw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            raw_p = td_path / "tran.raw"
            raw_p.write_text(
                "Title: Step\nFlags: real\nNo. Variables: 2\nNo. Points: 3\n"
                "Variables:\n\t0\ttime\ttime\n\t1\tV(out)\tvoltage\n"
                "Values:\n 0\t0.0\n\t0.0\n 1\t1e-6\n\t5.0\n 2\t2e-6\n\t5.0\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_raw = main(["inspect-raw", str(raw_p), "--json"])
            self.assertEqual(rc_raw, 0)
            self.assertEqual(json.loads(buf.getvalue())["n_points"], 3)

            pass_yaml = td_path / "pass.yaml"
            pass_yaml.write_text(
                """
name: "Pass Suite"
backend: "prerecorded"
cases:
  - id: "step1"
    analysis: "transient_step"
    raw_file: "tran.raw"
    signal: "V(out)"
    params: { step_start_s: 0.0, settle_eval_s: 2e-6 }
    specs:
      - { metric: "v_final", target: 5.0, abs_tol: 0.1 }
""",
                encoding="utf-8",
            )
            out_dir = td_path / "reports"
            with redirect_stdout(io.StringIO()):
                rc_pass = main(["run", str(pass_yaml), "--out-dir", str(out_dir)])
            self.assertEqual(rc_pass, 0)
            self.assertTrue((out_dir / "report.json").is_file())
            self.assertTrue((out_dir / "report.md").is_file())
            self.assertTrue((out_dir / "junit.xml").is_file())
            self.assertTrue((out_dir / "summary.csv").is_file())

            fail_yaml = td_path / "fail.yaml"
            fail_yaml.write_text(
                """
name: "Fail Suite"
backend: "prerecorded"
cases:
  - id: "step1"
    analysis: "transient_step"
    raw_file: "tran.raw"
    signal: "V(out)"
    params: { step_start_s: 0.0, settle_eval_s: 2e-6 }
    specs:
      - { metric: "v_final", min: 9.0 }
""",
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                rc_fail = main(["run", str(fail_yaml)])
            self.assertEqual(rc_fail, 1)

            # Unknown --case ID must fail cleanly with config error exit code 2 (never PASS 0!)
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_unknown_case = main(["run", str(pass_yaml), "--case", "does_not_exist"])
            self.assertEqual(rc_unknown_case, 2)
            self.assertIn("does_not_exist", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
