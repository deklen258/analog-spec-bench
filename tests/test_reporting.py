"""Tests for prerecorded backend execution and JSON/Markdown/CSV/JUnit/PNG reporting."""

from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from analog_spec_bench.reporting import (
    export_csv_summary,
    export_json_report,
    export_junit_xml,
    export_markdown_report,
    export_verification_plot,
)
from analog_spec_bench.runner import run_bench
from analog_spec_bench.schema import load_bench_config


class TestReportingAndPrerecordedRunner(unittest.TestCase):
    def test_end_to_end_prerecorded_and_all_report_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Write synthetic ASCII complex AC raw file
            ac_raw = td_path / "ac.raw"
            lines = [
                "Title: * Synthetic RC AC",
                "Flags: complex",
                "No. Variables: 2",
                "No. Points: 5",
                "Variables:",
                "\t0\tfrequency\tfrequency",
                "\t1\tV(out)\tvoltage",
                "Values:",
            ]
            freqs = [10.0, 100.0, 1000.0, 1591.5494, 100000.0]
            for idx, f in enumerate(freqs):
                h = 1.0 / (1.0 + 1j * (f / 1591.5494))
                lines.append(f" {idx}\t{f:.8e},0.0")
                lines.append(f"\t{h.real:.8e},{h.imag:.8e}")
            ac_raw.write_text("\n".join(lines) + "\n", encoding="utf-8")

            # Write synthetic log for meas_log case
            meas_log = td_path / "meas.log"
            meas_log.write_text("v_dc: v(out)=4.98 at 0\n", encoding="utf-8")

            bench_yaml = td_path / "bench.yaml"
            bench_yaml.write_text(
                """
name: "Offline CI Bench"
version: "2.0"
backend: "prerecorded"
cases:
  - id: "ac_pass"
    analysis: "ac"
    raw_file: "ac.raw"
    signal: "V(out)"
    params:
      ref_freq_hz: 10.0
      band_min_hz: 10.0
      band_max_hz: 100.0
    specs:
      - { metric: "gain_ref", target: 1.0, abs_tol: 0.02, unit: "V/V" }
      - { metric: "bw_3db_hz", min: 1400.0, max: 1800.0, unit: "Hz" }

  - id: "meas_fail"
    analysis: "meas_log"
    log_file: "meas.log"
    specs:
      - { metric: "v_dc", min: 5.5, unit: "V", label: "Deliberately Failing Spec" }

  - id: "mc_ok"
    analysis: "monte_carlo"
    params:
      model: "rc_lowpass"
      trials: 200
      seed: 7
      distributions:
        R: { dist: "uniform", nominal: 1000.0, tol_pct: 1.0 }
        C: { dist: "uniform", nominal: 100e-9, tol_pct: 2.0 }
      trial_specs:
        - { metric: "bw_3db_hz", min: 1450.0, max: 1750.0 }
    specs:
      - { metric: "yield_combined_pct", min: 99.0, unit: "%" }
""",
                encoding="utf-8",
            )

            cfg = load_bench_config(bench_yaml)
            res = run_bench(cfg)
            self.assertFalse(res.passed)
            self.assertEqual(res.passed_checks, 3)
            self.assertEqual(res.failed_checks, 1)

            j_path = export_json_report(res, td_path / "out" / "report.json")
            m_path = export_markdown_report(res, td_path / "out" / "report.md")
            c_path = export_csv_summary(res, td_path / "out" / "summary.csv")
            x_path = export_junit_xml(res, td_path / "out" / "junit.xml")

            parsed_json = json.loads(j_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json["summary"]["failed_checks"], 1)

            md_txt = m_path.read_text(encoding="utf-8")
            self.assertIn("Offline CI Bench", md_txt)
            self.assertIn("Deliberately Failing Spec", md_txt)
            self.assertIn("`FAIL`", md_txt)

            with c_path.open("r", encoding="utf-8") as fh:
                csv_rows = list(csv.reader(fh))
            self.assertEqual(len(csv_rows), 5)  # header + 4 checks

            root = ET.parse(x_path).getroot()
            suite = root.find("testsuite")
            assert suite is not None
            self.assertEqual(suite.attrib["tests"], "4")
            self.assertEqual(suite.attrib["failures"], "1")

            if importlib.util.find_spec("matplotlib") is not None:
                p_path = export_verification_plot(res, td_path / "out" / "plot.png")
                assert p_path is not None
                self.assertTrue(p_path.is_file())
                self.assertEqual(p_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_json_report_sanitizes_inf_and_markdown_escapes_pipes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Zero noise density -> shot_to_dark_margin_db = +inf -> JSON export must still be strict RFC 8259
            noise_raw = td_path / "zero_noise.raw"
            noise_raw.write_text(
                "Title: Zero Noise\nFlags: real\nNo. Variables: 2\nNo. Points: 2\n"
                "Variables:\n\t0\tfrequency\tfrequency\n\t1\ti(inoise)\tcurrent\n"
                "Values:\n 0\t10.0\n\t0.0\n 1\t1000.0\n\t0.0\n",
                encoding="utf-8",
            )
            bench_yaml = td_path / "bench.yaml"
            bench_yaml.write_text(
                """
name: "Sanitize | Pipe Bench"
backend: "prerecorded"
cases:
  - id: "n0"
    analysis: "noise"
    raw_file: "zero_noise.raw"
    params:
      photocurrent_a: 1.0e-3
    specs:
      - { metric: "inoise_ref", label: "Rf || Cf Noise", max: 1.0e-12, unit: "A/rtHz" }
""",
                encoding="utf-8",
            )
            res = run_bench(load_bench_config(bench_yaml))
            j_path = export_json_report(res, td_path / "r.json")
            m_path = export_markdown_report(res, td_path / "r.md")
            j_text = j_path.read_text(encoding="utf-8")
            self.assertNotIn("Infinity", j_text)
            self.assertIsNone(json.loads(j_text)["cases"][0]["metrics"]["shot_to_dark_margin_db"])
            self.assertIn(r"Rf \|\| Cf Noise", m_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
