"""Unit tests for bench schema parsing (YAML/JSON/TOML) and spec evaluator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from analog_spec_bench.evaluator import evaluate_spec
from analog_spec_bench.schema import SchemaError, SpecRule, load_bench_config


class TestSchemaAndEvaluator(unittest.TestCase):
    def test_load_yaml_with_yaml11_unsigned_scientific_notation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bench.yaml"
            p.write_text(
                """
name: "Sci Notation Bench"
backend: "prerecorded"
cases:
  - id: "c1"
    analysis: "ac"
    raw_file: "dummy.raw"
    signal: "V(out)"
    specs:
      - metric: "gain_ref"
        target: 1.0e7
        rel_tol_pct: 2.0
      - metric: "bw_3db_hz"
        min: 3e4
        max: 1e6
""",
                encoding="utf-8",
            )
            cfg = load_bench_config(p)
            self.assertEqual(cfg.cases[0].specs[0].target, 1.0e7)
            self.assertEqual(cfg.cases[0].specs[1].min_val, 3.0e4)
            self.assertEqual(cfg.cases[0].specs[1].max_val, 1.0e6)

    def test_load_json_and_toml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pj = Path(td) / "bench.json"
            pj.write_text(
                json.dumps(
                    {
                        "name": "JSON Bench",
                        "backend": "prerecorded",
                        "cases": [
                            {
                                "id": "mc1",
                                "analysis": "monte_carlo",
                                "params": {"model": "rc_lowpass", "distributions": {}},
                                "specs": [{"metric": "yield_combined_pct", "min": 95}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cfg_j = load_bench_config(pj)
            self.assertEqual(cfg_j.name, "JSON Bench")

            pt = Path(td) / "bench.toml"
            pt.write_text(
                """
name = "TOML Bench"
backend = "prerecorded"

[[cases]]
id = "mc1"
analysis = "monte_carlo"

[cases.params]
model = "rc_lowpass"

[[cases.specs]]
metric = "bw_3db_hz_mean"
min = 1000.0
""",
                encoding="utf-8",
            )
            cfg_t = load_bench_config(pt)
            self.assertEqual(cfg_t.name, "TOML Bench")

    def test_schema_validation_rejects_bad_configs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # min > max
            p = Path(td) / "bad.yaml"
            p.write_text(
                """
name: "Bad"
cases:
  - id: "c1"
    analysis: "monte_carlo"
    specs:
      - { metric: "x", min: 10, max: 5 }
""",
                encoding="utf-8",
            )
            with self.assertRaises(SchemaError):
                load_bench_config(p)

            # target without tolerance
            p.write_text(
                """
name: "Bad2"
cases:
  - id: "c1"
    analysis: "monte_carlo"
    specs:
      - { metric: "x", target: 10 }
""",
                encoding="utf-8",
            )
            with self.assertRaises(SchemaError):
                load_bench_config(p)

            # duplicate case ids
            p.write_text(
                """
name: "Dup"
cases:
  - { id: "c1", analysis: "monte_carlo" }
  - { id: "c1", analysis: "monte_carlo" }
""",
                encoding="utf-8",
            )
            with self.assertRaises(SchemaError):
                load_bench_config(p)

            # malformed YAML raises SchemaError (not raw yaml.YAMLError)
            p.write_text("name: [unclosed\n  bad: yaml\n", encoding="utf-8")
            with self.assertRaises(SchemaError):
                load_bench_config(p)

            # backend: prerecorded allows netlist-only stem inference (per docs/spec-schema.md)
            p.write_text(
                """
name: "Prerecorded Netlist Stem"
backend: "prerecorded"
cases:
  - { id: "c1", analysis: "ac", netlist: "rc_ac.cir", signal: "V(out)" }
""",
                encoding="utf-8",
            )
            cfg_pre = load_bench_config(p)
            self.assertEqual(cfg_pre.backend, "prerecorded")
            self.assertIsNotNone(cfg_pre.cases[0].netlist)

    def test_evaluator_pass_fail_warn_error_and_margins(self) -> None:
        rule_range = SpecRule(metric="bw", min_val=100.0, max_val=200.0, unit="Hz")
        res_pass = evaluate_spec("c1", rule_range, {"bw": 130.0})
        self.assertEqual(res_pass.status, "PASS")
        self.assertAlmostEqual(res_pass.margin, 30.0)

        res_fail = evaluate_spec("c1", rule_range, {"bw": 215.0})
        self.assertEqual(res_fail.status, "FAIL")
        self.assertAlmostEqual(res_fail.margin, -15.0)

        rule_warn = SpecRule(metric="os", max_val=5.0, severity="warn", unit="%")
        res_warn = evaluate_spec("c1", rule_warn, {"os": 6.2})
        self.assertEqual(res_warn.status, "WARN")
        self.assertAlmostEqual(res_warn.margin, -1.2)

        res_missing = evaluate_spec("c1", rule_range, {})
        self.assertEqual(res_missing.status, "ERROR")

        res_nan = evaluate_spec("c1", rule_range, {"bw": float("nan")})
        self.assertEqual(res_nan.status, "ERROR")

        rule_target = SpecRule(metric="g", target=1000.0, rel_tol_pct=5.0)
        res_t = evaluate_spec("c1", rule_target, {"g": 1040.0})
        self.assertEqual(res_t.status, "PASS")
        self.assertAlmostEqual(res_t.margin, 10.0)

        # Case-insensitive fallback resolves simulator-lowercased .meas names (e.g. BW_3dB -> bw_3db)
        rule_ci = SpecRule(metric="BW_3dB", target=1591.55, rel_tol_pct=2.0)
        res_ci = evaluate_spec("c1", rule_ci, {"bw_3db": 1591.55})
        self.assertEqual(res_ci.status, "PASS")
        # Ambiguous case-only collision does not guess
        res_ambig = evaluate_spec("c1", SpecRule(metric="Foo", min_val=0.0), {"foo": 1.0, "FOO": 2.0})
        self.assertEqual(res_ambig.status, "ERROR")


if __name__ == "__main__":
    unittest.main()
