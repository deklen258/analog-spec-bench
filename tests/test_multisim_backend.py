"""Unit and MCP stdio protocol tests for ``MultisimBackend``."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from analog_spec_bench.backends import (
    BackendError,
    MultisimBackend,
    create_backend,
    extract_multisim_netlist_and_command,
    find_multisim_mcp_command,
)
from analog_spec_bench.runner import run_bench
from analog_spec_bench.schema import load_bench_config

_SAMPLE_COMPLEX_AC_RAW = """\
Title: RC Low-Pass AC
Date: Fri Dec 25 21:00:00 2026
Plotname: AC Analysis
Flags: complex
No. Variables: 2
No. Points: 5
Variables:
\t0\tfrequency\tfrequency\tgrid=3
\t1\tv(out)\tvoltage
Values:
 0\t1.000000e+000,0.000000e+000
\t9.999998e-001,-6.283184e-004
 1\t1.000000e+001,0.000000e+000
\t9.999605e-001,-6.282936e-003
 2\t1.000000e+002,0.000000e+000
\t9.960681e-001,-6.258480e-002
 3\t1.591549e+003,0.000000e+000
\t5.000000e-001,-5.000000e-001
 4\t1.000000e+005,0.000000e+000
\t2.532386e-004,-1.591146e-002
"""

_MOCK_MCP_SERVER_SCRIPT = r"""
import json
import sys
from pathlib import Path

RAW_TEXT = __RAW_PLACEHOLDER__

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-multisim-mcp", "version": "0.1.0"},
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "notifications/initialized":
        continue
    elif method == "tools/call":
        params = req.get("params", {})
        args = params.get("arguments", {})
        case_name = args.get("case_name", "")
        if case_name == "fail_case":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": "Error: XSPICE syntax failure"}],
                    "isError": True,
                },
            }
        else:
            out_raw = Path(args["output_raw"])
            out_log = Path(args["output_log"])
            out_raw.write_text(RAW_TEXT, encoding="utf-8")
            out_log.write_text("Mock Multisim run OK\n", encoding="utf-8")
            payload = {
                "raw_path": str(out_raw),
                "log_path": str(out_log),
                "n_points": 5,
                "analysis_cmd": args.get("analysis_cmd"),
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "isError": False,
                },
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"""
_MOCK_MCP_SERVER_SCRIPT = _MOCK_MCP_SERVER_SCRIPT.replace(
    "__RAW_PLACEHOLDER__", repr(_SAMPLE_COMPLEX_AC_RAW)
)


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def run_spice(
        self,
        case_name: str,
        netlist: str,
        analysis_cmd: str,
        *,
        output_raw: str | Path | None = None,
        output_log: str | Path | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "case_name": case_name,
                "netlist": netlist,
                "analysis_cmd": analysis_cmd,
                "output_raw": str(output_raw) if output_raw else None,
                "output_log": str(output_log) if output_log else None,
                "timeout": timeout,
            }
        )
        assert output_raw is not None and output_log is not None
        Path(output_raw).write_text(_SAMPLE_COMPLEX_AC_RAW, encoding="utf-8")
        Path(output_log).write_text("Multisim OK\n", encoding="utf-8")
        return {"raw_path": str(output_raw), "log_path": str(output_log)}

    def close(self) -> None:
        self.closed = True


class TestMultisimBackend(unittest.TestCase):
    def test_extract_netlist_and_command(self) -> None:
        raw_cir = "\ufeff* RC test\nVin in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.ac dec 100 1 1e6\n.end\n"
        body, cmd = extract_multisim_netlist_and_command(raw_cir)
        self.assertEqual(cmd, "ac dec 100 1 1e6")
        self.assertNotIn(".ac", body.lower())
        self.assertIn(".end", body.lower())

        body2, cmd2 = extract_multisim_netlist_and_command(
            "* Explicit override\nR1 in 0 1k\n",
            explicit_cmd=".op",
        )
        self.assertEqual(cmd2, "op")
        self.assertTrue(body2.rstrip().endswith(".end"))

        with self.assertRaises(BackendError):
            extract_multisim_netlist_and_command("* Missing analysis\nR1 in 0 1k\n.end\n")

        with self.assertRaises(BackendError):
            extract_multisim_netlist_and_command("* Stepped\n.step param R 1k 2k 1k\n.ac dec 10 1 100\n.end\n")

    def test_find_multisim_mcp_command_precedence(self) -> None:
        self.assertEqual(find_multisim_mcp_command(["custom-ms", "serve"]), ["custom-ms", "serve"])
        with mock.patch.dict(os.environ, {"MULTISIM_MCP_CMD": "my-multisim-mcp serve"}):
            self.assertEqual(find_multisim_mcp_command(), ["my-multisim-mcp", "serve"])

    def test_create_backend_and_injected_client_run_bench(self) -> None:
        be = create_backend("multisim", {"timeout": 45, "multisim_mcp_cmd": ["echo", "serve"]})
        self.assertIsInstance(be, MultisimBackend)
        self.assertEqual(be.name, "multisim")
        self.assertAlmostEqual(be.timeout, 45.0)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cir = td_path / "rc_ac.cir"
            cir.write_text(
                "* RC AC\nVin in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.ac dec 100 1 1e5\n.end\n",
                encoding="utf-8",
            )
            bench_yaml = td_path / "bench.yaml"
            bench_yaml.write_text(
                """
name: "Multisim Injected Client Bench"
backend: "multisim"
cases:
  - id: "rc_ac"
    analysis: "ac"
    netlist: "rc_ac.cir"
    signal: "V(out)"
    params:
      ref_freq_hz: 10.0
      band_min_hz: 1.0
      band_max_hz: 100.0
    specs:
      - { metric: "gain_ref", target: 1.0, rel_tol_pct: 1.0, unit: "V/V" }
      - { metric: "bw_3db_hz", target: 1591.55, rel_tol_pct: 1.0, unit: "Hz" }
""",
                encoding="utf-8",
            )
            fake = _FakeClient()
            backend = MultisimBackend(client=fake)
            res = run_bench(load_bench_config(bench_yaml), backend=backend)
            self.assertTrue(res.passed, [c.to_dict() for c in res.cases])
            self.assertEqual(res.backend, "multisim")
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(fake.calls[0]["analysis_cmd"], "ac dec 100 1 1e5")

    def test_stdio_mcp_subprocess_roundtrip_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            srv = td_path / "mock_mcp_server.py"
            srv.write_text(_MOCK_MCP_SERVER_SCRIPT, encoding="utf-8")

            cir_ok = td_path / "rc_ok.cir"
            cir_ok.write_text(
                "* RC AC\nVin in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.ac dec 10 1 1e5\n.end\n",
                encoding="utf-8",
            )
            cir_fail = td_path / "rc_fail.cir"
            cir_fail.write_text(
                "* Broken\nR1 in 0 1k\n.ac dec 10 1 1e5\n.end\n",
                encoding="utf-8",
            )
            # Pre-seed stale .raw next to cir_fail to confirm stale cleanup
            stale_raw = cir_fail.with_suffix(".raw")
            stale_raw.write_text(_SAMPLE_COMPLEX_AC_RAW, encoding="utf-8")

            bench_yaml = td_path / "bench.yaml"
            bench_yaml.write_text(
                f"""
name: "Multisim Stdio MCP Roundtrip"
backend: "multisim"
settings:
  timeout: 30
  multisim_mcp_cmd:
    - {json.dumps(sys.executable)}
    - {json.dumps(str(srv))}
cases:
  - id: "ok_case"
    analysis: "ac"
    netlist: "rc_ok.cir"
    signal: "V(out)"
    params:
      ref_freq_hz: 10.0
    specs:
      - {{ metric: "gain_ref", target: 1.0, rel_tol_pct: 1.0 }}
      - {{ metric: "bw_3db_hz", target: 1591.55, rel_tol_pct: 1.0 }}
  - id: "fail_case"
    analysis: "ac"
    netlist: "rc_fail.cir"
    signal: "V(out)"
    specs:
      - {{ metric: "gain_ref", min: 0.5 }}
""",
                encoding="utf-8",
            )
            res = run_bench(load_bench_config(bench_yaml))
            self.assertFalse(res.passed)
            self.assertEqual(res.cases[0].status, "PASS")
            self.assertEqual(res.cases[1].status, "ERROR")
            self.assertIn("XSPICE syntax failure", res.cases[1].error or "")
            self.assertFalse(stale_raw.exists())


if __name__ == "__main__":
    unittest.main()
