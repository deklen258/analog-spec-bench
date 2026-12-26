"""Unit tests for SPICE backend helpers and ngspice meas_log shadow-netlist handling."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analog_spec_bench.backends.base import BackendError
from analog_spec_bench.backends.ngspice import NgspiceBackend, _inject_save_all_for_meas
from analog_spec_bench.schema import CaseConfig


class TestNgspiceBackendUnit(unittest.TestCase):
    def test_inject_save_all_for_meas_rules(self) -> None:
        # Standard netlist with .subckt/.ends and .end: must insert before .end, NOT before .ends
        deck = (
            "* Filter\n"
            ".subckt buf in out\n"
            "R1 in out 1k\n"
            ".ends buf\n"
            ".ac dec 10 1 1e6\n"
            ".meas ac bw WHEN vm(out)=0.7071\n"
            ".end\n"
        )
        patched = _inject_save_all_for_meas(deck)
        assert patched is not None
        lines = patched.splitlines()
        self.assertEqual(lines[-2], ".save all")
        self.assertEqual(lines[-1], ".end")
        self.assertEqual(lines.count(".save all"), 1)

        # Commented-out .save must NOT suppress injection
        commented = "* .save v(out)\n.ac dec 10 1 100\n.end\n"
        patched_comment = _inject_save_all_for_meas(commented)
        assert patched_comment is not None
        self.assertIn("\n.save all\n.end", patched_comment)

        # Explicit .save or .control must be left untouched (returns None)
        self.assertIsNone(_inject_save_all_for_meas("* ok\n.save v(out)\n.ac dec 10 1 100\n.end\n"))
        self.assertIsNone(_inject_save_all_for_meas("* ok\n.control\nrun\n.endc\n.end\n"))

        # Netlist missing .end still gets .save all appended
        no_end = _inject_save_all_for_meas("* no end\n.ac dec 10 1 100\n")
        assert no_end is not None
        self.assertTrue(no_end.rstrip().endswith(".save all"))

    def test_meas_log_uses_shadow_netlist_and_cleans_up_on_success_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_exe = td_path / "ngspice"
            fake_exe.write_text("", encoding="utf-8")

            cir = td_path / "rc_meas.cir"
            orig_text = "* RC\nVin in 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.ac dec 20 1 1e6\n.meas ac bw WHEN vm(out)=0.707\n.end\n"
            cir.write_text(orig_text, encoding="utf-8")

            case = CaseConfig(id="rc_meas", analysis="meas_log", netlist=cir)
            backend = NgspiceBackend(executable=str(fake_exe), timeout=10.0)

            seen_cmds: list[list[str]] = []
            seen_shadow_contents: list[str] = []

            def fake_run_ok(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                run_cir = Path(cmd[-1])
                seen_shadow_contents.append(run_cir.read_text(encoding="utf-8"))
                log_p = Path(cmd[cmd.index("-o") + 1])
                log_p.write_text("bw                  =  1.591550e+03\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch("analog_spec_bench.backends.ngspice.subprocess.run", side_effect=fake_run_ok):
                sim = backend.run_case(case)

            self.assertNotIn("-r", seen_cmds[0])
            self.assertIn(".save all\n.end", seen_shadow_contents[0])
            self.assertAlmostEqual(sim.log.scalar_meas["bw"], 1591.55)
            # Original netlist must be completely untouched, and shadow file must be deleted
            self.assertEqual(cir.read_text(encoding="utf-8"), orig_text)
            self.assertEqual(list(td_path.glob(".*_asb_*.cir")), [])

            # Timeout path must STILL clean up the shadow file
            def fake_run_timeout(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                raise subprocess.TimeoutExpired(cmd, timeout=10.0)

            with (
                patch("analog_spec_bench.backends.ngspice.subprocess.run", side_effect=fake_run_timeout),
                self.assertRaises(BackendError),
            ):
                backend.run_case(case)
            self.assertEqual(list(td_path.glob(".*_asb_*.cir")), [])


if __name__ == "__main__":
    unittest.main()
