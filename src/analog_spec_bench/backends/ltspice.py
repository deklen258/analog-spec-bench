"""LTspice batch-mode (``-b``) simulation backend."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from ..raw_reader import LogData, parse_ltspice_log, read_raw_file
from ..schema import CaseConfig
from .base import BackendError, SimulationOutput, SpiceBackend, read_text_auto_encoding


def find_ltspice_executable(override: str | None = None) -> str | None:
    """Locate an installed LTspice executable without hardcoding personal user paths."""
    candidates: list[str | None] = [
        override,
        os.environ.get("LTSPICE_EXE"),
        shutil.which("LTspice"),
        shutil.which("LTspice.exe"),
        shutil.which("XVIIx64"),
        shutil.which("XVIIx64.exe"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "ADI" / "LTspice" / "LTspice.exe"),
        r"C:\Program Files\ADI\LTspice\LTspice.exe",
        r"C:\Program Files\LTC\LTspiceXVII\XVIIx64.exe",
        "/Applications/LTspice.app/Contents/MacOS/LTspice",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(Path(cand))
    return None


class LTspiceBackend(SpiceBackend):
    """Executes SPICE netlists using LTspice batch mode (``LTspice -b <cir>``)."""

    name = "ltspice"

    def __init__(self, executable: str | None = None, timeout: float = 120.0) -> None:
        self._explicit_exe = executable
        self.timeout = float(timeout)

    def resolve_executable(self) -> str:
        exe = find_ltspice_executable(self._explicit_exe)
        if not exe:
            raise BackendError(
                "LTspice executable not found. Install LTspice or set the LTSPICE_EXE environment variable."
            )
        return exe

    def run_case(self, case: CaseConfig) -> SimulationOutput:
        if case.netlist is None:
            raise BackendError(f"Case {case.id!r} has no netlist path.")
        if not case.netlist.is_file():
            raise BackendError(f"Netlist not found for case {case.id!r}: {case.netlist}")

        exe = self.resolve_executable()
        raw_path = case.netlist.with_suffix(".raw")
        log_path = case.netlist.with_suffix(".log")

        # Remove stale artifacts from previous runs so a silent simulator failure cannot false-pass
        for stale in (raw_path, log_path):
            try:
                if stale.is_file():
                    stale.unlink()
            except OSError:
                pass

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [exe, "-b", str(case.netlist)],
                check=False,
                cwd=str(case.netlist.parent),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendError(
                f"LTspice timed out after {self.timeout:.1f}s on case {case.id!r} ({case.netlist.name})."
            ) from exc
        elapsed = time.perf_counter() - t0

        log_text = read_text_auto_encoding(log_path) if log_path.is_file() else ""
        if proc.returncode != 0:
            raise BackendError(
                f"LTspice exited with code {proc.returncode} on {case.netlist.name}.\n"
                f"LOG:\n{log_text[-2000:]}\nSTDERR:\n{proc.stderr[-1000:]}"
            )

        log_data = parse_ltspice_log(log_text) if log_text else LogData()
        raw_data = read_raw_file(raw_path) if raw_path.is_file() else None
        if raw_data is None and case.analysis != "meas_log":
            raise BackendError(
                f"LTspice produced no .raw waveform file for case {case.id!r}: {raw_path}\n"
                f"LOG:\n{log_text[-2000:]}"
            )

        return SimulationOutput(
            raw=raw_data,
            log=log_data,
            log_text=log_text,
            elapsed_seconds=elapsed,
            raw_path=raw_path if raw_path.is_file() else None,
            log_path=log_path if log_path.is_file() else None,
            backend_name=self.name,
        )
