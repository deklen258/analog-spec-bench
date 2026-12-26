"""ngspice batch-mode (``ngspice -b``) simulation backend."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from ..raw_reader import LogData, parse_ltspice_log, read_raw_file
from ..schema import CaseConfig
from .base import BackendError, SimulationOutput, SpiceBackend, read_text_auto_encoding

_HAS_SAVE_OR_CONTROL_RE = re.compile(r"^\s*\.(?:save|control)\b", re.IGNORECASE | re.MULTILINE)
_END_DIRECTIVE_RE = re.compile(r"^\s*\.end(?:\s|$)", re.IGNORECASE)


def _inject_save_all_for_meas(netlist_text: str) -> str | None:
    """Return netlist text with ``.save all`` inserted before ``.end`` if needed.

    In ngspice <= 45.x batch mode without ``-r``, the ``.meas`` auto-save pre-pass
    fails to strip AC output modifiers such as ``vm()`` / ``vdb()`` / ``vp()`` down
    to base node voltages ``v()``, causing AC analysis to abort with
    ``Error: no data saved for A.C. Small signal analysis``. Adding ``.save all``
    when the netlist specifies neither ``.save`` nor ``.control`` resolves this
    without altering user netlists on disk.
    """
    if _HAS_SAVE_OR_CONTROL_RE.search(netlist_text):
        return None

    lines = netlist_text.splitlines()
    end_idx: int | None = None
    for i in range(len(lines) - 1, -1, -1):
        if _END_DIRECTIVE_RE.match(lines[i]):
            end_idx = i
            break

    if end_idx is not None:
        lines.insert(end_idx, ".save all")
    else:
        lines.append(".save all")
    return "\n".join(lines) + "\n"


def find_ngspice_executable(override: str | None = None) -> str | None:
    candidates: list[str | None] = [
        override,
        os.environ.get("NGSPICE_EXE"),
        shutil.which("ngspice"),
        shutil.which("ngspice_con"),
        shutil.which("ngspice.exe"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(Path(cand))
    return None


class NgspiceBackend(SpiceBackend):
    """Executes SPICE netlists using ``ngspice -b -r <raw> -o <log> <cir>``."""

    name = "ngspice"

    def __init__(self, executable: str | None = None, timeout: float = 120.0) -> None:
        self._explicit_exe = executable
        self.timeout = float(timeout)

    def resolve_executable(self) -> str:
        exe = find_ngspice_executable(self._explicit_exe)
        if not exe:
            raise BackendError(
                "ngspice executable not found. Install ngspice or set the NGSPICE_EXE environment variable."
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

        # ngspice disables `.meas` when `-r <rawfile>` is passed in batch mode (-b),
        # and ngspice <= 45.x requires `.save all` so AC `.meas` functions (vm/vdb/vp)
        # do not abort with "no data saved for A.C. Small signal analysis".
        run_netlist = case.netlist
        shadow_netlist: Path | None = None
        if case.analysis == "meas_log":
            patched = _inject_save_all_for_meas(read_text_auto_encoding(case.netlist))
            if patched is not None:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    prefix=f".{case.netlist.stem}_asb_",
                    suffix=".cir",
                    dir=case.netlist.parent,
                    delete=False,
                ) as tmp_fh:
                    tmp_fh.write(patched)
                    shadow_netlist = Path(tmp_fh.name)
                run_netlist = shadow_netlist
            cmd = [exe, "-b", "-o", str(log_path), str(run_netlist)]
        else:
            cmd = [exe, "-b", "-r", str(raw_path), "-o", str(log_path), str(run_netlist)]

        t0 = time.perf_counter()
        try:
            try:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    cwd=str(case.netlist.parent),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendError(
                    f"ngspice timed out after {self.timeout:.1f}s on case {case.id!r}."
                ) from exc
        finally:
            if shadow_netlist is not None:
                try:
                    if shadow_netlist.is_file():
                        shadow_netlist.unlink()
                except OSError:
                    pass
        elapsed = time.perf_counter() - t0

        log_text = read_text_auto_encoding(log_path) if log_path.is_file() else ""
        if proc.returncode != 0:
            raise BackendError(
                f"ngspice exited with code {proc.returncode} on {case.netlist.name}.\n"
                f"LOG:\n{log_text[-2000:]}\nSTDERR:\n{proc.stderr[-1000:]}"
            )

        log_data = parse_ltspice_log(log_text) if log_text else LogData()
        raw_data = read_raw_file(raw_path) if raw_path.is_file() else None
        if raw_data is None and case.analysis != "meas_log":
            raise BackendError(
                f"ngspice produced no .raw waveform file for case {case.id!r}: {raw_path}"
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
