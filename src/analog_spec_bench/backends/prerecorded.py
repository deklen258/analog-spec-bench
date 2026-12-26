"""Offline / prerecorded ``.raw`` + ``.log`` backend for license-free CI verification."""

from __future__ import annotations

import time

from ..raw_reader import LogData, parse_ltspice_log, read_raw_file
from ..schema import CaseConfig
from .base import BackendError, SimulationOutput, SpiceBackend, read_text_auto_encoding


class PrerecordedBackend(SpiceBackend):
    """Loads pre-generated ``.raw`` and ``.log`` files instead of launching a SPICE simulator."""

    name = "prerecorded"

    def run_case(self, case: CaseConfig) -> SimulationOutput:
        t0 = time.perf_counter()
        raw_path = case.raw_file
        log_path = case.log_file

        if raw_path is None and case.netlist is not None:
            candidate = case.netlist.with_suffix(".raw")
            if candidate.is_file():
                raw_path = candidate
        if log_path is None and case.netlist is not None:
            candidate = case.netlist.with_suffix(".log")
            if candidate.is_file():
                log_path = candidate

        raw_data = read_raw_file(raw_path) if raw_path is not None and raw_path.is_file() else None
        log_text = read_text_auto_encoding(log_path) if log_path is not None and log_path.is_file() else ""
        log_data = parse_ltspice_log(log_text) if log_text else LogData()

        if raw_data is None and not log_text:
            raise BackendError(
                f"Prerecorded backend found neither raw_file ({raw_path}) nor log_file ({log_path}) "
                f"for case {case.id!r}."
            )

        return SimulationOutput(
            raw=raw_data,
            log=log_data,
            log_text=log_text,
            elapsed_seconds=time.perf_counter() - t0,
            raw_path=raw_path if raw_path is not None and raw_path.is_file() else None,
            log_path=log_path if log_path is not None and log_path.is_file() else None,
            backend_name=self.name,
        )
