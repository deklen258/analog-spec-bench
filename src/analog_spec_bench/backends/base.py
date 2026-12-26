"""Abstract base interface for SPICE simulation backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..raw_reader import LogData, RawData
from ..schema import CaseConfig


class BackendError(RuntimeError):
    """Raised when a SPICE backend fails to execute or locate simulation output."""


@dataclass
class SimulationOutput:
    """Result bundle produced by executing (or loading) a SPICE simulation case."""

    raw: RawData | None
    log: LogData
    log_text: str
    elapsed_seconds: float
    raw_path: Path | None = None
    log_path: Path | None = None
    backend_name: str = ""


def read_text_auto_encoding(path: Path) -> str:
    """Read a SPICE log file that may be UTF-8, Latin-1, or UTF-16-LE (LTspice)."""
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe") or (len(data) >= 4 and data[1:2] == b"\x00" and data[3:4] == b"\x00"):
        return data.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    if data.startswith(b"\xfe\xff"):
        return data.decode("utf-16-be", errors="replace").lstrip("\ufeff")
    return data.decode("utf-8", errors="replace").lstrip("\ufeff")


class SpiceBackend(ABC):
    """Abstract SPICE simulator runner."""

    name: str = "base"

    @abstractmethod
    def run_case(self, case: CaseConfig) -> SimulationOutput:
        """Execute ``case`` and return parsed waveforms and log data."""

    def close(self) -> None:
        """Release any persistent backend resources (subprocesses, COM sessions)."""

    def __enter__(self) -> SpiceBackend:  # noqa: PYI034
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
