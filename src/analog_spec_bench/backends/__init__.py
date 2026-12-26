"""SPICE simulator execution backends."""

from .base import BackendError, SimulationOutput, SpiceBackend
from .ltspice import LTspiceBackend, find_ltspice_executable
from .ngspice import NgspiceBackend, find_ngspice_executable
from .prerecorded import PrerecordedBackend


def create_backend(name: str, settings: dict | None = None) -> SpiceBackend:
    """Factory returning a configured :class:`SpiceBackend` instance."""
    cfg = settings or {}
    key = name.strip().lower()
    if key == "ltspice":
        return LTspiceBackend(
            executable=cfg.get("ltspice_exe"),
            timeout=float(cfg.get("timeout", 120.0)),
        )
    if key == "ngspice":
        return NgspiceBackend(
            executable=cfg.get("ngspice_exe"),
            timeout=float(cfg.get("timeout", 120.0)),
        )
    if key == "prerecorded":
        return PrerecordedBackend()
    raise BackendError(f"Unknown backend: {name!r}")


__all__ = [
    "BackendError",
    "LTspiceBackend",
    "NgspiceBackend",
    "PrerecordedBackend",
    "SimulationOutput",
    "SpiceBackend",
    "create_backend",
    "find_ltspice_executable",
    "find_ngspice_executable",
]
