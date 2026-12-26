"""Universal SPICE ``.raw`` waveform reader and LTspice ``.log`` parser.

Supports:
- LTspice binary ``.raw`` files (UTF-16-LE and Latin-1 headers; complex128,
  float64 double-precision, and standard mixed float64-axis/float32-signal).
- SPICE3 / Nutmeg / ngspice / NI Multisim ASCII ``.raw`` files (real & complex,
  3-column and 4-column multi-word variable definitions).
- Stepped ``.raw`` block splitting and LTspice ``.log`` ``.meas`` / ``.step``
  metadata extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class RawFormatError(ValueError):
    """Raised when a SPICE ``.raw`` file cannot be parsed."""


@dataclass
class RawData:
    """Parsed SPICE waveform matrix and metadata."""

    title: str
    plotname: str
    flags: str
    variables: list[str]
    variable_types: list[str]
    data: np.ndarray  # shape: (n_points, n_variables), float64 or complex128
    is_complex: bool

    def var_index(self, target: str) -> int:
        """Case-insensitive variable lookup by name."""
        tl = target.strip().lower()
        for idx, name in enumerate(self.variables):
            if name.lower() == tl:
                return idx
        raise KeyError(f"Variable {target!r} not found in {self.variables}")

    def column(self, target: str) -> np.ndarray:
        return self.data[:, self.var_index(target)]


@dataclass
class LogData:
    """Parsed SPICE log measurements and ``.step`` corner metadata."""

    scalar_meas: dict[str, float] = field(default_factory=dict)
    stepped_meas: dict[str, list[float]] = field(default_factory=dict)
    steps: list[dict[str, float | str]] = field(default_factory=list)


def _parse_header_lines(header_text: str) -> tuple[dict[str, str], list[str], list[str]]:
    meta: dict[str, str] = {}
    var_names: list[str] = []
    var_types: list[str] = []
    in_vars = False

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "Variables:":
            in_vars = True
            continue
        if in_vars:
            parts = line.split()
            if len(parts) >= 4:
                # Multisim 4-column format: <idx> <col_id> <type> <signal name...>
                # vs LTspice standard 3-column format: <idx> <name> <type>
                # Detect by checking whether parts[2] looks like a known SPICE var type
                known_types = {
                    "time",
                    "frequency",
                    "voltage",
                    "current",
                    "device_current",
                    "subckt_current",
                    "gain",
                    "impedance",
                    "power",
                    "temperature",
                    "param",
                }
                if parts[2].lower() in known_types and parts[1].lower() not in known_types:
                    var_names.append(" ".join(parts[3:]))
                    var_types.append(parts[2])
                else:
                    var_names.append(parts[1])
                    var_types.append(parts[2])
            elif len(parts) >= 3:
                var_names.append(parts[1])
                var_types.append(parts[2])
            elif len(parts) == 2:
                var_names.append(parts[1])
                var_types.append("unknown")
        elif ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()

    return meta, var_names, var_types


def _read_binary_raw(raw_bytes: bytes, path_str: str) -> RawData:
    marker_utf16 = "Binary:\n".encode("utf-16-le")
    idx = raw_bytes.find(marker_utf16)
    enc = "utf-16-le"
    marker = marker_utf16

    if idx < 0:
        marker_crlf16 = "Binary:\r\n".encode("utf-16-le")
        idx = raw_bytes.find(marker_crlf16)
        marker = marker_crlf16

    if idx < 0:
        marker_b = b"Binary:\n"
        idx = raw_bytes.find(marker_b)
        enc = "latin1"
        marker = marker_b

    if idx < 0:
        marker_bcrlf = b"Binary:\r\n"
        idx = raw_bytes.find(marker_bcrlf)
        enc = "latin1"
        marker = marker_bcrlf

    if idx < 0:
        raise RawFormatError(f"Cannot locate Binary marker in {path_str}")

    header_text = raw_bytes[:idx].decode(enc, errors="replace")
    data_bytes = raw_bytes[idx + len(marker) :]
    meta, var_names, var_types = _parse_header_lines(header_text)

    flags = meta.get("Flags", "")
    n_vars = int(meta.get("No. Variables", len(var_names)))
    n_pts = int(meta.get("No. Points", 0))
    if n_vars <= 0 or n_pts <= 0 or len(var_names) != n_vars:
        raise RawFormatError(
            f"Invalid binary raw header in {path_str}: n_vars={n_vars}, parsed_vars={len(var_names)}, n_pts={n_pts}"
        )

    is_complex = "complex" in flags.lower()
    is_double = "double" in flags.lower()

    if is_complex:
        expected = n_pts * n_vars * 16
        if len(data_bytes) < expected:
            raise RawFormatError(
                f"Truncated complex binary raw {path_str}: need {expected} bytes, have {len(data_bytes)}"
            )
        arr = np.frombuffer(data_bytes, dtype=np.complex128, count=n_pts * n_vars).reshape(n_pts, n_vars).copy()
    elif is_double:
        expected = n_pts * n_vars * 8
        if len(data_bytes) < expected:
            raise RawFormatError(
                f"Truncated double binary raw {path_str}: need {expected} bytes, have {len(data_bytes)}"
            )
        arr = np.frombuffer(data_bytes, dtype=np.float64, count=n_pts * n_vars).reshape(n_pts, n_vars).copy()
    else:
        # LTspice default real binary layout: col 0 is float64, cols 1..n_vars-1 are float32
        row_bytes = 8 + 4 * (n_vars - 1)
        expected = n_pts * row_bytes
        if len(data_bytes) < expected:
            raise RawFormatError(
                f"Truncated mixed-precision binary raw {path_str}: need {expected} bytes, have {len(data_bytes)}"
            )
        dt = np.dtype([("v0", np.float64)] + [(f"v{i}", np.float32) for i in range(1, n_vars)])
        rec = np.frombuffer(data_bytes, dtype=dt, count=n_pts)
        arr = np.column_stack([rec[f"v{i}"].astype(np.float64) for i in range(n_vars)])

    return RawData(
        title=meta.get("Title", ""),
        plotname=meta.get("Plotname", ""),
        flags=flags,
        variables=var_names,
        variable_types=var_types,
        data=arr,
        is_complex=is_complex,
    )


def _read_ascii_raw(text: str, path_str: str) -> RawData:
    val_marker = re.search(r"^\s*Values:\s*$", text, flags=re.MULTILINE)
    if not val_marker:
        raise RawFormatError(f"Cannot locate Values: marker in ASCII raw {path_str}")

    header_text = text[: val_marker.start()]
    values_text = text[val_marker.end() :]
    meta, var_names, var_types = _parse_header_lines(header_text)

    n_vars = len(var_names)
    if n_vars == 0:
        raise RawFormatError(f"No variables found in ASCII raw {path_str}")

    flags = meta.get("Flags", "")
    is_complex = "complex" in flags.lower()

    points: list[list[complex | float]] = []
    current: list[complex | float] = []
    for raw_line in values_text.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        parts = s.split()
        if len(current) == 0 and len(parts) >= 2:
            token = "".join(parts[1:])
        else:
            token = "".join(parts)
        if "," in token:
            is_complex = True
            re_s, im_s = token.split(",", 1)
            current.append(complex(float(re_s), float(im_s)))
        else:
            val = float(token)
            current.append(complex(val, 0.0) if is_complex else val)

        if len(current) == n_vars:
            points.append(current)
            current = []

    if current:
        raise RawFormatError(f"Truncated point in ASCII raw {path_str}: got {len(current)}/{n_vars}")
    if not points:
        raise RawFormatError(f"No data points found in ASCII raw {path_str}")

    dtype = np.complex128 if is_complex else np.float64
    arr = np.array(points, dtype=dtype)
    return RawData(
        title=meta.get("Title", ""),
        plotname=meta.get("Plotname", ""),
        flags=flags,
        variables=var_names,
        variable_types=var_types,
        data=arr,
        is_complex=is_complex,
    )


def read_raw_file(path: str | Path) -> RawData:
    """Auto-detect and parse either a binary (LTspice) or ASCII SPICE ``.raw`` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Raw file not found: {p}")

    raw_bytes = p.read_bytes()
    has_binary = (
        "Binary:\n".encode("utf-16-le") in raw_bytes
        or "Binary:\r\n".encode("utf-16-le") in raw_bytes
        or b"Binary:\n" in raw_bytes
        or b"Binary:\r\n" in raw_bytes
    )
    if has_binary:
        return _read_binary_raw(raw_bytes, str(p))

    # ASCII raw (UTF-16-LE with/without BOM or UTF-8/Latin-1)
    if b"\x00V\x00a\x00l\x00u\x00e\x00s\x00:" in raw_bytes or raw_bytes.startswith(b"\xff\xfe"):
        text = raw_bytes.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    else:
        text = raw_bytes.decode("utf-8", errors="replace")
    return _read_ascii_raw(text, str(p))


def split_stepped_blocks(raw: RawData) -> list[np.ndarray]:
    """Split a stepped SPICE ``.raw`` matrix into per-step 2D numpy blocks."""
    arr = raw.data
    if len(arr) <= 1:
        return [arr]
    x = np.abs(arr[:, 0]) if raw.is_complex else arr[:, 0].real
    # Detect sweep direction from first step; split when sweep resets backward
    if x[1] >= x[0]:
        splits = np.where(np.diff(x) < 0)[0] + 1
    else:
        splits = np.where(np.diff(x) > 0)[0] + 1
    bounds = [0, *[int(i) for i in splits], len(x)]
    return [arr[bounds[i] : bounds[i + 1]] for i in range(len(bounds) - 1)]


def parse_ltspice_log(log_text: str) -> LogData:
    """Parse scalar ``.meas``, stepped ``.meas`` tables, and ``.step`` lines from an LTspice log."""
    scalar_meas: dict[str, float] = {}
    stepped_meas: dict[str, list[float]] = {}
    steps: list[dict[str, float | str]] = []

    # Parse `.step param1=val1 param2=val2` lines
    for line in log_text.splitlines():
        s = line.strip()
        if s.lower().startswith(".step "):
            pairs: dict[str, float | str] = {}
            for tok in s[6:].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        pairs[k] = float(v)
                    except ValueError:
                        pairs[k] = v
            if pairs:
                steps.append(pairs)

    # Parse stepped measurement tables:
    # Measurement: in_1k
    #   step    ...
    #      1    1.23e-14 ...
    table_pat = re.compile(r"Measurement:\s+([a-zA-Z0-9_]+)\s*\r?\n(.*?)(?:\r?\n\s*\r?\n|\Z)", re.S)
    for m in table_pat.finditer(log_text):
        mname = m.group(1)
        vals: list[float] = []
        for row_line in m.group(2).splitlines():
            rm = re.match(r"^\s*\d+\s+\(?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", row_line)
            if rm:
                vals.append(float(rm.group(1)))
        if vals:
            stepped_meas[mname] = vals

    # Parse single-run measurement lines
    for line in log_text.splitlines():
        m = re.match(r"^\s*([a-zA-Z0-9_]+):\s+.*?=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b", line)
        if m:
            scalar_meas[m.group(1)] = float(m.group(2))
            continue
        m2 = re.match(
            r"^\s*([a-zA-Z0-9_]+):\s+.*?=\s*\(([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)dB,",
            line,
        )
        if m2:
            scalar_meas[m2.group(1) + "_dB"] = float(m2.group(2))
            continue
        m3 = re.match(r"^\s*([a-zA-Z0-9_]+):.*?AT\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$", line)
        if m3:
            scalar_meas[m3.group(1)] = float(m3.group(2))

    return LogData(scalar_meas=scalar_meas, stepped_meas=stepped_meas, steps=steps)
