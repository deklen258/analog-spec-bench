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

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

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
        """Case-insensitive variable lookup with LTspice/ngspice naming fallbacks."""
        tl = target.strip().lower()
        for idx, name in enumerate(self.variables):
            if name.lower() == tl:
                return idx

        # Portable fallback: V(node) <-> node (voltage), I(dev) <-> dev#branch (current)
        if tl.startswith("v(") and tl.endswith(")"):
            inner = tl[2:-1].strip()
            for idx, name in enumerate(self.variables):
                if name.lower() == inner and self.variable_types[idx].lower() == "voltage":
                    return idx
        elif tl.startswith("i(") and tl.endswith(")"):
            inner = tl[2:-1].strip()
            branch = f"{inner}#branch"
            for idx, name in enumerate(self.variables):
                if name.lower() == branch:
                    return idx
        else:
            v_wrapped = f"v({tl})"
            for idx, name in enumerate(self.variables):
                if name.lower() == v_wrapped:
                    return idx

        raise KeyError(f"Variable {target!r} not found in {self.variables}")

    def column(self, target: str) -> np.ndarray:
        return self.data[:, self.var_index(target)]


@dataclass
class LogData:
    """Parsed SPICE log measurements and ``.step`` corner metadata."""

    scalar_meas: dict[str, float] = field(default_factory=dict)
    stepped_meas: dict[str, list[float | None]] = field(default_factory=dict)
    steps: list[dict[str, float | str]] = field(default_factory=list)


_SPICE_VAR_ATTR_PREFIXES = ("grid=", "plot=", "dims=", "color=", "min=", "max=", "scale=")


def _strip_spice_var_attrs(tokens: list[str]) -> list[str]:
    end = len(tokens)
    while end > 0:
        tok_low = tokens[end - 1].lower()
        if any(tok_low.startswith(pref) for pref in _SPICE_VAR_ATTR_PREFIXES):
            end -= 1
        else:
            break
    return tokens[:end]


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
                name_tokens = _strip_spice_var_attrs(parts[3:])
                if name_tokens and parts[2].lower() in known_types and parts[1].lower() not in known_types:
                    var_names.append(" ".join(name_tokens))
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
    try:
        n_vars = int(meta.get("No. Variables", len(var_names)))
        n_pts = int(meta.get("No. Points", 0))
    except ValueError as exc:
        raise RawFormatError(f"Invalid binary raw counts in {path_str}: {exc}") from exc
    if n_vars <= 0 or n_pts <= 0 or len(var_names) != n_vars:
        raise RawFormatError(
            f"Invalid binary raw header in {path_str}: n_vars={n_vars}, parsed_vars={len(var_names)}, n_pts={n_pts}"
        )

    flag_tokens = set(flags.lower().split())
    is_complex = "complex" in flag_tokens
    is_double = "double" in flag_tokens
    is_fastaccess = "fastaccess" in flag_tokens
    cmd_low = meta.get("Command", "").lower()
    is_ltspice = (
        "ltspice" in cmd_low
        or "linear technology" in cmd_low
        or "analog devices" in cmd_low
        or enc == "utf-16-le"
        or bool(flag_tokens & {"forward", "reverse", "fastaccess", "stepped"})
    )

    if is_complex:
        expected = n_pts * n_vars * 16
        if len(data_bytes) < expected:
            raise RawFormatError(
                f"Truncated complex binary raw {path_str}: need {expected} bytes, have {len(data_bytes)}"
            )
        raw_c = np.frombuffer(data_bytes, dtype=np.complex128, count=n_pts * n_vars)
        arr = raw_c.reshape(n_vars, n_pts).T.copy() if is_fastaccess else raw_c.reshape(n_pts, n_vars).copy()
    elif is_double or not is_ltspice:
        # Standard SPICE3/ngspice real binary .raw and LTspice double .raw store all columns as float64
        expected = n_pts * n_vars * 8
        if len(data_bytes) < expected:
            raise RawFormatError(
                f"Truncated double binary raw {path_str}: need {expected} bytes, have {len(data_bytes)}"
            )
        raw_f = np.frombuffer(data_bytes, dtype=np.float64, count=n_pts * n_vars)
        arr = raw_f.reshape(n_vars, n_pts).T.copy() if is_fastaccess else raw_f.reshape(n_pts, n_vars).copy()
    else:
        # LTspice default real binary layout: col 0 is float64, cols 1..n_vars-1 are float32
        row_bytes = 8 + 4 * (n_vars - 1)
        expected = n_pts * row_bytes
        if len(data_bytes) < expected:
            raise RawFormatError(
                f"Truncated mixed-precision binary raw {path_str}: need {expected} bytes, have {len(data_bytes)}"
            )
        if is_fastaccess:
            col0 = np.frombuffer(data_bytes, dtype=np.float64, count=n_pts)
            rest = np.frombuffer(data_bytes, dtype=np.float32, count=n_pts * (n_vars - 1), offset=n_pts * 8)
            cols = [col0.copy()] + [
                rest[k * n_pts : (k + 1) * n_pts].astype(np.float64) for k in range(n_vars - 1)
            ]
            arr = np.column_stack(cols)
        else:
            dt = np.dtype([("v0", np.float64)] + [(f"v{i}", np.float32) for i in range(1, n_vars)])
            rec = np.frombuffer(data_bytes, dtype=dt, count=n_pts)
            arr = np.column_stack([rec[f"v{i}"].astype(np.float64) for i in range(n_vars)])

    # LTspice 2nd-order transient waveform compression can flip the sign bit of individual
    # time samples; transient time is strictly non-negative.
    if not is_complex and is_ltspice and var_types and var_types[0].lower() == "time":
        arr[:, 0] = np.abs(arr[:, 0])

    return RawData(
        title=meta.get("Title", ""),
        plotname=meta.get("Plotname", ""),
        flags=flags,
        variables=var_names,
        variable_types=var_types,
        data=arr,
        is_complex=is_complex,
    )


def _parse_ascii_real(token: str) -> float:
    s = token.strip()
    low = s.lower()
    if low in ("nan", "+nan", "-nan") or "#qnan" in low or "#snan" in low or "#ind" in low:
        return math.nan
    if "#inf" in low:
        return -math.inf if low.startswith("-") else math.inf
    if low in ("inf", "+inf", "infinity", "+infinity"):
        return math.inf
    if low in ("-inf", "-infinity"):
        return -math.inf
    return float(s)


def _read_ascii_raw(text: str, path_str: str) -> RawData:
    text = text.lstrip("\ufeff")
    val_marker = re.search(r"^\s*Values:\s*$", text, flags=re.MULTILINE)
    if not val_marker:
        raise RawFormatError(f"Cannot locate Values: marker in ASCII raw {path_str}")

    header_text = text[: val_marker.start()]
    values_text = text[val_marker.end() :]
    meta, var_names, var_types = _parse_header_lines(header_text)

    n_vars = len(var_names)
    if n_vars == 0:
        raise RawFormatError(f"No variables found in ASCII raw {path_str}")
    if "No. Variables" in meta:
        try:
            declared_vars = int(meta["No. Variables"])
        except ValueError as exc:
            raise RawFormatError(
                f"Invalid No. Variables header {meta['No. Variables']!r} in {path_str}"
            ) from exc
        if declared_vars != n_vars:
            raise RawFormatError(
                f"Header declares {declared_vars} variables but parsed {n_vars} in {path_str}"
            )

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
        try:
            if "," in token:
                is_complex = True
                re_s, im_s = token.split(",", 1)
                current.append(complex(_parse_ascii_real(re_s), _parse_ascii_real(im_s)))
            else:
                val = _parse_ascii_real(token)
                current.append(complex(val, 0.0) if is_complex else val)
        except ValueError as exc:
            raise RawFormatError(
                f"Invalid numeric token {token!r} in ASCII raw {path_str}"
            ) from exc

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

    # ASCII raw (UTF-16-LE/BE with or without BOM, or UTF-8 with or without BOM)
    if b"\x00V\x00a\x00l\x00u\x00e\x00s\x00:" in raw_bytes or raw_bytes.startswith(b"\xff\xfe"):
        text = raw_bytes.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    elif raw_bytes.startswith(b"\xfe\xff"):
        text = raw_bytes.decode("utf-16-be", errors="replace").lstrip("\ufeff")
    else:
        text = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
    return _read_ascii_raw(text, str(p))


def split_stepped_blocks(raw: RawData) -> list[np.ndarray]:
    """Split a stepped SPICE ``.raw`` matrix into per-step 2D numpy blocks."""
    arr = raw.data
    if len(arr) <= 1:
        return [arr]
    x = np.abs(arr[:, 0]) if raw.is_complex else arr[:, 0].real
    diffs = np.diff(x)
    # Detect sweep direction from first non-zero step; split when sweep resets backward
    nz = np.flatnonzero(diffs != 0.0)
    ascending = bool(diffs[nz[0]] > 0.0) if len(nz) > 0 else True
    splits = np.where(diffs < 0)[0] + 1 if ascending else np.where(diffs > 0)[0] + 1
    bounds = [0, *[int(i) for i in splits], len(x)]
    return [arr[bounds[i] : bounds[i + 1]] for i in range(len(bounds) - 1)]


_LOG_NON_MEAS_KEYS = frozenset(
    {
        "tnom",
        "temp",
        "solver",
        "method",
        "gmin",
        "abstol",
        "reltol",
        "vntol",
        "trtol",
        "chgtol",
        "pivtol",
        "pivrel",
        "numdgt",
        "itl1",
        "itl2",
        "itl4",
        "defad",
        "defas",
        "defl",
        "defw",
    }
)

_LOG_COLON_NON_MEAS_KEYS = frozenset(
    {
        "circuit",
        "warning",
        "error",
        "fatal",
        "note",
        "info",
        "title",
        "date",
        "option",
        "options",
    }
)


def parse_ltspice_log(log_text: str) -> LogData:
    """Parse scalar ``.meas``, stepped ``.meas`` tables, and ``.step`` lines from LTspice/ngspice logs."""
    log_text = log_text.lstrip("\ufeff")
    scalar_meas: dict[str, float] = {}
    stepped_meas: dict[str, list[float | None]] = {}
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

    # Parse stepped measurement tables while preserving 1-based step index alignment
    # even when individual steps fail (e.g. "2\tFAIL'ed").
    table_pat = re.compile(r"Measurement:\s+([a-zA-Z0-9_]+)\s*\r?\n(.*?)(?:\r?\n\s*\r?\n|\Z)", re.DOTALL)
    for m in table_pat.finditer(log_text):
        mname = m.group(1)
        step_map: dict[int, float | None] = {}
        for row_line in m.group(2).splitlines():
            sm = re.match(r"^\s*(\d+)\s+(.+?)\s*$", row_line)
            if not sm:
                continue
            step_idx = int(sm.group(1))
            rest = sm.group(2)
            vm = re.match(r"^\(?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", rest)
            step_map[step_idx] = float(vm.group(1)) if vm else None
        if step_map:
            max_step = max(max(step_map.keys()), len(steps))
            stepped_meas[mname] = [step_map.get(i) for i in range(1, max_step + 1)]

    # Parse single-run measurement lines
    for line in log_text.splitlines():
        # LTspice WHEN condition: "bw_3db: mag(V(out))=0.7071 AT 1591.55" (uppercase AT!)
        # Must be checked BEFORE the generic "= <num>" rule so we capture 1591.55, not 0.7071.
        m_when = re.match(
            r"^\s*([a-zA-Z0-9_]+):\s+.*?=\s*\S+.*?\s+AT\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
            line,
        )
        if m_when:
            if m_when.group(1).lower() not in _LOG_COLON_NON_MEAS_KEYS:
                scalar_meas[m_when.group(1)] = float(m_when.group(2))
            continue

        # LTspice AC complex dB/phase format: "gain_1k: V(out) =(-1.445dB,-32.1deg) at 1000"
        m_db = re.match(
            r"^\s*([a-zA-Z0-9_]+):\s+.*?=\s*\(([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)dB,",
            line,
        )
        if m_db:
            if m_db.group(1).lower() not in _LOG_COLON_NON_MEAS_KEYS:
                scalar_meas[m_db.group(1) + "_dB"] = float(m_db.group(2))
            continue

        # LTspice standard scalar measurement: "zt_1k: mag(v(n_out))=1.002e+09 at 1000"
        m_eq = re.match(
            r"^\s*([a-zA-Z0-9_]+):\s+.*?=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b",
            line,
        )
        if m_eq:
            if m_eq.group(1).lower() not in _LOG_COLON_NON_MEAS_KEYS:
                scalar_meas[m_eq.group(1)] = float(m_eq.group(2))
            continue

        # LTspice fallback AT form without '=': "t_cross: ... AT 1.23e-6"
        m_at = re.match(
            r"^\s*([a-zA-Z0-9_]+):.*?\s+AT\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
            line,
        )
        if m_at:
            if m_at.group(1).lower() not in _LOG_COLON_NON_MEAS_KEYS:
                scalar_meas[m_at.group(1)] = float(m_at.group(2))
            continue

        # ngspice .meas format: "bw_3db              =  1.591549e+03 [from=... to=... / targ=... / at=...]"
        m_ng = re.match(
            r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s+(?:targ|trig|from|to|at|when)\b.*)?\s*$",
            line,
            flags=re.IGNORECASE,
        )
        if m_ng:
            key = m_ng.group(1)
            if key.lower() not in _LOG_NON_MEAS_KEYS:
                scalar_meas[key] = float(m_ng.group(2))

    return LogData(scalar_meas=scalar_meas, stepped_meas=stepped_meas, steps=steps)
