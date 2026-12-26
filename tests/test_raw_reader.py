"""Unit tests for universal LTspice binary + SPICE3 ASCII .raw and .log parsing."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analog_spec_bench.raw_reader import (
    RawFormatError,
    parse_ltspice_log,
    read_raw_file,
    split_stepped_blocks,
)


def _write_ltspice_binary_raw(
    path: Path,
    *,
    flags: str,
    variables: list[tuple[str, str]],
    data: np.ndarray,
    encoding: str = "utf-16-le",
) -> None:
    n_pts, n_vars = data.shape
    header_lines = [
        "Title: * Synthetic Test",
        "Date: Mon Jan 01 00:00:00 2026",
        "Plotname: Test Plot",
        f"Flags: {flags}",
        f"No. Variables: {n_vars}",
        f"No. Points: {n_pts}",
        "Variables:",
    ]
    for i, (vname, vtype) in enumerate(variables):
        header_lines.append(f"\t{i}\t{vname}\t{vtype}")
    header_lines.append("Binary:")
    header_bytes = ("\n".join(header_lines) + "\n").encode(encoding)

    is_complex = "complex" in flags.lower()
    is_double = "double" in flags.lower()
    if is_complex:
        payload = np.asarray(data, dtype=np.complex128).tobytes()
    elif is_double:
        payload = np.asarray(data, dtype=np.float64).tobytes()
    else:
        # Mixed LTspice layout: col 0 float64, cols 1..N-1 float32
        chunks = []
        for r in range(n_pts):
            chunks.append(struct.pack("<d", float(data[r, 0])))
            for c in range(1, n_vars):
                chunks.append(struct.pack("<f", float(data[r, c])))
        payload = b"".join(chunks)

    path.write_bytes(header_bytes + payload)


class TestRawReader(unittest.TestCase):
    def test_ltspice_binary_complex_utf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ac.raw"
            arr = np.array(
                [
                    [10.0 + 0j, 1.0 + 0j, 0.99 - 0.01j],
                    [1000.0 + 0j, 1.0 + 0j, 0.5 - 0.5j],
                ],
                dtype=np.complex128,
            )
            _write_ltspice_binary_raw(
                p,
                flags="complex forward log",
                variables=[("frequency", "frequency"), ("V(in)", "voltage"), ("V(out)", "voltage")],
                data=arr,
                encoding="utf-16-le",
            )
            raw = read_raw_file(p)
            self.assertTrue(raw.is_complex)
            self.assertEqual(raw.data.shape, (2, 3))
            self.assertAlmostEqual(raw.column("v(out)")[1], 0.5 - 0.5j)

    def test_ltspice_binary_mixed_precision_and_stepped_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stepped_tran.raw"
            # Two stepped transient sweeps concatenated (time resets from 2e-6 back to 0)
            s1 = np.array([[0.0, 0.0], [1e-6, 2.5], [2e-6, 5.0]], dtype=np.float64)
            s2 = np.array([[0.0, 0.0], [1e-6, 1.5], [2e-6, 4.8]], dtype=np.float64)
            _write_ltspice_binary_raw(
                p,
                flags="real forward stepped",
                variables=[("time", "time"), ("V(out)", "voltage")],
                data=np.vstack([s1, s2]),
                encoding="utf-16-le",
            )
            raw = read_raw_file(p)
            self.assertFalse(raw.is_complex)
            blocks = split_stepped_blocks(raw)
            self.assertEqual(len(blocks), 2)
            self.assertAlmostEqual(blocks[0][-1, 1], 5.0, places=5)
            self.assertAlmostEqual(blocks[1][-1, 1], 4.8, places=5)

    def test_ltspice_binary_double_latin1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dc.raw"
            arr = np.array([[-2.0, -1.0], [0.0, 0.0], [2.0, 1.0]], dtype=np.float64)
            _write_ltspice_binary_raw(
                p,
                flags="real double",
                variables=[("vin", "voltage"), ("V(out)", "voltage")],
                data=arr,
                encoding="latin1",
            )
            raw = read_raw_file(p)
            self.assertEqual(raw.data.shape, (3, 2))
            self.assertAlmostEqual(raw.column("V(out)")[0], -1.0)
            # Negative DC sweep must stay as a single block!
            self.assertEqual(len(split_stepped_blocks(raw)), 1)

    def test_ascii_spice3_and_multisim_4col_complex(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ascii_ac.raw"
            p.write_text(
                """Title: * ASCII Complex
Flags: complex
No. Variables: 2
No. Points: 2
Variables:
	0	n1	frequency	frequency
	1	n2	voltage	V(out node)
Values:
 0	1.0e+02,0.0e+00
	8.0e-01,-6.0e-01
 1	1.0e+03,0.0e+00
	5.0e-01,-5.0e-01
""",
                encoding="utf-8",
            )
            raw = read_raw_file(p)
            self.assertTrue(raw.is_complex)
            self.assertEqual(raw.variables, ["frequency", "V(out node)"])
            self.assertAlmostEqual(abs(raw.column("v(out node)")[0]), 1.0, places=9)

    def test_truncated_binary_raises_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "corrupt.raw"
            header = (
                "Title: Bad\nFlags: real double\nNo. Variables: 2\nNo. Points: 10\n"
                "Variables:\n\t0\tt\ttime\n\t1\tv\tvoltage\nBinary:\n"
            ).encode("latin1")
            p.write_bytes(header + b"\x00" * 16)
            with self.assertRaises(RawFormatError):
                read_raw_file(p)

    def test_parse_ltspice_log_scalar_and_stepped_meas(self) -> None:
        log_txt = """
.step ccab=1e-12 vrail=8.5
.step ccab=3e-10 vrail=14.5

zt_1k: mag(v(n_out))=1.002e+09 at 1000
bw_3db: mag(v(n_out))=zt_1k*0.7071 AT 47320
gain_db: v(out)=(12.34dB,-45.0deg) at 1000

Measurement: in_1k
  step\ti(inoise)
     1\t5.12e-15\t1000
     2\t6.34e-15\t1000

Total elapsed time: 0.25 seconds.
"""
        parsed = parse_ltspice_log(log_txt)
        self.assertEqual(len(parsed.steps), 2)
        self.assertAlmostEqual(parsed.steps[0]["vrail"], 8.5)
        self.assertAlmostEqual(parsed.scalar_meas["zt_1k"], 1.002e9)
        self.assertAlmostEqual(parsed.scalar_meas["bw_3db"], 47320.0)
        self.assertAlmostEqual(parsed.scalar_meas["gain_db_dB"], 12.34)
        self.assertEqual(parsed.stepped_meas["in_1k"], [5.12e-15, 6.34e-15])


if __name__ == "__main__":
    unittest.main()
