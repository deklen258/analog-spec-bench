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
Circuit: * RC Filter Fc = 1591.5 Hz
Warning: temp = 27.0
Error: dummy = 0
.step ccab=1e-12 vrail=8.5
.step ccab=3e-10 vrail=14.5
.step ccab=1e-9 vrail=14.5

zt_1k: mag(v(n_out))=1.002e+09 at 1000
bw_3db: mag(v(n_out))=zt_1k*0.7071 AT 47320
bw_const: mag(v(out))=0.7071068 AT 1591.55026852
gain_db: v(out)=(12.34dB,-45.0deg) at 1000
ng_bw               =  1.591549e+03
temp = 27
tnom = 27

Measurement: in_1k
  step\ti(inoise)
     1\t5.12e-15\t1000
     2\tFAIL'ed
     3\t6.34e-15\t1000

Total elapsed time: 0.25 seconds.
"""
        parsed = parse_ltspice_log(log_txt)
        self.assertEqual(len(parsed.steps), 3)
        self.assertAlmostEqual(parsed.steps[0]["vrail"], 8.5)
        self.assertAlmostEqual(parsed.scalar_meas["zt_1k"], 1.002e9)
        self.assertAlmostEqual(parsed.scalar_meas["bw_3db"], 47320.0)
        self.assertAlmostEqual(parsed.scalar_meas["bw_const"], 1591.55026852)
        self.assertAlmostEqual(parsed.scalar_meas["gain_db_dB"], 12.34)
        self.assertAlmostEqual(parsed.scalar_meas["ng_bw"], 1591.549)
        self.assertNotIn("Circuit", parsed.scalar_meas)
        self.assertNotIn("Warning", parsed.scalar_meas)
        self.assertNotIn("Error", parsed.scalar_meas)
        self.assertNotIn("temp", parsed.scalar_meas)
        self.assertNotIn("tnom", parsed.scalar_meas)
        # Step 2 failed -> preserved as None without shifting step 3 into step 2!
        self.assertEqual(parsed.stepped_meas["in_1k"], [5.12e-15, None, 6.34e-15])

        # UTF-8 BOM and "Options: ..." header must not break or pollute log parsing
        bom_parsed = parse_ltspice_log("\ufeffbw_3db = 1591.55\nOptions: plotwinsize=0 cshunt=1e-15\n")
        self.assertAlmostEqual(bom_parsed.scalar_meas["bw_3db"], 1591.55)
        self.assertNotIn("Options", bom_parsed.scalar_meas)

    def test_ngspice_binary_real_all_float64_and_portable_var_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ngspice_tran.raw"
            arr = np.array([[0.0, 0.0, -1e-3], [1e-6, 2.5, -2.5e-3], [2e-6, 5.0, -5e-3]], dtype=np.float64)
            hdr = (
                "Title: * ngspice tran\n"
                "Date: Thu Dec 25 2026\n"
                "Plotname: Transient Analysis\n"
                "Flags: real\n"
                "No. Variables: 3\n"
                "No. Points: 3\n"
                "Variables:\n"
                "\t0\ttime\ttime\n"
                "\t1\tout\tvoltage\tgrid=3\n"
                "\t2\tvin#branch\tcurrent\n"
                "Binary:\n"
            ).encode("latin1")
            p.write_bytes(hdr + arr.tobytes())
            raw = read_raw_file(p)
            self.assertEqual(raw.variables, ["time", "out", "vin#branch"])
            self.assertTrue(np.allclose(raw.data, arr, rtol=1e-12, atol=1e-15))
            # Portable V(out) -> out and I(Vin) -> vin#branch lookup
            self.assertTrue(np.allclose(raw.column("V(out)"), arr[:, 1]))
            self.assertTrue(np.allclose(raw.column("I(Vin)"), arr[:, 2]))

    def test_ltspice_compressed_negative_signbit_timestamps_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "compressed_tran.raw"
            # Simulate LTspice 2nd-order compression flipping sign bit on point 1
            arr = np.array([[0.0, 0.0], [-1e-6, 2.5], [2e-6, 5.0]], dtype=np.float64)
            _write_ltspice_binary_raw(
                p,
                flags="real forward",
                variables=[("time", "time"), ("V(out)", "voltage")],
                data=arr,
                encoding="utf-16-le",
            )
            raw = read_raw_file(p)
            self.assertTrue(np.all(raw.data[:, 0] >= 0.0))
            self.assertAlmostEqual(raw.data[1, 0], 1e-6)
            self.assertEqual(len(split_stepped_blocks(raw)), 1)

    def test_multisim_ac_grid_attr_stripped_in_ascii_raw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ms_ac.raw"
            p.write_text(
                "Title: * Multisim AC\nFlags: complex\nNo. Variables: 2\nNo. Points: 1\n"
                "Variables:\n\t0\tn1\tfrequency\tfrequency grid=3\n\t1\tn2\tvoltage\tV(out)\n"
                "Values:\n 0\t100.0,0.0\n\t0.5,-0.5\n",
                encoding="utf-8",
            )
            raw = read_raw_file(p)
            self.assertEqual(raw.variables, ["frequency", "V(out)"])

    def test_ascii_raw_msvc_non_finite_utf8_bom_and_bad_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_msvc = Path(td) / "msvc.raw"
            p_msvc.write_bytes(
                b"\xef\xbb\xbfTitle: BOM MSVC\nFlags: real\nNo. Variables: 2\nNo. Points: 2\n"
                b"Variables:\n\t0\ttime\ttime\n\t1\tv(out)\tvoltage\n"
                b"Values:\n 0\t0.0\n\t1.#QNAN00e+000\n 1\t1.0\n\t-1.#INF00e+000\n"
            )
            raw = read_raw_file(p_msvc)
            self.assertEqual(raw.title, "BOM MSVC")
            self.assertTrue(np.isnan(raw.data[0, 1]))
            self.assertTrue(np.isneginf(raw.data[1, 1]))

            p_bad = Path(td) / "bad_num.raw"
            p_bad.write_text(
                "Title: Bad\nFlags: real\nNo. Variables: 2\nNo. Points: 1\n"
                "Variables:\n\t0\ttime\ttime\n\t1\tv(out)\tvoltage\nValues:\n 0\t0.0\n\tnot_a_number\n",
                encoding="utf-8",
            )
            with self.assertRaises(RawFormatError):
                read_raw_file(p_bad)

            p_mismatch = Path(td) / "var_mismatch.raw"
            p_mismatch.write_text(
                "Title: Mismatch\nFlags: real\nNo. Variables: 3\nNo. Points: 1\n"
                "Variables:\n\t0\ttime\ttime\n\t1\tv(out)\tvoltage\nValues:\n 0\t0.0\n\t1.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(RawFormatError):
                read_raw_file(p_mismatch)


if __name__ == "__main__":
    unittest.main()
