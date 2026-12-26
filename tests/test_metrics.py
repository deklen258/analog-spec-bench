"""Closed-form analytical verification tests for all 6 metric extractors."""

from __future__ import annotations

import math
import unittest

import numpy as np

from analog_spec_bench.metrics import (
    compute_tian_loop_gain,
    extract_ac_metrics,
    extract_dc_linearity_metrics,
    extract_noise_metrics,
    extract_stability_metrics,
    extract_step_metrics,
    format_freq_token,
    run_monte_carlo,
)


class TestMetrics(unittest.TestCase):
    def test_ac_first_order_lowpass_and_bandpass(self) -> None:
        f = np.logspace(0, 6, 1201)
        fc = 1591.5494309
        h = 1.0 / (1.0 + 1j * (f / fc))
        m = extract_ac_metrics(f, h, ref_freq_hz=10.0, band_min_hz=1.0, band_max_hz=100.0, dropoff_db=-3.0103)
        self.assertAlmostEqual(m["gain_ref"], 1.0, places=3)
        self.assertAlmostEqual(m["bw_3db_hz"], fc, delta=2.0)
        self.assertIsNone(m["low_cutoff_hz"])
        self.assertLess(m["flatness_pp_db"], 0.03)

        # Bandpass (high-pass 100 Hz * low-pass 10 kHz), referenced at geometric center 1000 Hz
        # Exact |H(1000)| = 10 / 10.1, so -3.0103 dB points satisfy:
        # (f/100)^2 / ((1 + (f/100)^2)*(1 + (f/10000)^2)) = (10/10.1)^2 / 2
        # -> exact roots f_lo = 98.058 Hz, f_hi = 10198.039 Hz
        h_bp = (1j * f / 100.0) / (1.0 + 1j * f / 100.0) / (1.0 + 1j * f / 10000.0)
        m_bp = extract_ac_metrics(f, h_bp, ref_freq_hz=1000.0, dropoff_db=-3.0103)
        self.assertAlmostEqual(m_bp["low_cutoff_hz"], 98.058, delta=0.5)
        self.assertAlmostEqual(m_bp["bw_3db_hz"], 10198.039, delta=5.0)

        # Phase wrap-around across +/-180 deg must interpolate near +/-180, NOT near 0 deg
        f_wrap = np.array([10.0, 900.0, 1100.0, 10000.0])
        h_wrap = np.exp(1j * np.radians([178.0, 179.0, -179.0, -178.0]))
        m_wrap = extract_ac_metrics(f_wrap, h_wrap, ref_freq_hz=1000.0)
        self.assertGreater(abs(m_wrap["phase_at_ref_deg"]), 179.0)

    def test_noise_rms_nep_and_rin(self) -> None:
        self.assertEqual(format_freq_token(10.0), "10Hz")
        self.assertEqual(format_freq_token(1000.0), "1kHz")
        self.assertEqual(format_freq_token(2.5e6), "2.5MHz")

        # Constant white current noise density i_n = 5 fA/rtHz over 10 Hz..10 kHz
        f = np.logspace(1, 4, 500)
        i_white = np.full_like(f, 5.0e-15)
        v_out = i_white * 1.0e9
        m = extract_noise_metrics(
            f,
            i_white,
            v_out,
            spot_freqs_hz=[10.0, 1000.0, 10000.0],
            band_min_hz=10.0,
            band_max_hz=10000.0,
            responsivity_a_per_w=0.72,
            photocurrent_a=1.0e-3,
            ref_freq_hz=1000.0,
        )
        expected_rms = 5.0e-15 * math.sqrt(10000.0 - 10.0)
        self.assertAlmostEqual(m["inoise_rms_band"], expected_rms, places=18)
        self.assertAlmostEqual(m["inoise_avg_band"], 5.0e-15, places=18)
        self.assertAlmostEqual(m["nep_at_1kHz"], 5.0e-15 / 0.72, places=18)
        expected_shot = math.sqrt(2.0 * 1.602176634e-19 * 1.0e-3)
        self.assertAlmostEqual(m["i_shot_a_per_rthz"], expected_shot, places=16)
        self.assertGreater(m["shot_to_dark_margin_db"], 60.0)

    def test_tian_loop_gain_exact_stable_and_unstable(self) -> None:
        f = np.logspace(1, 8, 2000)
        s = 2j * np.pi * f
        # Exact loaded 2-pole loop with finite Ro = 50 Ohm, Z_L = 500 Ohm, beta = 1
        ro = 50.0
        zl = 500.0
        a_ol = 1e4 / ((1.0 + s / (2 * np.pi * 1e3)) * (1.0 + s / (2 * np.pi * 1e7)))
        # Solve exact nodal responses for V_inj=1 (step 1) and I_inj=1 (step 2)
        m_den = 1.0 + a_ol + ro / zl
        vy1 = -1.0 / m_den
        i1 = -1.0 / (m_den * zl)
        vy2 = ro / m_den
        i2 = -(1.0 + a_ol) / m_den

        t_tian = compute_tian_loop_gain(vy1, i1, vy2, i2)
        t_exact = a_ol / (1.0 + ro / zl)
        self.assertTrue(np.allclose(t_tian, t_exact, rtol=1e-9, atol=1e-12))

        st = extract_stability_metrics(f, t_tian)
        # Unity gain around 9.09 MHz with second pole at 10 MHz -> PM ~ 47.7 deg
        self.assertGreater(st["phase_margin_deg"], 40.0)
        self.assertLess(st["phase_margin_deg"], 55.0)
        self.assertGreater(st["crossover_hz"], 6e6)

        # Unstable 3-pole loop must report NEGATIVE phase margin (not wrapped +340 deg!)
        t_unstable = 100.0 / ((1.0 + s / (2 * np.pi * 1e4)) ** 3)
        st_bad = extract_stability_metrics(f, t_unstable)
        self.assertLess(st_bad["phase_margin_deg"], 0.0)
        self.assertLess(st_bad["gain_margin_db"], 0.0)

        # Unstable 3-pole loop whose sweep starts already past -180 deg must STILL report negative PM!
        f_hi = np.logspace(5, 8, 1000)
        s_hi = 2j * np.pi * f_hi
        t_hi = 1e4 / ((1.0 + s_hi / (2 * np.pi * 10e3)) * (1.0 + s_hi / (2 * np.pi * 20e3)) * (1.0 + s_hi / (2 * np.pi * 50e3)))
        st_hi = extract_stability_metrics(f_hi, t_hi)
        self.assertLess(st_hi["phase_margin_deg"], -50.0)

    def test_transient_step_rising_falling_and_zero(self) -> None:
        # Underdamped 2nd-order step: zeta = 0.5, wn = 2*pi*100kHz -> OS = exp(-pi*0.5/sqrt(0.75)) = 16.303%
        t = np.linspace(0.0, 40e-6, 4001)
        t0 = 5e-6
        zeta = 0.5
        wn = 2.0 * math.pi * 100e3
        wd = wn * math.sqrt(1.0 - zeta**2)
        dt = np.maximum(t - t0, 0.0)
        resp = np.where(
            t < t0,
            0.0,
            1.0 - np.exp(-zeta * wn * dt) * (np.cos(wd * dt) + (zeta / math.sqrt(1.0 - zeta**2)) * np.sin(wd * dt)),
        )
        m_rise = extract_step_metrics(t, 5.0 * resp, step_start_s=t0, settle_eval_s=39e-6, settling_band_pct=1.0)
        expected_os = math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta**2)) * 100.0
        self.assertAlmostEqual(m_rise["v_final"], 5.0, places=3)
        self.assertAlmostEqual(m_rise["overshoot_pct"], expected_os, delta=0.15)
        self.assertIsNotNone(m_rise["rise_time_10_90_s"])
        self.assertIsNotNone(m_rise["settling_time_s"])

        # Falling step (inverting TIA output: 0 V -> -5 V)
        m_fall = extract_step_metrics(t, -5.0 * resp, step_start_s=t0, settle_eval_s=39e-6, settling_band_pct=1.0)
        self.assertAlmostEqual(m_fall["v_final"], -5.0, places=3)
        self.assertAlmostEqual(m_fall["overshoot_pct"], expected_os, delta=0.15)

        # Zero-amplitude flat trace must not divide by zero
        m_zero = extract_step_metrics(t, np.zeros_like(t), step_start_s=t0, settle_eval_s=39e-6)
        self.assertEqual(m_zero["overshoot_pct"], 0.0)
        self.assertIsNone(m_zero["rise_time_10_90_s"])

    def test_dc_linearity_ceiling_and_current_limit(self) -> None:
        x = np.linspace(0.0, 2.0e-3, 201)
        # Slope = 5000 V/A + tiny realistic 5 nV offset residual, hard clamp at 7.5 V (at x = 1.5 mA)
        y = np.minimum(5000.0 * x + 5e-9, 7.5)
        y[0] = 0.0
        i_out = y / 100.0  # reaches 36 mA at y = 3.6 V (x = 0.72 mA)
        m = extract_dc_linearity_metrics(
            x,
            y,
            max_rel_error_pct=0.5,
            linear_fit_frac=0.2,
            current=i_out,
            current_limit_a=0.036,
        )
        self.assertAlmostEqual(m["slope"], 5000.0, places=3)
        self.assertAlmostEqual(m["linear_ceiling_x"], 1.5e-3, delta=2e-5)
        self.assertAlmostEqual(m["x_at_current_limit"], 0.72e-3, delta=1.5e-5)
        # Must reflect true linear region error (<= 0.5%), NOT blown up by x=0 residual!
        self.assertLessEqual(m["max_rel_error_pct_in_linear_region"], 0.5)

    def test_monte_carlo_reproducibility_and_yield(self) -> None:
        dists = {
            "R": {"dist": "uniform", "nominal": 1000.0, "tol_pct": 1.0},
            "C": {"dist": "normal", "mean": 100e-9, "tol_pct": 5.0, "min": 80e-9},
        }
        r1 = run_monte_carlo(
            "rc_lowpass",
            dists,
            trials=500,
            seed=1234,
            trial_specs=[{"metric": "bw_3db_hz", "min": 1450.0, "max": 1750.0}],
        )
        r2 = run_monte_carlo(
            "rc_lowpass",
            dists,
            trials=500,
            seed=1234,
            trial_specs=[{"metric": "bw_3db_hz", "min": 1450.0, "max": 1750.0}],
        )
        self.assertEqual(r1, r2)
        self.assertGreater(r1["yield_combined_pct"], 98.0)

    def test_edge_cases_non_positive_freq_and_shape_mismatches(self) -> None:
        with self.assertRaises(ValueError):
            extract_ac_metrics(np.array([-1.0, 0.0]), np.array([1.0 + 0j, 1.0 + 0j]))
        with self.assertRaises(ValueError):
            extract_stability_metrics(np.array([0.0, 0.0]), np.array([10.0 + 0j, 5.0 + 0j]))
        with self.assertRaises(ValueError):
            extract_noise_metrics(np.array([10.0, 100.0]), np.array([1e-15, 1e-15]), onoise=np.array([1e-9]))
        with self.assertRaises(ValueError):
            extract_dc_linearity_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), current=np.array([0.0, 1.0]))
        # Noise sweep starting at f=0 Hz must not raise math domain error on log10(0)
        m_zero_f = extract_noise_metrics(
            np.array([0.0, 10.0, 1000.0]),
            np.array([5e-15, 5e-15, 5e-15]),
            spot_freqs_hz=[0.0, 100.0],
            ref_freq_hz=0.0,
        )
        self.assertAlmostEqual(m_zero_f["inoise_ref"], 5e-15)
        self.assertIn("inoise_at_100Hz", m_zero_f)

        # Off-grid ref_freq_hz whose cutoff falls before the next grid point must still resolve
        f_coarse = np.array([10.0, 500.0, 2000.0, 10000.0])
        h_coarse = 1.0 / (1.0 + 1j * (f_coarse / 1000.0))
        m_offgrid = extract_ac_metrics(f_coarse, h_coarse, ref_freq_hz=800.0, dropoff_db=-3.0103)
        self.assertIsNotNone(m_offgrid["bw_3db_hz"])
        self.assertGreater(m_offgrid["bw_3db_hz"], 800.0)
        self.assertLess(m_offgrid["bw_3db_hz"], 2000.0)

        # Tian mismatched lengths, negative settling_band_pct, and bad MC distributions reject cleanly
        with self.assertRaises(ValueError):
            compute_tian_loop_gain(np.ones(3), np.ones(3), np.ones(2), np.ones(2))
        with self.assertRaises(ValueError):
            extract_step_metrics(np.array([0.0, 1e-6, 2e-6]), np.array([0.0, 2.5, 5.0]), settling_band_pct=-1.0)
        with self.assertRaises(ValueError):
            run_monte_carlo("rc_lowpass", {"R": {"dist": "uniform", "low": 2000.0, "high": 1000.0}}, trials=5)
        with self.assertRaises(ValueError):
            run_monte_carlo("rc_lowpass", {"R": {"dist": "normal", "mean": 1000.0, "std": -1.0}}, trials=5)


if __name__ == "__main__":
    unittest.main()
