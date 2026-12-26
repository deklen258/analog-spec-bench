# Declarative Bench Specification Schema (`bench.yaml` / `.json` / `.toml`)

`analog-spec-bench` accepts YAML (`.yaml` / `.yml`), JSON (`.json`), or TOML (`.toml`) bench files. All relative file paths (`netlist`, `raw_file`, `log_file`) are resolved relative to the directory containing the bench file.

---

## Top-Level Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | `string` | Yes | Human-readable suite name used in reports and JUnit XML |
| `version` | `string` | No (`"1.0"`) | Design/suite revision label |
| `backend` | `"ltspice" \| "ngspice" \| "multisim" \| "prerecorded"` | No (`"ltspice"`) | Default simulation backend (can be overridden via `--backend`) |
| `settings` | `mapping` | No | Global defaults: `timeout` (seconds), `ltspice_exe`, `ngspice_exe`, `multisim_mcp_cmd`, `multisim_workdir`, `responsivity_a_per_w` |
| `cases` | `list[Case]` | Yes | Non-empty list of verification cases |

---

## Case Object

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | `string` | Yes | Unique identifier for the case |
| `analysis` | `string` | Yes | One of: `ac`, `noise`, `tian_loop_gain`, `transient_step`, `dc_linearity`, `meas_log`, `monte_carlo` |
| `description` | `string` | No | Free-form engineering summary |
| `netlist` | `string` | Conditional | Relative or absolute `.cir` path (required for `ltspice`/`ngspice`/`multisim` unless `analysis: monte_carlo`) |
| `raw_file` / `log_file` | `string` | Conditional | Used with `backend: prerecorded` (auto-inferred from `netlist` stem if omitted) |
| `signal` | `string` | Conditional | Target SPICE waveform variable (e.g. `V(out)`), case-insensitive |
| `step_labels` | `list[string]` | No | Human-readable names for `.step` corners (falls back to `.log` `.step` params or `step_0`, `step_1`, ...) |
| `params` | `mapping` | No | Analysis-specific extraction parameters (for `backend: multisim`, optional `analysis_cmd` overrides the `.cir` analysis directive) |
| `specs` | `list[SpecRule]` | No | Specification assertions evaluated against extracted metrics |

---

## SpecRule Object

Each spec rule must provide at least one of `min`, `max`, or `target` (with `abs_tol` or `rel_tol_pct`).

| Field | Type | Description |
|---|---|---|
| `metric` | `string` | Name of extracted metric key |
| `label` | `string` | Display label in reports (defaults to `metric`) |
| `min` / `max` | `number` | Inclusive lower / upper limits |
| `target` | `number` | Nominal target value (requires `abs_tol` or `rel_tol_pct`) |
| `abs_tol` | `number` | Symmetric absolute tolerance around `target` |
| `rel_tol_pct` | `number` | Symmetric relative tolerance (%) around `target` |
| `unit` | `string` | Unit label for reports (e.g. `Hz`, `dB`, `deg`, `%`, `W/rtHz`) |
| `step` | `string` | For stepped runs: `"*"` (or omitted) checks all corners; otherwise checks one named corner |
| `severity` | `"error" \| "warn"` | `"error"` fails CI exit code; `"warn"` logs warning without failing CI |

---

## Analysis Types & Extracted Metric Catalog

### 1. `ac`
- **Params**: `ref_freq_hz` (default `1000.0`), `band_min_hz`, `band_max_hz`, `dropoff_db` (default `-3.0`), `input_signal` (optional denominator for $H(f) = V_{\text{out}}/V_{\text{in}}$).
- **Metrics**: `gain_ref`, `gain_ref_db`, `flatness_pp_db`, `peaking_db`, `bw_3db_hz`, `bw_3db_khz`, `low_cutoff_hz`, `phase_at_ref_deg`.

### 2. `noise`
- **Params**: `inoise_signal` (auto-detects `i(inoise)` / `v(inoise)`), `onoise_signal` (auto-detects `v(onoise)`), `band_min_hz`, `band_max_hz`, `spot_freqs_hz` (list of Hz), `ref_freq_hz` (default `1000.0`), `responsivity_a_per_w`, `photocurrent_a`.
- **Metrics**: `inoise_rms_band`, `inoise_avg_band`, `inoise_band_max`, `inoise_band_min`, `inoise_ref`, `onoise_rms_band`, `onoise_avg_band`, `onoise_ref`, `inoise_at_<freq>` / `onoise_at_<freq>` / `nep_at_<freq>` (e.g. `10Hz`, `1kHz`, `20kHz`), `nep_ref`, `nep_band_max`, `nep_avg_band`, `i_shot_a_per_rthz`, `shot_to_dark_margin_db`, `shot_only_rin`, `total_rin_ref`, `total_rin_band_avg`.

### 3. `tian_loop_gain`
- **Params**: `voltage_signal` (default `V(n_s1)`), `current_signal` (default `I(V_inj)`). Expects 2 stepped AC sweeps per corner (Step 1: `V_inj=1, I_inj=0`; Step 2: `V_inj=0, I_inj=1`).
- **Metrics**: `dc_loop_gain_db`, `crossover_hz`, `crossover_mhz`, `phase_margin_deg`, `gain_margin_db`, `phase_180_hz`.

### 4. `transient_step`
- **Params**: `step_start_s`, `settle_eval_s`, `settling_band_pct` (default `1.0`). Handles both rising and falling steps.
- **Metrics**: `v_initial`, `v_final`, `v_peak`, `step_amplitude`, `overshoot_pct`, `undershoot_pct`, `rise_time_10_90_s`, `settling_time_s`.

### 5. `dc_linearity`
- **Params**: `max_rel_error_pct` (default `0.5`), `linear_fit_frac` (default `0.10`), `min_x_for_check`, `current_signal`, `current_limit_a`.
- **Metrics**: `slope`, `abs_slope`, `offset`, `linear_ceiling_x`, `linear_ceiling_y`, `max_abs_y`, `max_rel_error_pct_in_linear_region`, `max_abs_current_a`, `x_at_current_limit`, `y_at_current_limit`.

### 6. `meas_log`
- Parses all SPICE `.meas` scalar values and stepped measurement tables from the `.log` file directly.

### 7. `monte_carlo`
- **Params**: `model` (`"rc_lowpass"`, `"tia_single_stage"`, or `"my_module:my_fn"`), `trials`, `seed`, `distributions` (`uniform`, `normal`, `const`), `trial_specs` (list of `{metric, min, max}`).
- **Metrics**: `<metric>_min`, `<metric>_mean`, `<metric>_std`, `<metric>_p05`, `<metric>_p95`, `<metric>_max`, `yield_<metric>_pct`, `yield_combined_pct`.
