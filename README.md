# analog-spec-bench

**Declarative Analog Circuit & TIA SPICE Automated Regression Verification Framework**

**面向模拟电路与低噪声光电探测器 TIA 的声明式 SPICE 自动化回归验证与 CI 报告框架**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Backends](https://img.shields.io/badge/SPICE-LTspice%20%7C%20ngspice%20%7C%20Multisim%20MCP%20%7C%20Offline%20.raw-orange.svg)](#supported-backends--支持的仿真后端)
[![CI Reports](https://img.shields.io/badge/Reports-JSON%20%7C%20Markdown%20%7C%20JUnit%20XML%20%7C%20PNG-green.svg)](#cli-usage--命令行用法)

Analog hardware engineers often maintain sprawling, brittle one-off verification scripts that hardcode netlists, `.raw` binary offsets, loop-gain formulas, and print-statement checks. **`analog-spec-bench`** replaces ad-hoc scripts with a **declarative YAML / JSON / TOML specification bench** that drives SPICE simulations, extracts canonical analog & optical-TIA metrics, evaluates specification margins, and generates CI-native reports (**JSON, GitHub Markdown, CSV, JUnit XML, and multi-panel Matplotlib engineering plots**).

---

## Key Features / 核心特性

- **Declarative Bench Specs (`bench.yaml` / `.json` / `.toml`)**：一份配置文件统一管理全套 AC、噪声/NEP/RIN、Tian 环路稳定性、瞬态阶跃、直流线性度、`.meas` 日志与蒙特卡洛良率回归指标。
- **Universal SPICE `.raw` & `.log` Parser**：原生支持 **LTspice 二进制 `.raw`**（UTF-16-LE / Latin-1、complex128 / float64 / 混合 float64+float32）、**SPICE3 / ngspice / NI Multisim ASCII `.raw`**（实数与复数）、`.step` 多工况自动切分与 LTspice `.log` `.meas` 解析。
- **Built-In Analog & Photodetector TIA Metric Extractors**：
  - **AC 频响**：参考频点增益、带内峰峰值平坦度（dB）、增益尖峰（peaking）、对数频率插值 $-3\text{ dB}$ 带宽与低频截止频率。
  - **噪声 / NEP / RIN**：任意频点输入/输出噪声密度、带内 RMS 积分噪声、光电探测器等效噪声功率（NEP，基于响应度 $R\text{ [A/W]}$）、散粒噪声极限与 Shot-to-Dark 裕量（dB）及总 RIN。
  - **Tian 双向环路稳定性**：精确实现 Michael Tian (2001) 双向电压/电流注入环路增益公式 $T(s)$、相位展开（正确识别负相位裕度不稳定环路）、单位增益交越频率 $f_c$、相位裕度（PM）与增益裕度（GM）。
  - **瞬态阶跃（支持上升与下降沿）**：终值、峰值、过冲/下冲百分比、10%–90% 上升时间与指定误差带稳定时间（支持多电缆电容 `.step` 全角验证）。
  - **直流线性度与驱动边界**：小信号斜率拟合、偏差阈值（如 $0.5\%$）线性上限与输出电流限流交点。
  - **可复现蒙特卡洛良率引擎**：支持 `uniform` / `normal` / `const` 分布、内置 `rc_lowpass` 与 `tia_single_stage` 模型或任意 `module:func` 回调，输出各指标分位数与联合良率。
- **CI-Ready Exit Codes & Reports**：返回标准退出码（`0` 全通过，`1` 指标违例/执行错误，`2` 配置错误），一键产出 `report.json`、`report.md`、`summary.csv`、`junit.xml` 与高分辨率多面板校验图 `verification_plot.png`。

---

## Quick Start / 快速上手

### 1. Install / 安装

```bash
git clone https://github.com/deklen258/analog-spec-bench.git
cd analog-spec-bench
pip install -e ".[plot]"
```

### 2. Check Local SPICE Backends / 检查环境

```bash
analog-spec-bench doctor
```

### 3. Run Included Examples / 运行内置示例

```bash
# 1) Pure passive RC Low-Pass Filter Bench (AC, Step, kT/C Noise, DC Clamp, Monte Carlo)
analog-spec-bench run examples/rc_filter_bench/bench.yaml --out-dir reports/rc --plot reports/rc/plot.png

# 2) Low-Noise Photodetector TIA Bench (AC, Noise/NEP/RIN, Tian PM, Stepped Cable Step, DC, Monte Carlo)
analog-spec-bench run examples/tia_photodetector_bench/bench.yaml --out-dir reports/tia --plot reports/tia/plot.png
```

---

## Declarative Bench Example / 声明式配置示例

```yaml
name: "Low-Noise Photodetector TIA Regression Bench"
version: "1.0"
backend: "ltspice"
settings:
  timeout: 120
  responsivity_a_per_w: 0.72

cases:
  - id: "tia_noise_ac"
    analysis: "ac"
    netlist: "tia_noise_ac.cir"
    signal: "V(n_out)"
    params:
      ref_freq_hz: 1000.0
      band_min_hz: 10.0
      band_max_hz: 10000.0
    specs:
      - { metric: "gain_ref", target: 1.0e7, rel_tol_pct: 2.0, unit: "Ohm" }
      - { metric: "flatness_pp_db", max: 0.5, unit: "dB" }
      - { metric: "bw_3db_hz", min: 30000.0, unit: "Hz" }

  - id: "tia_loopgain"
    analysis: "tian_loop_gain"
    netlist: "tia_loopgain.cir"
    params:
      voltage_signal: "V(n_s1)"
      current_signal: "I(V_inj)"
    specs:
      - { metric: "phase_margin_deg", min: 60.0, unit: "deg" }

  - id: "tia_step"
    analysis: "transient_step"
    netlist: "tia_step.cir"
    signal: "V(n_out)"
    step_labels: ["0m_10pF", "3m_300pF", "10m_1000pF"]
    params:
      step_start_s: 2.0e-6
      settle_eval_s: 15.0e-6
    specs:
      - { metric: "overshoot_pct", step: "*", max: 1.0, unit: "%" }
```

See [`docs/spec-schema.md`](docs/spec-schema.md) for the complete schema and extracted metric catalog.

---

## Supported Backends / 支持的仿真后端

| Backend | How It Runs | Use Case |
|---|---|---|
| `ltspice` | Auto-discovers `LTspice` (`LTSPICE_EXE` env / PATH / default ADI & LTC paths) and runs `-b <cir>` | Primary desktop & Windows runner verification |
| `ngspice` | Runs `ngspice -b -r <raw> -o <log> <cir>` (`NGSPICE_EXE` / PATH) | Headless Linux CI & open-source SPICE flows |
| `multisim` | Drives **NI Multisim** over standard MCP stdio via [`multisim-mcp`](https://github.com/deklen258/multisim-mcp) (auto-discovers `multisim_mcp`, `multisim-mcp` on `PATH`, or `MULTISIM_MCP_CMD`) | NI Multisim Windows labs & AI-assisted simulation + declarative regression |
| `prerecorded` | Loads existing `.raw` & `.log` artifacts directly | License-free CI regression verification & offline audit |

### Using with `multisim-mcp` / 与 `multisim-mcp` 联动

Install the companion [`multisim-mcp`](https://github.com/deklen258/multisim-mcp) server (zero-dependency 64-bit-to-32-bit COM bridge for NI Multisim), then run any compatible bench with `--backend multisim` or `backend: "multisim"` in `bench.yaml`:

```bash
# Install companion multisim-mcp server
git clone https://github.com/deklen258/multisim-mcp.git
pip install -e ./multisim-mcp

# Run RC filter AC / Step / DC regression directly on NI Multisim
asb run examples/rc_filter_bench/bench.yaml --backend multisim --case rc_ac --case rc_step --case rc_dc --out-dir reports/rc_multisim
```

---

## CLI Usage / 命令行用法

Both `analog-spec-bench` and short alias `asb` are installed:

```bash
# Run full suite and export JSON + Markdown + JUnit XML + CSV + PNG plot
asb run bench.yaml --out-dir reports/ --plot reports/verification.png

# Run a subset of cases or override backend
asb run bench.yaml --case tia_noise_ac --case tia_loopgain --backend prerecorded

# Validate YAML/JSON/TOML schema without running simulations
asb validate bench.yaml

# Inspect any LTspice binary or SPICE3 ASCII .raw file
asb inspect-raw sim_output.raw --json

# Check installed SPICE tools & plotting extras
asb doctor
```

---

## Running Tests / 运行测试

```bash
python -m unittest discover -s tests -v
```

Unit tests cover binary/ASCII `.raw` parsing, closed-form analytical accuracy of all 6 metric engines, spec evaluation, reporting, and CLI behavior without requiring a simulator. When LTspice or ngspice is installed locally, `tests/test_integration_ltspice.py` and `tests/test_integration_ngspice.py` automatically run end-to-end live SPICE regressions on the bundled example benches.

---

## License

Released under the [MIT License](LICENSE).
