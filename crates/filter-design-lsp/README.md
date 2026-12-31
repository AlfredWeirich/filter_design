# filter_design_lsp

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/lsp_3rd_order.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/filter_design_lsp.svg)](https://crates.io/crates/filter_design_lsp)
[![Docs.rs](https://docs.rs/filter_design_lsp/badge.svg)](https://docs.rs/filter_design_lsp)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Passive **LC filter synthesis**, real-world **component losses**, **IEC E-series**, **loudspeaker driver models**, **2-/3-way crossover simulation** (AC & FFT time domain), automatic **schematic generation** (ASCII/SVG/`RawImage`) and nonlinear **`chifit` optimisation** in pure, safe Rust.

Builds on the base crate [`filter_design`](https://crates.io/crates/filter_design) and re-exports all required analog filter types (`FilterFamily`, `FilterBand`, `FilterMaskSpec`, `FilterError`, `log_freq_grid`, …) directly at the crate root.

---

## Table of contents

- [Features](#features)
- [Installation & feature flags](#installation--feature-flags)
- [Usage guide](#usage-guide)
  - [1. Real-world passive LC filters (`LcFilter`, E-series, losses & S-parameters)](#1-real-world-passive-lc-filters-lcfilter-e-series-losses--s-parameters)
  - [2. Schematics & bill of materials (`to_ascii_schematic`, SVG & `cartesius`)](#2-schematics--bill-of-materials-to_ascii_schematic-svg--cartesius)
  - [3. Real 3-way loudspeaker crossover (AC & time domain)](#3-real-3-way-loudspeaker-crossover-ac--time-domain)
  - [4. Optimisation, driver fit & extremum search (`fit`, feature `fitting`)](#4-optimisation-driver-fit--extremum-search-fit-feature-fitting)
  - [5. Error handling (`LspError` & `LspResult`)](#5-error-handling-lsperror--lspresult)
- [Examples (`examples/`)](#examples-examples)
- [Module overview](#module-overview)
- [License](#license)

---

## Features

- **Measurement data I/O (`io::frd_zma`):** REW/ARTA/VituixCAD-compatible parsers & writers for `.frd` (SPL + phase) and `.zma` (impedance + phase) incl. logarithmic interpolation across wrapped `±180°` jumps and minimum-phase reconstruction (`reconstruct_minimum_phase_deg` via the Bode-Hilbert integral).
- **Passive LC ladder synthesis (`lc`):**
  - Singly terminated (`VoltageSource`, R<sub>S</sub> = 0 Ω) and doubly terminated (`DoublyTerminated`, R<sub>S</sub>, R<sub>L</sub> > 0 incl. unequal terminations) synthesis in **T** (`TSeriesFirst`) and **Pi topology** (`PiShuntFirst`).
  - Closed-form g<sub>k</sub> formulas as well as general **Darlington/Fujisawa synthesis** incl. Cauer rejector circuits and **transformerless even-order Chebyshev-II/Cauer filters (type B/C)** (`EvenOrderPrototypeMode`, `design_with_even_mode`, `transformed_prototype_zpk`).
  - Practical building blocks: **Pi chains** (`PiSection`, `from_pi_sections`, `pi_chain`, `cascade_coupled`), **RLC acceptor circuits** (`append_series_notch`, `append_driver_resonance_notch`), **rejector circuits** (`append_parallel_notch*`), **Baffle-Step** (`append_baffle_step*`) as well as a passive constant-resistance **bridged-T all-pass** (`append_bridged_t_allpass`, `StagePlacement::BridgedT`).
  - Realistic loss models for inductors (R<sub>DC</sub>, `with_inductor_losses_scaled`, Q<sub>L</sub>, C<sub>p</sub>) and capacitors (ESR, tan δ, ESL), impedance-neutral L-pads, RC Zobel networks, **IEC-60063 E-Reihen** (`E6`..`E96`, `quantized`, `quantized_all`, `neighbors`, `parallel_pair_candidates`, `best_parallel_pair`), realistic loudspeaker driver models (`SpeakerDriverLoad`, `DriverResonance::from_thiele_small`, `VoiceCoilHfModel::{Leach, EddyLr2}`, `BassReflexPort`) as well as **LTspice/ngspice `.cir` export** (`to_spice_netlist`).
- **Automatic schematic generation (`lc::schematic`, default feature `schematic`):** ASCII/Unicode schematic incl. bill of materials (`to_ascii_schematic`), vector SVG (`to_svg_schematic`) and anti-aliased RGB8 raster image (`render_schematic_rgb`, incl. scanline polygon fill, fractional text scaling and linear alpha blending) for `cartesius::RawImage`.
- **AC, acoustic & transient network simulation (`sim`):**
  - Two-stage AC solver (`solve_branch_from_source_hz`, `solve_branch_at_bus_hz`) with cancellation-free forward propagation and recursive decomposition down to each individual component (V<sub>rms</sub>, I<sub>rms</sub>, Phase, P<sub>loss</sub>, Q).
  - Parallel multi-way/3-way crossover simulator (`MultiWayCrossover`, `CrossoverWay`, `Polarity`, `design_midrange_bandpass_lc`) incl. total impedance, bus voltage, amplifier current, polarity-correct complex sum, Tellegen power balance, optional **acoustic summation** (`DriverAcoustics`, `DriverResponse::MeasuredFrd`, `spl_sum_db`, vertical angle, depth offset, `analyze_crossover_pair` / reverse null) as well as **deterministic Monte Carlo tolerance analysis** (`MonteCarloConfig`, `run_monte_carlo`, `MultiWayCrossover::monte_carlo`, sensitivity ranking).
  - Memory-optimised time-domain current simulation via Hermitian FFT (`simulate_branch_transient`, `MultiWayCrossover::simulate_transient`, `sine_wave`, `sine_burst`, `log_chirp`, exact DC bin `0 Hz`, radix-2 & exact Bluestein chirp-z FFT for arbitrary lengths with `TransientConfig::periodic`).
- **Nonlinear optimisation & extremum search (`fit`, default feature `fitting` via [`chifit`](https://crates.io/crates/chifit)):**
  - Exact 1D extremum search in `ln(f)` with Brent refinement (`min_total_impedance`, `max_component_current`, `max_component_loss`, `sum_response_ripple`, `acoustic_spl_ripple`, `passband_ripple_db`).
  - 5-/6-/7-parameter multi-channel impedance fit (Re/Im) for loudspeaker drivers incl. 1σ errors & χ<sup>2</sup><sub>ν</sub> (`guess_driver_from_measurement`, `fit_driver_impedance`, `DriverHfFitKind::{Simple, Leach, EddyLr2}`, `fit_driver_impedance_model`, `fit_driver_zma`) as well as 2-parameter Zobel tuning (`tune_zobel`).
  - Unbounded (`> 16` parameters via `DynamicFitModel`), cached post-optimisation of real multi-way crossovers (`optimize_crossover`, `ParamSelector::CAPACITORS_AND_RESISTORS`, soft impedance floor), **acoustic crossover optimisation** (`CrossoverAcousticOptConfig`, `optimize_crossover_acoustic` incl. off-axis energy response & loss limit) as well as **discrete E-series polishing** (`ESeriesPolishConfig`, `polish_on_eseries*`, `polish_acoustic_on_eseries`, optionally with $C_1 \parallel C_2$ matching).

---

## Installation & feature flags

Add to `Cargo.toml` (requires **Rust 1.88+, edition 2024**):

```toml
[dependencies]
# Full feature set incl. chifit optimisation, driver fit, schematics & Brent extremum search:
filter_design_lsp = "0.3"

# Minimal build without chifit and without the schematic renderer:
# filter_design_lsp = { version = "0.3", default-features = false }

# If you use complex numbers yourself (e.g. for `simulate_ac_hz` or `ImpedanceMeasurement`):
num-complex = "0.4"
```

| Feature | Default | Meaning |
| :--- | :---: | :--- |
| `fitting` | yes | Enables the `fit` module and the optional dependency [`chifit`](https://crates.io/crates/chifit) (incl. `filter_design/fitting`). |
| `schematic` | yes | Enables the `lc::schematic` module (ASCII/SVG/RGB8 schematics). |

---

## Usage guide

### 1. Real-world passive LC filters (`LcFilter`, E-series, losses & S-parameters)

| Termination (`TerminationSpec`) | Allowed topology (`LcTopology`) | Typical use |
| :--- | :--- | :--- |
| `VoltageSource { load_ohm }` (R<sub>S</sub> = 0 Ω) | `TSeriesFirst` only | Audio power amplifier / loudspeaker crossover |
| `DoublyTerminated { source_ohm, load_ohm }` (R<sub>S</sub>, R<sub>L</sub> > 0) | `TSeriesFirst` or `PiShuntFirst` | 50 Ω RF filters, measurement/transmission-line engineering |

```rust
use filter_design_lsp::{
    ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, LspResult, TerminationSpec,
};
use num_complex::Complex64;

fn main() -> LspResult<()> {
    let bp = LcFilter::design(
        FilterFamily::Chebyshev1 { ripple_db: 0.5 },
        3,
        FilterBand::Bandpass {
            low_hz: 1_000.0,
            high_hz: 4_000.0,
        },
        TerminationSpec::DoublyTerminated {
            source_ohm: 50.0,
            load_ohm: 50.0,
        },
        LcTopology::PiShuntFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.35, Some(50.0))?
    .with_capacitor_losses(0.03, 0.001)?;

    let f = 2_000.0;
    let s21_db = bp.s21_transducer_db_hz(f);
    let s11_db = bp.s11_return_loss_db_hz(f);
    let (_h, z_in) = bp.eval_port_hz(f);
    println!("f = {f:.0} Hz | S21 = {s21_db:+.2} dB | S11 = {s11_db:+.2} dB | |Z_in| = {:.2} Ω", z_in.norm());

    let snap = bp.simulate_ac_hz(f, Complex64::new(10.0, 0.0))?;
    println!(
        "Power balance: P_in = {:.3} W | P_load = {:.3} W | P_loss = {:.3} W",
        snap.p_in_watts, snap.p_load_watts, snap.p_loss_components_watts
    );
    Ok(())
}
```

---

### 2. Schematics & bill of materials (`to_ascii_schematic`, SVG & `cartesius`)

```rust
use filter_design_lsp::{
    ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, LspResult, TerminationSpec, format_si,
};

fn main() -> LspResult<()> {
    let hp = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Highpass { cutoff_hz: 3_200.0 },
        TerminationSpec::VoltageSource { load_ohm: 8.0 },
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.12, Some(60.0))?;

    println!("{}", hp.to_ascii_schematic());
    let svg = hp.to_svg_schematic(true);
    assert!(svg.starts_with("<svg"));

    let rgb: Vec<u8> = hp.render_schematic_rgb(1200, 600, true)?;
    assert_eq!(rgb.len(), 1200 * 600 * 3);
    assert_eq!(format_si(4.7e-6, "F"), "4.70 µF");
    Ok(())
}
```

---

### 3. Real 3-way loudspeaker crossover (AC & time domain)

#### Polarity recommendation by filter order

| Crossover type | Slope | Polarity (`WF / MID / TW`) | Reason |
| :--- | :---: | :---: | :--- |
| `LR2` (2nd order) | 12 dB/oct | `+ / − / +` **(mandatory)** | `180°` out of phase → deep cancellation if not inverted |
| `BW3` (3rd order) | 18 dB/oct | `+ / − / +` (standard) | 1st-order instead of 2nd-order all-pass & lower ripple |
| `LR4` (4th order) | 24 dB/oct | `+ / + / +` | `360°` phase difference (in phase) |

> **Choosing capacitors in practice:** Passive loudspeaker crossovers use only **non-polarised** (bipolar) capacitors — ideally low-loss **film capacitors (MKP)** for small/medium values and in the midrange/tweeter branches, and non-polarised (bipolar) audio-grade electrolytics for very large capacitances (e.g. ≥ 47–100 µF in the woofer branch or Zobel network) for reasons of space and cost.

```rust
use filter_design_lsp::{
    CrossoverWay, DriverResonance, ESeries, FilterBand, FilterFamily, LcFilter, LcTopology,
    LoadModel, LspResult, MidrangeBandpassKind, MultiWayCrossover, SpeakerDriverLoad,
    TerminationSpec, TransientConfig, design_midrange_bandpass_lc, log_freq_grid, sine_burst,
};

fn main() -> LspResult<()> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    let wf_drv = SpeakerDriverLoad::new(
        6.4,
        1.0e-3,
        Some(DriverResonance::from_thiele_small(6.4, 36.0, 4.0, 0.36)?),
    )?;
    let (wz_r, wz_c) = wf_drv.recommended_zobel().unwrap_or((6.4, 24.4e-6));
    let mut woofer = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        2,
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.30, Some(45.0))?
    .with_capacitor_losses(0.025, 0.001)?
    .with_load(LoadModel::SpeakerDriver(wf_drv));
    woofer.append_zobel(wz_r, wz_c)?;

    let mid_drv = SpeakerDriverLoad::new(6.6, 0.30e-3, None)?;
    let mut mid = design_midrange_bandpass_lc(
        FilterFamily::LinkwitzRiley,
        2,
        500.0,
        3_200.0,
        8.0,
        MidrangeBandpassKind::CascadedHighLow,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.20, Some(50.0))?
    .with_load(LoadModel::SpeakerDriver(mid_drv));
    mid.append_lpad(2.5, 8.0)?;

    let tw_drv = SpeakerDriverLoad::new(6.2, 0.04e-3, None)?;
    let mut tweeter = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        2,
        FilterBand::Highpass { cutoff_hz: 3_200.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.12, Some(60.0))?
    .with_load(LoadModel::SpeakerDriver(tw_drv));
    tweeter.append_lpad(4.0, 8.0)?;

    let xo = MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::inverted("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?;

    let freqs = log_freq_grid(20.0, 20_000.0, 200)?;
    let sweep = xo.simulate_sweep(&freqs)?;
    if let Some((f_min, z_min)) = sweep.min_impedance_point() {
        println!("Z_min ≈ {z_min:.2} Ω @ {f_min:.1} Hz");
    }

    let fs = 48_000.0;
    let burst = sine_burst(450.0, core::f64::consts::SQRT_2 * 20.0, 6, 1_200, fs)?;
    let tr = xo.simulate_transient(&burst, TransientConfig::new(fs)?)?;
    assert_eq!(tr.i_amp.len(), 1_200);
    Ok(())
}
```

---

### 4. Optimisation, driver fit & extremum search (`fit`, feature `fitting`)

```rust
#[cfg(feature = "fitting")]
fn optimization_demo(xo: &filter_design_lsp::MultiWayCrossover) -> filter_design_lsp::LspResult<()> {
    use core::f64::consts::TAU;
    use filter_design_lsp::{
        CrossoverOptConfig, DriverFitConfig, DriverResonance, ImpedanceMeasurement, LoadModel,
        ParamSelector, SpeakerDriverLoad, fit_driver_impedance, free_params,
        guess_driver_from_measurement, log_freq_grid, min_total_impedance, optimize_crossover,
        tune_zobel,
    };

    // 1. Exact impedance minimum of the whole crossover (Brent refinement in ln(f)):
    let z_min = min_total_impedance(xo, 20.0, 20_000.0, 240)?;
    println!("Z_min = {:.2} Ω @ {:.1} Hz", z_min.value, z_min.freq_hz);

    // 2. Driver impedance fit (5 parameters) & Zobel tuning:
    let true_drv = SpeakerDriverLoad::new(
        6.2,
        1.1e-3,
        Some(DriverResonance::from_thiele_small(6.2, 42.0, 4.0, 0.38)?),
    )?;
    let model = LoadModel::SpeakerDriver(true_drv);
    let meas: Vec<ImpedanceMeasurement> = log_freq_grid(20.0, 20_000.0, 60)?
        .into_iter()
        .map(|freq_hz| ImpedanceMeasurement {
            freq_hz,
            z: model.impedance(TAU * freq_hz),
        })
        .collect();
    let guess = guess_driver_from_measurement(&meas)?;
    let fit = fit_driver_impedance(&meas, &guess, DriverFitConfig::default())?;
    let zobel = tune_zobel(&fit.driver, 200.0, 20_000.0, 80, None)?;
    println!("Optimal Zobel: R_z = {:.2} Ω, C_z = {:.2} µF", zobel.r_ohm, zobel.c_farad * 1e6);

    // 3. Post-optimisation of the crossover (inductors fixed, only C and R):
    let params = free_params(xo, ParamSelector::CAPACITORS_AND_RESISTORS);
    let mut cfg = CrossoverOptConfig::new(log_freq_grid(150.0, 8_000.0, 80)?);
    cfg.z_min_ohm = Some(3.5);
    cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 120)?;
    let res = optimize_crossover(xo, &params, &cfg)?;
    assert!(res.crossover.ways.len() == xo.ways.len());
    Ok(())
}
```

---

### 5. Error handling (`LspError` & `LspResult`)

```rust
use filter_design_lsp::{
    FilterBand, FilterError, FilterFamily, LcFilter, LcTopology, LspError, TerminationSpec,
};

fn main() {
    let err = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        3, // LR supports only even orders
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        TerminationSpec::VoltageSource { load_ohm: 8.0 },
        LcTopology::TSeriesFirst,
    );

    if let Err(LspError::Dsp(FilterError::OddOrderNotSupported { family, order })) = err {
        println!("Expected error: {family} does not support order {order}");
    }
}
```

---

## Examples (`examples/`)

All 5 examples use [`cartesius`](https://crates.io/crates/cartesius) and support GUI windows, `-- --browser`, `-- --save-html out.html` and `-- --save-svg out.svg`:

| Example | Contents |
| :--- | :--- |
| `01_lc_losses_and_eseries` | 50 Ω Chebyshev-I LC band-pass: ideal vs. E24 standard values vs. real losses (S<sub>21</sub>, passband zoom, \|Z<sub>in</sub>\|/S<sub>11</sub>, component losses). |
| `02_second_order_crossover` | Real 3-way LR2 crossover, **2nd order** (12 dB/oct, E24 L topology, 500 Hz / 3.2 kHz) with mandatory polarity inversion of the midrange. |
| `03_third_order_crossover` | Real 3-way Butterworth crossover, **3rd order** (18 dB/oct, E24 T topology, 500 Hz / 3.2 kHz) with inverted midrange polarity. |
| `04_fourth_order_three_way_speaker_crossover` | Real 3-way LR4 crossover, **4th order** (24 dB/oct, 450 Hz / 3.5 kHz, 20 V<sub>rms</sub>) incl. transient 450 Hz burst currents. |
| `05_chifit_driver_and_crossover_opt` *(Feature `fitting`)* | 5-parameter driver impedance fit (±1σ), Nyquist Zobel tuning and 3-way L/C post-optimisation starting from E12 values. |

```bash
cargo run -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover
cargo run -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover -- --browser
cargo run -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt -- --save-html /tmp/opt.html
```

---

## Module overview

| Module | Responsibility |
| :--- | :--- |
| `io` | `.frd`/`.zma` parsers & writers (`FrdCurve`, `ZmaCurve`, `ImpedanceMeasurement`), log interpolation, `reconstruct_minimum_phase_deg`. |
| `lc` | `LcFilter`, synthesis (`VoltageSource` / `DoublyTerminated`, type B/C), `PiSection`/`pi_chain`, notches, baffle step, bridged-T all-pass, scaling, `RealInductor`/`RealCapacitor`, `ESeries` (incl. `neighbors`/pairs), `LPadAttenuator`, `SpeakerDriverLoad` (incl. `VoiceCoilHfModel`, `BassReflexPort`), `with_inductor_losses_scaled`, SPICE export (`spice`), schematics (`schematic`). |
| `sim` | AC branch solver (`ac_branch`), parallel multi-way crossover, electrical & acoustic (`crossover`, `DriverAcoustics`, `CrossoverPairAlignment`), Monte Carlo tolerance analysis (`monte_carlo`), FFT time domain (`transient`). |
| `fit` *(default feature `fitting`)* | LC/crossover/SPL extremum search (`extrema`), 5-/6-/7-parameter driver fit & Zobel tuning (`driver_id`), unbounded/acoustic crossover optimisation & discrete E-series polishing (`crossover_opt`). |
| Re-Exports (`filter_design`) | `error`, `math`, `order`, `prototypes`, `transform`, `zpk` as well as `log_freq_grid` and `unwrap_phase_*`. |

---

## License

Dual-licensed under **MIT** or **Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)).
