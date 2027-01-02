# filter_design (Workspace)

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Cargo workspace for the design, analysis, simulation, measurement and nonlinear optimisation of **analog filters**, **digital IIR, FIR and FFT-convolution filters**, **multirate resamplers**, and **real-world lossy passive LC filters and loudspeaker crossovers** in pure, safe Rust – with no C/Fortran dependencies.

---

## The three crates

| Crate (crates.io) | Path | Contents & default features | README |
| :--- | :--- | :--- | :--- |
| **`filter_design`** | `crates/filter-design` | Analog ZPK prototypes (6 families), `*ord` incl. `besselord`, `TF`/`ZPK`/`SOS` converters, `freqs`/`freqz`/impulse and step responses, RBJ cookbook & `iirnotch`/`iirpeak`/`iircomb`, digital IIR (`SosFilter`, `SosPairing`, `StreamingSos` `f64`/`f32`, `filtfilt` incl. `PadType` & `Gust`), linear-phase & optimal FIR (`FirFilter`, `FirSymmetry`, 10 windows, `kaiserord`, `firls`, `remez`, `remezord`, `minimum_phase`, `freqz_fft`, `StreamingFir` `f64`/`f32`, real-FFT `FirConvolver`), zero-allocation `RealFftPlan` (`N/2`-packed R2C/C2R), multirate (`PolyphaseFir`, `upfirdn`, `resample_poly`, `decimate_*`), `no_std` + `alloc` (`default = ["std"]`), optional `serde`. Optional (`features = ["fitting"]`): Brent extremum search & parametric EQ fitting v2 (unbounded, mixed topologies). | [crates/filter-design/README.md](crates/filter-design/README.md) |
| **`filter_design_lsp`** | `crates/filter-design-lsp` | Passive LC ladder synthesis (Darlington/Fujisawa, even-order Cauer/Chebyshev-II type B/C, T/Pi, `PiSection`/`pi_chain`/`cascade_coupled`, acceptor/rejector circuits, baffle step, bridged-T all-pass, E6..E96 incl. `C1 \|\| C2`, losses incl. `with_inductor_losses_scaled`), `.frd`/`.zma` I/O incl. minimum-phase reconstruction, loudspeaker driver models (Leach, `EddyLr2`, bass reflex), Zobel/L-pad, 2-/3-way crossover simulation (electrical & acoustic incl. off-axis angle/reverse null, Monte Carlo tolerance analysis, FFT time domain with Bluestein FFT), LTspice/ngspice `.cir` export (`to_spice_netlist`), automatic schematics (ASCII/SVG/`RawImage`, feature `schematic`) and `chifit` optimisation (5-/6-/7-parameter `.zma` fit, unbounded & acoustic crossover optimiser, discrete E-series polishing, `default = ["fitting", "schematic"]`). Re-exports the required types from `filter_design`. | [crates/filter-design-lsp/README.md](crates/filter-design-lsp/README.md) |
| **`filter_design_measure`** | `crates/filter-design-measure` | Acoustic & electrical measurement (`default = []`): Farina log sweep incl. inverse filter & THD/$k_2$/$k_3$, MLS (`4..=20`, FHT), white/pink noise, Welch $H_1(f)$ & coherence, quasi-anechoic gating, fractional-octave smoothing, shunt impedance → `.zma`, WAV I/O, `.cal` compensation, loopback latency calibration, optional `cpal` backend (`audio`) and direct `filter_design_lsp` integration (`fitting`). | [crates/filter-design-measure/README.md](crates/filter-design-measure/README.md) |

---

## Quick install

```toml
[dependencies]
# Digital & analog filter design only (lean, without chifit):
filter_design = "0.4"

# Digital filter design incl. EQ fitting & Brent extremum search:
# filter_design = { version = "0.4", features = ["fitting"] }

# Passive LC filters, schematics & 2-/3-way loudspeaker crossovers (incl. chifit):
filter_design_lsp = "0.3"

# Acoustic & electrical measurement (optionally with sound-card I/O via `audio`):
# filter_design_measure = { version = "0.1", features = ["audio", "fitting"] }
```

---

## All examples (`examples/`)

All 10 examples use [`cartesius`](https://crates.io/crates/cartesius) (GUI, `-- --browser`, `-- --save-html out.html`; LC examples additionally `-- --save-svg out.svg`).

### `filter_design`
- `01_prototype_comparison` — Comparison of all 6 filter families (N = 4, f<sub>c</sub> = 1 kHz)
- `02_band_transforms_and_filtfilt` — Mask-based design (`*ord`) for LP/HP/BP/BS & ECG test signal (`StreamingSos` vs. `filtfilt`)
- `03_fir_windowed_sinc` — Linear-phase FIR filters (window comparison, Kaiser mask design, group delay & pulse comparison)
- `04_real_fft_convolver_and_optimal_fir` — Optimal FIR (`remez`, `firls`, `to_minimum_phase`), `RealFftPlan` (`rfft` / `irfft_unscaled`) & streaming real-FFT `FirConvolver` benchmark

### `filter_design_lsp`
- `01_lc_losses_and_eseries` — 50 Ω Chebyshev-I LC band-pass (ideal vs. E24 vs. losses)
- `02_second_order_crossover` — Real 3-way LR2 crossover, **2nd order** (12 dB/oct, midrange polarity inverted)
- `03_third_order_crossover` — Real 3-way Butterworth crossover, **3rd order** (18 dB/oct, T topology, midrange polarity inverted)
- `04_fourth_order_three_way_speaker_crossover` — Real 3-way LR4 crossover, **4th order** (24 dB/oct) incl. transient burst currents
- `05_chifit_driver_and_crossover_opt` *(Feature `fitting`)* — 5-parameter driver fit, Zobel tuning & 3-way post-optimisation

### `filter_design_measure`
- `01_loudspeaker_measurement` — Complete CLI measurement tool (`sweep`, `noise`, `mls`, `impedance`, `loopback`, `devices`) with built-in loudspeaker + room simulator, offline WAV I/O, live `cpal` capture (`--features audio`), automatic `EddyLr2` driver fit (`--features fitting`), `.frd`/`.zma`/`.wav` export and 2×2 `cartesius` dashboards

```bash
cargo run -p filter_design --example 03_fir_windowed_sinc
cargo run --release -p filter_design --example 04_real_fft_convolver_and_optimal_fir
cargo run -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover
cargo run -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt -- --browser
cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement
```

---

## Publishing to crates.io

Because of the workspace dependencies, publish in dependency order:

```bash
cargo publish -p filter_design
cargo publish -p filter_design_lsp
cargo publish -p filter_design_measure
```

---

## License

Dual-licensed under **MIT** or **Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)).
