# filter_design

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/filter_design.svg)](https://crates.io/crates/filter_design)
[![Docs.rs](https://docs.rs/filter_design/badge.svg)](https://docs.rs/filter_design)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Design, analysis and optimisation of **analog filters**, **digital IIR, FIR and FFT-convolution filters**, and **multirate resamplers** in pure, safe Rust – with no C/Fortran dependencies.

> **Passive LC filters & loudspeaker crossovers:** Real-world lossy LC ladder synthesis, E-series, schematics (ASCII/SVG/`RawImage`), 2-/3-way crossover simulation and driver/crossover optimisation can be found in the companion crate [`filter_design_lsp`](https://crates.io/crates/filter_design_lsp).

---

## Table of contents

- [Features](#features)
- [Installation & feature flags](#installation--feature-flags)
- [Usage guide](#usage-guide)
  - [1. Analog filters, families & automatic order estimation (`*ord`)](#1-analog-filters-families--automatic-order-estimation-ord)
  - [2. Digital filters (IIR `SosFilter`/`filtfilt` & linear-phase FIR `FirFilter`)](#2-digital-filters-iir-sosfilterfiltfilt--linear-phase-fir-firfilter)
  - [3. Optimisation & extremum search (`fit`, optional feature `fitting`)](#3-optimisation--extremum-search-fit-optional-feature-fitting)
  - [4. Error handling (`FilterError` & `FilterResult`)](#4-error-handling-filtererror--filterresult)
- [Examples (`examples/`)](#examples-examples)
- [Module overview](#module-overview)
- [License](#license)

---

## Features

- **6 classic filter families:** Butterworth, Chebyshev type I, Chebyshev type II (inverse), elliptic (Cauer), Bessel-Thomson (`Cutoff3dB`, `GroupDelay`, `Phase`) and Linkwitz-Riley (`LR2`, `LR4`, `LR6`, `LR8`, …).
- **All frequency bands:** low-pass (`LP`), high-pass (`HP`), band-pass (`BP`), band-stop/notch (`BS`) and 1st- and 2nd-order all-pass (`SosFilter::allpass_1st` / `allpass_2nd`).
- **Automatic order estimation (`*ord`):** `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `besselord` (`OrderFamily::Bessel`) for analog and pre-warped digital tolerance masks.
- **Complete representation triangle (`tf`, `zpk`, `sos`):** `AnalogTf`, `DigitalTf`, `zpk2tf`, `tf2zpk`, `analog_zpk2tf`, `analog_tf2zpk`, `tf2sos`, `tf2sos_with_pairing`, `sos2tf`, `sos2zpk` as well as batch `freqs` / `freqz` and continuous/discrete impulse and step responses (`impulse_response`, `step_response`).
- **Digital IIR pipeline & audio cookbook:** Scale-invariant bilinear transform, `zpk2sos_with_pairing` (`SosPairing::{Nearest, KeepOdd, Minimal}` + cumulative $L_\infty$ node scaling), complete `Biquad` toolkit (`peaking`, `low_shelf`, `high_shelf`, `allpass`, `lowpass_q`, `highpass_q`, `bandpass_skirt`, `bandpass_peak`, `iirnotch`, `iirpeak`), `iircomb` (`CombKind::{Notch, Peak}`), `SosFilter`, causal real-time `StreamingSos` (*Direct Form II Transposed*) and zero-phase `filtfilt` (`FiltfiltConfig`, `PadType::{Odd, Even, Constant, None}`, Gustafsson `FiltfiltMethod::Gust`).
- **Linear-phase & optimal digital FIR filters (`digital::fir`, `digital::fir_opt`):** Windowed-sinc synthesis (`FirFilter`) for `LP`, `HP`, `BP`, `BS` with 10 windows (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, `Kaiser`, `Tukey`, `FlatTop`, `Gaussian`, `DolphChebyshev`), cached `FirSymmetry` (`Symmetric`, `Antisymmetric`, `General`), `kaiserord`, `design_from_mask`, weighted least squares (`firls`, type I–IV), Parks-McClellan/Remez (`remez`, `remezord`, `design_remez_from_mask`, Hilbert, differentiator), homomorphic minimum-phase transform (`minimum_phase`, `to_minimum_phase`), FFT batch `freqz_fft`, branch-free `StreamingFir` with symmetry folding, allocation-free `filter_causal_into` / `filter_zero_phase_with_scratch` and a real-FFT overlap-save convolver (`FirConvolver` using `RealFftPlan` with `1 / N` pre-scaled into the kernel spectrum).
- **Zero-allocation FFT primitives (`math::fft`):** `fft_in_place` (iterative radix-2 Cooley–Tukey + exact Bluestein chirp-z for arbitrary lengths) and precomputed `RealFftPlan` (`N/2`-packed R2C/C2R `rfft`, `irfft`, `irfft_unscaled`, completely `no_std` + `alloc` compatible with no external FFT dependencies).
- **Multirate DSP & `f32` real-time streaming (`digital::multirate`, `StreamingSos`, `StreamingFir`):** Doubly mirrored, allocation-free `PolyphaseFir` engine (`1/M`, `L`, `L/M`) as well as `upfirdn`, `resample_poly`, `resample_poly_with_fir`, `decimate_fir` and `decimate_zero_phase_iir`; `process_sample_f32` / `process_chunk_f32` / `process_into_f32` with internal `f64` state arithmetic.
- **`#![no_std]` + `alloc` & optional `serde`:** By default `default = ["std"]`; with `--no-default-features` the entire DSP crate runs purely in `no_std` + `alloc` (via `libm`). Optional feature `serde` with invariant checks on deserialization.
- **Optional feature `fitting` (via [`chifit`](https://crates.io/crates/chifit)):**
  - Exact 1D extremum search in `ln(f)` with Brent refinement (`find_min_over_freq`, `find_max_over_freq`, `find_ripple_over_freq`).
  - Parametric digital EQ fitting v2 (`fit_parametric_eq`, `fit_eq_topology`, `fit_eq_auto`): unbounded number of bands via dynamic `DVector` LM, mixed topologies (`GlobalGain` + `LowShelf` + `Peaking` + `HighShelf`), smooth box constraints and direct return as a stable `SosFilter`.
- **Lean default build:** `default = ["std"]` — without `chifit`/`nalgebra`, only `num-complex`, `num-traits` and `thiserror`.

---

## Installation & feature flags

Add to `Cargo.toml` (requires **Rust 1.88+, edition 2024**):

```toml
[dependencies]
# Lean DSP crate (only num-complex + thiserror):
filter_design = "0.4"

# With optional chifit extremum search & parametric EQ fitting:
# filter_design = { version = "0.4", features = ["fitting"] }
```

| Feature | Default | Meaning |
| :--- | :---: | :--- |
| `std` | yes | Enables `std` math and `std::error::Error` (can be disabled for `no_std` + `alloc` with `--no-default-features`). |
| `libm` | no | Compatibility feature (the `libm` base is already enabled automatically for `--no-default-features`). |
| `serde` | no | Enables invariant-safe `Serialize`/`Deserialize` implementations for filter, configuration and specification types. |
| `fitting` | no | Enables `std` and the `fit` module (`extrema`, `eq_fit` v2) via [`chifit`](https://crates.io/crates/chifit) and `levenberg-marquardt`. |

---

## Usage guide

All central types and functions are re-exported directly at the crate root (`filter_design::*`). The following code examples are fully runnable and deliberately avoid `.unwrap()`.

### 1. Analog filters, families & automatic order estimation (`*ord`)

#### Choosing the filter family (`FilterFamily`)

| Variant | Passband | Stopband | Typical use |
| :--- | :--- | :--- | :--- |
| `FilterFamily::Butterworth` | Maximally flat (−3.01 dB at f<sub>c</sub>) | Monotonic | All-round, audio |
| `FilterFamily::Chebyshev1 { ripple_db }` | Equiripple (`ripple_db`) | Monotonic | Steep roll-off when ripple is allowed |
| `FilterFamily::Chebyshev2 { stopband_atten_db }` | Monotonic | Equiripple (`stopband_atten_db`) | Flat passband + deep notches |
| `FilterFamily::Elliptic { ripple_db, stopband_atten_db }` | Equiripple | Equiripple | Minimum order for a given mask |
| `FilterFamily::Bessel { norm }` | Very smooth (`Cutoff3dB` / `GroupDelay` / `Phase`) | Monotonic | Minimal overshoot, pulse/ECG fidelity |
| `FilterFamily::LinkwitzRiley` | Flatter than BW (−6.02 dB at f<sub>c</sub>, even N only) | Monotonic | Crossovers (`LR2`, `LR4`, …) |

#### Direct design & tolerance mask (`FilterMaskSpec`)

```rust
use filter_design::{
    BandEdgesSpec, BesselNorm, FilterBand, FilterFamily, FilterMaskSpec, FilterResult,
    OrderFamily, design_analog_from_mask, design_analog_zpk, ellipord, unwrap_phase_deg,
};

fn main() -> FilterResult<()> {
    // A) Direct design with fixed order N = 4 (Bessel, normalised to -3 dB).
    let bessel = design_analog_zpk(
        FilterFamily::Bessel {
            norm: BesselNorm::Cutoff3dB,
        },
        4,
        FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    )?;

    let freqs = [100.0, 500.0, 1_000.0, 2_000.0, 5_000.0];
    let mut phases_deg = Vec::with_capacity(freqs.len());
    for &f in &freqs {
        let mag_db = bessel.magnitude_db_hz(f);
        let tau_ms = bessel.group_delay_hz(f) * 1_000.0;
        phases_deg.push(bessel.phase_deg_hz(f));
        println!("f = {f:6.0} Hz | |H| = {mag_db:+6.2} dB | τ_g = {tau_ms:.3} ms");
    }
    unwrap_phase_deg(&mut phases_deg);

    // B) Automatic minimum order from an analog tolerance mask
    //    (sample_rate_hz = None → purely analog; Some(fs) → digitally pre-warped).
    let mask = FilterMaskSpec {
        edges: BandEdgesSpec::Bandpass {
            stop_low_hz: 200.0,
            pass_low_hz: 400.0,
            pass_high_hz: 2_000.0,
            stop_high_hz: 4_000.0,
        },
        gpass_db: 0.5,
        gstop_db: 40.0,
        sample_rate_hz: None,
    };

    let est = ellipord(&mask)?;
    println!("Minimum elliptic order: N = {}", est.order);

    let (_est, bp_zpk) = design_analog_from_mask(OrderFamily::Elliptic, &mask)?;
    assert!(bp_zpk.is_stable());
    assert!(bp_zpk.magnitude_db_hz(1_000.0) >= -0.5);
    assert!(bp_zpk.magnitude_db_hz(200.0) <= -39.9);
    Ok(())
}
```

Analogous to `ellipord`, `buttord`, `cheb1ord`, `cheb2ord` and `estimate_filter_order(OrderFamily, &mask)` are available.

---

### 2. Digital filters (IIR `SosFilter`/`filtfilt` & linear-phase FIR `FirFilter`)

#### 2.1 IIR filters (`SosFilter`, real-time `StreamingSos` & `filtfilt`)

```rust
use filter_design::{
    BandEdgesSpec, FilterBand, FilterFamily, FilterMaskSpec, FilterResult, FiltfiltScratch,
    OrderFamily, SosFilter,
};

fn main() -> FilterResult<()> {
    let fs = 48_000.0;

    let spec = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_200.0,
            stop_hz: 1_800.0,
        },
        gpass_db: 0.5,
        gstop_db: 45.0,
        sample_rate_hz: Some(fs),
    };
    let (est, sos) = SosFilter::design_from_mask(OrderFamily::Elliptic, &spec)?;
    assert!(sos.is_stable());
    println!(
        "Elliptic N = {} ({} biquads) | |H(1 kHz)| = {:.2} dB | τ_g(500 Hz) = {:.3} ms",
        est.order,
        sos.sections().len(),
        sos.magnitude_db_hz(1_000.0, fs)?,
        sos.group_delay_seconds(500.0, fs)? * 1_000.0,
    );

    let _bp = SosFilter::design(
        FilterFamily::Butterworth,
        4,
        FilterBand::Bandpass {
            low_hz: 300.0,
            high_hz: 3_400.0,
        },
        fs,
    )?;

    // Causal real-time streaming (Direct Form II Transposed):
    let mut stream = sos.streaming();
    stream.set_steady_state(0.0);
    let _y0 = stream.process_sample(1.0);
    let mut block = [0.5, 0.25, 0.0, -0.25, -0.5];
    stream.process_chunk_in_place(&mut block);
    stream.reset();

    // Zero-phase offline filtering (|H_eff| = |H|², allocation-free with scratch memory):
    let signal: Vec<f64> = (0..512).map(|n| (n as f64 * 0.05).sin()).collect();
    let mut out = vec![0.0; signal.len()];
    let mut scratch = FiltfiltScratch::with_capacity(signal.len(), sos.sections().len());
    sos.filtfilt_with_scratch(&signal, &mut out, &mut scratch)?;
    assert_eq!(out.len(), signal.len());
    Ok(())
}
```

#### 2.2 Linear-phase FIR filters (`FirFilter`, `FirWindow`, `kaiserord` & `StreamingFir`)

```rust
use core::f64::consts::TAU;
use filter_design::{
    BandEdgesSpec, FilterBand, FilterMaskSpec, FilterResult, FirFilter, FirWindow, kaiserord,
};

fn main() -> FilterResult<()> {
    let fs = 48_000.0;

    let lp = FirFilter::design(
        81,
        FilterBand::Lowpass { cutoff_hz: 2_500.0 },
        fs,
        FirWindow::Blackman,
    )?;
    assert!(lp.is_linear_phase());
    assert_eq!(lp.linear_phase_delay_samples(), Some(40.0));

    let est = kaiserord(60.0, 1_500.0, fs)?;
    println!("kaiserord(60 dB, 1.5 kHz): {} taps, β = {:.2}", est.num_taps, est.beta);

    let spec = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_500.0,
            stop_hz: 3_000.0,
        },
        gpass_db: 0.5,
        gstop_db: 60.0,
        sample_rate_hz: Some(fs),
    };
    let (_k_est, fir_lp) = FirFilter::design_from_mask(&spec)?;

    let signal: Vec<f64> = (0..320)
        .map(|n| {
            let t = (n as f64) / fs;
            (TAU * 400.0 * t).sin() + 0.4 * (TAU * 12_000.0 * t).sin()
        })
        .collect();
    let mut stream = fir_lp.streaming();
    let mut causal_out = vec![0.0; signal.len()];
    stream.process_into(&signal, &mut causal_out)?;

    // Exact zero phase WITHOUT squaring the magnitude (unlike IIR filtfilt):
    let zero_phase = fir_lp.filter_zero_phase(&signal)?;
    assert_eq!(zero_phase.len(), signal.len());

    // Equiripple Remez with significantly fewer taps + minimum phase + overlap-save convolver:
    let (r_est, remez_lp) = FirFilter::design_remez_from_mask(&spec)?;
    assert!(r_est.num_taps < fir_lp.num_taps());
    let min_phase = remez_lp.to_minimum_phase()?;
    let mut conv = min_phase.convolver();
    let mut fft_out = vec![0.0; signal.len()];
    conv.convolve_causal_into(&signal, &mut fft_out)?;
    assert_eq!(fft_out.len(), signal.len());
    Ok(())
}
```

#### 2.3 Precomputed real-valued FFT (`RealFftPlan`)

For custom frequency-domain DSP or fast convolution without external FFT crates, `filter_design::math::fft::RealFftPlan` computes allocation-free `R2C` and `C2R` transforms via `N / 2` complex packing (plus `irfft_unscaled` when `1 / N` is folded into a fixed kernel spectrum):

```rust
use filter_design::FilterResult;
use filter_design::math::fft::RealFftPlan;
use num_complex::Complex64;

fn main() -> FilterResult<()> {
    let plan = RealFftPlan::new(16)?;
    let input: Vec<f64> = (0..16).map(|n| (n as f64 * 0.4).sin()).collect();
    let mut spectrum = vec![Complex64::new(0.0, 0.0); plan.spectrum_len()];

    plan.rfft(&input, &mut spectrum)?;

    // Scaled round trip (1 / N normalization applied automatically):
    let mut restored = vec![0.0; plan.fft_size()];
    plan.irfft(&mut spectrum, &mut restored)?;
    for (a, b) in input.iter().zip(&restored) {
        assert!((a - b).abs() < 1e-12);
    }
    Ok(())
}
```

---

### 3. Optimisation & extremum search (`fit`, optional feature `fitting`)

```rust
#[cfg(feature = "fitting")]
fn fitting_demo() -> filter_design::FilterResult<()> {
    use core::f64::consts::TAU;
    use filter_design::{
        EqFitConfig, EqSection, SosFilter, find_min_over_freq, fit_parametric_eq, log_freq_grid,
    };

    // 1. Exact 1D extremum search with Brent refinement in ln(f):
    let ext = find_min_over_freq(|f| (f - 440.0).powi(2) + 2.5, 100.0, 1_000.0, 25)?;
    assert!((ext.freq_hz - 440.0).abs() < 1e-4);

    // 2. Parametric digital peaking-EQ fitting (RBJ biquads):
    let fs = 48_000.0;
    let freqs = log_freq_grid(30.0, 18_000.0, 120)?;
    let target_sec = EqSection {
        f0_hz: 1_000.0,
        q: 2.0,
        gain_db: 4.5,
    };
    let target_bq = target_sec.to_biquad(fs)?;
    let target_db: Vec<f64> = freqs
        .iter()
        .map(|&f| 20.0 * target_bq.freq_response(TAU * f / fs).norm().log10())
        .collect();

    let init = [EqSection {
        f0_hz: 850.0,
        q: 1.5,
        gain_db: 3.0,
    }];
    let res = fit_parametric_eq(&freqs, &target_db, &init, EqFitConfig::new(fs))?;
    let eq_sos = SosFilter::from_sections(res.biquads)?;
    assert!(eq_sos.is_stable());
    Ok(())
}
```

---

### 4. Error handling (`FilterError` & `FilterResult`)

```rust
use filter_design::{FilterBand, FilterError, FilterFamily, SosFilter};

fn main() {
    let err = SosFilter::design(
        FilterFamily::LinkwitzRiley,
        3, // LR supports only even orders
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        48_000.0,
    );

    if let Err(FilterError::OddOrderNotSupported { family, order }) = err {
        println!("Expected error: {family} does not support order {order}");
    }
}
```

---

## Examples (`examples/`)

All examples use [`cartesius`](https://crates.io/crates/cartesius) (GUI window, `-- --browser` or `-- --save-html out.html`):

| Example | Contents |
| :--- | :--- |
| `01_prototype_comparison` | Comparison of all 6 filter families (N = 4, f<sub>c</sub> = 1 kHz): magnitude, unwrapped phase, group delay and normalised step response. |
| `02_band_transforms_and_filtfilt` | Automatic mask-based design (`*ord`) for LP, HP, BP, BS plus an ECG test signal with `StreamingSos` vs. zero-phase `filtfilt`. |
| `03_fir_windowed_sinc` | Linear-phase FIR filters (48 kHz): window comparison, Kaiser mask design (LP/HP/BP/BS @ 60 dB), group delay FIR vs. elliptic IIR and pulse comparison. |
| `04_real_fft_convolver_and_optimal_fir` | Optimal FIR synthesis (`remez` vs. `firls` vs. Kaiser), `to_minimum_phase`, standalone `RealFftPlan` (`rfft` + `1/N`-pre-scaled kernel + `irfft_unscaled`) and streaming `FirConvolver` verification & speedup benchmark. |

```bash
cargo run -p filter_design --example 01_prototype_comparison
cargo run -p filter_design --example 02_band_transforms_and_filtfilt -- --browser
cargo run -p filter_design --example 03_fir_windowed_sinc -- --save-html /tmp/fir.html
cargo run --release -p filter_design --example 04_real_fft_convolver_and_optimal_fir
```

---

## Module overview

| Module | Responsibility |
| :--- | :--- |
| `error` | Unified error type `FilterError` (`thiserror`) & `FilterResult<T>`. |
| `math` | Elliptic integrals (AGM, Carlson), Jacobi functions, polynomial arithmetic (Aberth-Ehrlich) & FFT/IFFT (`fft_in_place` radix-2 + Bluestein, `RealFftPlan` `N/2`-packed R2C/C2R). |
| `zpk` | `AnalogZpk`, `DigitalZpk`, analytic group delay, phase unwrapping & `log_freq_grid`. |
| `prototypes` | Normalised low-pass prototypes for all 6 filter families. |
| `transform` | Analog frequency transformations (`lp2lp`, `lp2hp`, `lp2bp`, `lp2bs`) & 1st/2nd-order all-pass. |
| `order` | Automatic order estimation (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `besselord`). |
| `tf` | Rational transfer functions (`AnalogTf`, `DigitalTf`), converters (`zpk2tf`, `tf2zpk`, `tf2sos`, `sos2zpk`, `sos2tf`), `freqs`, `freqz`. |
| `digital` | IIR (`bilinear_zpk`, `zpk2sos_with_pairing`, `Biquad` cookbook, `iirnotch`/`iirpeak`/`iircomb`, `SosFilter`, `StreamingSos` `f64`/`f32`, `filtfilt` incl. `Gust`), FIR (`FirFilter`, `FirSymmetry`, 10 windows, `kaiserord`, `firls`, `remez`, `remezord`, `minimum_phase`, `freqz_fft`, `StreamingFir` `f64`/`f32`, `FirConvolver`) & multirate (`PolyphaseFir`, `upfirdn`, `resample_poly`, `decimate_*`). |
| `fit` *(optional: `fitting`)* | Brent extremum search (`extrema`) & digital peaking-EQ fitting (`eq_fit`). |

---

## License

Dual-licensed under **MIT** or **Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)).
