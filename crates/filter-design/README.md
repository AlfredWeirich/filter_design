# filter_design

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/filter_design.svg)](https://crates.io/crates/filter_design)
[![Docs.rs](https://docs.rs/filter_design/badge.svg)](https://docs.rs/filter_design)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)

Entwurf, Analyse und Optimierung **analoger Filter** sowie **digitaler IIR- und FIR-Filter** in reinem, sicherem Rust – ohne C-/Fortran-Abhängigkeiten.

> **Passive LC-Filter & Lautsprecher-Frequenzweichen:** Reale verlustbehaftete LC-Abzweigsynthese, E-Reihen, Schaltbilder (ASCII/SVG/`RawImage`), 2-/3-Wege-Weichensimulation sowie Treiber-/Weichen-Optimierung findest du im Begleit-Crate [`filter_design_lsp`](https://crates.io/crates/filter_design_lsp).

---

## Inhaltsverzeichnis

- [Features](#features)
- [Installation & Feature-Flags](#installation--feature-flags)
- [Nutzungsanleitung](#nutzungsanleitung)
  - [1. Analoge Filter, Familien & automatische Ordnungsbestimmung (`*ord`)](#1-analoge-filter-familien--automatische-ordnungsbestimmung-ord)
  - [2. Digitale Filter (IIR `SosFilter`/`filtfilt` & linearphasige FIR `FirFilter`)](#2-digitale-filter-iir-sosfilterfiltfilt--linearphasige-fir-firfilter)
  - [3. Optimierung & Extremwertsuche (`fit`, optionales Feature `fitting`)](#3-optimierung--extremwertsuche-fit-optionales-feature-fitting)
  - [4. Fehlerbehandlung (`FilterError` & `FilterResult`)](#4-fehlerbehandlung-filtererror--filterresult)
- [Beispiele (`examples/`)](#beispiele-examples)
- [Modulübersicht](#modulübersicht)
- [Lizenz](#lizenz)

---

## Features

- **6 klassische Filterfamilien:** Butterworth, Chebyshev Typ I, Chebyshev Typ II (invers), Elliptisch (Cauer), Bessel-Thomson (`Cutoff3dB`, `GroupDelay`, `Phase`) und Linkwitz-Riley (`LR2`, `LR4`, `LR6`, `LR8`, …).
- **Alle Frequenzbänder:** Tiefpass (`LP`), Hochpass (`HP`), Bandpass (`BP`), Bandsperre/Notch (`BS`) sowie Allpass 1. und 2. Ordnung (`SosFilter::allpass_1st` / `allpass_2nd`).
- **Automatische Ordnungsbestimmung (`*ord`):** `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `besselord` (`OrderFamily::Bessel`) für analoge und vorgewarpte digitale Toleranzmasken.
- **Vollständiges Repräsentations-Dreieck (`tf`, `zpk`, `sos`):** `AnalogTf`, `DigitalTf`, `zpk2tf`, `tf2zpk`, `analog_zpk2tf`, `analog_tf2zpk`, `tf2sos`, `tf2sos_with_pairing`, `sos2tf`, `sos2zpk` sowie Batch-`freqs` / `freqz` und kontinuierliche/diskrete Impuls- und Sprungantworten (`impulse_response`, `step_response`).
- **Digitale IIR-Pipeline & Audio-Cookbook:** Skalierungsinvariante bilineare Transformation, `zpk2sos_with_pairing` (`SosPairing::{Nearest, KeepOdd, Minimal}` + kumulative $L_\infty$-Knotenskalierung), vollständiger `Biquad`-Baukasten (`peaking`, `low_shelf`, `high_shelf`, `allpass`, `lowpass_q`, `highpass_q`, `bandpass_skirt`, `bandpass_peak`, `iirnotch`, `iirpeak`), `iircomb` (`CombKind::{Notch, Peak}`), `SosFilter`, kausales Echtzeit-`StreamingSos` (*Direct Form II Transposed*) sowie nullphasiges `filtfilt` (`FiltfiltConfig`, `PadType::{Odd, Even, Constant, None}`, Gustafsson `FiltfiltMethod::Gust`).
- **Linearphasige & optimale digitale FIR-Filter (`digital::fir`, `digital::fir_opt`):** Windowed-Sinc-Synthese (`FirFilter`) für `LP`, `HP`, `BP`, `BS` mit 10 Fenstern (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, `Kaiser`, `Tukey`, `FlatTop`, `Gaussian`, `DolphChebyshev`), gecachter `FirSymmetry` (`Symmetric`, `Antisymmetric`, `General`), `kaiserord`, `design_from_mask`, gewichtetes Least-Squares (`firls`, Typ I–IV), Parks-McClellan/Remez (`remez`, `remezord`, `design_remez_from_mask`, Hilbert, Differenzierer), homomorphe Minimalphasen-Transformation (`minimum_phase`, `to_minimum_phase`), FFT-Batch-`freqz_fft`, branchloses `StreamingFir` mit Symmetriefaltung, allokationsfreies `filter_causal_into` / `filter_zero_phase_with_scratch` sowie Overlap-Save-FFT-Falter (`FirConvolver`).
- **Multirate-DSP & `f32`-Echtzeit-Streaming (`digital::multirate`, `StreamingSos`, `StreamingFir`):** Doppelt gespiegelte, allokationsfreie `PolyphaseFir`-Engine (`1/M`, `L`, `L/M`) sowie `upfirdn`, `resample_poly`, `resample_poly_with_fir`, `decimate_fir` und `decimate_zero_phase_iir`; `process_sample_f32` / `process_chunk_f32` / `process_into_f32` mit interner `f64`-Zustandsarithmetik.
- **`#![no_std]` + `alloc` & optionales `serde`:** Standardmäßig `default = ["std"]`; mit `--no-default-features` läuft das komplette DSP-Crate rein in `no_std` + `alloc` (via `libm`). Optionales Feature `serde` mit Invarianten-Prüfung beim Deserialisieren.
- **Optionales Feature `fitting` (via [`chifit`](https://crates.io/crates/chifit)):**
  - Exakte 1D-Extremwertsuche in `ln(f)` mit Brent-Verfeinerung (`find_min_over_freq`, `find_max_over_freq`, `find_ripple_over_freq`).
  - Parametrisches digitales EQ-Fitting v2 (`fit_parametric_eq`, `fit_eq_topology`, `fit_eq_auto`): unbegrenzte Bandanzahl über dynamisches `DVector`-LM, gemischte Topologien (`GlobalGain` + `LowShelf` + `Peaking` + `HighShelf`), glatte Box-Constraints und direkte Rückgabe als stabiles `SosFilter`.
- **Schlank im Default-Build:** `default = ["std"]` — ohne `chifit`/`nalgebra`, nur `num-complex`, `num-traits` und `thiserror`.

---

## Installation & Feature-Flags

In `Cargo.toml` einbinden (benötigt **Rust 1.88+, Edition 2024**):

```toml
[dependencies]
# Schlankes DSP-Crate (nur num-complex + thiserror):
filter_design = "0.4"

# Mit optionaler chifit-Extremwertsuche & parametrischem EQ-Fitting:
# filter_design = { version = "0.4", features = ["fitting"] }
```

| Feature | Standard | Bedeutung |
| :--- | :---: | :--- |
| `std` | ja | Aktiviert `std`-Mathematik und `std::error::Error` (für `no_std` + `alloc` mit `--no-default-features` deaktivierbar). |
| `libm` | nein | Kompatibilitäts-Feature (die `libm`-Basis ist für `--no-default-features` bereits automatisch aktiv). |
| `serde` | nein | Aktiviert invariantensichere `Serialize`/`Deserialize`-Implementierungen für Filter-, Konfigurations- und Spezifikationstypen. |
| `fitting` | nein | Aktiviert `std` sowie das Modul `fit` (`extrema`, `eq_fit` v2) via [`chifit`](https://crates.io/crates/chifit) und `levenberg-marquardt`. |

---

## Nutzungsanleitung

Alle zentralen Typen und Funktionen sind direkt auf Crate-Root (`filter_design::*`) re-exportiert. Die folgenden Codebeispiele sind vollständig ausführbar und verzichten bewusst auf `.unwrap()`.

### 1. Analoge Filter, Familien & automatische Ordnungsbestimmung (`*ord`)

#### Wahl der Filterfamilie (`FilterFamily`)

| Variante | Durchlassbereich | Sperrbereich | Typischer Einsatz |
| :--- | :--- | :--- | :--- |
| `FilterFamily::Butterworth` | Maximal flach (−3,01 dB bei f<sub>c</sub>) | Monoton | Allround, Audio |
| `FilterFamily::Chebyshev1 { ripple_db }` | Equiripple (`ripple_db`) | Monoton | Steile Flanke, wenn Ripple erlaubt |
| `FilterFamily::Chebyshev2 { stopband_atten_db }` | Monoton | Equiripple (`stopband_atten_db`) | Flacher Durchlass + tiefe Kerben |
| `FilterFamily::Elliptic { ripple_db, stopband_atten_db }` | Equiripple | Equiripple | Minimale Ordnung für gegebene Maske |
| `FilterFamily::Bessel { norm }` | Sehr weich (`Cutoff3dB` / `GroupDelay` / `Phase`) | Monoton | Minimales Überschwingen, Puls-/EKG-Treue |
| `FilterFamily::LinkwitzRiley` | Flacher als BW (−6,02 dB bei f<sub>c</sub>, nur gerade N) | Monoton | Frequenzweichen (`LR2`, `LR4`, …) |

#### Direkter Entwurf & Toleranzmaske (`FilterMaskSpec`)

```rust
use filter_design::{
    BandEdgesSpec, BesselNorm, FilterBand, FilterFamily, FilterMaskSpec, FilterResult,
    OrderFamily, design_analog_from_mask, design_analog_zpk, ellipord, unwrap_phase_deg,
};

fn main() -> FilterResult<()> {
    // A) Direkter Entwurf mit fester Ordnung N = 4 (Bessel, auf -3 dB normiert).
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

    // B) Automatische minimale Ordnung aus einer analogen Toleranzmaske
    //    (sample_rate_hz = None → rein analog; Some(fs) → digital vorgewarpt).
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
    println!("Minimale elliptische Ordnung: N = {}", est.order);

    let (_est, bp_zpk) = design_analog_from_mask(OrderFamily::Elliptic, &mask)?;
    assert!(bp_zpk.is_stable());
    assert!(bp_zpk.magnitude_db_hz(1_000.0) >= -0.5);
    assert!(bp_zpk.magnitude_db_hz(200.0) <= -39.9);
    Ok(())
}
```

Analog zu `ellipord` stehen `buttord`, `cheb1ord`, `cheb2ord` sowie `estimate_filter_order(OrderFamily, &mask)` zur Verfügung.

---

### 2. Digitale Filter (IIR `SosFilter`/`filtfilt` & linearphasige FIR `FirFilter`)

#### 2.1 IIR-Filter (`SosFilter`, Echtzeit-`StreamingSos` & `filtfilt`)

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
        "Elliptisch N = {} ({} Biquads) | |H(1 kHz)| = {:.2} dB | τ_g(500 Hz) = {:.3} ms",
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

    // Kausales Echtzeit-Streaming (Direct Form II Transposed):
    let mut stream = sos.streaming();
    stream.set_steady_state(0.0);
    let _y0 = stream.process_sample(1.0);
    let mut block = [0.5, 0.25, 0.0, -0.25, -0.5];
    stream.process_chunk_in_place(&mut block);
    stream.reset();

    // Nullphasige Offline-Filterung (|H_eff| = |H|², allokationsfrei mit Scratch-Speicher):
    let signal: Vec<f64> = (0..512).map(|n| (n as f64 * 0.05).sin()).collect();
    let mut out = vec![0.0; signal.len()];
    let mut scratch = FiltfiltScratch::with_capacity(signal.len(), sos.sections().len());
    sos.filtfilt_with_scratch(&signal, &mut out, &mut scratch)?;
    assert_eq!(out.len(), signal.len());
    Ok(())
}
```

#### 2.2 Linearphasige FIR-Filter (`FirFilter`, `FirWindow`, `kaiserord` & `StreamingFir`)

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
    println!("kaiserord(60 dB, 1.5 kHz): {} Taps, β = {:.2}", est.num_taps, est.beta);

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

    // Exakte Nullphase OHNE Betragsquadrierung (im Gegensatz zu IIR-filtfilt):
    let zero_phase = fir_lp.filter_zero_phase(&signal)?;
    assert_eq!(zero_phase.len(), signal.len());

    // Equiripple-Remez mit deutlich weniger Taps + Minimalphase + Overlap-Save-Falter:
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

---

### 3. Optimierung & Extremwertsuche (`fit`, optionales Feature `fitting`)

```rust
#[cfg(feature = "fitting")]
fn fitting_demo() -> filter_design::FilterResult<()> {
    use core::f64::consts::TAU;
    use filter_design::{
        EqFitConfig, EqSection, SosFilter, find_min_over_freq, fit_parametric_eq, log_freq_grid,
    };

    // 1. Exakte 1D-Extremwertsuche mit Brent-Verfeinerung in ln(f):
    let ext = find_min_over_freq(|f| (f - 440.0).powi(2) + 2.5, 100.0, 1_000.0, 25)?;
    assert!((ext.freq_hz - 440.0).abs() < 1e-4);

    // 2. Parametrisches digitales Peaking-EQ-Fitting (RBJ-Biquads):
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

### 4. Fehlerbehandlung (`FilterError` & `FilterResult`)

```rust
use filter_design::{FilterBand, FilterError, FilterFamily, SosFilter};

fn main() {
    let err = SosFilter::design(
        FilterFamily::LinkwitzRiley,
        3, // LR unterstützt nur gerade Ordnungen
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        48_000.0,
    );

    if let Err(FilterError::OddOrderNotSupported { family, order }) = err {
        println!("Erwarteter Fehler: {family} unterstützt keine Ordnung {order}");
    }
}
```

---

## Beispiele (`examples/`)

Alle Beispiele nutzen [`cartesius`](https://crates.io/crates/cartesius) (GUI-Fenster, `-- --browser` oder `-- --save-html out.html`):

| Beispiel | Inhalt |
| :--- | :--- |
| `01_prototype_comparison` | Vergleich aller 6 Filterfamilien (N = 4, f<sub>c</sub> = 1 kHz): Betrag, entfaltete Phase, Gruppenlaufzeit und normierte Sprungantwort. |
| `02_band_transforms_and_filtfilt` | Automatischer Maskenentwurf (`*ord`) für LP, HP, BP, BS sowie EKG-Testsignal mit `StreamingSos` vs. nullphasigem `filtfilt`. |
| `03_fir_windowed_sinc` | Linearphasige FIR-Filter (48 kHz): Fenstervergleich, Kaiser-Maskenentwurf (LP/HP/BP/BS @ 60 dB), Gruppenlaufzeit FIR vs. elliptisches IIR sowie Pulsvergleich. |

```bash
cargo run -p filter_design --example 01_prototype_comparison
cargo run -p filter_design --example 02_band_transforms_and_filtfilt -- --browser
cargo run -p filter_design --example 03_fir_windowed_sinc -- --save-html /tmp/fir.html
```

---

## Modulübersicht

| Modul | Verantwortung |
| :--- | :--- |
| `error` | Einheitlicher Fehlertyp `FilterError` (`thiserror`) & `FilterResult<T>`. |
| `math` | Elliptische Integrale (AGM, Carlson), Jacobi-Funktionen, Polynomarithmetik (Aberth-Ehrlich) & FFT/IFFT (Radix-2 + Bluestein). |
| `zpk` | `AnalogZpk`, `DigitalZpk`, analytische Gruppenlaufzeit, Phasen-Unwrapping & `log_freq_grid`. |
| `prototypes` | Normierte Tiefpass-Prototypen für alle 6 Filterfamilien. |
| `transform` | Analoge Frequenztransformationen (`lp2lp`, `lp2hp`, `lp2bp`, `lp2bs`) & Allpass 1./2. Ordnung. |
| `order` | Automatische Ordnungsbestimmung (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `besselord`). |
| `tf` | Rationale Übertragungsfunktionen (`AnalogTf`, `DigitalTf`), Konverter (`zpk2tf`, `tf2zpk`, `tf2sos`, `sos2zpk`, `sos2tf`), `freqs`, `freqz`. |
| `digital` | IIR (`bilinear_zpk`, `zpk2sos_with_pairing`, `Biquad`-Cookbook, `iirnotch`/`iirpeak`/`iircomb`, `SosFilter`, `StreamingSos` `f64`/`f32`, `filtfilt` inkl. `Gust`), FIR (`FirFilter`, `FirSymmetry`, 10 Fenster, `kaiserord`, `firls`, `remez`, `remezord`, `minimum_phase`, `freqz_fft`, `StreamingFir` `f64`/`f32`, `FirConvolver`) & Multirate (`PolyphaseFir`, `upfirdn`, `resample_poly`, `decimate_*`). |
| `fit` *(optional: `fitting`)* | Brent-Extremwertsuche (`extrema`) & digitales Peaking-EQ-Fitting (`eq_fit`). |

---

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0** (siehe [`LICENSE-MIT`](LICENSE-MIT) und [`LICENSE-APACHE`](LICENSE-APACHE)).
