# filter_design

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/filter_design.svg)](https://crates.io/crates/filter_design)
[![Docs.rs](https://docs.rs/filter_design/badge.svg)](https://docs.rs/filter_design)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)

Entwurf, Analyse, Simulation und nichtlineare Optimierung **analoger Filter**, **digitaler IIR- und FIR-Filter** sowie **realer verlustbehafteter passiver LC-Filter** in reinem, sicherem Rust – ohne C-/Fortran-Abhängigkeiten.

Von den normierten analogen Tiefpass-Prototypen (Ω<sub>c</sub> = 1 rad/s) über die bilineare SOS-Pipeline bis hin zur realen **3-Wege-Lautsprecher-Frequenzweiche** inklusive Bauteilströmen, Verlustleistungen, Treiber-Identifikation (`chifit`) und interaktiven `cartesius`-Dashboards.

---

## Inhaltsverzeichnis

- [Features](#features)
- [Installation & Feature-Flags](#installation--feature-flags)
- [Nutzungsanleitung](#nutzungsanleitung)
  - [1. Analoge Filter, Familien & automatische Ordnungsbestimmung (`*ord`)](#1-analoge-filter-familien--automatische-ordnungsbestimmung-ord)
  - [2. Digitale Filter (IIR `SosFilter`/`filtfilt` & linearphasige FIR `FirFilter`)](#2-digitale-filter-iir-sosfilterfiltfilt--linearphasige-fir-firfilter)
  - [3. Reale passive LC-Filter (`LcFilter`, E-Reihen, Verluste & S-Parameter)](#3-reale-passive-lc-filter-lcfilter-e-reihen-verluste--s-parameter)
  - [4. Schaltbilder & Stückliste (`to_ascii_schematic`, SVG & `cartesius`)](#4-schaltbilder--stückliste-to_ascii_schematic-svg--cartesius)
  - [5. Reale 3-Wege-Lautsprecher-Frequenzweiche (AC- & Zeitbereich)](#5-reale-3-wege-lautsprecher-frequenzweiche-ac---zeitbereich)
  - [6. Optimierung, Treiber-Fit & Extremwertsuche (`fit`, Feature `fitting`)](#6-optimierung-treiber-fit--extremwertsuche-fit-feature-fitting)
  - [7. Fehlerbehandlung (`FilterError` & `FilterResult`)](#7-fehlerbehandlung-filtererror--filterresult)
- [Architektur](#architektur)
- [Beispiele (`examples/`)](#beispiele-examples)
- [Modulübersicht](#modulübersicht)
- [Lizenz](#lizenz)

---

## Features

- **6 klassische Filterfamilien:** Butterworth, Chebyshev Typ I, Chebyshev Typ II (invers), Elliptisch (Cauer), Bessel-Thomson (`Cutoff3dB`, `GroupDelay`, `Phase`) und Linkwitz-Riley (`LR2`, `LR4`, `LR6`, `LR8`, …).
- **Alle Frequenzbänder:** Tiefpass (`LP`), Hochpass (`HP`), Bandpass (`BP`), Bandsperre/Notch (`BS`) sowie Allpass 1. und 2. Ordnung.
- **Automatische Ordnungsbestimmung (`*ord`):** `buttord`, `cheb1ord`, `cheb2ord`, `ellipord` für analoge und vorgewarpte digitale Toleranzmasken.
- **Digitale IIR-Pipeline:** Bilineare Transformation, `zpk2sos` mit Pol-Nullstellen-Paarung und Gain-Verteilung, `Biquad`, `SosFilter`, kausales Echtzeit-`StreamingSos` (*Direct Form II Transposed*) sowie allokationsarmes, nullphasiges `filtfilt` (`FiltfiltScratch`).
- **Linearphasige digitale FIR-Filter (`digital::fir`):** Windowed-Sinc-Synthese (`FirFilter`) für `LP`, `HP`, `BP`, `BS` mit 6 Fenstern (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, `Kaiser`), automatische Ordnungsabschätzung (`kaiserord`, `design_from_mask`), Echtzeit-Ringpuffer (`StreamingFir`) sowie nullphasige Offline-Filterung (`filter_zero_phase`) ohne Betragsquadrierung `|H|²`.
- **Reale passive LC-Filter:**
  - Einseitig (`VoltageSource`, R<sub>S</sub> = 0 Ω) und beidseitig abgeschlossene (`DoublyTerminated`, R<sub>S</sub>, R<sub>L</sub>) Abzweigsynthese in **T-** (`TSeriesFirst`) und **Pi-Topologie** (`PiShuntFirst`).
  - Geschlossene g<sub>k</sub>-Formeln sowie allgemeine **Darlington-/Fujisawa-Synthese** inkl. Cauer-Sperrkreise.
  - Verlustmodelle für Spulen (R<sub>DC</sub>, Q<sub>L</sub>, C<sub>p</sub>) und Kondensatoren (ESR, tan δ, ESL), impedanzneutrale L-Pads, RC-Zobel-Glieder, **IEC-60063 E-Reihen** (`E6`..`E96`) sowie Lautsprecher-Schwingspulenmodelle (`SpeakerDriverLoad`, `DriverResonance::from_thiele_small`).
  - **Automatische Schaltbild-Generierung (`schematic`):** Jedes `LcFilter` und jede `MultiWayCrossover` liefert direkt ihren ASCII-/Unicode-Schaltplan inkl. Stückliste (`to_ascii_schematic`), einen Vektor-SVG-Export (`to_svg_schematic`) sowie ein anti-aliased RGB8-Bild (`render_schematic_rgb`) zur direkten Anzeige als `cartesius::RawImage`-Kachel (`--save-svg out.svg` in den LC-Examples).
- **AC- & Transiente Netzwerksimulation (`sim`):**
  - Zweistufiger AC-Solver (`solve_branch_from_source_hz`, `solve_branch_at_bus_hz`) mit auslöschungsfreier Vorwärtspropagation (auch exakt auf verlustfreien Cauer-Nullstellen) und rekursiver Zerlegung bis auf jedes Einzelbauteil (V<sub>rms</sub>, I<sub>rms</sub>, Phase, P<sub>loss</sub>, Q).
  - Paralleler Mehrwege-/**3-Wege-Weichen-Simulator** (`MultiWayCrossover`, `CrossoverWay`, `Polarity`, `design_midrange_bandpass_lc`) inkl. Gesamtimpedanz, Busspannung, Verstärkerstrom, polaritätsrichtiger komplexer Summe und Tellegen-Leistungsbilanz.
  - Zeitbereichs-Stromsimulation via hermitescher Radix-2-FFT (`simulate_branch_transient`, `MultiWayCrossover::simulate_transient`, `sine_wave`, `sine_burst`, `log_chirp`).
- **Nichtlineare Optimierung & Extremwertsuche (`fit`, Feature `fitting` via [`chifit`](https://crates.io/crates/chifit)):**
  - Exakte 1D-Extremwertsuche in `ln(f)` mit Brent-Verfeinerung (`find_min_over_freq`, `find_max_over_freq`, `min_total_impedance`, `max_component_current`, `max_component_loss`, `sum_response_ripple`, `passband_ripple_db`).
  - 5-Parameter-Multi-Channel-Impedanzfit (Re/Im) für Lautsprecher-Treiber inkl. 1σ-Fehlern & χ<sup>2</sup><sub>ν</sub> (`guess_driver_from_measurement`, `fit_driver_impedance`) sowie 2-Parameter-Zobel-Tuning (`tune_zobel`).
  - Nachoptimierung realer 3-Wege-Weichen (`optimize_crossover`, `ParamSelector::CAPACITORS_AND_RESISTORS` für E-Reihen-Retuning bei eingefrorenen Spulen, weicher Impedanz-Boden).
  - Parametrisches digitales Peaking-EQ-Fitting (`fit_parametric_eq`, bis zu 5 Sektionen).
- **Interaktive Visualisierung in `examples/`:** 8 fertige [`cartesius`](https://crates.io/crates/cartesius)-Dashboards mit nativem GUI-Fenster, Browser-Export (`--browser`), HTML-Export (`--save-html`) und SVG-Schaltplan (`--save-svg`).

---

## Architektur

```mermaid
flowchart TD
    Spec["Spezifikation (Ordnung N oder Toleranzmaske *ord)"] --> Proto["Analoge Prototypen (Ωc = 1 rad/s)<br/>Butterworth | Chebyshev I/II | Elliptisch | Bessel | Linkwitz-Riley"]
    Proto --> Transform["Frequenztransformation<br/>LP | HP | BP | BS | Allpass"]
    Transform --> Bilinear["Bilineare Transformation → zpk2sos"]
    Bilinear --> Digital["Digitale IIR-Verarbeitung<br/>StreamingSos (DF-II-T) & filtfilt"]

    Spec --> Fir["Linearphasige FIR-Filter<br/>Windowed-Sinc, Kaiser (kaiserord)<br/>StreamingFir & filter_zero_phase"]
    Fir --> Examples

    Proto --> LcSynth["LC-Synthese (g_k & Darlington/Fujisawa)<br/>VoltageSource & DoublyTerminated"]
    LcSynth --> RealLc["Skalierung, E6..E96, Verluste,<br/>L-Pad, Zobel & SpeakerDriverLoad"]
    RealLc --> Sim["AC- & FFT-Transient-Solver<br/>3-Wege-Weiche: Ströme, Z_in, P_loss"]
    Sim <-->|"Feature: fitting (chifit)"| Fit["Treiber-Fit, Zobel-Tuning,<br/>Weichen-Optimierung & Brent-Extrema"]
    Digital --> Examples["examples/ (cartesius Dashboards)"]
    Fit --> Examples
```

---

## Installation & Feature-Flags

In `Cargo.toml` einbinden (benötigt **Rust 1.88+, Edition 2024**):

```toml
[dependencies]
# Vollumfang inkl. chifit-Optimierung und Brent-Extremwertsuche:
filter_design = "0.2"

# Minimaler Build ohne chifit (DSP, LC-Synthese & Simulation):
# filter_design = { version = "0.2", default-features = false }

# Falls du selbst komplexe Zahlen (z. B. für `simulate_ac_hz` oder
# `ImpedanceMeasurement`) konstruierst:
num-complex = "0.4"
```

| Feature | Standard | Bedeutung |
| :--- | :---: | :--- |
| `fitting` | ja | Aktiviert das Modul `fit` und die optionale Abhängigkeit [`chifit`](https://crates.io/crates/chifit). |

---

## Nutzungsanleitung

Alle zentralen Typen und Funktionen sind direkt auf Crate-Root (`filter_design::*`) re-exportiert. Die folgenden Codebeispiele sind vollständig ausführbar und verzichten bewusst auf `.unwrap()`.

### 1. Analoge Filter, Familien & automatische Ordnungsbestimmung (`*ord`)

#### Wahl der Filterfamilie (`FilterFamily`)

| Variante | Durchlassbereich | Sperrbereich | Typischer Einsatz |
| :--- | :--- | :--- | :--- |
| `FilterFamily::Butterworth` | Maximal flach (−3,01 dB bei f<sub>c</sub>) | Monoton | Allround, Audio, Weichen (z. B. BW3) |
| `FilterFamily::Chebyshev1 { ripple_db }` | Equiripple (`ripple_db`) | Monoton | Steile Flanke, wenn Ripple erlaubt |
| `FilterFamily::Chebyshev2 { stopband_atten_db }` | Monoton | Equiripple (`stopband_atten_db`) | Flacher Durchlass + tiefe Kerben |
| `FilterFamily::Elliptic { ripple_db, stopband_atten_db }` | Equiripple | Equiripple | Minimale Ordnung für gegebene Maske |
| `FilterFamily::Bessel { norm }` | Sehr weich (`Cutoff3dB` / `GroupDelay` / `Phase`) | Monoton | Minimales Überschwingen, Puls-/EKG-Treue |
| `FilterFamily::LinkwitzRiley` | Flacher als BW (−6,02 dB bei f<sub>c</sub>, nur gerade N) | Monoton | Lautsprecher-Frequenzweichen (`LR2`, `LR4`, …) |

#### Wahl des Frequenzbands (`FilterBand`)

- `FilterBand::Lowpass { cutoff_hz }` — Tiefpass
- `FilterBand::Highpass { cutoff_hz }` — Hochpass
- `FilterBand::Bandpass { low_hz, high_hz }` — Bandpass
- `FilterBand::Bandstop { low_hz, high_hz }` — Bandsperre / Notch
- `FilterBand::Allpass { center_hz, q }` — Phasenkorrektur-Allpass 2. Ordnung (`|H| ≡ 1`, alternativ `allpass_1st_order_zpk` / `allpass_2nd_order_zpk`)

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

Analog zu `ellipord` stehen `buttord`, `cheb1ord`, `cheb2ord` sowie das allgemeine `estimate_filter_order(OrderFamily, &mask)` zur Verfügung.

---

### 2. Digitale Filter (IIR `SosFilter`/`filtfilt` & linearphasige FIR `FirFilter`)

#### 2.1 IIR-Filter (`SosFilter`, Echtzeit-`StreamingSos` & `filtfilt`)

Digitale Filter werden intern über die bilineare Transformation und `zpk2sos` in kaskadierte Biquads (*Second-Order Sections*) zerlegt, sodass auch hohe Ordnungen und schmale Bandpässe numerisch stabil bleiben.

```rust
use filter_design::{
    BandEdgesSpec, FilterBand, FilterFamily, FilterMaskSpec, FilterResult, FiltfiltScratch,
    OrderFamily, SosFilter,
};

fn main() -> FilterResult<()> {
    let fs = 48_000.0;

    // 1. Entwurf aus Toleranzmaske (sample_rate_hz = Some(fs) aktiviert Pre-Warping).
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
        sos.magnitude_db_at(1_000.0, fs)?,
        sos.group_delay_seconds(500.0, fs)? * 1_000.0,
    );

    // Alternativ direkter Entwurf (z. B. Butterworth-Bandpass oder butter_lowpass/-highpass):
    let _bp = SosFilter::design(
        FilterFamily::Butterworth,
        4,
        FilterBand::Bandpass {
            low_hz: 300.0,
            high_hz: 3_400.0,
        },
        fs,
    )?;

    // 2. Kausales Echtzeit-Streaming (Direct Form II Transposed):
    let mut stream = sos.streaming();
    stream.set_steady_state(0.0); // optional: Einschwingen auf Gleichanteil x0
    let y0 = stream.process_sample(1.0);
    let mut block = [0.5, 0.25, 0.0, -0.25, -0.5];
    stream.process_chunk_in_place(&mut block);
    let _ = y0;
    stream.reset(); // setzt alle internen Zustände auf 0 zurück

    // 3. Nullphasige Offline-Filterung (vorwärts + rückwärts):
    //    Hinweis: |H_eff| = |H|² (doppelte Steilheit, −6 dB an der −3-dB-Eckfrequenz).
    let signal: Vec<f64> = (0..512).map(|n| (n as f64 * 0.05).sin()).collect();
    let _easy = sos.filtfilt(&signal)?;

    // Allokationsfreier Hot-Path mit wiederverwendbarem Scratch-Speicher:
    let mut out = vec![0.0; signal.len()];
    let mut scratch = FiltfiltScratch::with_capacity(signal.len(), sos.sections().len());
    sos.filtfilt_with_scratch(&signal, &mut out, &mut scratch)?;
    assert_eq!(out.len(), signal.len());
    Ok(())
}
```

> **Wichtige Hinweise zu `filtfilt`:**
> - Die Signallänge muss mindestens `sos.default_padlen() + 1` Samples betragen (`default_padlen = 3 * (2 * num_sections + 1)`), sonst liefert die Funktion `FilterError::SignalTooShort`.
> - Durch Vorwärts- und Rückwärtsdurchlauf wird der Betragsgang quadriert (`|H|²`, doppelte Flankensteilheit, keine Phasenverschiebung).

#### 2.2 Linearphasige FIR-Filter (`FirFilter`, `FirWindow`, `kaiserord` & `StreamingFir`)

Wenn eine **exakt konstante Gruppenlaufzeit** (lineare Phase) ohne Überschwinger-Asymmetrie oder eine garantiert bedingungslose Stabilität gefragt ist, eignen sich die nicht-rekursiven FIR-Filter in `digital::fir`:

```rust
use core::f64::consts::TAU;
use filter_design::{
    BandEdgesSpec, FilterBand, FilterMaskSpec, FilterResult, FirFilter, FirWindow, kaiserord,
};

fn main() -> FilterResult<()> {
    let fs = 48_000.0;

    // 1. Direkter Windowed-Sinc-Entwurf (z. B. Blackman, 81 Taps LP @ 2,5 kHz).
    let lp = FirFilter::design(
        81,
        FilterBand::Lowpass { cutoff_hz: 2_500.0 },
        fs,
        FirWindow::Blackman,
    )?;
    assert!(lp.is_linear_phase());
    assert_eq!(lp.linear_phase_delay_samples(), Some(40.0));
    println!(
        "FIR LP: {} Taps | |H(0 Hz)| = {:.2} dB | |H(8 kHz)| = {:.1} dB",
        lp.num_taps(),
        lp.magnitude_db_at(0.0, fs)?,
        lp.magnitude_db_at(8_000.0, fs)?,
    );

    // 2. Automatische Ordnungs- und β-Schätzung (kaiserord) & Maskenentwurf:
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
    let (_k_est, fir_bp) = FirFilter::design_from_mask(&spec)?;

    // 3. Kausales Echtzeit-Streaming (Ringpuffer) & nullphasiges filter_zero_phase:
    let signal: Vec<f64> = (0..320)
        .map(|n| {
            let t = (n as f64) / fs;
            (TAU * 400.0 * t).sin() + 0.4 * (TAU * 12_000.0 * t).sin()
        })
        .collect();
    let mut stream = fir_bp.streaming();
    let mut causal_out = vec![0.0; signal.len()];
    stream.process_into(&signal, &mut causal_out)?;

    // Exakte Nullphase OHNE Betragsquadrierung (im Gegensatz zu IIR-filtfilt):
    let zero_phase = fir_bp.filter_zero_phase(&signal)?;
    assert_eq!(zero_phase.len(), signal.len());
    Ok(())
}
```

> **Hinweis zu Hochpass / Bandsperre:** Für `FilterBand::Highpass` und `FilterBand::Bandstop` verlangt `FirFilter::design` eine **ungerade** Tap-Zahl (Typ-I-Linearphase), damit die Verstärkung bei Nyquist nicht auf `0` gezwungen wird. `design_kaiser` und `design_from_mask` runden automatisch auf eine ungerade Tap-Zahl auf.

---

### 3. Reale passive LC-Filter (`LcFilter`, E-Reihen, Verluste & S-Parameter)

#### Abschluss- & Topologie-Auswahl

| Abschluss (`TerminationSpec`) | Erlaubte Topologie (`LcTopology`) | Typischer Einsatz |
| :--- | :--- | :--- |
| `VoltageSource { load_ohm }` (R<sub>S</sub> = 0 Ω) | Nur `TSeriesFirst` | Audio-Endstufe / Lautsprecherweiche |
| `DoublyTerminated { source_ohm, load_ohm }` (R<sub>S</sub>, R<sub>L</sub> > 0) | `TSeriesFirst` oder `PiShuntFirst` | 50-Ω-HF-Filter, Mess-/Leitungstechnik |

Für geradzahlige Chebyshev-I-Filter mit beidseitigem Abschluss gibt es zusätzlich `TerminationSpec::chebyshev1_even_matched(source_ohm, ripple_db)`.

```rust
use filter_design::{
    ESeries, FilterBand, FilterFamily, FilterResult, LcFilter, LcTopology, TerminationSpec,
};
use num_complex::Complex64;

fn main() -> FilterResult<()> {
    // 50-Ω-Chebyshev-I-Bandpass 3. Ordnung, beidseitig abgeschlossen.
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
    // Quantisierung aller L- und C-Werte auf IEC-60063 E24 (E6, E12, E24, E48, E96).
    .quantized(ESeries::E24)?
    // Reale Bauteilverluste aufprägen: Spulen (R_DC, optionale AC-Güte Q_L)
    // und Kondensatoren (ESR, Verlustfaktor tan δ).
    .with_inductor_losses(0.35, Some(50.0))?
    .with_capacitor_losses(0.03, 0.001)?;

    // S-Parameter (HF-Sicht) und Eingangs-/Übertragungsfunktion:
    let f = 2_000.0;
    let s21_db = bp.s21_transducer_db_hz(f);
    let s11_db = bp.s11_return_loss_db_hz(f);
    let (_h, z_in) = bp.eval_port_hz(f);
    println!("f = {f:.0} Hz | S21 = {s21_db:+.2} dB | S11 = {s11_db:+.2} dB | |Z_in| = {:.2} Ω", z_in.norm());

    // Exakte AC-Netzwerkanalyse bis auf jedes Einzelbauteil (hier 10 V_rms Quellen-EMK):
    let snap = bp.simulate_ac_hz(f, Complex64::new(10.0, 0.0))?;
    println!(
        "Leistungsbilanz: P_in = {:.3} W | P_load = {:.3} W | P_loss = {:.3} W",
        snap.p_in_watts, snap.p_load_watts, snap.p_loss_components_watts
    );

    for c in &snap.components {
        println!(
            "  {:<8} | I_rms = {:.3} A (Peak {:.3} A) | V_peak = {:.2} V | P_loss = {:.3} W",
            c.label,
            c.current_rms_amp(),
            c.current_peak_amp(),
            c.voltage_peak_volt(),
            c.real_power_watts
        );
    }
    Ok(())
}
```

Ein analoges passives LC-Filter kann ebenso aus einer Toleranzmaske minimaler Ordnung erzeugt werden (`LcFilter::design_from_mask(order_family, &mask, termination, topology)` mit `sample_rate_hz: None`).

---

### 4. Schaltbilder & Stückliste (`to_ascii_schematic`, SVG & `cartesius`)

Jedes `LcFilter` und jede `MultiWayCrossover` erzeugt direkt aus seiner internen Stufenliste ein physikalisch korrektes Schaltbild inklusive Stückliste (BOM):

```rust
use filter_design::{
    ESeries, FilterBand, FilterFamily, FilterResult, LcFilter, LcTopology, TerminationSpec,
    format_si,
};

fn main() -> FilterResult<()> {
    let hp = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Highpass { cutoff_hz: 3_200.0 },
        TerminationSpec::VoltageSource { load_ohm: 8.0 },
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.12, Some(60.0))?;

    // 1. ASCII-/Unicode-Schaltplan inkl. Stückliste fürs Terminal.
    println!("{}", hp.to_ascii_schematic());

    // 2. Eigenständiges Vektor-SVG (dark_theme = true/false).
    let svg = hp.to_svg_schematic(true);
    assert!(svg.starts_with("<svg"));
    // Speichern: std::fs::write("highpass.svg", &svg).unwrap();

    // 3. Anti-Aliased RGB8-Rasterbild (z. B. für `cartesius::RawImage::try_new`):
    let rgb: Vec<u8> = hp.render_schematic_rgb(1200, 600, true)?;
    assert_eq!(rgb.len(), 1200 * 600 * 3);

    // Praktischer SI-Formatierer für eigene Tabellen/Labels:
    assert_eq!(format_si(4.7e-6, "F"), "4.70 µF");
    Ok(())
}
```

**Label-Konvention nach der Frequenztransformation:**
Induktivitäten tragen stets das Suffix `L`, Kapazitäten stets `C`: z. B. `S1_L`, `S2_C`, `S3_L` beim Tiefpass, `S1_C`, `S2_L`, `S3_C` beim Hochpass, `HP_S1_C` / `LP_S1_L` bei kaskadierten Mitteltöner-Bandpässen sowie `LPad_Rser`, `LPad_Rpar`, `Zobel_R`, `Zobel_C` für optionale Anpassglieder.

Für die Anzeige in [`cartesius`](https://crates.io/crates/cartesius):

```rust,ignore
use cartesius::RawImage;

let tile = RawImage::try_new(
    "Schaltbild",
    1360,
    880,
    xo.render_schematic_rgb(1360, 880, true)?,
)?;
```

---

### 5. Reale 3-Wege-Lautsprecher-Frequenzweiche (AC- & Zeitbereich)

#### Polungsempfehlung nach Filterordnung

| Weichentyp | Flankensteilheit | Polung (`WF / MID / TW`) | Grund |
| :--- | :---: | :---: | :--- |
| `LR2` (2. Ordnung) | 12 dB/Okt. | `+ / − / +` **(zwingend)** | `180°` Gegenphase → unverpolt tiefe Auslöschung |
| `BW3` (3. Ordnung) | 18 dB/Okt. | `+ / − / +` (Standard) | Allpass 1. statt 2. Ordnung & geringere Welligkeit |
| `LR4` (4. Ordnung) | 24 dB/Okt. | `+ / + / +` | `360°` Phasendifferenz (gleichphasig) |

```rust
use filter_design::{
    CrossoverWay, DriverResonance, ESeries, FilterBand, FilterFamily, FilterResult, LcFilter,
    LcTopology, LoadModel, MidrangeBandpassKind, MultiWayCrossover, SpeakerDriverLoad,
    TerminationSpec, TransientConfig, design_midrange_bandpass_lc, log_freq_grid, sine_burst,
};

fn main() -> FilterResult<()> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    // 1. Tieftöner (LR2 Tiefpass @ 500 Hz) mit Thiele-Small-Resonanz + Zobel-Glied.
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

    // 2. Mitteltöner (kaskadierter HP+LP-Bandpass 500 Hz .. 3,2 kHz) + L-Pad (−2,5 dB).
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

    // 3. Hochtöner (LR2 Hochpass @ 3,2 kHz) + L-Pad (−4,0 dB).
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

    // Parallelschaltung an 20-V_rms-Endstufe (R_amp = 0,08 Ω); bei LR2 Mitteltöner verpolt!
    let xo = MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::inverted("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?;

    // AC-Sweep von 20 Hz bis 20 kHz:
    let freqs = log_freq_grid(20.0, 20_000.0, 200)?;
    let sweep = xo.simulate_sweep(&freqs)?;
    let _sum_db = sweep.sum_gain_db();
    let _wf_db = sweep.way_gain_db(0)?;
    let _z_mag = sweep.total_impedance_mag_ohm();
    let _i_amp = sweep.amp_current_rms_amp();
    let _i_s1_l = sweep.component_current_rms_amp(0, "S1_L")?;
    let _p_s1_l = sweep.component_power_loss_watts(0, "S1_L")?;
    if let Some((f_min, z_min)) = sweep.min_impedance_point() {
        println!("Z_min ≈ {z_min:.2} Ω @ {f_min:.1} Hz");
    }

    // Transiente Zeitbereichs-Simulation (450-Hz-Sinus-Burst via FFT):
    let fs = 48_000.0;
    let burst = sine_burst(450.0, core::f64::consts::SQRT_2 * 20.0, 6, 1_200, fs)?;
    let tr = xo.simulate_transient(&burst, TransientConfig::new(fs)?)?;
    assert_eq!(tr.i_amp.len(), 1_200);
    if let Some(i_coil) = tr.ways[0].component_current("S1_L") {
        let peak = i_coil.iter().copied().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!("Transiente Stromspitze in Woofer::S1_L: {peak:.2} A");
    }
    Ok(())
}
```

Weitere Testsignale in `sim::transient`: `sine_wave(freq_hz, peak_volt, num_samples, fs)` und `log_chirp(f_start_hz, f_end_hz, peak_volt, num_samples, fs)`.

---

### 6. Optimierung, Treiber-Fit & Extremwertsuche (`fit`, Feature `fitting`)

Alle Funktionen in `fit` nutzen [`chifit`](https://crates.io/crates/chifit) (Levenberg-Marquardt bzw. Brent-Suche) und stehen bei aktiviertem Default-Feature `fitting` bereit.

#### 6.1 Exakte 1D-Extremwertsuche (Brent-Verfeinerung in `ln(f)`)

```rust
#[cfg(feature = "fitting")]
fn extrema_demo(xo: &filter_design::MultiWayCrossover) -> filter_design::FilterResult<()> {
    use filter_design::{
        find_min_over_freq, max_amp_current, max_component_current, max_component_loss,
        min_total_impedance, sum_response_ripple,
    };

    // Allgemeine skalare Funktion über der Frequenz:
    let ext = find_min_over_freq(|f| (f - 440.0).powi(2) + 2.5, 100.0, 1_000.0, 25)?;
    println!("Allgemeines Minimum: {:.4} @ {:.2} Hz", ext.value, ext.freq_hz);

    // Direkt auf einer Weiche (bzw. analog `min_input_impedance` / `passband_ripple_db` auf LcFilter):
    let z_min = min_total_impedance(xo, 20.0, 20_000.0, 240)?;
    let i_max = max_amp_current(xo, 20.0, 20_000.0, 240)?;
    let i_l1 = max_component_current(xo, 0, "S1_L", 20.0, 20_000.0, 180)?;
    let p_l1 = max_component_loss(xo, 0, "S1_L", 20.0, 20_000.0, 180)?;
    let ripple = sum_response_ripple(xo, 100.0, 12_000.0, 240)?;
    println!(
        "Z_min = {:.2} Ω @ {:.1} Hz | I_amp,max = {:.2} A | S1_L: {:.2} A / {:.2} W | Ripple = {:.2} dB",
        z_min.value, z_min.freq_hz, i_max.value, i_l1.value, p_l1.value, ripple.ripple_db
    );
    Ok(())
}
```

#### 6.2 Treiber-Identifikation aus Messdaten & Zobel-Tuning (`driver_id`)

```rust
#[cfg(feature = "fitting")]
fn driver_fit_demo() -> filter_design::FilterResult<()> {
    use core::f64::consts::TAU;
    use filter_design::{
        DriverFitConfig, DriverResonance, ImpedanceMeasurement, LoadModel, SpeakerDriverLoad,
        fit_driver_impedance, guess_driver_from_measurement, log_freq_grid, tune_zobel,
    };

    // Synthetische Messdaten eines realen Tieftöners (Re/Im über 20 Hz .. 20 kHz):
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

    // 1. Automatische Startwertschätzung + 5-Parameter-WLS-Fit (Re, Le, Res, Lces, Cmes):
    let guess = guess_driver_from_measurement(&meas)?;
    let fit = fit_driver_impedance(&meas, &guess, DriverFitConfig::default())?;
    println!(
        "Fit Re = {:.2} ± {:.3} Ω | Le = {:.2} mH | χ²_ν = {:.3}",
        fit.driver.re_ohm,
        fit.std_errors[0],
        fit.driver.le_henry * 1e3,
        fit.reduced_chi_squared,
    );

    // 2. Zobel-Glied numerisch auf das obere Frequenzband abstimmen:
    let zobel = tune_zobel(&fit.driver, 200.0, 20_000.0, 80, None)?;
    println!("Zobel optimal: R_z = {:.2} Ω, C_z = {:.2} µF", zobel.r_ohm, zobel.c_farad * 1e6);
    Ok(())
}
```

#### 6.3 Nachoptimierung einer Mehrwege-Weiche (`crossover_opt`)

Nach dem Runden auf E-Reihen-Normwerte oder bei eingefrorenen Spulen lassen sich gezielt nur Kondensatoren und Widerstände nachstimmen (`ParamSelector::CAPACITORS_AND_RESISTORS`), inklusive weichem Impedanz-Boden über den gesamten Hörbereich:

```rust
#[cfg(feature = "fitting")]
fn optimize_xo_demo(xo: &filter_design::MultiWayCrossover) -> filter_design::FilterResult<()> {
    use filter_design::{
        CrossoverOptConfig, ParamSelector, free_params, log_freq_grid, optimize_crossover,
    };

    // Spulen bleiben fix; nur C und R dürfen angepasst werden.
    let params = free_params(xo, ParamSelector::CAPACITORS_AND_RESISTORS);
    let mut cfg = CrossoverOptConfig::new(log_freq_grid(150.0, 8_000.0, 80)?);
    cfg.sum_target_db = 0.0;
    cfg.sum_sigma_db = 0.1;
    cfg.z_min_ohm = Some(3.5);
    cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 120)?;

    let res = optimize_crossover(xo, &params, &cfg)?;
    println!("Konvergiert: {} ({} Auswertungen)", res.converged, res.evaluations);
    let _tuned_xo = res.crossover;
    Ok(())
}
```

#### 6.4 Parametrischer digitaler EQ (`eq_fit`)

```rust
#[cfg(feature = "fitting")]
fn eq_fit_demo() -> filter_design::FilterResult<()> {
    use filter_design::{EqFitConfig, EqSection, SosFilter, fit_parametric_eq, log_freq_grid};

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
        .map(|&f| 20.0 * target_bq.freq_response(core::f64::consts::TAU * f / fs).norm().log10())
        .collect();

    let init = [EqSection {
        f0_hz: 850.0,
        q: 1.5,
        gain_db: 3.0,
    }];
    let res = fit_parametric_eq(&freqs, &target_db, &init, EqFitConfig::new(fs))?;
    let eq_sos = SosFilter::from_sections(res.biquads)?;
    assert!(eq_sos.is_stable());
    println!(
        "EQ-Fit: f0 = {:.1} Hz, Q = {:.2}, G = {:+.2} dB (RMS = {:.4} dB)",
        res.sections[0].f0_hz, res.sections[0].q, res.sections[0].gain_db, res.rms_error_db
    );
    Ok(())
}
```

---

### 7. Fehlerbehandlung (`FilterError` & `FilterResult`)

Sämtliche fehlbaren Funktionen geben `FilterResult<T>` (`Result<T, FilterError>`) zurück — ohne `panic!` oder verdeckte `.unwrap()` im Library-Code:

```rust
use filter_design::{FilterError, FilterFamily, FilterBand, LcFilter, LcTopology, TerminationSpec};

fn main() {
    let err = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        3, // LR unterstützt nur gerade Ordnungen
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        TerminationSpec::VoltageSource { load_ohm: 8.0 },
        LcTopology::TSeriesFirst,
    );

    if let Err(FilterError::OddOrderNotSupported { family, order }) = err {
        println!("Erwarteter Fehler: {family} unterstützt keine Ordnung {order}");
    }
}
```

Weitere zentrale Varianten sind u. a. `InvalidOrder`, `InvalidSampleRate`, `InvalidCutoff`, `InvalidBandEdges`, `InvalidComponentValue`, `SignalTooShort`, `WayIndexOutOfBounds`, `ComponentNotFound`, `SynthesisFailed` und `OptimizationFailed`.

---

## Beispiele (`examples/`)

Alle 8 Beispiele nutzen [`cartesius`](https://crates.io/crates/cartesius) und unterstützen drei Ausgabemodi (LC-Beispiele zusätzlich `-- --save-svg out.svg`):
- **Standard:** interaktives `iced`-Fenster (`cargo run --example <name>`)
- **Browser-Export:** nicht-blockierend als HTML5/SVG öffnen (`-- --browser`)
- **HTML-Datei speichern:** direkt auf Platte schreiben (`-- --save-html out.html`)

| Beispiel | Inhalt |
| :--- | :--- |
| `01_prototype_comparison` | Vergleich aller 6 Filterfamilien (N = 4, f<sub>c</sub> = 1 kHz): Betrag, entfaltete Phase, Gruppenlaufzeit und normierte Sprungantwort. |
| `02_band_transforms_and_filtfilt` | Automatischer Maskenentwurf (`*ord`) für LP, HP, BP, BS sowie EKG-Testsignal mit `StreamingSos` vs. nullphasigem `filtfilt`. |
| `03_lc_losses_and_eseries` | 50-Ω-Chebyshev-I-LC-Bandpass: Ideal vs. E24-Normwerte vs. reale Verluste (S<sub>21</sub>, Durchlass-Zoom, \|Z<sub>in</sub>\|/S<sub>11</sub>, Bauteilverluste). |
| `04_fourth_order_three_way_speaker_crossover` | Reale 3-Wege-LR4-Lautsprecherweiche (450 Hz / 3,5 kHz, 20 V<sub>rms</sub>): Pegel/Summe, Verstärker- & Zweigströme, interne Bauteilströme mit Spitzenmarkern, \|Z<sub>in</sub>\| & Verlustleistung. |
| `05_chifit_driver_and_crossover_opt` *(Feature `fitting`)* | 5-Parameter-Treiber-Impedanzfit (±1σ), Nyquist-Zobel-Kompensation sowie 3-Wege-L/C-Nachoptimierung ab E12-Startwerten Vorher vs. Nachher. |
| `06_third_order_crossover` | Reale 3-Wege-Butterworth-Weiche **3. Ordnung** (18 dB/Okt., E24 T-Topologie `L–C–L` / `C–L–C`, 500 Hz / 3,2 kHz): Schaltbild, verpolter Mitteltöner (Standard) vs. unverpolt, 90°-Phasenquadratur, T-Glied-Ströme (`S1` vs. `S2` vs. `S3`), \|Z<sub>in</sub>\| & Verluste. |
| `07_second_order_crossover` | Reale 3-Wege-LR2-Weiche **2. Ordnung** (12 dB/Okt., E24 L-Topologie `L–C` / `C–L`, 500 Hz / 3,2 kHz): Schaltbild mit zwingend verpoltem Mitteltöner (180°-Gegenphase), Summenvergleich (verpolt vs. tiefe Auslöschung), 0°-Phasenabgleich, L-Glied-Ströme, \|Z<sub>in</sub>\| & Verluste. |
| `08_fir_windowed_sinc` | Linearphasige **FIR-Filter** (48 kHz): Fenstervergleich (Rectangular bis Kaiser/Blackman-Harris), automatischer Kaiser-Maskenentwurf (LP/HP/BP/BS @ 60 dB), Gruppenlaufzeit FIR vs. elliptisches IIR sowie Zeitbereichs-Pulsvergleich (`StreamingFir`, `filter_zero_phase`, IIR). |

```bash
cargo run --example 04_fourth_order_three_way_speaker_crossover
cargo run --example 04_fourth_order_three_way_speaker_crossover -- --browser
cargo run --example 05_chifit_driver_and_crossover_opt -- --save-html /tmp/opt.html
```

---

## Modulübersicht

| Modul | Verantwortung |
| :--- | :--- |
| `error` | Einheitlicher Fehlertyp `FilterError` (`thiserror`) & `FilterResult<T>`. |
| `math` | Elliptische Integrale (AGM, Carlson), Jacobi-Funktionen & Polynomarithmetik mit Aberth-Ehrlich-Wurzelsuche. |
| `zpk` | `AnalogZpk`, `DigitalZpk`, analytische Gruppenlaufzeit und Phasen-Unwrapping. |
| `prototypes` | Normierte Tiefpass-Prototypen für alle 6 Filterfamilien. |
| `transform` | Analoge Frequenztransformationen (`lp2lp`, `lp2hp`, `lp2bp`, `lp2bs`) & Allpass 1./2. Ordnung. |
| `order` | Automatische Ordnungsbestimmung (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`). |
| `digital` | IIR (`bilinear_zpk`, `zpk2sos`, `Biquad`, `SosFilter`, `StreamingSos`, `filtfilt`) & linearphasige FIR (`FirFilter`, `FirWindow`, `kaiserord`, `StreamingFir`). |
| `lc` | `LcFilter`, Synthese (`VoltageSource` / `DoublyTerminated`), Skalierung, `RealInductor`/`RealCapacitor`, `ESeries`, `LPadAttenuator`, `SpeakerDriverLoad`. |
| `sim` | AC-Zweig-Solver (`ac_branch`), parallele Mehrwege-Weiche (`crossover`), FFT-Zeitbereich (`transient`), `log_freq_grid`. |
| `fit` *(Feature `fitting`)* | Brent-Extremwertsuche (`extrema`), Treiber-Fit & Zobel-Tuning (`driver_id`), Weichen-Optimierung (`crossover_opt`), EQ-Fitting (`eq_fit`). |

---

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0** (siehe [`LICENSE-MIT`](LICENSE-MIT) und [`LICENSE-APACHE`](LICENSE-APACHE)).
