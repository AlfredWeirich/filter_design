# filter_design_lsp

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/lsp_3rd_order.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/filter_design_lsp.svg)](https://crates.io/crates/filter_design_lsp)
[![Docs.rs](https://docs.rs/filter_design_lsp/badge.svg)](https://docs.rs/filter_design_lsp)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)

Passive **LC-Filtersynthese**, reale **Bauteilverluste**, **IEC-E-Reihen**, **Lautsprecher-Treibermodelle**, **2-/3-Wege-Weichensimulation** (AC & FFT-Zeitbereich), automatische **Schaltbild-Generierung** (ASCII/SVG/`RawImage`) und nichtlineare **`chifit`-Optimierung** in reinem, sicherem Rust.

Baut auf dem Basis-Crate [`filter_design`](https://crates.io/crates/filter_design) auf und re-exportiert alle benötigten analogen Filtertypen (`FilterFamily`, `FilterBand`, `FilterMaskSpec`, `FilterError`, `log_freq_grid`, …) direkt auf Crate-Root.

---

## Inhaltsverzeichnis

- [Features](#features)
- [Installation & Feature-Flags](#installation--feature-flags)
- [Nutzungsanleitung](#nutzungsanleitung)
  - [1. Reale passive LC-Filter (`LcFilter`, E-Reihen, Verluste & S-Parameter)](#1-reale-passive-lc-filter-lcfilter-e-reihen-verluste--s-parameter)
  - [2. Schaltbilder & Stückliste (`to_ascii_schematic`, SVG & `cartesius`)](#2-schaltbilder--stückliste-to_ascii_schematic-svg--cartesius)
  - [3. Reale 3-Wege-Lautsprecher-Frequenzweiche (AC- & Zeitbereich)](#3-reale-3-wege-lautsprecher-frequenzweiche-ac---zeitbereich)
  - [4. Optimierung, Treiber-Fit & Extremwertsuche (`fit`, Feature `fitting`)](#4-optimierung-treiber-fit--extremwertsuche-fit-feature-fitting)
  - [5. Fehlerbehandlung (`LspError` & `LspResult`)](#5-fehlerbehandlung-lsperror--lspresult)
- [Beispiele (`examples/`)](#beispiele-examples)
- [Modulübersicht](#modulübersicht)
- [Lizenz](#lizenz)

---

## Features

- **Messdaten-I/O (`io::frd_zma`):** REW-/ARTA-/VituixCAD-kompatible Parser & Writer für `.frd` (SPL + Phase) und `.zma` (Impedanz + Phase) inkl. logarithmischer Interpolation über gewrappte `±180°`-Sprünge und minimalphasiger Phasenrekonstruktion (`reconstruct_minimum_phase_deg` via Bode-Hilbert-Integral).
- **Passive LC-Abzweigsynthese (`lc`):**
  - Einseitig (`VoltageSource`, R<sub>S</sub> = 0 Ω) und beidseitig abgeschlossene (`DoublyTerminated`, R<sub>S</sub>, R<sub>L</sub> > 0 inkl. ungleicher Abschlüsse) Synthese in **T-** (`TSeriesFirst`) und **Pi-Topologie** (`PiShuntFirst`).
  - Geschlossene g<sub>k</sub>-Formeln sowie allgemeine **Darlington-/Fujisawa-Synthese** inkl. Cauer-Sperrkreise und **übertragerloser geradzahliger Chebyshev-II-/Cauer-Filter (Typ B/C)** (`EvenOrderPrototypeMode`, `design_with_even_mode`, `transformed_prototype_zpk`).
  - Praxis-Bausteine: **Pi-Ketten** (`PiSection`, `from_pi_sections`, `pi_chain`, `cascade_coupled`), **RLC-Saugkreise** (`append_series_notch`, `append_driver_resonance_notch`), **Sperrkreise** (`append_parallel_notch*`), **Baffle-Step** (`append_baffle_step*`) sowie passiver konstant-resistiver **Bridged-T-Allpass** (`append_bridged_t_allpass`, `StagePlacement::BridgedT`).
  - Reale Verlustmodelle für Spulen (R<sub>DC</sub>, `with_inductor_losses_scaled`, Q<sub>L</sub>, C<sub>p</sub>) und Kondensatoren (ESR, tan δ, ESL), impedanzneutrale L-Pads, RC-Zobel-Glieder, **IEC-60063 E-Reihen** (`E6`..`E96`, `quantized`, `quantized_all`, `neighbors`, `parallel_pair_candidates`, `best_parallel_pair`), realistische Lautsprecher-Treibermodelle (`SpeakerDriverLoad`, `DriverResonance::from_thiele_small`, `VoiceCoilHfModel::{Leach, EddyLr2}`, `BassReflexPort`) sowie **LTspice-/ngspice-`.cir`-Export** (`to_spice_netlist`).
- **Automatische Schaltbild-Generierung (`lc::schematic`, Default-Feature `schematic`):** ASCII-/Unicode-Schaltplan inkl. Stückliste (`to_ascii_schematic`), Vektor-SVG (`to_svg_schematic`) sowie anti-aliased RGB8-Rasterbild (`render_schematic_rgb`, inkl. Scanline-Polygon-Fill, fraktionaler Textskalierung und linearem Alpha-Blending) für `cartesius::RawImage`.
- **AC-, Akustik- & Transiente Netzwerksimulation (`sim`):**
  - Zweistufiger AC-Solver (`solve_branch_from_source_hz`, `solve_branch_at_bus_hz`) mit auslöschungsfreier Vorwärtspropagation und rekursiver Zerlegung bis auf jedes Einzelbauteil (V<sub>rms</sub>, I<sub>rms</sub>, Phase, P<sub>loss</sub>, Q).
  - Paralleler Mehrwege-/3-Wege-Weichen-Simulator (`MultiWayCrossover`, `CrossoverWay`, `Polarity`, `design_midrange_bandpass_lc`) inkl. Gesamtimpedanz, Busspannung, Verstärkerstrom, polaritätsrichtiger komplexer Summe, Tellegen-Leistungsbilanz, optionaler **akustischer Summe** (`DriverAcoustics`, `DriverResponse::MeasuredFrd`, `spl_sum_db`, vertikaler Winkel, Tiefenversatz, `analyze_crossover_pair` / Reverse-Null) sowie **deterministischer Monte-Carlo-Toleranzanalyse** (`MonteCarloConfig`, `run_monte_carlo`, `MultiWayCrossover::monte_carlo`, Sensitivitätsranking).
  - Speicheroptimierte Zeitbereichs-Stromsimulation via hermitescher FFT (`simulate_branch_transient`, `MultiWayCrossover::simulate_transient`, `sine_wave`, `sine_burst`, `log_chirp`, exakter DC-Bin `0 Hz`, Radix-2 & exakte Bluestein-Chirp-Z-FFT für beliebige Längen bei `TransientConfig::periodic`).
- **Nichtlineare Optimierung & Extremwertsuche (`fit`, Default-Feature `fitting` via [`chifit`](https://crates.io/crates/chifit)):**
  - Exakte 1D-Extremwertsuche in `ln(f)` mit Brent-Verfeinerung (`min_total_impedance`, `max_component_current`, `max_component_loss`, `sum_response_ripple`, `acoustic_spl_ripple`, `passband_ripple_db`).
  - 5-/6-/7-Parameter-Multi-Channel-Impedanzfit (Re/Im) für Lautsprecher-Treiber inkl. 1σ-Fehlern & χ<sup>2</sup><sub>ν</sub> (`guess_driver_from_measurement`, `fit_driver_impedance`, `DriverHfFitKind::{Simple, Leach, EddyLr2}`, `fit_driver_impedance_model`, `fit_driver_zma`) sowie 2-Parameter-Zobel-Tuning (`tune_zobel`).
  - Unbegrenzte (`> 16` Parameter via `DynamicFitModel`), gecachte Nachoptimierung realer Mehrwege-Weichen (`optimize_crossover`, `ParamSelector::CAPACITORS_AND_RESISTORS`, weicher Impedanz-Boden), **akustische Weichenoptimierung** (`CrossoverAcousticOptConfig`, `optimize_crossover_acoustic` inkl. Off-Axis-Energiegang & Verlustgrenze) sowie **diskretes E-Reihen-Polishing** (`ESeriesPolishConfig`, `polish_on_eseries*`, `polish_acoustic_on_eseries`, optional mit $C_1 \parallel C_2$-Matching).

---

## Installation & Feature-Flags

In `Cargo.toml` einbinden (benötigt **Rust 1.88+, Edition 2024**):

```toml
[dependencies]
# Vollumfang inkl. chifit-Optimierung, Treiber-Fit, Schaltbildern & Brent-Extremwertsuche:
filter_design_lsp = "0.3"

# Minimaler Build ohne chifit und ohne Schaltbild-Renderer:
# filter_design_lsp = { version = "0.3", default-features = false }

# Falls du selbst komplexe Zahlen (z. B. für `simulate_ac_hz` oder `ImpedanceMeasurement`) nutzt:
num-complex = "0.4"
```

| Feature | Standard | Bedeutung |
| :--- | :---: | :--- |
| `fitting` | ja | Aktiviert das Modul `fit` und die optionale Abhängigkeit [`chifit`](https://crates.io/crates/chifit) (inkl. `filter_design/fitting`). |
| `schematic` | ja | Aktiviert das Modul `lc::schematic` (ASCII-/SVG-/RGB8-Schaltbilder). |

---

## Nutzungsanleitung

### 1. Reale passive LC-Filter (`LcFilter`, E-Reihen, Verluste & S-Parameter)

| Abschluss (`TerminationSpec`) | Erlaubte Topologie (`LcTopology`) | Typischer Einsatz |
| :--- | :--- | :--- |
| `VoltageSource { load_ohm }` (R<sub>S</sub> = 0 Ω) | Nur `TSeriesFirst` | Audio-Endstufe / Lautsprecherweiche |
| `DoublyTerminated { source_ohm, load_ohm }` (R<sub>S</sub>, R<sub>L</sub> > 0) | `TSeriesFirst` oder `PiShuntFirst` | 50-Ω-HF-Filter, Mess-/Leitungstechnik |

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
        "Leistungsbilanz: P_in = {:.3} W | P_load = {:.3} W | P_loss = {:.3} W",
        snap.p_in_watts, snap.p_load_watts, snap.p_loss_components_watts
    );
    Ok(())
}
```

---

### 2. Schaltbilder & Stückliste (`to_ascii_schematic`, SVG & `cartesius`)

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

### 3. Reale 3-Wege-Lautsprecher-Frequenzweiche (AC- & Zeitbereich)

#### Polungsempfehlung nach Filterordnung

| Weichentyp | Flankensteilheit | Polung (`WF / MID / TW`) | Grund |
| :--- | :---: | :---: | :--- |
| `LR2` (2. Ordnung) | 12 dB/Okt. | `+ / − / +` **(zwingend)** | `180°` Gegenphase → unverpolt tiefe Auslöschung |
| `BW3` (3. Ordnung) | 18 dB/Okt. | `+ / − / +` (Standard) | Allpass 1. statt 2. Ordnung & geringere Welligkeit |
| `LR4` (4. Ordnung) | 24 dB/Okt. | `+ / + / +` | `360°` Phasendifferenz (gleichphasig) |

> **Kondensatorwahl in der Praxis:** In passiven Lautsprecherweichen arbeiten ausschließlich **ungepolte** (bipolare) Kondensatoren — für kleine/mittlere Werte und im Mittel-/Hochtonzweig idealerweise verlustarme **Folienkondensatoren (MKP)**, für sehr große Kapazitäten (z. B. ≥ 47–100 µF im Tieftonzweig oder Zobel-Glied) aus Platz-/Kostengründen ungepolte (bipolare) Tonfrequenz-Elkos.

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

### 4. Optimierung, Treiber-Fit & Extremwertsuche (`fit`, Feature `fitting`)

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

    // 1. Exaktes Impedanzminimum der Gesamtweiche (Brent-Verfeinerung in ln(f)):
    let z_min = min_total_impedance(xo, 20.0, 20_000.0, 240)?;
    println!("Z_min = {:.2} Ω @ {:.1} Hz", z_min.value, z_min.freq_hz);

    // 2. Treiber-Impedanzfit (5 Parameter) & Zobel-Tuning:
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
    println!("Zobel optimal: R_z = {:.2} Ω, C_z = {:.2} µF", zobel.r_ohm, zobel.c_farad * 1e6);

    // 3. Nachoptimierung der Weiche (Spulen fix, nur C und R):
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

### 5. Fehlerbehandlung (`LspError` & `LspResult`)

```rust
use filter_design_lsp::{
    FilterBand, FilterError, FilterFamily, LcFilter, LcTopology, LspError, TerminationSpec,
};

fn main() {
    let err = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        3, // LR unterstützt nur gerade Ordnungen
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        TerminationSpec::VoltageSource { load_ohm: 8.0 },
        LcTopology::TSeriesFirst,
    );

    if let Err(LspError::Dsp(FilterError::OddOrderNotSupported { family, order })) = err {
        println!("Erwarteter Fehler: {family} unterstützt keine Ordnung {order}");
    }
}
```

---

## Beispiele (`examples/`)

Alle 5 Beispiele nutzen [`cartesius`](https://crates.io/crates/cartesius) und unterstützen GUI-Fenster, `-- --browser`, `-- --save-html out.html` sowie `-- --save-svg out.svg`:

| Beispiel | Inhalt |
| :--- | :--- |
| `01_lc_losses_and_eseries` | 50-Ω-Chebyshev-I-LC-Bandpass: Ideal vs. E24-Normwerte vs. reale Verluste (S<sub>21</sub>, Durchlass-Zoom, \|Z<sub>in</sub>\|/S<sub>11</sub>, Bauteilverluste). |
| `02_second_order_crossover` | Reale 3-Wege-LR2-Weiche **2. Ordnung** (12 dB/Okt., E24 L-Topologie, 500 Hz / 3,2 kHz) mit zwingend verpoltem Mitteltöner. |
| `03_third_order_crossover` | Reale 3-Wege-Butterworth-Weiche **3. Ordnung** (18 dB/Okt., E24 T-Topologie, 500 Hz / 3,2 kHz) mit verpoltem Mitteltöner. |
| `04_fourth_order_three_way_speaker_crossover` | Reale 3-Wege-LR4-Weiche **4. Ordnung** (24 dB/Okt., 450 Hz / 3,5 kHz, 20 V<sub>rms</sub>) inkl. transienter 450-Hz-Burst-Ströme. |
| `05_chifit_driver_and_crossover_opt` *(Feature `fitting`)* | 5-Parameter-Treiber-Impedanzfit (±1σ), Nyquist-Zobel-Tuning und 3-Wege-L/C-Nachoptimierung ab E12-Startwerten. |

```bash
cargo run -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover
cargo run -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover -- --browser
cargo run -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt -- --save-html /tmp/opt.html
```

---

## Modulübersicht

| Modul | Verantwortung |
| :--- | :--- |
| `io` | `.frd`/`.zma`-Parser & Writer (`FrdCurve`, `ZmaCurve`, `ImpedanceMeasurement`), Log-Interpolation, `reconstruct_minimum_phase_deg`. |
| `lc` | `LcFilter`, Synthese (`VoltageSource` / `DoublyTerminated`, Typ B/C), `PiSection`/`pi_chain`, Notches, Baffle-Step, Bridged-T-Allpass, Skalierung, `RealInductor`/`RealCapacitor`, `ESeries` (inkl. `neighbors`/Paare), `LPadAttenuator`, `SpeakerDriverLoad` (inkl. `VoiceCoilHfModel`, `BassReflexPort`), `with_inductor_losses_scaled`, SPICE-Export (`spice`), Schaltbilder (`schematic`). |
| `sim` | AC-Zweig-Solver (`ac_branch`), parallele Mehrwege-Weiche elektrisch & akustisch (`crossover`, `DriverAcoustics`, `CrossoverPairAlignment`), Monte-Carlo-Toleranzanalyse (`monte_carlo`), FFT-Zeitbereich (`transient`). |
| `fit` *(Default-Feature `fitting`)* | LC-/Weichen-/SPL-Extremwertsuche (`extrema`), 5-/6-/7-Parameter-Treiber-Fit & Zobel-Tuning (`driver_id`), unbegrenzte/akustische Weichen-Optimierung & diskretes E-Reihen-Polishing (`crossover_opt`). |
| Re-Exports (`filter_design`) | `error`, `math`, `order`, `prototypes`, `transform`, `zpk` sowie `log_freq_grid` und `unwrap_phase_*`. |

---

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0** (siehe [`LICENSE-MIT`](LICENSE-MIT) und [`LICENSE-APACHE`](LICENSE-APACHE)).
