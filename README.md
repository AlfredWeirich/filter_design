# filter_design

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/filter_design.svg)](https://crates.io/crates/filter_design)
[![Docs.rs](https://docs.rs/filter_design/badge.svg)](https://docs.rs/filter_design)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)

Entwurf, Analyse, Simulation und nichtlineare Optimierung **digitaler IIR-Filter** und **realer verlustbehafteter passiver LC-Filter** in reinem, sicherem Rust – ohne C-/Fortran-Abhängigkeiten.

Von den normierten analogen Tiefpass-Prototypen (Ω<sub>c</sub> = 1 rad/s) über die bilineare SOS-Pipeline bis hin zur realen **3-Wege-Lautsprecher-Frequenzweiche** inklusive Bauteilströmen, Verlustleistungen, Treiber-Identifikation (`chifit`) und interaktiven `cartesius`-Dashboards.

---

## Features

- **6 klassische Filterfamilien:** Butterworth, Chebyshev Typ I, Chebyshev Typ II (invers), Elliptisch (Cauer), Bessel-Thomson (`Cutoff3dB`, `GroupDelay`, `Phase`) und Linkwitz-Riley (`LR2`, `LR4`, `LR6`, `LR8`, …).
- **Alle Frequenzbänder:** Tiefpass (`LP`), Hochpass (`HP`), Bandpass (`BP`), Bandsperre/Notch (`BS`) sowie Allpass 1. und 2. Ordnung.
- **Automatische Ordnungsbestimmung (`*ord`):** `buttord`, `cheb1ord`, `cheb2ord`, `ellipord` für analoge und vorgewarpte digitale Toleranzmasken.
- **Digitale IIR-Pipeline:** Bilineare Transformation, `zpk2sos` mit Pol-Nullstellen-Paarung und Gain-Verteilung, `Biquad`, `SosFilter`, kausales Echtzeit-`StreamingSos` (*Direct Form II Transposed*) sowie allokationsarmes, nullphasiges `filtfilt` (`FiltfiltScratch`).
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
- **Interaktive Visualisierung in `examples/`:** 7 fertige [`cartesius`](https://crates.io/crates/cartesius)-Dashboards mit nativem GUI-Fenster, Browser-Export (`--browser`), HTML-Export (`--save-html`) und SVG-Schaltplan (`--save-svg`).

---

## Architektur

```mermaid
flowchart TD
    Spec["Spezifikation (Ordnung N oder Toleranzmaske *ord)"] --> Proto["Analoge Prototypen (Ωc = 1 rad/s)<br/>Butterworth | Chebyshev I/II | Elliptisch | Bessel | Linkwitz-Riley"]
    Proto --> Transform["Frequenztransformation<br/>LP | HP | BP | BS | Allpass"]
    Transform --> Bilinear["Bilineare Transformation → zpk2sos"]
    Bilinear --> Digital["Digitale Verarbeitung<br/>StreamingSos (DF-II-T) & filtfilt"]

    Proto --> LcSynth["LC-Synthese (g_k & Darlington/Fujisawa)<br/>VoltageSource & DoublyTerminated"]
    LcSynth --> RealLc["Skalierung, E6..E96, Verluste,<br/>L-Pad, Zobel & SpeakerDriverLoad"]
    RealLc --> Sim["AC- & FFT-Transient-Solver<br/>3-Wege-Weiche: Ströme, Z_in, P_loss"]
    Sim <-->|"Feature: fitting (chifit)"| Fit["Treiber-Fit, Zobel-Tuning,<br/>Weichen-Optimierung & Brent-Extrema"]
    Digital --> Examples["examples/ (cartesius Dashboards)"]
    Fit --> Examples
```

---

## Installation & Feature-Flags

In `Cargo.toml` einbinden (benötigt **Rust Edition 2024**):

```toml
[dependencies]
# Vollumfang inkl. chifit-Optimierung und Brent-Extremwertsuche:
filter_design = "0.2"

# Minimaler Build ohne chifit (DSP, LC-Synthese & Simulation):
# filter_design = { version = "0.2", default-features = false }
```

| Feature | Standard | Bedeutung |
| :--- | :---: | :--- |
| `fitting` | ja | Aktiviert das Modul `fit` und die optionale Abhängigkeit [`chifit`](https://crates.io/crates/chifit). |

---

## Schnellstart

### 1. Digitales IIR-Filter aus Toleranzmaske & nullphasiges `filtfilt`

```rust
use filter_design::{BandEdgesSpec, FilterMaskSpec, OrderFamily, SosFilter};

fn main() -> filter_design::FilterResult<()> {
    let spec = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_200.0,
            stop_hz: 1_800.0,
        },
        gpass_db: 0.5,
        gstop_db: 45.0,
        sample_rate_hz: Some(48_000.0),
    };

    let (est, sos) = SosFilter::design_from_mask(OrderFamily::Elliptic, &spec)?;
    println!("Minimale Ordnung: N = {}", est.order);

    let signal: Vec<f64> = (0..256).map(|n| (n as f64 * 0.05).sin()).collect();
    let zero_phase = sos.filtfilt(&signal)?;
    assert_eq!(zero_phase.len(), signal.len());
    Ok(())
}
```

### 2. Reales passives LC-Filter mit E24-Rundung & Verlusten

```rust
use filter_design::{
    ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec,
};
use num_complex::Complex64;

fn main() -> filter_design::FilterResult<()> {
    let lp = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Lowpass { cutoff_hz: 1_000.0 },
        TerminationSpec::VoltageSource { load_ohm: 8.0 },
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.35, Some(40.0))?
    .with_capacitor_losses(0.03, 0.001)?;

    let snap = lp.simulate_ac_hz(500.0, Complex64::new(10.0, 0.0))?;
    println!(
        "P_in = {:.2} W | P_load = {:.2} W | P_loss = {:.2} W",
        snap.p_in_watts, snap.p_load_watts, snap.p_loss_components_watts
    );
    Ok(())
}
```

### 3. Extremwertsuche mit `chifit` (Feature `fitting`)

```rust
#[cfg(feature = "fitting")]
fn demo() -> filter_design::FilterResult<()> {
    use filter_design::find_min_over_freq;

    let ext = find_min_over_freq(|f| (f - 440.0).powi(2) + 2.5, 100.0, 1_000.0, 25)?;
    println!("Minimum bei {:.4} Hz: {:.6}", ext.freq_hz, ext.value);
    Ok(())
}
```

---

## Beispiele (`examples/`)

Alle 7 Beispiele nutzen [`cartesius`](https://crates.io/crates/cartesius) und unterstützen drei Ausgabemodi (LC-Beispiele zusätzlich `-- --save-svg out.svg`):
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
| `digital` | `bilinear_zpk`, `zpk2sos`, `Biquad`, `SosFilter`, `StreamingSos`, `filtfilt`. |
| `lc` | `LcFilter`, Synthese (`VoltageSource` / `DoublyTerminated`), Skalierung, `RealInductor`/`RealCapacitor`, `ESeries`, `LPadAttenuator`, `SpeakerDriverLoad`. |
| `sim` | AC-Zweig-Solver (`ac_branch`), parallele Mehrwege-Weiche (`crossover`), FFT-Zeitbereich (`transient`), `log_freq_grid`. |
| `fit` *(Feature `fitting`)* | Brent-Extremwertsuche (`extrema`), Treiber-Fit & Zobel-Tuning (`driver_id`), Weichen-Optimierung (`crossover_opt`), EQ-Fitting (`eq_fit`). |

---

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0** (siehe [`LICENSE-MIT`](LICENSE-MIT) und [`LICENSE-APACHE`](LICENSE-APACHE)).
