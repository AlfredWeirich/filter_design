# filter_design (Workspace)

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)

Cargo-Workspace für Entwurf, Analyse, Simulation und nichtlineare Optimierung **analoger Filter**, **digitaler IIR- und FIR-Filter** sowie **realer verlustbehafteter passiver LC-Filter und Lautsprecherweichen** in reinem, sicherem Rust – ohne C-/Fortran-Abhängigkeiten.

---

## Die drei Crates

| Crate (crates.io) | Pfad | Inhalt & Default-Features | README |
| :--- | :--- | :--- | :--- |
| **`filter_design`** | `crates/filter-design` | Analoge ZPK-Prototypen (6 Familien), `*ord` inkl. `besselord`, `TF`/`ZPK`/`SOS`-Konverter, `freqs`/`freqz`/Impuls-/Sprungantworten, RBJ-Cookbook & `iirnotch`/`iirpeak`/`iircomb`, digitale IIR (`SosFilter`, `SosPairing`, `StreamingSos` `f64`/`f32`, `filtfilt` inkl. `PadType` & `Gust`), linearphasige & optimale FIR (`FirFilter`, `FirSymmetry`, 10 Fenster, `kaiserord`, `firls`, `remez`, `remezord`, `minimum_phase`, `freqz_fft`, `StreamingFir` `f64`/`f32`, `FirConvolver`), Multirate (`PolyphaseFir`, `upfirdn`, `resample_poly`, `decimate_*`), `no_std` + `alloc` (`default = ["std"]`), optionales `serde`. Optional (`features = ["fitting"]`): Brent-Extremwertsuche & parametrisches EQ-Fitting v2 (unbegrenzt, gemischte Topologien). | [crates/filter-design/README.md](crates/filter-design/README.md) |
| **`filter_design_lsp`** | `crates/filter-design-lsp` | Passive LC-Abzweigsynthese (Darlington/Fujisawa, geradzahlige Cauer/Chebyshev-II Typ B/C, T/Pi, `PiSection`/`pi_chain`/`cascade_coupled`, Saug-/Sperrkreise, Baffle-Step, Bridged-T-Allpass, E6..E96 inkl. `C1 \|\| C2`, Verluste inkl. `with_inductor_losses_scaled`), `.frd`/`.zma`-I/O inkl. Minimalphasen-Rekonstruktion, Lautsprecher-Treibermodelle (Leach, `EddyLr2`, Bassreflex), Zobel/L-Pad, 2-/3-Wege-Weichensimulation (elektrisch & akustisch inkl. Abstrahlwinkel/Reverse-Null, Monte-Carlo-Toleranzanalyse, FFT-Zeitbereich mit Bluestein-FFT), LTspice-/ngspice-`.cir`-Export (`to_spice_netlist`), automatische Schaltbilder (ASCII/SVG/`RawImage`, Feature `schematic`) und `chifit`-Optimierung (5-/6-/7-Parameter-`.zma`-Fit, unbegrenzter & akustischer Weichen-Optimierer, diskretes E-Reihen-Polishing, `default = ["fitting", "schematic"]`). Re-exportiert die benötigten Typen aus `filter_design`. | [crates/filter-design-lsp/README.md](crates/filter-design-lsp/README.md) |
| **`filter_design_measure`** | `crates/filter-design-measure` | Akustische & elektrische Messtechnik (`default = []`): Farina-Log-Sweep inkl. inversem Filter & THD/$k_2$/$k_3$, MLS (`4..=20`, FHT), weißes/rosa Rauschen, Welch-$H_1(f)$ & Kohärenz, quasi-reflexionsfreies Gating, Bruchteil-Oktav-Glättung, Shunt-Impedanz → `.zma`, WAV-I/O, `.cal`-Kompensation, Loopback-Latenzkalibrierung, optionales `cpal`-Backend (`audio`) und direkte `filter_design_lsp`-Integration (`fitting`). | [crates/filter-design-measure/README.md](crates/filter-design-measure/README.md) |

---

## Schnellinstallation

```toml
[dependencies]
# Nur digitales & analoges Filterdesign (schlank, ohne chifit):
filter_design = "0.4"

# Digitales Filterdesign inkl. EQ-Fitting & Brent-Extremwertsuche:
# filter_design = { version = "0.4", features = ["fitting"] }

# Passive LC-Filter, Schaltbilder & 2-/3-Wege-Lautsprecherweichen (inkl. chifit):
filter_design_lsp = "0.3"

# Akustische & elektrische Messtechnik (optional mit Soundkarten-I/O via `audio`):
# filter_design_measure = { version = "0.1", features = ["audio", "fitting"] }
```

---

## Alle Beispiele (`examples/`)

Alle 8 Beispiele nutzen [`cartesius`](https://crates.io/crates/cartesius) (GUI, `-- --browser`, `-- --save-html out.html`; LC-Beispiele zusätzlich `-- --save-svg out.svg`).

### `filter_design`
- `01_prototype_comparison` — Vergleich aller 6 Filterfamilien (N = 4, f<sub>c</sub> = 1 kHz)
- `02_band_transforms_and_filtfilt` — Maskenentwurf (`*ord`) für LP/HP/BP/BS & EKG-Testsignal (`StreamingSos` vs. `filtfilt`)
- `03_fir_windowed_sinc` — Linearphasige FIR-Filter (Fenstervergleich, Kaiser-Maskenentwurf, Gruppenlaufzeit & Pulsvergleich)

### `filter_design_lsp`
- `01_lc_losses_and_eseries` — 50-Ω-Chebyshev-I-LC-Bandpass (Ideal vs. E24 vs. Verluste)
- `02_second_order_crossover` — Reale 3-Wege-LR2-Weiche **2. Ordnung** (12 dB/Okt., Mitteltöner verpolt)
- `03_third_order_crossover` — Reale 3-Wege-Butterworth-Weiche **3. Ordnung** (18 dB/Okt., T-Topologie, Mitteltöner verpolt)
- `04_fourth_order_three_way_speaker_crossover` — Reale 3-Wege-LR4-Weiche **4. Ordnung** (24 dB/Okt.) inkl. transienter Burst-Ströme
- `05_chifit_driver_and_crossover_opt` *(Feature `fitting`)* — 5-Parameter-Treiberfit, Zobel-Tuning & 3-Wege-Nachoptimierung

```bash
cargo run -p filter_design --example 03_fir_windowed_sinc
cargo run -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover
cargo run -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt -- --browser
```

---

## Veröffentlichen auf crates.io

Wegen der Workspace-Abhängigkeit muss zuerst das Basis-Crate veröffentlicht werden:

```bash
cargo publish -p filter_design
cargo publish -p filter_design_lsp
```

---

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0** (siehe [`LICENSE-MIT`](LICENSE-MIT) und [`LICENSE-APACHE`](LICENSE-APACHE)).
