# filter_design (Workspace)

![Filter Design Dashboard](https://raw.githubusercontent.com/AlfredWeirich/filter_design/master/assets/Filter.png)
<sub><em>(created with Cartesius and Chifit)</em></sub>

[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)

Cargo-Workspace für Entwurf, Analyse, Simulation und nichtlineare Optimierung **analoger Filter**, **digitaler IIR- und FIR-Filter** sowie **realer verlustbehafteter passiver LC-Filter und Lautsprecherweichen** in reinem, sicherem Rust – ohne C-/Fortran-Abhängigkeiten.

---

## Die zwei Crates

| Crate (crates.io) | Pfad | Inhalt & Default-Features | README |
| :--- | :--- | :--- | :--- |
| **`filter-design`** | `crates/filter-design` | Analoge ZPK-Prototypen (6 Familien), `*ord`-Ordnungsschätzung, Frequenztransformationen, digitale IIR (`SosFilter`, `StreamingSos`, `filtfilt`), linearphasige FIR (`FirFilter`, `FirWindow`, `kaiserord`, `StreamingFir`), `log_freq_grid`. Optional (`features = ["fitting"]`): Brent-Extremwertsuche & parametrisches EQ-Fitting. | [crates/filter-design/README.md](crates/filter-design/README.md) |
| **`filter-design-lsp`** | `crates/filter-design-lsp` | Passive LC-Abzweigsynthese (Darlington/Fujisawa, T/Pi, E6..E96, Verluste), Lautsprecher-Treibermodelle, Zobel/L-Pad, 2-/3-Wege-Weichensimulation (AC & FFT-Zeitbereich), automatische Schaltbilder (ASCII/SVG/`RawImage`) und `chifit`-Optimierung (`default = ["fitting"]`). Re-exportiert die benötigten Typen aus `filter-design`. | [crates/filter-design-lsp/README.md](crates/filter-design-lsp/README.md) |

---

## Schnellinstallation

```toml
[dependencies]
# Nur digitales & analoges Filterdesign (schlank, ohne chifit):
filter-design = "0.2"

# Digitales Filterdesign inkl. EQ-Fitting & Brent-Extremwertsuche:
# filter-design = { version = "0.2", features = ["fitting"] }

# Passive LC-Filter, Schaltbilder & 2-/3-Wege-Lautsprecherweichen (inkl. chifit):
filter-design-lsp = "0.2"
```

---

## Alle Beispiele (`examples/`)

Alle 8 Beispiele nutzen [`cartesius`](https://crates.io/crates/cartesius) (GUI, `-- --browser`, `-- --save-html out.html`; LC-Beispiele zusätzlich `-- --save-svg out.svg`).

### `filter-design`
- `01_prototype_comparison` — Vergleich aller 6 Filterfamilien (N = 4, f<sub>c</sub> = 1 kHz)
- `02_band_transforms_and_filtfilt` — Maskenentwurf (`*ord`) für LP/HP/BP/BS & EKG-Testsignal (`StreamingSos` vs. `filtfilt`)
- `03_fir_windowed_sinc` — Linearphasige FIR-Filter (Fenstervergleich, Kaiser-Maskenentwurf, Gruppenlaufzeit & Pulsvergleich)

### `filter-design-lsp`
- `01_lc_losses_and_eseries` — 50-Ω-Chebyshev-I-LC-Bandpass (Ideal vs. E24 vs. Verluste)
- `02_second_order_crossover` — Reale 3-Wege-LR2-Weiche **2. Ordnung** (12 dB/Okt., Mitteltöner verpolt)
- `03_third_order_crossover` — Reale 3-Wege-Butterworth-Weiche **3. Ordnung** (18 dB/Okt., T-Topologie, Mitteltöner verpolt)
- `04_fourth_order_three_way_speaker_crossover` — Reale 3-Wege-LR4-Weiche **4. Ordnung** (24 dB/Okt.) inkl. transienter Burst-Ströme
- `05_chifit_driver_and_crossover_opt` *(Feature `fitting`)* — 5-Parameter-Treiberfit, Zobel-Tuning & 3-Wege-Nachoptimierung

```bash
cargo run -p filter-design --example 03_fir_windowed_sinc
cargo run -p filter-design-lsp --example 04_fourth_order_three_way_speaker_crossover
cargo run -p filter-design-lsp --example 05_chifit_driver_and_crossover_opt -- --browser
```

---

## Veröffentlichen auf crates.io

Wegen der Workspace-Abhängigkeit muss zuerst das Basis-Crate veröffentlicht werden:

```bash
cargo publish -p filter-design
cargo publish -p filter-design-lsp
```

---

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0** (siehe [`LICENSE-MIT`](LICENSE-MIT) und [`LICENSE-APACHE`](LICENSE-APACHE)).
