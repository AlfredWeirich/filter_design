# filter_design_measure

Akustische und elektrische **Lautsprecher- & Raummesstechnik** in reinem, sicherem Rust – ohne Audio-Treiber-Abhängigkeiten in [`filter_design`](../filter-design) oder [`filter_design_lsp`](../filter-design-lsp).

## Features

- **Stimuli (`stimulus`):** Exponentieller Sinus-Sweep nach Farina (`generate_log_sweep` inkl. inversem `-6 dB/Okt.`-Filter), Maximalfolgen (`generate_mls`, Ordnungen `4..=20`), deterministisches weißes und rosa Rauschen (`generate_white_noise`, `generate_pink_noise`).
- **Auswertung (`analysis`):**
  - Kirkeby-regularisierte Sweep-Entfaltung (`deconvolve_sweep`, `deconvolve_sweep_with_ref`) inkl. Klirranalyse (THD, $k_2$, $k_3$).
  - Schnelle Walsh-Hadamard-Entfaltung (FHT) für MLS (`deconvolve_mls`).
  - Welch-$H_1(f)$ & Kohärenz $\gamma^2(f)$ (`estimate_h1_welch`) mit automatischer Laufzeitausrichtung.
  - Kreuzkorrelations-Laufzeitbestimmung (`estimate_delay_samples`), quasi-reflexionsfreies Zeitfenster/Gating (`GateConfig`, `apply_time_gate`, `ir_to_frd`), Bruchteil-Oktav-Glättung (`smooth_fractional_octave_db`, `smooth_frd_fractional_octave`).
  - Zweikanal-Shunt-Impedanzmessung → `.zma` (`estimate_impedance_zma`).
- **Datei-I/O & Kalibrierung (`wav`, `calibration`):** Abhängigkeitsfreier RIFF/WAVE-Reader/-Writer (PCM 16/24/32, IEEE Float 32/64, `WAVE_FORMAT_EXTENSIBLE`) sowie REW-/ARTA-/UMIK-1-`.cal`-Parser (`MicCalibration::compensate_frd`).
- **Audio & Loopback (`audio`):** Pegelüberwachung/Clipping-Erkennung (`monitor_levels`, `ensure_no_clipping`), `SimulatedLoopbackBackend`, Loopback-Latenzkalibrierung (`calibrate_loopback_latency`) und optionales **`cpal`-Hardware-Backend** (`features = ["audio"]`).
- **Direkte Integration (`workflow`):** `ir_to_driver_acoustics`, `shunt_channels_to_measurements` sowie (Feature `fitting`) `fit_measured_driver_impedance`.

## Feature-Flags

| Feature | Standard | Bedeutung |
| :--- | :---: | :--- |
| *(default)* | ja | Reine Offline-Auswertung, WAV, `.cal`, `.frd`/`.zma`, `SimulatedLoopbackBackend`. |
| `audio` | nein | Aktiviert das optionale [`cpal`](https://crates.io/crates/cpal)-Hardware-Backend (`CpalDuplexBackend`, `list_audio_devices`). |
| `fitting` | nein | Aktiviert `fit_measured_driver_impedance` (`filter_design_lsp/fitting`). |
| `schematic` | nein | Aktiviert `filter_design_lsp/schematic`. |
| `serde` | nein | Aktiviert optionale `serde`-Unterstützung. |

## Schnellstart

```rust
use filter_design_measure::{
    SimulatedLoopbackBackend, calibrate_loopback_latency,
};

# fn main() -> filter_design_measure::MeasureResult<()> {
let mut backend = SimulatedLoopbackBackend::new(256, 0.8, 0.0, 42);
let cal = calibrate_loopback_latency(&mut backend, 48_000, -12.0)?;
assert_eq!(cal.latency_samples, 256);
# Ok(())
# }
```

## Lizenz

Dual-lizenziert unter **MIT** oder **Apache-2.0**.
