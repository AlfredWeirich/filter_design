# filter_design_measure

Acoustic and electrical **loudspeaker & room measurement** in pure, safe Rust — with no audio driver dependencies in [`filter_design`](../filter-design) or [`filter_design_lsp`](../filter-design-lsp).

## Features

- **Stimuli (`stimulus`):** Farina exponential sine sweep (`generate_log_sweep`, including the inverse `-6 dB/oct` filter), maximum-length sequences (`generate_mls`, orders `4..=20`), deterministic white and pink noise (`generate_white_noise`, `generate_pink_noise`).
- **Analysis (`analysis`):**
  - Kirkeby-regularised sweep deconvolution (`deconvolve_sweep`, `deconvolve_sweep_with_ref`), including harmonic distortion analysis (THD, $k_2$, $k_3$).
  - Fast Walsh-Hadamard deconvolution (FHT) for MLS (`deconvolve_mls`).
  - Welch $H_1(f)$ & coherence $\gamma^2(f)$ (`estimate_h1_welch`) with automatic delay alignment.
  - Cross-correlation delay estimation (`estimate_delay_samples`), quasi-anechoic time windowing/gating (`GateConfig`, `apply_time_gate`, `ir_to_frd`), fractional-octave smoothing (`smooth_fractional_octave_db`, `smooth_frd_fractional_octave`).
  - Two-channel shunt impedance measurement → `.zma` (`estimate_impedance_zma`).
- **File I/O & Calibration (`wav`, `calibration`):** Dependency-free RIFF/WAVE reader/writer (PCM 16/24/32, IEEE float 32/64, `WAVE_FORMAT_EXTENSIBLE`) as well as REW/ARTA/UMIK-1 `.cal` parser (`MicCalibration::compensate_frd`).
- **Audio & Loopback (`audio`):** Level monitoring / clipping detection (`monitor_levels`, `ensure_no_clipping`), `SimulatedLoopbackBackend`, loopback latency calibration (`calibrate_loopback_latency`), and optional **`cpal` hardware backend** (`features = ["audio"]`).
- **Direct Integration (`workflow`):** `ir_to_driver_acoustics`, `shunt_channels_to_measurements`, and (feature `fitting`) `fit_measured_driver_impedance`.

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| *(default)* | yes | Pure offline analysis, WAV, `.cal`, `.frd`/`.zma`, `SimulatedLoopbackBackend`. |
| `audio` | no | Enables the optional [`cpal`](https://crates.io/crates/cpal) hardware backend (`CpalDuplexBackend`, `list_audio_devices`). |
| `fitting` | no | Enables `fit_measured_driver_impedance` (`filter_design_lsp/fitting`). |
| `schematic` | no | Enables `filter_design_lsp/schematic`. |
| `serde` | no | Enables optional `serde` support. |

## Quick Start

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

## License

Dual-licensed under **MIT** or **Apache-2.0**.
