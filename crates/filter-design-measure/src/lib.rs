//! Akustische und elektrische Lautsprecher- & Raummesstechnik in reinem, sicherem Rust.
//!
//! Ergänzt [`filter_design`] und [`filter_design_lsp`] als eigenständiges Crate ohne
//! Audio-Treiber-Abhängigkeiten in den Basis-Crates.
//!
//! # Module
//! * [`error`]: Fehlertyp [`MeasureError`] und [`MeasureResult`].
//! * [`stimulus`]: Farina-Log-Sweep inkl. inversem Filter, MLS (`4..=20`), weißes und rosa Rauschen.
//! * [`analysis`]: Sweep-Entfaltung (inkl. THD/$k_2$/$k_3$), MLS-FHT, Welch-$H_1(f)$ & Kohärenz,
//!   Zeitfensterung/Gating, Bruchteil-Oktav-Glättung, Laufzeitschätzung und Shunt-Impedanzmessung.
//! * [`wav`]: Abhängigkeitsfreier RIFF/WAVE-Reader/-Writer (PCM 16/24/32, IEEE Float 32/64).
//! * [`calibration`]: Mikrofon-Kalibrierdateien (`.cal`, REW / ARTA / UMIK-1).
//! * [`audio`]: Pegelüberwachung, Clipping-Erkennung, Loopback-Kalibrierung, Offline-Simulation
//!   und optionales `cpal`-Backend (Feature `audio`).
//! * [`workflow`]: Direkte Übergabe an `DriverAcoustics`, `ZmaCurve` und (Feature `fitting`) `fit_driver_zma`.
//!
//! # Schnellstart: Log-Sweep erzeugen & Loopback-Latenz kalibrieren
//!
//! ```rust
//! use filter_design_measure::{
//!     SimulatedLoopbackBackend, calibrate_loopback_latency,
//! };
//!
//! # fn main() -> filter_design_measure::MeasureResult<()> {
//! let mut backend = SimulatedLoopbackBackend::new(256, 0.8, 0.0, 42);
//! let cal = calibrate_loopback_latency(&mut backend, 48_000, -12.0)?;
//! assert_eq!(cal.latency_samples, 256);
//! # Ok(())
//! # }
//! ```

pub mod analysis;
pub mod audio;
pub mod calibration;
pub mod error;
pub mod stimulus;
pub mod wav;
pub mod workflow;

pub use analysis::{
    DelayEstimate, GateConfig, H1Spectrum, HarmonicDistortionCurve, ImpulseResponse,
    ImpedanceRigConfig, ImpedanceWiring, SweepAnalysisResult, SweepDeconvConfig, WelchConfig,
    apply_time_gate, deconvolve_mls, deconvolve_sweep, deconvolve_sweep_with_ref,
    estimate_delay_samples, estimate_h1_welch, estimate_impedance_zma, ir_to_frd,
    smooth_fractional_octave_db, smooth_frd_fractional_octave,
};
#[cfg(feature = "audio")]
pub use audio::{AudioDeviceInfo, CpalDuplexBackend, list_audio_devices};
pub use audio::{
    DuplexAudioBackend, DuplexCaptureConfig, DuplexCaptureResult, LevelMetrics,
    LoopbackCalibration, SimulatedLoopbackBackend, calibrate_loopback_latency, ensure_no_clipping,
    monitor_levels,
};
pub use calibration::MicCalibration;
pub use error::{MeasureError, MeasureResult};
pub use stimulus::{
    FadeWindow, LogSweep, LogSweepConfig, MlsSequence, NoiseConfig, amplitude_to_dbfs,
    apply_fade_in_out, dbfs_to_amplitude, generate_log_sweep, generate_mls, generate_pink_noise,
    generate_white_noise,
};
pub use wav::{WavData, WavSampleFormat, read_wav_bytes, read_wav_file, write_wav_bytes, write_wav_file};
#[cfg(feature = "fitting")]
pub use workflow::fit_measured_driver_impedance;
pub use workflow::{ir_to_driver_acoustics, shunt_channels_to_measurements};
