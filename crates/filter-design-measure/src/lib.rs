//! Acoustic and electrical loudspeaker and room measurement in pure, safe Rust.
//!
//! Complements [`filter_design`] and [`filter_design_lsp`] as a standalone crate so that the
//! base crates need no audio driver dependencies.
//!
//! # Modules
//! * [`error`]: error type [`MeasureError`] and [`MeasureResult`].
//! * [`stimulus`]: Farina log sweep incl. inverse filter, MLS (`4..=20`), white and pink noise.
//! * [`analysis`]: sweep deconvolution (incl. THD / $k_2$ / $k_3$), MLS FHT, Welch $H_1(f)$ and
//!   coherence, time gating, fractional-octave smoothing, delay estimation and shunt impedance
//!   measurement.
//! * [`wav`]: dependency-free RIFF/WAVE reader / writer (PCM 16/24/32, IEEE float 32/64).
//! * [`calibration`]: microphone calibration files (`.cal`, REW / ARTA / UMIK-1).
//! * [`audio`]: level monitoring, clipping detection, loopback calibration, offline simulation
//!   and the optional `cpal` backend (feature `audio`).
//! * [`workflow`]: direct hand-over to `DriverAcoustics`, `ZmaCurve` and (feature `fitting`)
//!   `fit_driver_zma`.
//!
//! # Quick start: calibrate the loopback latency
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

#[cfg(all(doctest, feature = "audio"))]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
