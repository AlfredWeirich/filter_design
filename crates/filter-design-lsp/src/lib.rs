//! Passive LC filter synthesis (closed-form $g_k$ formulas and Darlington/Fujisawa),
//! real component losses, IEC E-series, loudspeaker driver models, 2-/3-way crossover
//! simulation (AC and FFT-based time domain), automatic schematic generation and
//! `chifit`-based optimization.
//!
//! Builds on the base crate [`filter_design`] and re-exports its analog filter types and
//! helper functions directly at the crate root.
//!
//! # Modules
//! * [`io`]: parsers, writers, log interpolation and minimum-phase reconstruction for `.frd`/`.zma` measurement data.
//! * [`lc`]: passive LC ladder synthesis (`VoltageSource` and `DoublyTerminated`), Darlington/Fujisawa synthesis, even-order Cauer/Chebyshev-II filters (type B/C), pi chains, notch/trap circuits, baffle step, bridged-T all-pass, real component losses, E-series, driver load models (incl. Leach/EddyLr2/bass reflex), SPICE export (`.cir`) and schematics.
//! * [`sim`]: two-stage AC network solver, parallel 2-/3-way loudspeaker crossover simulation (electrical and acoustic, incl. off-axis angle and reverse null), deterministic Monte-Carlo tolerance analysis and FFT-based transient current simulation.
//! * `fit` *(default feature `fitting`)*: `chifit`-based extremum search, 5-/6-/7-parameter driver identification, Zobel tuning, unconstrained/acoustic crossover optimization and discrete E-series polishing.
//! * Re-exports from [`filter_design`]: [`error`], [`math`], [`order`], [`prototypes`], [`transform`], [`zpk`].
//!
//! # Features
//! * `fitting` *(default)*: enables the `fit` module (requires `chifit`).
//! * `schematic` *(default)*: enables schematic generation.
//!
//! # Quick start: real passive LC filter with E24 rounding and energy conservation
//!
//! ```rust
//! use filter_design_lsp::{
//!     ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec,
//! };
//! use num_complex::Complex64;
//!
//! # fn main() -> filter_design_lsp::LspResult<()> {
//! let filter = LcFilter::design(
//!     FilterFamily::Butterworth,
//!     3,
//!     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
//!     TerminationSpec::VoltageSource { load_ohm: 8.0 },
//!     LcTopology::TSeriesFirst,
//! )?
//! .quantized(ESeries::E24)?
//! .with_inductor_losses(0.35, Some(40.0))?
//! .with_capacitor_losses(0.03, 0.001)?;
//!
//! let snap = filter.simulate_ac_hz(500.0, Complex64::new(10.0, 0.0))?;
//! let p_sum = snap.p_load_watts + snap.p_loss_components_watts;
//! assert!((snap.p_in_watts - p_sum).abs() / snap.p_in_watts < 1e-11);
//! # Ok(())
//! # }
//! ```

pub use filter_design::{self, math, order, prototypes, transform, zpk};

pub mod error;
#[cfg(feature = "fitting")]
pub mod fit;
pub mod io;
pub mod lc;
pub mod sim;

pub use error::{LspError, LspResult};
pub use filter_design::{
    BandEdgesSpec, BesselNorm, FilterBand, FilterError, FilterFamily, FilterMaskSpec,
    FilterResult, MAX_BESSEL_ORDER, OrderEstimate, OrderFamily, log_freq_grid, mag_to_db,
    unwrap_phase_deg, unwrap_phase_rad,
};
#[cfg(feature = "fitting")]
pub use fit::{
    CrossoverAcousticOptConfig, CrossoverFitChannel, CrossoverOptConfig, CrossoverParam,
    DriverFitConfig, DriverFitResult, DriverHfFitKind, ESeriesPolishConfig, ESeriesPolishResult,
    ExtendedDriverFitResult, Extremum, ImpedanceChannel, OptimizedCrossover, ParamSelector,
    ResponseRipple, ZobelFitResult, acoustic_spl_ripple, find_max_over_freq, find_min_over_freq,
    find_ripple_over_freq, fit_driver_impedance, fit_driver_impedance_model, fit_driver_zma,
    free_params, guess_driver_from_measurement, guess_driver_model_from_measurement,
    max_amp_current, max_component_current, max_component_loss, min_input_impedance,
    min_total_impedance, optimize_crossover, optimize_crossover_acoustic, passband_ripple_db,
    polish_acoustic_on_eseries, polish_on_eseries, polish_on_eseries_with_config,
    sum_response_ripple, tune_zobel,
};
pub use io::{
    FrdCurve, FrdPoint, ImpedanceMeasurement, ZmaCurve, ZmaPoint, reconstruct_minimum_phase_deg,
};
pub use lc::{
    BassReflexPort, BridgedTRef, DriverResonance, ESeries, EvenOrderPrototypeMode, LPadAttenuator,
    LadderStage, LcFilter, LcTopology, LoadModel, MAX_LC_ORDER, ParallelCapPair, PassiveComponent,
    PiSection, RealCapacitor, RealInductor, SpeakerDriverLoad, StagePlacement, TerminationSpec,
    TwoTerminal, VoiceCoilHfModel, format_si, synthesize_normalized_lowpass_with_mode,
    transformed_prototype_zpk,
};
pub use sim::{
    BandEnvelope, BranchAcSnapshot, BranchTransientResult, ComponentAcState, ComponentKind,
    ComponentSensitivity, CrossoverAcSnapshot, CrossoverPairAlignment, CrossoverSweepResult,
    CrossoverTransientResult, CrossoverWay, DriverAcoustics, DriverResponse, MidrangeBandpassKind,
    MonteCarloConfig, MonteCarloResult, MultiWayCrossover, Polarity, SPEED_OF_SOUND_MPS,
    SPL_REF_VOLTAGE_RMS, ScalarStats, StageAcState, ToleranceDistribution, ToleranceSpec,
    TransientConfig, design_midrange_bandpass_lc, log_chirp, run_monte_carlo,
    simulate_branch_sweep, simulate_branch_transient, sine_burst, sine_wave,
    solve_branch_at_bus_hz, solve_branch_from_source_hz,
};

#[cfg(all(doctest, feature = "fitting", feature = "schematic"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
