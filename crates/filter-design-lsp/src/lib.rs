//! Passive LC-Filtersynthese (geschlossene $g_k$-Formeln & Darlington/Fujisawa),
//! reale Bauteilverluste, IEC-E-Reihen, Lautsprecher-Treibermodelle, 2-/3-Wege-Weichen-Simulation
//! (AC & FFT-Zeitbereich), automatische Schaltbild-Generierung sowie `chifit`-Optimierung.
//!
//! Baut auf dem Basis-Crate [`filter_design`] auf und re-exportiert dessen analoge Filtertypen
//! und Hilfsfunktionen direkt auf Crate-Root.
//!
//! # Module
//! * [`io`]: Parser, Writer, Log-Interpolation und minimalphasige Phasenrekonstruktion für `.frd`/`.zma`-Messdaten.
//! * [`lc`]: Passive LC-Abzweigsynthese (`VoltageSource` & `DoublyTerminated`), Darlington-/Fujisawa-Synthese, geradzahlige Cauer-/Chebyshev-II-Filter (Typ B/C), Pi-Ketten, Saug-/Sperrkreise, Baffle-Step, Bridged-T-Allpass, reale Bauteilverluste, E-Reihen, Treiber-Lastmodelle (inkl. Leach/EddyLr2/Bassreflex), SPICE-Export (`.cir`) und Schaltbilder.
//! * [`sim`]: Zweistufiger AC-Netzwerk-Solver, parallele 2-/3-Wege-Lautsprecherweichen-Simulation (elektrisch & akustisch inkl. Abstrahlwinkel/Reverse-Null), deterministische Monte-Carlo-Toleranzanalyse und FFT-basierte transiente Stromsimulation.
//! * `fit` *(Default-Feature `fitting`)*: `chifit`-basierte Extremwertsuche, 5-/6-/7-Parameter-Treiber-Identifikation, Zobel-Tuning, unbegrenzte/akustische Weichen-Optimierung und diskretes E-Reihen-Polishing.
//! * Re-Exports aus [`filter_design`]: [`error`], [`math`], [`order`], [`prototypes`], [`transform`], [`zpk`].
//!
//! # Schnellstart: Reales passives LC-Filter mit E24-Rundung & Energieerhaltung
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
