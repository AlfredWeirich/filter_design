//! Passive LC-Filtersynthese (geschlossene $g_k$-Formeln & Darlington/Fujisawa),
//! reale Bauteilverluste, IEC-E-Reihen, Lautsprecher-Treibermodelle, 2-/3-Wege-Weichen-Simulation
//! (AC & FFT-Zeitbereich), automatische Schaltbild-Generierung sowie `chifit`-Optimierung.
//!
//! Baut auf dem Basis-Crate [`filter_design`] auf und re-exportiert dessen analoge Filtertypen
//! und Hilfsfunktionen direkt auf Crate-Root.
//!
//! # Module
//! * [`lc`]: Passive LC-Abzweigsynthese (`VoltageSource` & `DoublyTerminated`), Darlington-/Fujisawa-Synthese, reale Bauteilverluste, E-Reihen, Treiber-Lastmodelle und Schaltbilder.
//! * [`sim`]: Zweistufiger AC-Netzwerk-Solver, parallele 2-/3-Wege-Lautsprecherweichen-Simulation und FFT-basierte transiente Stromsimulation.
//! * `fit` *(Default-Feature `fitting`)*: `chifit`-basierte Extremwertsuche, Treiber-Identifikation, Zobel-Tuning und Weichen-Nachoptimierung.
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
//! # fn main() -> filter_design_lsp::FilterResult<()> {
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

pub use filter_design::{self, error, math, order, prototypes, transform, zpk};

#[cfg(feature = "fitting")]
pub mod fit;
pub mod lc;
pub mod sim;

pub use filter_design::{
    BandEdgesSpec, BesselNorm, FilterBand, FilterError, FilterFamily, FilterMaskSpec,
    FilterResult, OrderEstimate, OrderFamily, log_freq_grid, unwrap_phase_deg, unwrap_phase_rad,
};
#[cfg(feature = "fitting")]
pub use fit::{
    CrossoverFitChannel, CrossoverOptConfig, CrossoverParam, DriverFitConfig, DriverFitResult,
    Extremum, ImpedanceChannel, ImpedanceMeasurement, OptimizedCrossover, ParamSelector,
    ResponseRipple, ZobelFitResult, find_max_over_freq, find_min_over_freq, find_ripple_over_freq,
    fit_driver_impedance, free_params, guess_driver_from_measurement, max_amp_current,
    max_component_current, max_component_loss, min_input_impedance, min_total_impedance,
    optimize_crossover, passband_ripple_db, sum_response_ripple, tune_zobel,
};
pub use lc::{
    DriverResonance, ESeries, LPadAttenuator, LadderStage, LcFilter, LcTopology, LoadModel,
    PassiveComponent, RealCapacitor, RealInductor, SpeakerDriverLoad, StagePlacement,
    TerminationSpec, TwoTerminal, format_si,
};
pub use sim::{
    BranchAcSnapshot, BranchTransientResult, ComponentAcState, ComponentKind, CrossoverAcSnapshot,
    CrossoverSweepResult, CrossoverTransientResult, CrossoverWay, MidrangeBandpassKind,
    MultiWayCrossover, Polarity, StageAcState, TransientConfig, design_midrange_bandpass_lc,
    log_chirp, simulate_branch_sweep, simulate_branch_transient, sine_burst, sine_wave,
    solve_branch_at_bus_hz, solve_branch_from_source_hz,
};

#[cfg(all(doctest, feature = "fitting"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
