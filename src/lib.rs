//! Entwurf, Analyse, Simulation und Optimierung analoger Filter, digitaler IIR-/FIR-Filter
//! und realer passiver LC-Filter.
//!
//! # Module (Phase 1 bis 8)
//! * [`error`]: Domänenspezifische Fehlertypen ([`FilterError`], [`FilterResult`]) auf Basis von `thiserror`.
//! * [`math`]: Elliptische Integrale, Jacobi-elliptische Funktionen sowie Polynomarithmetik mit Aberth-Ehrlich-Wurzelsuche.
//! * [`zpk`]: Nullstellen-Polstellen-Verstärkungs-Darstellungen ([`AnalogZpk`], [`DigitalZpk`]), analytische Gruppenlaufzeit und Phasen-Unwrapping.
//! * [`prototypes`]: Normierte analoge Tiefpass-Prototypen (Butterworth, Chebyshev I/II, Elliptisch/Cauer, Bessel-Thomson, Linkwitz-Riley).
//! * [`transform`]: Analoge Frequenztransformationen (`LP`, `HP`, `BP`, `BS`) und Allpass-Phasenkorrekturglieder.
//! * [`order`]: Automatische Filterordnungsbestimmung (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`) analog und digital (vorgewarpt).
//! * [`digital`]: Digitale IIR-Filter (bilineare Transformation, `zpk2sos`, [`SosFilter`], [`StreamingSos`], `filtfilt`) und linearphasige FIR-Filter ([`FirFilter`], [`FirWindow`], [`kaiserord`], [`StreamingFir`]).
//! * [`lc`]: Passive LC-Abzweigsynthese (`VoltageSource` & `DoublyTerminated`), Darlington-/Fujisawa-Synthese, reale Bauteilverluste, E-Reihen und Treiber-Lastmodelle.
//! * [`sim`]: Zweistufiger AC-Netzwerk-Solver, parallele 3-Wege-Lautsprecherweichen-Simulation und FFT-basierte transiente Stromsimulation.
//! * `fit` (Feature `fitting`): `chifit`-basierte Extremwertsuche, Treiber-Identifikation, Weichen-Nachoptimierung und EQ-Fitting.
//!
//! # Schnellstart
//!
//! ## Digitales IIR-Filter aus Toleranzmaske und nullphasiges `filtfilt`
//!
//! ```rust
//! use filter_design::{BandEdgesSpec, FilterMaskSpec, OrderFamily, SosFilter};
//!
//! # fn main() -> filter_design::FilterResult<()> {
//! let fs = 48_000.0;
//! let spec = FilterMaskSpec {
//!     edges: BandEdgesSpec::Lowpass {
//!         pass_hz: 1_200.0,
//!         stop_hz: 1_800.0,
//!     },
//!     gpass_db: 0.5,
//!     gstop_db: 45.0,
//!     sample_rate_hz: Some(fs),
//! };
//!
//! let (est, sos) = SosFilter::design_from_mask(OrderFamily::Elliptic, &spec)?;
//! assert!(est.order >= 1);
//!
//! // Symmetrisches Signal ohne Phasenversatz filtern.
//! let signal: Vec<f64> = (0..256).map(|n| (n as f64 * 0.05).sin()).collect();
//! let filtered = sos.filtfilt(&signal)?;
//! assert_eq!(filtered.len(), signal.len());
//! # Ok(())
//! # }
//! ```
//!
//! ## Reales passives LC-Filter mit E24-Rundung, Verlusten & Energieerhaltung
//!
//! ```rust
//! use filter_design::{
//!     ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec,
//! };
//! use num_complex::Complex64;
//!
//! # fn main() -> filter_design::FilterResult<()> {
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

pub mod digital;
pub mod error;
#[cfg(feature = "fitting")]
pub mod fit;
pub mod lc;
pub mod math;
pub mod order;
pub mod prototypes;
pub mod sim;
pub mod transform;
pub mod zpk;

pub use digital::{
    Biquad, FiltfiltScratch, FirFilter, FirWindow, KaiserOrderEstimate, SosFilter, StreamingFir,
    StreamingSos, bilinear_zpk, design_digital_allpass_1st_zpk, design_digital_zpk, kaiserord,
    zpk2sos,
};
pub use error::{FilterError, FilterResult};
#[cfg(feature = "fitting")]
pub use fit::{
    CrossoverFitChannel, CrossoverOptConfig, CrossoverParam, DriverFitConfig, DriverFitResult,
    EqFitConfig, EqFitResult, EqSection, Extremum, ImpedanceChannel, ImpedanceMeasurement,
    OptimizedCrossover, ParamSelector, ResponseRipple, ZobelFitResult, find_max_over_freq,
    find_min_over_freq, fit_driver_impedance, fit_parametric_eq, free_params,
    guess_driver_from_measurement, max_amp_current, max_component_current, max_component_loss,
    min_input_impedance, min_total_impedance, optimize_crossover, passband_ripple_db,
    sum_response_ripple, tune_zobel,
};
pub use lc::{
    DriverResonance, ESeries, LPadAttenuator, LadderStage, LcFilter, LcTopology, LoadModel,
    PassiveComponent, RealCapacitor, RealInductor, SpeakerDriverLoad, StagePlacement,
    TerminationSpec, TwoTerminal, format_si,
};
pub use order::{
    BandEdgesSpec, FilterMaskSpec, OrderEstimate, OrderFamily, buttord, cheb1ord, cheb2ord,
    design_analog_from_mask, ellipord, estimate_filter_order,
};
pub use prototypes::{
    BesselNorm, FilterFamily, MAX_ELLIPTIC_ORDER, MAX_LINKWITZ_RILEY_ORDER, MAX_PROTOTYPE_ORDER,
    besselap, buttap, cheb1ap, cheb2ap, ellipap, elliptic_selectivity_k, linkwitz_riley_ap,
    prototype_zpk,
};
pub use sim::{
    BranchAcSnapshot, BranchTransientResult, ComponentAcState, ComponentKind, CrossoverAcSnapshot,
    CrossoverSweepResult, CrossoverTransientResult, CrossoverWay, MidrangeBandpassKind,
    MultiWayCrossover, Polarity, StageAcState, TransientConfig, design_midrange_bandpass_lc,
    log_chirp, log_freq_grid, simulate_branch_sweep, simulate_branch_transient, sine_burst,
    sine_wave, solve_branch_at_bus_hz, solve_branch_from_source_hz,
};
pub use transform::{
    FilterBand, allpass_1st_order_zpk, allpass_2nd_order_zpk, design_analog_zpk, lp2bp_zpk,
    lp2bs_zpk, lp2hp_zpk, lp2lp_zpk, transform_analog_zpk,
};
pub use zpk::{AnalogZpk, DigitalZpk, unwrap_phase_deg, unwrap_phase_rad};

#[cfg(all(doctest, feature = "fitting"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
