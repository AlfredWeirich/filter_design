//! Entwurf, Analyse und Optimierung analoger Filter sowie digitaler IIR- und FIR-Filter
//! in reinem, sicherem Rust – ohne C-/Fortran-Abhängigkeiten.
//!
//! Passive LC-Filter, reale Bauteilverluste, Lautsprecher-Treibermodelle, 2-/3-Wege-Weichen,
//! Schaltbild-Generierung und Weichen-Optimierung befinden sich im Begleit-Crate
//! **`filter_design_lsp`**.
//!
//! # Module
//! * [`error`]: Domänenspezifische Fehlertypen ([`FilterError`], [`FilterResult`]) auf Basis von `thiserror`.
//! * [`math`]: Elliptische Integrale, Jacobi-elliptische Funktionen sowie Polynomarithmetik mit Aberth-Ehrlich-Wurzelsuche.
//! * [`zpk`]: Nullstellen-Polstellen-Verstärkungs-Darstellungen ([`AnalogZpk`], [`DigitalZpk`]), analytische Gruppenlaufzeit, Phasen-Unwrapping und [`log_freq_grid`].
//! * [`prototypes`]: Normierte analoge Tiefpass-Prototypen (Butterworth, Chebyshev I/II, Elliptisch/Cauer, Bessel-Thomson, Linkwitz-Riley).
//! * [`transform`]: Analoge Frequenztransformationen (`LP`, `HP`, `BP`, `BS`) und Allpass-Phasenkorrekturglieder.
//! * [`order`]: Automatische Filterordnungsbestimmung (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`) analog und digital (vorgewarpt).
//! * [`digital`]: Digitale IIR-Filter (bilineare Transformation, `zpk2sos`, [`SosFilter`], [`StreamingSos`], `filtfilt`) und linearphasige FIR-Filter ([`FirFilter`], [`FirWindow`], [`kaiserord`], [`StreamingFir`]).
//! * `fit` *(optionales Feature `fitting`)*: `chifit`-basierte 1D-Brent-Extremwertsuche und digitales parametrisches Peaking-EQ-Fitting.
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
//! ## Linearphasiges Kaiser-FIR-Filter mit nullphasiger Filterung ohne `|H|²`
//!
//! ```rust
//! use filter_design::{BandEdgesSpec, FilterMaskSpec, FirFilter};
//!
//! # fn main() -> filter_design::FilterResult<()> {
//! let fs = 48_000.0;
//! let spec = FilterMaskSpec {
//!     edges: BandEdgesSpec::Lowpass {
//!         pass_hz: 1_500.0,
//!         stop_hz: 3_000.0,
//!     },
//!     gpass_db: 0.5,
//!     gstop_db: 60.0,
//!     sample_rate_hz: Some(fs),
//! };
//!
//! let (est, fir) = FirFilter::design_from_mask(&spec)?;
//! assert!(fir.is_linear_phase());
//! assert!(est.num_taps % 2 == 1);
//!
//! let signal: Vec<f64> = (0..256).map(|n| (n as f64 * 0.05).sin()).collect();
//! let filtered = fir.filter_zero_phase(&signal)?;
//! assert_eq!(filtered.len(), signal.len());
//! # Ok(())
//! # }
//! ```

pub mod digital;
pub mod error;
#[cfg(feature = "fitting")]
pub mod fit;
pub mod math;
pub mod order;
pub mod prototypes;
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
    EqFitConfig, EqFitResult, EqSection, Extremum, ResponseRipple, find_max_over_freq,
    find_min_over_freq, find_ripple_over_freq, fit_parametric_eq,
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
pub use transform::{
    FilterBand, allpass_1st_order_zpk, allpass_2nd_order_zpk, band_edges_to_w0_bw_rad,
    design_analog_zpk, lp2bp_zpk, lp2bs_zpk, lp2hp_zpk, lp2lp_zpk, transform_analog_zpk,
};
pub use zpk::{AnalogZpk, DigitalZpk, log_freq_grid, unwrap_phase_deg, unwrap_phase_rad};

#[cfg(all(doctest, feature = "fitting"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
