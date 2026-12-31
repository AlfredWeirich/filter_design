//! Design, analysis and optimisation of analog filters as well as digital IIR and FIR filters
//! in pure, safe Rust – without C/Fortran dependencies.
//!
//! Passive LC filters, real component losses, loudspeaker driver models, 2-/3-way crossovers,
//! schematic generation and crossover optimisation live in the companion crate
//! **`filter_design_lsp`**.
//!
//! # Modules
//! * [`error`]: Domain-specific error types ([`FilterError`], [`FilterResult`]) based on `thiserror`.
//! * [`math`]: Elliptic integrals, Jacobi elliptic functions and polynomial arithmetic with Aberth–Ehrlich root finding.
//! * [`zpk`]: Zero-pole-gain representations ([`AnalogZpk`], [`DigitalZpk`]), analytic group delay, phase unwrapping and [`log_freq_grid`].
//! * [`prototypes`]: Normalised analog lowpass prototypes (Butterworth, Chebyshev I/II, elliptic/Cauer, Bessel-Thomson, Linkwitz-Riley).
//! * [`transform`]: Analog frequency transformations (`LP`, `HP`, `BP`, `BS`) and all-pass phase correction sections.
//! * [`order`]: Automatic filter order estimation (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`), analog and digital (pre-warped).
//! * [`digital`]: Digital IIR filters (bilinear transform, `zpk2sos`, [`SosFilter`], [`StreamingSos`], `filtfilt`), linear-phase and optimal FIR filters ([`FirFilter`], [`FirWindow`], [`kaiserord`], [`firls`], [`remez`], [`remezord`], [`minimum_phase`], [`StreamingFir`], [`FirConvolver`]) and multirate resampling ([`PolyphaseFir`], [`upfirdn`], [`resample_poly`]).
//! * `fit` *(optional feature `fitting`)*: `chifit`-based 1D Brent extremum search and digital parametric EQ fitting (arbitrary band count, mixed topologies).
//!
//! # Feature flags
//!
//! | Feature   | Default | Description |
//! |-----------|---------|-------------|
//! | `std`     | yes     | Uses the standard library; enables `std::error::Error` for [`FilterError`]. |
//! | `libm`    | no      | Marker for `no_std` builds relying on `libm` for floating-point math. |
//! | `serde`   | no      | `Serialize`/`Deserialize` for the specification, ZPK and TF types. |
//! | `fitting` | no      | Enables the `fit` module (parametric EQ fitting, implies `std`). |
//!
//! # Quick start
//!
//! ## Digital IIR filter from a tolerance mask and zero-phase `filtfilt`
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
//! // Filter the signal without phase shift.
//! let signal: Vec<f64> = (0..256).map(|n| (n as f64 * 0.05).sin()).collect();
//! let filtered = sos.filtfilt(&signal)?;
//! assert_eq!(filtered.len(), signal.len());
//! # Ok(())
//! # }
//! ```
//!
//! ## Linear-phase Kaiser FIR filter with zero-phase filtering without `|H|²`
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

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

#[allow(unused_imports)]
pub(crate) mod prelude {
    pub(crate) use alloc::boxed::Box;
    pub(crate) use alloc::string::{String, ToString};
    pub(crate) use alloc::vec;
    pub(crate) use alloc::vec::Vec;
    #[cfg(not(feature = "std"))]
    pub(crate) use num_traits::Float as _;
}

pub mod digital;
pub mod error;
#[cfg(feature = "fitting")]
pub mod fit;
pub(crate) mod lti;
pub mod math;
pub mod order;
pub mod prototypes;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
pub mod tf;
pub mod transform;
pub mod zpk;

pub use digital::{
    Biquad, CombKind, FiltfiltConfig, FiltfiltMethod, FiltfiltScratch, FirBandSpec, FirConvolver,
    FirFilter, FirSymmetry, FirWindow, FirZeroPhaseScratch, KaiserOrderEstimate,
    MinimumPhaseConfig, PadType, PolyphaseFir, RemezConfig, RemezOrderEstimate, RemezType,
    SosFilter, SosPairing, StreamingFir, StreamingSos, bilinear_zpk, decimate_fir,
    decimate_zero_phase_iir, design_digital_allpass_1st_zpk, design_digital_allpass_2nd_zpk,
    design_digital_zpk, firls, firls_with_symmetry, iircomb, iircomb_tf, iirnotch, iirpeak,
    kaiserord, minimum_phase, minimum_phase_with_config, remez, remez_with_config, remezord,
    remezord_bands, resample_poly, resample_poly_with_fir, upfirdn, zpk2sos, zpk2sos_with_pairing,
};
pub use error::{FilterError, FilterResult};
#[cfg(feature = "fitting")]
pub use fit::{
    EqBand, EqFitConfig, EqFitResult, EqSection, EqSectionKind, EqTopology, Extremum,
    ResponseRipple, find_max_over_freq, find_min_over_freq, find_ripple_over_freq, fit_eq_auto,
    fit_eq_topology, fit_parametric_eq,
};
pub use order::{
    BandEdgesSpec, FilterMaskSpec, OrderEstimate, OrderFamily, besselord, buttord, cheb1ord,
    cheb2ord, design_analog_from_mask, ellipord, estimate_filter_order,
};
pub use prototypes::{
    BesselNorm, FilterFamily, MAX_BESSEL_ORDER, MAX_ELLIPTIC_ORDER, MAX_LINKWITZ_RILEY_ORDER,
    MAX_PROTOTYPE_ORDER, besselap, buttap, cheb1ap, cheb2ap, ellipap, elliptic_selectivity_k,
    linkwitz_riley_ap, prototype_zpk,
};
pub use tf::{
    AnalogTf, DigitalTf, analog_tf2zpk, analog_zpk2tf, freqs, freqz, sos2tf, sos2zpk, tf2sos,
    tf2sos_with_pairing, tf2zpk, zpk2tf,
};
pub use transform::{
    FilterBand, allpass_1st_order_zpk, allpass_2nd_order_zpk, band_edges_to_w0_bw_rad,
    design_analog_zpk, lp2bp_zpk, lp2bs_zpk, lp2hp_zpk, lp2lp_zpk, transform_analog_zpk,
};
pub use zpk::{AnalogZpk, DigitalZpk, log_freq_grid, mag_to_db, unwrap_phase_deg, unwrap_phase_rad};

#[cfg(all(doctest, feature = "fitting"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
