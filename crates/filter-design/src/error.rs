//! Domain-specific error types for analog and digital filter design.
//!
//! All fallible operations in the crate return [`FilterResult`], i.e. `Result<T, FilterError>`.

use thiserror::Error;

#[allow(unused_imports)]
use crate::prelude::*;

/// Unified result type for all fallible operations in `filter_design`.
///
/// Convenience alias for `Result<T, FilterError>`.
///
/// # Examples
///
/// ```
/// use filter_design::{FilterResult, buttap};
///
/// fn corner_gain(order: usize) -> FilterResult<f64> {
///     Ok(buttap(order)?.magnitude_omega(1.0))
/// }
///
/// assert!((corner_gain(2).unwrap() - 0.5_f64.sqrt()).abs() < 1e-12);
/// assert!(corner_gain(0).is_err());
/// ```
pub type FilterResult<T> = Result<T, FilterError>;

/// Errors raised while designing, transforming, applying or fitting filters. The enum is
/// `#[non_exhaustive]`, so downstream `match` expressions need a wildcard arm. Every variant
/// implements [`core::fmt::Display`] (via `thiserror`) and, with the `std` feature,
/// [`std::error::Error`].
///
/// # Examples
///
/// ```
/// use filter_design::{FilterError, buttap, linkwitz_riley_ap};
///
/// assert_eq!(buttap(0), Err(FilterError::InvalidOrder(0)));
/// match linkwitz_riley_ap(3) {
///     Err(FilterError::OddOrderNotSupported { order, .. }) => assert_eq!(order, 3),
///     other => panic!("unexpected result: {other:?}"),
/// }
/// // Errors are printable.
/// assert!(!FilterError::InvalidOrder(0).to_string().is_empty());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FilterError {
    /// The filter order must be at least `1`.
    #[error("Filterordnung muss >= 1 sein, erhalten: {0}")]
    InvalidOrder(usize),

    /// Some filter families (e.g. Linkwitz-Riley) only support even orders.
    #[error("Filterfamilie {family} erfordert eine gerade Ordnung, erhalten: {order}")]
    OddOrderNotSupported {
        /// Name of the affected filter family.
        family: &'static str,
        /// The odd order that was passed in.
        order: usize,
    },

    /// The requested filter order exceeds the numerically stable limit.
    #[error("Filterordnung {order} überschreitet das numerisch unterstützte Maximum ({max})")]
    OrderTooHigh {
        /// The filter order that was passed in.
        order: usize,
        /// Maximum supported order.
        max: usize,
    },

    /// A digital mask design requires a sampling rate, but `sample_rate_hz` is missing.
    #[error("Fehlende Abtastrate: digitaler Entwurf erfordert sample_rate_hz = Some(fs)")]
    MissingSampleRate,

    /// The sampling rate must be finite and strictly positive.
    #[error("Ungültige Abtastrate: {0} Hz (muss endlich und > 0 sein)")]
    InvalidSampleRate(f64),

    /// The digital cutoff frequency must lie strictly between `0` and the Nyquist frequency.
    #[error(
        "Grenzfrequenz {cutoff_hz} Hz muss strikt zwischen 0 und Nyquist ({nyquist_hz} Hz) liegen"
    )]
    InvalidCutoff {
        /// The cutoff frequency that was passed in, in Hz.
        cutoff_hz: f64,
        /// Nyquist frequency $f_s / 2$ in Hz.
        nyquist_hz: f64,
    },

    /// The analog cutoff frequency must be finite and strictly positive.
    #[error("Ungültige Analoggrenzfrequenz: {0} Hz (muss endlich und > 0 sein)")]
    InvalidAnalogFrequency(f64),

    /// Invalid frequency interval for a band-pass or band-stop filter.
    #[error(
        "Ungültiger Frequenzbereich: low_hz ({low_hz} Hz) muss > 0 und strikt kleiner als high_hz ({high_hz} Hz) sein"
    )]
    InvalidBandEdges {
        /// Lower edge frequency in Hz.
        low_hz: f64,
        /// Upper edge frequency in Hz.
        high_hz: f64,
    },

    /// Invalid passband / stopband attenuation specification.
    #[error(
        "Ungültige Welligkeit / Dämpfung: gpass_db = {gpass_db} dB, gstop_db = {gstop_db} dB (erfordert 0 < gpass_db < gstop_db)"
    )]
    InvalidRippleSpec {
        /// Maximum allowed attenuation in the passband in dB.
        gpass_db: f64,
        /// Minimum required attenuation in the stopband in dB.
        gstop_db: f64,
    },

    /// The passband ripple must be finite and strictly positive.
    #[error("Ungültiger Durchlass-Ripple: {0} dB (muss endlich und > 0 sein)")]
    InvalidPassbandRipple(f64),

    /// The stopband attenuation must be finite and strictly positive.
    #[error("Ungültige Sperrdämpfung: {0} dB (muss endlich und > 0 sein)")]
    InvalidStopbandAttenuation(f64),

    /// The quality factor must be finite and strictly positive.
    #[error("Ungültiger Gütefaktor Q: {0} (muss endlich und > 0 sein)")]
    InvalidQualityFactor(f64),

    /// Invalid filter coefficients (non-finite, `a[0] == 0`, or non-conjugate roots).
    #[error("Ungültige Filterkoeffizienten ({context}): Werte müssen endlich sein und a[0] != 0")]
    InvalidCoefficients {
        /// Context in which the coefficient check failed.
        context: &'static str,
    },

    /// A general numeric parameter lies outside its permitted range.
    #[error("Ungültiger Parameter {name} = {value} ({reason})")]
    InvalidParameter {
        /// Name of the parameter.
        name: &'static str,
        /// The parameter value that was passed in.
        value: f64,
        /// Short description of the violated condition.
        reason: &'static str,
    },

    /// High-pass and band-stop FIR filters require an odd number of taps (type I).
    #[error("{band} erfordert eine ungerade Tap-Zahl (Typ-I-Linearphase), erhalten: {num_taps}")]
    EvenTapsNotSupported {
        /// Name of the affected filter band.
        band: &'static str,
        /// The even tap count that was passed in.
        num_taps: usize,
    },

    /// The requested number of grid points (or search samples) is too small.
    #[error("Ungültige Stützstellenanzahl: {count} (benötigt mindestens {min})")]
    InvalidGridSize {
        /// The count that was actually passed in.
        count: usize,
        /// Minimum required count.
        min: usize,
    },

    /// An operation requires an asymptotically stable or symmetric filter.
    #[error("Operation ({context}) erfordert ein asymptotisch stabiles bzw. symmetrisches Filter")]
    UnstableFilter {
        /// Name or context of the operation.
        context: &'static str,
    },

    /// The transfer gain `gain` must be finite.
    #[error("Ungültiger Verstärkungsfaktor (Gain): {0} (muss endlich sein)")]
    InvalidTransferGain(f64),

    /// At least one pole or zero contains `NaN` or `±Inf`.
    #[error("Pol- oder Nullstelle enthält nicht-endliche Werte (NaN / Inf)")]
    NonFinitePoleOrZero,

    /// A causal transfer function must not have more zeros than poles.
    #[error("Nicht-kausale Übertragungsfunktion: {num_zeros} Nullstellen > {num_poles} Pole")]
    ImproperTransferFunction {
        /// Number of finite zeros.
        num_zeros: usize,
        /// Number of poles.
        num_poles: usize,
    },

    /// The input signal is too short for the edge padding required by `filtfilt`.
    #[error("Signal zu kurz für filtfilt: Länge {len}, benötigt mindestens {min_len}")]
    SignalTooShort {
        /// Actual signal length in samples.
        len: usize,
        /// Minimum required signal length in samples.
        min_len: usize,
    },

    /// Input and output buffers have different lengths.
    #[error("Pufferlängen stimmen nicht überein: erwartet {expected}, erhalten {actual}")]
    BufferLengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// An iterative numerical method did not reach its convergence tolerance.
    #[error("Numerisches Verfahren ({context}) ist nach {iterations} Iterationen nicht konvergiert")]
    ConvergenceFailure {
        /// Name or context of the numerical method.
        context: &'static str,
        /// Number of iterations performed.
        iterations: usize,
    },

    /// A polynomial operation (e.g. division or root finding) was attempted on a degenerate polynomial.
    #[error("Polynomdivision durch das Nullpolynom oder entarteten Grad ({context})")]
    DegeneratePolynomial {
        /// Context of the failed polynomial operation.
        context: &'static str,
    },

    /// The elliptic modulus $k$ lies outside its valid domain.
    #[error("Ungültiger elliptischer Modul k = {0} (erfordert 0 <= k < 1)")]
    InvalidEllipticModulus(f64),

    /// Failure during a nonlinear parameter optimisation.
    #[error("Optimierung fehlgeschlagen: {0}")]
    OptimizationFailed(String),
}
