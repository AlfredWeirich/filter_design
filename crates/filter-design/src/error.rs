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
    #[error("filter order must be >= 1, got {0}")]
    InvalidOrder(usize),

    /// Some filter families (e.g. Linkwitz-Riley) only support even orders.
    #[error("filter family {family} requires an even order, got {order}")]
    OddOrderNotSupported {
        /// Name of the affected filter family.
        family: &'static str,
        /// The odd order that was passed in.
        order: usize,
    },

    /// The requested filter order exceeds the numerically stable limit.
    #[error("filter order {order} exceeds the numerically supported maximum ({max})")]
    OrderTooHigh {
        /// The filter order that was passed in.
        order: usize,
        /// Maximum supported order.
        max: usize,
    },

    /// A digital mask design requires a sampling rate, but `sample_rate_hz` is missing.
    #[error("missing sample rate: digital design requires sample_rate_hz = Some(fs)")]
    MissingSampleRate,

    /// The sampling rate must be finite and strictly positive.
    #[error("invalid sample rate: {0} Hz (must be finite and > 0)")]
    InvalidSampleRate(f64),

    /// The digital cutoff frequency must lie strictly between `0` and the Nyquist frequency.
    #[error(
        "cutoff frequency {cutoff_hz} Hz must lie strictly between 0 and Nyquist ({nyquist_hz} Hz)"
    )]
    InvalidCutoff {
        /// The cutoff frequency that was passed in, in Hz.
        cutoff_hz: f64,
        /// Nyquist frequency $f_s / 2$ in Hz.
        nyquist_hz: f64,
    },

    /// The analog cutoff frequency must be finite and strictly positive.
    #[error("invalid analog cutoff frequency: {0} Hz (must be finite and > 0)")]
    InvalidAnalogFrequency(f64),

    /// Invalid frequency interval for a band-pass or band-stop filter.
    #[error(
        "invalid frequency band: low_hz ({low_hz} Hz) must be > 0 and strictly less than high_hz ({high_hz} Hz)"
    )]
    InvalidBandEdges {
        /// Lower edge frequency in Hz.
        low_hz: f64,
        /// Upper edge frequency in Hz.
        high_hz: f64,
    },

    /// Invalid passband / stopband attenuation specification.
    #[error(
        "invalid ripple / attenuation spec: gpass_db = {gpass_db} dB, gstop_db = {gstop_db} dB (requires 0 < gpass_db < gstop_db)"
    )]
    InvalidRippleSpec {
        /// Maximum allowed attenuation in the passband in dB.
        gpass_db: f64,
        /// Minimum required attenuation in the stopband in dB.
        gstop_db: f64,
    },

    /// The passband ripple must be finite and strictly positive.
    #[error("invalid passband ripple: {0} dB (must be finite and > 0)")]
    InvalidPassbandRipple(f64),

    /// The stopband attenuation must be finite and strictly positive.
    #[error("invalid stopband attenuation: {0} dB (must be finite and > 0)")]
    InvalidStopbandAttenuation(f64),

    /// The quality factor must be finite and strictly positive.
    #[error("invalid quality factor Q: {0} (must be finite and > 0)")]
    InvalidQualityFactor(f64),

    /// Invalid filter coefficients (non-finite, `a[0] == 0`, or non-conjugate roots).
    #[error("invalid filter coefficients ({context}): values must be finite and a[0] != 0")]
    InvalidCoefficients {
        /// Context in which the coefficient check failed.
        context: &'static str,
    },

    /// A general numeric parameter lies outside its permitted range.
    #[error("invalid parameter {name} = {value} ({reason})")]
    InvalidParameter {
        /// Name of the parameter.
        name: &'static str,
        /// The parameter value that was passed in.
        value: f64,
        /// Short description of the violated condition.
        reason: &'static str,
    },

    /// High-pass and band-stop FIR filters require an odd number of taps (type I).
    #[error("{band} requires an odd tap count (Type I linear phase), got {num_taps}")]
    EvenTapsNotSupported {
        /// Name of the affected filter band.
        band: &'static str,
        /// The even tap count that was passed in.
        num_taps: usize,
    },

    /// The requested number of grid points (or search samples) is too small.
    #[error("invalid grid size: {count} (requires at least {min})")]
    InvalidGridSize {
        /// The count that was actually passed in.
        count: usize,
        /// Minimum required count.
        min: usize,
    },

    /// An operation requires an asymptotically stable or symmetric filter.
    #[error("operation ({context}) requires an asymptotically stable or symmetric filter")]
    UnstableFilter {
        /// Name or context of the operation.
        context: &'static str,
    },

    /// The transfer gain `gain` must be finite.
    #[error("invalid transfer gain: {0} (must be finite)")]
    InvalidTransferGain(f64),

    /// At least one pole or zero contains `NaN` or `±Inf`.
    #[error("pole or zero contains non-finite values (NaN / Inf)")]
    NonFinitePoleOrZero,

    /// A causal transfer function must not have more zeros than poles.
    #[error("improper transfer function: {num_zeros} zeros > {num_poles} poles")]
    ImproperTransferFunction {
        /// Number of finite zeros.
        num_zeros: usize,
        /// Number of poles.
        num_poles: usize,
    },

    /// The input signal is too short for the edge padding required by `filtfilt`.
    #[error("signal too short for filtfilt: length {len}, requires at least {min_len}")]
    SignalTooShort {
        /// Actual signal length in samples.
        len: usize,
        /// Minimum required signal length in samples.
        min_len: usize,
    },

    /// Input and output buffers have different lengths.
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    BufferLengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// An iterative numerical method did not reach its convergence tolerance.
    #[error("numerical method ({context}) failed to converge after {iterations} iterations")]
    ConvergenceFailure {
        /// Name or context of the numerical method.
        context: &'static str,
        /// Number of iterations performed.
        iterations: usize,
    },

    /// A polynomial operation (e.g. division or root finding) was attempted on a degenerate polynomial.
    #[error("polynomial division by zero polynomial or degenerate degree ({context})")]
    DegeneratePolynomial {
        /// Context of the failed polynomial operation.
        context: &'static str,
    },

    /// The elliptic modulus $k$ lies outside its valid domain.
    #[error("invalid elliptic modulus k = {0} (requires 0 <= k < 1)")]
    InvalidEllipticModulus(f64),

    /// Failure during a nonlinear parameter optimisation.
    #[error("optimization failed: {0}")]
    OptimizationFailed(String),
}
