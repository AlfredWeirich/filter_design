//! Advanced window functions and optimal digital FIR design methods:
//! * Window functions: `Tukey`, `FlatTop`, `Gaussian`, `DolphChebyshev`
//! * Weighted least-squares FIR design ([`firls`], types I-IV)
//! * Parks-McClellan / Remez exchange algorithm with barycentric interpolation
//!   ([`remez`], [`remez_with_config`], [`remezord`], multi-band, Hilbert, differentiator)
//! * Homomorphic cepstrum minimum-phase factorization ([`minimum_phase`])

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::digital::fir::{
    FirFilter, FirSymmetry, MAX_FIR_TAPS, mask_check_points, type1_mag_db_omega,
    validate_digital_band, validate_sample_rate,
};
use crate::error::{FilterError, FilterResult};
use crate::math::fft::{RealFftPlan, fft_in_place};
use crate::order::{BandEdgesSpec, FilterMaskSpec};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::mag_to_db;

/// Maximum number of refinement steps performed by `FirFilter::design_remez_from_mask`.
const MAX_REMEZ_MASK_REFINE_ITERS: usize = 24;

// ---------------------------------------------------------------------------
// Extended window functions (helpers for FirWindow::coefficients)
// ---------------------------------------------------------------------------

/// Validates the Tukey shape parameter: requires `0.0 <= alpha <= 1.0`.
pub(crate) fn validate_tukey_alpha(alpha: f64) -> FilterResult<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(FilterError::InvalidParameter {
            name: "alpha",
            value: alpha,
            reason: "erfordert 0.0 <= alpha <= 1.0",
        });
    }
    Ok(())
}

/// Validates the Gaussian standard deviation: requires a finite `std > 0.0`.
pub(crate) fn validate_gaussian_std(std: f64) -> FilterResult<()> {
    if !std.is_finite() || std <= 0.0 {
        return Err(FilterError::InvalidParameter {
            name: "std",
            value: std,
            reason: "erfordert endliche Standardabweichung > 0.0",
        });
    }
    Ok(())
}

/// Validates the Dolph-Chebyshev sidelobe attenuation: requires `0.0 < atten_db <= 300.0`.
pub(crate) fn validate_dolph_atten(atten_db: f64) -> FilterResult<()> {
    if !atten_db.is_finite() || atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(atten_db));
    }
    if atten_db > 300.0 {
        return Err(FilterError::InvalidParameter {
            name: "atten_db",
            value: atten_db,
            reason: "erfordert 0.0 < atten_db <= 300.0 dB",
        });
    }
    Ok(())
}

/// Symmetric Tukey window (cosine-tapered window).
pub(crate) fn tukey_window(num_taps: usize, alpha: f64) -> Vec<f64> {
    if alpha <= 0.0 {
        return vec![1.0; num_taps];
    }
    let m = (num_taps - 1) as f64;
    let mut out = vec![0.0_f64; num_taps];
    let half_alpha = 0.5 * alpha;
    for (n, dst) in out.iter_mut().enumerate() {
        let x = (n as f64) / m;
        *dst = if x < half_alpha {
            0.5 * (1.0 + (PI * (2.0 * x / alpha - 1.0)).cos())
        } else if x <= 1.0 - half_alpha {
            1.0
        } else {
            0.5 * (1.0 + (PI * (2.0 * x / alpha - 2.0 / alpha + 1.0)).cos())
        };
    }
    enforce_even_window_symmetry(&mut out);
    out
}

/// Symmetric 5-term flat-top window (ISO/SciPy coefficients).
pub(crate) fn flattop_window(num_taps: usize) -> Vec<f64> {
    const A0: f64 = 0.215_578_95;
    const A1: f64 = 0.416_631_58;
    const A2: f64 = 0.277_263_158;
    const A3: f64 = 0.083_578_947;
    const A4: f64 = 0.006_947_368;

    let m = (num_taps - 1) as f64;
    let mut out = Vec::with_capacity(num_taps);
    for n in 0..num_taps {
        let theta = TAU * (n as f64) / m;
        let v = A0 - A1 * theta.cos() + A2 * (2.0 * theta).cos() - A3 * (3.0 * theta).cos()
            + A4 * (4.0 * theta).cos();
        out.push(v);
    }
    enforce_even_window_symmetry(&mut out);
    out
}

/// Symmetric Gaussian window `exp(-0.5 * ((n - (N-1)/2) / std)^2)`.
pub(crate) fn gaussian_window(num_taps: usize, std: f64) -> Vec<f64> {
    let center = 0.5 * ((num_taps - 1) as f64);
    let mut out = Vec::with_capacity(num_taps);
    for n in 0..num_taps {
        let u = ((n as f64) - center) / std;
        out.push((-0.5 * u * u).exp());
    }
    enforce_even_window_symmetry(&mut out);
    out
}

/// Symmetric Dolph-Chebyshev window (equiripple sidelobes at `-atten_db`).
pub(crate) fn dolph_chebyshev_window(num_taps: usize, atten_db: f64) -> Vec<f64> {
    let p = (num_taps - 1) as f64;
    let r = 10.0_f64.powf(atten_db / 20.0);
    let beta = (r.acosh() / p).cosh();

    let mut w_spec = Vec::with_capacity(num_taps);
    for k in 0..num_taps {
        let xk = beta * (PI * (k as f64) / (num_taps as f64)).cos();
        let ak = chebyshev_poly(num_taps - 1, xk);
        let phase = -PI * (k as f64) * p / (num_taps as f64);
        let (s, c) = phase.sin_cos();
        w_spec.push(Complex64::new(ak * c, ak * s));
    }

    fft_in_place(&mut w_spec, true);
    let mut out: Vec<f64> = w_spec.into_iter().map(|z| z.re).collect();
    enforce_even_window_symmetry(&mut out);

    let max_val = out.iter().copied().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if max_val > 0.0 {
        // Auf positives Maximum normieren (Hauptkeule positiv).
        let peak = out
            .iter()
            .copied()
            .fold(0.0_f64, |best, v| if v.abs() > best.abs() { v } else { best });
        for v in &mut out {
            *v /= peak;
        }
    }
    out
}

#[inline]
fn enforce_even_window_symmetry(w: &mut [f64]) {
    let n = w.len();
    for i in 0..(n / 2) {
        let avg = 0.5 * (w[i] + w[n - 1 - i]);
        w[i] = avg;
        w[n - 1 - i] = avg;
    }
}

#[inline]
fn chebyshev_poly(order: usize, x: f64) -> f64 {
    let p = order as f64;
    if x.abs() <= 1.0 {
        (p * x.acos()).cos()
    } else if x > 1.0 {
        (p * x.acosh()).cosh()
    } else {
        let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
        sign * (p * (-x).acosh()).cosh()
    }
}

// ---------------------------------------------------------------------------
// Specification and configuration types
// ---------------------------------------------------------------------------

/// Frequency-band specification for [`firls`] and [`remez`].
///
/// A band describes a frequency interval together with a desired amplitude
/// (constant or linearly varying) and a positive weight for the weighted error
/// function. Several bands may be combined; they must be sorted and must not overlap.
///
/// # Examples
/// ```
/// use filter_design::FirBandSpec;
///
/// let pass = FirBandSpec::passband(0.0, 100.0, 1.0);
/// let stop = FirBandSpec::stopband(150.0, 500.0, 10.0);
/// assert_eq!(pass.gain_start, 1.0);
/// assert_eq!(stop.gain_end, 0.0);
/// assert_eq!(stop.weight, 10.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FirBandSpec {
    /// Lower band edge in Hz (`0.0 <= freq_start_hz < freq_end_hz <= fs / 2`).
    pub freq_start_hz: f64,
    /// Upper band edge in Hz.
    pub freq_end_hz: f64,
    /// Desired amplitude at `freq_start_hz`.
    pub gain_start: f64,
    /// Desired amplitude at `freq_end_hz`.
    pub gain_end: f64,
    /// Positive band weight (`> 0.0`) used in the weighted error function.
    pub weight: f64,
}

impl FirBandSpec {
    /// Creates a band with a constant target amplitude and a weight.
    ///
    /// # Arguments
    /// * `freq_start_hz` - Lower band edge in Hz.
    /// * `freq_end_hz` - Upper band edge in Hz.
    /// * `gain` - Desired amplitude across the whole band.
    /// * `weight` - Positive band weight.
    ///
    /// # Returns
    /// A [`FirBandSpec`] with `gain_start == gain_end == gain`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirBandSpec;
    ///
    /// let band = FirBandSpec::flat(100.0, 200.0, 0.5, 2.0);
    /// assert_eq!(band.freq_start_hz, 100.0);
    /// assert_eq!(band.freq_end_hz, 200.0);
    /// assert_eq!(band.gain_start, 0.5);
    /// assert_eq!(band.gain_end, 0.5);
    /// assert_eq!(band.weight, 2.0);
    /// ```
    #[inline]
    pub fn flat(freq_start_hz: f64, freq_end_hz: f64, gain: f64, weight: f64) -> Self {
        Self {
            freq_start_hz,
            freq_end_hz,
            gain_start: gain,
            gain_end: gain,
            weight,
        }
    }

    /// Creates a passband with a target amplitude of `1.0`.
    ///
    /// # Arguments
    /// * `freq_start_hz` - Lower band edge in Hz.
    /// * `freq_end_hz` - Upper band edge in Hz.
    /// * `weight` - Positive band weight.
    ///
    /// # Returns
    /// A flat [`FirBandSpec`] with gain `1.0`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirBandSpec;
    ///
    /// let band = FirBandSpec::passband(0.0, 100.0, 1.0);
    /// assert_eq!(band.gain_start, 1.0);
    /// assert_eq!(band.gain_end, 1.0);
    /// ```
    #[inline]
    pub fn passband(freq_start_hz: f64, freq_end_hz: f64, weight: f64) -> Self {
        Self::flat(freq_start_hz, freq_end_hz, 1.0, weight)
    }

    /// Creates a stopband with a target amplitude of `0.0`.
    ///
    /// # Arguments
    /// * `freq_start_hz` - Lower band edge in Hz.
    /// * `freq_end_hz` - Upper band edge in Hz.
    /// * `weight` - Positive band weight.
    ///
    /// # Returns
    /// A flat [`FirBandSpec`] with gain `0.0`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirBandSpec;
    ///
    /// let band = FirBandSpec::stopband(150.0, 500.0, 5.0);
    /// assert_eq!(band.gain_start, 0.0);
    /// assert_eq!(band.gain_end, 0.0);
    /// assert_eq!(band.weight, 5.0);
    /// ```
    #[inline]
    pub fn stopband(freq_start_hz: f64, freq_end_hz: f64, weight: f64) -> Self {
        Self::flat(freq_start_hz, freq_end_hz, 0.0, weight)
    }

    /// Creates a band whose target amplitude varies linearly with frequency
    /// (e.g. for differentiators).
    ///
    /// # Arguments
    /// * `freq_start_hz` - Lower band edge in Hz.
    /// * `freq_end_hz` - Upper band edge in Hz.
    /// * `gain_start` - Desired amplitude at `freq_start_hz`.
    /// * `gain_end` - Desired amplitude at `freq_end_hz`.
    /// * `weight` - Positive band weight.
    ///
    /// # Returns
    /// A [`FirBandSpec`] with the given start and end amplitudes.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirBandSpec;
    ///
    /// let band = FirBandSpec::linear(0.0, 400.0, 0.0, 2.5, 1.0);
    /// assert_eq!(band.gain_start, 0.0);
    /// assert_eq!(band.gain_end, 2.5);
    /// ```
    #[inline]
    pub fn linear(
        freq_start_hz: f64,
        freq_end_hz: f64,
        gain_start: f64,
        gain_end: f64,
        weight: f64,
    ) -> Self {
        Self {
            freq_start_hz,
            freq_end_hz,
            gain_start,
            gain_end,
            weight,
        }
    }
}

/// Filter type for the Parks-McClellan / Remez design ([`remez_with_config`]).
///
/// # Examples
/// ```
/// use filter_design::{RemezConfig, RemezType};
///
/// let cfg = RemezConfig::new(RemezType::Hilbert);
/// assert_eq!(cfg.filter_type, RemezType::Hilbert);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RemezType {
    /// Symmetric linear-phase filter (type I/II: low-pass, high-pass, band-pass, band-stop, multi-band).
    Bandpass,
    /// Antisymmetric differentiator (type III/IV, `H(e^{jω}) ≈ +jω`).
    Differentiator,
    /// Antisymmetric Hilbert transformer (type III/IV, `H(e^{jω}) ≈ -j`).
    Hilbert,
}

/// Configuration for the Parks-McClellan / Remez exchange algorithm.
///
/// The [`Default`] configuration designs a symmetric [`RemezType::Bandpass`] filter
/// with a grid density of `16` and at most `128` exchange iterations.
///
/// # Examples
/// ```
/// use filter_design::{RemezConfig, RemezType};
///
/// let cfg = RemezConfig::default();
/// assert_eq!(cfg.filter_type, RemezType::Bandpass);
/// assert_eq!(cfg.grid_density, 16);
/// assert_eq!(cfg.max_iter, 128);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezConfig {
    /// Filter type (symmetry class and desired phase shift).
    pub filter_type: RemezType,
    /// Density of the frequency grid per extremal point (`>= 4`, default `16`).
    pub grid_density: usize,
    /// Maximum number of exchange iterations (`>= 1`, default `128`).
    pub max_iter: usize,
}

impl Default for RemezConfig {
    fn default() -> Self {
        Self {
            filter_type: RemezType::Bandpass,
            grid_density: 16,
            max_iter: 128,
        }
    }
}

impl RemezConfig {
    /// Creates a default configuration for the requested [`RemezType`].
    ///
    /// # Arguments
    /// * `filter_type` - Desired filter type; all other settings take their defaults.
    ///
    /// # Returns
    /// A [`RemezConfig`] with `grid_density == 16` and `max_iter == 128`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::{RemezConfig, RemezType};
    ///
    /// let cfg = RemezConfig::new(RemezType::Differentiator);
    /// assert_eq!(cfg.filter_type, RemezType::Differentiator);
    /// assert_eq!(cfg.grid_density, 16);
    /// ```
    #[inline]
    pub fn new(filter_type: RemezType) -> Self {
        Self {
            filter_type,
            ..Self::default()
        }
    }

    /// Sets the grid density (`>= 4`).
    ///
    /// # Arguments
    /// * `grid_density` - Frequency-grid density per extremal point.
    ///
    /// # Returns
    /// The updated configuration (builder style).
    ///
    /// # Examples
    /// ```
    /// use filter_design::{RemezConfig, RemezType};
    ///
    /// let cfg = RemezConfig::new(RemezType::Bandpass).with_grid_density(32);
    /// assert_eq!(cfg.grid_density, 32);
    /// ```
    #[inline]
    pub fn with_grid_density(mut self, grid_density: usize) -> Self {
        self.grid_density = grid_density;
        self
    }

    /// Sets the maximum number of exchange iterations (`>= 1`).
    ///
    /// # Arguments
    /// * `max_iter` - Iteration limit of the Remez exchange loop.
    ///
    /// # Returns
    /// The updated configuration (builder style).
    ///
    /// # Examples
    /// ```
    /// use filter_design::{RemezConfig, RemezType};
    ///
    /// let cfg = RemezConfig::new(RemezType::Bandpass).with_max_iter(50);
    /// assert_eq!(cfg.max_iter, 50);
    /// ```
    #[inline]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
}

/// Result of the Herrmann-Rabiner-Chan order estimation ([`remezord`]).
///
/// # Examples
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec, remezord};
///
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 100.0, stop_hz: 150.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: Some(1000.0),
/// };
/// let est = remezord(&spec)?;
/// assert!(est.num_taps > 3);
/// assert_eq!(est.bands.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezOrderEstimate {
    /// Estimated number of taps for the equiripple design.
    pub num_taps: usize,
    /// Derived band specifications, including the optimized weighting.
    pub bands: Vec<FirBandSpec>,
}

/// Configuration for the homomorphic minimum-phase transformation ([`minimum_phase`]).
///
/// # Examples
/// ```
/// use filter_design::MinimumPhaseConfig;
///
/// let cfg = MinimumPhaseConfig::half_order_sqrt().with_n_fft(256);
/// assert!(cfg.half_magnitude);
/// assert_eq!(cfg.n_fft, Some(256));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinimumPhaseConfig {
    /// If `false`, `|H(e^{jω})|` is preserved (same number of taps).
    /// If `true`, the square-root factorization `sqrt(|H|)` with halved length is produced.
    pub half_magnitude: bool,
    /// Optional FFT size (must be `>= num_taps`; rounded up to the next power of two).
    pub n_fft: Option<usize>,
}

impl Default for MinimumPhaseConfig {
    fn default() -> Self {
        Self::preserve_magnitude()
    }
}

impl MinimumPhaseConfig {
    /// Preserves the full magnitude response `|H(e^{jω})|` with the same number of taps.
    ///
    /// # Returns
    /// A configuration with `half_magnitude == false` and no explicit FFT size.
    ///
    /// # Examples
    /// ```
    /// use filter_design::MinimumPhaseConfig;
    ///
    /// let cfg = MinimumPhaseConfig::preserve_magnitude();
    /// assert!(!cfg.half_magnitude);
    /// assert_eq!(cfg.n_fft, None);
    /// assert_eq!(cfg, MinimumPhaseConfig::default());
    /// ```
    #[inline]
    pub fn preserve_magnitude() -> Self {
        Self {
            half_magnitude: false,
            n_fft: None,
        }
    }

    /// Produces the half-order square-root filter with magnitude response `sqrt(|H(e^{jω})|)`.
    ///
    /// # Returns
    /// A configuration with `half_magnitude == true` and no explicit FFT size.
    ///
    /// # Examples
    /// ```
    /// use filter_design::MinimumPhaseConfig;
    ///
    /// let cfg = MinimumPhaseConfig::half_order_sqrt();
    /// assert!(cfg.half_magnitude);
    /// assert_eq!(cfg.n_fft, None);
    /// ```
    #[inline]
    pub fn half_order_sqrt() -> Self {
        Self {
            half_magnitude: true,
            n_fft: None,
        }
    }

    /// Sets a custom FFT length for the cepstrum computation.
    ///
    /// # Arguments
    /// * `n_fft` - FFT size; must be `>= num_taps` and is rounded up to the next power of two.
    ///
    /// # Returns
    /// The updated configuration (builder style).
    ///
    /// # Examples
    /// ```
    /// use filter_design::MinimumPhaseConfig;
    ///
    /// let cfg = MinimumPhaseConfig::preserve_magnitude().with_n_fft(512);
    /// assert_eq!(cfg.n_fft, Some(512));
    /// ```
    #[inline]
    pub fn with_n_fft(mut self, n_fft: usize) -> Self {
        self.n_fft = Some(n_fft);
        self
    }
}

// ---------------------------------------------------------------------------
// Band-Validierung
// ---------------------------------------------------------------------------

fn validate_bands(
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
    symmetry: FirSymmetry,
    num_taps: usize,
) -> FilterResult<()> {
    validate_sample_rate(sample_rate_hz)?;
    if bands.is_empty() {
        return Err(FilterError::InvalidGridSize { count: 0, min: 1 });
    }
    let nyquist = 0.5 * sample_rate_hz;
    let even = num_taps.is_multiple_of(2);

    let mut prev_end = -1.0_f64;
    for (idx, b) in bands.iter().enumerate() {
        if !b.freq_start_hz.is_finite()
            || !b.freq_end_hz.is_finite()
            || b.freq_start_hz < 0.0
            || b.freq_end_hz > nyquist
            || b.freq_start_hz >= b.freq_end_hz
        {
            return Err(FilterError::InvalidBandEdges {
                low_hz: b.freq_start_hz,
                high_hz: b.freq_end_hz,
            });
        }
        if idx > 0 && b.freq_start_hz < prev_end {
            return Err(FilterError::InvalidBandEdges {
                low_hz: prev_end,
                high_hz: b.freq_start_hz,
            });
        }
        prev_end = b.freq_end_hz;

        if !b.gain_start.is_finite() || !b.gain_end.is_finite() {
            return Err(FilterError::InvalidCoefficients {
                context: "FirBandSpec (nicht-endliche Zielamplitude)",
            });
        }
        if !b.weight.is_finite() || b.weight <= 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "weight",
                value: b.weight,
                reason: "erfordert endliches Bandgewicht > 0.0",
            });
        }

        // Structural zeros at DC (type III/IV) and Nyquist (type II/III).
        if symmetry == FirSymmetry::Antisymmetric && b.freq_start_hz == 0.0 && b.gain_start != 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "gain_start",
                value: b.gain_start,
                reason: "antisymmetrisches FIR erfordert Amplitude 0 bei DC (0 Hz)",
            });
        }
        let has_nyquist_zero = (symmetry == FirSymmetry::Symmetric && even)
            || (symmetry == FirSymmetry::Antisymmetric && !even);
        if has_nyquist_zero && (b.freq_end_hz - nyquist).abs() <= 0.0 && b.gain_end != 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "gain_end",
                value: b.gain_end,
                reason: "Typ-II/III-FIR erfordert Amplitude 0 bei Nyquist (fs / 2)",
            });
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Gewichtetes Least-Squares-FIR-Design (firls, Typ I–IV)
// ---------------------------------------------------------------------------

/// Designs a symmetric weighted least-squares FIR filter (type I for an odd and
/// type II for an even number of taps; cf. `scipy.signal.firls`).
///
/// # Arguments
/// * `num_taps` - Number of filter coefficients (`1..=MAX_FIR_TAPS`).
/// * `bands` - Sorted, non-overlapping band specifications.
/// * `sample_rate_hz` - Sampling rate in Hz.
///
/// # Returns
/// The designed [`FirFilter`].
///
/// # Errors
/// Returns a `FilterError` for invalid tap counts, band specifications or sampling rates.
///
/// # Examples
/// ```
/// use filter_design::{FirBandSpec, firls};
///
/// let bands = [
///     FirBandSpec::passband(0.0, 100.0, 1.0),
///     FirBandSpec::stopband(150.0, 500.0, 1.0),
/// ];
/// let fir = firls(31, &bands, 1000.0)?;
/// assert_eq!(fir.num_taps(), 31);
/// let taps = fir.taps();
/// assert!((taps[0] - taps[30]).abs() < 1e-12);
/// let dc: f64 = taps.iter().sum();
/// assert!((dc - 1.0).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn firls(
    num_taps: usize,
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
) -> FilterResult<FirFilter> {
    firls_with_symmetry(num_taps, bands, FirSymmetry::Symmetric, sample_rate_hz)
}

/// Designs a weighted least-squares FIR filter with a given symmetry class
/// ([`FirSymmetry::Symmetric`] for type I/II or [`FirSymmetry::Antisymmetric`] for type III/IV).
///
/// # Arguments
/// * `num_taps` - Number of filter coefficients (`1..=MAX_FIR_TAPS`).
/// * `bands` - Sorted, non-overlapping band specifications.
/// * `symmetry` - Symmetry class; [`FirSymmetry::General`] is rejected.
/// * `sample_rate_hz` - Sampling rate in Hz.
///
/// # Returns
/// The designed [`FirFilter`].
///
/// # Errors
/// Returns a `FilterError` for invalid tap counts, symmetry, bands or sampling rates.
///
/// # Examples
/// ```
/// use filter_design::{FirBandSpec, FirSymmetry, firls_with_symmetry};
///
/// // Type III Hilbert-like design: antisymmetric taps with a zero centre tap.
/// let bands = [FirBandSpec::flat(50.0, 450.0, 1.0, 1.0)];
/// let fir = firls_with_symmetry(31, &bands, FirSymmetry::Antisymmetric, 1000.0)?;
/// let taps = fir.taps();
/// assert_eq!(taps.len(), 31);
/// assert!((taps[0] + taps[30]).abs() < 1e-12);
/// assert!(taps[15].abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn firls_with_symmetry(
    num_taps: usize,
    bands: &[FirBandSpec],
    symmetry: FirSymmetry,
    sample_rate_hz: f64,
) -> FilterResult<FirFilter> {
    if num_taps == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }
    if symmetry == FirSymmetry::General {
        return Err(FilterError::InvalidParameter {
            name: "symmetry",
            value: 0.0,
            reason: "firls unterstützt nur Symmetric (Typ I/II) oder Antisymmetric (Typ III/IV)",
        });
    }
    if symmetry == FirSymmetry::Antisymmetric && num_taps < 2 {
        return Err(FilterError::InvalidOrder(num_taps));
    }
    validate_bands(bands, sample_rate_hz, symmetry, num_taps)?;

    let even = num_taps.is_multiple_of(2);
    let m = match (symmetry, even) {
        (FirSymmetry::Symmetric, false) => num_taps.div_ceil(2),
        (FirSymmetry::Symmetric, true) => num_taps / 2,
        (FirSymmetry::Antisymmetric, false) => (num_taps - 1) / 2,
        (FirSymmetry::Antisymmetric, true) => num_taps / 2,
        (FirSymmetry::General, _) => unreachable!(),
    };

    if m == 0 {
        return FirFilter::from_taps_with_symmetry(vec![0.0; num_taps], symmetry);
    }

    // Basisfrequenzen alpha_k:
    // Typ I: 0, 1, ..., m-1        | Typ II: 0.5, 1.5, ..., m-0.5
    // Typ III: 1, 2, ..., m        | Typ IV: 0.5, 1.5, ..., m-0.5
    let alpha_of = |k: usize| -> f64 {
        match (symmetry, even) {
            (FirSymmetry::Symmetric, false) => k as f64,
            (FirSymmetry::Antisymmetric, false) => (k + 1) as f64,
            (_, true) => (k as f64) + 0.5,
            (FirSymmetry::General, _) => unreachable!(),
        }
    };

    let mut q_mat = vec![0.0_f64; m * m];
    let mut rhs = vec![0.0_f64; m];
    let sign_hankel = if symmetry == FirSymmetry::Symmetric {
        1.0
    } else {
        -1.0
    };

    for band in bands {
        let w0 = TAU * band.freq_start_hz / sample_rate_hz;
        let w1 = TAU * band.freq_end_hz / sample_rate_hz;
        let w_sq = band.weight * band.weight;

        for r in 0..m {
            let ar = alpha_of(r);
            let int_d = if symmetry == FirSymmetry::Symmetric {
                integrate_linear_cos(ar, w0, w1, band.gain_start, band.gain_end)
            } else {
                integrate_linear_sin(ar, w0, w1, band.gain_start, band.gain_end)
            };
            rhs[r] += w_sq * int_d;

            for c in r..m {
                let ac = alpha_of(c);
                let q_val =
                    0.5 * (integrate_cos(ar - ac, w0, w1) + sign_hankel * integrate_cos(ar + ac, w0, w1));
                q_mat[r * m + c] += w_sq * q_val;
            }
        }
    }

    for r in 0..m {
        for c in 0..r {
            q_mat[r * m + c] = q_mat[c * m + r];
        }
    }

    let coeffs = solve_spd_or_pivoted(&q_mat, &rhs, m)?;
    let mut taps = vec![0.0_f64; num_taps];

    match (symmetry, even) {
        (FirSymmetry::Symmetric, false) => {
            let center = (num_taps - 1) / 2;
            taps[center] = coeffs[0];
            for (k, &ak) in coeffs.iter().enumerate().skip(1) {
                let half = 0.5 * ak;
                taps[center - k] = half;
                taps[center + k] = half;
            }
        }
        (FirSymmetry::Symmetric, true) => {
            let half_n = num_taps / 2;
            for (k, &ak) in coeffs.iter().enumerate() {
                let half = 0.5 * ak;
                taps[half_n - 1 - k] = half;
                taps[half_n + k] = half;
            }
        }
        (FirSymmetry::Antisymmetric, false) => {
            let center = (num_taps - 1) / 2;
            taps[center] = 0.0;
            for (k, &ak) in coeffs.iter().enumerate() {
                let dist = k + 1;
                let half = 0.5 * ak;
                taps[center - dist] = half;
                taps[center + dist] = -half;
            }
        }
        (FirSymmetry::Antisymmetric, true) => {
            let half_n = num_taps / 2;
            for (k, &ak) in coeffs.iter().enumerate() {
                let half = 0.5 * ak;
                taps[half_n - 1 - k] = half;
                taps[half_n + k] = -half;
            }
        }
        (FirSymmetry::General, _) => unreachable!(),
    }

    FirFilter::from_taps_with_symmetry(taps, symmetry)
}

#[inline]
fn integrate_cos(alpha: f64, w0: f64, w1: f64) -> f64 {
    let half = 0.5 * (w1 - w0);
    let mid = 0.5 * (w0 + w1);
    let ah = alpha * half;
    if ah.abs() < 1e-4 {
        let ah2 = ah * ah;
        let sinc = 1.0 - ah2 / 6.0 + ah2 * ah2 / 120.0;
        2.0 * half * sinc * (alpha * mid).cos()
    } else {
        2.0 * (alpha * mid).cos() * ah.sin() / alpha
    }
}

/// Cancellation-free integral $\int_{w_0}^{w_1} D(w) \cos(\alpha w)\,dw$ for linear $D(w)$.
#[inline]
fn integrate_linear_cos(alpha: f64, w0: f64, w1: f64, d0: f64, d1: f64) -> f64 {
    let dw = w1 - w0;
    let half = 0.5 * dw;
    let mid = 0.5 * (w0 + w1);
    let d_mid = 0.5 * (d0 + d1);
    let slope = (d1 - d0) / dw;
    let ah = alpha * half;
    let (s_mid, c_mid) = (alpha * mid).sin_cos();

    if ah.abs() < 1e-3 {
        let ah2 = ah * ah;
        let sinc = 1.0 - ah2 / 6.0 + ah2 * ah2 / 120.0;
        let u_int =
            2.0 * half * half * half * alpha * (1.0 / 3.0 - ah2 / 30.0 + ah2 * ah2 / 840.0);
        d_mid * c_mid * (2.0 * half * sinc) - slope * s_mid * u_int
    } else {
        let (s_ah, c_ah) = ah.sin_cos();
        let c_term = d_mid * c_mid * (2.0 * s_ah / alpha);
        let u_int = 2.0 * (s_ah - ah * c_ah) / (alpha * alpha);
        c_term - slope * s_mid * u_int
    }
}

/// Cancellation-free integral $\int_{w_0}^{w_1} D(w) \sin(\alpha w)\,dw$ for linear $D(w)$.
#[inline]
fn integrate_linear_sin(alpha: f64, w0: f64, w1: f64, d0: f64, d1: f64) -> f64 {
    let dw = w1 - w0;
    let half = 0.5 * dw;
    let mid = 0.5 * (w0 + w1);
    let d_mid = 0.5 * (d0 + d1);
    let slope = (d1 - d0) / dw;
    let ah = alpha * half;
    let (s_mid, c_mid) = (alpha * mid).sin_cos();

    if ah.abs() < 1e-3 {
        let ah2 = ah * ah;
        let sinc = 1.0 - ah2 / 6.0 + ah2 * ah2 / 120.0;
        let u_int =
            2.0 * half * half * half * alpha * (1.0 / 3.0 - ah2 / 30.0 + ah2 * ah2 / 840.0);
        d_mid * s_mid * (2.0 * half * sinc) + slope * c_mid * u_int
    } else {
        let (s_ah, c_ah) = ah.sin_cos();
        let s_term = d_mid * s_mid * (2.0 * s_ah / alpha);
        let u_int = 2.0 * (s_ah - ah * c_ah) / (alpha * alpha);
        s_term + slope * c_mid * u_int
    }
}

/// Solves $Q x = b$ via Cholesky factorization, falling back to Gaussian elimination with partial pivoting.
fn solve_spd_or_pivoted(q_mat: &[f64], rhs: &[f64], n: usize) -> FilterResult<Vec<f64>> {
    // 1. Direkter Cholesky-Versuch (SPD-Gram-Matrix).
    if let Some(x) = try_cholesky_solve(q_mat, rhs, n) {
        return Ok(x);
    }

    // 2. Fallback: Gaussian elimination with partial pivoting and slight diagonal regularisation.
    let q_max = (0..n)
        .map(|i| q_mat[i * n + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let mut a = q_mat.to_vec();
    for i in 0..n {
        a[i * n + i] += 1e-15 * q_max;
    }
    let mut b = rhs.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-18 * q_max {
            return Err(FilterError::InvalidCoefficients {
                context: "firls: Gram-Matrix ist singulär (Bandbreite zu schmal)",
            });
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }
        let piv = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / piv;
            if factor == 0.0 {
                continue;
            }
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row * n + k] * x[k];
        }
        let val = sum / a[row * n + row];
        if !val.is_finite() {
            return Err(FilterError::InvalidCoefficients {
                context: "firls: Lösung enthält nicht-endliche Werte",
            });
        }
        x[row] = val;
    }
    Ok(x)
}

fn try_cholesky_solve(q_mat: &[f64], rhs: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = q_mat[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        let v = sum / l[i * n + i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

// ---------------------------------------------------------------------------
// Parks-McClellan / Baryzentrischer Remez-Austausch (remez, remezord)
// ---------------------------------------------------------------------------

/// Designs an optimal equiripple linear-phase FIR filter (`RemezType::Bandpass`,
/// type I/II; cf. `scipy.signal.remez`).
///
/// # Arguments
/// * `num_taps` - Number of filter coefficients.
/// * `bands` - Sorted, non-overlapping band specifications (gain and weight).
/// * `sample_rate_hz` - Sampling rate in Hz.
///
/// # Returns
/// The designed [`FirFilter`].
///
/// # Errors
/// Returns a `FilterError` for invalid tap counts, bands or sampling rates, or if the
/// exchange algorithm fails to converge.
///
/// # Examples
/// ```
/// use filter_design::{FirBandSpec, remez};
///
/// let bands = [
///     FirBandSpec::passband(0.0, 100.0, 1.0),
///     FirBandSpec::stopband(150.0, 500.0, 1.0),
/// ];
/// let fir = remez(41, &bands, 1000.0)?;
/// assert_eq!(fir.num_taps(), 41);
/// let taps = fir.taps();
/// assert!((taps[0] - taps[40]).abs() < 1e-9);
/// let dc: f64 = taps.iter().sum();
/// assert!((dc - 1.0).abs() < 0.2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn remez(
    num_taps: usize,
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
) -> FilterResult<FirFilter> {
    remez_with_config(num_taps, bands, sample_rate_hz, RemezConfig::default())
}

/// Designs an optimal equiripple FIR filter using barycentric Remez exchange
/// (supports `Bandpass`, `Differentiator` and `Hilbert` for types I-IV).
///
/// # Arguments
/// * `num_taps` - Number of filter coefficients.
/// * `bands` - Sorted, non-overlapping band specifications (gain and weight).
/// * `sample_rate_hz` - Sampling rate in Hz.
/// * `config` - Filter type, grid density and iteration limit.
///
/// # Returns
/// The designed [`FirFilter`].
///
/// # Errors
/// Returns a `FilterError` for invalid parameters or if the algorithm fails to converge.
///
/// # Examples
/// ```
/// use filter_design::{FirBandSpec, RemezConfig, RemezType, remez_with_config};
///
/// let bands = [FirBandSpec::flat(50.0, 450.0, 1.0, 1.0)];
/// let cfg = RemezConfig::new(RemezType::Hilbert).with_grid_density(32);
/// let fir = remez_with_config(31, &bands, 1000.0, cfg)?;
/// let taps = fir.taps();
/// assert_eq!(taps.len(), 31);
/// assert!((taps[0] + taps[30]).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn remez_with_config(
    num_taps: usize,
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
    config: RemezConfig,
) -> FilterResult<FirFilter> {
    if config.grid_density < 4 {
        return Err(FilterError::InvalidGridSize {
            count: config.grid_density,
            min: 4,
        });
    }
    if config.max_iter == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if num_taps == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }

    let symmetry = match config.filter_type {
        RemezType::Bandpass => FirSymmetry::Symmetric,
        RemezType::Differentiator | RemezType::Hilbert => FirSymmetry::Antisymmetric,
    };
    if symmetry == FirSymmetry::Antisymmetric && num_taps < 2 {
        return Err(FilterError::InvalidOrder(num_taps));
    }
    validate_bands(bands, sample_rate_hz, symmetry, num_taps)?;

    let even = num_taps.is_multiple_of(2);
    let r = match (symmetry, even) {
        (FirSymmetry::Symmetric, false) => num_taps.div_ceil(2),
        (FirSymmetry::Symmetric, true) => num_taps / 2,
        (FirSymmetry::Antisymmetric, _) => num_taps / 2,
        (FirSymmetry::General, _) => unreachable!(),
    };
    if r == 0 {
        return FirFilter::from_taps_with_symmetry(vec![0.0; num_taps], symmetry);
    }

    let q_fn = |w: f64| -> f64 {
        match (symmetry, even) {
            (FirSymmetry::Symmetric, false) => 1.0,
            (FirSymmetry::Symmetric, true) => (0.5 * w).cos(),
            (FirSymmetry::Antisymmetric, false) => w.sin(),
            (FirSymmetry::Antisymmetric, true) => (0.5 * w).sin(),
            (FirSymmetry::General, _) => unreachable!(),
        }
    };

    // Build a dense frequency grid per band and remember the band boundaries.
    let total_w: f64 = bands
        .iter()
        .map(|b| TAU * (b.freq_end_hz - b.freq_start_hz) / sample_rate_hz)
        .sum();
    let target_pts = (config.grid_density * r).max(64) as f64;
    let dw = (total_w / target_pts).min(PI / target_pts);

    let mut grid_w = Vec::new();
    let mut grid_d = Vec::new();
    let mut grid_wt = Vec::new();
    let mut band_ranges: Vec<(usize, usize)> = Vec::with_capacity(bands.len());

    let has_dc_zero = symmetry == FirSymmetry::Antisymmetric;
    let has_nyq_zero = (symmetry == FirSymmetry::Symmetric && even)
        || (symmetry == FirSymmetry::Antisymmetric && !even);

    for b in bands {
        let w0 = TAU * b.freq_start_hz / sample_rate_hz;
        let w1 = TAU * b.freq_end_hz / sample_rate_hz;
        let mut w_start = w0;
        let mut w_end = w1;

        if has_dc_zero && w_start < 1e-9 {
            w_start = (0.5 * dw).min(0.25 * w1);
        }
        if has_nyq_zero && (PI - w_end) < 1e-9 {
            w_end = (PI - 0.5 * dw).max(0.75 * PI + 0.25 * w0);
        }

        let n_pts = (((w_end - w_start) / dw).ceil() as usize + 1).max(8);
        let start_idx = grid_w.len();
        let is_nonzero_band = b.gain_start.abs().max(b.gain_end.abs()) > 1e-12;

        for k in 0..n_pts {
            let w = w_start + (w_end - w_start) * (k as f64) / ((n_pts - 1) as f64);
            let frac = if w1 > w0 { (w - w0) / (w1 - w0) } else { 0.0 };
            let d = b.gain_start + (b.gain_end - b.gain_start) * frac;
            let eff_wt = if config.filter_type == RemezType::Differentiator && is_nonzero_band {
                b.weight / (w / PI).max(1e-5)
            } else {
                b.weight
            };
            let qw = q_fn(w);
            grid_w.push(w);
            grid_d.push(d / qw);
            grid_wt.push(eff_wt * qw);
        }
        band_ranges.push((start_idx, grid_w.len()));
    }

    let ng = grid_w.len();
    if ng < r + 1 {
        return Err(FilterError::InvalidGridSize {
            count: ng,
            min: r + 1,
        });
    }
    let grid_x: Vec<f64> = grid_w.iter().map(|&w| w.cos()).collect();

    // Slightly asymmetric initialisation avoids parity degeneracy (z. B. Hilbert N = 4k + 3).
    let mut ext = Vec::with_capacity(r + 1);
    for i in 0..=r {
        let idx = (((i as f64) + 0.23) * ((ng - 1) as f64) / ((r as f64) + 0.61)).round() as usize;
        let idx = idx.min(ng - 1);
        ext.push(idx);
    }
    for i in 1..=r {
        if ext[i] <= ext[i - 1] {
            ext[i] = ext[i - 1] + 1;
        }
    }
    if ext[r] >= ng {
        ext[r] = ng - 1;
        for i in (0..r).rev() {
            if ext[i] >= ext[i + 1] {
                ext[i] = ext[i + 1] - 1;
            }
        }
    }

    let mut converged = false;
    let mut final_xs = Vec::with_capacity(r);
    let mut final_gamma = Vec::with_capacity(r);
    let mut final_y = Vec::with_capacity(r);

    let mut ln_b = vec![0.0_f64; r + 1];
    let mut beta = vec![0.0_f64; r + 1];
    let mut err = vec![0.0_f64; ng];

    for iter in 0..config.max_iter {
        let xs: Vec<f64> = ext.iter().map(|&idx| grid_x[idx]).collect();

        // Logarithmically scaled barycentric weights (overflow/underflow safe for high r).
        let mut mx_ln = f64::NEG_INFINITY;
        for i in 0..=r {
            let mut s = 0.0_f64;
            for j in 0..=r {
                if i != j {
                    let diff = (xs[i] - xs[j]).abs().max(f64::MIN_POSITIVE);
                    s -= diff.ln();
                }
            }
            ln_b[i] = s;
            if s > mx_ln {
                mx_ln = s;
            }
        }
        for i in 0..=r {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            beta[i] = sign * (ln_b[i] - mx_ln).exp();
        }

        let mut num_d = 0.0_f64;
        let mut den_d = 0.0_f64;
        for i in 0..=r {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            let idx = ext[i];
            num_d += beta[i] * grid_d[idx];
            den_d += beta[i] * sign / grid_wt[idx];
        }
        if !den_d.is_finite() || den_d == 0.0 {
            return Err(FilterError::ConvergenceFailure {
                context: "FirFilter::design_remez (baryzentrischer Nenner Null)",
                iterations: config.max_iter,
            });
        }
        let delta = num_d / den_d;

        let xr = xs[r];
        final_xs.clear();
        final_gamma.clear();
        final_y.clear();
        for i in 0..r {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            final_xs.push(xs[i]);
            final_gamma.push(beta[i] * (xs[i] - xr));
            final_y.push(grid_d[ext[i]] - sign * delta / grid_wt[ext[i]]);
        }

        let mut max_abs_err = 0.0_f64;
        for g in 0..ng {
            let px = eval_barycentric(grid_x[g], &final_xs, &final_gamma, &final_y);
            let e = grid_wt[g] * (grid_d[g] - px);
            err[g] = e;
            let ae = e.abs();
            if ae > max_abs_err {
                max_abs_err = ae;
            }
        }

        // Collect local extrema per band (each band edge is a one-sided boundary extremum).
        let mut cand: Vec<usize> = Vec::with_capacity(r + 4);
        for &(start, end) in &band_ranges {
            let len = end - start;
            if len == 0 {
                continue;
            }
            for g in start..end {
                let e = err[g];
                let is_ext = if len == 1 {
                    true
                } else if g == start {
                    (e >= 0.0 && e >= err[g + 1]) || (e < 0.0 && e <= err[g + 1])
                } else if g + 1 == end {
                    (e >= 0.0 && e >= err[g - 1]) || (e < 0.0 && e <= err[g - 1])
                } else {
                    (e >= 0.0
                        && e >= err[g - 1]
                        && e >= err[g + 1]
                        && (e > err[g - 1] || e > err[g + 1]))
                        || (e < 0.0
                            && e <= err[g - 1]
                            && e <= err[g + 1]
                            && (e < err[g - 1] || e < err[g + 1]))
                };
                if is_ext {
                    if let Some(&last) = cand.last()
                        && (err[last] >= 0.0) == (e >= 0.0)
                    {
                        if e.abs() > err[last].abs()
                            && let Some(slot) = cand.last_mut()
                        {
                            *slot = g;
                        }
                    } else {
                        cand.push(g);
                    }
                }
            }
        }

        trim_extrema_pmc(&mut cand, &err, r + 1);

        let abs_delta = delta.abs();
        if (max_abs_err - abs_delta) <= 1e-9 * abs_delta.max(1e-12) {
            converged = true;
            break;
        }
        if cand.len() < r + 1 {
            break;
        }
        if cand == ext {
            // Accept exact discrete-grid fixed points when the inter-grid gap is small.
            converged = (max_abs_err - abs_delta) <= 1e-6 * abs_delta.max(1e-12)
                || (iter >= 2 && max_abs_err <= 1.05 * abs_delta);
            break;
        }
        ext = cand;
    }

    if !converged {
        return Err(FilterError::ConvergenceFailure {
            context: "FirFilter::design_remez",
            iterations: config.max_iter,
        });
    }

    // Reconstruct coefficients via an exact N-point IFFT of H(e^{j 2π m / N}).
    let mut h_spec = vec![Complex64::new(0.0, 0.0); num_taps];
    let tau = 0.5 * ((num_taps - 1) as f64);
    for m in 0..=(num_taps / 2) {
        let wm = TAU * (m as f64) / (num_taps as f64);
        let amp = q_fn(wm) * eval_barycentric(wm.cos(), &final_xs, &final_gamma, &final_y);
        let (sp, cp) = (-wm * tau).sin_cos();
        let phase = Complex64::new(cp, sp);
        let val = match config.filter_type {
            RemezType::Bandpass => phase * amp,
            RemezType::Differentiator => Complex64::new(0.0, amp) * phase,
            RemezType::Hilbert => Complex64::new(0.0, -amp) * phase,
        };
        h_spec[m] = val;
        if m > 0 && 2 * m != num_taps {
            h_spec[num_taps - m] = val.conj();
        }
    }
    if even {
        let nyq_idx = num_taps / 2;
        if config.filter_type == RemezType::Bandpass {
            h_spec[nyq_idx] = Complex64::new(0.0, 0.0);
        } else {
            h_spec[nyq_idx] = Complex64::new(h_spec[nyq_idx].re, 0.0);
        }
    }

    fft_in_place(&mut h_spec, true);
    let mut taps: Vec<f64> = h_spec.into_iter().map(|z| z.re).collect();

    // Exakte Symmetrie / Antisymmetrie erzwingen.
    for i in 0..(num_taps / 2) {
        match symmetry {
            FirSymmetry::Symmetric => {
                let avg = 0.5 * (taps[i] + taps[num_taps - 1 - i]);
                taps[i] = avg;
                taps[num_taps - 1 - i] = avg;
            }
            FirSymmetry::Antisymmetric => {
                let avg = 0.5 * (taps[i] - taps[num_taps - 1 - i]);
                taps[i] = avg;
                taps[num_taps - 1 - i] = -avg;
            }
            FirSymmetry::General => unreachable!(),
        }
    }
    if symmetry == FirSymmetry::Antisymmetric && !even {
        taps[num_taps / 2] = 0.0;
    }

    FirFilter::from_taps_with_symmetry(taps, symmetry)
}

/// Trims surplus alternating extrema following Parks-McClellan (1972):
/// for an excess of `>= 2`, the extremum with the smallest magnitude is removed together with
/// its smaller neighbour, so that strict sign alternation and all largest peaks are preserved.
fn trim_extrema_pmc(cand: &mut Vec<usize>, err: &[f64], target: usize) {
    while cand.len() > target {
        let extra = cand.len() - target;
        if extra >= 2 {
            let mut j_min = 0usize;
            let mut min_abs = err[cand[0]].abs();
            for (j, &idx) in cand.iter().enumerate().skip(1) {
                let a = err[idx].abs();
                if a < min_abs {
                    min_abs = a;
                    j_min = j;
                }
            }
            if j_min == 0 {
                cand.remove(0);
            } else if j_min + 1 == cand.len() {
                cand.pop();
            } else if err[cand[j_min - 1]].abs() <= err[cand[j_min + 1]].abs() {
                cand.remove(j_min);
                cand.remove(j_min - 1);
            } else {
                cand.remove(j_min + 1);
                cand.remove(j_min);
            }
        } else if err[cand[0]].abs() <= err[cand[cand.len() - 1]].abs() {
            cand.remove(0);
        } else {
            cand.pop();
        }
    }
}

#[inline]
fn eval_barycentric(x: f64, xs: &[f64], gamma: &[f64], y: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..xs.len() {
        let diff = x - xs[i];
        if diff.abs() <= 1e-14 {
            return y[i];
        }
        let t = gamma[i] / diff;
        num += t * y[i];
        den += t;
    }
    num / den
}

/// Estimates the required number of taps of an equiripple FIR filter using the
/// Herrmann-Rabiner-Chan formula (1973), from the transition width and the maximum linear
/// deviations `delta_pass` / `delta_stop`.
///
/// # Arguments
/// * `transition_width_hz` - Transition bandwidth in Hz (`0 < width < fs / 2`).
/// * `delta_pass` - Maximum linear passband deviation (`0 < delta_pass < 1`).
/// * `delta_stop` - Maximum linear stopband deviation (`0 < delta_stop < 1`).
/// * `sample_rate_hz` - Sampling rate in Hz.
///
/// # Returns
/// The estimated number of taps.
///
/// # Errors
/// Returns a `FilterError` for invalid arguments or if the estimate exceeds `MAX_FIR_TAPS`.
///
/// # Examples
/// ```
/// use filter_design::remezord_bands;
///
/// let wide = remezord_bands(100.0, 0.01, 0.001, 1000.0)?;
/// let narrow = remezord_bands(20.0, 0.01, 0.001, 1000.0)?;
/// assert!(narrow > wide);
/// assert!(remezord_bands(-1.0, 0.01, 0.001, 1000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn remezord_bands(
    transition_width_hz: f64,
    delta_pass: f64,
    delta_stop: f64,
    sample_rate_hz: f64,
) -> FilterResult<usize> {
    validate_sample_rate(sample_rate_hz)?;
    let nyquist = 0.5 * sample_rate_hz;
    if !transition_width_hz.is_finite()
        || transition_width_hz <= 0.0
        || transition_width_hz >= nyquist
    {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: transition_width_hz,
            nyquist_hz: nyquist,
        });
    }
    if !delta_pass.is_finite() || delta_pass <= 0.0 || delta_pass >= 1.0 {
        return Err(FilterError::InvalidParameter {
            name: "delta_pass",
            value: delta_pass,
            reason: "erfordert 0.0 < delta_pass < 1.0",
        });
    }
    if !delta_stop.is_finite() || delta_stop <= 0.0 || delta_stop >= 1.0 {
        return Err(FilterError::InvalidParameter {
            name: "delta_stop",
            value: delta_stop,
            reason: "erfordert 0.0 < delta_stop < 1.0",
        });
    }

    let df = transition_width_hz / sample_rate_hz;
    let lp = delta_pass.log10();
    let ls = delta_stop.log10();

    let d_inf = (0.005_309 * lp * lp + 0.071_14 * lp - 0.476_1) * ls
        - (0.002_66 * lp * lp + 0.594_1 * lp + 0.427_8);
    let f_k = 11.012_17 + 0.512_44 * (lp - ls);
    let order = ((d_inf - f_k * df * df) / df).ceil().max(2.0) as usize;
    let num_taps = order.saturating_add(1);
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }
    Ok(num_taps)
}

/// Estimates the minimal equiripple tap count and band specifications for a digital [`FilterMaskSpec`].
///
/// # Arguments
/// * `spec` - Tolerance mask; `sample_rate_hz` must be `Some`.
///
/// # Returns
/// A [`RemezOrderEstimate`] with the tap count and weighted band specifications.
///
/// # Errors
/// Returns a `FilterError` if the sampling rate is missing, the ripple specification or the
/// band edges are invalid, or the estimate exceeds the tap limit.
///
/// # Examples
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec, remezord};
///
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 100.0, stop_hz: 150.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: Some(1000.0),
/// };
/// let est = remezord(&spec)?;
/// assert!(est.num_taps > 3);
/// assert_eq!(est.bands.len(), 2);
///
/// let analog = FilterMaskSpec { sample_rate_hz: None, ..spec };
/// assert!(remezord(&analog).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn remezord(spec: &FilterMaskSpec) -> FilterResult<RemezOrderEstimate> {
    let fs = spec.sample_rate_hz.ok_or(FilterError::MissingSampleRate)?;
    validate_sample_rate(fs)?;
    if !spec.gpass_db.is_finite()
        || !spec.gstop_db.is_finite()
        || spec.gpass_db <= 0.0
        || spec.gpass_db >= spec.gstop_db
    {
        return Err(FilterError::InvalidRippleSpec {
            gpass_db: spec.gpass_db,
            gstop_db: spec.gstop_db,
        });
    }

    let nyquist = 0.5 * fs;
    let hi_p = 10.0_f64.powf(spec.gpass_db / 20.0);
    let lo_p = 10.0_f64.powf(-spec.gpass_db / 20.0);
    let d_pass = 0.5 * (hi_p + lo_p);
    let delta_p_abs = 0.5 * (hi_p - lo_p);
    let delta_p_rel = (hi_p - 1.0) / (hi_p + 1.0);
    let delta_s_abs = 10.0_f64.powf(-spec.gstop_db / 20.0);
    let delta_s_rel = delta_s_abs / d_pass;
    let stop_weight = delta_p_abs / delta_s_abs;

    let (bands, transition_hz, force_odd) = match spec.edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            if !pass_hz.is_finite()
                || !stop_hz.is_finite()
                || pass_hz <= 0.0
                || pass_hz >= stop_hz
                || stop_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_hz,
                    high_hz: stop_hz,
                });
            }
            (
                vec![
                    FirBandSpec::flat(0.0, pass_hz, d_pass, 1.0),
                    FirBandSpec::stopband(stop_hz, nyquist, stop_weight),
                ],
                stop_hz - pass_hz,
                true,
            )
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            if !stop_hz.is_finite()
                || !pass_hz.is_finite()
                || stop_hz <= 0.0
                || stop_hz >= pass_hz
                || pass_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_hz,
                    high_hz: pass_hz,
                });
            }
            (
                vec![
                    FirBandSpec::stopband(0.0, stop_hz, stop_weight),
                    FirBandSpec::flat(pass_hz, nyquist, d_pass, 1.0),
                ],
                pass_hz - stop_hz,
                true,
            )
        }
        BandEdgesSpec::Bandpass {
            stop_low_hz,
            pass_low_hz,
            pass_high_hz,
            stop_high_hz,
        } => {
            if !stop_low_hz.is_finite()
                || !pass_low_hz.is_finite()
                || !pass_high_hz.is_finite()
                || !stop_high_hz.is_finite()
                || stop_low_hz <= 0.0
                || stop_low_hz >= pass_low_hz
                || pass_low_hz >= pass_high_hz
                || pass_high_hz >= stop_high_hz
                || stop_high_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_low_hz,
                    high_hz: stop_high_hz,
                });
            }
            (
                vec![
                    FirBandSpec::stopband(0.0, stop_low_hz, stop_weight),
                    FirBandSpec::flat(pass_low_hz, pass_high_hz, d_pass, 1.0),
                    FirBandSpec::stopband(stop_high_hz, nyquist, stop_weight),
                ],
                (pass_low_hz - stop_low_hz).min(stop_high_hz - pass_high_hz),
                true,
            )
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            stop_low_hz,
            stop_high_hz,
            pass_high_hz,
        } => {
            if !pass_low_hz.is_finite()
                || !stop_low_hz.is_finite()
                || !stop_high_hz.is_finite()
                || !pass_high_hz.is_finite()
                || pass_low_hz <= 0.0
                || pass_low_hz >= stop_low_hz
                || stop_low_hz >= stop_high_hz
                || stop_high_hz >= pass_high_hz
                || pass_high_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_low_hz,
                    high_hz: pass_high_hz,
                });
            }
            (
                vec![
                    FirBandSpec::flat(0.0, pass_low_hz, d_pass, 1.0),
                    FirBandSpec::stopband(stop_low_hz, stop_high_hz, stop_weight),
                    FirBandSpec::flat(pass_high_hz, nyquist, d_pass, 1.0),
                ],
                (stop_low_hz - pass_low_hz).min(pass_high_hz - stop_high_hz),
                true,
            )
        }
    };

    let mut num_taps = remezord_bands(transition_hz, delta_p_rel, delta_s_rel, fs)?;
    if force_odd && num_taps.is_multiple_of(2) {
        num_taps = num_taps.saturating_add(1);
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }

    Ok(RemezOrderEstimate { num_taps, bands })
}

// ---------------------------------------------------------------------------
// Homomorphe Cepstrum-Minimalphasen-Faktorisierung
// ---------------------------------------------------------------------------

/// Converts a FIR filter into a minimum-phase FIR filter with the same magnitude response
/// using homomorphic cepstrum factorization.
///
/// # Arguments
/// * `fir` - Source filter (typically linear-phase).
///
/// # Returns
/// The minimum-phase [`FirFilter`] with the same number of taps.
///
/// # Errors
/// Returns a `FilterError` if the filter is empty or the transformation fails.
///
/// # Examples
/// ```
/// use filter_design::{FirBandSpec, minimum_phase, remez};
///
/// let bands = [
///     FirBandSpec::passband(0.0, 100.0, 1.0),
///     FirBandSpec::stopband(150.0, 500.0, 1.0),
/// ];
/// let lin = remez(31, &bands, 1000.0)?;
/// let min = minimum_phase(&lin)?;
/// assert_eq!(min.num_taps(), lin.num_taps());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimum_phase(fir: &FirFilter) -> FilterResult<FirFilter> {
    minimum_phase_with_config(fir, MinimumPhaseConfig::default())
}

/// Converts a FIR filter into a minimum-phase FIR filter according to a [`MinimumPhaseConfig`]
/// (`preserve_magnitude` or `half_order_sqrt`).
///
/// # Arguments
/// * `fir` - Source filter (typically linear-phase).
/// * `config` - Selects full-magnitude or square-root (half-length) mode and the FFT size.
///
/// # Returns
/// The minimum-phase [`FirFilter`].
///
/// # Errors
/// Returns a `FilterError` if the filter is empty, the FFT size is too small, or the
/// transformation fails.
///
/// # Examples
/// ```
/// use filter_design::{FirBandSpec, MinimumPhaseConfig, minimum_phase_with_config, remez};
///
/// let bands = [
///     FirBandSpec::passband(0.0, 100.0, 1.0),
///     FirBandSpec::stopband(150.0, 500.0, 1.0),
/// ];
/// let lin = remez(31, &bands, 1000.0)?;
/// let half = minimum_phase_with_config(&lin, MinimumPhaseConfig::half_order_sqrt())?;
/// assert!(half.num_taps() < lin.num_taps());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimum_phase_with_config(
    fir: &FirFilter,
    config: MinimumPhaseConfig,
) -> FilterResult<FirFilter> {
    let taps = fir.taps();
    let n = taps.len();
    if n == 1 {
        let v = if config.half_magnitude {
            taps[0].abs().sqrt()
        } else {
            taps[0].abs()
        };
        return FirFilter::from_taps(vec![v]);
    }

    let n_fft = match config.n_fft {
        Some(custom) => {
            if custom < n {
                return Err(FilterError::InvalidGridSize {
                    count: custom,
                    min: n,
                });
            }
            custom.max(4).next_power_of_two()
        }
        // Keep >= 16x oversampling for all filter lengths without silently truncating at 65,536.
        None => {
            let target = if n <= 256 {
                256usize.saturating_mul(n).max(4_096)
            } else {
                16usize.saturating_mul(n).max(65_536)
            };
            target.next_power_of_two()
        }
    };

    let plan = RealFftPlan::new(n_fft)?;
    let spec_len = plan.spectrum_len();
    let mut time_buf = vec![0.0_f64; n_fft];
    time_buf[..n].copy_from_slice(taps);

    let mut spec = vec![Complex64::new(0.0, 0.0); spec_len];
    plan.rfft(&time_buf, &mut spec)?;

    let out_len = if config.half_magnitude {
        n.div_ceil(2)
    } else {
        n
    };

    let is_type1 = fir.symmetry() == FirSymmetry::Symmetric && !n.is_multiple_of(2);
    if config.half_magnitude && is_type1 {
        // Spectral factorization of a lifted non-negative Type-I zero-phase response
        // avoids sqrt(|A(w)|) cusps at simple sign-changing stopband zeros.
        let delay = ((n - 1) / 2) as f64;
        let mut amp = Vec::with_capacity(spec_len);
        let mut a_hi = f64::NEG_INFINITY;
        let mut a_lo = f64::INFINITY;
        for (k, &s) in spec.iter().enumerate() {
            let angle = TAU * (k as f64) * delay / (n_fft as f64);
            let (si, co) = angle.sin_cos();
            let a = s.re * co - s.im * si;
            a_hi = a_hi.max(a);
            a_lo = a_lo.min(a);
            amp.push(a);
        }
        let a_max = a_hi.abs().max(a_lo.abs());
        if a_max == 0.0 {
            return FirFilter::from_taps(vec![0.0; out_len]);
        }
        let sign = if a_hi >= -a_lo { 1.0 } else { -1.0 };
        let a_peak = if sign > 0.0 { a_hi } else { -a_lo };
        let lift = if sign > 0.0 {
            (-a_lo).max(0.0)
        } else {
            a_hi.max(0.0)
        };
        let norm = a_peak / (a_peak + lift);
        let eps = (1e-12 * a_peak).max(1e-30);
        for (dst, a) in spec.iter_mut().zip(amp) {
            let a_pos = (sign * a + lift).max(0.0) * norm + eps;
            *dst = Complex64::new(0.5 * a_pos.ln(), 0.0);
        }
    } else {
        let m_max = spec.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
        if m_max == 0.0 {
            return FirFilter::from_taps(vec![0.0; out_len]);
        }
        // Adaptive floor (-300 dB) avoids clamping high-attenuation Dolph-Chebyshev windows.
        let eps_sq = (1e-15 * m_max).powi(2);
        let scale = if config.half_magnitude { 0.25 } else { 0.5 };
        for bin in &mut spec {
            let mag_sq = bin.norm_sqr();
            *bin = Complex64::new(scale * (mag_sq + eps_sq).ln(), 0.0);
        }
    }

    // Real cepstrum and causal minimum-phase folding.
    plan.irfft(&mut spec, &mut time_buf)?;
    let half = n_fft / 2;
    for s in &mut time_buf[1..half] {
        *s *= 2.0;
    }
    time_buf[(half + 1)..n_fft].fill(0.0);

    // Back to the frequency domain, exponentiate and transform into the time-domain filter.
    plan.rfft(&time_buf, &mut spec)?;
    for bin in &mut spec {
        *bin = bin.exp();
    }
    plan.irfft(&mut spec, &mut time_buf)?;

    time_buf.truncate(out_len);
    FirFilter::from_taps(time_buf)
}

// ---------------------------------------------------------------------------
// Convenience methods directly on FirFilter
// ---------------------------------------------------------------------------

impl FirFilter {
    /// Designs a symmetric weighted least-squares FIR filter (see [`firls`]).
    ///
    /// # Arguments
    /// * `num_taps` - Number of filter coefficients.
    /// * `bands` - Sorted, non-overlapping band specifications.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// The designed filter.
    ///
    /// # Errors
    /// See [`firls`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirBandSpec, FirFilter};
    ///
    /// let bands = [
    ///     FirBandSpec::passband(0.0, 100.0, 1.0),
    ///     FirBandSpec::stopband(150.0, 500.0, 1.0),
    /// ];
    /// let fir = FirFilter::design_ls(31, &bands, 1000.0)?;
    /// assert_eq!(fir.num_taps(), 31);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_ls(
        num_taps: usize,
        bands: &[FirBandSpec],
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        firls(num_taps, bands, sample_rate_hz)
    }

    /// Designs a weighted least-squares FIR filter with an explicit [`FirSymmetry`]
    /// (see [`firls_with_symmetry`]).
    ///
    /// # Arguments
    /// * `num_taps` - Number of filter coefficients.
    /// * `bands` - Sorted, non-overlapping band specifications.
    /// * `symmetry` - Symmetry class of the impulse response.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// The designed filter.
    ///
    /// # Errors
    /// See [`firls_with_symmetry`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirBandSpec, FirFilter, FirSymmetry};
    ///
    /// let bands = [FirBandSpec::flat(50.0, 450.0, 1.0, 1.0)];
    /// let fir = FirFilter::design_ls_with_symmetry(31, &bands, FirSymmetry::Antisymmetric, 1000.0)?;
    /// assert_eq!(fir.num_taps(), 31);
    /// assert!(fir.taps()[15].abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_ls_with_symmetry(
        num_taps: usize,
        bands: &[FirBandSpec],
        symmetry: FirSymmetry,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        firls_with_symmetry(num_taps, bands, symmetry, sample_rate_hz)
    }

    /// Designs an optimal equiripple linear-phase FIR filter (see [`remez`]).
    ///
    /// # Arguments
    /// * `num_taps` - Number of filter coefficients.
    /// * `bands` - Sorted, non-overlapping band specifications.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// The designed filter.
    ///
    /// # Errors
    /// See [`remez`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirBandSpec, FirFilter};
    ///
    /// let bands = [
    ///     FirBandSpec::passband(0.0, 100.0, 1.0),
    ///     FirBandSpec::stopband(150.0, 500.0, 1.0),
    /// ];
    /// let fir = FirFilter::design_remez(41, &bands, 1000.0)?;
    /// assert_eq!(fir.num_taps(), 41);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_remez(
        num_taps: usize,
        bands: &[FirBandSpec],
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        remez(num_taps, bands, sample_rate_hz)
    }

    /// Designs an optimal equiripple FIR filter with an explicit [`RemezConfig`]
    /// (see [`remez_with_config`]).
    ///
    /// # Arguments
    /// * `num_taps` - Number of filter coefficients.
    /// * `bands` - Sorted, non-overlapping band specifications.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    /// * `config` - Filter type, grid density and iteration limit.
    ///
    /// # Returns
    /// The designed filter.
    ///
    /// # Errors
    /// See [`remez_with_config`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirBandSpec, FirFilter, RemezConfig, RemezType};
    ///
    /// let bands = [FirBandSpec::flat(50.0, 450.0, 1.0, 1.0)];
    /// let cfg = RemezConfig::new(RemezType::Hilbert);
    /// let fir = FirFilter::design_remez_with_config(31, &bands, 1000.0, cfg)?;
    /// assert_eq!(fir.num_taps(), 31);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_remez_with_config(
        num_taps: usize,
        bands: &[FirBandSpec],
        sample_rate_hz: f64,
        config: RemezConfig,
    ) -> FilterResult<Self> {
        remez_with_config(num_taps, bands, sample_rate_hz, config)
    }

    /// Designs an optimal equiripple FIR filter directly from a digital [`FilterMaskSpec`]
    /// (Herrmann estimate via [`remezord`] followed by a dense verification against the mask,
    /// increasing the tap count until the mask is met).
    ///
    /// # Arguments
    /// * `spec` - Tolerance mask; `sample_rate_hz` must be `Some`.
    ///
    /// # Returns
    /// The final [`RemezOrderEstimate`] together with the designed filter.
    ///
    /// # Errors
    /// Returns a `FilterError` if the mask is invalid, the sampling rate is missing, or the
    /// mask cannot be met within the refinement limit.
    ///
    /// # Examples
    /// ```
    /// use filter_design::{BandEdgesSpec, FilterMaskSpec, FirFilter};
    ///
    /// let spec = FilterMaskSpec {
    ///     edges: BandEdgesSpec::Lowpass { pass_hz: 100.0, stop_hz: 150.0 },
    ///     gpass_db: 1.0,
    ///     gstop_db: 40.0,
    ///     sample_rate_hz: Some(1000.0),
    /// };
    /// let (est, fir) = FirFilter::design_remez_from_mask(&spec)?;
    /// assert_eq!(fir.num_taps(), est.num_taps);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_remez_from_mask(
        spec: &FilterMaskSpec,
    ) -> FilterResult<(RemezOrderEstimate, Self)> {
        let mut est = remezord(spec)?;
        let fs = spec.sample_rate_hz.ok_or(FilterError::MissingSampleRate)?;
        let nyquist = 0.5 * fs;
        let (transition_hz, force_odd) = match spec.edges {
            BandEdgesSpec::Lowpass { pass_hz, stop_hz } => (stop_hz - pass_hz, true),
            BandEdgesSpec::Highpass { stop_hz, pass_hz } => (pass_hz - stop_hz, true),
            BandEdgesSpec::Bandpass {
                stop_low_hz,
                pass_low_hz,
                pass_high_hz,
                stop_high_hz,
            } => (
                (pass_low_hz - stop_low_hz).min(stop_high_hz - pass_high_hz),
                true,
            ),
            BandEdgesSpec::Bandstop {
                pass_low_hz,
                stop_low_hz,
                stop_high_hz,
                pass_high_hz,
            } => (
                (stop_low_hz - pass_low_hz).min(pass_high_hz - stop_high_hz),
                true,
            ),
        };
        let step = if force_odd { 2 } else { 1 };

        for _ in 0..MAX_REMEZ_MASK_REFINE_ITERS {
            let filter = remez(est.num_taps, &est.bands, fs)?;
            let checks = mask_check_points(spec.edges, transition_hz, nyquist, est.num_taps);
            let eval_db = |f_hz: f64| {
                let w = PI * f_hz / nyquist;
                if filter.num_taps() % 2 == 1 {
                    type1_mag_db_omega(filter.taps(), w)
                } else {
                    mag_to_db(filter.freq_response(w).norm())
                }
            };

            let pass_ok = checks
                .pass_edges
                .iter()
                .chain(&checks.pass_interior)
                .all(|&f| (-spec.gpass_db..=spec.gpass_db).contains(&eval_db(f)));
            let stop_ok = checks
                .stop_edges
                .iter()
                .chain(&checks.stop_interior)
                .all(|&f| eval_db(f) <= -spec.gstop_db);

            if pass_ok && stop_ok {
                return Ok((est, filter));
            }

            let next_taps = est.num_taps.saturating_add(step);
            if next_taps > MAX_FIR_TAPS {
                return Err(FilterError::OrderTooHigh {
                    order: next_taps,
                    max: MAX_FIR_TAPS,
                });
            }
            est.num_taps = next_taps;
        }

        Err(FilterError::ConvergenceFailure {
            context: "FirFilter::design_remez_from_mask",
            iterations: MAX_REMEZ_MASK_REFINE_ITERS,
        })
    }

    /// Designs an equiripple Hilbert transformer (`H(e^{jω}) ≈ -j` on `[low_hz, high_hz]`).
    ///
    /// # Arguments
    /// * `num_taps` - Number of filter coefficients.
    /// * `low_hz` - Lower edge of the approximation band in Hz.
    /// * `high_hz` - Upper edge of the approximation band in Hz.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// The designed antisymmetric filter.
    ///
    /// # Errors
    /// Returns a `FilterError` for an invalid sampling rate or band, or if the design fails.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::hilbert(31, 50.0, 450.0, 1000.0)?;
    /// let taps = fir.taps();
    /// assert_eq!(taps.len(), 31);
    /// assert!((taps[0] + taps[30]).abs() < 1e-9);
    /// assert!(taps[15].abs() < 1e-9);
    /// assert!(FirFilter::hilbert(31, 450.0, 50.0, 1000.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn hilbert(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        validate_sample_rate(sample_rate_hz)?;
        validate_digital_band(low_hz, high_hz, 0.5 * sample_rate_hz)?;
        let bands = [FirBandSpec::flat(low_hz, high_hz, 1.0, 1.0)];
        remez_with_config(
            num_taps,
            &bands,
            sample_rate_hz,
            RemezConfig::new(RemezType::Hilbert),
        )
    }

    /// Designs an equiripple differentiator (`H(e^{jω}) ≈ +jω` on `[0, pass_end_hz]`).
    ///
    /// # Arguments
    /// * `num_taps` - Number of filter coefficients.
    /// * `pass_end_hz` - Upper edge of the differentiation band in Hz (`0 < pass_end_hz <= fs / 2`).
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// The designed antisymmetric filter.
    ///
    /// # Errors
    /// Returns a `FilterError` for an invalid sampling rate or band edge, or if the design fails.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::differentiator(31, 400.0, 1000.0)?;
    /// let taps = fir.taps();
    /// assert_eq!(taps.len(), 31);
    /// assert!((taps[0] + taps[30]).abs() < 1e-9);
    /// assert!(FirFilter::differentiator(31, 600.0, 1000.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn differentiator(
        num_taps: usize,
        pass_end_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        validate_sample_rate(sample_rate_hz)?;
        let nyquist = 0.5 * sample_rate_hz;
        if !pass_end_hz.is_finite() || pass_end_hz <= 0.0 || pass_end_hz > nyquist {
            return Err(FilterError::InvalidCutoff {
                cutoff_hz: pass_end_hz,
                nyquist_hz: nyquist,
            });
        }
        let w_end = TAU * pass_end_hz / sample_rate_hz;
        let bands = [FirBandSpec::linear(0.0, pass_end_hz, 0.0, w_end, 1.0)];
        remez_with_config(
            num_taps,
            &bands,
            sample_rate_hz,
            RemezConfig::new(RemezType::Differentiator),
        )
    }

    /// Converts this FIR filter into its minimum-phase variant with identical magnitude response.
    ///
    /// # Returns
    /// The minimum-phase filter.
    ///
    /// # Errors
    /// See [`minimum_phase`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirBandSpec, FirFilter};
    ///
    /// let bands = [
    ///     FirBandSpec::passband(0.0, 100.0, 1.0),
    ///     FirBandSpec::stopband(150.0, 500.0, 1.0),
    /// ];
    /// let lin = FirFilter::design_remez(31, &bands, 1000.0)?;
    /// let min = lin.to_minimum_phase()?;
    /// assert_eq!(min.num_taps(), 31);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_minimum_phase(&self) -> FilterResult<Self> {
        minimum_phase(self)
    }

    /// Converts this FIR filter into a minimum-phase filter according to a [`MinimumPhaseConfig`].
    ///
    /// # Arguments
    /// * `config` - Selects full-magnitude or square-root (half-length) mode and the FFT size.
    ///
    /// # Returns
    /// The minimum-phase filter.
    ///
    /// # Errors
    /// See [`minimum_phase_with_config`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirBandSpec, FirFilter, MinimumPhaseConfig};
    ///
    /// let bands = [
    ///     FirBandSpec::passband(0.0, 100.0, 1.0),
    ///     FirBandSpec::stopband(150.0, 500.0, 1.0),
    /// ];
    /// let lin = FirFilter::design_remez(31, &bands, 1000.0)?;
    /// let half = lin.to_minimum_phase_with_config(MinimumPhaseConfig::half_order_sqrt())?;
    /// assert!(half.num_taps() < 31);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_minimum_phase_with_config(
        &self,
        config: MinimumPhaseConfig,
    ) -> FilterResult<Self> {
        minimum_phase_with_config(self, config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digital::fir::FirWindow;
    use crate::math::poly::Poly;
    use approx::assert_abs_diff_eq;

    #[test]
    fn extended_windows_satisfy_symmetry_and_chebyshev_sidelobes() {
        assert_eq!(
            FirWindow::Tukey { alpha: -0.1 }.coefficients(1),
            Err(FilterError::InvalidParameter {
                name: "alpha",
                value: -0.1,
                reason: "erfordert 0.0 <= alpha <= 1.0"
            })
        );
        assert!(FirWindow::Gaussian { std: 0.0 }.coefficients(1).is_err());
        assert!(
            FirWindow::DolphChebyshev { atten_db: -10.0 }
                .coefficients(1)
                .is_err()
        );
        assert!(
            FirWindow::DolphChebyshev { atten_db: 400.0 }
                .coefficients(1)
                .is_err()
        );

        for win in [
            FirWindow::Tukey { alpha: 0.5 },
            FirWindow::FlatTop,
            FirWindow::Gaussian { std: 7.0 },
            FirWindow::DolphChebyshev { atten_db: 80.0 },
        ] {
            for &n in &[32, 33] {
                let c = win.coefficients(n).unwrap();
                assert_eq!(c.len(), n);
                for i in 0..(n / 2) {
                    assert_abs_diff_eq!(c[i], c[n - 1 - i], epsilon = 1e-13);
                }
            }
        }

        // Dolph-Chebyshev achieves uniform -80 dB sidelobes.
        let dc_win = FirWindow::DolphChebyshev { atten_db: 80.0 }
            .coefficients(65)
            .unwrap();
        let f_win = FirFilter::from_taps(dc_win).unwrap();
        let (_omegas, spec) = f_win.freqz_fft(2048).unwrap();
        let peak0 = spec[0].norm();
        let mut idx = 1usize;
        while idx + 1 < spec.len() && spec[idx].norm() <= spec[idx - 1].norm() {
            idx += 1;
        }
        let mut lobes = Vec::new();
        for k in idx..(spec.len() - 1) {
            let m = spec[k].norm();
            if m > spec[k - 1].norm() && m >= spec[k + 1].norm() {
                lobes.push(20.0 * (m / peak0).log10());
            }
        }
        assert!(lobes.len() >= 10);
        for &lobe_db in &lobes {
            assert_abs_diff_eq!(lobe_db, -80.0, epsilon = 0.05);
        }
    }

    #[test]
    fn firls_types_1_to_4_are_locally_optimal_in_weighted_l2() {
        let fs = 48_000.0;
        let cases = [
            (
                21,
                FirSymmetry::Symmetric,
                vec![
                    FirBandSpec::passband(0.0, 4_000.0, 1.0),
                    FirBandSpec::stopband(7_000.0, 24_000.0, 3.0),
                ],
            ),
            (
                20,
                FirSymmetry::Symmetric,
                vec![
                    FirBandSpec::passband(0.0, 4_000.0, 1.0),
                    FirBandSpec::stopband(7_000.0, 24_000.0, 3.0),
                ],
            ),
            (
                21,
                FirSymmetry::Antisymmetric,
                vec![FirBandSpec::flat(3_000.0, 20_000.0, 1.0, 2.0)],
            ),
            (
                20,
                FirSymmetry::Antisymmetric,
                vec![FirBandSpec::linear(
                    0.0,
                    24_000.0,
                    0.0,
                    PI,
                    1.0,
                )],
            ),
        ];

        for (num_taps, sym, bands) in cases {
            let fir = FirFilter::design_ls_with_symmetry(num_taps, &bands, sym, fs).unwrap();
            assert_eq!(fir.symmetry(), sym);
            assert!(fir.is_linear_phase());

            let l2_err = |taps: &[f64]| -> f64 {
                let f = FirFilter::from_taps(taps.to_vec()).unwrap();
                let mut total = 0.0_f64;
                for b in &bands {
                    let m = 400usize;
                    let dw = TAU * (b.freq_end_hz - b.freq_start_hz) / fs / (m as f64);
                    for i in 0..=m {
                        let frac = (i as f64) / (m as f64);
                        let freq = b.freq_start_hz + frac * (b.freq_end_hz - b.freq_start_hz);
                        let w = TAU * freq / fs;
                        let target = b.gain_start + frac * (b.gain_end - b.gain_start);
                        let resp = f.freq_response(w);
                        let tau = 0.5 * ((num_taps - 1) as f64);
                        let (sp, cp) = (w * tau).sin_cos();
                        let centered = resp * Complex64::new(cp, sp);
                        let amp = if sym == FirSymmetry::Symmetric {
                            centered.re
                        } else {
                            centered.im.abs()
                        };
                        let wt_pt = if i == 0 || i == m { 0.5 } else { 1.0 };
                        let e = b.weight * (amp - target);
                        total += wt_pt * e * e * dw;
                    }
                }
                total
            };

            let base_err = l2_err(fir.taps());
            let mut perturbed = fir.taps().to_vec();
            let step = 5e-4;
            for i in 0..(num_taps / 2) {
                perturbed[i] += step;
                perturbed[num_taps - 1 - i] += if sym == FirSymmetry::Symmetric {
                    step
                } else {
                    -step
                };
                assert!(
                    l2_err(&perturbed) > base_err,
                    "Störung bei num_taps={num_taps}, sym={sym:?}, i={i} hat L2-Fehler nicht erhöht"
                );
                perturbed[i] = fir.taps()[i];
                perturbed[num_taps - 1 - i] = fir.taps()[num_taps - 1 - i];
            }
        }
    }

    #[test]
    fn remez_satisfies_chebyshev_alternation_theorem() {
        let fs = 48_000.0;
        let verify_alternation = |fir: &FirFilter,
                                  bands: &[FirBandSpec],
                                  cfg: RemezConfig,
                                  r: usize| {
            let sym = fir.symmetry();
            let n = fir.num_taps();
            let tau = 0.5 * ((n - 1) as f64);
            let mut ext_vals: Vec<f64> = Vec::new();
            let mut global_max = 0.0_f64;

            for b in bands {
                let m = 600usize;
                let mut errs = Vec::with_capacity(m + 1);
                let is_nz = b.gain_start.abs().max(b.gain_end.abs()) > 1e-12;
                for i in 0..=m {
                    let frac = (i as f64) / (m as f64);
                    let f = b.freq_start_hz + frac * (b.freq_end_hz - b.freq_start_hz);
                    let w = TAU * f / fs;
                    let target = b.gain_start + frac * (b.gain_end - b.gain_start);
                    let (sp, cp) = (w * tau).sin_cos();
                    let centered = fir.freq_response(w) * Complex64::new(cp, sp);
                    let amp = match cfg.filter_type {
                        RemezType::Bandpass => centered.re,
                        RemezType::Differentiator => centered.im,
                        RemezType::Hilbert => -centered.im,
                    };
                    let eff_wt = if cfg.filter_type == RemezType::Differentiator && is_nz {
                        b.weight / (w / PI).max(1e-5)
                    } else {
                        b.weight
                    };
                    let e = eff_wt * (target - amp);
                    global_max = global_max.max(e.abs());
                    errs.push(e);
                }

                for i in 0..=m {
                    let e = errs[i];
                    let is_ext = if i == 0 {
                        (e >= 0.0 && e >= errs[1]) || (e < 0.0 && e <= errs[1])
                    } else if i == m {
                        (e >= 0.0 && e >= errs[m - 1]) || (e < 0.0 && e <= errs[m - 1])
                    } else {
                        (e >= 0.0 && e >= errs[i - 1] && e >= errs[i + 1])
                            || (e < 0.0 && e <= errs[i - 1] && e <= errs[i + 1])
                    };
                    if is_ext && e.abs() >= 0.90 * global_max {
                        if let Some(&prev) = ext_vals.last()
                            && (prev >= 0.0) == (e >= 0.0)
                        {
                            if e.abs() > prev.abs()
                                && let Some(slot) = ext_vals.last_mut()
                            {
                                *slot = e;
                            }
                        } else {
                            ext_vals.push(e);
                        }
                    }
                }
            }

            // One-time post-filtering based on the final global_max (prevents band-1 drift).
            let peaks: Vec<f64> = ext_vals
                .into_iter()
                .filter(|&e| e.abs() >= 0.96 * global_max)
                .collect();
            assert!(
                peaks.len() > r,
                "Alternationstheorem verletzt ({:?}, sym={sym:?}, N={n}): nur {} Extrema, erwartet >= {}",
                cfg.filter_type,
                peaks.len(),
                r + 1
            );
            for pair in peaks.windows(2) {
                assert!(
                    (pair[0] >= 0.0) != (pair[1] >= 0.0),
                    "Fehlender Vorzeichenwechsel bei {:?} N={n}: {:?}",
                    cfg.filter_type,
                    pair
                );
            }
        };

        // Typ I Tiefpass (N = 33 -> r = 17)
        let lp_bands = [
            FirBandSpec::passband(0.0, 4_000.0, 1.0),
            FirBandSpec::stopband(6_500.0, 24_000.0, 5.0),
        ];
        let lp1 = remez(33, &lp_bands, fs).unwrap();
        verify_alternation(&lp1, &lp_bands, RemezConfig::default(), 17);

        // Typ II Tiefpass (N = 32 -> r = 16)
        let lp2 = remez(32, &lp_bands, fs).unwrap();
        verify_alternation(&lp2, &lp_bands, RemezConfig::default(), 16);

        // 3-Band Bandpass (N = 45 -> r = 23)
        let bp_bands = [
            FirBandSpec::stopband(0.0, 2_500.0, 8.0),
            FirBandSpec::passband(4_500.0, 9_000.0, 1.0),
            FirBandSpec::stopband(11_000.0, 24_000.0, 8.0),
        ];
        let bp = remez(45, &bp_bands, fs).unwrap();
        verify_alternation(&bp, &bp_bands, RemezConfig::default(), 23);

        // Hilbert Typ III (N = 31 -> r = 15) & Typ IV (N = 32 -> r = 16)
        let h_bands = [FirBandSpec::flat(2_400.0, 21_600.0, 1.0, 1.0)];
        let h31 = FirFilter::hilbert(31, 2_400.0, 21_600.0, fs).unwrap();
        let h32 = FirFilter::hilbert(32, 2_400.0, 21_600.0, fs).unwrap();
        verify_alternation(&h31, &h_bands, RemezConfig::new(RemezType::Hilbert), 15);
        verify_alternation(&h32, &h_bands, RemezConfig::new(RemezType::Hilbert), 16);
        let resp_h = h31.freq_response(TAU * 6_000.0 / fs) * Complex64::from_polar(1.0, TAU * 6_000.0 / fs * 15.0);
        assert_abs_diff_eq!(resp_h.im, -1.0, epsilon = 1e-2);

        // Differenzierer Typ III (N = 31 -> r = 15) & Typ IV (N = 32 -> r = 16)
        let d31_bands = [FirBandSpec::linear(0.0, 20_000.0, 0.0, TAU * 20_000.0 / fs, 1.0)];
        let d32_bands = [FirBandSpec::linear(0.0, 24_000.0, 0.0, PI, 1.0)];
        let d31 = FirFilter::differentiator(31, 20_000.0, fs).unwrap();
        let d32 = FirFilter::differentiator(32, 24_000.0, fs).unwrap();
        verify_alternation(&d31, &d31_bands, RemezConfig::new(RemezType::Differentiator), 15);
        verify_alternation(&d32, &d32_bands, RemezConfig::new(RemezType::Differentiator), 16);
    }

    #[test]
    fn remez_saves_at_least_25_percent_taps_vs_kaiser_on_all_four_masks() {
        let fs = 48_000.0;
        let masks = [
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_500.0,
                    stop_hz: 3_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 60.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 1_500.0,
                    pass_hz: 3_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 60.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 1_000.0,
                    pass_low_hz: 2_500.0,
                    pass_high_hz: 6_000.0,
                    stop_high_hz: 8_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 55.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 1_000.0,
                    stop_low_hz: 2_500.0,
                    stop_high_hz: 6_000.0,
                    pass_high_hz: 8_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 55.0,
                sample_rate_hz: Some(fs),
            },
        ];

        for spec in &masks {
            let (est_k, _) = FirFilter::design_from_mask(spec).unwrap();
            let (est_r, fir_r) = FirFilter::design_remez_from_mask(spec).unwrap();
            assert_eq!(fir_r.symmetry(), FirSymmetry::Symmetric);
            assert_eq!(fir_r.num_taps() % 2, 1);
            assert!(fir_r.filter_zero_phase(&vec![1.0; 256]).is_ok());
            assert!(
                est_r.num_taps * 4 <= est_k.num_taps * 3,
                "Erwartete >= 25% Tap-Einsparung: remez={}, kaiser={}",
                est_r.num_taps,
                est_k.num_taps
            );

            let nyq = 0.5 * fs;
            let assert_band = |start: f64, end: f64, is_pass: bool| {
                for i in 0..500 {
                    let f = start + (end - start) * (i as f64) / 499.0;
                    let db = fir_r.magnitude_db_hz(f, fs).unwrap();
                    if is_pass {
                        assert!(
                            (-spec.gpass_db..=spec.gpass_db).contains(&db),
                            "Durchlassverletzung bei {f:.1} Hz: {db:.4} dB"
                        );
                    } else {
                        assert!(
                            db <= -spec.gstop_db,
                            "Sperrverletzung bei {f:.1} Hz: {db:.4} dB > -{:.3} dB",
                            spec.gstop_db
                        );
                    }
                }
            };
            match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
                    assert_band(0.0, pass_hz, true);
                    assert_band(stop_hz, nyq, false);
                }
                BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
                    assert_band(0.0, stop_hz, false);
                    assert_band(pass_hz, nyq, true);
                }
                BandEdgesSpec::Bandpass {
                    stop_low_hz,
                    pass_low_hz,
                    pass_high_hz,
                    stop_high_hz,
                } => {
                    assert_band(0.0, stop_low_hz, false);
                    assert_band(pass_low_hz, pass_high_hz, true);
                    assert_band(stop_high_hz, nyq, false);
                }
                BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    stop_low_hz,
                    stop_high_hz,
                    pass_high_hz,
                } => {
                    assert_band(0.0, pass_low_hz, true);
                    assert_band(stop_low_hz, stop_high_hz, false);
                    assert_band(pass_high_hz, nyq, true);
                }
            }
        }
    }

    #[test]
    fn minimum_phase_preserves_magnitude_roots_and_frontloads_energy() {
        let fs = 48_000.0;
        let lin = FirFilter::lowpass(65, 4_800.0, fs, FirWindow::BlackmanHarris).unwrap();
        let mp = lin.to_minimum_phase().unwrap();
        assert_eq!(mp.num_taps(), lin.num_taps());
        assert_eq!(mp.symmetry(), FirSymmetry::General);

        // Betragsgang erhalten (< 1e-4).
        for k in 0..=400 {
            let w = PI * (k as f64) / 400.0;
            let m0 = lin.freq_response(w).norm();
            let m1 = mp.freq_response(w).norm();
            assert!((m1 - m0).abs() < 1e-4, "Betragsabweichung bei w={w}: {:e}", (m1 - m0).abs());
        }

        // All zeros lie inside/on the unit circle.
        let mut poly_coeffs = mp.taps().to_vec();
        poly_coeffs.reverse();
        let roots = Poly::new(poly_coeffs).roots().unwrap();
        for z in &roots {
            assert!(
                z.norm() <= 1.0 + 5e-4,
                "Nullstelle außerhalb des Einheitskreises: {z}"
            );
        }

        // Partialenergie-Theorem: Minimalphase konzentriert Energie am Anfang.
        let mut e_lin = 0.0_f64;
        let mut e_mp = 0.0_f64;
        for m in 0..lin.num_taps() {
            e_lin += lin.taps()[m] * lin.taps()[m];
            e_mp += mp.taps()[m] * mp.taps()[m];
            assert!(e_mp + 1e-7 >= e_lin);
        }
        let early_mp: f64 = mp.taps()[..(mp.num_taps() / 4)].iter().map(|h| h * h).sum();
        let half_mp: f64 = mp.taps()[..(mp.num_taps() / 2)].iter().map(|h| h * h).sum();
        assert!(early_mp / e_mp > 0.85);
        assert!(half_mp / e_mp > 0.99);

        // half_order_sqrt: halved length and |H_half|^2 == |H_lin|.
        let half = lin
            .to_minimum_phase_with_config(MinimumPhaseConfig::half_order_sqrt())
            .unwrap();
        assert_eq!(half.num_taps(), 33);
        for k in 0..=200 {
            let w = PI * (k as f64) / 200.0;
            let m0 = lin.freq_response(w).norm();
            let m_sq = half.freq_response(w).norm().powi(2);
            assert!((m_sq - m0).abs() < 5e-3);
        }

        // Error handling for too small an FFT size.
        assert!(
            lin.to_minimum_phase_with_config(MinimumPhaseConfig::preserve_magnitude().with_n_fft(16))
                .is_err()
        );
    }
}
