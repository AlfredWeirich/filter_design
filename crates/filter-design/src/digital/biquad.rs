//! A single biquadratic filter section (second-order section, "biquad").
//!
//! Transfer function in the $z$-domain:
//! $$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}$$
//!
//! Besides the plain constructor [`Biquad::new`], the module provides the RBJ
//! "Audio EQ Cookbook" designs (peaking, shelving, all-pass, low-/high-/band-pass)
//! as well as the Orfanidis notch and peak filters ([`iirnotch`], [`iirpeak`]).
//!
//! ```
//! use filter_design::Biquad;
//!
//! let bq = Biquad::lowpass_q(1_000.0, std::f64::consts::FRAC_1_SQRT_2, 48_000.0)?;
//! assert!(bq.is_stable());
//! assert!((bq.dc_gain() - 1.0).abs() < 1e-12);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Threshold for detecting a zero located exactly on the unit circle during the
/// analytic group-delay computation.
const UNIT_CIRCLE_TOL_SQ: f64 = 1e-30;

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct BiquadSerde {
    b: [f64; 3],
    a: [f64; 3],
}

#[cfg(feature = "serde")]
impl From<Biquad> for BiquadSerde {
    fn from(v: Biquad) -> Self {
        Self { b: v.b, a: v.a }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<BiquadSerde> for Biquad {
    type Error = FilterError;

    fn try_from(v: BiquadSerde) -> FilterResult<Self> {
        Self::new(v.b, v.a)
    }
}

/// A single biquadratic section (second-order section).
///
/// When constructed via [`Biquad::new`], `a[0]` is guaranteed to equal `1.0` and
/// all coefficients are finite.
///
/// # Examples
///
/// ```
/// use filter_design::Biquad;
///
/// let bq = Biquad::new([1.0, 0.0, 0.0], [2.0, 0.0, 0.0])?;
/// // Coefficients are normalised by a0.
/// assert_eq!(bq.b(), [0.5, 0.0, 0.0]);
/// assert_eq!(bq.a(), [1.0, 0.0, 0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "BiquadSerde", into = "BiquadSerde"))]
pub struct Biquad {
    /// Numerator coefficients `[b0, b1, b2]`.
    b: [f64; 3],
    /// Denominator coefficients `[1.0, a1, a2]`.
    a: [f64; 3],
}

impl Biquad {
    /// Creates a normalised biquad section (`a[0] = 1.0`) from `[b0, b1, b2]` and `[a0, a1, a2]`.
    ///
    /// All coefficients are divided by `a0`.
    ///
    /// # Arguments
    /// * `b` – numerator coefficients `[b0, b1, b2]`.
    /// * `a` – denominator coefficients `[a0, a1, a2]`.
    ///
    /// # Returns
    /// The normalised section.
    ///
    /// # Errors
    /// Returns [`FilterError::InvalidCoefficients`] if any coefficient is not
    /// finite or if `a[0] == 0.0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::new([2.0, 4.0, 2.0], [2.0, -1.0, 0.5])?;
    /// assert_eq!(bq.a(), [1.0, -0.5, 0.25]);
    /// assert_eq!(bq.b(), [1.0, 2.0, 1.0]);
    ///
    /// assert!(Biquad::new([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]).is_err());
    /// assert!(Biquad::new([f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(b: [f64; 3], a: [f64; 3]) -> FilterResult<Self> {
        if !b.iter().chain(a.iter()).all(|c| c.is_finite()) || a[0] == 0.0 {
            return Err(FilterError::InvalidCoefficients {
                context: "Biquad::new",
            });
        }
        let inv_a0 = 1.0 / a[0];
        Ok(Self {
            b: [b[0] * inv_a0, b[1] * inv_a0, b[2] * inv_a0],
            a: [1.0, a[1] * inv_a0, a[2] * inv_a0],
        })
    }

    /// Creates an RBJ peaking-EQ biquad (parametric band with centre frequency `f0_hz`,
    /// quality factor `q` and gain `gain_db`).
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `gain_db` – gain in dB, must be finite.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` or gain is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::peaking(1_000.0, 1.4, 6.0, fs)?;
    /// let w0 = 2.0 * std::f64::consts::PI * 1_000.0 / fs;
    /// let gain_db = 20.0 * bq.freq_response(w0).norm().log10();
    /// assert!((gain_db - 6.0).abs() < 1e-9);
    /// assert!((bq.dc_gain() - 1.0).abs() < 1e-12);
    /// assert!(Biquad::peaking(0.0, 1.4, 6.0, fs).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn peaking(
        f0_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        validate_gain_db(gain_db)?;
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [1.0 + alpha * a_lin, -2.0 * cw, 1.0 - alpha * a_lin],
            [1.0 + alpha / a_lin, -2.0 * cw, 1.0 - alpha / a_lin],
        )
    }

    /// Creates an RBJ low-shelf biquad (boosts or cuts frequencies below `f0_hz`).
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `gain_db` – gain in dB, must be finite.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` or gain is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::low_shelf(1_000.0, 0.707, 6.0, fs)?;
    /// let dc_db = 20.0 * bq.dc_gain().abs().log10();
    /// assert!((dc_db - 6.0).abs() < 1e-9);
    /// let nyq = bq.freq_response(std::f64::consts::PI).norm();
    /// assert!((nyq - 1.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn low_shelf(
        f0_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        validate_gain_db(gain_db)?;
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
        let ap1 = a_lin + 1.0;
        let am1 = a_lin - 1.0;
        Self::new(
            [
                a_lin * (ap1 - am1 * cw + two_sqrt_a_alpha),
                2.0 * a_lin * (am1 - ap1 * cw),
                a_lin * (ap1 - am1 * cw - two_sqrt_a_alpha),
            ],
            [
                ap1 + am1 * cw + two_sqrt_a_alpha,
                -2.0 * (am1 + ap1 * cw),
                ap1 + am1 * cw - two_sqrt_a_alpha,
            ],
        )
    }

    /// Creates an RBJ high-shelf biquad (boosts or cuts frequencies above `f0_hz`).
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `gain_db` – gain in dB, must be finite.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` or gain is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::high_shelf(1_000.0, 0.707, -6.0, fs)?;
    /// assert!((bq.dc_gain() - 1.0).abs() < 1e-9);
    /// let nyq_db = 20.0 * bq.freq_response(std::f64::consts::PI).norm().log10();
    /// assert!((nyq_db + 6.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn high_shelf(
        f0_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        validate_gain_db(gain_db)?;
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
        let ap1 = a_lin + 1.0;
        let am1 = a_lin - 1.0;
        Self::new(
            [
                a_lin * (ap1 + am1 * cw + two_sqrt_a_alpha),
                -2.0 * a_lin * (am1 + ap1 * cw),
                a_lin * (ap1 + am1 * cw - two_sqrt_a_alpha),
            ],
            [
                ap1 - am1 * cw + two_sqrt_a_alpha,
                2.0 * (am1 - ap1 * cw),
                ap1 - am1 * cw - two_sqrt_a_alpha,
            ],
        )
    }

    /// Creates a second-order RBJ all-pass biquad with adjustable centre frequency and quality factor.
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::allpass(1_000.0, 0.7, fs)?;
    /// for k in 0..=10 {
    ///     let w = std::f64::consts::PI * f64::from(k) / 10.0;
    ///     assert!((bq.freq_response(w).norm() - 1.0).abs() < 1e-12);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn allpass(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [1.0 - alpha, -2.0 * cw, 1.0 + alpha],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    /// Creates a second-order RBJ low-pass biquad with freely selectable quality factor `q`.
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::lowpass_q(1_000.0, std::f64::consts::FRAC_1_SQRT_2, fs)?;
    /// assert!((bq.dc_gain() - 1.0).abs() < 1e-12);
    /// assert!(bq.freq_response(std::f64::consts::PI).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lowpass_q(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let inv_a0 = 1.0 / (1.0 + alpha);
        let a1 = (-2.0 * cw) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        // Exact Sterbenz sum matching `dc_gain()` parenthesization; fall back to half-angle
        // when `1 + a1 + a2` loses most precision at ultra-low cutoffs (< ~1e-7 * fs).
        let den_dc = (1.0 + a1) + a2;
        let half_sin = (0.5 * w0).sin();
        let one_minus_cw = 2.0 * half_sin * half_sin;
        let b0 = if den_dc > 1e-13 {
            0.25 * den_dc
        } else {
            0.5 * one_minus_cw * inv_a0
        };
        Self::new([b0, 2.0 * b0, b0], [1.0, a1, a2])
    }

    /// Creates a second-order RBJ high-pass biquad with freely selectable quality factor `q`.
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::highpass_q(1_000.0, std::f64::consts::FRAC_1_SQRT_2, fs)?;
    /// assert!(bq.dc_gain().abs() < 1e-12);
    /// assert!((bq.freq_response(std::f64::consts::PI).norm() - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn highpass_q(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let inv_a0 = 1.0 / (1.0 + alpha);
        let a1 = (-2.0 * cw) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        // Exact Sterbenz sum at Nyquist (z = -1); fall back to half-angle near Nyquist.
        let den_nyq = (1.0 - a1) + a2;
        let half_cos = (0.5 * w0).cos();
        let one_plus_cw = 2.0 * half_cos * half_cos;
        let b0 = if den_nyq > 1e-13 {
            0.25 * den_nyq
        } else {
            0.5 * one_plus_cw * inv_a0
        };
        Self::new([b0, -2.0 * b0, b0], [1.0, a1, a2])
    }

    /// Creates an RBJ band-pass biquad with constant skirt gain (peak gain = `q`).
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::bandpass_skirt(1_000.0, 2.5, fs)?;
    /// let w0 = 2.0 * std::f64::consts::PI * 1_000.0 / fs;
    /// assert!((bq.freq_response(w0).norm() - 2.5).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn bandpass_skirt(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [0.5 * sw, 0.0, -0.5 * sw],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    /// Creates an RBJ band-pass biquad with constant `0 dB` peak gain at the centre frequency.
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let fs = 48_000.0;
    /// let bq = Biquad::bandpass_peak(1_000.0, 2.5, fs)?;
    /// let w0 = 2.0 * std::f64::consts::PI * 1_000.0 / fs;
    /// assert!((bq.freq_response(w0).norm() - 1.0).abs() < 1e-12);
    /// assert!(bq.dc_gain().abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn bandpass_peak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * cw, 1.0 - alpha])
    }

    /// Creates a second-order digital notch filter after Orfanidis (`scipy.signal.iirnotch`).
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::notch(60.0, 30.0, 200.0)?;
    /// let w0 = 2.0 * std::f64::consts::PI * 60.0 / 200.0;
    /// assert!(bq.freq_response(w0).norm() < 1e-12);
    /// assert!((bq.dc_gain() - 1.0).abs() < 1e-1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn notch(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let (g, cw) = notch_peak_params(f0_hz, q, sample_rate_hz)?;
        Self::new([g, -2.0 * g * cw, g], [1.0, -2.0 * g * cw, 2.0 * g - 1.0])
    }

    /// Creates a second-order digital resonator/peak filter after Orfanidis (`scipy.signal.iirpeak`).
    ///
    /// # Arguments
    /// * `f0_hz` – centre/corner frequency in Hz, must satisfy `0 < f0_hz < fs/2`.
    /// * `q` – quality factor, must be finite and positive.
    /// * `sample_rate_hz` – sample rate in Hz, must be finite and positive.
    ///
    /// # Returns
    /// The designed [`Biquad`] section.
    ///
    /// # Errors
    /// Returns a [`FilterError`] if the sample rate, the frequency `f0_hz`, the
    /// quality factor `q` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::peak(60.0, 30.0, 200.0)?;
    /// let w0 = 2.0 * std::f64::consts::PI * 60.0 / 200.0;
    /// assert!((bq.freq_response(w0).norm() - 1.0).abs() < 1e-12);
    /// assert!(bq.dc_gain().abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn peak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let (g, cw) = notch_peak_params(f0_hz, q, sample_rate_hz)?;
        Self::new(
            [1.0 - g, 0.0, -(1.0 - g)],
            [1.0, -2.0 * g * cw, 2.0 * g - 1.0],
        )
    }

    /// Returns the numerator coefficients `[b0, b1, b2]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::new([1.0, 2.0, 3.0], [1.0, 0.0, 0.0])?;
    /// assert_eq!(bq.b(), [1.0, 2.0, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn b(&self) -> [f64; 3] {
        self.b
    }

    /// Returns the normalised denominator coefficients `[1.0, a1, a2]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::new([1.0, 0.0, 0.0], [1.0, -0.5, 0.25])?;
    /// assert_eq!(bq.a(), [1.0, -0.5, 0.25]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn a(&self) -> [f64; 3] {
        self.a
    }

    /// Returns both coefficient triples `(b, a)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::new([1.0, 2.0, 3.0], [1.0, -0.5, 0.25])?;
    /// let (b, a) = bq.coeffs();
    /// assert_eq!(b, [1.0, 2.0, 3.0]);
    /// assert_eq!(a, [1.0, -0.5, 0.25]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn coeffs(&self) -> ([f64; 3], [f64; 3]) {
        (self.b, self.a)
    }

    /// Scales all numerator coefficients of this section by `factor`.
    #[inline]
    pub(crate) fn scale_b(&mut self, factor: f64) {
        for coeff in &mut self.b {
            *coeff *= factor;
        }
    }

    /// Checks stability using the Jury/Schur-Cohn criterion for $a_0 + a_1 z^{-1} + a_2 z^{-2}$:
    /// $$|a_2 / a_0| < 1 \quad \land \quad |a_1 / a_0| < 1 + a_2 / a_0.$$
    ///
    /// # Returns
    /// `true` if both poles lie strictly inside the unit circle; `false` otherwise
    /// (including non-finite denominators).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let stable = Biquad::new([1.0, 0.0, 0.0], [1.0, -0.5, 0.25])?;
    /// assert!(stable.is_stable());
    /// let unstable = Biquad::new([1.0, 0.0, 0.0], [1.0, 0.0, -1.5])?;
    /// assert!(!unstable.is_stable());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn is_stable(&self) -> bool {
        let a0 = self.a[0];
        if !a0.is_finite() || a0 == 0.0 || !self.a[1].is_finite() || !self.a[2].is_finite() {
            return false;
        }
        let a1 = self.a[1] / a0;
        let a2 = self.a[2] / a0;
        a2.abs() < 1.0 && a1.abs() < 1.0 + a2
    }

    /// Computes the complex frequency response $H(e^{j\omega})$ at the normalised
    /// angular frequency $\omega = 2\pi f / f_s$ ($\text{rad/sample}$).
    ///
    /// # Arguments
    /// * `omega` – normalised angular frequency in rad/sample.
    ///
    /// # Returns
    /// The complex response $H(e^{j\omega})$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// // Pure two-sample delay: |H| = 1, phase = -2 omega.
    /// let bq = Biquad::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
    /// let h = bq.freq_response(0.3);
    /// assert!((h.norm() - 1.0).abs() < 1e-12);
    /// assert!((h.arg() + 0.6).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        let (s1, c1) = omega.sin_cos();
        let (s2, c2) = (2.0 * omega).sin_cos();

        let num = Complex64::new(
            self.b[0] + self.b[1] * c1 + self.b[2] * c2,
            -(self.b[1] * s1 + self.b[2] * s2),
        );
        let den = Complex64::new(
            self.a[0] + self.a[1] * c1 + self.a[2] * c2,
            -(self.a[1] * s1 + self.a[2] * s2),
        );
        num / den
    }

    /// Computes the analytic group delay $\tau_g(\omega)$ in samples.
    ///
    /// If one or two zeros lie exactly on the unit circle, the exact analytic limit
    /// is determined via Vieta factorisation (e.g. `0.5` for a single zero, `1.0`
    /// for a double zero, `1.5` for the delayed zero $z^{-1}(1 \pm z^{-1})$, and
    /// $0.5 + \operatorname{Re}\{-q_2 / (z - q_2)\}$ for a mixed zero configuration).
    ///
    /// # Arguments
    /// * `omega` – normalised angular frequency in rad/sample.
    ///
    /// # Returns
    /// The group delay in samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// // A pure delay of two samples has constant group delay 2.
    /// let bq = Biquad::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
    /// assert!((bq.group_delay_samples(0.7) - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        let (s1, c1) = omega.sin_cos();
        let (s2, c2) = (2.0 * omega).sin_cos();
        let z = Complex64::new(c1, s1);
        let z_conj = Complex64::new(c1, -s1);

        let poly_delay = |c: &[f64; 3]| -> f64 {
            let val = Complex64::new(c[0] + c[1] * c1 + c[2] * c2, -(c[1] * s1 + c[2] * s2));
            if val.norm_sqr() <= UNIT_CIRCLE_TOL_SQ {
                if c[0] == 0.0 && c[1] == 0.0 && c[2] == 0.0 {
                    0.0
                } else if c[0].abs() <= 1e-15 * c[1].abs().max(c[2].abs()) {
                    1.5
                } else if c[2].abs() <= 1e-15 * c[0].abs() {
                    0.5
                } else {
                    let q2 = z_conj * (c[2] / c[0]);
                    let diff = z - q2;
                    if diff.norm_sqr() <= UNIT_CIRCLE_TOL_SQ {
                        1.0
                    } else {
                        0.5 + (-q2 / diff).re
                    }
                }
            } else {
                let der =
                    Complex64::new(c[1] * c1 + 2.0 * c[2] * c2, -(c[1] * s1 + 2.0 * c[2] * s2));
                (der / val).re
            }
        };

        poly_delay(&self.b) - poly_delay(&self.a)
    }

    /// Computes the DC gain $H(e^{j0}) = \frac{b_0 + b_1 + b_2}{a_0 + a_1 + a_2}$.
    ///
    /// Returns `0.0` if the denominator vanishes at DC (a pole at $z = 1$, e.g. an
    /// integrator) and the numerator vanishes as well, and `±∞` for a genuine DC pole.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::new([1.0, 1.0, 0.0], [1.0, -0.5, 0.0])?;
    /// assert!((bq.dc_gain() - 4.0).abs() < 1e-12);
    ///
    /// // Integrator: pole at z = 1 gives an infinite DC gain.
    /// let integ = Biquad::new([1.0, 0.0, 0.0], [1.0, -1.0, 0.0])?;
    /// assert!(integ.dc_gain().is_infinite());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn dc_gain(&self) -> f64 {
        let num = self.b[0] + self.b[1] + self.b[2];
        let den = self.a[0] + self.a[1] + self.a[2];
        if den.abs() <= 1e-15 * self.a[0].abs().max(1.0) {
            if num.abs() <= 1e-15 {
                0.0
            } else {
                num.signum() * f64::INFINITY
            }
        } else {
            num / den
        }
    }

    /// Computes the normalised steady-state initial conditions `[z1, z2]` for
    /// *Direct Form II Transposed* with constant input $x \equiv 1.0$.
    ///
    /// $$z_1 = \frac{(b_1 + b_2) - (a_1 + a_2) b_0}{1 + a_1 + a_2}, \quad z_2 = b_2 - a_2 (b_0 + z_1)$$
    ///
    /// If the section has a pole on or extremely close to $z = 1$ ($a_0 + a_1 + a_2 \approx 0$),
    /// no finite DC steady state exists and `[0.0, 0.0]` is returned.
    ///
    /// # Returns
    /// The initial state `[z1, z2]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::Biquad;
    ///
    /// let bq = Biquad::new([0.2, 0.1, 0.05], [1.0, -0.5, 0.1])?;
    /// let [z1, z2] = bq.steady_state_zi();
    /// // Run one DF-II-T step with x = 1: output must equal the DC gain, state unchanged.
    /// let (b, a) = bq.coeffs();
    /// let y = b[0] + z1;
    /// assert!((y - bq.dc_gain()).abs() < 1e-12);
    /// assert!((b[1] * 1.0 - a[1] * y + z2 - z1).abs() < 1e-12);
    /// assert!((b[2] * 1.0 - a[2] * y - z2).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn steady_state_zi(&self) -> [f64; 2] {
        let a0 = self.a[0];
        if !a0.is_finite() || a0 == 0.0 {
            return [0.0, 0.0];
        }
        let b0 = self.b[0] / a0;
        let b1 = self.b[1] / a0;
        let b2 = self.b[2] / a0;
        let a1 = self.a[1] / a0;
        let a2 = self.a[2] / a0;

        let b_sum = b0 + b1 + b2;
        let b_max = b0.abs().max(b1.abs()).max(b2.abs());
        // Exact DC-zero fast path (highpass/bandpass): avoids dividing by tiny `1 + a1 + a2`.
        if b_sum.abs() <= 1e-15 * b_max {
            let z1 = -b0;
            let z2 = b2;
            return if z1.is_finite() && z2.is_finite() {
                [z1, z2]
            } else {
                [0.0, 0.0]
            };
        }
        let denom = 1.0 + a1 + a2;
        if !denom.is_finite() || denom.abs() <= 1e-15 {
            return [0.0, 0.0];
        }
        let dc_h = b_sum / denom;
        let z1 = dc_h - b0;
        let z2 = b2 - a2 * dc_h;
        if z1.is_finite() && z2.is_finite() {
            [z1, z2]
        } else {
            [0.0, 0.0]
        }
    }
}

/// Creates a second-order digital notch filter (`scipy.signal.iirnotch`).
///
/// Convenience wrapper around [`Biquad::notch`].
///
/// # Arguments
/// * `f0_hz` – notch frequency in Hz, `0 < f0_hz < fs/2`.
/// * `q` – quality factor; the −3 dB bandwidth is `f0_hz / q`.
/// * `sample_rate_hz` – sample rate in Hz.
///
/// # Errors
/// Returns a [`FilterError`] for an invalid sample rate, frequency or quality factor.
///
/// # Examples
///
/// ```
/// use filter_design::iirnotch;
///
/// let notch = iirnotch(60.0, 30.0, 200.0)?;
/// let w0 = 2.0 * std::f64::consts::PI * 60.0 / 200.0;
/// assert!(notch.freq_response(w0).norm() < 1e-12);
/// assert!(notch.is_stable());
/// assert!(iirnotch(60.0, 30.0, -1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn iirnotch(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Biquad> {
    Biquad::notch(f0_hz, q, sample_rate_hz)
}

/// Creates a second-order digital peak (resonator) filter (`scipy.signal.iirpeak`).
///
/// Convenience wrapper around [`Biquad::peak`].
///
/// # Arguments
/// * `f0_hz` – centre frequency in Hz, `0 < f0_hz < fs/2`.
/// * `q` – quality factor; the −3 dB bandwidth is `f0_hz / q`.
/// * `sample_rate_hz` – sample rate in Hz.
///
/// # Errors
/// Returns a [`FilterError`] for an invalid sample rate, frequency or quality factor.
///
/// # Examples
///
/// ```
/// use filter_design::iirpeak;
///
/// let peak = iirpeak(60.0, 30.0, 200.0)?;
/// let w0 = 2.0 * std::f64::consts::PI * 60.0 / 200.0;
/// assert!((peak.freq_response(w0).norm() - 1.0).abs() < 1e-12);
/// assert!(peak.is_stable());
/// assert!(iirpeak(0.0, 30.0, 200.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn iirpeak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Biquad> {
    Biquad::peak(f0_hz, q, sample_rate_hz)
}

fn validate_f0_q_fs(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    if !f0_hz.is_finite() || f0_hz <= 0.0 || f0_hz >= nyquist_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: f0_hz,
            nyquist_hz,
        });
    }
    if !q.is_finite() || q <= 0.0 {
        return Err(FilterError::InvalidQualityFactor(q));
    }
    Ok(TAU * f0_hz / sample_rate_hz)
}

fn validate_gain_db(gain_db: f64) -> FilterResult<()> {
    if !gain_db.is_finite() {
        return Err(FilterError::InvalidParameter {
            name: "gain_db",
            value: gain_db,
            reason: "muss endlich sein",
        });
    }
    Ok(())
}

fn notch_peak_params(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<(f64, f64)> {
    let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
    let half_bw = 0.5 * w0 / q;
    if half_bw >= 0.5 * PI {
        return Err(FilterError::InvalidQualityFactor(q));
    }
    let beta = half_bw.tan();
    let g = 1.0 / (1.0 + beta);
    Ok((g, w0.cos()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn scipy_golden_iirnotch_and_iirpeak_complementarity_and_bandwidth() {
        let fs = 200.0;
        let f0 = 60.0;
        let q = 30.0;
        let notch = iirnotch(f0, q, fs).unwrap();
        let peak = iirpeak(f0, q, fs).unwrap();
        assert!(notch.is_stable() && peak.is_stable());

        let (nb, na) = notch.coeffs();
        let exp_b = [0.9695312529087462, 0.5992032674528749, 0.9695312529087462];
        let exp_a = [1.0, 0.5992032674528749, 0.9390625058174924];
        for i in 0..3 {
            assert_abs_diff_eq!(nb[i], exp_b[i], epsilon = 1e-14);
            assert_abs_diff_eq!(na[i], exp_a[i], epsilon = 1e-14);
        }

        // Complementarity: H_notch(e^jw) + H_peak(e^jw) == 1.
        for k in 0..=40 {
            let w = PI * (k as f64) / 40.0;
            let sum = notch.freq_response(w) + peak.freq_response(w);
            assert!((sum - Complex64::new(1.0, 0.0)).norm() < 1e-13);
        }

        // Exact -3.0103 dB bandwidth: df = f0 / Q.
        let half_bw = 0.5 * f0 / q;
        let f_lo = f0 - half_bw;
        let f_hi = f0 + half_bw;
        let mag_lo = notch.freq_response(TAU * f_lo / fs).norm();
        let mag_hi = notch.freq_response(TAU * f_hi / fs).norm();
        assert_abs_diff_eq!(mag_lo, core::f64::consts::FRAC_1_SQRT_2, epsilon = 2.5e-3);
        assert_abs_diff_eq!(mag_hi, core::f64::consts::FRAC_1_SQRT_2, epsilon = 2.5e-3);
        assert_abs_diff_eq!(
            0.5 * (mag_lo + mag_hi),
            core::f64::consts::FRAC_1_SQRT_2,
            epsilon = 1e-4
        );
    }

    #[test]
    fn rbj_cookbook_constructors_satisfy_frequency_invariants() {
        let fs = 48_000.0;
        let f0 = 1_000.0;
        let q = 1.4;
        let gain_db = 6.0;
        let w0 = TAU * f0 / fs;

        let pk = Biquad::peaking(f0, q, gain_db, fs).unwrap();
        assert!(pk.is_stable());
        assert_abs_diff_eq!(pk.freq_response(0.0).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(pk.freq_response(PI).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(20.0 * pk.freq_response(w0).norm().log10(), gain_db, epsilon = 1e-10);

        let ls = Biquad::low_shelf(f0, 0.707, gain_db, fs).unwrap();
        assert!(ls.is_stable());
        assert_abs_diff_eq!(20.0 * ls.freq_response(0.0).norm().log10(), gain_db, epsilon = 1e-10);
        assert_abs_diff_eq!(ls.freq_response(PI).norm(), 1.0, epsilon = 1e-10);

        let hs = Biquad::high_shelf(f0, 0.707, -gain_db, fs).unwrap();
        assert!(hs.is_stable());
        assert_abs_diff_eq!(hs.freq_response(0.0).norm(), 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(20.0 * hs.freq_response(PI).norm().log10(), -gain_db, epsilon = 1e-10);

        let ap = Biquad::allpass(f0, q, fs).unwrap();
        assert!(ap.is_stable());
        for k in 0..=20 {
            let w = PI * (k as f64) / 20.0;
            assert_abs_diff_eq!(ap.freq_response(w).norm(), 1.0, epsilon = 1e-12);
        }

        let lp = Biquad::lowpass_q(f0, core::f64::consts::FRAC_1_SQRT_2, fs).unwrap();
        assert!(lp.is_stable());
        assert_abs_diff_eq!(lp.freq_response(0.0).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lp.freq_response(PI).norm(), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lp.freq_response(w0).norm(), core::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-3);

        let hp = Biquad::highpass_q(f0, core::f64::consts::FRAC_1_SQRT_2, fs).unwrap();
        assert!(hp.is_stable());
        assert_abs_diff_eq!(hp.freq_response(0.0).norm(), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(hp.freq_response(PI).norm(), 1.0, epsilon = 1e-12);

        let bp_skirt = Biquad::bandpass_skirt(f0, 2.5, fs).unwrap();
        assert!(bp_skirt.is_stable());
        assert_abs_diff_eq!(bp_skirt.freq_response(w0).norm(), 2.5, epsilon = 1e-12);
        assert_abs_diff_eq!(bp_skirt.freq_response(0.0).norm(), 0.0, epsilon = 1e-12);

        let bp_peak = Biquad::bandpass_peak(f0, 2.5, fs).unwrap();
        assert!(bp_peak.is_stable());
        assert_abs_diff_eq!(bp_peak.freq_response(w0).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(bp_peak.freq_response(PI).norm(), 0.0, epsilon = 1e-12);

        assert!(Biquad::peaking(0.0, q, gain_db, fs).is_err());
        assert!(Biquad::peaking(f0, -1.0, gain_db, fs).is_err());
        assert!(Biquad::peaking(f0, q, f64::NAN, fs).is_err());

        // Ultra-low normalized cutoff precision (half-angle formula & exact DC-zero steady_state_zi).
        let lp_low = Biquad::lowpass_q(0.5, core::f64::consts::FRAC_1_SQRT_2, 192_000.0).unwrap();
        assert_abs_diff_eq!(lp_low.dc_gain(), 1.0, epsilon = 1e-12);

        let hp_hi =
            Biquad::highpass_q(95_999.5, core::f64::consts::FRAC_1_SQRT_2, 192_000.0).unwrap();
        assert_abs_diff_eq!(hp_hi.freq_response(PI).norm(), 1.0, epsilon = 1e-12);

        let hp_low = Biquad::highpass_q(0.5, core::f64::consts::FRAC_1_SQRT_2, 192_000.0).unwrap();
        let zi = hp_low.steady_state_zi();
        let (b, a) = hp_low.coeffs();
        let y0 = b[0] * 1.0 + zi[0];
        let s0 = b[1] * 1.0 - a[1] * y0 + zi[1];
        let s1 = b[2] * 1.0 - a[2] * y0;
        assert!(y0.abs() < 1e-14);
        assert!((s0 - zi[0]).abs() < 1e-14);
        assert!((s1 - zi[1]).abs() < 1e-14);
    }
}
