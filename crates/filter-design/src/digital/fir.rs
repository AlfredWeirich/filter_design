//! Digital FIR (*finite impulse response*) filters with linear phase:
//! * Windowed-sinc synthesis for low-pass, high-pass, band-pass and band-stop filters
//! * Classic window functions (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`,
//!   `Kaiser`, ...)
//! * Automatic order and β estimation via [`kaiserord`] and mask-based design
//!   ([`FirFilter::design_from_mask`])
//! * Causal real-time streaming ([`StreamingFir`] with a ring buffer)
//! * Zero-phase offline filtering ([`FirFilter::filter_zero_phase`]) without squaring the
//!   magnitude response `|H|²`

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::digital::fir_opt::{
    dolph_chebyshev_window, flattop_window, gaussian_window, tukey_window, validate_dolph_atten,
    validate_gaussian_std, validate_tukey_alpha,
};
use crate::error::{FilterError, FilterResult};
use crate::math::fft::{RealFftPlan, fft_in_place};
use crate::order::{BandEdgesSpec, FilterMaskSpec};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::transform::FilterBand;
use crate::zpk::{digital_freq_to_omega, mag_to_db};

/// Numerically sensible upper limit for automatically determined FIR tap counts.
pub(crate) const MAX_FIR_TAPS: usize = 65_537;

/// Maximum number of refinement iterations for `FirFilter::design_from_mask`.
const MAX_MASK_REFINE_ITERS: usize = 48;

/// Relative tolerance for detecting exact symmetry (linear phase types I-IV).
const SYMMETRY_REL_TOL: f64 = 1e-12;

/// From this tap count on, offline convolution automatically uses the overlap-save FFT convolver.
const FFT_CONV_MIN_TAPS: usize = 128;

/// Symmetry class of the impulse response of a [`FirFilter`] (determines linear-phase type I-IV).
///
/// # Examples
///
/// ```
/// use filter_design::{FirFilter, FirSymmetry};
///
/// let fir = FirFilter::from_taps(vec![1.0, 0.0, -1.0])?;
/// assert_eq!(fir.symmetry(), FirSymmetry::Antisymmetric);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FirSymmetry {
    /// Even symmetry `h[n] == h[M - n]` (type I for an odd, type II for an even number of taps).
    Symmetric,
    /// Odd symmetry `h[n] == -h[M - n]` (type III for an odd, type IV for an even number of taps).
    Antisymmetric,
    /// General impulse response without exact symmetry (e.g. a minimum-phase FIR).
    General,
}

/// Classifies the symmetry of an FIR impulse response in `O(M)`.
pub(crate) fn classify_symmetry(taps: &[f64]) -> FirSymmetry {
    let n = taps.len();
    let max_abs = taps.iter().copied().fold(0.0_f64, |acc, h| acc.max(h.abs()));
    if n <= 1 || max_abs == 0.0 {
        return FirSymmetry::Symmetric;
    }
    let tol = SYMMETRY_REL_TOL * max_abs;
    let is_sym = (0..=(n / 2)).all(|i| (taps[i] - taps[n - 1 - i]).abs() <= tol);
    if is_sym {
        return FirSymmetry::Symmetric;
    }
    let is_anti = (0..=(n / 2)).all(|i| (taps[i] + taps[n - 1 - i]).abs() <= tol);
    if is_anti {
        FirSymmetry::Antisymmetric
    } else {
        FirSymmetry::General
    }
}

/// Window functions for windowed-sinc FIR synthesis.
///
/// # Examples
///
/// ```
/// use filter_design::FirWindow;
///
/// let w = FirWindow::Kaiser { beta: 5.0 }.coefficients(9)?;
/// assert_eq!(w.len(), 9);
/// assert!((w[4] - 1.0).abs() < 1e-12); // peak in the centre
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FirWindow {
    /// Rectangular window (narrowest main lobe, about −13 dB side lobes).
    Rectangular,
    /// Hann window (about −31 dB side lobes, smoothly tapering to zero at the edges).
    Hann,
    /// Hamming window (about −43 dB side lobes).
    Hamming,
    /// 3-term Blackman window (about −58 dB side lobes).
    Blackman,
    /// 4-term Blackman-Harris window (about −92 dB side lobes).
    BlackmanHarris,
    /// Kaiser-Bessel window with freely selectable shape parameter `beta` (`0.0 <= beta <= 50.0`).
    Kaiser {
        /// Shape parameter β (`0` is rectangular, `~5.6` ≈ 60 dB, `~8.9` ≈ 90 dB).
        beta: f64,
    },
    /// Tukey window (tapered cosine window, `0.0 <= alpha <= 1.0`).
    Tukey {
        /// Fraction of the window length occupied by the cosine tapers (`0` = rectangular, `1` = Hann).
        alpha: f64,
    },
    /// 5-term flat-top window for amplitude-accurate spectral measurements.
    FlatTop,
    /// Gaussian window with standard deviation `std` in samples (`std > 0.0`).
    Gaussian {
        /// Standard deviation σ in samples.
        std: f64,
    },
    /// Dolph-Chebyshev window with equiripple side lobes at `-atten_db`.
    DolphChebyshev {
        /// Desired side-lobe attenuation in dB (`0.0 < atten_db <= 300.0`).
        atten_db: f64,
    },
}

impl FirWindow {
    /// Computes the `num_taps` symmetric window coefficients.
    ///
    /// For `num_taps == 1` the window is the single value `1.0`. All windows are
    /// symmetric (`w[n] == w[N - 1 - n]`) and sampled over `N = num_taps` points.
    ///
    /// # Arguments
    /// * `num_taps` - Number of window samples (must be `>= 1`).
    ///
    /// # Returns
    /// The window values `w[0..num_taps]`.
    ///
    /// # Errors
    /// * [`FilterError::InvalidOrder`] if `num_taps == 0`.
    /// * The window-specific parameter errors (e.g. invalid Kaiser `beta`, Tukey `alpha`,
    ///   Gaussian `std` or Dolph-Chebyshev attenuation).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirWindow;
    ///
    /// let w = FirWindow::Hann.coefficients(5)?;
    /// let expected = [0.0, 0.5, 1.0, 0.5, 0.0];
    /// for (a, b) in w.iter().zip(expected) {
    ///     assert!((a - b).abs() < 1e-12);
    /// }
    /// assert!(FirWindow::Hann.coefficients(0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn coefficients(self, num_taps: usize) -> FilterResult<Vec<f64>> {
        if num_taps == 0 {
            return Err(FilterError::InvalidOrder(0));
        }
        match self {
            Self::Kaiser { beta } => validate_beta(beta)?,
            Self::Tukey { alpha } => validate_tukey_alpha(alpha)?,
            Self::Gaussian { std } => validate_gaussian_std(std)?,
            Self::DolphChebyshev { atten_db } => validate_dolph_atten(atten_db)?,
            Self::Rectangular
            | Self::Hann
            | Self::Hamming
            | Self::Blackman
            | Self::BlackmanHarris
            | Self::FlatTop => {}
        }
        if num_taps == 1 {
            return Ok(vec![1.0]);
        }

        let m = (num_taps - 1) as f64;
        let mut out = Vec::with_capacity(num_taps);
        match self {
            Self::Rectangular => out.resize(num_taps, 1.0),
            Self::Hann => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(0.5 - 0.5 * theta.cos());
                }
            }
            Self::Hamming => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(0.54 - 0.46 * theta.cos());
                }
            }
            Self::Blackman => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(0.42 - 0.5 * theta.cos() + 0.08 * (2.0 * theta).cos());
                }
            }
            Self::BlackmanHarris => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(
                        0.35875 - 0.48829 * theta.cos() + 0.14128 * (2.0 * theta).cos()
                            - 0.01168 * (3.0 * theta).cos(),
                    );
                }
            }
            Self::Kaiser { beta } => {
                let denom = bessel_i0(beta);
                for n in 0..num_taps {
                    let r = 2.0 * (n as f64) / m - 1.0;
                    let arg = beta * (1.0 - r * r).max(0.0).sqrt();
                    out.push(bessel_i0(arg) / denom);
                }
            }
            Self::Tukey { alpha } => return Ok(tukey_window(num_taps, alpha)),
            Self::FlatTop => return Ok(flattop_window(num_taps)),
            Self::Gaussian { std } => return Ok(gaussian_window(num_taps, std)),
            Self::DolphChebyshev { atten_db } => {
                return Ok(dolph_chebyshev_window(num_taps, atten_db));
            }
        }
        Ok(out)
    }
}

/// Result of the empirical Kaiser order estimation ([`kaiserord`]).
///
/// # Examples
///
/// ```
/// use filter_design::KaiserOrderEstimate;
///
/// let est = KaiserOrderEstimate { num_taps: 51, beta: 5.65 };
/// assert_eq!(est.num_taps, 51);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KaiserOrderEstimate {
    /// Estimated number of FIR coefficients (`order + 1`).
    pub num_taps: usize,
    /// Kaiser shape parameter β.
    pub beta: f64,
}

/// Estimates the required number of taps and the shape parameter β of a Kaiser-window
/// FIR filter (Oppenheim & Schafer, equivalent to `scipy.signal.kaiserord`).
///
/// The returned tap count is `order + 1` with `order >= 2`; it is **not** forced to be odd.
///
/// # Arguments
/// * `stopband_atten_db` - Required stopband attenuation in dB (`> 0`).
/// * `transition_width_hz` - Width of the transition band in Hz (`0 < width < fs / 2`).
/// * `sample_rate_hz` - Sampling rate in Hz (`> 0`).
///
/// # Returns
/// A [`KaiserOrderEstimate`] with `num_taps` and `beta`.
///
/// # Errors
/// * [`FilterError::InvalidSampleRate`] for a non-positive or non-finite sampling rate.
/// * [`FilterError::InvalidStopbandAttenuation`] if the attenuation is not positive and finite.
/// * [`FilterError::InvalidCutoff`] if the transition width is not within `(0, fs / 2)`.
/// * [`FilterError::OrderTooHigh`] if the estimated tap count exceeds the internal maximum.
///
/// # Examples
///
/// ```
/// use filter_design::kaiserord;
///
/// let est = kaiserord(60.0, 100.0, 1000.0)?;
/// assert!(est.num_taps > 10);
/// // beta = 0.1102 * (A - 8.7) for A > 50 dB
/// assert!((est.beta - 0.1102 * (60.0 - 8.7)).abs() < 1e-12);
/// assert!(kaiserord(-1.0, 100.0, 1000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn kaiserord(
    stopband_atten_db: f64,
    transition_width_hz: f64,
    sample_rate_hz: f64,
) -> FilterResult<KaiserOrderEstimate> {
    validate_sample_rate(sample_rate_hz)?;
    if !stopband_atten_db.is_finite() || stopband_atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(stopband_atten_db));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    if !transition_width_hz.is_finite()
        || transition_width_hz <= 0.0
        || transition_width_hz >= nyquist_hz
    {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: transition_width_hz,
            nyquist_hz,
        });
    }

    let a = stopband_atten_db;
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    };

    let dw = TAU * transition_width_hz / sample_rate_hz;
    let raw_order = if a > 7.95 {
        ((a - 7.95) / (2.285 * dw)).ceil() as usize
    } else {
        2
    };
    let order = raw_order.max(2);
    let num_taps = order.saturating_add(1);
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }

    Ok(KaiserOrderEstimate { num_taps, beta })
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct FirFilterSerde {
    taps: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<FirFilter> for FirFilterSerde {
    fn from(v: FirFilter) -> Self {
        Self { taps: v.taps }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<FirFilterSerde> for FirFilter {
    type Error = FilterError;

    fn try_from(v: FirFilterSerde) -> FilterResult<Self> {
        Self::from_taps(v.taps)
    }
}

/// Digital FIR (*finite impulse response*) filter stored as direct-form coefficients with a
/// cached [`FirSymmetry`] class.
///
/// # Examples
///
/// ```
/// use filter_design::{FirFilter, FirWindow};
///
/// let fir = FirFilter::lowpass(31, 100.0, 1000.0, FirWindow::Hamming)?;
/// let y = fir.filter_causal(&[1.0; 64]);
/// assert_eq!(y.len(), 64);
/// assert!((y[63] - 1.0).abs() < 1e-2); // DC passes with unity gain
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "FirFilterSerde", into = "FirFilterSerde"))]
pub struct FirFilter {
    taps: Vec<f64>,
    symmetry: FirSymmetry,
}

impl FirFilter {
    /// Creates an FIR filter from validated impulse-response coefficients `taps`.
    ///
    /// The [`FirSymmetry`] class is detected once (in `O(M)`) and cached.
    ///
    /// # Arguments
    /// * `taps` - Impulse response `h[0..M]` (must be non-empty and finite).
    ///
    /// # Errors
    /// * [`FilterError::InvalidOrder`] if `taps` is empty.
    /// * [`FilterError::InvalidCoefficients`] if any coefficient is `NaN` or infinite.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirSymmetry};
    ///
    /// let fir = FirFilter::from_taps(vec![0.25, 0.5, 0.25])?;
    /// assert_eq!(fir.num_taps(), 3);
    /// assert_eq!(fir.symmetry(), FirSymmetry::Symmetric);
    /// assert!(FirFilter::from_taps(vec![]).is_err());
    /// assert!(FirFilter::from_taps(vec![f64::NAN]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_taps(taps: Vec<f64>) -> FilterResult<Self> {
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        for &h in &taps {
            if !h.is_finite() {
                return Err(FilterError::InvalidCoefficients {
                    context: "FirFilter::from_taps",
                });
            }
        }
        let symmetry = classify_symmetry(&taps);
        Ok(Self { taps, symmetry })
    }

    /// Creates an FIR filter with an already known symmetry class (internal designers).
    pub(crate) fn from_taps_with_symmetry(
        taps: Vec<f64>,
        symmetry: FirSymmetry,
    ) -> FilterResult<Self> {
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        for &h in &taps {
            if !h.is_finite() {
                return Err(FilterError::InvalidCoefficients {
                    context: "FirFilter::from_taps_with_symmetry",
                });
            }
        }
        Ok(Self { taps, symmetry })
    }

    /// Synthesizes a linear-phase windowed-sinc FIR filter for `band` and `window`.
    ///
    /// The ideal impulse response is truncated with `window` and normalised to exactly
    /// 0 dB gain in the passband (DC for low-pass/band-stop, Nyquist for high-pass, the band
    /// centre for band-pass).
    ///
    /// For [`FilterBand::Highpass`] and [`FilterBand::Bandstop`] an **odd** number of taps is
    /// required (type-I linear phase), otherwise the response would be forced to zero at the
    /// Nyquist frequency.
    ///
    /// # Arguments
    /// * `num_taps` - Number of coefficients (`1..=65_537`).
    /// * `band` - Band type with its cut-off frequencies in Hz.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    /// * `window` - Window function applied to the ideal response.
    ///
    /// # Errors
    /// * [`FilterError::InvalidOrder`] / [`FilterError::OrderTooHigh`] for an invalid tap count.
    /// * [`FilterError::InvalidSampleRate`] and cut-off/band-edge errors for invalid frequencies.
    /// * [`FilterError::EvenTapsNotSupported`] for high-pass/band-stop with an even tap count.
    /// * [`FilterError::InvalidCoefficients`] if the passband gain is numerically zero.
    /// * Window parameter errors (see [`FirWindow::coefficients`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FilterBand, FirFilter, FirWindow};
    ///
    /// let fir = FirFilter::design(
    ///     31,
    ///     FilterBand::Lowpass { cutoff_hz: 100.0 },
    ///     1000.0,
    ///     FirWindow::Hamming,
    /// )?;
    /// assert!((fir.magnitude_hz(0.0, 1000.0)? - 1.0).abs() < 1e-9);
    /// assert!(fir.magnitude_hz(400.0, 1000.0)? < 0.01);
    ///
    /// // Even tap counts are rejected for high-pass filters.
    /// let err = FirFilter::design(
    ///     30,
    ///     FilterBand::Highpass { cutoff_hz: 100.0 },
    ///     1000.0,
    ///     FirWindow::Hamming,
    /// );
    /// assert!(err.is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design(
        num_taps: usize,
        band: FilterBand,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        if num_taps == 0 {
            return Err(FilterError::InvalidOrder(0));
        }
        if num_taps > MAX_FIR_TAPS {
            return Err(FilterError::OrderTooHigh {
                order: num_taps,
                max: MAX_FIR_TAPS,
            });
        }
        validate_sample_rate(sample_rate_hz)?;
        let nyquist = 0.5 * sample_rate_hz;

        match band {
            FilterBand::Lowpass { cutoff_hz } => {
                validate_digital_cutoff(cutoff_hz, nyquist)?;
            }
            FilterBand::Highpass { cutoff_hz } => {
                validate_digital_cutoff(cutoff_hz, nyquist)?;
                if num_taps.is_multiple_of(2) {
                    return Err(FilterError::EvenTapsNotSupported {
                        band: "FIR-Hochpass",
                        num_taps,
                    });
                }
            }
            FilterBand::Bandpass { low_hz, high_hz } => {
                validate_digital_band(low_hz, high_hz, nyquist)?;
            }
            FilterBand::Bandstop { low_hz, high_hz } => {
                validate_digital_band(low_hz, high_hz, nyquist)?;
                if num_taps.is_multiple_of(2) {
                    return Err(FilterError::EvenTapsNotSupported {
                        band: "FIR-Bandsperre",
                        num_taps,
                    });
                }
            }
        }

        let win = window.coefficients(num_taps)?;
        let alpha = 0.5 * ((num_taps - 1) as f64);
        let mut taps = Vec::with_capacity(num_taps);

        for (n, &w) in win.iter().enumerate() {
            let x = (n as f64) - alpha;
            let ideal = match band {
                FilterBand::Lowpass { cutoff_hz } => ideal_lowpass_sample(x, cutoff_hz / sample_rate_hz),
                FilterBand::Highpass { cutoff_hz } => {
                    unit_impulse(x) - ideal_lowpass_sample(x, cutoff_hz / sample_rate_hz)
                }
                FilterBand::Bandpass { low_hz, high_hz } => {
                    ideal_lowpass_sample(x, high_hz / sample_rate_hz)
                        - ideal_lowpass_sample(x, low_hz / sample_rate_hz)
                }
                FilterBand::Bandstop { low_hz, high_hz } => {
                    unit_impulse(x)
                        - (ideal_lowpass_sample(x, high_hz / sample_rate_hz)
                            - ideal_lowpass_sample(x, low_hz / sample_rate_hz))
                }
            };
            taps.push(ideal * w);
        }

        // Exakte 0-dB-Normierung im Durchlassbereich.
        let norm = match band {
            FilterBand::Lowpass { .. } | FilterBand::Bandstop { .. } => {
                taps.iter().copied().sum::<f64>()
            }
            FilterBand::Highpass { .. } => taps
                .iter()
                .enumerate()
                .map(|(n, &h)| if n.is_multiple_of(2) { h } else { -h })
                .sum::<f64>()
                .abs(),
            FilterBand::Bandpass { low_hz, high_hz } => {
                let omega0 = PI * (low_hz + high_hz) / sample_rate_hz;
                eval_taps(&taps, omega0).norm()
            }
        };

        if !norm.is_finite() || norm.abs() <= 1e-15 {
            return Err(FilterError::InvalidCoefficients {
                context: "FirFilter::design (Durchlassverstärkung nahe Null)",
            });
        }
        for h in &mut taps {
            *h /= norm;
        }

        Ok(Self {
            taps,
            symmetry: FirSymmetry::Symmetric,
        })
    }

    /// Convenience constructor for a low-pass filter (see [`FirFilter::design`]).
    ///
    /// # Arguments
    /// * `num_taps` - Number of coefficients.
    /// * `cutoff_hz` - Cut-off frequency in Hz (`0 < cutoff < fs / 2`).
    /// * `sample_rate_hz` - Sampling rate in Hz.
    /// * `window` - Window function.
    ///
    /// # Errors
    /// Same as [`FirFilter::design`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirWindow};
    ///
    /// let fir = FirFilter::lowpass(31, 100.0, 1000.0, FirWindow::Hamming)?;
    /// assert!((fir.magnitude_hz(0.0, 1000.0)? - 1.0).abs() < 1e-9);
    /// assert!(fir.magnitude_hz(400.0, 1000.0)? < 0.01);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lowpass(
        num_taps: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Lowpass { cutoff_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Convenience constructor for a high-pass filter (requires an odd number of taps;
    /// see [`FirFilter::design`]).
    ///
    /// # Arguments
    /// * `num_taps` - Odd number of coefficients.
    /// * `cutoff_hz` - Cut-off frequency in Hz (`0 < cutoff < fs / 2`).
    /// * `sample_rate_hz` - Sampling rate in Hz.
    /// * `window` - Window function.
    ///
    /// # Errors
    /// Same as [`FirFilter::design`]; in particular
    /// [`FilterError::EvenTapsNotSupported`] for an even `num_taps`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirWindow};
    ///
    /// let fir = FirFilter::highpass(31, 300.0, 1000.0, FirWindow::Hamming)?;
    /// assert!((fir.magnitude_hz(500.0, 1000.0)? - 1.0).abs() < 1e-9);
    /// assert!(fir.magnitude_hz(0.0, 1000.0)? < 0.01);
    /// assert!(FirFilter::highpass(30, 300.0, 1000.0, FirWindow::Hamming).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn highpass(
        num_taps: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Highpass { cutoff_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Convenience constructor for a band-pass filter (see [`FirFilter::design`]).
    ///
    /// # Arguments
    /// * `num_taps` - Number of coefficients.
    /// * `low_hz` - Lower cut-off frequency in Hz.
    /// * `high_hz` - Upper cut-off frequency in Hz (`0 < low < high < fs / 2`).
    /// * `sample_rate_hz` - Sampling rate in Hz.
    /// * `window` - Window function.
    ///
    /// # Errors
    /// Same as [`FirFilter::design`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirWindow};
    ///
    /// let fir = FirFilter::bandpass(51, 200.0, 300.0, 1000.0, FirWindow::Hamming)?;
    /// assert!((fir.magnitude_hz(250.0, 1000.0)? - 1.0).abs() < 1e-9);
    /// assert!(fir.magnitude_hz(0.0, 1000.0)? < 0.05);
    /// assert!(fir.magnitude_hz(450.0, 1000.0)? < 0.05);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn bandpass(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Bandpass { low_hz, high_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Convenience constructor for a band-stop filter (requires an odd number of taps;
    /// see [`FirFilter::design`]).
    ///
    /// # Arguments
    /// * `num_taps` - Odd number of coefficients.
    /// * `low_hz` - Lower edge of the stop band in Hz.
    /// * `high_hz` - Upper edge of the stop band in Hz (`0 < low < high < fs / 2`).
    /// * `sample_rate_hz` - Sampling rate in Hz.
    /// * `window` - Window function.
    ///
    /// # Errors
    /// Same as [`FirFilter::design`]; in particular
    /// [`FilterError::EvenTapsNotSupported`] for an even `num_taps`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirWindow};
    ///
    /// let fir = FirFilter::bandstop(51, 200.0, 300.0, 1000.0, FirWindow::Hamming)?;
    /// assert!((fir.magnitude_hz(0.0, 1000.0)? - 1.0).abs() < 1e-9);
    /// assert!(fir.magnitude_hz(250.0, 1000.0)? < 0.1);
    /// assert!(FirFilter::bandstop(50, 200.0, 300.0, 1000.0, FirWindow::Hamming).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn bandstop(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Bandstop { low_hz, high_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Designs a type-I linear-phase Kaiser-window FIR filter (odd tap count) from a
    /// transition width and a required stopband attenuation.
    ///
    /// The tap count and β are estimated with [`kaiserord`]; an even estimate is incremented
    /// by one to obtain an odd length.
    ///
    /// # Arguments
    /// * `band` - Band type with its (centre) cut-off frequencies in Hz.
    /// * `transition_width_hz` - Transition-band width in Hz.
    /// * `stopband_atten_db` - Required stopband attenuation in dB.
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// The (odd-length adjusted) [`KaiserOrderEstimate`] together with the designed filter.
    ///
    /// # Errors
    /// Errors of [`kaiserord`] and [`FirFilter::design`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FilterBand, FirFilter};
    ///
    /// let (est, fir) = FirFilter::design_kaiser(
    ///     FilterBand::Lowpass { cutoff_hz: 100.0 },
    ///     50.0,
    ///     60.0,
    ///     1000.0,
    /// )?;
    /// assert_eq!(est.num_taps % 2, 1);
    /// assert_eq!(fir.num_taps(), est.num_taps);
    /// assert!((fir.magnitude_hz(0.0, 1000.0)? - 1.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_kaiser(
        band: FilterBand,
        transition_width_hz: f64,
        stopband_atten_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<(KaiserOrderEstimate, Self)> {
        let mut est = kaiserord(stopband_atten_db, transition_width_hz, sample_rate_hz)?;
        if est.num_taps.is_multiple_of(2) {
            est.num_taps += 1;
        }
        let filter = Self::design(
            est.num_taps,
            band,
            sample_rate_hz,
            FirWindow::Kaiser { beta: est.beta },
        )?;
        Ok((est, filter))
    }

    /// Designs a type-I linear-phase Kaiser FIR filter directly from a digital
    /// [`FilterMaskSpec`] (`sample_rate_hz` must be `Some(fs)`).
    ///
    /// The cut-off frequencies are placed in the middle of the transition bands and the filter
    /// length is refined iteratively until the passband ripple and stopband attenuation of the
    /// mask are met.
    ///
    /// # Arguments
    /// * `spec` - Tolerance mask with band edges, `gpass_db`, `gstop_db` and the sampling rate.
    ///
    /// # Returns
    /// The final [`KaiserOrderEstimate`] together with the designed filter.
    ///
    /// # Errors
    /// * [`FilterError::MissingSampleRate`] if `spec.sample_rate_hz` is `None`.
    /// * [`FilterError::InvalidSampleRate`], [`FilterError::InvalidRippleSpec`] and
    ///   [`FilterError::InvalidBandEdges`] for an invalid specification.
    /// * Errors of [`FirFilter::design`] and [`kaiserord`], or a failure to meet the mask within
    ///   the iteration or tap limits.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{BandEdgesSpec, FilterMaskSpec, FirFilter};
    ///
    /// let spec = FilterMaskSpec {
    ///     edges: BandEdgesSpec::Lowpass { pass_hz: 100.0, stop_hz: 150.0 },
    ///     gpass_db: 1.0,
    ///     gstop_db: 60.0,
    ///     sample_rate_hz: Some(1000.0),
    /// };
    /// let (est, fir) = FirFilter::design_from_mask(&spec)?;
    /// assert_eq!(fir.num_taps(), est.num_taps);
    /// assert_eq!(fir.num_taps() % 2, 1);
    /// assert!(fir.magnitude_db_hz(50.0, 1000.0)? > -1.0);
    /// assert!(fir.magnitude_db_hz(200.0, 1000.0)? < -60.0);
    ///
    /// // Without a sampling rate the digital design is impossible.
    /// let analog = FilterMaskSpec { sample_rate_hz: None, ..spec };
    /// assert!(FirFilter::design_from_mask(&analog).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_from_mask(spec: &FilterMaskSpec) -> FilterResult<(KaiserOrderEstimate, Self)> {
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
        let (band, transition_hz) = match spec.edges {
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
                    FilterBand::Lowpass {
                        cutoff_hz: 0.5 * (pass_hz + stop_hz),
                    },
                    stop_hz - pass_hz,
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
                    FilterBand::Highpass {
                        cutoff_hz: 0.5 * (stop_hz + pass_hz),
                    },
                    pass_hz - stop_hz,
                )
            }
            BandEdgesSpec::Bandpass {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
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
                    FilterBand::Bandpass {
                        low_hz: 0.5 * (stop_low_hz + pass_low_hz),
                        high_hz: 0.5 * (pass_high_hz + stop_high_hz),
                    },
                    (pass_low_hz - stop_low_hz).min(stop_high_hz - pass_high_hz),
                )
            }
            BandEdgesSpec::Bandstop {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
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
                    FilterBand::Bandstop {
                        low_hz: 0.5 * (pass_low_hz + stop_low_hz),
                        high_hz: 0.5 * (stop_high_hz + pass_high_hz),
                    },
                    (stop_low_hz - pass_low_hz).min(pass_high_hz - stop_high_hz),
                )
            }
        };

        // Symmetric passband ripple (±gpass_db after 0 dB normalisation) and stopband attenuation:
        let ratio_p = 10.0_f64.powf(spec.gpass_db / 20.0);
        let delta_p = (ratio_p - 1.0) / (ratio_p + 1.0);
        let atten_p_db = if delta_p > 0.0 {
            -20.0 * delta_p.log10()
        } else {
            spec.gstop_db
        };
        let mut eff_atten_db = spec.gstop_db.max(atten_p_db);
        let (mut est, mut filter) = Self::design_kaiser(band, transition_hz, eff_atten_db, fs)?;

        // Dense type-I re-check and fine-tuning of the band edges as well as of the stop-
        // and passband (esp. when both transition slopes overlap in BP/BS).
        let mut converged = false;
        for _ in 0..MAX_MASK_REFINE_ITERS {
            let checks = mask_check_points(spec.edges, transition_hz, nyquist, est.num_taps);
            let eval_db = |f_hz: f64| type1_mag_db_omega(&filter.taps, PI * f_hz / nyquist);

            let pass_edges_ok = checks
                .pass_edges
                .iter()
                .all(|&fp| (-spec.gpass_db..=spec.gpass_db).contains(&eval_db(fp)));
            let mut pass_interior_ok = true;
            let mut pass_overshoot_ok = true;
            for &fp in &checks.pass_interior {
                let db = eval_db(fp);
                if db > spec.gpass_db {
                    pass_overshoot_ok = false;
                    pass_interior_ok = false;
                } else if db < -spec.gpass_db {
                    pass_interior_ok = false;
                }
            }
            let stop_edges_ok = checks
                .stop_edges
                .iter()
                .all(|&f_stop| eval_db(f_stop) <= -spec.gstop_db);
            let stop_interior_ok = checks
                .stop_interior
                .iter()
                .all(|&f_stop| eval_db(f_stop) <= -spec.gstop_db);

            if pass_edges_ok && pass_interior_ok && stop_edges_ok && stop_interior_ok {
                converged = true;
                break;
            }

            if !stop_interior_ok || !pass_overshoot_ok {
                eff_atten_db += 1.5;
                let next_est = kaiserord(eff_atten_db, transition_hz, fs)?;
                let mut next_taps = next_est.num_taps.max(est.num_taps);
                if next_taps.is_multiple_of(2) {
                    next_taps += 1;
                }
                if next_taps > MAX_FIR_TAPS {
                    return Err(FilterError::OrderTooHigh {
                        order: next_taps,
                        max: MAX_FIR_TAPS,
                    });
                }
                est = KaiserOrderEstimate {
                    num_taps: next_taps,
                    beta: next_est.beta,
                };
            } else {
                let next_taps = est.num_taps + 2 * (est.num_taps / 128).max(1);
                if next_taps > MAX_FIR_TAPS {
                    return Err(FilterError::OrderTooHigh {
                        order: next_taps,
                        max: MAX_FIR_TAPS,
                    });
                }
                est.num_taps = next_taps;
            }
            filter = Self::design(
                est.num_taps,
                band,
                fs,
                FirWindow::Kaiser { beta: est.beta },
            )?;
        }

        if !converged {
            return Err(FilterError::ConvergenceFailure {
                context: "FirFilter::design_from_mask",
                iterations: MAX_MASK_REFINE_ITERS,
            });
        }

        Ok((est, filter))
    }

    /// Returns the impulse-response coefficients `h[0..num_taps]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![1.0, 2.0, 1.0])?;
    /// assert_eq!(fir.taps(), &[1.0, 2.0, 1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// Returns the number of filter coefficients (taps).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![1.0, 2.0, 1.0])?;
    /// assert_eq!(fir.num_taps(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn num_taps(&self) -> usize {
        self.taps.len()
    }

    /// Returns the filter order `N = num_taps - 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![1.0, 2.0, 1.0])?;
    /// assert_eq!(fir.order(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn order(&self) -> usize {
        self.taps.len().saturating_sub(1)
    }

    /// Returns the cached [`FirSymmetry`] class of the impulse response (`O(1)`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirSymmetry};
    ///
    /// assert_eq!(FirFilter::from_taps(vec![1.0, 2.0, 1.0])?.symmetry(), FirSymmetry::Symmetric);
    /// assert_eq!(FirFilter::from_taps(vec![1.0, 0.0, -1.0])?.symmetry(), FirSymmetry::Antisymmetric);
    /// assert_eq!(FirFilter::from_taps(vec![1.0, 2.0, 3.0])?.symmetry(), FirSymmetry::General);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn symmetry(&self) -> FirSymmetry {
        self.symmetry
    }

    /// Returns `true` if the taps are symmetric or antisymmetric, i.e. the filter has exactly
    /// linear phase (types I-IV). Runs in `O(1)` thanks to the cached symmetry.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// assert!(FirFilter::from_taps(vec![1.0, 2.0, 1.0])?.is_linear_phase());
    /// assert!(!FirFilter::from_taps(vec![1.0, 2.0, 3.0])?.is_linear_phase());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn is_linear_phase(&self) -> bool {
        self.symmetry != FirSymmetry::General
    }

    /// Returns the constant group delay `(num_taps - 1) / 2` in samples for linear-phase
    /// filters, or `None` for a general (non-symmetric) impulse response. Runs in `O(1)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let sym = FirFilter::from_taps(vec![1.0, 2.0, 2.0, 1.0])?;
    /// assert_eq!(sym.linear_phase_delay_samples(), Some(1.5));
    /// let general = FirFilter::from_taps(vec![1.0, 2.0, 3.0])?;
    /// assert_eq!(general.linear_phase_delay_samples(), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn linear_phase_delay_samples(&self) -> Option<f64> {
        self.is_linear_phase().then_some(0.5 * (self.order() as f64))
    }

    /// Evaluates the complex frequency response `H(e^{jω})` at the normalised angular
    /// frequency `omega` (in rad/sample).
    ///
    /// # Arguments
    /// * `omega` - Normalised angular frequency in rad/sample (`π` is the Nyquist frequency).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    /// use std::f64::consts::PI;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let dc = fir.freq_response(0.0);
    /// assert!((dc.re - 1.0).abs() < 1e-12 && dc.im.abs() < 1e-12);
    /// assert!(fir.freq_response(PI).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        eval_taps_with_symmetry(&self.taps, self.symmetry, omega)
    }

    /// Evaluates the complex frequency response at `freq_hz` for the sampling rate
    /// `sample_rate_hz`.
    ///
    /// # Errors
    /// * [`FilterError::InvalidSampleRate`] for an invalid sampling rate.
    /// * [`FilterError::InvalidCutoff`] if `freq_hz` is negative, non-finite or above Nyquist.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let dc = fir.freq_response_hz(0.0, 1000.0)?;
    /// assert!((dc.re - 1.0).abs() < 1e-12);
    /// assert!(fir.freq_response_hz(600.0, 1000.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freq_response_hz(
        &self,
        freq_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Complex64> {
        Ok(self.freq_response(digital_freq_to_omega(freq_hz, sample_rate_hz)?))
    }

    /// Batch evaluation of `H(e^{jω})` for normalised angular frequencies (rad/sample).
    ///
    /// # Returns
    /// One complex response value per entry of `omegas`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    /// use std::f64::consts::PI;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let h = fir.freqz(&[0.0, PI]);
    /// assert_eq!(h.len(), 2);
    /// assert!((h[0].re - 1.0).abs() < 1e-12);
    /// assert!(h[1].norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Batch evaluation of `H(e^{j 2π f / f_s})` for frequencies given in Hz.
    ///
    /// # Errors
    /// Same as [`FirFilter::freq_response_hz`], reported for the first invalid frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let h = fir.freqz_hz(&[0.0, 500.0], 1000.0)?;
    /// assert!((h[0].norm() - 1.0).abs() < 1e-12);
    /// assert!(h[1].norm() < 1e-12);
    /// assert!(fir.freqz_hz(&[0.0, -1.0], 1000.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freqz_hz(&self, freqs_hz: &[f64], sample_rate_hz: f64) -> FilterResult<Vec<Complex64>> {
        freqs_hz
            .iter()
            .map(|&f| self.freq_response_hz(f, sample_rate_hz))
            .collect()
    }

    /// Fast FFT-based batch evaluation of `H(e^{jω_k})` in `O(K log K)` on `num_points`
    /// equally spaced frequencies of the half circle `[0, π)`.
    ///
    /// # Arguments
    /// * `num_points` - Number of frequency points `K` (`>= 1`).
    ///
    /// # Returns
    /// A tuple `(omegas, response)` with `ω_k = π k / K` in rad/sample.
    ///
    /// # Errors
    /// [`FilterError::InvalidGridSize`] if `num_points == 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    /// use std::f64::consts::PI;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let (omegas, h) = fir.freqz_fft(4)?;
    /// assert_eq!(omegas.len(), 4);
    /// assert_eq!(h.len(), 4);
    /// assert!((omegas[1] - PI / 4.0).abs() < 1e-12);
    /// assert!((h[0].re - 1.0).abs() < 1e-12);
    /// assert!((h[1] - fir.freq_response(omegas[1])).norm() < 1e-12);
    /// assert!(fir.freqz_fft(0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freqz_fft(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<Complex64>)> {
        if num_points == 0 {
            return Err(FilterError::InvalidGridSize { count: 0, min: 1 });
        }
        let fft_len = 2 * num_points;
        let mut buf = vec![Complex64::new(0.0, 0.0); fft_len];
        for (n, &h) in self.taps.iter().enumerate() {
            buf[n % fft_len].re += h;
        }
        fft_in_place(&mut buf, false);
        let omegas: Vec<f64> = (0..num_points)
            .map(|k| PI * (k as f64) / (num_points as f64))
            .collect();
        buf.truncate(num_points);
        Ok((omegas, buf))
    }

    /// Fast FFT-based batch evaluation on `num_points` equally spaced frequencies of
    /// `[0, fs/2)` in Hz.
    ///
    /// # Arguments
    /// * `num_points` - Number of frequency points (`>= 1`).
    /// * `sample_rate_hz` - Sampling rate in Hz.
    ///
    /// # Returns
    /// A tuple `(freqs_hz, response)`.
    ///
    /// # Errors
    /// * [`FilterError::InvalidSampleRate`] for an invalid sampling rate.
    /// * [`FilterError::InvalidGridSize`] if `num_points == 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let (freqs, h) = fir.freqz_fft_hz(4, 1000.0)?;
    /// assert_eq!(freqs, vec![0.0, 125.0, 250.0, 375.0]);
    /// assert!((h[0].norm() - 1.0).abs() < 1e-12);
    /// assert!(fir.freqz_fft_hz(4, 0.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freqz_fft_hz(
        &self,
        num_points: usize,
        sample_rate_hz: f64,
    ) -> FilterResult<(Vec<f64>, Vec<Complex64>)> {
        validate_sample_rate(sample_rate_hz)?;
        let (_, resp) = self.freqz_fft(num_points)?;
        let nyquist = 0.5 * sample_rate_hz;
        let freqs: Vec<f64> = (0..num_points)
            .map(|k| nyquist * (k as f64) / (num_points as f64))
            .collect();
        Ok((freqs, resp))
    }

    /// Returns the discrete impulse response `h[0..num_samples]`, i.e. the taps truncated or
    /// zero-padded to `num_samples` values.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![1.0, 2.0, 3.0])?;
    /// assert_eq!(fir.impulse_response(5), vec![1.0, 2.0, 3.0, 0.0, 0.0]);
    /// assert_eq!(fir.impulse_response(2), vec![1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn impulse_response(&self, num_samples: usize) -> Vec<f64> {
        let mut out = vec![0.0_f64; num_samples];
        let copy_len = num_samples.min(self.taps.len());
        out[..copy_len].copy_from_slice(&self.taps[..copy_len]);
        out
    }

    /// Returns the discrete step response `s[0..num_samples]` (cumulative sum of the taps).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![1.0, 2.0, 3.0])?;
    /// assert_eq!(fir.step_response(5), vec![1.0, 3.0, 6.0, 6.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn step_response(&self, num_samples: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(num_samples);
        let mut acc = 0.0_f64;
        for n in 0..num_samples {
            if n < self.taps.len() {
                acc += self.taps[n];
            }
            out.push(acc);
        }
        out
    }

    /// Linear magnitude `|H(f)|` at `freq_hz`.
    ///
    /// # Errors
    /// Same as [`FirFilter::freq_response_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert!((fir.magnitude_hz(0.0, 1000.0)? - 1.0).abs() < 1e-12);
    /// assert!(fir.magnitude_hz(500.0, 1000.0)? < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Level `20·log10(|H(f)|)` in dB at `freq_hz`.
    ///
    /// # Errors
    /// Same as [`FirFilter::freq_response_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// // |H| = cos(ω/2): at fs/4 this is cos(π/4) ≈ −3.01 dB.
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert!((fir.magnitude_db_hz(250.0, 1000.0)? + 3.0103).abs() < 1e-3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Phase `arg H(f)` in radians at `freq_hz`.
    ///
    /// # Errors
    /// Same as [`FirFilter::freq_response_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    /// use std::f64::consts::FRAC_PI_4;
    ///
    /// // H = e^{-jω/2}·cos(ω/2): at fs/4 the phase is −π/4.
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert!((fir.phase_rad_hz(250.0, 1000.0)? + FRAC_PI_4).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phase `arg H(f)` in degrees at `freq_hz`.
    ///
    /// # Errors
    /// Same as [`FirFilter::freq_response_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert!((fir.phase_deg_hz(250.0, 1000.0)? + 45.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.phase_rad_hz(freq_hz, sample_rate_hz)?.to_degrees())
    }

    /// Deprecated alias of [`Self::magnitude_hz`]; use that method instead.
    ///
    /// # Errors
    /// Same as [`Self::magnitude_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// #[allow(deprecated)]
    /// let value = fir.magnitude_at(250.0, 1000.0)?;
    /// assert!((value - fir.magnitude_hz(250.0, 1000.0)?).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn magnitude_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_hz(freq_hz, sample_rate_hz)
    }

    /// Deprecated alias of [`Self::magnitude_db_hz`]; use that method instead.
    ///
    /// # Errors
    /// Same as [`Self::magnitude_db_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// #[allow(deprecated)]
    /// let value = fir.magnitude_db_at(250.0, 1000.0)?;
    /// assert!((value - fir.magnitude_db_hz(250.0, 1000.0)?).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn magnitude_db_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_db_hz(freq_hz, sample_rate_hz)
    }

    /// Deprecated alias of [`Self::phase_rad_hz`]; use that method instead.
    ///
    /// # Errors
    /// Same as [`Self::phase_rad_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// #[allow(deprecated)]
    /// let value = fir.phase_rad_at(250.0, 1000.0)?;
    /// assert!((value - fir.phase_rad_hz(250.0, 1000.0)?).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn phase_rad_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_rad_hz(freq_hz, sample_rate_hz)
    }

    /// Deprecated alias of [`Self::phase_deg_hz`]; use that method instead.
    ///
    /// # Errors
    /// Same as [`Self::phase_deg_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// #[allow(deprecated)]
    /// let value = fir.phase_deg_at(250.0, 1000.0)?;
    /// assert!((value - fir.phase_deg_hz(250.0, 1000.0)?).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn phase_deg_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_deg_hz(freq_hz, sample_rate_hz)
    }

    /// Group delay in samples at the normalised angular frequency `omega` (rad/sample).
    ///
    /// For linear-phase filters this is exactly the constant `(num_taps - 1) / 2`; otherwise it
    /// is computed from `-d arg H / dω = Re{ (Σ n·h[n]·e^{-jωn}) / H }`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let linear = FirFilter::from_taps(vec![1.0, 2.0, 1.0])?;
    /// assert_eq!(linear.group_delay_samples(0.7), 1.0);
    ///
    /// // A pure one-sample delay has a group delay of one sample.
    /// let delay = FirFilter::from_taps(vec![0.0, 1.0])?;
    /// assert!((delay.group_delay_samples(0.3) - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        if let Some(delay) = self.linear_phase_delay_samples() {
            return delay;
        }
        let (s_step, c_step) = omega.sin_cos();
        let step = Complex64::new(c_step, -s_step);
        let mut e = Complex64::new(1.0, 0.0);
        let mut h = Complex64::new(0.0, 0.0);
        let mut nh = Complex64::new(0.0, 0.0);
        for (n, &tap) in self.taps.iter().enumerate() {
            if (n & 63) == 0 && n > 0 {
                let (sn, cn) = (omega * (n as f64)).sin_cos();
                e = Complex64::new(cn, -sn);
            }
            let term = e * tap;
            h += term;
            nh += term * (n as f64);
            e *= step;
        }
        if h.norm_sqr() <= 1e-30 {
            0.5 * (self.order() as f64)
        } else {
            (nh / h).re
        }
    }

    /// Group delay in seconds at `freq_hz` for the sampling rate `sample_rate_hz`.
    ///
    /// # Errors
    /// Same as [`FirFilter::freq_response_hz`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![1.0, 2.0, 1.0])?;
    /// // (3 - 1) / 2 = 1 sample at 1 kHz = 1 ms.
    /// assert!((fir.group_delay_seconds(100.0, 1000.0)? - 0.001).abs() < 1e-15);
    /// assert!(fir.group_delay_seconds(100.0, -1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn group_delay_seconds(
        &self,
        freq_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<f64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
    }

    /// Causal offline convolution of `input` into the pre-allocated buffer `out`
    /// (completely allocation-free, zero initial state).
    ///
    /// Symmetric and antisymmetric filters use a folded kernel that halves the multiplications.
    ///
    /// # Arguments
    /// * `input` - Input signal.
    /// * `out` - Output buffer; must have the same length as `input`.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut out = [0.0; 4];
    /// fir.filter_causal_into(&[1.0, 1.0, 1.0, 1.0], &mut out)?;
    /// assert_eq!(out, [0.5, 1.0, 1.0, 1.0]);
    ///
    /// let mut short = [0.0; 2];
    /// assert!(fir.filter_causal_into(&[1.0, 1.0, 1.0], &mut short).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filter_causal_into(&self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        let n = input.len();
        let m = self.taps.len();
        let taps = &self.taps;
        let prefix = m.min(n);

        for (i, dst) in out.iter_mut().enumerate().take(prefix) {
            let mut acc = 0.0_f64;
            for (k, &h) in taps.iter().enumerate().take(i + 1) {
                acc += h * input[i - k];
            }
            *dst = acc;
        }

        if n >= m {
            let pairs = m / 2;
            let has_center = !m.is_multiple_of(2);
            let center_tap = if has_center { taps[pairs] } else { 0.0 };
            for i in m..n {
                let win = &input[(i + 1 - m)..=i];
                out[i] = match self.symmetry {
                    FirSymmetry::Symmetric => {
                        dot_symmetric_unrolled(&taps[..pairs], win, center_tap, has_center)
                    }
                    FirSymmetry::Antisymmetric => {
                        dot_antisymmetric_unrolled(&taps[..pairs], win)
                    }
                    FirSymmetry::General => dot_general_rev_unrolled(taps, win),
                };
            }
        }
        Ok(())
    }

    /// Causal offline convolution of a signal (zero initial state).
    ///
    /// For long filters (`num_taps >= 128`) and sufficiently long signals
    /// (`len >= 4 * num_taps`) the overlap-save FFT convolver [`FirConvolver`] is used
    /// automatically.
    ///
    /// # Returns
    /// The filtered signal with the same length as `input`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert_eq!(fir.filter_causal(&[1.0, 1.0, 1.0, 1.0]), vec![0.5, 1.0, 1.0, 1.0]);
    /// assert!(fir.filter_causal(&[]).is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filter_causal(&self, input: &[f64]) -> Vec<f64> {
        if self.taps.len() >= FFT_CONV_MIN_TAPS && input.len() >= 4 * self.taps.len() {
            return self.convolver().convolve_causal(input);
        }
        let mut out = vec![0.0; input.len()];
        let _ = self.filter_causal_into(input, &mut out);
        out
    }

    /// Zero-phase offline filtering with a symmetric type-I FIR filter into `out`, reusing
    /// `scratch` (allocation-free after warm-up).
    ///
    /// # Arguments
    /// * `input` - Input signal.
    /// * `out` - Output buffer of the same length as `input`.
    /// * `scratch` - Reusable work buffer, see [`FirZeroPhaseScratch`].
    ///
    /// # Errors
    /// * [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    /// * [`FilterError::UnstableFilter`] if the filter is not symmetric with an odd tap count.
    /// * [`FilterError::SignalTooShort`] if `input.len() < (num_taps - 1) / 2 + 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirFilter, FirZeroPhaseScratch};
    ///
    /// let fir = FirFilter::from_taps(vec![0.25, 0.5, 0.25])?;
    /// let input = [1.0; 8];
    /// let mut out = [0.0; 8];
    /// let mut scratch = FirZeroPhaseScratch::with_capacity(input.len(), fir.num_taps());
    /// fir.filter_zero_phase_with_scratch(&input, &mut out, &mut scratch)?;
    /// for y in out {
    ///     assert!((y - 1.0).abs() < 1e-12);
    /// }
    ///
    /// // Even tap counts are not supported.
    /// let even = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert!(even.filter_zero_phase_with_scratch(&input, &mut out, &mut scratch).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filter_zero_phase_with_scratch(
        &self,
        input: &[f64],
        out: &mut [f64],
        scratch: &mut FirZeroPhaseScratch,
    ) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        if self.taps.len().is_multiple_of(2) || self.symmetry != FirSymmetry::Symmetric {
            return Err(FilterError::UnstableFilter {
                context: "FirFilter::filter_zero_phase erfordert symmetrisches FIR mit ungerader Tap-Zahl",
            });
        }
        let delay = (self.taps.len() - 1) / 2;
        let min_len = delay + 1;
        let n = input.len();
        if n < min_len {
            return Err(FilterError::SignalTooShort { len: n, min_len });
        }

        fill_odd_padded(&mut scratch.padded, input, delay);
        let padded = &scratch.padded;
        let taps = &self.taps;
        let t_len = taps.len();
        let center_tap = taps[delay];

        let half_taps = &taps[..delay];
        for (i, dst) in out.iter_mut().enumerate().take(n) {
            let win = &padded[i..(i + t_len)];
            *dst = dot_symmetric_unrolled(half_taps, win, center_tap, true);
        }
        Ok(())
    }

    /// Zero-phase offline filtering of a symmetric type-I FIR filter into `out`
    /// (allocates an internal scratch buffer; see
    /// [`FirFilter::filter_zero_phase_with_scratch`] to avoid that).
    ///
    /// # Errors
    /// Same as [`FirFilter::filter_zero_phase_with_scratch`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.25, 0.5, 0.25])?;
    /// let input = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    /// let mut out = [0.0; 6];
    /// fir.filter_zero_phase_into(&input, &mut out)?;
    /// // Odd-extension padding reproduces a linear ramp exactly.
    /// for (y, x) in out.iter().zip(input) {
    ///     assert!((y - x).abs() < 1e-12);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filter_zero_phase_into(&self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        let mut scratch = FirZeroPhaseScratch::with_capacity(input.len(), self.taps.len());
        self.filter_zero_phase_with_scratch(input, out, &mut scratch)
    }

    /// Zero-phase offline filtering with a symmetric type-I FIR filter (odd tap count).
    ///
    /// Odd-extension edge padding by `delay = (num_taps - 1) / 2` samples on both sides and
    /// exact delay compensation yield **zero phase shift without squaring the magnitude**
    /// (unlike `SosFilter::filtfilt`, which applies `|H|²`).
    ///
    /// # Returns
    /// The filtered signal with the same length as `input`.
    ///
    /// # Errors
    /// * [`FilterError::UnstableFilter`] if the filter is not symmetric with an odd tap count.
    /// * [`FilterError::SignalTooShort`] if `input.len() < delay + 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.25, 0.5, 0.25])?;
    /// let ramp: Vec<f64> = (0..10).map(f64::from).collect();
    /// let out = fir.filter_zero_phase(&ramp)?;
    /// assert_eq!(out.len(), ramp.len());
    /// for (y, x) in out.iter().zip(&ramp) {
    ///     assert!((y - x).abs() < 1e-12);
    /// }
    /// assert!(FirFilter::from_taps(vec![0.5, 0.5])?.filter_zero_phase(&ramp).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filter_zero_phase(&self, input: &[f64]) -> FilterResult<Vec<f64>> {
        if self.taps.len().is_multiple_of(2) || self.symmetry != FirSymmetry::Symmetric {
            return Err(FilterError::UnstableFilter {
                context: "FirFilter::filter_zero_phase erfordert symmetrisches FIR mit ungerader Tap-Zahl",
            });
        }
        let delay = (self.taps.len() - 1) / 2;
        let min_len = delay + 1;
        let n = input.len();
        if n < min_len {
            return Err(FilterError::SignalTooShort { len: n, min_len });
        }

        let total = n + 2 * delay;
        if self.taps.len() >= FFT_CONV_MIN_TAPS && total >= 4 * self.taps.len() {
            let mut padded = Vec::with_capacity(total);
            fill_odd_padded(&mut padded, input, delay);
            let conv = self.convolver().convolve_causal(&padded);
            return Ok(conv[(2 * delay)..(2 * delay + n)].to_vec());
        }

        let mut out = vec![0.0; n];
        self.filter_zero_phase_into(input, &mut out)?;
        Ok(out)
    }

    /// Forward-backward zero-phase offline filtering (`|H(e^{jω})|²`, zero phase shift) for
    /// **any** FIR filter — including even-length (type-II/IV), antisymmetric, and minimum-phase
    /// filters that [`Self::filter_zero_phase`] cannot shift by an integer delay.
    ///
    /// Applies odd-reflection edge padding of length `min(3 * num_taps, input.len() - 1)` on both
    /// ends, runs the filter forward, reverses, runs it backward, and returns the central `input.len()`
    /// samples.
    ///
    /// # Arguments
    /// * `input` - Input signal (at least 2 samples for filters with `num_taps > 1`).
    ///
    /// # Returns
    /// The zero-phase filtered signal with the same length as `input`.
    ///
    /// # Errors
    /// [`FilterError::SignalTooShort`] if `num_taps > 1` and `input.len() < 2`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// // Works on even-length (type-II) FIR filters where `filter_zero_phase` is rejected.
    /// let even = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let ramp: Vec<f64> = (0..16).map(f64::from).collect();
    /// let y = even.filtfilt(&ramp)?;
    /// assert_eq!(y.len(), ramp.len());
    /// assert!((y[8] - ramp[8]).abs() < 1e-12);
    /// assert!(even.filtfilt(&[1.0]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt(&self, input: &[f64]) -> FilterResult<Vec<f64>> {
        let n = input.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.taps.len() == 1 {
            let g2 = self.taps[0] * self.taps[0];
            return Ok(input.iter().map(|&x| x * g2).collect());
        }
        if n < 2 {
            return Err(FilterError::SignalTooShort { len: n, min_len: 2 });
        }

        let pad = (3 * self.taps.len()).min(n - 1);
        let mut padded = Vec::with_capacity(n + 2 * pad);
        fill_odd_padded(&mut padded, input, pad);
        let mut fwd = self.filter_causal(&padded);
        fwd.reverse();
        let mut bwd = self.filter_causal(&fwd);
        bwd.reverse();
        bwd.copy_within(pad..(pad + n), 0);
        bwd.truncate(n);
        Ok(bwd)
    }

    /// Creates a stateful overlap-save FFT convolver for this filter.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut conv = fir.convolver();
    /// assert_eq!(conv.num_taps(), 2);
    /// let y = conv.convolve_causal(&[1.0, 1.0, 1.0]);
    /// assert!((y[0] - 0.5).abs() < 1e-12 && (y[2] - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn convolver(&self) -> FirConvolver {
        FirConvolver::new(self)
    }

    /// Creates a causal real-time [`StreamingFir`] (clones the coefficients).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut stream = fir.streaming();
    /// assert_eq!(stream.process_sample(1.0), 0.5);
    /// assert_eq!(stream.process_sample(1.0), 1.0);
    /// // The original filter is still usable.
    /// assert_eq!(fir.num_taps(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn streaming(&self) -> StreamingFir {
        self.clone().into_streaming()
    }

    /// Converts this filter into a [`StreamingFir`] without copying the coefficient vector
    /// for the reversed-tap table.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// assert_eq!(stream.process_sample(2.0), 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn into_streaming(self) -> StreamingFir {
        let len = self.taps.len();
        let pairs = len / 2;
        let has_center = !len.is_multiple_of(2);
        let center_tap = if has_center { self.taps[pairs] } else { 0.0 };
        let half_taps = if self.symmetry == FirSymmetry::General {
            Vec::new()
        } else {
            self.taps[..pairs].to_vec()
        };
        let taps_rev = if self.symmetry == FirSymmetry::General {
            let mut v = self.taps;
            v.reverse();
            v
        } else {
            Vec::new()
        };

        StreamingFir {
            taps_rev,
            half_taps,
            center_tap,
            has_center,
            symmetry: self.symmetry,
            len,
            buf: vec![0.0; 2 * len],
            pos: 0,
        }
    }
}

/// Reusable work buffer for the allocation-free [`FirFilter::filter_zero_phase_with_scratch`].
///
/// # Examples
///
/// ```
/// use filter_design::{FirFilter, FirZeroPhaseScratch};
///
/// let fir = FirFilter::from_taps(vec![0.25, 0.5, 0.25])?;
/// let mut scratch = FirZeroPhaseScratch::new();
/// let mut out = [0.0; 4];
/// fir.filter_zero_phase_with_scratch(&[1.0; 4], &mut out, &mut scratch)?;
/// assert!(scratch.padded_capacity() >= 6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct FirZeroPhaseScratch {
    padded: Vec<f64>,
}

impl FirZeroPhaseScratch {
    /// Creates an empty work buffer (no allocation until first use).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirZeroPhaseScratch;
    ///
    /// let scratch = FirZeroPhaseScratch::new();
    /// assert_eq!(scratch.padded_capacity(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a work buffer for signals up to `signal_len` samples and filters up to
    /// `num_taps` taps, so that no re-allocation is needed afterwards.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirZeroPhaseScratch;
    ///
    /// let scratch = FirZeroPhaseScratch::with_capacity(100, 5);
    /// assert!(scratch.padded_capacity() >= 104);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_capacity(signal_len: usize, num_taps: usize) -> Self {
        let delay = num_taps / 2;
        Self {
            padded: Vec::with_capacity(signal_len.saturating_add(2 * delay)),
        }
    }

    /// Currently reserved buffer capacity in samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirZeroPhaseScratch;
    ///
    /// let scratch = FirZeroPhaseScratch::with_capacity(100, 5);
    /// assert!(scratch.padded_capacity() >= 104);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn padded_capacity(&self) -> usize {
        self.padded.capacity()
    }
}

fn fill_odd_padded(padded: &mut Vec<f64>, input: &[f64], delay: usize) {
    let n = input.len();
    let total = n + 2 * delay;
    padded.clear();
    if padded.capacity() < total {
        padded.reserve(total - padded.capacity());
    }
    let x0 = input[0];
    for k in (1..=delay).rev() {
        padded.push(2.0 * x0 - input[k]);
    }
    padded.extend_from_slice(input);
    let x_last = input[n - 1];
    for k in 1..=delay {
        padded.push(2.0 * x_last - input[n - 1 - k]);
    }
}

/// Branch-free real-time FIR processor with a double-mirrored ring buffer and symmetry
/// folding for SIMD auto-vectorisation.
///
/// Create one via [`FirFilter::streaming`] or [`FirFilter::into_streaming`].
///
/// # Examples
///
/// ```
/// use filter_design::FirFilter;
///
/// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
/// let y: Vec<f64> = [1.0, 1.0, 1.0].iter().map(|&x| stream.process_sample(x)).collect();
/// assert_eq!(y, vec![0.5, 1.0, 1.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct StreamingFir {
    taps_rev: Vec<f64>,
    half_taps: Vec<f64>,
    center_tap: f64,
    has_center: bool,
    symmetry: FirSymmetry,
    len: usize,
    buf: Vec<f64>,
    pos: usize,
}

impl StreamingFir {
    /// Resets the internal ring buffer to zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// assert_eq!(stream.process_sample(1.0), 0.5);
    /// stream.reset();
    /// assert_eq!(stream.process_sample(0.0), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    /// Initialises the ring buffer to the steady-state DC level `x0`, avoiding a start-up
    /// transient for signals that begin at `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// stream.set_steady_state(1.0);
    /// assert_eq!(stream.process_sample(1.0), 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn set_steady_state(&mut self, x0: f64) {
        self.buf.fill(x0);
        self.pos = 0;
    }

    /// Processes a single sample (branch-free inner loop with symmetry folding) and returns
    /// the corresponding output sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// assert_eq!(stream.process_sample(1.0), 0.5);
    /// assert_eq!(stream.process_sample(1.0), 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let m = self.len;
        let p = self.pos;
        self.buf[p] = x;
        self.buf[p + m] = x;
        let window = &self.buf[(p + 1)..(p + 1 + m)];
        let acc = eval_fir_window(
            window,
            self.symmetry,
            &self.taps_rev,
            &self.half_taps,
            self.center_tap,
            self.has_center,
        );
        self.pos = if p + 1 == m { 0 } else { p + 1 };
        acc
    }

    /// Processes a block of samples *in place*.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// let mut block = [1.0, 1.0, 1.0];
    /// stream.process_chunk_in_place(&mut block);
    /// assert_eq!(block, [0.5, 1.0, 1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_chunk_in_place(&mut self, samples: &mut [f64]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
    }

    /// Processes `input` into the output buffer `out` of equal length.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// let mut out = [0.0; 3];
    /// stream.process_into(&[1.0, 1.0, 1.0], &mut out)?;
    /// assert_eq!(out, [0.5, 1.0, 1.0]);
    /// assert!(stream.process_into(&[1.0], &mut out).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (dst, &src) in out.iter_mut().zip(input) {
            *dst = self.process_sample(src);
        }
        Ok(())
    }

    /// Initialises the internal `f64` ring buffer to the steady-state `f32` DC level `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// stream.set_steady_state_f32(1.0);
    /// assert_eq!(stream.process_sample_f32(1.0), 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn set_steady_state_f32(&mut self, x0: f32) {
        self.set_steady_state(f64::from(x0));
    }

    /// Processes a single `f32` sample using internal `f64` arithmetic.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// assert_eq!(stream.process_sample_f32(1.0), 0.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_sample_f32(&mut self, x: f32) -> f32 {
        self.process_sample(f64::from(x)) as f32
    }

    /// Processes an `f32` block *in place* (internal `f64` state, allocation-free).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// let mut block = [1.0_f32, 1.0, 1.0];
    /// stream.process_chunk_f32(&mut block);
    /// assert_eq!(block, [0.5, 1.0, 1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_chunk_f32(&mut self, samples: &mut [f32]) {
        for s in samples {
            *s = self.process_sample_f32(*s);
        }
    }

    /// Processes an `f32` block *in place* (alias of [`Self::process_chunk_f32`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// let mut block = [1.0_f32, 1.0, 1.0];
    /// stream.process_chunk_in_place_f32(&mut block);
    /// assert_eq!(block, [0.5, 1.0, 1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_chunk_in_place_f32(&mut self, samples: &mut [f32]) {
        self.process_chunk_f32(samples);
    }

    /// Processes the `f32` slice `input` into `out` without allocation, using internal `f64`
    /// state.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FirFilter;
    ///
    /// let mut stream = FirFilter::from_taps(vec![0.5, 0.5])?.into_streaming();
    /// let mut out = [0.0_f32; 3];
    /// stream.process_into_f32(&[1.0, 1.0, 1.0], &mut out)?;
    /// assert_eq!(out, [0.5, 1.0, 1.0]);
    /// assert!(stream.process_into_f32(&[1.0], &mut out).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into_f32(&mut self, input: &[f32], out: &mut [f32]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (dst, &src) in out.iter_mut().zip(input) {
            *dst = self.process_sample_f32(src);
        }
        Ok(())
    }
}

/// 4-accumulator unrolled dot product for symmetric linear-phase FIR filters.
///
/// Breaks the serial IEEE-754 `fadd` dependency chain so out-of-order CPUs keep
/// multiple FMA pipes saturated even without `-ffast-math`.
#[inline]
fn dot_symmetric_unrolled(
    half_taps: &[f64],
    window: &[f64],
    center_tap: f64,
    has_center: bool,
) -> f64 {
    let m = window.len();
    let pairs = half_taps.len();
    let mut a0 = if has_center {
        center_tap * window[pairs]
    } else {
        0.0
    };
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let mut k = 0usize;
    let limit = pairs & !3;
    while k < limit {
        a0 += half_taps[k] * (window[k] + window[m - 1 - k]);
        a1 += half_taps[k + 1] * (window[k + 1] + window[m - 2 - k]);
        a2 += half_taps[k + 2] * (window[k + 2] + window[m - 3 - k]);
        a3 += half_taps[k + 3] * (window[k + 3] + window[m - 4 - k]);
        k += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while k < pairs {
        acc += half_taps[k] * (window[k] + window[m - 1 - k]);
        k += 1;
    }
    acc
}

/// 4-accumulator unrolled dot product for antisymmetric linear-phase FIR filters.
#[inline]
fn dot_antisymmetric_unrolled(half_taps: &[f64], window: &[f64]) -> f64 {
    let m = window.len();
    let pairs = half_taps.len();
    let mut a0 = 0.0;
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let mut k = 0usize;
    let limit = pairs & !3;
    while k < limit {
        a0 += half_taps[k] * (window[m - 1 - k] - window[k]);
        a1 += half_taps[k + 1] * (window[m - 2 - k] - window[k + 1]);
        a2 += half_taps[k + 2] * (window[m - 3 - k] - window[k + 2]);
        a3 += half_taps[k + 3] * (window[m - 4 - k] - window[k + 3]);
        k += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while k < pairs {
        acc += half_taps[k] * (window[m - 1 - k] - window[k]);
        k += 1;
    }
    acc
}

/// 4-accumulator unrolled reversed dot product for general (asymmetric) FIR filters.
#[inline]
fn dot_general_rev_unrolled(taps: &[f64], window: &[f64]) -> f64 {
    let m = taps.len();
    let mut a0 = 0.0;
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let mut k = 0usize;
    let limit = m & !3;
    while k < limit {
        a0 += taps[k] * window[m - 1 - k];
        a1 += taps[k + 1] * window[m - 2 - k];
        a2 += taps[k + 2] * window[m - 3 - k];
        a3 += taps[k + 3] * window[m - 4 - k];
        k += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while k < m {
        acc += taps[k] * window[m - 1 - k];
        k += 1;
    }
    acc
}

#[inline]
fn eval_fir_window(
    window: &[f64],
    symmetry: FirSymmetry,
    taps_rev: &[f64],
    half_taps: &[f64],
    center_tap: f64,
    has_center: bool,
) -> f64 {
    match symmetry {
        FirSymmetry::Symmetric => dot_symmetric_unrolled(half_taps, window, center_tap, has_center),
        FirSymmetry::Antisymmetric => dot_antisymmetric_unrolled(half_taps, window),
        FirSymmetry::General => {
            let mut a0 = 0.0;
            let mut a1 = 0.0;
            let mut a2 = 0.0;
            let mut a3 = 0.0;
            let (t_chunks, t_rem) = taps_rev.as_chunks::<4>();
            let (w_chunks, w_rem) = window.as_chunks::<4>();
            for (tc, wc) in t_chunks.iter().zip(w_chunks.iter()) {
                a0 += tc[0] * wc[0];
                a1 += tc[1] * wc[1];
                a2 += tc[2] * wc[2];
                a3 += tc[3] * wc[3];
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            for (&h, &s) in t_rem.iter().zip(w_rem.iter()) {
                acc += h * s;
            }
            acc
        }
    }
}

/// Fast stateful overlap-save FFT convolver for long FIR filters.
///
/// After construction, [`Self::process_into`] is completely allocation-free and supports
/// arbitrary chunk sizes. Internally it uses an `(N / 2)`-packed [`RealFftPlan`] with the
/// `1 / N` inverse-FFT normalization pre-multiplied into the kernel spectrum so the hot path
/// needs neither full complex spectra nor a per-block scaling loop.
///
/// # Examples
///
/// ```
/// use filter_design::{FirConvolver, FirFilter};
///
/// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
/// let mut conv = FirConvolver::new(&fir);
/// let mut out = [0.0; 3];
/// conv.process_into(&[1.0, 1.0, 1.0], &mut out)?;
/// assert!((out[0] - 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct FirConvolver {
    plan: RealFftPlan,
    /// Pre-scaled (`1 / fft_size`) Hermitian R2C spectrum of the zero-padded FIR taps.
    h_spec: Vec<Complex64>,
    /// Frequency-domain scratch buffer of length `fft_size / 2 + 1`.
    spec: Vec<Complex64>,
    /// Real time-domain block scratch buffer of length `fft_size`.
    time_buf: Vec<f64>,
    history: Vec<f64>,
    num_taps: usize,
    block_step: usize,
}

impl FirConvolver {
    /// Creates an overlap-save convolver with an automatically chosen FFT size
    /// (a power of two, at least `max(4 * num_taps, 256)`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let conv = FirConvolver::new(&fir);
    /// assert_eq!(conv.fft_size(), 256);
    /// assert_eq!(conv.num_taps(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(filter: &FirFilter) -> Self {
        let fft_size = (4 * filter.num_taps()).max(256).next_power_of_two();
        // fft_size is guaranteed to be a power of two >= max(num_taps, 256).
        Self::build(filter, fft_size)
    }

    /// Creates an overlap-save convolver with an explicit power-of-two FFT size
    /// `>= max(num_taps, 2)`.
    ///
    /// # Errors
    /// [`FilterError::InvalidGridSize`] if `fft_size` is not a power of two or is smaller than
    /// `max(num_taps, 2)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let conv = FirConvolver::with_fft_size(&fir, 8)?;
    /// assert_eq!(conv.fft_size(), 8);
    /// assert!(FirConvolver::with_fft_size(&fir, 12).is_err()); // not a power of two
    /// assert!(FirConvolver::with_fft_size(&fir, 1).is_err()); // too small
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_fft_size(filter: &FirFilter, fft_size: usize) -> FilterResult<Self> {
        let min_fft = filter.num_taps().max(2).next_power_of_two();
        if !fft_size.is_power_of_two() || fft_size < filter.num_taps().max(2) {
            return Err(FilterError::InvalidGridSize {
                count: fft_size,
                min: min_fft,
            });
        }
        Ok(Self::build(filter, fft_size))
    }

    fn build(filter: &FirFilter, fft_size: usize) -> Self {
        let plan = RealFftPlan::new(fft_size).unwrap_or_else(|_| unreachable!());
        let spec_len = plan.spectrum_len();
        let mut time_buf = vec![0.0_f64; fft_size];
        time_buf[..filter.num_taps()].copy_from_slice(filter.taps());

        let mut h_spec = vec![Complex64::new(0.0, 0.0); spec_len];
        let _ = plan.rfft(&time_buf, &mut h_spec);

        // Fold the `1 / fft_size` IFFT normalization into the kernel spectrum once at setup time.
        let inv_n = 1.0 / (fft_size as f64);
        for c in &mut h_spec {
            *c *= inv_n;
        }

        let overlap = filter.num_taps().saturating_sub(1);
        let block_step = fft_size - overlap;
        Self {
            plan,
            h_spec,
            spec: vec![Complex64::new(0.0, 0.0); spec_len],
            time_buf,
            history: vec![0.0; overlap],
            num_taps: filter.num_taps(),
            block_step,
        }
    }

    /// Returns the FFT block size in use.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let conv = FirConvolver::with_fft_size(&fir, 16)?;
    /// assert_eq!(conv.fft_size(), 16);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.plan.fft_size()
    }

    /// Maximum number of new samples per FFT block (`fft_size - (num_taps - 1)`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let conv = FirConvolver::with_fft_size(&fir, 16)?;
    /// assert_eq!(conv.block_step(), 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn block_step(&self) -> usize {
        self.block_step
    }

    /// Returns the number of taps of the convolved filter.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// assert_eq!(FirConvolver::new(&fir).num_taps(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn num_taps(&self) -> usize {
        self.num_taps
    }

    /// Resets the overlap state to zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut conv = FirConvolver::new(&fir);
    /// let mut out = [0.0; 1];
    /// conv.process_into(&[1.0], &mut out)?;
    /// conv.reset();
    /// conv.process_into(&[0.0], &mut out)?;
    /// assert!(out[0].abs() < 1e-12); // the previous sample was forgotten
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }

    /// Convolves `input` statefully and allocation-free into `out`; arbitrary chunk sizes are
    /// supported and the overlap state is carried across calls.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut conv = FirConvolver::new(&fir);
    /// let mut a = [0.0; 2];
    /// let mut b = [0.0; 2];
    /// conv.process_into(&[1.0, 1.0], &mut a)?;
    /// conv.process_into(&[1.0, 1.0], &mut b)?;
    /// let streamed = [a[0], a[1], b[0], b[1]];
    /// for (y, e) in streamed.iter().zip([0.5, 1.0, 1.0, 1.0]) {
    ///     assert!((y - e).abs() < 1e-12);
    /// }
    /// assert!(conv.process_into(&[1.0], &mut a).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        let overlap = self.history.len();
        let fft_size = self.plan.fft_size();
        let mut offset = 0usize;

        while offset < input.len() {
            let chunk_len = (input.len() - offset).min(self.block_step);
            let chunk = &input[offset..offset + chunk_len];

            self.time_buf[..overlap].copy_from_slice(&self.history);
            self.time_buf[overlap..overlap + chunk_len].copy_from_slice(chunk);
            self.time_buf[(overlap + chunk_len)..fft_size].fill(0.0);

            self.plan.rfft(&self.time_buf, &mut self.spec)?;
            for (w, &hs) in self.spec.iter_mut().zip(self.h_spec.iter()) {
                *w *= hs;
            }
            self.plan.irfft_unscaled(&mut self.spec, &mut self.time_buf)?;

            out[offset..offset + chunk_len]
                .copy_from_slice(&self.time_buf[overlap..overlap + chunk_len]);

            if overlap > 0 {
                if chunk_len >= overlap {
                    self.history.copy_from_slice(&chunk[(chunk_len - overlap)..]);
                } else {
                    self.history.copy_within(chunk_len..overlap, 0);
                    self.history[(overlap - chunk_len)..].copy_from_slice(chunk);
                }
            }
            offset += chunk_len;
        }
        Ok(())
    }

    /// Resets the state and causally convolves `input` into `out`.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut conv = FirConvolver::new(&fir);
    /// let mut out = [0.0; 3];
    /// conv.convolve_causal_into(&[1.0, 1.0, 1.0], &mut out)?;
    /// assert!((out[0] - 0.5).abs() < 1e-12 && (out[2] - 1.0).abs() < 1e-12);
    /// // Calling again starts from a clean state.
    /// conv.convolve_causal_into(&[1.0, 1.0, 1.0], &mut out)?;
    /// assert!((out[0] - 0.5).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn convolve_causal_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        self.reset();
        self.process_into(input, out)
    }

    /// Resets the state and returns the causal convolution of `input` as a new `Vec<f64>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FirConvolver, FirFilter};
    ///
    /// let fir = FirFilter::from_taps(vec![0.5, 0.5])?;
    /// let mut conv = FirConvolver::new(&fir);
    /// let y = conv.convolve_causal(&[1.0, 1.0, 1.0]);
    /// assert_eq!(y.len(), 3);
    /// assert!((y[0] - 0.5).abs() < 1e-12 && (y[1] - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn convolve_causal(&mut self, input: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; input.len()];
        let _ = self.convolve_causal_into(input, &mut out);
        out
    }
}

/// Modified Bessel function of the first kind, order 0, `I_0(x)`, via its convergent power series.
fn bessel_i0(x: f64) -> f64 {
    let half_sq = 0.25 * x * x;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=60 {
        let kf = k as f64;
        term *= half_sq / (kf * kf);
        sum += term;
        if term <= 1e-16 * sum {
            break;
        }
    }
    sum
}

#[inline]
fn ideal_lowpass_sample(x: f64, fc_norm: f64) -> f64 {
    if x.abs() <= 1e-12 {
        2.0 * fc_norm
    } else {
        (TAU * fc_norm * x).sin() / (PI * x)
    }
}

#[inline]
fn unit_impulse(x: f64) -> f64 {
    if x.abs() <= 1e-12 { 1.0 } else { 0.0 }
}

fn eval_taps(taps: &[f64], omega: f64) -> Complex64 {
    eval_taps_with_symmetry(taps, classify_symmetry(taps), omega)
}

/// Fast frequency-response evaluation: one `sin_cos` plus phase recursion for general filters,
/// Chebyshev recurrence with symmetry folding for linear-phase filters (types I-IV).
fn eval_taps_with_symmetry(taps: &[f64], symmetry: FirSymmetry, omega: f64) -> Complex64 {
    let n = taps.len();
    if n <= 4 || symmetry == FirSymmetry::General {
        let (s_step, c_step) = omega.sin_cos();
        let step = Complex64::new(c_step, -s_step);
        let mut e = Complex64::new(1.0, 0.0);
        let mut acc = Complex64::new(0.0, 0.0);
        for (k, &h) in taps.iter().enumerate() {
            if (k & 63) == 0 && k > 0 {
                let (sk, ck) = (omega * (k as f64)).sin_cos();
                e = Complex64::new(ck, -sk);
            }
            acc += e * h;
            e *= step;
        }
        return acc;
    }

    let tau = 0.5 * ((n - 1) as f64);
    let (sp, cp) = (omega * tau).sin_cos();
    let phase = Complex64::new(cp, -sp);

    if !n.is_multiple_of(2) {
        let m = (n - 1) / 2;
        let c1 = omega.cos();
        let two_c1 = 2.0 * c1;
        match symmetry {
            FirSymmetry::Symmetric => {
                let mut amp = taps[m];
                let mut c_prev = 1.0;
                let mut c_curr = c1;
                for k in 1..=m {
                    amp += (taps[m - k] + taps[m + k]) * c_curr;
                    let c_next = two_c1 * c_curr - c_prev;
                    c_prev = c_curr;
                    c_curr = c_next;
                }
                phase * amp
            }
            FirSymmetry::Antisymmetric => {
                let s1 = omega.sin();
                let mut amp = 0.0;
                let mut v_prev = 0.0;
                let mut v_curr = s1;
                for k in 1..=m {
                    amp += (taps[m - k] - taps[m + k]) * v_curr;
                    let v_next = two_c1 * v_curr - v_prev;
                    v_prev = v_curr;
                    v_curr = v_next;
                }
                phase * Complex64::new(0.0, amp)
            }
            FirSymmetry::General => unreachable!(),
        }
    } else {
        let m = n / 2;
        let (s_half, c_half) = (0.5 * omega).sin_cos();
        let two_c1 = 4.0 * c_half * c_half - 2.0;
        match symmetry {
            FirSymmetry::Symmetric => {
                let mut amp = 0.0;
                let mut u_prev = c_half;
                let mut u_curr = (two_c1 - 1.0) * c_half;
                for k in 1..=m {
                    let u = if k == 1 { u_prev } else { u_curr };
                    amp += (taps[m - k] + taps[m - 1 + k]) * u;
                    if k >= 2 {
                        let u_next = two_c1 * u_curr - u_prev;
                        u_prev = u_curr;
                        u_curr = u_next;
                    }
                }
                phase * amp
            }
            FirSymmetry::Antisymmetric => {
                let mut amp = 0.0;
                let mut v_prev = s_half;
                let mut v_curr = (two_c1 + 1.0) * s_half;
                for k in 1..=m {
                    let v = if k == 1 { v_prev } else { v_curr };
                    amp += (taps[m - k] - taps[m - 1 + k]) * v;
                    if k >= 2 {
                        let v_next = two_c1 * v_curr - v_prev;
                        v_prev = v_curr;
                        v_curr = v_next;
                    }
                }
                phase * Complex64::new(0.0, amp)
            }
            FirSymmetry::General => unreachable!(),
        }
    }
}

pub(crate) fn validate_sample_rate(sample_rate_hz: f64) -> FilterResult<()> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    Ok(())
}

fn validate_beta(beta: f64) -> FilterResult<()> {
    if !beta.is_finite() || !(0.0..=50.0).contains(&beta) {
        return Err(FilterError::InvalidParameter {
            name: "beta",
            value: beta,
            reason: "erfordert 0.0 <= beta <= 50.0",
        });
    }
    Ok(())
}

fn validate_digital_cutoff(cutoff_hz: f64, nyquist_hz: f64) -> FilterResult<()> {
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyquist_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz,
            nyquist_hz,
        });
    }
    Ok(())
}

pub(crate) fn validate_digital_band(
    low_hz: f64,
    high_hz: f64,
    nyquist_hz: f64,
) -> FilterResult<()> {
    if !low_hz.is_finite()
        || !high_hz.is_finite()
        || low_hz <= 0.0
        || low_hz >= high_hz
        || high_hz >= nyquist_hz
    {
        return Err(FilterError::InvalidBandEdges { low_hz, high_hz });
    }
    Ok(())
}

/// Magnitude response in dB of a symmetric type-I FIR filter (odd tap count) via
/// the Chebyshev cosine recurrence `cos(kω) = 2 cos(ω) cos((k−1)ω) − cos((k−2)ω)`.
pub(crate) fn type1_mag_db_omega(taps: &[f64], omega: f64) -> f64 {
    debug_assert!(taps.len() % 2 == 1);
    let m = (taps.len() - 1) / 2;
    let mut acc = taps[m];
    if m >= 1 {
        let c1 = omega.cos();
        let two_c1 = 2.0 * c1;
        let mut c_prev = 1.0;
        let mut c_curr = c1;
        for k in 1..=m {
            acc += 2.0 * taps[m - k] * c_curr;
            let c_next = two_c1 * c_curr - c_prev;
            c_prev = c_curr;
            c_curr = c_next;
        }
    }
    mag_to_db(acc.abs())
}

pub(crate) struct MaskCheckPoints {
    pub(crate) pass_edges: Vec<f64>,
    pub(crate) pass_interior: Vec<f64>,
    pub(crate) stop_edges: Vec<f64>,
    pub(crate) stop_interior: Vec<f64>,
}

fn push_interval(out: &mut Vec<f64>, start: f64, end: f64, n_pts: usize) {
    if n_pts == 0 || end < start {
        return;
    }
    if n_pts == 1 || (end - start).abs() <= 0.0 {
        out.push(start);
        return;
    }
    let denom = (n_pts - 1) as f64;
    for i in 0..n_pts {
        out.push(start + (end - start) * (i as f64) / denom);
    }
}

pub(crate) fn mask_check_points(
    edges: BandEdgesSpec,
    transition_hz: f64,
    nyquist_hz: f64,
    num_taps: usize,
) -> MaskCheckPoints {
    let base_pts = (2 * num_taps).clamp(128, 2048);
    let cluster_pts = 32usize;
    let cluster_w = 2.0 * transition_hz;

    let mut pass_edges = Vec::new();
    let mut pass_interior = Vec::new();
    let mut stop_edges = Vec::new();
    let mut stop_interior = Vec::new();

    match edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            pass_edges.extend([0.0, pass_hz]);
            push_interval(&mut pass_interior, 0.0, pass_hz, base_pts);
            push_interval(
                &mut pass_interior,
                (pass_hz - cluster_w).max(0.0),
                pass_hz,
                cluster_pts,
            );
            stop_edges.push(stop_hz);
            push_interval(&mut stop_interior, stop_hz, nyquist_hz, base_pts);
            push_interval(
                &mut stop_interior,
                stop_hz,
                (stop_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            pass_edges.extend([pass_hz, nyquist_hz]);
            push_interval(&mut pass_interior, pass_hz, nyquist_hz, base_pts);
            push_interval(
                &mut pass_interior,
                pass_hz,
                (pass_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
            stop_edges.push(stop_hz);
            push_interval(&mut stop_interior, 0.0, stop_hz, base_pts);
            push_interval(
                &mut stop_interior,
                (stop_hz - cluster_w).max(0.0),
                stop_hz,
                cluster_pts,
            );
        }
        BandEdgesSpec::Bandpass {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            pass_edges.extend([pass_low_hz, pass_high_hz]);
            push_interval(&mut pass_interior, pass_low_hz, pass_high_hz, base_pts);
            push_interval(
                &mut pass_interior,
                pass_low_hz,
                (pass_low_hz + cluster_w).min(pass_high_hz),
                cluster_pts,
            );
            push_interval(
                &mut pass_interior,
                (pass_high_hz - cluster_w).max(pass_low_hz),
                pass_high_hz,
                cluster_pts,
            );
            stop_edges.extend([stop_low_hz, stop_high_hz]);
            push_interval(&mut stop_interior, 0.0, stop_low_hz, base_pts);
            push_interval(
                &mut stop_interior,
                (stop_low_hz - cluster_w).max(0.0),
                stop_low_hz,
                cluster_pts,
            );
            push_interval(&mut stop_interior, stop_high_hz, nyquist_hz, base_pts);
            push_interval(
                &mut stop_interior,
                stop_high_hz,
                (stop_high_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            pass_edges.extend([0.0, pass_low_hz, pass_high_hz, nyquist_hz]);
            push_interval(&mut pass_interior, 0.0, pass_low_hz, base_pts);
            push_interval(
                &mut pass_interior,
                (pass_low_hz - cluster_w).max(0.0),
                pass_low_hz,
                cluster_pts,
            );
            push_interval(&mut pass_interior, pass_high_hz, nyquist_hz, base_pts);
            push_interval(
                &mut pass_interior,
                pass_high_hz,
                (pass_high_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
            stop_edges.extend([stop_low_hz, stop_high_hz]);
            push_interval(&mut stop_interior, stop_low_hz, stop_high_hz, base_pts);
            push_interval(
                &mut stop_interior,
                stop_low_hz,
                (stop_low_hz + cluster_w).min(stop_high_hz),
                cluster_pts,
            );
            push_interval(
                &mut stop_interior,
                (stop_high_hz - cluster_w).max(stop_low_hz),
                stop_high_hz,
                cluster_pts,
            );
        }
    }

    MaskCheckPoints {
        pass_edges,
        pass_interior,
        stop_edges,
        stop_interior,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn bessel_i0_matches_reference_values() {
        assert_abs_diff_eq!(bessel_i0(0.0), 1.0, epsilon = 1e-15);
        assert_abs_diff_eq!(bessel_i0(1.0), 1.266_065_877_752_008, epsilon = 1e-14);
        assert_abs_diff_eq!(bessel_i0(5.0), 27.239_871_823_604_44, epsilon = 1e-12);
    }

    #[test]
    fn windows_are_symmetric_and_validate_inputs() {
        let windows = [
            FirWindow::Rectangular,
            FirWindow::Hann,
            FirWindow::Hamming,
            FirWindow::Blackman,
            FirWindow::BlackmanHarris,
            FirWindow::Kaiser { beta: 6.5 },
        ];
        for win in windows {
            assert_eq!(win.coefficients(1).unwrap(), vec![1.0]);
            assert_eq!(win.coefficients(0), Err(FilterError::InvalidOrder(0)));
            let c = win.coefficients(33).unwrap();
            assert_eq!(c.len(), 33);
            for i in 0..16 {
                assert_abs_diff_eq!(c[i], c[32 - i], epsilon = 1e-14);
            }
        }
        assert!(FirWindow::Kaiser { beta: -1.0 }.coefficients(11).is_err());
        assert!(FirWindow::Kaiser { beta: 80.0 }.coefficients(11).is_err());
    }

    #[test]
    fn design_lp_hp_bp_bs_meet_gain_and_constant_delay() {
        let fs = 48_000.0;
        let win = FirWindow::Blackman;

        // HP/BS verlangen ungerade Tap-Zahl.
        assert!(FirFilter::highpass(64, 2_000.0, fs, win).is_err());
        assert!(FirFilter::bandstop(64, 2_000.0, 6_000.0, fs, win).is_err());

        let lp = FirFilter::lowpass(81, 2_000.0, fs, win).unwrap();
        assert!(lp.is_linear_phase());
        assert_abs_diff_eq!(lp.magnitude_db_hz(0.0, fs).unwrap(), 0.0, epsilon = 1e-12);
        assert!(lp.magnitude_db_hz(6_000.0, fs).unwrap() < -55.0);
        assert_abs_diff_eq!(lp.group_delay_samples(0.2), 40.0, epsilon = 1e-12);

        let hp = FirFilter::highpass(81, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(
            hp.magnitude_db_hz(24_000.0, fs).unwrap(),
            0.0,
            epsilon = 1e-12
        );
        assert!(hp.magnitude_db_hz(1_000.0, fs).unwrap() < -55.0);

        let bp = FirFilter::bandpass(121, 2_000.0, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(
            bp.magnitude_db_hz(4_000.0, fs).unwrap(),
            0.0,
            epsilon = 1e-12
        );
        assert!(bp.magnitude_db_hz(200.0, fs).unwrap() < -55.0);
        assert!(bp.magnitude_db_hz(14_000.0, fs).unwrap() < -55.0);

        let bs = FirFilter::bandstop(121, 2_000.0, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(bs.magnitude_db_hz(0.0, fs).unwrap(), 0.0, epsilon = 1e-12);
        assert!(bs.magnitude_db_hz(4_000.0, fs).unwrap() < -55.0);
    }

    #[test]
    fn mask_design_meets_all_four_band_specs() {
        let fs = 48_000.0;
        let specs = [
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

        for spec in &specs {
            let (est, fir) = FirFilter::design_from_mask(spec).unwrap();
            assert_eq!(est.num_taps % 2, 1);
            assert!(fir.is_linear_phase());
            let assert_band = |start: f64, end: f64, is_pass: bool| {
                for i in 0..500 {
                    let f = start + (end - start) * (i as f64) / 499.0;
                    let db = fir.magnitude_db_hz(f, fs).unwrap();
                    if is_pass {
                        assert!(
                            (-spec.gpass_db..=spec.gpass_db).contains(&db),
                            "Durchlassverletzung bei {f:.1} Hz: {db:.3} dB"
                        );
                    } else {
                        assert!(
                            db <= -spec.gstop_db,
                            "Sperrverletzung bei {f:.1} Hz: {db:.3} dB > -{:.3} dB",
                            spec.gstop_db
                        );
                    }
                }
            };
            let nyq = 0.5 * fs;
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
    fn type1_chebyshev_eval_matches_complex_eval_and_errors_are_typed() {
        let fs = 48_000.0;
        let fir = FirFilter::lowpass(65, 2_500.0, fs, FirWindow::Kaiser { beta: 6.5 }).unwrap();
        for i in 0..=40 {
            let f = 24_000.0 * (i as f64) / 40.0;
            let omega = PI * f / 24_000.0;
            let db_fast = type1_mag_db_omega(fir.taps(), omega);
            let db_ref = fir.magnitude_db_hz(f, fs).unwrap();
            if db_ref.is_finite() && db_ref > -200.0 {
                assert_abs_diff_eq!(db_fast, db_ref, epsilon = 1e-8);
            }
        }
        assert!(matches!(
            FirFilter::from_taps(vec![f64::NAN]),
            Err(FilterError::InvalidCoefficients { .. })
        ));
        assert!(matches!(
            FirFilter::highpass(64, 2_000.0, fs, FirWindow::Hann),
            Err(FilterError::EvenTapsNotSupported { num_taps: 64, .. })
        ));
        assert!(matches!(
            FirWindow::Kaiser { beta: -1.0 }.coefficients(11),
            Err(FilterError::InvalidParameter { name: "beta", .. })
        ));
        let missing_fs = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 2_000.0,
            },
            gpass_db: 0.5,
            gstop_db: 40.0,
            sample_rate_hz: None,
        };
        assert_eq!(
            FirFilter::design_from_mask(&missing_fs),
            Err(FilterError::MissingSampleRate)
        );
        let even_fir = FirFilter::lowpass(64, 2_000.0, fs, FirWindow::Hann).unwrap();
        assert!(matches!(
            even_fir.filter_zero_phase(&[0.0; 100]),
            Err(FilterError::UnstableFilter { .. })
        ));
    }

    #[test]
    fn streaming_and_zero_phase_behave_as_expected() {
        let fs = 48_000.0;
        let fir = FirFilter::lowpass(65, 2_500.0, fs, FirWindow::Kaiser { beta: 6.5 }).unwrap();
        let signal: Vec<f64> = (0..300)
            .map(|n| {
                let t = (n as f64) / fs;
                (TAU * 400.0 * t).sin() + 0.4 * (TAU * 12_000.0 * t).sin()
            })
            .collect();

        // Streaming matches causal filtering sample-for-sample.
        let causal = fir.filter_causal(&signal);
        let mut s = fir.streaming();
        let mut chunk = signal.clone();
        s.process_chunk_in_place(&mut chunk);
        for (&a, &b) in causal.iter().zip(&chunk) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-14);
        }

        // Steady-state DC invariance.
        let mut dc_stream = fir.streaming();
        dc_stream.set_steady_state(3.25);
        assert_abs_diff_eq!(dc_stream.process_sample(3.25), 3.25, epsilon = 1e-12);

        // Zero-phase filter preserves passband sine amplitude and phase (not squared!).
        let clean: Vec<f64> = (0..320)
            .map(|n| (TAU * 300.0 * (n as f64) / fs).sin())
            .collect();
        let zp = fir.filter_zero_phase(&clean).unwrap();
        for i in 80..240 {
            assert_abs_diff_eq!(zp[i], clean[i], epsilon = 1e-3);
        }

        // Short signal rejected cleanly.
        assert!(fir.filter_zero_phase(&[0.0; 10]).is_err());

        // Batch freqz, impulse and step response.
        let omegas = [0.0, 0.2, 1.0, PI];
        let batch = fir.freqz(&omegas);
        for (w, h) in omegas.iter().zip(batch) {
            assert!((h - fir.freq_response(*w)).norm() < 1e-15);
        }
        let imp = fir.impulse_response(80);
        let step = fir.step_response(80);
        assert_eq!(imp[..65], *fir.taps());
        assert_abs_diff_eq!(step[79], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn fast_eval_freqz_fft_streaming_and_overlap_save_match_reference() {
        let fs = 48_000.0;
        let sym_odd = FirFilter::lowpass(257, 3_500.0, fs, FirWindow::BlackmanHarris).unwrap();
        let sym_even = FirFilter::lowpass(64, 3_500.0, fs, FirWindow::Hamming).unwrap();
        let anti_odd = FirFilter::from_taps(vec![-0.2, 0.5, 0.0, -0.5, 0.2]).unwrap();
        let anti_even = FirFilter::from_taps(vec![-0.3, 0.7, -0.7, 0.3]).unwrap();
        let general = FirFilter::from_taps(vec![0.5, -0.2, 0.15, 0.4, -0.1, 0.05]).unwrap();

        assert_eq!(sym_odd.symmetry(), FirSymmetry::Symmetric);
        assert_eq!(sym_even.symmetry(), FirSymmetry::Symmetric);
        assert_eq!(anti_odd.symmetry(), FirSymmetry::Antisymmetric);
        assert_eq!(anti_even.symmetry(), FirSymmetry::Antisymmetric);
        assert_eq!(general.symmetry(), FirSymmetry::General);
        assert!(anti_odd.is_linear_phase());
        assert!(!general.is_linear_phase());

        // Schnelle eval_taps_with_symmetry vs. direkte DFT-Definition.
        for f in [&sym_odd, &sym_even, &anti_odd, &anti_even, &general] {
            for k in 0..=25 {
                let w = PI * (k as f64) / 25.0;
                let mut ref_h = Complex64::new(0.0, 0.0);
                for (n, &h) in f.taps().iter().enumerate() {
                    ref_h += Complex64::from_polar(h, -w * (n as f64));
                }
                let fast_h = f.freq_response(w);
                assert!(
                    (fast_h - ref_h).norm() < 1e-12,
                    "freq_response Abweichung ({:?}, N={}): {:e}",
                    f.symmetry(),
                    f.num_taps(),
                    (fast_h - ref_h).norm()
                );
            }
        }

        // freqz_fft matches direct freqz (also for num_points < num_taps).
        let (omegas, fft_spec) = sym_odd.freqz_fft(512).unwrap();
        let ref_spec = sym_odd.freqz(&omegas);
        for (a, b) in fft_spec.iter().zip(&ref_spec) {
            assert!((a - b).norm() < 1e-12);
        }
        assert!(sym_odd.freqz_fft(0).is_err());

        // Doubly mirrored StreamingFir + filter_causal_into on all symmetry classes.
        let sig_short: Vec<f64> = (0..180)
            .map(|n| (0.17 * n as f64).sin() + 0.4 * (0.91 * n as f64).cos())
            .collect();
        for f in [&sym_odd, &sym_even, &anti_odd, &anti_even, &general] {
            let mut ref_out = vec![0.0; sig_short.len()];
            for i in 0..sig_short.len() {
                let mut acc = 0.0;
                for (k, &h) in f.taps().iter().enumerate() {
                    if k <= i {
                        acc += h * sig_short[i - k];
                    }
                }
                ref_out[i] = acc;
            }
            let mut stream_out = vec![0.0; sig_short.len()];
            f.streaming().process_into(&sig_short, &mut stream_out).unwrap();
            let mut causal_out = vec![0.0; sig_short.len()];
            f.filter_causal_into(&sig_short, &mut causal_out).unwrap();
            for i in 0..sig_short.len() {
                assert_abs_diff_eq!(stream_out[i], ref_out[i], epsilon = 1e-13);
                assert_abs_diff_eq!(causal_out[i], ref_out[i], epsilon = 1e-13);
            }
        }

        // Scratch reuse for filter_zero_phase_with_scratch (no reallocation).
        let mut scratch = FirZeroPhaseScratch::with_capacity(sig_short.len(), sym_odd.num_taps());
        let cap_before = scratch.padded_capacity();
        let mut zp1 = vec![0.0; sig_short.len()];
        let mut zp2 = vec![0.0; sig_short.len()];
        let mut zp_big = sym_odd.filter_zero_phase(&sig_short).unwrap();
        let long_sig: Vec<f64> = (0..2_048)
            .map(|n| (0.07 * n as f64).sin() + 0.3 * (0.63 * n as f64).cos())
            .collect();
        let zp_long = sym_odd.filter_zero_phase(&long_sig).unwrap();
        let mut zp_long_direct = vec![0.0; long_sig.len()];
        sym_odd
            .filter_zero_phase_into(&long_sig, &mut zp_long_direct)
            .unwrap();
        for (a, b) in zp_long.iter().zip(&zp_long_direct) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
        // Anti-symmetric filters must be rejected for filter_zero_phase.
        assert!(anti_odd.filter_zero_phase(&sig_short).is_err());

        sym_odd
            .filter_zero_phase_with_scratch(&sig_short, &mut zp1, &mut scratch)
            .unwrap();
        assert_eq!(scratch.padded_capacity(), cap_before);
        sym_odd
            .filter_zero_phase_with_scratch(&sig_short, &mut zp2, &mut scratch)
            .unwrap();
        assert_eq!(scratch.padded_capacity(), cap_before);
        zp_big.iter().zip(&zp1).for_each(|(a, b)| assert_abs_diff_eq!(a, b, epsilon = 1e-13));
        zp1.iter().zip(&zp2).for_each(|(a, b)| assert_abs_diff_eq!(a, b, epsilon = 1e-15));
        zp_big.clear();

        // Overlap-Save FirConvolver (M = 257 & M = 513 on 32 768 samples + irregular chunks).
        let long32k: Vec<f64> = (0..32_768)
            .map(|n| (0.03 * n as f64).sin() + 0.5 * (0.41 * n as f64).cos())
            .collect();
        let f513 = FirFilter::lowpass(513, 2_000.0, fs, FirWindow::BlackmanHarris).unwrap();
        for f in [&sym_odd, &f513] {
            let mut ref_out = vec![0.0; long32k.len()];
            f.filter_causal_into(&long32k, &mut ref_out).unwrap();

            let mut conv = f.convolver();
            let batch_out = conv.convolve_causal(&long32k);
            for (a, b) in batch_out.iter().zip(&ref_out) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }

            // Streaming in irregular prime-sized chunks.
            conv.reset();
            let mut chunked_out = vec![0.0; long32k.len()];
            let chunk_sizes = [1, 7, 31, 127, 509, 1021];
            let mut pos = 0usize;
            let mut step_idx = 0usize;
            while pos < long32k.len() {
                let len = chunk_sizes[step_idx % chunk_sizes.len()].min(long32k.len() - pos);
                conv.process_into(
                    &long32k[pos..pos + len],
                    &mut chunked_out[pos..pos + len],
                )
                .unwrap();
                pos += len;
                step_idx += 1;
            }
            for (a, b) in chunked_out.iter().zip(&ref_out) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }
        }
        assert!(FirConvolver::with_fft_size(&sym_odd, 128).is_err());
        assert!(FirConvolver::with_fft_size(&sym_odd, 300).is_err());

        // Asymmetric (General) filters across small and medium explicit FFT sizes (N = 2, 4, 8, 16)
        // verify R2C/C2R conjugation and pre-scaled 1/N kernel accuracy against direct StreamingFir.
        let asym2 = FirFilter::from_taps(vec![0.75, -0.35]).unwrap();
        let mut ref2 = vec![0.0; 64];
        asym2.streaming().process_into(&long32k[..64], &mut ref2).unwrap();
        for &fft_sz in &[2, 4, 8, 16] {
            let mut c2 = FirConvolver::with_fft_size(&asym2, fft_sz).unwrap();
            let got = c2.convolve_causal(&long32k[..64]);
            for (a, b) in got.iter().zip(&ref2) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }
        }

        let asym7 = FirFilter::from_taps(vec![1.0, -0.42, 0.19, 0.71, -0.15, 0.08, -0.31]).unwrap();
        assert_eq!(asym7.symmetry(), FirSymmetry::General);
        let mut ref7 = vec![0.0; 256];
        asym7.streaming().process_into(&long32k[..256], &mut ref7).unwrap();
        for &fft_sz in &[8, 16, 32, 64] {
            let mut c7 = FirConvolver::with_fft_size(&asym7, fft_sz).unwrap();
            let got = c7.convolve_causal(&long32k[..256]);
            for (a, b) in got.iter().zip(&ref7) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn streaming_fir_f32_matches_f64_and_validates_lengths() {
        let fs = 96_000.0;
        let fir = FirFilter::lowpass(65, 2_000.0, fs, FirWindow::BlackmanHarris).unwrap();
        let mut s64 = fir.streaming();
        let mut s32 = fir.streaming();

        let input64: Vec<f64> = (0..512)
            .map(|n| (TAU * 500.0 * (n as f64) / fs).sin() * 0.7)
            .collect();
        let input32: Vec<f32> = input64.iter().map(|&v| v as f32).collect();
        let mut out64 = vec![0.0_f64; input64.len()];
        let mut out32 = vec![0.0_f32; input32.len()];

        s64.process_into(&input64, &mut out64).unwrap();
        s32.process_into_f32(&input32, &mut out32).unwrap();
        for (&a, &b) in out64.iter().zip(&out32) {
            assert!((f64::from(b) - a).abs() < 1e-5);
        }

        let mut dc32 = [2.25_f32; 16];
        s32.set_steady_state_f32(2.25);
        s32.process_chunk_in_place_f32(&mut dc32);
        for &v in &dc32 {
            assert_abs_diff_eq!(v, 2.25_f32, epsilon = 1e-5);
        }
        assert!(s32.process_into_f32(&[0.0; 4], &mut [0.0; 2]).is_err());
    }
}
