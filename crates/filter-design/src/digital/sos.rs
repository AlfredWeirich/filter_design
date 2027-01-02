//! Cascaded digital IIR filters ([`SosFilter`]) and their stateful real-time
//! execution ([`StreamingSos`]) in *Direct Form II Transposed*.
//!
//! A filter is stored as a cascade of second-order sections ([`Biquad`]), which is
//! numerically far more robust than a single high-order polynomial transfer function.
//! The module also provides IIR comb filters ([`iircomb`], [`iircomb_tf`]).
//!
//! ```
//! use filter_design::SosFilter;
//!
//! let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
//! assert!(sos.is_stable());
//!
//! let mut stream = sos.streaming();
//! let mut buf = [1.0_f64; 64];
//! stream.process_chunk_in_place(&mut buf);
//! assert!(buf[63] > 0.9); // step response settles towards the DC gain 1
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::PI;
use num_complex::Complex64;

use crate::digital::bilinear::{
    design_digital_allpass_1st_zpk, design_digital_allpass_2nd_zpk, design_digital_zpk_log_gain,
};
use crate::digital::biquad::Biquad;
use crate::digital::zpk2sos::{
    SosPairing, zpk_parts_to_sos_log_gain, zpk2sos, zpk2sos_with_pairing,
};
use crate::error::{FilterError, FilterResult};
use crate::order::{FilterMaskSpec, OrderEstimate, OrderFamily, estimate_filter_order};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::FilterFamily;
use crate::tf::{DigitalTf, sos2tf, sos2zpk};
use crate::transform::FilterBand;
use crate::zpk::{DigitalZpk, digital_freq_to_omega, mag_to_db};

/// Maximum supported comb-filter delay order $N = f_s / f_0$.
const MAX_COMB_ORDER: usize = 2048;

/// Kind of a digital IIR comb filter ([`iircomb`], [`SosFilter::comb`]).
///
/// # Examples
///
/// ```
/// use filter_design::{CombKind, iircomb};
///
/// let notch = iircomb(50.0, 20.0, CombKind::Notch, false, 200.0)?;
/// assert!(notch.magnitude_hz(50.0, 200.0)? < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CombKind {
    /// Notch comb filter with zeros at multiples of `f0_hz` (or `(k + 0.5) * f0_hz`).
    Notch,
    /// Peak comb filter with maxima at multiples of `f0_hz` (or `(k + 0.5) * f0_hz`).
    Peak,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct SosFilterSerde {
    sections: Vec<Biquad>,
}

#[cfg(feature = "serde")]
impl From<SosFilter> for SosFilterSerde {
    fn from(v: SosFilter) -> Self {
        Self {
            sections: v.sections,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SosFilterSerde> for SosFilter {
    type Error = FilterError;

    fn try_from(v: SosFilterSerde) -> FilterResult<Self> {
        Self::from_sections(v.sections)
    }
}

/// Digital IIR filter as a cascade of second-order sections ([`Biquad`]).
///
/// # Examples
///
/// ```
/// use filter_design::SosFilter;
///
/// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
/// assert_eq!(sos.sections().len(), 1);
/// assert!((sos.magnitude_hz(0.0, 48_000.0)? - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "SosFilterSerde", into = "SosFilterSerde"))]
pub struct SosFilter {
    sections: Vec<Biquad>,
}

impl SosFilter {
    /// Creates an `SosFilter` from a non-empty list of biquad sections.
    ///
    /// Every section is re-normalised via [`Biquad::new`].
    ///
    /// # Arguments
    /// * `sections` – the cascaded sections, in processing order.
    ///
    /// # Returns
    /// The cascade as an `SosFilter`.
    ///
    /// # Errors
    /// Returns [`FilterError::InvalidOrder`] if `sections` is empty, or a coefficient
    /// error if a section is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{Biquad, SosFilter};
    ///
    /// let bq = Biquad::new([0.2, 0.1, 0.05], [1.0, -0.5, 0.1])?;
    /// let sos = SosFilter::from_sections(vec![bq, bq])?;
    /// assert_eq!(sos.sections().len(), 2);
    /// assert!(SosFilter::from_sections(vec![]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_sections(sections: Vec<Biquad>) -> FilterResult<Self> {
        if sections.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        let mut normalized = Vec::with_capacity(sections.len());
        for sec in sections {
            normalized.push(Biquad::new(sec.b(), sec.a())?);
        }
        Ok(Self {
            sections: normalized,
        })
    }

    /// Factorises a digital ZPK transfer function into a stable SOS cascade.
    ///
    /// # Arguments
    /// * `zpk` – zeros, poles and gain of the digital filter.
    ///
    /// # Returns
    /// The equivalent cascade of second-order sections.
    ///
    /// # Errors
    /// Returns an error if the ZPK representation cannot be factorised (see `zpk2sos`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{DigitalZpk, SosFilter};
    ///
    /// use num_complex::Complex64;
    /// let zpk = DigitalZpk::new(
    ///     vec![Complex64::new(-1.0, 0.0)],
    ///     vec![Complex64::new(0.5, 0.0)],
    ///     0.25,
    /// )?;
    /// let sos = SosFilter::from_digital_zpk(&zpk)?;
    /// assert!(sos.is_stable());
    /// // DC gain: 0.25 * (1 + 1) / (1 - 0.5) = 1
    /// assert!((sos.freq_response(0.0).re - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_digital_zpk(zpk: &DigitalZpk) -> FilterResult<Self> {
        Ok(Self {
            sections: zpk2sos(zpk)?,
        })
    }

    /// Factorises a digital ZPK transfer function into a stable SOS cascade according to `pairing`.
    ///
    /// # Arguments
    /// * `zpk` – zeros, poles and gain of the digital filter.
    /// * `pairing` – pole/zero pairing strategy ([`SosPairing`]).
    ///
    /// # Returns
    /// The equivalent cascade of second-order sections.
    ///
    /// # Errors
    /// Returns an error if the ZPK representation cannot be factorised.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{DigitalZpk, SosFilter, SosPairing};
    ///
    /// use num_complex::Complex64;
    /// let zpk = DigitalZpk::new(
    ///     vec![Complex64::new(-1.0, 0.0)],
    ///     vec![Complex64::new(0.5, 0.0)],
    ///     0.25,
    /// )?;
    /// let a = SosFilter::from_digital_zpk_with_pairing(&zpk, SosPairing::KeepOdd)?;
    /// let b = SosFilter::from_digital_zpk(&zpk)?;
    /// let h = |f: &SosFilter| f.freq_response(0.7);
    /// assert!((h(&a) - h(&b)).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_digital_zpk_with_pairing(
        zpk: &DigitalZpk,
        pairing: SosPairing,
    ) -> FilterResult<Self> {
        Ok(Self {
            sections: zpk2sos_with_pairing(zpk, pairing)?,
        })
    }

    /// Designs a digital IIR filter directly as an SOS cascade for the given
    /// [`FilterFamily`], order `order`, [`FilterBand`] and sample rate `sample_rate_hz`.
    ///
    /// # Arguments
    /// * `family` – prototype family (Butterworth, Chebyshev, …).
    /// * `order` – prototype filter order.
    /// * `band` – band type and edge frequencies in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The designed filter.
    ///
    /// # Errors
    /// Returns an error for an invalid order, sample rate or band edges.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FilterBand, FilterFamily, SosFilter};
    ///
    /// let sos = SosFilter::design(
    ///     FilterFamily::Butterworth,
    ///     4,
    ///     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     48_000.0,
    /// )?;
    /// assert!(sos.is_stable());
    /// assert!((sos.magnitude_hz(1_000.0, 48_000.0)? - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design(
        family: FilterFamily,
        order: usize,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let (zeros, poles, gain_sign, ln_abs_gain) =
            design_digital_zpk_log_gain(family, order, band, sample_rate_hz)?;
        let sections =
            zpk_parts_to_sos_log_gain(&zeros, &poles, gain_sign, ln_abs_gain, SosPairing::Nearest)?;
        Ok(Self { sections })
    }

    /// Designs a minimum-order digital SOS filter from a digital tolerance mask
    /// (`spec.sample_rate_hz` must be `Some(fs)`).
    ///
    /// # Arguments
    /// * `order_family` – filter family used for the order estimation.
    /// * `spec` – tolerance mask (pass/stop edges and attenuations).
    ///
    /// # Returns
    /// The order estimate together with the designed filter.
    ///
    /// # Errors
    /// Returns [`FilterError::MissingSampleRate`] if `spec.sample_rate_hz` is `None`, or
    /// an error if the order estimation or the design fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{BandEdgesSpec, FilterMaskSpec, OrderFamily, SosFilter};
    ///
    /// let spec = FilterMaskSpec {
    ///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_200.0, stop_hz: 1_800.0 },
    ///     gpass_db: 0.5,
    ///     gstop_db: 45.0,
    ///     sample_rate_hz: Some(48_000.0),
    /// };
    /// let (est, sos) = SosFilter::design_from_mask(OrderFamily::Elliptic, &spec)?;
    /// assert!(est.order >= 1);
    /// assert!(sos.magnitude_db_hz(1_800.0, 48_000.0)? < -44.0);
    ///
    /// let no_fs = FilterMaskSpec { sample_rate_hz: None, ..spec };
    /// assert!(SosFilter::design_from_mask(OrderFamily::Elliptic, &no_fs).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design_from_mask(
        order_family: OrderFamily,
        spec: &FilterMaskSpec,
    ) -> FilterResult<(OrderEstimate, Self)> {
        let Some(fs) = spec.sample_rate_hz else {
            return Err(FilterError::MissingSampleRate);
        };
        let estimate = estimate_filter_order(order_family, spec)?;
        let sos = Self::design(estimate.family, estimate.order, estimate.band, fs)?;
        Ok((estimate, sos))
    }

    /// Convenience constructor for a digital Butterworth low-pass filter.
    ///
    /// # Arguments
    /// * `order` – filter order.
    /// * `cutoff_hz` – −3 dB cutoff frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The designed Butterworth filter.
    ///
    /// # Errors
    /// Returns an error for an invalid order, sample rate or cutoff frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// assert!((sos.magnitude_hz(0.0, 48_000.0)? - 1.0).abs() < 1e-12);
    /// assert!((sos.magnitude_hz(1_000.0, 48_000.0)? - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    /// assert!(SosFilter::butter_lowpass(4, 30_000.0, 48_000.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn butter_lowpass(
        order: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Lowpass { cutoff_hz },
            sample_rate_hz,
        )
    }

    /// Convenience constructor for a digital Butterworth high-pass filter.
    ///
    /// # Arguments
    /// * `order` – filter order.
    /// * `cutoff_hz` – −3 dB cutoff frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The designed Butterworth filter.
    ///
    /// # Errors
    /// Returns an error for an invalid order, sample rate or cutoff frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_highpass(4, 1_000.0, 48_000.0)?;
    /// assert!(sos.magnitude_hz(0.0, 48_000.0)? < 1e-12);
    /// assert!((sos.magnitude_hz(1_000.0, 48_000.0)? - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn butter_highpass(
        order: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Highpass { cutoff_hz },
            sample_rate_hz,
        )
    }

    /// Convenience constructor for a digital Butterworth band-pass filter.
    ///
    /// # Arguments
    /// * `order` – prototype filter order.
    /// * `low_hz` – lower −3 dB edge in Hz.
    /// * `high_hz` – upper −3 dB edge in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The designed Butterworth filter.
    ///
    /// # Errors
    /// Returns an error for an invalid order, sample rate or cutoff frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_bandpass(2, 800.0, 1_200.0, 48_000.0)?;
    /// assert!(sos.magnitude_hz(0.0, 48_000.0)? < 1e-12);
    /// assert!((sos.magnitude_hz(800.0, 48_000.0)? - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    /// assert!((sos.magnitude_hz(1_200.0, 48_000.0)? - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn butter_bandpass(
        order: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Bandpass { low_hz, high_hz },
            sample_rate_hz,
        )
    }

    /// Convenience constructor for a digital Butterworth band-stop (notch) filter.
    ///
    /// # Arguments
    /// * `order` – prototype filter order.
    /// * `low_hz` – lower −3 dB edge in Hz.
    /// * `high_hz` – upper −3 dB edge in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The designed Butterworth filter.
    ///
    /// # Errors
    /// Returns an error for an invalid order, sample rate or cutoff frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_bandstop(2, 800.0, 1_200.0, 48_000.0)?;
    /// assert!((sos.magnitude_hz(0.0, 48_000.0)? - 1.0).abs() < 1e-9);
    /// assert!((sos.magnitude_hz(800.0, 48_000.0)? - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    /// assert!(sos.magnitude_hz(980.0, 48_000.0)? < 0.1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn butter_bandstop(
        order: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Bandstop { low_hz, high_hz },
            sample_rate_hz,
        )
    }

    /// Designs a first-order digital all-pass phase corrector as an SOS filter.
    ///
    /// # Arguments
    /// * `break_hz` – break frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The all-pass filter (unity magnitude at all frequencies).
    ///
    /// # Errors
    /// Returns an error for an invalid break frequency or sample rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let ap = SosFilter::allpass_1st(1_000.0, 48_000.0)?;
    /// for f in [10.0, 1_000.0, 10_000.0] {
    ///     assert!((ap.magnitude_hz(f, 48_000.0)? - 1.0).abs() < 1e-9);
    /// }
    /// assert!(SosFilter::allpass_1st(-1.0, 48_000.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn allpass_1st(break_hz: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let zpk = design_digital_allpass_1st_zpk(break_hz, sample_rate_hz)?;
        Self::from_digital_zpk(&zpk)
    }

    /// Designs a second-order digital all-pass phase corrector as an SOS filter.
    ///
    /// # Arguments
    /// * `center_hz` – centre frequency in Hz.
    /// * `q` – quality factor.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The all-pass filter (unity magnitude at all frequencies).
    ///
    /// # Errors
    /// Returns an error for an invalid centre frequency, quality factor or sample rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let ap = SosFilter::allpass_2nd(1_000.0, 0.7, 48_000.0)?;
    /// for f in [10.0, 1_000.0, 10_000.0] {
    ///     assert!((ap.magnitude_hz(f, 48_000.0)? - 1.0).abs() < 1e-9);
    /// }
    /// assert!(ap.is_stable());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn allpass_2nd(center_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let zpk = design_digital_allpass_2nd_zpk(center_hz, q, sample_rate_hz)?;
        Self::from_digital_zpk(&zpk)
    }

    /// Designs a digital IIR comb filter (`Notch` or `Peak`) as a stable SOS cascade.
    ///
    /// # Arguments
    /// * `f0_hz` – comb spacing in Hz; `sample_rate_hz / f0_hz` must be an integer ≥ 2.
    /// * `q` – quality factor (> 1); the −3 dB bandwidth of each tooth is `f0_hz / q`.
    /// * `kind` – [`CombKind::Notch`] or [`CombKind::Peak`].
    /// * `pass_zero` – if `true`, the teeth are centred at `(k + 0.5) * f0_hz` instead of `k * f0_hz`.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The comb filter as an SOS cascade.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate, frequency, quality factor or a
    /// delay order `sample_rate_hz / f0_hz` that is not an integer or exceeds the maximum (2048).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{CombKind, SosFilter};
    ///
    /// let comb = SosFilter::comb(50.0, 20.0, CombKind::Notch, true, 200.0)?;
    /// // pass_zero = true: pass at 0 and 50 Hz, notch at 25 Hz.
    /// assert!((comb.magnitude_hz(0.0, 200.0)? - 1.0).abs() < 1e-9);
    /// assert!(comb.magnitude_hz(25.0, 200.0)? < 1e-9);
    /// assert!(SosFilter::comb(70.0, 20.0, CombKind::Notch, false, 200.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn comb(
        f0_hz: f64,
        q: f64,
        kind: CombKind,
        pass_zero: bool,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        iircomb(f0_hz, q, kind, pass_zero, sample_rate_hz)
    }

    /// Designs a digital notch comb filter with zeros at `k * f0_hz` (`pass_zero = false`).
    ///
    /// # Arguments
    /// * `f0_hz` – comb spacing in Hz; `sample_rate_hz / f0_hz` must be an integer ≥ 2.
    /// * `q` – quality factor (> 1).
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The comb filter as an SOS cascade.
    ///
    /// # Errors
    /// Returns an error for invalid parameters (see [`SosFilter::comb`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let comb = SosFilter::comb_notch(50.0, 20.0, 200.0)?;
    /// assert!(comb.magnitude_hz(50.0, 200.0)? < 1e-9);
    /// assert!((comb.magnitude_hz(25.0, 200.0)? - 1.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn comb_notch(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        iircomb(f0_hz, q, CombKind::Notch, false, sample_rate_hz)
    }

    /// Designs a digital peak comb filter with maxima at `k * f0_hz` (`pass_zero = false`).
    ///
    /// # Arguments
    /// * `f0_hz` – comb spacing in Hz; `sample_rate_hz / f0_hz` must be an integer ≥ 2.
    /// * `q` – quality factor (> 1).
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The comb filter as an SOS cascade.
    ///
    /// # Errors
    /// Returns an error for invalid parameters (see [`SosFilter::comb`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let comb = SosFilter::comb_peak(50.0, 20.0, 200.0)?;
    /// assert!((comb.magnitude_hz(50.0, 200.0)? - 1.0).abs() < 1e-9);
    /// assert!(comb.magnitude_hz(25.0, 200.0)? < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn comb_peak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        iircomb(f0_hz, q, CombKind::Peak, false, sample_rate_hz)
    }

    /// Factorises a digital [`DigitalTf`] into a stable SOS cascade (`tf2sos`).
    ///
    /// # Arguments
    /// * `tf` – numerator/denominator polynomial representation.
    ///
    /// # Returns
    /// The equivalent SOS cascade.
    ///
    /// # Errors
    /// Returns an error if the root finding or factorisation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{DigitalTf, SosFilter};
    ///
    /// let tf = DigitalTf::new(vec![0.2, 0.1, 0.05], vec![1.0, -0.5, 0.1])?;
    /// let sos = SosFilter::from_tf(&tf)?;
    /// let fs = 8_000.0;
    /// let diff = sos.freq_response_hz(500.0, fs)? - tf.freq_response_hz(500.0, fs)?;
    /// assert!(diff.norm() < 1e-10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_tf(tf: &DigitalTf) -> FilterResult<Self> {
        tf.to_sos()
    }

    /// Multiplies all sections out into a single [`DigitalTf`] (`sos2tf`).
    ///
    /// # Returns
    /// The overall transfer function as numerator/denominator polynomials.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// let tf = sos.to_tf();
    /// let fs = 48_000.0;
    /// let diff = sos.freq_response_hz(300.0, fs)? - tf.freq_response_hz(300.0, fs)?;
    /// assert!(diff.norm() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_tf(&self) -> DigitalTf {
        sos2tf(self)
    }

    /// Extracts zeros, poles and the overall gain exactly, section by section (`sos2zpk`).
    ///
    /// # Returns
    /// The zero-pole-gain representation of the cascade.
    ///
    /// # Errors
    /// Returns an error if a section cannot be converted.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// let zpk = sos.to_zpk()?;
    /// assert_eq!(zpk.poles().len(), 4);
    /// assert!(zpk.is_stable());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_zpk(&self) -> FilterResult<DigitalZpk> {
        sos2zpk(self)
    }

    /// Returns a read-only view of all cascaded biquad sections.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// assert_eq!(sos.sections().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn sections(&self) -> &[Biquad] {
        &self.sections
    }

    /// Returns `true` if every biquad section satisfies the stability criterion.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{Biquad, SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// assert!(sos.is_stable());
    /// let bad = SosFilter::from_sections(vec![Biquad::new([1.0, 0.0, 0.0], [1.0, 0.0, -1.5])?])?;
    /// assert!(!bad.is_stable());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn is_stable(&self) -> bool {
        self.sections.iter().all(Biquad::is_stable)
    }

    /// Computes the cumulatively scaled steady-state initial conditions of all sections
    /// for a constant input $x \equiv 1.0$ (analogous to `scipy.signal.sosfilt_zi`).
    ///
    /// # Returns
    /// One `[z1, z2]` state pair per section.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// let zi = sos.steady_state_zi();
    /// assert_eq!(zi.len(), sos.sections().len());
    ///
    /// // Starting in steady state, a constant input yields a constant output.
    /// let mut stream = sos.streaming();
    /// stream.set_steady_state(1.0);
    /// let y = stream.process_sample(1.0);
    /// assert!((y - 1.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn steady_state_zi(&self) -> Vec<[f64; 2]> {
        let mut zi = Vec::with_capacity(self.sections.len());
        self.write_steady_state_zi(&mut zi);
        zi
    }

    /// Writes the normalised steady-state initial conditions into `out`, reusing its allocation.
    pub(crate) fn write_steady_state_zi(&self, out: &mut Vec<[f64; 2]>) {
        out.clear();
        out.reserve(self.sections.len());
        let mut dc_scale = 1.0_f64;
        for sec in &self.sections {
            let s_zi = sec.steady_state_zi();
            out.push([s_zi[0] * dc_scale, s_zi[1] * dc_scale]);
            let g = sec.dc_gain();
            dc_scale = if g.is_finite() { dc_scale * g } else { 0.0 };
        }
    }

    /// Complex frequency response $H(e^{j\omega})$ at the normalised angular frequency $\omega$ ($\text{rad/sample}$).
    ///
    /// # Arguments
    /// * `omega` – normalised angular frequency in rad/sample.
    ///
    /// # Returns
    /// The product of all section responses.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// let h = sos.freq_response(0.0);
    /// assert!((h.re - 1.0).abs() < 1e-12 && h.im.abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        self.sections
            .iter()
            .fold(Complex64::new(1.0, 0.0), |acc, sec| {
                acc * sec.freq_response(omega)
            })
    }

    /// Complex frequency response $H(e^{j 2\pi f / f_s})$ at the frequency `freq_hz` in $\text{Hz}$.
    ///
    /// # Arguments
    /// * `freq_hz` – frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The complex response.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate or a frequency outside `[0, fs/2]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// let h = sos.freq_response_hz(1_000.0, fs)?;
    /// assert!((h.norm() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    /// assert!(sos.freq_response_hz(1_000.0, -1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freq_response_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<Complex64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.freq_response(omega))
    }

    /// Linear magnitude response $|H(f)|$ at `freq_hz` in $\text{Hz}$.
    ///
    /// # Arguments
    /// * `freq_hz` – frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The magnitude as a linear factor.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate or frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert!((sos.magnitude_hz(0.0, fs)? - 1.0).abs() < 1e-12);
    /// assert!(sos.magnitude_hz(20_000.0, fs)? < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Linear magnitude response $|H(f)|$ at `freq_hz` in $\text{Hz}$.
    ///
    /// # Deprecated
    /// Use [`Self::magnitude_hz`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// #[allow(deprecated)]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert_eq!(sos.magnitude_at(1_000.0, fs)?, sos.magnitude_hz(1_000.0, fs)?);
    /// # Ok(())
    /// # }
    /// ```
    #[deprecated(
        since = "0.4.0",
        note = "Please use the consistent `*_hz` methods instead"
    )]
    pub fn magnitude_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_hz(freq_hz, sample_rate_hz)
    }

    /// Logarithmic magnitude response $20\log_{10}|H(f)|$ in $\text{dB}$.
    ///
    /// # Arguments
    /// * `freq_hz` – frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The magnitude in dB.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate or frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert!((sos.magnitude_db_hz(1_000.0, fs)? + 3.0103).abs() < 1e-3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Logarithmic magnitude response $20\log_{10}|H(f)|$ in $\text{dB}$.
    ///
    /// # Deprecated
    /// Use [`Self::magnitude_db_hz`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// #[allow(deprecated)]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert_eq!(sos.magnitude_db_at(1_000.0, fs)?, sos.magnitude_db_hz(1_000.0, fs)?);
    /// # Ok(())
    /// # }
    /// ```
    #[deprecated(
        since = "0.4.0",
        note = "Please use the consistent `*_hz` methods instead"
    )]
    pub fn magnitude_db_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_db_hz(freq_hz, sample_rate_hz)
    }

    /// Phase response $\arg H(f)$ in radians.
    ///
    /// # Arguments
    /// * `freq_hz` – frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The phase in radians, in `(-π, π]`.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate or frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert!(sos.phase_rad_hz(0.0, fs)?.abs() < 1e-12);
    /// assert!(sos.phase_rad_hz(1_000.0, fs)? < 0.0); // low-pass lag
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phase response $\arg H(f)$ in radians.
    ///
    /// # Deprecated
    /// Use [`Self::phase_rad_hz`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// #[allow(deprecated)]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert_eq!(sos.phase_rad_at(1_000.0, fs)?, sos.phase_rad_hz(1_000.0, fs)?);
    /// # Ok(())
    /// # }
    /// ```
    #[deprecated(
        since = "0.4.0",
        note = "Please use the consistent `*_hz` methods instead"
    )]
    pub fn phase_rad_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_rad_hz(freq_hz, sample_rate_hz)
    }

    /// Phase response $\arg H(f)$ in degrees.
    ///
    /// # Arguments
    /// * `freq_hz` – frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The phase in degrees, in `(-180, 180]`.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate or frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// let rad = sos.phase_rad_hz(1_000.0, fs)?;
    /// assert!((sos.phase_deg_hz(1_000.0, fs)? - rad.to_degrees()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.phase_rad_hz(freq_hz, sample_rate_hz)?.to_degrees())
    }

    /// Phase response $\arg H(f)$ in degrees.
    ///
    /// # Deprecated
    /// Use [`Self::phase_deg_hz`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// #[allow(deprecated)]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// assert_eq!(sos.phase_deg_at(1_000.0, fs)?, sos.phase_deg_hz(1_000.0, fs)?);
    /// # Ok(())
    /// # }
    /// ```
    #[deprecated(
        since = "0.4.0",
        note = "Please use the consistent `*_hz` methods instead"
    )]
    pub fn phase_deg_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_deg_hz(freq_hz, sample_rate_hz)
    }

    /// Analytic group delay $\tau_g(\omega)$ in samples (sum over all sections).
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
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// // A causal low-pass has positive group delay in its passband.
    /// assert!(sos.group_delay_samples(0.01) > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        self.sections
            .iter()
            .map(|sec| sec.group_delay_samples(omega))
            .sum()
    }

    /// Analytic group delay $\tau_g(f)$ in seconds at frequency `freq_hz` in $\text{Hz}$.
    ///
    /// # Arguments
    /// * `freq_hz` – frequency in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// The group delay in seconds.
    ///
    /// # Errors
    /// Returns an error for an invalid sample rate or frequency.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// let omega = 2.0 * std::f64::consts::PI * 100.0 / fs;
    /// let tau = sos.group_delay_seconds(100.0, fs)?;
    /// assert!((tau - sos.group_delay_samples(omega) / fs).abs() < 1e-15);
    /// assert!(tau > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn group_delay_seconds(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
    }

    /// Batch evaluation of $H(e^{j\omega})$ for normalised angular frequencies ($\text{rad/sample}$).
    ///
    /// # Arguments
    /// * `omegas` – normalised angular frequencies in rad/sample.
    ///
    /// # Returns
    /// One complex response value per entry of `omegas`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let h = sos.freqz(&[0.0, 0.5, 1.0]);
    /// assert_eq!(h.len(), 3);
    /// assert_eq!(h[1], sos.freq_response(0.5));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Batch evaluation of $H(e^{j 2\pi f / f_s})$ for frequencies in $\text{Hz}$.
    ///
    /// # Arguments
    /// * `freqs_hz` – frequencies in Hz.
    /// * `sample_rate_hz` – sample rate in Hz.
    ///
    /// # Returns
    /// One complex response value per entry of `freqs_hz`.
    ///
    /// # Errors
    /// Returns an error if the sample rate or any frequency is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let fs = 48_000.0;
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, fs)?;
    /// let h = sos.freqz_hz(&[0.0, 1_000.0, 5_000.0], fs)?;
    /// assert_eq!(h.len(), 3);
    /// assert_eq!(h[1], sos.freq_response_hz(1_000.0, fs)?);
    /// assert!(sos.freqz_hz(&[0.0, 1.0e9], fs).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn freqz_hz(&self, freqs_hz: &[f64], sample_rate_hz: f64) -> FilterResult<Vec<Complex64>> {
        freqs_hz
            .iter()
            .map(|&f| self.freq_response_hz(f, sample_rate_hz))
            .collect()
    }

    /// Discrete impulse response $h[0..num\_samples]$ for the unit impulse $x = [1, 0, 0, \dots]$.
    ///
    /// # Arguments
    /// * `num_samples` – number of output samples.
    ///
    /// # Returns
    /// The first `num_samples` samples of the impulse response.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let h = sos.impulse_response(2_000);
    /// assert_eq!(h.len(), 2_000);
    /// // The sum of the impulse response approaches the DC gain.
    /// let sum: f64 = h.iter().sum();
    /// assert!((sum - 1.0).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn impulse_response(&self, num_samples: usize) -> Vec<f64> {
        let mut s = self.streaming();
        let mut out = Vec::with_capacity(num_samples);
        for n in 0..num_samples {
            out.push(s.process_sample(if n == 0 { 1.0 } else { 0.0 }));
        }
        out
    }

    /// Discrete step response $s[0..num\_samples]$ for the unit step $x \equiv 1$.
    ///
    /// # Arguments
    /// * `num_samples` – number of output samples.
    ///
    /// # Returns
    /// The first `num_samples` samples of the step response.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let s = sos.step_response(2_000);
    /// assert_eq!(s.len(), 2_000);
    /// assert!((s[1_999] - 1.0).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn step_response(&self, num_samples: usize) -> Vec<f64> {
        let mut s = self.streaming();
        let mut out = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            out.push(s.process_sample(1.0));
        }
        out
    }

    /// Converts this filter into a stateful streaming instance (all states zero).
    ///
    /// # Returns
    /// A [`StreamingSos`] taking ownership of the filter.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let expected = sos.impulse_response(4);
    /// let mut stream = sos.into_streaming();
    /// let got: Vec<f64> = [1.0, 0.0, 0.0, 0.0].iter().map(|&x| stream.process_sample(x)).collect();
    /// assert_eq!(got, expected);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn into_streaming(self) -> StreamingSos {
        let states = vec![[0.0; 2]; self.sections.len()];
        StreamingSos {
            filter: self,
            states,
        }
    }

    /// Creates a new stateful streaming instance from a clone of this filter.
    ///
    /// # Returns
    /// A fresh [`StreamingSos`] with zero state; the original filter is left untouched.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let mut a = sos.streaming();
    /// let mut b = sos.streaming();
    /// assert_eq!(a.process_sample(1.0), b.process_sample(1.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn streaming(&self) -> StreamingSos {
        self.clone().into_streaming()
    }
}

/// Stateful streaming execution of an [`SosFilter`] in
/// *Direct Form II Transposed* (numerically robust, two delay registers per biquad).
///
/// # Examples
///
/// ```
/// use filter_design::SosFilter;
///
/// let mut stream = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
/// let y = stream.process_sample(1.0);
/// assert!(y > 0.0 && y < 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct StreamingSos {
    filter: SosFilter,
    states: Vec<[f64; 2]>,
}

impl StreamingSos {
    /// Resets all internal filter states to `0.0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let first = st.process_sample(1.0);
    /// st.process_sample(0.5);
    /// st.reset();
    /// assert_eq!(st.process_sample(1.0), first);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reset(&mut self) {
        self.states.fill([0.0, 0.0]);
    }

    /// Initialises the internal filter states to the steady state
    /// for a constant input value `x0`.
    ///
    /// # Arguments
    /// * `x0` – constant input level assumed to have been applied indefinitely.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// st.set_steady_state(2.0);
    /// let y = st.process_sample(2.0);
    /// assert!((y - 2.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_steady_state(&mut self, x0: f64) {
        let mut dc_scale = x0;
        for (sec, state) in self.filter.sections.iter().zip(self.states.iter_mut()) {
            let s_zi = sec.steady_state_zi();
            *state = [s_zi[0] * dc_scale, s_zi[1] * dc_scale];
            let g = sec.dc_gain();
            dc_scale = if g.is_finite() { dc_scale * g } else { 0.0 };
        }
    }

    /// Processes a single sample and returns the filtered sample.
    ///
    /// # Arguments
    /// * `x` – input sample.
    ///
    /// # Returns
    /// The filtered output sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let first_b0 = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.sections()[0].b()[0];
    /// assert!((st.process_sample(1.0) - first_b0).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_sample(&mut self, mut x: f64) -> f64 {
        for (sec, state) in self.filter.sections.iter().zip(self.states.iter_mut()) {
            let (b, a) = sec.coeffs();
            let y = b[0] * x + state[0];
            let mut s0 = b[1] * x - a[1] * y + state[1];
            let mut s1 = b[2] * x - a[2] * y;
            // Flush subnormal states to zero to avoid microcode stalls during silence.
            if s0.abs() < 1e-300 {
                s0 = 0.0;
            }
            if s1.abs() < 1e-300 {
                s1 = 0.0;
            }
            state[0] = s0;
            state[1] = s1;
            x = y;
        }
        x
    }

    /// Filters a slice *in place* without allocating additional memory.
    ///
    /// # Arguments
    /// * `samples` – samples to filter; overwritten with the output.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let mut buf = [1.0; 4];
    /// st.process_chunk_in_place(&mut buf);
    /// let expected = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.step_response(4);
    /// assert_eq!(buf.to_vec(), expected);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_chunk_in_place(&mut self, samples: &mut [f64]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
    }

    /// Filters `input` into `out` without allocating additional memory.
    ///
    /// # Arguments
    /// * `input` – input samples.
    /// * `out` – output buffer; must have the same length as `input`.
    ///
    /// # Errors
    /// Returns [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let input = [1.0; 4];
    /// let mut out = [0.0; 4];
    /// st.process_into(&input, &mut out)?;
    /// assert_eq!(out.to_vec(), SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.step_response(4));
    /// let mut short = [0.0; 3];
    /// assert!(st.process_into(&input, &mut short).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (&x, y) in input.iter().zip(out.iter_mut()) {
            *y = self.process_sample(x);
        }
        Ok(())
    }

    /// Initialises the internal `f64` filter states to the stationary `f32` DC level `x0`.
    ///
    /// # Arguments
    /// * `x0` – constant input level.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// st.set_steady_state_f32(1.0);
    /// assert!((st.process_sample_f32(1.0) - 1.0).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn set_steady_state_f32(&mut self, x0: f32) {
        self.set_steady_state(f64::from(x0));
    }

    /// Processes a single `f32` sample using internal `f64` state arithmetic.
    ///
    /// # Arguments
    /// * `x` – input sample.
    ///
    /// # Returns
    /// The filtered output sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let mut st64 = st.clone();
    /// let y32 = st.process_sample_f32(1.0);
    /// let y64 = st64.process_sample(1.0);
    /// assert!((f64::from(y32) - y64).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_sample_f32(&mut self, x: f32) -> f32 {
        let y = self.process_sample(f64::from(x)) as f32;
        if y.abs() < f32::MIN_POSITIVE { 0.0 } else { y }
    }

    /// Filters an `f32` slice *in place* (internal `f64` states, allocation-free).
    ///
    /// # Arguments
    /// * `samples` – samples to filter; overwritten with the output.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let mut buf = [1.0_f32; 4];
    /// st.process_chunk_f32(&mut buf);
    /// assert!(buf[3] > buf[0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_chunk_f32(&mut self, samples: &mut [f32]) {
        for s in samples {
            *s = self.process_sample_f32(*s);
        }
    }

    /// Filters an `f32` slice *in place* (alias for [`Self::process_chunk_f32`]).
    ///
    /// # Arguments
    /// * `samples` – samples to filter; overwritten with the output.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let mut a = [1.0_f32; 4];
    /// let mut b = a;
    /// st.clone().process_chunk_f32(&mut a);
    /// st.process_chunk_in_place_f32(&mut b);
    /// assert_eq!(a, b);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn process_chunk_in_place_f32(&mut self, samples: &mut [f32]) {
        self.process_chunk_f32(samples);
    }

    /// Filters `input` (`f32`) into `out` (`f32`) without allocation, using internal `f64` states.
    ///
    /// # Arguments
    /// * `input` – input samples.
    /// * `out` – output buffer; must have the same length as `input`.
    ///
    /// # Errors
    /// Returns [`FilterError::BufferLengthMismatch`] if `input.len() != out.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{SosFilter};
    ///
    /// let mut st = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?.into_streaming();
    /// let input = [1.0_f32; 4];
    /// let mut out = [0.0_f32; 4];
    /// st.process_into_f32(&input, &mut out)?;
    /// assert!(out[3] > out[0]);
    /// let mut short = [0.0_f32; 2];
    /// assert!(st.process_into_f32(&input, &mut short).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into_f32(&mut self, input: &[f32], out: &mut [f32]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (&x, y) in input.iter().zip(out.iter_mut()) {
            *y = self.process_sample_f32(x);
        }
        Ok(())
    }
}

/// Validates comb-filter parameters and returns `(n, b0, b_n, a_n)`.
fn comb_params(
    f0_hz: f64,
    q: f64,
    kind: CombKind,
    pass_zero: bool,
    sample_rate_hz: f64,
) -> FilterResult<(usize, f64, f64, f64)> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    if !f0_hz.is_finite() || f0_hz <= 0.0 || f0_hz >= sample_rate_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: f0_hz,
            nyquist_hz: sample_rate_hz,
        });
    }
    let n_float = sample_rate_hz / f0_hz;
    let n_round = n_float.round();
    if n_round < 2.0 || (n_float - n_round).abs() > 1e-6 * n_round {
        return Err(FilterError::InvalidParameter {
            name: "f0_hz",
            value: f0_hz,
            reason: "sample_rate_hz / f0_hz muss ganzzahlig >= 2 sein",
        });
    }
    let n = n_round as usize;
    if n > MAX_COMB_ORDER {
        return Err(FilterError::OrderTooHigh {
            order: n,
            max: MAX_COMB_ORDER,
        });
    }
    if !q.is_finite() || q <= 1.0 {
        return Err(FilterError::InvalidQualityFactor(q));
    }
    let beta = (0.5 * PI / q).tan();
    let g = 1.0 / (1.0 + beta);
    let (b0, b_n) = match kind {
        CombKind::Notch => (g, if pass_zero { g } else { -g }),
        CombKind::Peak => (1.0 - g, if pass_zero { -(1.0 - g) } else { 1.0 - g }),
    };
    let a_n = if pass_zero {
        2.0 * g - 1.0
    } else {
        -(2.0 * g - 1.0)
    };
    Ok((n, b0, b_n, a_n))
}

/// Creates a digital IIR comb filter in transfer-function form (`scipy.signal.iircomb`).
///
/// # Arguments
/// * `f0_hz` – comb spacing in Hz; `sample_rate_hz / f0_hz` must be an integer ≥ 2.
/// * `q` – quality factor (> 1).
/// * `kind` – [`CombKind::Notch`] or [`CombKind::Peak`].
/// * `pass_zero` – if `true`, the teeth are centred at `(k + 0.5) * f0_hz`.
/// * `sample_rate_hz` – sample rate in Hz.
///
/// # Returns
/// The comb filter as a [`DigitalTf`] with `N + 1` coefficients, `N = fs / f0`.
///
/// # Errors
/// Returns an error for an invalid sample rate, frequency, quality factor or an
/// order `N` that is not an integer or exceeds 2048.
///
/// # Examples
///
/// ```
/// use filter_design::{CombKind, iircomb_tf};
///
/// let tf = iircomb_tf(50.0, 20.0, CombKind::Notch, false, 200.0)?;
/// assert!(tf.freq_response_hz(50.0, 200.0)?.norm() < 1e-9);
/// assert!(iircomb_tf(50.0, 0.5, CombKind::Notch, false, 200.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn iircomb_tf(
    f0_hz: f64,
    q: f64,
    kind: CombKind,
    pass_zero: bool,
    sample_rate_hz: f64,
) -> FilterResult<DigitalTf> {
    let (n, b0, b_n, a_n) = comb_params(f0_hz, q, kind, pass_zero, sample_rate_hz)?;
    let mut b = vec![0.0_f64; n + 1];
    let mut a = vec![0.0_f64; n + 1];
    b[0] = b0;
    b[n] = b_n;
    a[0] = 1.0;
    a[n] = a_n;
    DigitalTf::new(b, a)
}

/// Generates the `n` roots of $z^n = \text{rhs}$ with exact conjugate symmetry.
fn nth_roots_symmetric(n: usize, radius: f64, positive_rhs: bool) -> Vec<Complex64> {
    if radius == 0.0 {
        return vec![Complex64::new(0.0, 0.0); n];
    }
    let mut out = Vec::with_capacity(n);
    if positive_rhs {
        out.push(Complex64::new(radius, 0.0));
        let half = (n - 1) / 2;
        for k in 1..=half {
            let angle = 2.0 * PI * (k as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            out.push(Complex64::new(radius * c, radius * s));
            out.push(Complex64::new(radius * c, -radius * s));
        }
        if n.is_multiple_of(2) {
            out.push(Complex64::new(-radius, 0.0));
        }
    } else {
        let half = n / 2;
        for k in 0..half {
            let angle = PI * ((2 * k + 1) as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            out.push(Complex64::new(radius * c, radius * s));
            out.push(Complex64::new(radius * c, -radius * s));
        }
        if !n.is_multiple_of(2) {
            out.push(Complex64::new(-radius, 0.0));
        }
    }
    out
}

/// Creates a digital IIR comb filter as a numerically stable [`SosFilter`] cascade
/// via analytic pole/zero factorisation (`scipy.signal.iircomb`).
///
/// # Arguments
/// * `f0_hz` – comb spacing in Hz; `sample_rate_hz / f0_hz` must be an integer ≥ 2.
/// * `q` – quality factor (> 1).
/// * `kind` – [`CombKind::Notch`] or [`CombKind::Peak`].
/// * `pass_zero` – if `true`, the teeth are centred at `(k + 0.5) * f0_hz`.
/// * `sample_rate_hz` – sample rate in Hz.
///
/// # Returns
/// The comb filter as a stable SOS cascade.
///
/// # Errors
/// Returns an error for an invalid sample rate, frequency, quality factor or an
/// order `N = fs / f0` that is not an integer or exceeds 2048.
///
/// # Examples
///
/// ```
/// use filter_design::{CombKind, iircomb};
///
/// let peak = iircomb(50.0, 20.0, CombKind::Peak, false, 200.0)?;
/// assert!(peak.is_stable());
/// assert!((peak.magnitude_hz(50.0, 200.0)? - 1.0).abs() < 1e-9);
/// assert!(peak.magnitude_hz(25.0, 200.0)? < 1e-9);
/// assert!(iircomb(70.0, 20.0, CombKind::Peak, false, 200.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn iircomb(
    f0_hz: f64,
    q: f64,
    kind: CombKind,
    pass_zero: bool,
    sample_rate_hz: f64,
) -> FilterResult<SosFilter> {
    let (n, b0, b_n, a_n) = comb_params(f0_hz, q, kind, pass_zero, sample_rate_hz)?;
    let zeros = nth_roots_symmetric(n, 1.0, -b_n / b0 > 0.0);
    let rho_n = -a_n;
    let poles = if rho_n == 0.0 {
        vec![Complex64::new(0.0, 0.0); n]
    } else {
        nth_roots_symmetric(n, rho_n.abs().powf(1.0 / (n as f64)), rho_n > 0.0)
    };
    let zpk = DigitalZpk::new(zeros, poles, b0)?;
    SosFilter::from_digital_zpk(&zpk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn iircomb_matches_tf_and_satisfies_notch_peak_invariants() {
        let fs = 200.0;
        let f0 = 50.0; // N = 4
        let q = 20.0;

        for pass_zero in [false, true] {
            let notch_sos = iircomb(f0, q, CombKind::Notch, pass_zero, fs).unwrap();
            let notch_tf = iircomb_tf(f0, q, CombKind::Notch, pass_zero, fs).unwrap();
            let peak_sos = iircomb(f0, q, CombKind::Peak, pass_zero, fs).unwrap();
            assert!(notch_sos.is_stable() && peak_sos.is_stable());

            for k in 0..=40 {
                let f = 100.0 * (k as f64) / 40.0;
                let h_sos = notch_sos.freq_response_hz(f, fs).unwrap();
                let h_tf = notch_tf.freq_response_hz(f, fs).unwrap();
                let h_peak = peak_sos.freq_response_hz(f, fs).unwrap();
                assert!((h_sos - h_tf).norm() < 1e-11);
                assert!((h_sos + h_peak - Complex64::new(1.0, 0.0)).norm() < 1e-11);
            }

            if !pass_zero {
                // Notches at k * 50 Hz (0, 50, 100), maxima at 25, 75.
                assert!(notch_sos.magnitude_hz(0.0, fs).unwrap() < 1e-12);
                assert!(notch_sos.magnitude_hz(50.0, fs).unwrap() < 1e-12);
                assert_abs_diff_eq!(notch_sos.magnitude_hz(25.0, fs).unwrap(), 1.0, epsilon = 1e-12);
                assert_abs_diff_eq!(peak_sos.magnitude_hz(50.0, fs).unwrap(), 1.0, epsilon = 1e-12);
            } else {
                // Pass at k * 50 Hz (0, 50, 100), notches at 25, 75.
                assert_abs_diff_eq!(notch_sos.magnitude_hz(0.0, fs).unwrap(), 1.0, epsilon = 1e-12);
                assert_abs_diff_eq!(notch_sos.magnitude_hz(50.0, fs).unwrap(), 1.0, epsilon = 1e-12);
                assert!(notch_sos.magnitude_hz(25.0, fs).unwrap() < 1e-12);
                assert_abs_diff_eq!(peak_sos.magnitude_hz(25.0, fs).unwrap(), 1.0, epsilon = 1e-12);
            }
        }

        // Convenience constructors & validation.
        assert_eq!(
            SosFilter::comb_notch(f0, q, fs).unwrap(),
            iircomb(f0, q, CombKind::Notch, false, fs).unwrap()
        );
        assert_eq!(
            SosFilter::comb_peak(f0, q, fs).unwrap(),
            iircomb(f0, q, CombKind::Peak, false, fs).unwrap()
        );
        assert!(iircomb(37.0, q, CombKind::Notch, false, fs).is_err());
        assert!(iircomb(f0, 0.5, CombKind::Notch, false, fs).is_err());
    }

    #[test]
    fn sos_impulse_step_and_freqz_are_consistent() {
        let fs = 48_000.0;
        let sos = SosFilter::butter_lowpass(4, 2_000.0, fs).unwrap();
        let omegas = [0.0, 0.1, 0.5, 1.5, PI];
        let batch = sos.freqz(&omegas);
        for (w, h) in omegas.iter().zip(batch) {
            assert!((h - sos.freq_response(*w)).norm() < 1e-15);
        }

        let imp = sos.impulse_response(128);
        let step = sos.step_response(128);
        let mut cum = 0.0;
        for (&h, &s) in imp.iter().zip(&step) {
            cum += h;
            assert_abs_diff_eq!(s, cum, epsilon = 1e-14);
        }
        assert_abs_diff_eq!(*step.last().unwrap(), 1.0, epsilon = 1e-3);
    }

    #[test]
    fn streaming_sos_f32_matches_f64_and_stays_stable_at_low_cutoff() {
        let fs = 96_000.0;
        let bq = Biquad::peaking(20.0, 10.0, 6.0, fs).unwrap();
        let sos = SosFilter::from_sections(vec![bq]).unwrap();
        let mut s64 = sos.streaming();
        let mut s32 = sos.streaming();

        let input64: Vec<f64> = (0..10_000)
            .map(|n| (core::f64::consts::TAU * 20.0 * (n as f64) / fs).sin() * 0.5)
            .collect();
        let input32: Vec<f32> = input64.iter().map(|&v| v as f32).collect();
        let mut out64 = vec![0.0_f64; input64.len()];
        let mut out32 = vec![0.0_f32; input32.len()];

        s64.process_into(&input64, &mut out64).unwrap();
        s32.process_into_f32(&input32, &mut out32).unwrap();
        for (&a, &b) in out64.iter().zip(&out32) {
            assert!(b.is_finite());
            assert!((f64::from(b) - a).abs() < 1e-4, "f32/f64 diff: {}", (f64::from(b) - a).abs());
        }

        // In-place chunk & steady-state f32.
        let mut dc32 = [1.5_f32; 32];
        let mut dc_stream = sos.streaming();
        dc_stream.set_steady_state_f32(1.5);
        dc_stream.process_chunk_in_place_f32(&mut dc32);
        for &v in &dc32 {
            assert_abs_diff_eq!(v, 1.5_f32, epsilon = 1e-5);
        }
        assert!(dc_stream.process_into_f32(&[1.0; 2], &mut [0.0; 1]).is_err());
    }
}
