//! Automatic filter order estimation (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`)
//! for analogue and digital (pre-warped) frequency specifications.

use core::f64::consts::{LN_10, PI, TAU};

use crate::error::{FilterError, FilterResult};
use crate::math::elliptic_fn::{ellipk, ellipk_comp};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::{
    BesselNorm, FilterFamily, MAX_BESSEL_ORDER, MAX_ELLIPTIC_ORDER, MAX_PROTOTYPE_ORDER, besselap,
};
use crate::transform::{FilterBand, design_analog_zpk};
use crate::zpk::AnalogZpk;

/// Corner frequencies of a passband/stopband tolerance mask in $\text{Hz}$.
///
/// # Examples
///
/// ```
/// use filter_design::BandEdgesSpec;
///
/// let edges = BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 };
/// match edges {
///     BandEdgesSpec::Lowpass { pass_hz, stop_hz } => assert!(pass_hz < stop_hz),
///     _ => unreachable!(),
/// }
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BandEdgesSpec {
    /// Lowpass: `0 < pass_hz < stop_hz`.
    Lowpass {
        /// Passband corner frequency in $\text{Hz}$.
        pass_hz: f64,
        /// Stopband corner frequency in $\text{Hz}$.
        stop_hz: f64,
    },
    /// Highpass: `0 < stop_hz < pass_hz`.
    Highpass {
        /// Stopband corner frequency in $\text{Hz}$.
        stop_hz: f64,
        /// Passband corner frequency in $\text{Hz}$.
        pass_hz: f64,
    },
    /// Bandpass: `0 < stop_low_hz < pass_low_hz < pass_high_hz < stop_high_hz`.
    Bandpass {
        /// Lower passband corner frequency in $\text{Hz}$.
        pass_low_hz: f64,
        /// Upper passband corner frequency in $\text{Hz}$.
        pass_high_hz: f64,
        /// Lower stopband corner frequency in $\text{Hz}$.
        stop_low_hz: f64,
        /// Upper stopband corner frequency in $\text{Hz}$.
        stop_high_hz: f64,
    },
    /// Bandstop: `0 < pass_low_hz < stop_low_hz < stop_high_hz < pass_high_hz`.
    Bandstop {
        /// Lower passband corner frequency in $\text{Hz}$.
        pass_low_hz: f64,
        /// Upper passband corner frequency in $\text{Hz}$.
        pass_high_hz: f64,
        /// Lower stopband corner frequency in $\text{Hz}$.
        stop_low_hz: f64,
        /// Upper stopband corner frequency in $\text{Hz}$.
        stop_high_hz: f64,
    },
}

/// Complete specification of a filter tolerance mask.
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
///
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: Some(48_000.0),
/// };
/// assert!(spec.gstop_db > spec.gpass_db);
/// assert_eq!(spec.sample_rate_hz, Some(48_000.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FilterMaskSpec {
    /// Corner frequencies of the passband and stopband in $\text{Hz}$.
    pub edges: BandEdgesSpec,
    /// Maximum permitted attenuation in the passband in $\text{dB}$ ($> 0$).
    pub gpass_db: f64,
    /// Minimum required attenuation in the stopband in $\text{dB}$ ($> g_{\text{pass}}$).
    pub gstop_db: f64,
    /// Optional sample rate $f_s$ in $\text{Hz}$ (`Some(fs)` for digital pre-warping,
    /// `None` for a purely analogue design).
    pub sample_rate_hz: Option<f64>,
}

/// Filter families with a closed-form analytical order estimate.
///
/// # Examples
///
/// ```
/// use filter_design::OrderFamily;
///
/// let family = OrderFamily::Elliptic;
/// assert_eq!(family, OrderFamily::Elliptic);
/// assert_ne!(family, OrderFamily::Butterworth);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OrderFamily {
    /// Butterworth (`buttord`).
    Butterworth,
    /// Chebyshev type I (`cheb1ord`).
    Chebyshev1,
    /// Chebyshev type II (`cheb2ord`).
    Chebyshev2,
    /// Elliptic / Cauer (`ellipord`).
    Elliptic,
    /// Bessel-Thomson (`besselord`, search over `1..=MAX_BESSEL_ORDER`).
    Bessel,
}

/// Result of the automatic order estimation.
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterBand, FilterMaskSpec, OrderFamily, estimate_filter_order};
///
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// let est = estimate_filter_order(OrderFamily::Butterworth, &spec)?;
/// assert_eq!(est.order, 8);
/// assert!(matches!(est.band, FilterBand::Lowpass { .. }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrderEstimate {
    /// Minimum prototype order $N \ge 1$ that satisfies the tolerance mask.
    ///
    /// Note: for bandpass and bandstop the actual overall order is $2N$.
    pub order: usize,
    /// Fully parametrised [`FilterFamily`] (including `ripple_db` / `stopband_atten_db`).
    pub family: FilterFamily,
    /// Computed natural corner frequency(ies) in $\text{Hz}$ for the prototype transformation.
    pub band: FilterBand,
}

/// Computes the minimum prototype order and the natural corner frequencies for any
/// [`OrderFamily`] and [`FilterMaskSpec`].
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// use filter_design::{OrderFamily, estimate_filter_order};
///
/// let butter = estimate_filter_order(OrderFamily::Butterworth, &spec)?;
/// let ellip = estimate_filter_order(OrderFamily::Elliptic, &spec)?;
/// assert!(butter.order >= 1);
/// // Elliptic filters need the lowest order for the same mask.
/// assert!(ellip.order < butter.order);
/// // The same mask with a sampling rate is a digital (pre-warped) design.
/// let digital = FilterMaskSpec { sample_rate_hz: Some(48_000.0), ..spec };
/// assert!(estimate_filter_order(OrderFamily::Butterworth, &digital)?.order >= 1);
/// // gstop must exceed gpass.
/// let bad = FilterMaskSpec { gstop_db: 0.5, ..spec };
/// assert!(estimate_filter_order(OrderFamily::Butterworth, &bad).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn estimate_filter_order(
    order_family: OrderFamily,
    spec: &FilterMaskSpec,
) -> FilterResult<OrderEstimate> {
    if !spec.gpass_db.is_finite()
        || !spec.gstop_db.is_finite()
        || spec.gpass_db <= 0.0
        || spec.gstop_db <= spec.gpass_db
    {
        return Err(FilterError::InvalidRippleSpec {
            gpass_db: spec.gpass_db,
            gstop_db: spec.gstop_db,
        });
    }

    let fs_opt = spec.sample_rate_hz;
    if let Some(fs) = fs_opt
        && (!fs.is_finite() || fs <= 0.0)
    {
        return Err(FilterError::InvalidSampleRate(fs));
    }

    let to_warped = |f: f64| -> FilterResult<f64> {
        match fs_opt {
            Some(fs) => {
                let nyquist = 0.5 * fs;
                if !f.is_finite() || f <= 0.0 || f >= nyquist {
                    return Err(FilterError::InvalidCutoff {
                        cutoff_hz: f,
                        nyquist_hz: nyquist,
                    });
                }
                Ok((PI * f / fs).tan())
            }
            None => {
                if !f.is_finite() || f <= 0.0 {
                    return Err(FilterError::InvalidAnalogFrequency(f));
                }
                Ok(TAU * f)
            }
        }
    };

    let from_warped = |w: f64| -> f64 {
        match fs_opt {
            Some(fs) => {
                let f = (w.atan() * fs) / PI;
                f.min(0.5 * fs * (1.0 - 2.0 * f64::EPSILON))
            }
            None => w / TAU,
        }
    };

    let eps_p = (0.1 * spec.gpass_db * LN_10).exp_m1().sqrt();
    let eps_s = (0.1 * spec.gstop_db * LN_10).exp_m1().sqrt();

    let (nat, warped_edges) = match spec.edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            let wp = to_warped(pass_hz)?;
            let ws = to_warped(stop_hz)?;
            if pass_hz >= stop_hz {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_hz,
                    high_hz: stop_hz,
                });
            }
            (ws / wp, WarpedEdges::Lowpass { wp })
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            let ws = to_warped(stop_hz)?;
            let wp = to_warped(pass_hz)?;
            if stop_hz >= pass_hz {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_hz,
                    high_hz: pass_hz,
                });
            }
            (wp / ws, WarpedEdges::Highpass { wp })
        }
        BandEdgesSpec::Bandpass {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            let ws1 = to_warped(stop_low_hz)?;
            let wp1 = to_warped(pass_low_hz)?;
            let wp2 = to_warped(pass_high_hz)?;
            let ws2 = to_warped(stop_high_hz)?;
            if !(stop_low_hz < pass_low_hz
                && pass_low_hz < pass_high_hz
                && pass_high_hz < stop_high_hz)
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_low_hz,
                    high_hz: stop_high_hz,
                });
            }
            let w0_sq = wp1 * wp2;
            let bp = wp2 - wp1;
            let nat1 = (w0_sq - ws1 * ws1) / (ws1 * bp);
            let nat2 = (ws2 * ws2 - w0_sq) / (ws2 * bp);
            (nat1.min(nat2), WarpedEdges::Bandpass { wp1, wp2 })
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            let mut wp1 = to_warped(pass_low_hz)?;
            let ws1 = to_warped(stop_low_hz)?;
            let ws2 = to_warped(stop_high_hz)?;
            let mut wp2 = to_warped(pass_high_hz)?;
            if !(pass_low_hz < stop_low_hz
                && stop_low_hz < stop_high_hz
                && stop_high_hz < pass_high_hz)
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_low_hz,
                    high_hz: pass_high_hz,
                });
            }
            // Optimality condition (as in scipy.signal.*ord): pull the looser outer passband
            // edge inwards so the stopband is geometrically centred about w0 = sqrt(ws1 * ws2).
            let w0_sq = ws1 * ws2;
            if wp1 * wp2 > w0_sq {
                wp2 = w0_sq / wp1;
            } else if wp1 * wp2 < w0_sq {
                wp1 = w0_sq / wp2;
            }
            let nat = (wp2 - wp1) / (ws2 - ws1);
            (
                nat,
                WarpedEdges::Bandstop {
                    w0_sq,
                    bw_pass: wp2 - wp1,
                },
            )
        }
    };

    let max_order = match order_family {
        OrderFamily::Elliptic => MAX_ELLIPTIC_ORDER,
        OrderFamily::Bessel => MAX_BESSEL_ORDER,
        OrderFamily::Butterworth | OrderFamily::Chebyshev1 | OrderFamily::Chebyshev2 => {
            MAX_PROTOTYPE_ORDER
        }
    };

    if !nat.is_finite() || nat <= 1.0 {
        return Err(FilterError::OrderTooHigh {
            order: usize::MAX,
            max: max_order,
        });
    }

    let (order, family, gamma) = if order_family == OrderFamily::Bessel {
        let (ord, gam) = estimate_bessel_order_and_gamma(nat, spec.gpass_db, spec.gstop_db)?;
        (
            ord,
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            gam,
        )
    } else {
        let order_f = match order_family {
            OrderFamily::Butterworth => (eps_s / eps_p).ln() / nat.ln(),
            OrderFamily::Chebyshev1 | OrderFamily::Chebyshev2 => {
                (eps_s / eps_p).acosh() / nat.acosh()
            }
            OrderFamily::Elliptic => {
                let k = 1.0 / nat;
                let k1 = eps_p / eps_s;
                if k >= 1.0 || k <= 0.0 || k1 <= 0.0 || k1 >= 1.0 {
                    return Err(FilterError::OrderTooHigh {
                        order: usize::MAX,
                        max: max_order,
                    });
                }
                (ellipk(k)? * ellipk_comp(k1)?) / (ellipk_comp(k)? * ellipk(k1)?)
            }
            OrderFamily::Bessel => unreachable!(),
        };

        if !order_f.is_finite() || order_f <= 0.0 {
            return Err(FilterError::OrderTooHigh {
                order: usize::MAX,
                max: max_order,
            });
        }
        let adjusted = (order_f - 1e-12).ceil().max(1.0);
        if adjusted > max_order as f64 {
            let reported = if adjusted >= usize::MAX as f64 {
                usize::MAX
            } else {
                adjusted as usize
            };
            return Err(FilterError::OrderTooHigh {
                order: reported,
                max: max_order,
            });
        }
        let order = adjusted as usize;

        let (family, gamma) = match order_family {
            OrderFamily::Butterworth => (FilterFamily::Butterworth, eps_p.powf(-1.0 / order as f64)),
            OrderFamily::Chebyshev1 => (
                FilterFamily::Chebyshev1 {
                    ripple_db: spec.gpass_db,
                },
                1.0,
            ),
            OrderFamily::Chebyshev2 => (
                FilterFamily::Chebyshev2 {
                    stopband_atten_db: spec.gstop_db,
                },
                ((eps_s / eps_p).acosh() / order as f64).cosh(),
            ),
            OrderFamily::Elliptic => (
                FilterFamily::Elliptic {
                    ripple_db: spec.gpass_db,
                    stopband_atten_db: spec.gstop_db,
                },
                1.0,
            ),
            OrderFamily::Bessel => unreachable!(),
        };
        (order, family, gamma)
    };

    let band = match warped_edges {
        WarpedEdges::Lowpass { wp } => FilterBand::Lowpass {
            cutoff_hz: from_warped(wp * gamma),
        },
        WarpedEdges::Highpass { wp } => FilterBand::Highpass {
            cutoff_hz: from_warped(wp / gamma),
        },
        WarpedEdges::Bandpass { wp1, wp2 } => {
            let w0_sq = wp1 * wp2;
            let half_bc = 0.5 * (wp2 - wp1) * gamma;
            let high_w = half_bc.hypot(w0_sq.sqrt()) + half_bc;
            let low_w = w0_sq / high_w;
            FilterBand::Bandpass {
                low_hz: from_warped(low_w),
                high_hz: from_warped(high_w),
            }
        }
        WarpedEdges::Bandstop { w0_sq, bw_pass } => {
            let half_bc = 0.5 * (bw_pass / gamma);
            let high_w = half_bc.hypot(w0_sq.sqrt()) + half_bc;
            let low_w = w0_sq / high_w;
            FilterBand::Bandstop {
                low_hz: from_warped(low_w),
                high_hz: from_warped(high_w),
            }
        }
    };

    Ok(OrderEstimate {
        order,
        family,
        band,
    })
}

/// Computes the minimum Butterworth order and the -3 dB corner frequency(ies).
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// use filter_design::buttord;
///
/// let est = buttord(&spec)?;
/// assert_eq!(est.order, 8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn buttord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Butterworth, spec)
}

/// Computes the minimum Chebyshev type I order and the passband corner frequency(ies).
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// use filter_design::{buttord, cheb1ord};
///
/// let est = cheb1ord(&spec)?;
/// assert!(est.order < buttord(&spec)?.order);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cheb1ord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Chebyshev1, spec)
}

/// Computes the minimum Chebyshev type II order and the stopband corner frequency(ies).
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// use filter_design::{buttord, cheb2ord};
///
/// let est = cheb2ord(&spec)?;
/// assert!(est.order < buttord(&spec)?.order);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cheb2ord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Chebyshev2, spec)
}

/// Finds the smallest Bessel-Thomson order in `1..=MAX_BESSEL_ORDER` whose `-3 dB`-normalised
/// prototype satisfies the tolerance mask `(nat, gpass_db, gstop_db)`, and returns `(order, 1 / omega_p)`.
fn estimate_bessel_order_and_gamma(
    nat: f64,
    gpass_db: f64,
    gstop_db: f64,
) -> FilterResult<(usize, f64)> {
    let target_pass = (-gpass_db * LN_10 / 20.0).exp();
    'order_loop: for order in 1..=MAX_BESSEL_ORDER {
        let proto = besselap(order, BesselNorm::Cutoff3dB)?;
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while proto.magnitude_omega(hi) > target_pass {
            hi *= 2.0;
            if hi > 1e6 {
                // Skip low orders that cannot bracket extreme passband attenuation (e.g. > 120 dB).
                continue 'order_loop;
            }
        }
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if proto.magnitude_omega(mid) > target_pass {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let omega_p = 0.5 * (lo + hi);
        let omega_s = nat * omega_p;
        if proto.magnitude_db_omega(omega_s) <= -gstop_db {
            return Ok((order, 1.0 / omega_p));
        }
    }
    Err(FilterError::OrderTooHigh {
        order: MAX_BESSEL_ORDER + 1,
        max: MAX_BESSEL_ORDER,
    })
}

/// Computes the minimum elliptic (Cauer) order and the passband corner frequency(ies).
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// use filter_design::{cheb1ord, ellipord};
///
/// let est = ellipord(&spec)?;
/// assert!(est.order <= cheb1ord(&spec)?.order);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn ellipord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Elliptic, spec)
}

/// Computes the minimum Bessel-Thomson order (`1..=24`) and the -3 dB corner frequency(ies).
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec, besselord};
///
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 4_000.0 },
///     gpass_db: 3.0,
///     gstop_db: 20.0,
///     sample_rate_hz: None,
/// };
/// let est = besselord(&spec)?;
/// assert!(est.order >= 1 && est.order <= 24);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn besselord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Bessel, spec)
}

/// Designs a purely analogue filter directly from a tolerance mask (`sample_rate_hz == None`).
///
/// For digital masks with `sample_rate_hz == Some(fs)`, use [`crate::SosFilter::design_from_mask`].
///
/// # Examples
///
/// ```
/// use filter_design::{BandEdgesSpec, FilterMaskSpec};
/// let spec = FilterMaskSpec {
///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 2_000.0 },
///     gpass_db: 1.0,
///     gstop_db: 40.0,
///     sample_rate_hz: None,
/// };
/// use filter_design::{OrderFamily, design_analog_from_mask};
///
/// let (est, zpk) = design_analog_from_mask(OrderFamily::Butterworth, &spec)?;
/// assert_eq!(zpk.poles().len(), est.order);
/// // The mask is met: at most 1 dB loss at 1 kHz, at least 40 dB at 2 kHz.
/// assert!(zpk.magnitude_db_hz(1_000.0) >= -1.0 - 1e-6);
/// assert!(zpk.magnitude_db_hz(2_000.0) <= -40.0 + 1e-6);
/// // Digital masks are not accepted by the analog designer.
/// let digital = FilterMaskSpec { sample_rate_hz: Some(48_000.0), ..spec };
/// assert!(design_analog_from_mask(OrderFamily::Butterworth, &digital).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn design_analog_from_mask(
    order_family: OrderFamily,
    spec: &FilterMaskSpec,
) -> FilterResult<(OrderEstimate, AnalogZpk)> {
    if let Some(fs) = spec.sample_rate_hz {
        return Err(FilterError::InvalidSampleRate(fs));
    }
    let estimate = estimate_filter_order(order_family, spec)?;
    let zpk = design_analog_zpk(estimate.family, estimate.order, estimate.band)?;
    Ok((estimate, zpk))
}

#[derive(Debug, Clone, Copy)]
enum WarpedEdges {
    Lowpass { wp: f64 },
    Highpass { wp: f64 },
    Bandpass { wp1: f64, wp2: f64 },
    Bandstop { w0_sq: f64, bw_pass: f64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_specs(sample_rate_hz: Option<f64>) -> Vec<FilterMaskSpec> {
        vec![
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_000.0,
                    stop_hz: 2_500.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 500.0,
                    pass_hz: 1_200.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz,
            },
            // Asymmetric bandpass
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 300.0,
                    pass_low_hz: 700.0,
                    pass_high_hz: 2_200.0,
                    stop_high_hz: 4_800.0,
                },
                gpass_db: 1.5,
                gstop_db: 45.0,
                sample_rate_hz,
            },
            // Asymmetric bandstop
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 250.0,
                    stop_low_hz: 800.0,
                    stop_high_hz: 1_600.0,
                    pass_high_hz: 4_500.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz,
            },
        ]
    }

    fn edge_lists(edges: BandEdgesSpec) -> (Vec<f64>, Vec<f64>) {
        match edges {
            BandEdgesSpec::Lowpass { pass_hz, stop_hz }
            | BandEdgesSpec::Highpass { stop_hz, pass_hz } => (vec![pass_hz], vec![stop_hz]),
            BandEdgesSpec::Bandpass {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            }
            | BandEdgesSpec::Bandstop {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            } => (
                vec![pass_low_hz, pass_high_hz],
                vec![stop_low_hz, stop_high_hz],
            ),
        }
    }

    fn band_for_order(order_family: OrderFamily, spec: &FilterMaskSpec, order: usize) -> FilterBand {
        let eps_p = (0.1 * spec.gpass_db * LN_10).exp_m1().sqrt();
        let eps_s = (0.1 * spec.gstop_db * LN_10).exp_m1().sqrt();
        let gamma = match order_family {
            OrderFamily::Butterworth => eps_p.powf(-1.0 / order as f64),
            OrderFamily::Chebyshev1 | OrderFamily::Elliptic => 1.0,
            OrderFamily::Chebyshev2 => ((eps_s / eps_p).acosh() / order as f64).cosh(),
            OrderFamily::Bessel => unreachable!(),
        };

        match spec.edges {
            BandEdgesSpec::Lowpass { pass_hz, .. } => FilterBand::Lowpass {
                cutoff_hz: pass_hz * gamma,
            },
            BandEdgesSpec::Highpass { pass_hz, .. } => FilterBand::Highpass {
                cutoff_hz: pass_hz / gamma,
            },
            BandEdgesSpec::Bandpass {
                pass_low_hz,
                pass_high_hz,
                ..
            } => {
                let w0_sq = (TAU * pass_low_hz) * (TAU * pass_high_hz);
                let half_bc = 0.5 * TAU * (pass_high_hz - pass_low_hz) * gamma;
                let rad = (half_bc * half_bc + w0_sq).sqrt();
                FilterBand::Bandpass {
                    low_hz: (rad - half_bc) / TAU,
                    high_hz: (rad + half_bc) / TAU,
                }
            }
            BandEdgesSpec::Bandstop {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            } => {
                let mut wp1 = TAU * pass_low_hz;
                let mut wp2 = TAU * pass_high_hz;
                let w0_sq = (TAU * stop_low_hz) * (TAU * stop_high_hz);
                if wp1 * wp2 > w0_sq {
                    wp2 = w0_sq / wp1;
                } else if wp1 * wp2 < w0_sq {
                    wp1 = w0_sq / wp2;
                }
                let half_bc = 0.5 * (wp2 - wp1) / gamma;
                let rad = (half_bc * half_bc + w0_sq).sqrt();
                FilterBand::Bandstop {
                    low_hz: (rad - half_bc) / TAU,
                    high_hz: (rad + half_bc) / TAU,
                }
            }
        }
    }

    #[test]
    fn analog_mask_design_meets_specs_and_proves_order_minimality() {
        let families = [
            OrderFamily::Butterworth,
            OrderFamily::Chebyshev1,
            OrderFamily::Chebyshev2,
            OrderFamily::Elliptic,
        ];

        for spec in sample_specs(None) {
            let (pass_edges, stop_edges) = edge_lists(spec.edges);
            let mut orders = [0usize; 4];

            for (idx, &family) in families.iter().enumerate() {
                let (est, zpk) = design_analog_from_mask(family, &spec).unwrap();
                orders[idx] = est.order;
                assert!(zpk.is_stable());

                for &fp in &pass_edges {
                    let atten = -zpk.magnitude_db_hz(fp);
                    assert!(
                        atten <= spec.gpass_db + 1e-9 && atten >= -1e-9,
                        "Passband error ({family:?}, {:?}, fp={fp}): {atten} dB",
                        spec.edges
                    );
                }
                for &fs in &stop_edges {
                    let atten = -zpk.magnitude_db_hz(fs);
                    assert!(
                        atten >= spec.gstop_db - 1e-9,
                        "Stopband error ({family:?}, {:?}, fs={fs}): {atten} dB",
                        spec.edges
                    );
                }

                // Minimality proof: order N - 1 violates at least one stopband edge.
                if est.order >= 2 {
                    let sub_band = band_for_order(family, &spec, est.order - 1);
                    let sub_zpk = design_analog_zpk(est.family, est.order - 1, sub_band).unwrap();
                    let min_stop_atten = stop_edges
                        .iter()
                        .map(|&fs| -sub_zpk.magnitude_db_hz(fs))
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        min_stop_atten < spec.gstop_db - 1e-6,
                        "Order {} should not have satisfied the mask ({family:?}, min_stop={min_stop_atten})",
                        est.order - 1
                    );
                }
            }

            // Order hierarchy: elliptic <= Cheb1 == Cheb2 <= Butterworth
            assert!(orders[3] <= orders[1]);
            assert_eq!(orders[1], orders[2]);
            assert!(orders[1] <= orders[0]);
        }
    }

    #[test]
    fn digital_prewarped_ord_returns_valid_cutoffs_and_rejects_nyquist() {
        let fs = 48_000.0;
        for spec in sample_specs(Some(fs)) {
            let est_b = buttord(&spec).unwrap();
            let est_c1 = cheb1ord(&spec).unwrap();
            let est_c2 = cheb2ord(&spec).unwrap();
            let est_e = ellipord(&spec).unwrap();

            for est in [est_b, est_c1, est_c2, est_e] {
                assert!(est.order >= 1);
                match est.band {
                    FilterBand::Lowpass { cutoff_hz } | FilterBand::Highpass { cutoff_hz } => {
                        assert!(cutoff_hz > 0.0 && cutoff_hz < fs * 0.5);
                    }
                    FilterBand::Bandpass { low_hz, high_hz }
                    | FilterBand::Bandstop { low_hz, high_hz } => {
                        assert!(low_hz > 0.0 && low_hz < high_hz && high_hz < fs * 0.5);
                    }
                }
            }
            assert!(est_e.order <= est_c1.order);
            assert_eq!(est_c1.order, est_c2.order);
            assert!(est_c1.order <= est_b.order);
        }

        let bad_nyquist = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 24_000.0,
            },
            gpass_db: 1.0,
            gstop_db: 40.0,
            sample_rate_hz: Some(fs),
        };
        assert!(matches!(
            buttord(&bad_nyquist),
            Err(FilterError::InvalidCutoff { .. })
        ));
    }

    #[test]
    fn ultra_narrow_transition_band_returns_order_too_high_without_oom() {
        let razor_thin = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 1_000.0 * (1.0 + 1e-12),
            },
            gpass_db: 0.1,
            gstop_db: 80.0,
            sample_rate_hz: Some(48_000.0),
        };
        for family in [
            OrderFamily::Butterworth,
            OrderFamily::Chebyshev1,
            OrderFamily::Chebyshev2,
            OrderFamily::Elliptic,
            OrderFamily::Bessel,
        ] {
            let res = estimate_filter_order(family, &razor_thin);
            assert!(
                matches!(res, Err(FilterError::OrderTooHigh { .. })),
                "Expected OrderTooHigh for {family:?}, got: {res:?}"
            );
        }
    }

    #[test]
    fn besselord_meets_all_four_bands_analog_and_digital_and_is_minimal() {
        let specs = [
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_000.0,
                    stop_hz: 4_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 35.0,
                sample_rate_hz: None,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 500.0,
                    pass_hz: 2_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 35.0,
                sample_rate_hz: None,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 200.0,
                    pass_low_hz: 800.0,
                    pass_high_hz: 2_000.0,
                    stop_high_hz: 8_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 30.0,
                sample_rate_hz: None,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 250.0,
                    stop_low_hz: 1_000.0,
                    stop_high_hz: 1_500.0,
                    pass_high_hz: 6_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 25.0,
                sample_rate_hz: None,
            },
        ];

        for spec in &specs {
            let (est, zpk) = design_analog_from_mask(OrderFamily::Bessel, spec).unwrap();
            assert!(zpk.is_stable());
            let (pass_edges, stop_edges) = match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz }
                | BandEdgesSpec::Highpass { stop_hz, pass_hz } => (vec![pass_hz], vec![stop_hz]),
                BandEdgesSpec::Bandpass {
                    pass_low_hz,
                    pass_high_hz,
                    stop_low_hz,
                    stop_high_hz,
                }
                | BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    pass_high_hz,
                    stop_low_hz,
                    stop_high_hz,
                } => (
                    vec![pass_low_hz, pass_high_hz],
                    vec![stop_low_hz, stop_high_hz],
                ),
            };
            for fp in pass_edges {
                assert!(-zpk.magnitude_db_hz(fp) <= spec.gpass_db + 1e-8);
            }
            for fs in stop_edges {
                assert!(-zpk.magnitude_db_hz(fs) >= spec.gstop_db - 1e-8);
            }
            assert!(est.order >= 2);
        }

        // Digital pre-warped Bessel order + minimality check.
        let fs = 48_000.0;
        let dig = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_500.0,
                stop_hz: 5_000.0,
            },
            gpass_db: 3.0,
            gstop_db: 40.0,
            sample_rate_hz: Some(fs),
        };
        let (est, sos) = crate::SosFilter::design_from_mask(OrderFamily::Bessel, &dig).unwrap();
        assert_eq!(est, besselord(&dig).unwrap());
        assert!(sos.is_stable());
        assert!(-sos.magnitude_db_hz(1_500.0, fs).unwrap() <= 3.0 + 1e-8);
        assert!(-sos.magnitude_db_hz(5_000.0, fs).unwrap() >= 40.0 - 1e-8);

        let sub = crate::SosFilter::design(est.family, est.order - 1, est.band, fs).unwrap();
        assert!(-sub.magnitude_db_hz(5_000.0, fs).unwrap() < 40.0);

        // Wideband bandpass with tiny gpass_db must not cancel low_hz to 0.0.
        let wide_bp = FilterMaskSpec {
            edges: BandEdgesSpec::Bandpass {
                stop_low_hz: 10.0,
                pass_low_hz: 100.0,
                pass_high_hz: 10_000.0,
                stop_high_hz: 20_000.0,
            },
            gpass_db: 1e-4,
            gstop_db: 40.0,
            sample_rate_hz: Some(48_000.0),
        };
        let est_bp = buttord(&wide_bp).unwrap();
        if let FilterBand::Bandpass { low_hz, high_hz } = est_bp.band {
            assert!(low_hz > 0.0 && low_hz < high_hz && high_hz < 24_000.0);
        } else {
            panic!("expected bandpass estimate");
        }

        // Extreme passband attenuation (> 120 dB) must skip order 1 instead of aborting early.
        let deep_bessel = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 2_000.0,
            },
            gpass_db: 130.0,
            gstop_db: 150.0,
            sample_rate_hz: None,
        };
        let est_db = besselord(&deep_bessel).unwrap();
        assert!(est_db.order >= 2);
    }
}
