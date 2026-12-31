//! Normalised analogue lowpass prototypes ($\Omega_c = 1\,\text{rad/s}$).
//!
//! All prototypes yield a stable [`AnalogZpk`] transfer function
//! with all poles in the left half of the $s$-plane ($\operatorname{Re}(p_k) < 0$).

pub mod bessel;
pub mod butterworth;
pub mod chebyshev1;
pub mod chebyshev2;
pub mod elliptic;
pub mod linkwitz_riley;

pub use bessel::{MAX_BESSEL_ORDER, besselap};
pub use butterworth::{MAX_PROTOTYPE_ORDER, buttap};
pub use chebyshev1::cheb1ap;
pub use chebyshev2::cheb2ap;
pub use elliptic::{MAX_ELLIPTIC_ORDER, ellipap, elliptic_selectivity_k};
pub use linkwitz_riley::{MAX_LINKWITZ_RILEY_ORDER, linkwitz_riley_ap};

use crate::error::FilterResult;
use crate::zpk::AnalogZpk;

/// Frequency normalisation convention for Bessel-Thomson prototypes.
///
/// # Examples
///
/// ```
/// use filter_design::BesselNorm;
///
/// // The -3 dB normalisation is the default.
/// assert_eq!(BesselNorm::default(), BesselNorm::Cutoff3dB);
/// assert_ne!(BesselNorm::GroupDelay, BesselNorm::Phase);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BesselNorm {
    /// Normalised to $|H(j\cdot 1)| = 1/\sqrt{2}$ ($-3.01\,\text{dB}$ at $\Omega = 1\,\text{rad/s}$).
    ///
    /// Equivalent to `scipy.signal.bessel(..., norm='mag')`; ideal for a fair
    /// comparison between families and for crossovers.
    #[default]
    Cutoff3dB,
    /// Classical Thomson normalisation to a group delay $\tau_g(0) = 1\,\text{s}$ at DC (`norm='delay'`).
    GroupDelay,
    /// Asymptotic pole scaling by $\theta_N(0)^{1/N}$ (default in `scipy.signal.besselap`, `norm='phase'`).
    Phase,
}

/// Supported analogue filter families.
///
/// # Examples
///
/// ```
/// use filter_design::{FilterFamily, prototype_zpk};
///
/// let family = FilterFamily::Chebyshev1 { ripple_db: 1.0 };
/// let zpk = prototype_zpk(family, 4)?;
/// assert_eq!(zpk.poles().len(), 4);
/// assert!((zpk.magnitude_db_omega(1.0) + 1.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FilterFamily {
    /// Maximally flat magnitude response in the passband ($-3.01\,\text{dB}$ at $\Omega = 1$).
    Butterworth,
    /// Equiripple `ripple_db` in the passband ($-R_p\,\text{dB}$ at $\Omega = 1$).
    Chebyshev1 {
        /// Maximum permitted passband ripple in $\text{dB}$ ($> 0$).
        ripple_db: f64,
    },
    /// Monotonic in the passband, equiripple in the stopband ($-R_s\,\text{dB}$ at $\Omega = 1$).
    Chebyshev2 {
        /// Minimum stopband attenuation in $\text{dB}$ ($> 0$).
        stopband_atten_db: f64,
    },
    /// Cauer / elliptic filter with equiripple in both passband and stopband ($\Omega_p = 1$).
    Elliptic {
        /// Maximum permitted passband ripple in $\text{dB}$ ($> 0$).
        ripple_db: f64,
        /// Minimum stopband attenuation in $\text{dB}$ ($> R_p$).
        stopband_atten_db: f64,
    },
    /// Bessel-Thomson filter with maximally flat group delay at DC.
    Bessel {
        /// Selected normalisation convention.
        norm: BesselNorm,
    },
    /// Linkwitz-Riley crossover prototype (even orders only; $-6.02\,\text{dB}$ at $\Omega = 1$).
    LinkwitzRiley,
}

/// Creates the normalised analogue lowpass prototype for any [`FilterFamily`]
/// and order `order`.
///
/// # Examples
///
/// ```
/// use filter_design::{FilterFamily, prototype_zpk};
///
/// let bw = prototype_zpk(FilterFamily::Butterworth, 3)?;
/// assert_eq!(bw.poles().len(), 3);
/// let c1 = prototype_zpk(FilterFamily::Chebyshev1 { ripple_db: 0.5 }, 3)?;
/// assert!((c1.magnitude_db_omega(1.0) + 0.5).abs() < 1e-9);
/// let lr = prototype_zpk(FilterFamily::LinkwitzRiley, 4)?;
/// assert!((lr.magnitude_omega(1.0) - 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn prototype_zpk(family: FilterFamily, order: usize) -> FilterResult<AnalogZpk> {
    match family {
        FilterFamily::Butterworth => buttap(order),
        FilterFamily::Chebyshev1 { ripple_db } => cheb1ap(order, ripple_db),
        FilterFamily::Chebyshev2 { stopband_atten_db } => cheb2ap(order, stopband_atten_db),
        FilterFamily::Elliptic {
            ripple_db,
            stopband_atten_db,
        } => ellipap(order, ripple_db, stopband_atten_db),
        FilterFamily::Bessel { norm } => besselap(order, norm),
        FilterFamily::LinkwitzRiley => linkwitz_riley_ap(order),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn prototype_zpk_dispatches_all_families() {
        let bw = prototype_zpk(FilterFamily::Butterworth, 4).unwrap();
        assert_eq!(bw.poles().len(), 4);
        assert!(bw.zeros().is_empty());

        let c1 = prototype_zpk(FilterFamily::Chebyshev1 { ripple_db: 1.0 }, 4).unwrap();
        assert_eq!(c1.poles().len(), 4);
        assert_abs_diff_eq!(c1.magnitude_db_omega(1.0), -1.0, epsilon = 1e-12);

        let c2 = prototype_zpk(
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 40.0,
            },
            4,
        )
        .unwrap();
        assert_eq!(c2.poles().len(), 4);
        assert_eq!(c2.zeros().len(), 4);
        assert_abs_diff_eq!(c2.magnitude_db_omega(1.0), -40.0, epsilon = 1e-11);

        let el = prototype_zpk(
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 40.0,
            },
            4,
        )
        .unwrap();
        assert_eq!(el.poles().len(), 4);
        assert_eq!(el.zeros().len(), 4);
        assert_abs_diff_eq!(el.magnitude_db_omega(1.0), -1.0, epsilon = 1e-11);

        let bs = prototype_zpk(
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            4,
        )
        .unwrap();
        assert_eq!(bs.poles().len(), 4);
        assert_abs_diff_eq!(
            bs.magnitude_omega(1.0),
            core::f64::consts::FRAC_1_SQRT_2,
            epsilon = 1e-12
        );

        let lr = prototype_zpk(FilterFamily::LinkwitzRiley, 4).unwrap();
        assert_eq!(lr.poles().len(), 4);
        assert_abs_diff_eq!(lr.magnitude_omega(1.0), 0.5, epsilon = 1e-14);
    }
}
