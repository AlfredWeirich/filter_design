//! Normierte analoge Tiefpass-Prototypen ($\Omega_c = 1\,\text{rad/s}$).
//!
//! Sämtliche Prototypen liefern eine stabile [`AnalogZpk`]-Übertragungsfunktion
//! mit sämtlichen Polstellen in der linken $s$-Halbebene ($\operatorname{Re}(p_k) < 0$).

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

/// Frequenz-Normierungskonvention für Bessel-Thomson-Prototypen.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BesselNorm {
    /// Normiert auf $|H(j\cdot 1)| = 1/\sqrt{2}$ ($-3{,}01\,\text{dB}$ bei $\Omega = 1\,\text{rad/s}$).
    ///
    /// Analog zu `scipy.signal.bessel(..., norm='mag')`, ideal für fairen
    /// Familienvergleich und Frequenzweichen.
    #[default]
    Cutoff3dB,
    /// Klassische Thomson-Normierung auf Gruppenlaufzeit $\tau_g(0) = 1\,\text{s}$ bei DC (`norm='delay'`).
    GroupDelay,
    /// Asymptotische Polskalierung durch $\theta_N(0)^{1/N}$ (Standard in `scipy.signal.besselap`, `norm='phase'`).
    Phase,
}

/// Unterstützte analoge Filterfamilien.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FilterFamily {
    /// Maximal flacher Betragsfrequenzgang im Durchlassbereich ($-3{,}01\,\text{dB}$ bei $\Omega = 1$).
    Butterworth,
    /// Equiripple-Welligkeit `ripple_db` im Durchlassbereich ($-R_p\,\text{dB}$ bei $\Omega = 1$).
    Chebyshev1 {
        /// Maximal erlaubte Welligkeit im Durchlassbereich in $\text{dB}$ ($> 0$).
        ripple_db: f64,
    },
    /// Monoton im Durchlassbereich, Equiripple im Sperrbereich ($-R_s\,\text{dB}$ bei $\Omega = 1$).
    Chebyshev2 {
        /// Minimale Sperrdämpfung in $\text{dB}$ ($> 0$).
        stopband_atten_db: f64,
    },
    /// Cauer-/Elliptisches Filter mit Equiripple in Durchlass- und Sperrbereich ($\Omega_p = 1$).
    Elliptic {
        /// Maximal erlaubte Welligkeit im Durchlassbereich in $\text{dB}$ ($> 0$).
        ripple_db: f64,
        /// Minimale Sperrdämpfung in $\text{dB}$ ($> R_p$).
        stopband_atten_db: f64,
    },
    /// Bessel-Thomson-Filter mit maximal flacher Gruppenlaufzeit bei DC.
    Bessel {
        /// Gewählte Normierungskonvention.
        norm: BesselNorm,
    },
    /// Linkwitz-Riley-Frequenzweichenprototyp (nur gerade Ordnungen; $-6{,}02\,\text{dB}$ bei $\Omega = 1$).
    LinkwitzRiley,
}

/// Erzeugt den normierten analogen Tiefpass-Prototyp für eine beliebige [`FilterFamily`]
/// und Ordnung `order`.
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
