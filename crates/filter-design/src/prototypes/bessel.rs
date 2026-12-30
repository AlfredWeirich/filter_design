//! Normierter analoger Bessel-Thomson-Tiefpass-Prototyp (maximal flache Gruppenlaufzeit).

use core::f64::consts::FRAC_1_SQRT_2;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::math::poly::Poly;
use crate::prototypes::BesselNorm;
use crate::zpk::AnalogZpk;

/// Maximal unterstützte Ordnung für Bessel-Thomson-Prototypen.
const MAX_BESSEL_ORDER: usize = 24;

/// Erzeugt einen normierten analogen Bessel-Thomson-Tiefpass-Prototyp der Ordnung `order`
/// mit der gewählten Normierungskonvention [`BesselNorm`].
///
/// Das Nennerpolynom ist das reverse Bessel-Polynom $\theta_N(s)$:
/// $$\theta_0(s) = 1, \quad \theta_1(s) = s + 1, \quad \theta_k(s) = (2k - 1)\theta_{k-1}(s) + s^2 \theta_{k-2}(s).$$
///
/// Alle $N$ Polstellen werden per Aberth-Ehrlich-Verfahren bestimmt und gemäß `norm` skaliert.
/// Die Gleichstromverstärkung beträgt exakt $|H(0)| = 1$.
pub fn besselap(order: usize, norm: BesselNorm) -> FilterResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if order > MAX_BESSEL_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_BESSEL_ORDER,
        });
    }

    let theta = reverse_bessel_poly(order);
    let mut poles = theta.roots()?;

    if poles.iter().any(|p| p.re >= 0.0) {
        return Err(FilterError::ConvergenceFailure {
            context: "Bessel LHP-Polprüfung",
            iterations: 0,
        });
    }

    let raw_gain = real_product_neg_poles(&poles);
    let raw_zpk = AnalogZpk::new(Vec::new(), poles.clone(), raw_gain)?;

    let scale = match norm {
        BesselNorm::GroupDelay => 1.0,
        BesselNorm::Phase => {
            let ln_theta0: f64 = (1..=order).map(|k| ((2 * k - 1) as f64).ln()).sum();
            (ln_theta0 / order as f64).exp()
        }
        BesselNorm::Cutoff3dB => find_3db_frequency(&raw_zpk)?,
    };

    for p in &mut poles {
        *p /= scale;
    }

    let gain = real_product_neg_poles(&poles);
    AnalogZpk::new(Vec::new(), poles, gain)
}

/// Rekursiver Aufbau des reversen Bessel-Polynoms $\theta_N(s)$.
fn reverse_bessel_poly(order: usize) -> Poly {
    if order == 1 {
        return Poly::new(vec![1.0, 1.0]);
    }
    let mut p_prev2 = Poly::one();
    let mut p_prev1 = Poly::new(vec![1.0, 1.0]);
    let s_sq = Poly::monomial(1.0, 2);

    for k in 2..=order {
        let term1 = p_prev1.scale((2 * k - 1) as f64);
        let term2 = &s_sq * &p_prev2;
        let next = &term1 + &term2;
        p_prev2 = p_prev1;
        p_prev1 = next;
    }
    p_prev1
}

/// Berechnet $\prod_k (-p_k)$ als reellen DC-Verstärkungsfaktor.
fn real_product_neg_poles(poles: &[Complex64]) -> f64 {
    poles
        .iter()
        .fold(Complex64::new(1.0, 0.0), |acc, &p| acc * (-p))
        .re
}

/// Bestimmt per Bisektion die -3,01-dB-Eckfrequenz $\Omega_{3\text{dB}}$ von `raw_zpk`.
fn find_3db_frequency(raw_zpk: &AnalogZpk) -> FilterResult<f64> {
    let mut lo = 0.0_f64;
    let mut hi = ((2 * raw_zpk.poles.len()) as f64).sqrt().max(2.0);
    while raw_zpk.magnitude_omega(hi) > FRAC_1_SQRT_2 {
        hi *= 2.0;
        if hi > 1e6 {
            return Err(FilterError::ConvergenceFailure {
                context: "Bessel -3dB-Klammersuche",
                iterations: 64,
            });
        }
    }

    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if raw_zpk.magnitude_omega(mid) > FRAC_1_SQRT_2 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn rejects_invalid_orders() {
        assert_eq!(
            besselap(0, BesselNorm::Cutoff3dB),
            Err(FilterError::InvalidOrder(0))
        );
        assert!(matches!(
            besselap(25, BesselNorm::GroupDelay),
            Err(FilterError::OrderTooHigh { order: 25, max: 24 })
        ));
    }

    #[test]
    fn bessel_normalizations_satisfy_invariants_for_orders_1_to_12() {
        for order in 1..=12 {
            // 1. GroupDelay-Normierung: tau_g(0) = 1 s, |H(0)| = 1
            let gd = besselap(order, BesselNorm::GroupDelay).unwrap();
            assert!(gd.is_stable());
            assert_abs_diff_eq!(gd.magnitude_omega(0.0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(gd.group_delay_omega(0.0), 1.0, epsilon = 1e-12);
            if order >= 4 {
                assert!(
                    (gd.group_delay_omega(0.3) - 1.0).abs() < 1e-4,
                    "Bessel-Gruppenlaufzeit nicht flach bei Ordnung {order}"
                );
            }

            // 2. Cutoff3dB-Normierung: |H(j*1)| = 1/sqrt(2)
            let c3 = besselap(order, BesselNorm::Cutoff3dB).unwrap();
            assert!(c3.is_stable());
            assert_abs_diff_eq!(c3.magnitude_omega(0.0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(c3.magnitude_omega(1.0), FRAC_1_SQRT_2, epsilon = 1e-12);

            // 3. Phase-Normierung: Produkt der Polbeträge = 1 (gain = 1)
            let ph = besselap(order, BesselNorm::Phase).unwrap();
            assert!(ph.is_stable());
            assert_abs_diff_eq!(ph.gain, 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(ph.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
        }
    }
}
