//! Normierter analoger Butterworth-Tiefpass-Prototyp ($\Omega_c = 1\,\text{rad/s}$).

use core::f64::consts::PI;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::AnalogZpk;

/// Maximal unterstützte Ordnung für klassische IIR-Tiefpass-Prototypen
/// (`Butterworth`, `Chebyshev1`, `Chebyshev2`).
pub const MAX_PROTOTYPE_ORDER: usize = 64;

/// Erzeugt einen normierten analogen Butterworth-Tiefpass-Prototyp der Ordnung `order`.
///
/// Alle $N$ Polstellen liegen gleichmäßig verteilt auf dem linken Einheitskreis:
/// $$p_k = e^{j\pi \frac{2k + N + 1}{2N}}, \quad k = 0, \dots, N-1.$$
/// Es existieren keine endlichen Nullstellen, und es gilt $|H(0)| = 1$ sowie
/// $|H(j\cdot 1)| = 1/\sqrt{2}$ ($-3{,}01\,\text{dB}$).
pub fn buttap(order: usize) -> FilterResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if order > MAX_PROTOTYPE_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_PROTOTYPE_ORDER,
        });
    }

    let mut poles = Vec::with_capacity(order);
    let num_pairs = order / 2;
    for m in 0..num_pairs {
        let phi = PI * (2 * m + 1) as f64 / (2 * order) as f64;
        let (sin_phi, cos_phi) = phi.sin_cos();
        // Winkel zur positiven reellen Achse: pi/2 + phi -> Re = -sin(phi), Im = ±cos(phi).
        poles.push(Complex64::new(-sin_phi, cos_phi));
        poles.push(Complex64::new(-sin_phi, -cos_phi));
    }
    if order % 2 == 1 {
        poles.push(Complex64::new(-1.0, 0.0));
    }

    AnalogZpk::new(Vec::new(), poles, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn rejects_zero_and_excessive_order() {
        assert_eq!(buttap(0), Err(FilterError::InvalidOrder(0)));
        assert_eq!(
            buttap(MAX_PROTOTYPE_ORDER + 1),
            Err(FilterError::OrderTooHigh {
                order: MAX_PROTOTYPE_ORDER + 1,
                max: MAX_PROTOTYPE_ORDER,
            })
        );
    }

    #[test]
    fn butterworth_invariants_hold_for_orders_1_to_12() {
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

        for order in 1..=12 {
            let zpk = buttap(order).unwrap();
            assert!(zpk.is_stable());
            assert_eq!(zpk.poles().len(), order);
            assert!(zpk.zeros().is_empty());

            // DC = 0 dB, Eckfrequenz = -3.01 dB
            assert_abs_diff_eq!(zpk.magnitude_omega(0.0), 1.0, epsilon = 1e-14);
            assert_abs_diff_eq!(zpk.magnitude_omega(1.0), inv_sqrt2, epsilon = 1e-14);

            // Strikte Monotonie in [0, 10]
            let mut prev = zpk.magnitude_omega(0.0);
            for i in 1..=200 {
                let w = i as f64 * 0.05;
                let curr = zpk.magnitude_omega(w);
                assert!(
                    curr <= prev + 1e-12,
                    "Nicht monoton bei Ordnung {order}, w = {w}"
                );
                prev = curr;
            }

            // Asymptotische Flankensteilheit -20*N dB/Dekade zwischen w = 10 und w = 100
            let slope_db = zpk.magnitude_db_omega(100.0) - zpk.magnitude_db_omega(10.0);
            let expected_slope = -20.0 * order as f64;
            assert_abs_diff_eq!(slope_db, expected_slope, epsilon = 0.05);
        }
    }
}
