//! Normalised analogue Butterworth lowpass prototype ($\Omega_c = 1\,\text{rad/s}$).

use core::f64::consts::PI;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::AnalogZpk;

/// Maximum supported order for classical IIR lowpass prototypes
/// (`Butterworth`, `Chebyshev1`, `Chebyshev2`).
pub const MAX_PROTOTYPE_ORDER: usize = 64;

/// Creates a normalised analogue Butterworth lowpass prototype of order `order`.
///
/// All $N$ poles are evenly distributed on the left half of the unit circle:
/// $$p_k = e^{j\pi \frac{2k + N + 1}{2N}}, \quad k = 0, \dots, N-1.$$
/// There are no finite zeros, and $|H(0)| = 1$ as well as
/// $|H(j\cdot 1)| = 1/\sqrt{2}$ ($-3.01\,\text{dB}$) hold.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
///
/// let h = buttap(4)?;
/// assert_eq!(h.poles().len(), 4);
/// assert!(h.zeros().is_empty());
/// assert!(h.is_stable());
/// assert!((h.magnitude_omega(0.0) - 1.0).abs() < 1e-12);
/// assert!((h.magnitude_omega(1.0) - 0.5_f64.sqrt()).abs() < 1e-12);
/// // Order 0 is invalid.
/// assert!(buttap(0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
        // Angle to the positive real axis: pi/2 + phi -> Re = -sin(phi), Im = ±cos(phi).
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

            // DC = 0 dB, corner frequency = -3.01 dB
            assert_abs_diff_eq!(zpk.magnitude_omega(0.0), 1.0, epsilon = 1e-14);
            assert_abs_diff_eq!(zpk.magnitude_omega(1.0), inv_sqrt2, epsilon = 1e-14);

            // Strict monotonicity in [0, 10]
            let mut prev = zpk.magnitude_omega(0.0);
            for i in 1..=200 {
                let w = i as f64 * 0.05;
                let curr = zpk.magnitude_omega(w);
                assert!(
                    curr <= prev + 1e-12,
                    "Not monotonic at order {order}, w = {w}"
                );
                prev = curr;
            }

            // Asymptotic roll-off -20*N dB/decade between w = 10 and w = 100
            let slope_db = zpk.magnitude_db_omega(100.0) - zpk.magnitude_db_omega(10.0);
            let expected_slope = -20.0 * order as f64;
            assert_abs_diff_eq!(slope_db, expected_slope, epsilon = 0.05);
        }
    }
}
