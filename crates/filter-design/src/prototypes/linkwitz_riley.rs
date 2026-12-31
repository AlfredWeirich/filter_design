//! Normalised analogue Linkwitz-Riley lowpass prototype ($\Omega_c = 1\,\text{rad/s}$).

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::butterworth::{MAX_PROTOTYPE_ORDER, buttap};
use crate::zpk::AnalogZpk;

/// Maximum supported order for Linkwitz-Riley prototypes ($2 \cdot \text{MAX\_PROTOTYPE\_ORDER}$).
pub const MAX_LINKWITZ_RILEY_ORDER: usize = 2 * MAX_PROTOTYPE_ORDER;

/// Creates a normalised analogue Linkwitz-Riley lowpass prototype of even order
/// ($N = 2M$: `LR2`, `LR4`, `LR6`, `LR8`, ...).
///
/// Obtained by cascading two identical Butterworth filters of order $M = N / 2$:
/// $$H_{\text{LR}, 2M}(s) = \left[H_{\text{BW}, M}(s)\right]^2.$$
///
/// Properties:
/// * $|H(0)| = 1$ ($0\,\text{dB}$)
/// * $|H(j\cdot 1)| = 0.5$ ($-6.02\,\text{dB}$ at the crossover frequency)
/// * Complementary all-pass sum behaviour with the highpass partner:
///   $|H_{\text{LP}}(j\Omega) + (-1)^{N/2} H_{\text{HP}}(j\Omega)| = 1$ over the entire frequency band.
///
/// # Examples
///
/// ```
/// use filter_design::linkwitz_riley_ap;
///
/// let lr4 = linkwitz_riley_ap(4)?;
/// assert_eq!(lr4.poles().len(), 4);
/// // -6.02 dB at the crossover frequency
/// assert!((lr4.magnitude_omega(1.0) - 0.5).abs() < 1e-12);
/// // Only even orders exist.
/// assert!(linkwitz_riley_ap(3).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn linkwitz_riley_ap(order: usize) -> FilterResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if !order.is_multiple_of(2) {
        return Err(FilterError::OddOrderNotSupported {
            family: "LinkwitzRiley",
            order,
        });
    }
    if order > MAX_LINKWITZ_RILEY_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_LINKWITZ_RILEY_ORDER,
        });
    }

    let half = buttap(order / 2)?;
    let mut poles = Vec::with_capacity(order);
    poles.extend_from_slice(half.poles());
    poles.extend_from_slice(half.poles());

    AnalogZpk::new(Vec::new(), poles, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use num_complex::Complex64;

    #[test]
    fn rejects_zero_odd_and_excessive_orders() {
        assert_eq!(linkwitz_riley_ap(0), Err(FilterError::InvalidOrder(0)));
        assert_eq!(
            linkwitz_riley_ap(3),
            Err(FilterError::OddOrderNotSupported {
                family: "LinkwitzRiley",
                order: 3
            })
        );
        assert_eq!(
            linkwitz_riley_ap(MAX_LINKWITZ_RILEY_ORDER + 2),
            Err(FilterError::OrderTooHigh {
                order: MAX_LINKWITZ_RILEY_ORDER + 2,
                max: MAX_LINKWITZ_RILEY_ORDER,
            })
        );
    }

    #[test]
    fn linkwitz_riley_has_minus_6db_crossover_and_allpass_sum() {
        for &order in &[2, 4, 6, 8] {
            let lp = linkwitz_riley_ap(order).unwrap();
            assert!(lp.is_stable());
            assert_eq!(lp.poles().len(), order);
            assert_abs_diff_eq!(lp.magnitude_omega(0.0), 1.0, epsilon = 1e-14);
            assert_abs_diff_eq!(lp.magnitude_omega(1.0), 0.5, epsilon = 1e-14);

            // Highpass partner via duality s -> 1/s. For LR2/LR6, (-1)^{N/2} = -1 (driver polarity reversal).
            let sign = if (order / 2) % 2 == 1 { -1.0 } else { 1.0 };
            for i in 0..=100 {
                let w = 0.05 * 400.0_f64.powf(i as f64 / 100.0);
                let h_lp = lp.eval_s(Complex64::new(0.0, w));
                let h_hp = lp.eval_s(Complex64::new(0.0, -1.0 / w));
                let h_sum = h_lp + sign * h_hp;
                assert_abs_diff_eq!(h_sum.norm(), 1.0, epsilon = 1e-13);
            }
        }
    }
}
