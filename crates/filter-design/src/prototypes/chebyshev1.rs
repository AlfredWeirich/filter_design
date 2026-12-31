//! Normalised analogue Chebyshev type I lowpass prototype ($\Omega_p = 1\,\text{rad/s}$).

use core::f64::consts::{LN_10, PI};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::butterworth::MAX_PROTOTYPE_ORDER;
use crate::zpk::AnalogZpk;

/// Creates a normalised analogue Chebyshev type I lowpass prototype of order `order`
/// with maximum passband ripple `ripple_db` ($> 0\,\text{dB}$).
///
/// With $\varepsilon = \sqrt{10^{R_p/10} - 1}$ and $\mu = \frac{1}{N}\operatorname{arsinh}(1/\varepsilon)$
/// the poles lie on an ellipse in the left half of the $s$-plane:
/// $$p_k = -\sinh(\mu)\sin\phi_k \pm j\cosh(\mu)\cos\phi_k, \quad \phi_k = \frac{(2k + 1)\pi}{2N}.$$
///
/// In the passband $\Omega \in [0, 1]$, $-R_p \le |H(j\Omega)|_{\text{dB}} \le 0$ holds with
/// $|H(j\cdot 1)|_{\text{dB}} = -R_p\,\text{dB}$. For even orders the magnitude response starts at
/// $|H(0)|_{\text{dB}} = -R_p\,\text{dB}$, for odd orders at $0\,\text{dB}$.
///
/// # Examples
///
/// ```
/// use filter_design::cheb1ap;
///
/// let h = cheb1ap(3, 1.0)?;
/// // -1 dB at the passband edge Omega = 1
/// assert!((h.magnitude_db_omega(1.0) + 1.0).abs() < 1e-9);
/// assert!(h.is_stable());
/// assert!(cheb1ap(3, -1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cheb1ap(order: usize, ripple_db: f64) -> FilterResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if order > MAX_PROTOTYPE_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_PROTOTYPE_ORDER,
        });
    }
    if !ripple_db.is_finite() || ripple_db <= 0.0 {
        return Err(FilterError::InvalidPassbandRipple(ripple_db));
    }

    // Cancellation-free: 10^(Rp/10) - 1 = expm1(0.1 * Rp * ln(10))
    let eps_sq = (0.1 * ripple_db * LN_10).exp_m1();
    let eps = eps_sq.sqrt();
    let mu = (1.0 / eps).asinh() / order as f64;
    let sinh_mu = mu.sinh();
    let cosh_mu = mu.cosh();

    let mut poles = Vec::with_capacity(order);
    let mut log_gain = 0.0_f64;

    for m in 0..(order / 2) {
        let phi = PI * (2 * m + 1) as f64 / (2 * order) as f64;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let re = -sinh_mu * sin_phi;
        let im = cosh_mu * cos_phi;
        log_gain += (re * re + im * im).ln();
        poles.push(Complex64::new(re, im));
        poles.push(Complex64::new(re, -im));
    }

    if order % 2 == 1 {
        log_gain += sinh_mu.ln();
        poles.push(Complex64::new(-sinh_mu, 0.0));
    } else {
        log_gain -= 0.5 * (1.0 + eps_sq).ln();
    }

    let gain = log_gain.exp();
    if gain == 0.0 {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_PROTOTYPE_ORDER,
        });
    }

    AnalogZpk::new(Vec::new(), poles, gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn rejects_invalid_parameters() {
        assert_eq!(cheb1ap(0, 1.0), Err(FilterError::InvalidOrder(0)));
        assert_eq!(
            cheb1ap(MAX_PROTOTYPE_ORDER + 1, 1.0),
            Err(FilterError::OrderTooHigh {
                order: MAX_PROTOTYPE_ORDER + 1,
                max: MAX_PROTOTYPE_ORDER,
            })
        );
        assert!(matches!(
            cheb1ap(4, 0.0),
            Err(FilterError::InvalidPassbandRipple(_))
        ));
        assert!(matches!(
            cheb1ap(4, -1.0),
            Err(FilterError::InvalidPassbandRipple(_))
        ));
    }

    #[test]
    fn chebyshev1_equiripple_and_stopband_monotonicity_hold() {
        for &rp in &[0.5, 1.0, 3.0] {
            for order in 1..=10 {
                let zpk = cheb1ap(order, rp).unwrap();
                assert!(zpk.is_stable());
                assert_eq!(zpk.poles().len(), order);
                assert!(zpk.zeros().is_empty());

                let expected_dc_db = if order.is_multiple_of(2) { -rp } else { 0.0 };
                assert_abs_diff_eq!(zpk.magnitude_db_omega(0.0), expected_dc_db, epsilon = 1e-12);
                assert_abs_diff_eq!(zpk.magnitude_db_omega(1.0), -rp, epsilon = 1e-12);

                // Passband [0, 1]: strictly within [-Rp, 0] dB
                for i in 0..=200 {
                    let w = i as f64 / 200.0;
                    let db = zpk.magnitude_db_omega(w);
                    assert!(
                        (-rp - 1e-12..=1e-12).contains(&db),
                        "Cheb1 Passband-Verletzung (N={order}, Rp={rp}, w={w}): {db} dB"
                    );
                }

                // Stopband (w > 1): strictly monotonically decreasing
                let mut prev = zpk.magnitude_db_omega(1.0);
                for i in 1..=100 {
                    let w = 1.0 + i as f64 * 0.1;
                    let db = zpk.magnitude_db_omega(w);
                    assert!(
                        db <= prev + 1e-12,
                        "Cheb1 stopband not monotonic (N={order}, Rp={rp}, w={w})"
                    );
                    prev = db;
                }
            }
        }
    }
}
