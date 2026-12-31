//! Normalised analogue Chebyshev type II lowpass prototype (inverse Chebyshev, $\Omega_s = 1\,\text{rad/s}$).

use core::f64::consts::{LN_10, PI};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::butterworth::MAX_PROTOTYPE_ORDER;
use crate::zpk::AnalogZpk;

/// Creates a normalised analogue Chebyshev type II lowpass prototype of order `order`
/// with minimum stopband attenuation `stopband_atten_db` ($> 0\,\text{dB}$).
///
/// Normalised to the **stopband edge $\Omega_s = 1\,\text{rad/s}$** (equivalent to `scipy.signal.cheb2ap`):
/// * $|H(0)| = 1$ ($0\,\text{dB}$ at DC)
/// * $|H(j\cdot 1)|_{\text{dB}} = -R_s\,\text{dB}$
/// * Monotonically decreasing in the passband $\Omega \in [0, 1]$
/// * $|H(j\Omega)|_{\text{dB}} \le -R_s\,\text{dB}$ for all $\Omega \ge 1$
///
/// For odd orders the middle zero at $\infty$ is dropped, leaving $N - 1$ finite
/// imaginary zeros.
///
/// # Examples
///
/// ```
/// use filter_design::cheb2ap;
///
/// let h = cheb2ap(4, 40.0)?;
/// // -40 dB at the stopband edge Omega = 1, 0 dB at DC
/// assert!((h.magnitude_db_omega(1.0) + 40.0).abs() < 1e-6);
/// assert!(h.magnitude_db_omega(0.0).abs() < 1e-9);
/// assert_eq!(h.zeros().len(), 4);
/// assert!(cheb2ap(0, 40.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cheb2ap(order: usize, stopband_atten_db: f64) -> FilterResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if order > MAX_PROTOTYPE_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_PROTOTYPE_ORDER,
        });
    }
    if !stopband_atten_db.is_finite() || stopband_atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(stopband_atten_db));
    }

    // de = 1 / eps_s = sqrt(10^(Rs/10) - 1)
    let de = (0.1 * stopband_atten_db * LN_10).exp_m1().sqrt();
    let mu = de.asinh() / order as f64;
    let sinh_mu = mu.sinh();
    let cosh_mu = mu.cosh();

    let num_pairs = order / 2;
    let mut poles = Vec::with_capacity(order);
    let mut zeros = Vec::with_capacity(2 * num_pairs);
    let mut gain = 1.0_f64;

    for m in 0..num_pairs {
        let phi = PI * (2 * m + 1) as f64 / (2 * order) as f64;
        let (sin_phi, cos_phi) = phi.sin_cos();

        // Corresponding Chebyshev I pole q -> inversion p = 1 / q* (same sign of the imaginary part).
        let q_re = -sinh_mu * sin_phi;
        let q_im = cosh_mu * cos_phi;
        let q_norm_sq = q_re * q_re + q_im * q_im;
        let p_re = q_re / q_norm_sq;
        let p_im = q_im / q_norm_sq;

        poles.push(Complex64::new(p_re, p_im));
        poles.push(Complex64::new(p_re, -p_im));

        let wz = 1.0 / cos_phi;
        zeros.push(Complex64::new(0.0, wz));
        zeros.push(Complex64::new(0.0, -wz));
        gain *= (p_re * p_re + p_im * p_im) / (wz * wz);
    }

    if order % 2 == 1 {
        let p_real = -1.0 / sinh_mu;
        poles.push(Complex64::new(p_real, 0.0));
        gain *= -p_real;
    }

    if gain == 0.0 {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_PROTOTYPE_ORDER,
        });
    }

    // Normalisation to |H(0)| = 1.0 for even and odd orders.
    AnalogZpk::new(zeros, poles, gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn rejects_invalid_parameters() {
        assert_eq!(cheb2ap(0, 40.0), Err(FilterError::InvalidOrder(0)));
        assert_eq!(
            cheb2ap(MAX_PROTOTYPE_ORDER + 1, 40.0),
            Err(FilterError::OrderTooHigh {
                order: MAX_PROTOTYPE_ORDER + 1,
                max: MAX_PROTOTYPE_ORDER,
            })
        );
        assert!(matches!(
            cheb2ap(4, 0.0),
            Err(FilterError::InvalidStopbandAttenuation(_))
        ));
        assert!(matches!(
            cheb2ap(4, f64::NAN),
            Err(FilterError::InvalidStopbandAttenuation(_))
        ));
    }

    #[test]
    fn chebyshev2_passband_monotonicity_and_stopband_equiripple_hold() {
        for &rs in &[40.0, 60.0, 80.0] {
            for order in 1..=10 {
                let zpk = cheb2ap(order, rs).unwrap();
                assert!(zpk.is_stable());
                assert_eq!(zpk.poles().len(), order);
                assert_eq!(zpk.zeros().len(), 2 * (order / 2));

                assert_abs_diff_eq!(zpk.magnitude_omega(0.0), 1.0, epsilon = 1e-13);
                assert_abs_diff_eq!(zpk.magnitude_db_omega(1.0), -rs, epsilon = 1e-11);

                // Algebraic check for even orders: lim_{w->inf} |H(jw)| = gain = 10^(-Rs/20)
                if order.is_multiple_of(2) {
                    assert_abs_diff_eq!(zpk.gain(), 10.0_f64.powf(-rs / 20.0), epsilon = 1e-12);
                }

                // Passband [0, 1]: monotonically decreasing
                let mut prev = zpk.magnitude_db_omega(0.0);
                for i in 1..=100 {
                    let w = i as f64 / 100.0;
                    let db = zpk.magnitude_db_omega(w);
                    assert!(
                        db <= prev + 1e-12,
                        "Cheb2 not monotonic in the passband (N={order}, Rs={rs}, w={w})"
                    );
                    prev = db;
                }

                // Stopband [1, 50]: consistently <= -Rs dB
                for i in 0..=200 {
                    let w = 1.0 * 50.0_f64.powf(i as f64 / 200.0);
                    let db = zpk.magnitude_db_omega(w);
                    assert!(
                        db <= -rs + 1e-11,
                        "Cheb2 Sperrbereich-Verletzung (N={order}, Rs={rs}, w={w}): {db} dB"
                    );
                }
            }
        }
    }
}
