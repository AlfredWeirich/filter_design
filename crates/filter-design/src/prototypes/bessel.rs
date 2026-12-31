//! Normalised analogue Bessel-Thomson lowpass prototype (maximally flat group delay).

use core::f64::consts::{FRAC_1_SQRT_2, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::math::poly::enforce_conjugate_symmetry;
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::BesselNorm;
use crate::zpk::AnalogZpk;

/// Maximum supported order for Bessel-Thomson prototypes.
pub const MAX_BESSEL_ORDER: usize = 24;

/// Creates a normalised analogue Bessel-Thomson lowpass prototype of order `order`
/// using the selected normalisation convention [`BesselNorm`].
///
/// The denominator polynomial is the reverse Bessel polynomial $\theta_N(s)$:
/// $$\theta_0(s) = 1, \quad \theta_1(s) = s + 1, \quad \theta_k(s) = (2k - 1)\theta_{k-1}(s) + s^2 \theta_{k-2}(s).$$
///
/// All $N$ poles are found with the Aberth-Ehrlich method and scaled according to `norm`.
/// The DC gain is exactly $|H(0)| = 1$.
///
/// # Examples
///
/// ```
/// use filter_design::{BesselNorm, besselap};
///
/// let h = besselap(4, BesselNorm::Cutoff3dB)?;
/// assert!(h.is_stable());
/// assert!((h.magnitude_omega(1.0) - 0.5_f64.sqrt()).abs() < 1e-6);
/// // Thomson normalisation: unit group delay at DC.
/// let g = besselap(4, BesselNorm::GroupDelay)?;
/// assert!((g.group_delay_omega(0.0) - 1.0).abs() < 1e-6);
/// assert!(besselap(0, BesselNorm::Phase).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

    let mut poles = reverse_bessel_roots_dd(order)?;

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

/// 106-bit double-double number (`hi + lo`) for high-precision Bessel root finding.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

impl Dd {
    const ZERO: Self = Self(0.0, 0.0);
    const ONE: Self = Self(1.0, 0.0);
}

#[derive(Clone, Copy, Debug)]
struct ComplexDd {
    re: Dd,
    im: Dd,
}

impl ComplexDd {
    const ZERO: Self = Self {
        re: Dd::ZERO,
        im: Dd::ZERO,
    };
    const ONE: Self = Self {
        re: Dd::ONE,
        im: Dd::ZERO,
    };
}

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    Dd(s, e)
}

#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    Dd(p, a.mul_add(b, -p))
}

#[inline]
fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.0, b.0);
    two_sum(s.0, s.1 + a.1 + b.1)
}

#[inline]
fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, Dd(-b.0, -b.1))
}

#[inline]
fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.0, b.0);
    two_sum(p.0, p.1 + a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    let p = two_prod(a.0, b);
    two_sum(p.0, p.1 + a.1 * b)
}

#[inline]
fn dd_div(a: Dd, b: Dd) -> Dd {
    let q1 = a.0 / b.0;
    let r1 = dd_sub(a, dd_mul_f64(b, q1));
    let q2 = r1.0 / b.0;
    let r2 = dd_sub(r1, dd_mul_f64(b, q2));
    let q3 = r2.0 / b.0;
    let s = two_sum(q1, q2);
    two_sum(s.0, s.1 + q3)
}

#[inline]
fn cdd_add(a: ComplexDd, b: ComplexDd) -> ComplexDd {
    ComplexDd {
        re: dd_add(a.re, b.re),
        im: dd_add(a.im, b.im),
    }
}

#[inline]
fn cdd_sub(a: ComplexDd, b: ComplexDd) -> ComplexDd {
    ComplexDd {
        re: dd_sub(a.re, b.re),
        im: dd_sub(a.im, b.im),
    }
}

#[inline]
fn cdd_mul(a: ComplexDd, b: ComplexDd) -> ComplexDd {
    ComplexDd {
        re: dd_sub(dd_mul(a.re, b.re), dd_mul(a.im, b.im)),
        im: dd_add(dd_mul(a.re, b.im), dd_mul(a.im, b.re)),
    }
}

#[inline]
fn cdd_div(a: ComplexDd, b: ComplexDd) -> ComplexDd {
    let den = dd_add(dd_mul(b.re, b.re), dd_mul(b.im, b.im));
    ComplexDd {
        re: dd_div(dd_add(dd_mul(a.re, b.re), dd_mul(a.im, b.im)), den),
        im: dd_div(dd_sub(dd_mul(a.im, b.re), dd_mul(a.re, b.im)), den),
    }
}

/// Computes the roots of the reverse Bessel polynomial $\theta_N(s)$ with the Aberth-Ehrlich method
/// in 106-bit double-double arithmetic (compensating the monomial condition number up to $N = 24$).
fn reverse_bessel_roots_dd(order: usize) -> FilterResult<Vec<Complex64>> {
    const MAX_DD_ITER: usize = 128;

    if order == 1 {
        return Ok(vec![Complex64::new(-1.0, 0.0)]);
    }

    // Recursive construction of theta_N(s) in double-double.
    let mut p_prev2 = vec![Dd::ONE];
    let mut p_prev1 = vec![Dd::ONE, Dd::ONE];
    for k in 2..=order {
        let c = (2 * k - 1) as f64;
        let mut next = vec![Dd::ZERO; k + 1];
        for (dst, &v) in next.iter_mut().zip(p_prev1.iter()) {
            *dst = dd_add(*dst, dd_mul_f64(v, c));
        }
        for (dst, &v) in next[2..].iter_mut().zip(p_prev2.iter()) {
            *dst = dd_add(*dst, v);
        }
        p_prev2 = p_prev1;
        p_prev1 = next;
    }
    let coeffs = p_prev1;

    // Geometric scaling s = R * w.
    let r_dd = Dd(coeffs[0].0.powf(1.0 / order as f64), 0.0);
    let mut scaled = vec![Dd::ZERO; order + 1];
    let mut pow_r = Dd::ONE;
    for k in (0..=order).rev() {
        scaled[k] = dd_div(coeffs[k], pow_r);
        pow_r = dd_mul(pow_r, r_dd);
    }
    scaled[order] = Dd::ONE;

    // Asymmetric initialisation on a circle outside the unit circle.
    let init_r = 1.0 + 1.0 / order as f64;
    let mut w: Vec<ComplexDd> = (0..order)
        .map(|k| {
            let angle = TAU * k as f64 / order as f64 + 0.137_654;
            ComplexDd {
                re: Dd(init_r * angle.cos(), 0.0),
                im: Dd(init_r * angle.sin(), 0.0),
            }
        })
        .collect();

    let mut converged = false;
    for _ in 0..MAX_DD_ITER {
        let mut max_step = 0.0_f64;
        for i in 0..order {
            let wi = w[i];
            let mut p = ComplexDd {
                re: scaled[order],
                im: Dd::ZERO,
            };
            let mut dp = ComplexDd::ZERO;
            for &ck in scaled[..order].iter().rev() {
                dp = cdd_add(cdd_mul(dp, wi), p);
                let pw = cdd_mul(p, wi);
                p = ComplexDd {
                    re: dd_add(pw.re, ck),
                    im: pw.im,
                };
            }
            if p.re.0 == 0.0 && p.im.0 == 0.0 {
                continue;
            }
            let ratio = cdd_div(p, dp);
            let mut sum = ComplexDd::ZERO;
            for (j, &wj) in w.iter().enumerate() {
                if j != i {
                    let diff = cdd_sub(wi, wj);
                    if diff.re.0 != 0.0 || diff.im.0 != 0.0 {
                        sum = cdd_add(sum, cdd_div(ComplexDd::ONE, diff));
                    }
                }
            }
            let step = cdd_div(ratio, cdd_sub(ComplexDd::ONE, cdd_mul(ratio, sum)));
            w[i] = cdd_sub(wi, step);
            let step_norm = step.re.0.hypot(step.im.0);
            if step_norm > max_step {
                max_step = step_norm;
            }
        }
        if max_step < 1e-18 {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(FilterError::ConvergenceFailure {
            context: "Bessel Double-Double Aberth-Ehrlich",
            iterations: MAX_DD_ITER,
        });
    }

    let mut roots: Vec<Complex64> = w
        .into_iter()
        .map(|wi| Complex64::new(dd_mul(wi.re, r_dd).0, dd_mul(wi.im, r_dd).0))
        .collect();
    enforce_conjugate_symmetry(&mut roots);
    Ok(roots)
}

/// Computes $\prod_k (-p_k)$ as the real DC gain factor.
fn real_product_neg_poles(poles: &[Complex64]) -> f64 {
    poles
        .iter()
        .fold(Complex64::new(1.0, 0.0), |acc, &p| acc * (-p))
        .re
}

/// Determines the -3.01 dB corner frequency $\Omega_{3\text{dB}}$ of `raw_zpk` by bisection.
fn find_3db_frequency(raw_zpk: &AnalogZpk) -> FilterResult<f64> {
    let mut lo = 0.0_f64;
    let mut hi = ((2 * raw_zpk.poles().len()) as f64).sqrt().max(2.0);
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
            // 1. GroupDelay normalisation: tau_g(0) = 1 s, |H(0)| = 1
            let gd = besselap(order, BesselNorm::GroupDelay).unwrap();
            assert!(gd.is_stable());
            assert_abs_diff_eq!(gd.magnitude_omega(0.0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(gd.group_delay_omega(0.0), 1.0, epsilon = 1e-12);
            if order >= 4 {
                assert!(
                    (gd.group_delay_omega(0.3) - 1.0).abs() < 1e-4,
                    "Bessel group delay not flat at order {order}"
                );
            }

            // 2. Cutoff3dB normalisation: |H(j*1)| = 1/sqrt(2)
            let c3 = besselap(order, BesselNorm::Cutoff3dB).unwrap();
            assert!(c3.is_stable());
            assert_abs_diff_eq!(c3.magnitude_omega(0.0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(c3.magnitude_omega(1.0), FRAC_1_SQRT_2, epsilon = 1e-12);

            // 3. Phase normalisation: product of pole magnitudes = 1 (gain = 1)
            let ph = besselap(order, BesselNorm::Phase).unwrap();
            assert!(ph.is_stable());
            assert_abs_diff_eq!(ph.gain(), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(ph.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
        }

        // All three normalisations over the entire supported order range 1..=MAX_BESSEL_ORDER.
        for order in 1..=MAX_BESSEL_ORDER {
            let gd = besselap(order, BesselNorm::GroupDelay).unwrap();
            assert!(gd.is_stable());
            assert_abs_diff_eq!(gd.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(gd.group_delay_omega(0.0), 1.0, epsilon = 1e-11);

            let c3 = besselap(order, BesselNorm::Cutoff3dB).unwrap();
            assert!(c3.is_stable());
            assert_abs_diff_eq!(c3.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(c3.magnitude_omega(1.0), FRAC_1_SQRT_2, epsilon = 1e-11);

            let ph = besselap(order, BesselNorm::Phase).unwrap();
            assert!(ph.is_stable());
            assert_abs_diff_eq!(ph.gain(), 1.0, epsilon = 1e-11);
            assert_abs_diff_eq!(ph.magnitude_omega(0.0), 1.0, epsilon = 1e-11);
        }
    }
}
