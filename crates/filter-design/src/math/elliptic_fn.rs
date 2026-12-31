//! Elliptic integrals of the first kind and Jacobi elliptic functions.
//!
//! All functions are parametrized by the **elliptic modulus** $k \in [0, 1)$
//! (not by the parameter $m = k^2$).
//!
//! * Complete integrals $K(k)$ and $K'(k) = K(\sqrt{1 - k^2})$ via the quadratically
//!   convergent arithmetic–geometric mean (AGM).
//! * Incomplete integrals $F(\varphi, k)$ as well as the inverses $\operatorname{asn}(x, k)$
//!   and $\operatorname{asn}(jy, k)$ via Carlson's symmetric integral $R_F(x, y, z)$.
//! * Real and complex Jacobi functions $\operatorname{sn}, \operatorname{cn},
//!   \operatorname{dn}, \operatorname{cd}$ via descending Landen / AGM recursion.

use core::f64::consts::{FRAC_PI_2, PI};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Maximum number of iterations of the AGM recursion.
const MAX_AGM_ITER: usize = 32;

/// Maximum number of iterations for Carlson's symmetric integral $R_F$.
const MAX_RF_ITER: usize = 64;

/// Maximum number of stored AGM stages for the Jacobi functions.
const MAX_JACOBI_STEPS: usize = 24;

/// Values of the real Jacobi elliptic functions at $(u, k)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacobiValues {
    /// $\operatorname{sn}(u, k) = \sin(\operatorname{am}(u, k))$
    pub sn: f64,
    /// $\operatorname{cn}(u, k) = \cos(\operatorname{am}(u, k))$
    pub cn: f64,
    /// $\operatorname{dn}(u, k) = \sqrt{1 - k^2 \operatorname{sn}^2(u, k)}$
    pub dn: f64,
    /// $\operatorname{cd}(u, k) = \operatorname{cn}(u, k) / \operatorname{dn}(u, k)$
    pub cd: f64,
}

/// Values of the complex Jacobi elliptic functions at $(u, k)$ with $u \in \mathbb{C}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexJacobiValues {
    /// $\operatorname{sn}(u, k)$
    pub sn: Complex64,
    /// $\operatorname{cn}(u, k)$
    pub cn: Complex64,
    /// $\operatorname{dn}(u, k)$
    pub dn: Complex64,
    /// $\operatorname{cd}(u, k) = \operatorname{cn}(u, k) / \operatorname{dn}(u, k)$
    pub cd: Complex64,
}

/// Computes the arithmetic–geometric mean $\operatorname{AGM}(a, b)$ for $a, b > 0$.
fn agm(mut a: f64, mut b: f64) -> FilterResult<f64> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(FilterError::ConvergenceFailure {
            context: "AGM (ungültige Startwerte)",
            iterations: 0,
        });
    }

    for _ in 0..MAX_AGM_ITER {
        let c = 0.5 * (a - b);
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        a = next_a;
        b = next_b;
        if c.abs() <= f64::EPSILON * a {
            return Ok(a);
        }
    }

    Err(FilterError::ConvergenceFailure {
        context: "AGM",
        iterations: MAX_AGM_ITER,
    })
}

/// Computes the complete elliptic integral of the first kind $K(k)$ for $k \in [0, 1)$.
///
/// $$K(k) = \int_0^{\pi/2} \frac{d\theta}{\sqrt{1 - k^2 \sin^2\theta}} = \frac{\pi}{2\,\operatorname{AGM}(1, \sqrt{1 - k^2})}$$
///
/// # Arguments
/// * `k` – elliptic modulus, $0 \le k < 1$.
///
/// # Errors
/// Returns [`FilterError::InvalidEllipticModulus`] if `k` is not finite or outside $[0, 1)$.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::ellipk;
///
/// // K(0) = pi / 2
/// assert!((ellipk(0.0)? - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
/// // K(sin 45 deg) = Gamma(1/4)^2 / (4 sqrt(pi))
/// let k = std::f64::consts::FRAC_1_SQRT_2;
/// assert!((ellipk(k)? - 1.854_074_677_301_372).abs() < 1e-13);
/// assert!(ellipk(1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn ellipk(k: f64) -> FilterResult<f64> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    if k == 0.0 {
        return Ok(FRAC_PI_2);
    }
    let b0 = ((1.0 - k) * (1.0 + k)).sqrt();
    if b0 <= 0.0 {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    Ok(FRAC_PI_2 / agm(1.0, b0)?)
}

/// Computes the complementary complete elliptic integral $K'(k) = K(\sqrt{1 - k^2})$
/// for $k \in (0, 1]$.
///
/// Uses the cancellation-free AGM identity directly,
/// $$K'(k) = \frac{\pi}{2\,\operatorname{AGM}(1, k)},$$
/// so that even extremely small moduli such as $k \sim 10^{-8}$ retain full `f64` accuracy.
///
/// # Arguments
/// * `k` – elliptic modulus, $0 < k \le 1$.
///
/// # Errors
/// Returns [`FilterError::InvalidEllipticModulus`] if `k` is not finite or outside $(0, 1]$.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::{ellipk, ellipk_comp};
///
/// // K'(0.6) = K(0.8)
/// assert!((ellipk_comp(0.6)? - ellipk(0.8)?).abs() < 1e-14);
/// // K'(1) = pi / 2
/// assert!((ellipk_comp(1.0)? - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
/// assert!(ellipk_comp(0.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn ellipk_comp(k: f64) -> FilterResult<f64> {
    if !k.is_finite() || k <= 0.0 || k > 1.0 {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    Ok(FRAC_PI_2 / agm(1.0, k)?)
}

/// Computes Carlson's symmetric elliptic integral of the first kind $R_F(x, y, z)$
/// according to DLMF 19.36.1.
///
/// $$R_F(x, y, z) = \frac{1}{2} \int_0^\infty \frac{dt}{\sqrt{(t + x)(t + y)(t + z)}}$$
///
/// Requires finite arguments $x, y, z \ge 0$, of which at most one is equal to `0.0`.
///
/// # Errors
/// Returns [`FilterError::ConvergenceFailure`] for invalid arguments or if the duplication
/// iteration does not converge.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::carlson_rf;
///
/// // R_F(x, x, x) = 1 / sqrt(x)
/// assert!((carlson_rf(4.0, 4.0, 4.0)? - 0.5).abs() < 1e-14);
/// // Negative arguments are rejected.
/// assert!(carlson_rf(-1.0, 1.0, 1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn carlson_rf(mut x: f64, mut y: f64, mut z: f64) -> FilterResult<f64> {
    let invalid = !x.is_finite()
        || !y.is_finite()
        || !z.is_finite()
        || x < 0.0
        || y < 0.0
        || z < 0.0
        || (usize::from(x == 0.0) + usize::from(y == 0.0) + usize::from(z == 0.0)) > 1;
    if invalid {
        return Err(FilterError::ConvergenceFailure {
            context: "Carlson R_F (ungültige Argumente)",
            iterations: 0,
        });
    }

    for _ in 0..MAX_RF_ITER {
        let mu = (x + y + z) / 3.0;
        let xx = 1.0 - x / mu;
        let yy = 1.0 - y / mu;
        let zz = 1.0 - z / mu;

        if xx.abs().max(yy.abs()).max(zz.abs()) < 1e-3 {
            let e2 = xx * yy - zz * zz;
            let e3 = xx * yy * zz;
            let poly = 1.0 - e2 / 10.0 + e3 / 14.0 + (e2 * e2) / 24.0 - 3.0 * e2 * e3 / 44.0;
            return Ok(poly / mu.sqrt());
        }

        let sx = x.sqrt();
        let sy = y.sqrt();
        let sz = z.sqrt();
        let lambda = sx * sy + sy * sz + sz * sx;
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
    }

    Err(FilterError::ConvergenceFailure {
        context: "Carlson R_F",
        iterations: MAX_RF_ITER,
    })
}

/// Computes the incomplete elliptic integral of the first kind $F(\varphi, k)$
/// for finite $\varphi \in \mathbb{R}$ and $k \in [0, 1)$.
///
/// $$F(\varphi, k) = \int_0^{\varphi} \frac{d\theta}{\sqrt{1 - k^2 \sin^2\theta}}$$
///
/// # Arguments
/// * `phi_rad` – amplitude $\varphi$ in radians.
/// * `k` – elliptic modulus, $0 \le k < 1$.
///
/// # Errors
/// * [`FilterError::InvalidEllipticModulus`] if `k` is outside $[0, 1)$.
/// * [`FilterError::ConvergenceFailure`] if `phi_rad` is not finite.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::{ellipk, elliptic_f};
/// use std::f64::consts::{FRAC_PI_2, PI};
///
/// let k = 0.4;
/// // F(pi/2, k) = K(k) and F(pi, k) = 2 K(k)
/// assert!((elliptic_f(FRAC_PI_2, k)? - ellipk(k)?).abs() < 1e-14);
/// assert!((elliptic_f(PI, k)? - 2.0 * ellipk(k)?).abs() < 1e-14);
/// // For k = 0 the integral degenerates to phi.
/// assert_eq!(elliptic_f(0.7, 0.0)?, 0.7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn elliptic_f(phi_rad: f64, k: f64) -> FilterResult<f64> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    if !phi_rad.is_finite() {
        return Err(FilterError::ConvergenceFailure {
            context: "elliptic_f (nicht-endlicher Winkel)",
            iterations: 0,
        });
    }
    if k == 0.0 {
        return Ok(phi_rad);
    }

    // Periodicity reduction: F(m*pi + phi0, k) = 2*m*K(k) + F(phi0, k), phi0 in [-pi/2, pi/2]
    let m = (phi_rad / PI).round();
    let phi0 = phi_rad - m * PI;
    let (s, c) = phi0.sin_cos();
    let rf = carlson_rf(c * c, (1.0 - k * s) * (1.0 + k * s), 1.0)?;
    let base = s * rf;

    if m == 0.0 {
        Ok(base)
    } else {
        Ok(2.0 * m * ellipk(k)? + base)
    }
}

/// Computes the real principal value $u = \operatorname{asn}(x, k) \in [-K(k), K(k)]$
/// such that $\operatorname{sn}(u, k) = x$ for $x \in [-1, 1]$ and $k \in [0, 1)$.
///
/// # Errors
/// * [`FilterError::InvalidEllipticModulus`] if `k` is outside $[0, 1)$.
/// * [`FilterError::ConvergenceFailure`] if $|x| > 1$ or `x` is not finite.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::{jacobi_asn, jacobi_elliptic};
///
/// let (x, k) = (0.6, 0.7);
/// let u = jacobi_asn(x, k)?;
/// // Round trip: sn(asn(x)) = x
/// assert!((jacobi_elliptic(u, k)?.sn - x).abs() < 1e-13);
/// assert!(jacobi_asn(1.5, k).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn jacobi_asn(x: f64, k: f64) -> FilterResult<f64> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    if !x.is_finite() || !(-1.0..=1.0).contains(&x) {
        return Err(FilterError::ConvergenceFailure {
            context: "jacobi_asn (|x| > 1)",
            iterations: 0,
        });
    }
    if k == 0.0 {
        return Ok(x.asin());
    }
    let rf = carlson_rf((1.0 - x) * (1.0 + x), (1.0 - k * x) * (1.0 + k * x), 1.0)?;
    Ok(x * rf)
}

/// Computes the real $v \in \mathbb{R}$ such that $\operatorname{sn}(j v, k) = j y$
/// for any finite $y \in \mathbb{R}$ and $k \in [0, 1)$.
///
/// Uses Jacobi's imaginary transformation in a cancellation-free form:
/// $$s' = \frac{y}{\sqrt{1 + y^2}}, \quad v = s' \cdot R_F\!\left(\frac{1}{1 + y^2}, \frac{1 + k^2 y^2}{1 + y^2}, 1\right).$$
///
/// # Errors
/// * [`FilterError::InvalidEllipticModulus`] if `k` is outside $[0, 1)$.
/// * [`FilterError::ConvergenceFailure`] if `y` is not finite.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::{jacobi_asn_imag, jacobi_elliptic_complex};
/// use num_complex::Complex64;
///
/// let (y, k) = (2.5, 0.6);
/// let v = jacobi_asn_imag(y, k)?;
/// let z = jacobi_elliptic_complex(Complex64::new(0.0, v), k)?;
/// assert!(z.sn.re.abs() < 1e-12);
/// assert!((z.sn.im - y).abs() < 1e-11);
/// // For k = 0: sn(jv) = j sinh(v), hence v = asinh(y).
/// assert!((jacobi_asn_imag(y, 0.0)? - y.asinh()).abs() < 1e-15);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn jacobi_asn_imag(y: f64, k: f64) -> FilterResult<f64> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    if !y.is_finite() {
        return Err(FilterError::ConvergenceFailure {
            context: "jacobi_asn_imag (nicht-endliches Argument)",
            iterations: 0,
        });
    }
    if y == 0.0 {
        return Ok(0.0);
    }
    if k == 0.0 {
        return Ok(y.asinh());
    }

    // Scaled to prevent overflow for very large |y|.
    let inv_hyp = 1.0 / y.hypot(1.0);
    let s_prime = y * inv_hyp;
    let inv_hyp_sq = inv_hyp * inv_hyp;
    let ky_over_hyp = k * s_prime;
    let arg2 = inv_hyp_sq + ky_over_hyp * ky_over_hyp;
    let rf = carlson_rf(inv_hyp_sq, arg2, 1.0)?;
    Ok(s_prime * rf)
}

/// Computes the real Jacobi elliptic functions $(\operatorname{sn}, \operatorname{cn},
/// \operatorname{dn}, \operatorname{cd})$ at $(u, k)$ with $u \in \mathbb{R}$ and $k \in [0, 1)$
/// via the descending AGM recursion (Abramowitz & Stegun 16.4).
///
/// # Errors
/// Returns [`FilterError::InvalidEllipticModulus`] if `k` is outside $[0, 1)$.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::{ellipk, jacobi_elliptic};
///
/// let k = 0.5;
/// // Quarter period: sn(K) = 1, cn(K) = 0, dn(K) = k'
/// let q = jacobi_elliptic(ellipk(k)?, k)?;
/// let kp = (1.0 - k * k).sqrt();
/// assert!((q.sn - 1.0).abs() < 1e-14);
/// assert!(q.cn.abs() < 1e-14);
/// assert!((q.dn - kp).abs() < 1e-14);
/// // Pythagorean identity sn^2 + cn^2 = 1
/// let v = jacobi_elliptic(0.8, k)?;
/// assert!((v.sn * v.sn + v.cn * v.cn - 1.0).abs() < 1e-14);
/// assert!(jacobi_elliptic(0.8, 1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn jacobi_elliptic(u: f64, k: f64) -> FilterResult<JacobiValues> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    let k_prime = ((1.0 - k) * (1.0 + k)).sqrt();
    jacobi_elliptic_with_comp(u, k, k_prime)
}

/// Cancellation-free variant of [`jacobi_elliptic`] taking the complementary modulus
/// $k' = \sqrt{1 - k^2} \in (0, 1]$ explicitly.
///
/// Retains full accuracy even when $k' \lesssim 10^{-8}$ is so small that $k$ rounds to `1.0`
/// in `f64`.
pub(crate) fn jacobi_elliptic_with_comp(
    u: f64,
    k: f64,
    k_prime: f64,
) -> FilterResult<JacobiValues> {
    if !k.is_finite() || !k_prime.is_finite() || !(0.0..=1.0).contains(&k) || k_prime < 0.0 {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    if !u.is_finite() {
        return Err(FilterError::ConvergenceFailure {
            context: "jacobi_elliptic (nicht-endliches u)",
            iterations: 0,
        });
    }
    if k == 0.0 {
        let (sn, cn) = u.sin_cos();
        return Ok(JacobiValues {
            sn,
            cn,
            dn: 1.0,
            cd: cn,
        });
    }
    if k_prime == 0.0 {
        let sn = u.tanh();
        let sech = 1.0 / u.cosh();
        return Ok(JacobiValues {
            sn,
            cn: sech,
            dn: sech,
            cd: 1.0,
        });
    }

    let mut a = [0.0_f64; MAX_JACOBI_STEPS];
    let mut c = [0.0_f64; MAX_JACOBI_STEPS];
    a[0] = 1.0;
    let mut b_curr = k_prime;
    c[0] = k;

    let mut last = 0;
    for n in 0..(MAX_JACOBI_STEPS - 1) {
        if c[n].abs() <= f64::EPSILON * a[n] {
            break;
        }
        let next_a = 0.5 * (a[n] + b_curr);
        let next_b = (a[n] * b_curr).sqrt();
        let next_c = 0.5 * (a[n] - b_curr);
        a[n + 1] = next_a;
        c[n + 1] = next_c;
        b_curr = next_b;
        last = n + 1;
    }

    let mut phi = 2.0_f64.powi(last as i32) * a[last] * u;
    for n in (1..=last).rev() {
        let ratio = ((c[n] / a[n]) * phi.sin()).clamp(-1.0, 1.0);
        phi = 0.5 * (phi + ratio.asin());
    }

    let (sn, cn) = phi.sin_cos();
    // Cancellation-free near sn = ±1, k → 1: dn = sqrt(cn² + k'² · sn²).
    let dn = cn.hypot(k_prime * sn);
    let cd = cn / dn;
    Ok(JacobiValues { sn, cn, dn, cd })
}

/// Computes the complex Jacobi elliptic functions $(\operatorname{sn}, \operatorname{cn},
/// \operatorname{dn}, \operatorname{cd})$ at $(u, k)$ with $u \in \mathbb{C}$ and $k \in [0, 1)$
/// via the addition theorems (Abramowitz & Stegun 16.21).
///
/// # Errors
/// Returns [`FilterError::InvalidEllipticModulus`] if `k` is outside $[0, 1)$.
///
/// # Examples
///
/// ```
/// use filter_design::math::elliptic_fn::jacobi_elliptic_complex;
/// use num_complex::Complex64;
///
/// let k = 0.75;
/// let z = jacobi_elliptic_complex(Complex64::new(0.45, 0.62), k)?;
/// // sn^2 + cn^2 = 1 and dn^2 + k^2 sn^2 = 1
/// let one = z.sn * z.sn + z.cn * z.cn;
/// assert!((one.re - 1.0).abs() < 1e-13 && one.im.abs() < 1e-13);
/// let dn = z.dn * z.dn + Complex64::new(k * k, 0.0) * z.sn * z.sn;
/// assert!((dn.re - 1.0).abs() < 1e-13 && dn.im.abs() < 1e-13);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn jacobi_elliptic_complex(u: Complex64, k: f64) -> FilterResult<ComplexJacobiValues> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    let k_prime = ((1.0 - k) * (1.0 + k)).sqrt();
    jacobi_elliptic_complex_with_comp(u, k, k_prime)
}

/// Cancellation-free variant of [`jacobi_elliptic_complex`] with explicitly given complementary
/// modulus $k' = \sqrt{1 - k^2}$.
pub(crate) fn jacobi_elliptic_complex_with_comp(
    u: Complex64,
    k: f64,
    k_prime: f64,
) -> FilterResult<ComplexJacobiValues> {
    if !k.is_finite() || !k_prime.is_finite() || !(0.0..=1.0).contains(&k) || k_prime < 0.0 {
        return Err(FilterError::InvalidEllipticModulus(k));
    }
    if !u.re.is_finite() || !u.im.is_finite() {
        return Err(FilterError::ConvergenceFailure {
            context: "jacobi_elliptic_complex (nicht-endliches u)",
            iterations: 0,
        });
    }
    if k == 0.0 {
        let sn = u.sin();
        let cn = u.cos();
        return Ok(ComplexJacobiValues {
            sn,
            cn,
            dn: Complex64::new(1.0, 0.0),
            cd: cn,
        });
    }

    let r = jacobi_elliptic_with_comp(u.re, k, k_prime)?;

    // For extremely small moduli k (k' == 1.0 in f64) the Jacobi functions
    // reduce exactly to the hyperbolic functions.
    let (s1, c1, d1) = if k_prime >= 1.0 {
        let sech = 1.0 / u.im.cosh();
        (u.im.tanh(), sech, sech)
    } else {
        let im = jacobi_elliptic_with_comp(u.im, k_prime, k)?;
        (im.sn, im.cn, im.dn)
    };

    let k2 = k * k;
    let denom = c1 * c1 + k2 * r.sn * r.sn * s1 * s1;
    let sn = Complex64::new(r.sn * d1, r.cn * r.dn * s1 * c1) / denom;
    let cn = Complex64::new(r.cn * c1, -r.sn * r.dn * s1 * d1) / denom;
    let dn = Complex64::new(r.dn * c1 * d1, -k2 * r.sn * r.cn * s1) / denom;

    // Cancellation-free representation of cd = cn / dn via k'² = 1 - k²:
    // Im(cn · conj(dn)) proportional zu (k²·cn_r² - dn_r²·d1²) == -k'² · denom.
    // Avoids complete loss of significant digits for k -> 1 (k' <= 1e-8 at high orders).
    let dn_re = r.dn * c1 * d1;
    let dn_im = k2 * r.sn * r.cn * s1;
    let cd_den = dn_re * dn_re + dn_im * dn_im;
    let cd = if cd_den > 0.0 {
        let scale = denom / cd_den;
        let kp2 = k_prime * k_prime;
        Complex64::new(
            scale * (r.cn * r.dn * d1),
            -scale * (kp2 * r.sn * s1 * c1),
        )
    } else {
        cn / dn
    };

    Ok(ComplexJacobiValues { sn, cn, dn, cd })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn complete_elliptic_integrals_match_reference_values() {
        assert_abs_diff_eq!(ellipk(0.0).unwrap(), FRAC_PI_2, epsilon = 1e-15);

        // K(sin(45°)) = Gamma(1/4)^2 / (4 * sqrt(pi)) = 1.8540746773013719...
        let k45 = core::f64::consts::FRAC_1_SQRT_2;
        assert_abs_diff_eq!(ellipk(k45).unwrap(), 1.854_074_677_301_372, epsilon = 1e-14);

        // K(sin(15°)) = 1.5981420021125397...
        let k15 = (PI / 12.0).sin();
        assert_abs_diff_eq!(ellipk(k15).unwrap(), 1.598_142_002_112_54, epsilon = 1e-14);

        // K(0.99) = 3.3566005233611915...
        assert_abs_diff_eq!(ellipk(0.99).unwrap(), 3.356_600_523_361_191_5, epsilon = 1e-13);

        // K'(0.6) == K(0.8)
        assert_abs_diff_eq!(ellipk_comp(0.6).unwrap(), ellipk(0.8).unwrap(), epsilon = 1e-14);

        // Extrem kleiner Modul k = 1e-8: K'(k) ≈ ln(4 / k)
        let k_tiny = 1e-8_f64;
        assert_abs_diff_eq!(
            ellipk_comp(k_tiny).unwrap(),
            (4.0 / k_tiny).ln(),
            epsilon = 1e-13
        );
    }

    #[test]
    fn elliptic_functions_reject_invalid_modulus() {
        assert!(matches!(
            ellipk(-0.1),
            Err(FilterError::InvalidEllipticModulus(_))
        ));
        assert!(matches!(
            ellipk(1.0),
            Err(FilterError::InvalidEllipticModulus(_))
        ));
        assert!(matches!(
            ellipk_comp(0.0),
            Err(FilterError::InvalidEllipticModulus(_))
        ));
        assert!(matches!(
            jacobi_elliptic(0.5, f64::NAN),
            Err(FilterError::InvalidEllipticModulus(_))
        ));
    }

    #[test]
    fn real_jacobi_identities_and_quarter_periods_hold() {
        for &k in &[0.0, 0.25, 0.5, 0.8, 0.99] {
            let cap_k = ellipk(k).unwrap();
            let k_prime = ((1.0 - k) * (1.0 + k)).sqrt();

            // Viertelperiode u = K(k)
            let q = jacobi_elliptic(cap_k, k).unwrap();
            assert_abs_diff_eq!(q.sn, 1.0, epsilon = 1e-14);
            assert_abs_diff_eq!(q.cn, 0.0, epsilon = 1e-14);
            assert_abs_diff_eq!(q.dn, k_prime, epsilon = 1e-14);

            // Identities and 4K periodicity
            for i in -3..=3 {
                let u = i as f64 * 0.37 * cap_k;
                let v = jacobi_elliptic(u, k).unwrap();
                assert_abs_diff_eq!(v.sn * v.sn + v.cn * v.cn, 1.0, epsilon = 1e-14);
                assert_abs_diff_eq!(v.dn * v.dn + k * k * v.sn * v.sn, 1.0, epsilon = 1e-14);
                assert_abs_diff_eq!(v.cd, v.cn / v.dn, epsilon = 1e-14);

                let v_shifted = jacobi_elliptic(u + 4.0 * cap_k, k).unwrap();
                assert_abs_diff_eq!(v_shifted.sn, v.sn, epsilon = 1e-13);
            }
        }
    }

    #[test]
    fn inverse_and_complex_jacobi_identities_hold() {
        for &k in &[0.0, 1e-10, 0.3, 0.75, 0.95] {
            // Reelle Inverse asn(x, k)
            for &x in &[-0.95, -0.5, 0.0, 0.4, 0.9, 1.0] {
                let u = jacobi_asn(x, k).unwrap();
                let round = jacobi_elliptic(u, k).unwrap().sn;
                assert_abs_diff_eq!(round, x, epsilon = 1e-13);
            }

            // Imaginary inverse sn(j*v, k) = j*y
            for &y in &[-5.0, -0.7, 0.0, 0.7, 3.5, 25.0] {
                let v = jacobi_asn_imag(y, k).unwrap();
                let z = jacobi_elliptic_complex(Complex64::new(0.0, v), k).unwrap();
                assert_abs_diff_eq!(z.sn.re, 0.0, epsilon = 1e-13);
                assert_abs_diff_eq!(z.sn.im, y, epsilon = 1e-12);
            }

            // Complex identity sn^2(u, k) + cn^2(u, k) = 1
            let u = Complex64::new(0.45, 0.62);
            let z = jacobi_elliptic_complex(u, k).unwrap();
            let one = z.sn * z.sn + z.cn * z.cn;
            assert_abs_diff_eq!(one.re, 1.0, epsilon = 1e-13);
            assert_abs_diff_eq!(one.im, 0.0, epsilon = 1e-13);
            let dn_sq = z.dn * z.dn + Complex64::new(k * k, 0.0) * z.sn * z.sn;
            assert_abs_diff_eq!(dn_sq.re, 1.0, epsilon = 1e-13);
            assert_abs_diff_eq!(dn_sq.im, 0.0, epsilon = 1e-13);
        }
    }

    #[test]
    fn incomplete_elliptic_f_matches_complete_integral() {
        for &k in &[0.0, 0.4, 0.85] {
            let cap_k = ellipk(k).unwrap();
            assert_abs_diff_eq!(elliptic_f(FRAC_PI_2, k).unwrap(), cap_k, epsilon = 1e-14);
            assert_abs_diff_eq!(elliptic_f(PI, k).unwrap(), 2.0 * cap_k, epsilon = 1e-14);
        }
    }
}
