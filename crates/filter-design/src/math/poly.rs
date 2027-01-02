//! Real univariate polynomials, Euclidean division and simultaneous complex root finding
//! (Aberth–Ehrlich).
//!
//! Coefficients are stored in ascending order of powers:
//! $$P(s) = c_0 + c_1 s + c_2 s^2 + \dots + c_n s^n \quad \Longleftrightarrow \quad \texttt{coeffs} = [c_0, c_1, \dots, c_n].$$

use core::f64::consts::TAU;
use core::ops::{Add, Mul, Sub};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Maximum number of iterations of the Aberth–Ehrlich root finder.
const MAX_ABERTH_ITER: usize = 500;

/// Real univariate polynomial in ascending power representation.
///
/// The coefficient vector never carries leading zeros; the zero polynomial is stored as `[0.0]`.
///
/// # Examples
///
/// ```
/// use filter_design::math::poly::Poly;
///
/// // P(s) = 1 + 2 s + 3 s^2
/// let p = Poly::new(vec![1.0, 2.0, 3.0]);
/// assert_eq!(p.degree(), 2);
/// assert_eq!(p.eval(1.0), 6.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "PolySerde", into = "PolySerde"))]
pub struct Poly {
    /// Coefficients `[c_0, c_1, ..., c_n]` without leading zeros (zero polynomial: `[0.0]`).
    coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct PolySerde {
    coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<Poly> for PolySerde {
    fn from(p: Poly) -> Self {
        Self { coeffs: p.coeffs }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<PolySerde> for Poly {
    type Error = FilterError;

    fn try_from(p: PolySerde) -> Result<Self, Self::Error> {
        Self::try_new(p.coeffs)
    }
}

impl Poly {
    /// Creates a polynomial from ascending coefficients and strips leading zeros.
    ///
    /// An empty vector is interpreted as the zero polynomial `[0.0]`.
    ///
    /// # Arguments
    /// * `coeffs` – coefficients `[c_0, c_1, ..., c_n]` in ascending order of powers.
    ///
    /// # Returns
    /// The normalized polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let p = Poly::new(vec![1.0, 2.0, 0.0, 0.0]);
    /// assert_eq!(p.coeffs(), &[1.0, 2.0]);
    /// assert_eq!(p.degree(), 1);
    /// assert!(Poly::new(vec![]).is_zero());
    /// ```
    pub fn new(mut coeffs: Vec<f64>) -> Self {
        while coeffs.len() > 1 && coeffs.last().is_some_and(|&c| c == 0.0) {
            coeffs.pop();
        }
        if coeffs.is_empty() {
            coeffs.push(0.0);
        }
        Self { coeffs }
    }

    /// Creates a validated polynomial from ascending coefficients, rejecting non-finite values.
    ///
    /// An empty vector is interpreted as the zero polynomial `[0.0]`. Leading zeros are stripped.
    ///
    /// # Arguments
    /// * `coeffs` – coefficients `[c_0, c_1, ..., c_n]` in ascending order of powers.
    ///
    /// # Returns
    /// The normalized polynomial.
    ///
    /// # Errors
    /// Returns [`FilterError::InvalidCoefficients`] if any coefficient is `NaN` or `±Inf`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let p = Poly::try_new(vec![1.0, 2.0, 0.0])?;
    /// assert_eq!(p.coeffs(), &[1.0, 2.0]);
    /// assert!(Poly::try_new(vec![1.0, f64::NAN]).is_err());
    /// assert!(Poly::try_new(vec![f64::INFINITY]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_new(coeffs: Vec<f64>) -> FilterResult<Self> {
        if !coeffs.iter().all(|c| c.is_finite()) {
            return Err(FilterError::InvalidCoefficients {
                context: "Poly::try_new: coefficients must be finite",
            });
        }
        Ok(Self::new(coeffs))
    }

    /// The zero polynomial $P(s) = 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let z = Poly::zero();
    /// assert!(z.is_zero());
    /// assert_eq!(z.eval(3.0), 0.0);
    /// ```
    pub fn zero() -> Self {
        Self { coeffs: vec![0.0] }
    }

    /// The constant unit polynomial $P(s) = 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let one = Poly::one();
    /// assert_eq!(one.coeffs(), &[1.0]);
    /// assert_eq!(one.eval(42.0), 1.0);
    /// ```
    pub fn one() -> Self {
        Self { coeffs: vec![1.0] }
    }

    /// Creates the monomial $c \cdot s^{\text{degree}}$.
    ///
    /// A zero coefficient yields the zero polynomial.
    ///
    /// # Arguments
    /// * `coeff` – the coefficient $c$.
    /// * `degree` – the exponent of $s$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let m = Poly::monomial(3.0, 2);
    /// assert_eq!(m.coeffs(), &[0.0, 0.0, 3.0]);
    /// assert!(Poly::monomial(0.0, 5).is_zero());
    /// ```
    pub fn monomial(coeff: f64, degree: usize) -> Self {
        if coeff == 0.0 {
            return Self::zero();
        }
        let mut coeffs = vec![0.0; degree + 1];
        coeffs[degree] = coeff;
        Self { coeffs }
    }

    /// Builds the monic polynomial $\prod_k (s - r_k)$ from real roots.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// // (s - 1)(s - 2) = 2 - 3 s + s^2
    /// let p = Poly::from_roots_real(&[1.0, 2.0]);
    /// assert_eq!(p.coeffs(), &[2.0, -3.0, 1.0]);
    /// ```
    pub fn from_roots_real(roots: &[f64]) -> Self {
        let mut p = Self::one();
        for &r in roots {
            p = p.mul(&Self::new(vec![-r, 1.0]));
        }
        p
    }

    /// Builds the monic real polynomial $\prod_k (s - r_k)$ from a conjugate-symmetric set of
    /// complex roots (e.g. left-half-plane poles).
    ///
    /// For exactly symmetric pairs the imaginary parts vanish up to rounding errors and are
    /// discarded.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    /// use num_complex::Complex64;
    ///
    /// // (s + 1 - j)(s + 1 + j) = s^2 + 2 s + 2
    /// let p = Poly::from_roots_symmetric(&[Complex64::new(-1.0, 1.0), Complex64::new(-1.0, -1.0)]);
    /// assert_eq!(p.coeffs(), &[2.0, 2.0, 1.0]);
    /// ```
    pub fn from_roots_symmetric(roots: &[Complex64]) -> Self {
        let mut coeffs = vec![Complex64::new(1.0, 0.0)];
        for &r in roots {
            let mut next = vec![Complex64::new(0.0, 0.0); coeffs.len() + 1];
            for (i, &c) in coeffs.iter().enumerate() {
                next[i] -= c * r;
                next[i + 1] += c;
            }
            coeffs = next;
        }
        Self::new(coeffs.into_iter().map(|c| c.re).collect())
    }

    /// Read-only view of the coefficients in ascending order.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let p = Poly::new(vec![1.0, 2.0]);
    /// assert_eq!(p.coeffs(), &[1.0, 2.0]);
    /// ```
    #[inline]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs
    }

    /// Degree of the polynomial (`0` for constants including the zero polynomial).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// assert_eq!(Poly::new(vec![1.0, 0.0, 4.0]).degree(), 2);
    /// assert_eq!(Poly::zero().degree(), 0);
    /// ```
    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len() - 1
    }

    /// Returns `true` if the polynomial is identically zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// assert!(Poly::zero().is_zero());
    /// assert!(!Poly::one().is_zero());
    /// ```
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.len() == 1 && self.coeffs[0] == 0.0
    }

    /// Leading coefficient $c_n$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// assert_eq!(Poly::new(vec![1.0, 2.0, 5.0]).leading_coeff(), 5.0);
    /// ```
    #[inline]
    pub fn leading_coeff(&self) -> f64 {
        self.coeffs[self.degree()]
    }

    /// Evaluates $P(x)$ using Horner's scheme.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let p = Poly::new(vec![1.0, 2.0, 3.0]);
    /// assert_eq!(p.eval(2.0), 17.0); // 1 + 4 + 12
    /// ```
    pub fn eval(&self, x: f64) -> f64 {
        let mut acc = 0.0;
        for &c in self.coeffs.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    /// Evaluates $P(z)$ for complex $z \in \mathbb{C}$ using Horner's scheme.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    /// use num_complex::Complex64;
    ///
    /// // P(s) = s^2 + 1 has the root s = j.
    /// let p = Poly::new(vec![1.0, 0.0, 1.0]);
    /// let v = p.eval_complex(Complex64::new(0.0, 1.0));
    /// assert!(v.norm() < 1e-15);
    /// ```
    pub fn eval_complex(&self, z: Complex64) -> Complex64 {
        let mut acc = Complex64::new(0.0, 0.0);
        for &c in self.coeffs.iter().rev() {
            acc = acc * z + c;
        }
        acc
    }

    /// Evaluates $(P(z), P'(z))$ simultaneously using Horner's scheme.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    /// use num_complex::Complex64;
    ///
    /// // P(s) = 1 + 2 s + 3 s^2, P'(s) = 2 + 6 s
    /// let p = Poly::new(vec![1.0, 2.0, 3.0]);
    /// let (v, dv) = p.eval_with_deriv_complex(Complex64::new(1.0, 0.0));
    /// assert!((v.re - 6.0).abs() < 1e-14 && v.im.abs() < 1e-14);
    /// assert!((dv.re - 8.0).abs() < 1e-14 && dv.im.abs() < 1e-14);
    /// ```
    pub fn eval_with_deriv_complex(&self, z: Complex64) -> (Complex64, Complex64) {
        let n = self.degree();
        let mut p = Complex64::new(self.coeffs[n], 0.0);
        let mut dp = Complex64::new(0.0, 0.0);
        for &c in self.coeffs[..n].iter().rev() {
            dp = dp * z + p;
            p = p * z + c;
        }
        (p, dp)
    }

    /// Scales all coefficients by a real factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let p = Poly::new(vec![1.0, 2.0]).scale(3.0);
    /// assert_eq!(p.coeffs(), &[3.0, 6.0]);
    /// assert!(p.scale(0.0).is_zero());
    /// ```
    pub fn scale(&self, factor: f64) -> Self {
        Self::new(self.coeffs.iter().map(|&c| c * factor).collect())
    }

    /// Computes the formal derivative $P'(s)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let d = Poly::new(vec![1.0, 2.0, 3.0]).derivative();
    /// assert_eq!(d.coeffs(), &[2.0, 6.0]);
    /// assert!(Poly::one().derivative().is_zero());
    /// ```
    pub fn derivative(&self) -> Self {
        if self.coeffs.len() <= 1 {
            return Self::zero();
        }
        let coeffs = self.coeffs[1..]
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (i + 1) as f64)
            .collect();
        Self::new(coeffs)
    }

    /// Splits $P(s) = E(s) + O(s)$ into its even part $E(s)$ and odd part $O(s)$.
    ///
    /// # Returns
    /// The tuple `(even, odd)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// let (even, odd) = Poly::new(vec![1.0, 2.0, 3.0, 4.0]).even_odd_parts();
    /// assert_eq!(even.coeffs(), &[1.0, 0.0, 3.0]);
    /// assert_eq!(odd.coeffs(), &[0.0, 2.0, 0.0, 4.0]);
    /// ```
    pub fn even_odd_parts(&self) -> (Self, Self) {
        let mut even = vec![0.0; self.coeffs.len()];
        let mut odd = vec![0.0; self.coeffs.len()];
        for (i, &c) in self.coeffs.iter().enumerate() {
            if i % 2 == 0 {
                even[i] = c;
            } else {
                odd[i] = c;
            }
        }
        (Self::new(even), Self::new(odd))
    }

    /// Performs Euclidean polynomial division `self = q * divisor + r`.
    ///
    /// Returns `(q, r)` and removes tiny cancellation residues
    /// $< 10^{-13} \cdot \|P\|_\infty$ at the leading end of `r`.
    ///
    /// # Arguments
    /// * `divisor` – the divisor polynomial.
    ///
    /// # Errors
    /// Returns [`FilterError::DegeneratePolynomial`] if `divisor` is the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// // (s^2 - 1) / (s - 1) = s + 1 remainder 0
    /// let a = Poly::new(vec![-1.0, 0.0, 1.0]);
    /// let b = Poly::new(vec![-1.0, 1.0]);
    /// let (q, r) = a.div_rem(&b)?;
    /// assert_eq!(q.coeffs(), &[1.0, 1.0]);
    /// assert!(r.is_zero());
    /// assert!(a.div_rem(&Poly::zero()).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn div_rem(&self, divisor: &Self) -> FilterResult<(Self, Self)> {
        if divisor.is_zero() {
            return Err(FilterError::DegeneratePolynomial {
                context: "Polynomdivision durch Nullpolynom",
            });
        }

        let div_deg = divisor.degree();
        let div_lead = divisor.leading_coeff();
        let mut rem = self.coeffs.clone();

        if self.degree() < div_deg {
            return Ok((Self::zero(), Self::new(rem)));
        }

        let quot_len = self.degree() - div_deg + 1;
        let mut quot = vec![0.0; quot_len];
        // Track per-coefficient accumulated magnitudes so frequency-scaled polynomials
        // (e.g. (s + 1e4)^4) never drop valid high-degree terms during Euclidean reduction.
        let mut scale: Vec<f64> = rem.iter().map(|c| c.abs()).collect();

        for k in (0..quot_len).rev() {
            let lead = rem[k + div_deg];
            let q = lead / div_lead;
            quot[k] = q;
            rem[k + div_deg] = 0.0;
            for (j, &dc) in divisor.coeffs[..div_deg].iter().enumerate() {
                let prod = q * dc;
                rem[k + j] -= prod;
                scale[k + j] += prod.abs();
            }
        }

        while rem.len() > 1 {
            let idx = rem.len() - 1;
            if rem[idx].abs() <= 32.0 * f64::EPSILON * scale[idx] {
                rem.pop();
            } else {
                break;
            }
        }

        Ok((Self::new(quot), Self::new(rem)))
    }

    /// Computes all complex roots of `self` by simultaneous **Aberth–Ehrlich iteration**,
    /// including automatic geometric scaling and preservation of complex-conjugate symmetry.
    ///
    /// Exact roots at `s = 0` are split off first and reported with their multiplicity.
    ///
    /// # Returns
    /// A vector with `degree()` roots (counted with multiplicity).
    ///
    /// # Errors
    /// * [`FilterError::DegeneratePolynomial`] for the zero polynomial or non-finite coefficients.
    /// * [`FilterError::ConvergenceFailure`] if the iteration does not converge.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::math::poly::Poly;
    ///
    /// // (s + 1)(s + 2)(s^2 + 2 s + 5)
    /// let p = Poly::from_roots_real(&[-1.0, -2.0]);
    /// let q = Poly::new(vec![5.0, 2.0, 1.0]);
    /// let p = &p * &q;
    /// let roots = p.roots()?;
    /// assert_eq!(roots.len(), 4);
    /// for r in &roots {
    ///     assert!(p.eval_complex(*r).norm() < 1e-9);
    ///     assert!(r.re < 0.0);
    /// }
    /// assert!(Poly::zero().roots().is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn roots(&self) -> FilterResult<Vec<Complex64>> {
        if self.is_zero() {
            return Err(FilterError::DegeneratePolynomial {
                context: "Nullpolynom hat unendlich viele Nullstellen",
            });
        }
        if self.coeffs.iter().any(|c| !c.is_finite()) {
            return Err(FilterError::DegeneratePolynomial {
                context: "Polynom enthält nicht-endliche Koeffizienten",
            });
        }

        let mut roots = Vec::with_capacity(self.degree());

        // 1. Split off exact roots at s = 0.
        let mut zero_count = 0;
        while zero_count < self.coeffs.len() && self.coeffs[zero_count] == 0.0 {
            zero_count += 1;
        }
        for _ in 0..zero_count {
            roots.push(Complex64::new(0.0, 0.0));
        }

        let reduced = &self.coeffs[zero_count..];
        let n = reduced.len() - 1;
        match n {
            0 => return Ok(roots),
            1 => {
                roots.push(Complex64::new(-reduced[0] / reduced[1], 0.0));
                return Ok(roots);
            }
            2 => {
                let (c, b, a) = (reduced[0], reduced[1], reduced[2]);
                let disc = b * b - 4.0 * a * c;
                if disc >= 0.0 {
                    let s = disc.sqrt();
                    let q = -0.5 * (b + b.signum() * s);
                    let r1 = if q != 0.0 { q / a } else { 0.0 };
                    let r2 = if q != 0.0 { c / q } else { -b / a };
                    roots.push(Complex64::new(r1, 0.0));
                    roots.push(Complex64::new(r2, 0.0));
                } else {
                    let re = -b / (2.0 * a);
                    let im = (-disc).sqrt() / (2.0 * a).abs();
                    roots.push(Complex64::new(re, im));
                    roots.push(Complex64::new(re, -im));
                }
                return Ok(roots);
            }
            _ => {}
        }

        // 2. Normalization and log-domain geometric scaling s = R * w to avoid overflow/underflow.
        let lead = reduced[n];
        let mut scale_r = if reduced[0] != 0.0 && lead != 0.0 {
            let ln_r = ((reduced[0].abs().ln() - lead.abs().ln()) / (n as f64)).clamp(-300.0, 300.0);
            let r = ln_r.exp();
            if r.is_finite() && r > 0.0 { r } else { 1.0 }
        } else {
            1.0
        };

        let mut scaled = vec![0.0_f64; n + 1];
        let mut scaling_ok = true;
        let mut inv_pow = 1.0_f64;
        for k in (0..=n).rev() {
            let val = (reduced[k] / lead) * inv_pow;
            if !val.is_finite() || (reduced[k] != 0.0 && val == 0.0) {
                scaling_ok = false;
                break;
            }
            scaled[k] = val;
            inv_pow /= scale_r;
        }
        if !scaling_ok {
            scale_r = 1.0;
            for k in 0..=n {
                scaled[k] = reduced[k] / lead;
            }
        }
        scaled[n] = 1.0;

        let scaled_poly = Self::new(scaled.clone());

        // 3. Asymmetric initialization on a circle outside the unit circle.
        let init_r = 1.0 + 1.0 / n as f64;
        let mut w: Vec<Complex64> = (0..n)
            .map(|k| {
                let angle = TAU * k as f64 / n as f64 + 0.137_654;
                Complex64::from_polar(init_r, angle)
            })
            .collect();

        // 4. Aberth-Ehrlich-Iteration.
        let mut converged = false;
        let eps_bound = 8.0 * (n as f64 + 1.0) * f64::EPSILON;
        for _ in 0..MAX_ABERTH_ITER {
            let mut all_done = true;

            for i in 0..n {
                let wi = w[i];
                let (p, dp) = eval_with_deriv_slice(&scaled, wi);
                let bound = eval_error_bound(&scaled, wi.norm());

                if p.norm() <= eps_bound * bound {
                    continue;
                }

                let dp_safe = if dp.norm_sqr() == 0.0 {
                    Complex64::new(1e-12, 1e-12)
                } else {
                    dp
                };
                let ratio = p / dp_safe;

                let mut sum = Complex64::new(0.0, 0.0);
                for (j, &wj) in w.iter().enumerate() {
                    if j != i {
                        let diff = wi - wj;
                        if diff.norm_sqr() > 0.0 {
                            sum += Complex64::new(1.0, 0.0) / diff;
                        }
                    }
                }

                let denom = Complex64::new(1.0, 0.0) - ratio * sum;
                let step = if denom.norm_sqr() > 0.0 {
                    ratio / denom
                } else {
                    ratio
                };

                if step.is_finite() {
                    w[i] -= step;
                }

                if !(step.norm() <= f64::EPSILON * wi.norm() && p.norm() <= 1e-9 * bound) {
                    all_done = false;
                }
            }

            if all_done {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(FilterError::ConvergenceFailure {
                context: "Aberth-Ehrlich Polynomwurzelsuche",
                iterations: MAX_ABERTH_ITER,
            });
        }

        // 5. Monotonicity-safeguarded Newton polishing on the scaled polynomial and back-scaling.
        enforce_conjugate_symmetry(&mut w);
        for wi in &mut w {
            if wi.im == 0.0 {
                let mut r = wi.re;
                let (mut cur_p, mut cur_dp) =
                    scaled_poly.eval_with_deriv_complex(Complex64::new(r, 0.0));
                for _ in 0..4 {
                    if cur_dp.re == 0.0 {
                        break;
                    }
                    let next = r - cur_p.re / cur_dp.re;
                    if !next.is_finite() {
                        break;
                    }
                    let (next_p, next_dp) =
                        scaled_poly.eval_with_deriv_complex(Complex64::new(next, 0.0));
                    if next_p.re.abs() < cur_p.re.abs() {
                        r = next;
                        cur_p = next_p;
                        cur_dp = next_dp;
                    } else {
                        break;
                    }
                }
                *wi = Complex64::new(r * scale_r, 0.0);
            } else {
                let mut z = *wi;
                let (mut cur_p, mut cur_dp) = scaled_poly.eval_with_deriv_complex(z);
                for _ in 0..4 {
                    if cur_dp.norm_sqr() == 0.0 {
                        break;
                    }
                    let next = z - cur_p / cur_dp;
                    if !next.is_finite() {
                        break;
                    }
                    let (next_p, next_dp) = scaled_poly.eval_with_deriv_complex(next);
                    if next_p.norm() < cur_p.norm() {
                        z = next;
                        cur_p = next_p;
                        cur_dp = next_dp;
                    } else {
                        break;
                    }
                }
                *wi = z * scale_r;
            }
        }

        enforce_conjugate_symmetry(&mut w);
        roots.extend(w);
        Ok(roots)
    }
}

/// Horner evaluation of $(P(z), P'(z))$ directly on a coefficient slice.
fn eval_with_deriv_slice(coeffs: &[f64], z: Complex64) -> (Complex64, Complex64) {
    let last = coeffs.len() - 1;
    let mut p = Complex64::new(coeffs[last], 0.0);
    let mut dp = Complex64::new(0.0, 0.0);
    for &c in coeffs[..last].iter().rev() {
        dp = dp * z + p;
        p = p * z + c;
    }
    (p, dp)
}

/// Computes the Horner rounding-error bound $\sum_{k=0}^n |c_k| |z|^k$.
fn eval_error_bound(coeffs: &[f64], abs_z: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * abs_z + c.abs();
    }
    acc.max(f64::MIN_POSITIVE)
}

/// Rounds tiny imaginary parts to `0.0` and enforces exact conjugate symmetry.
pub(crate) fn enforce_conjugate_symmetry(roots: &mut [Complex64]) {
    let mut pos: Vec<usize> = Vec::new();
    let mut neg: Vec<usize> = Vec::new();

    for (idx, r) in roots.iter_mut().enumerate() {
        let tol = 1e-12 * (1.0 + r.re.abs());
        if r.im.abs() <= tol {
            r.im = 0.0;
        } else if r.im > 0.0 {
            pos.push(idx);
        } else {
            neg.push(idx);
        }
    }

    // For odd parity between the positive and negative half-planes, pull the roots
    // with the smallest relative imaginary part onto the real axis.
    while pos.len() != neg.len() {
        let list = if pos.len() > neg.len() {
            &mut pos
        } else {
            &mut neg
        };
        if let Some((best_pos, _)) = list.iter().enumerate().min_by(|(_, a), (_, b)| {
            let ra = roots[**a];
            let rb = roots[**b];
            let key_a = ra.im.abs() / (1.0 + ra.re.abs());
            let key_b = rb.im.abs() / (1.0 + rb.re.abs());
            key_a.total_cmp(&key_b)
        }) {
            let idx = list.remove(best_pos);
            roots[idx].im = 0.0;
        } else {
            break;
        }
    }

    // Pair each root with Im > 0 with its nearest conjugate partner.
    let mut used = vec![false; neg.len()];
    for &ip in &pos {
        let rp = roots[ip];
        let best = neg
            .iter()
            .enumerate()
            .filter(|(k, _)| !used[*k])
            .min_by(|(_, a), (_, b)| {
                let da = (rp - roots[**a].conj()).norm();
                let db = (rp - roots[**b].conj()).norm();
                da.total_cmp(&db)
            });

        if let Some((k, &in_)) = best {
            used[k] = true;
            let rn = roots[in_];
            let dist = (rp - rn.conj()).norm();
            let scale = 1.0 + rp.norm().max(rn.norm());
            if dist <= 1e-3 * scale {
                let avg = 0.5 * (rp + rn.conj());
                roots[ip] = avg;
                roots[in_] = avg.conj();
            } else {
                let rel_p = rp.im.abs() / (1.0 + rp.re.abs());
                let rel_n = rn.im.abs() / (1.0 + rn.re.abs());
                if rel_p <= 1e-4 && rel_n <= 1e-4 {
                    roots[ip].im = 0.0;
                    roots[in_].im = 0.0;
                }
            }
        }
    }
}

/// Polynomial addition.
impl Add for &Poly {
    type Output = Poly;

    fn add(self, rhs: Self) -> Poly {
        let len = self.coeffs.len().max(rhs.coeffs.len());
        let mut coeffs = vec![0.0; len];
        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }
        for (i, &c) in rhs.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }
        Poly::new(coeffs)
    }
}

/// Polynomial subtraction.
impl Sub for &Poly {
    type Output = Poly;

    fn sub(self, rhs: Self) -> Poly {
        let len = self.coeffs.len().max(rhs.coeffs.len());
        let mut coeffs = vec![0.0; len];
        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }
        for (i, &c) in rhs.coeffs.iter().enumerate() {
            coeffs[i] -= c;
        }
        Poly::new(coeffs)
    }
}

/// Polynomial multiplication (convolution of the coefficients).
impl Mul for &Poly {
    type Output = Poly;

    fn mul(self, rhs: Self) -> Poly {
        if self.is_zero() || rhs.is_zero() {
            return Poly::zero();
        }
        let mut coeffs = vec![0.0; self.degree() + rhs.degree() + 1];
        for (i, &a) in self.coeffs.iter().enumerate() {
            for (j, &b) in rhs.coeffs.iter().enumerate() {
                coeffs[i + j] += a * b;
            }
        }
        Poly::new(coeffs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    /// Generates the reverse Bessel polynomial theta_N(s) recursively.
    fn reverse_bessel(order: usize) -> Poly {
        match order {
            0 => Poly::one(),
            1 => Poly::new(vec![1.0, 1.0]),
            n => {
                let mut p_prev2 = Poly::one();
                let mut p_prev1 = Poly::new(vec![1.0, 1.0]);
                let s_sq = Poly::monomial(1.0, 2);
                for k in 2..=n {
                    let term1 = p_prev1.scale((2 * k - 1) as f64);
                    let term2 = &s_sq * &p_prev2;
                    let next = &term1 + &term2;
                    p_prev2 = p_prev1;
                    p_prev1 = next;
                }
                p_prev1
            }
        }
    }

    #[test]
    fn div_rem_and_even_odd_parts_satisfy_identities() {
        let a = Poly::new(vec![5.0, -3.0, 2.0, -1.0, 4.0, 1.0]);
        let b = Poly::new(vec![2.0, -1.0, 1.0]);
        let (q, r) = a.div_rem(&b).unwrap();
        assert!(r.degree() < b.degree());

        let recon = &(&q * &b) + &r;
        for (&got, &exp) in recon.coeffs().iter().zip(a.coeffs().iter()) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-12);
        }

        let (even, odd) = a.even_odd_parts();
        let sum = &even + &odd;
        assert_eq!(sum.coeffs(), a.coeffs());
        for &s in &[-2.3, -0.5, 0.7, 3.1] {
            assert_abs_diff_eq!(even.eval(-s), even.eval(s), epsilon = 1e-12);
            assert_abs_diff_eq!(odd.eval(-s), -odd.eval(s), epsilon = 1e-12);
        }

        assert!(matches!(
            a.div_rem(&Poly::zero()),
            Err(FilterError::DegeneratePolynomial { .. })
        ));

        // Frequency-scaled polynomial division: (s + 1e4)^4 / (s + 1e4) == (s + 1e4)^3.
        let lin = Poly::new(vec![1e4, 1.0]);
        let sq = &lin * &lin;
        let cube = &sq * &lin;
        let quart = &cube * &lin;
        let (q_hi, r_hi) = quart.div_rem(&lin).unwrap();
        assert_eq!(q_hi.degree(), 3);
        for (&got, &exp) in q_hi.coeffs().iter().zip(cube.coeffs().iter()) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-12 * exp.abs().max(1.0));
        }
        assert!(r_hi.is_zero() || r_hi.leading_coeff().abs() < 1e-12 * 1e16);
        let recon_hi = &(&q_hi * &lin) + &r_hi;
        for (&got, &exp) in recon_hi.coeffs().iter().zip(quart.coeffs().iter()) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-12 * exp.abs().max(1.0));
        }
    }

    #[test]
    fn roots_handles_multiple_zeros_and_high_degree_reproduction() {
        // s^3 * (s^2 + 2s + 5)
        let p = Poly::new(vec![0.0, 0.0, 0.0, 5.0, 2.0, 1.0]);
        let roots = p.roots().unwrap();
        assert_eq!(roots.len(), 5);
        assert_eq!(roots.iter().filter(|r| r.norm() == 0.0).count(), 3);
        let recon = Poly::from_roots_symmetric(&roots);
        for (&got, &exp) in recon.coeffs().iter().zip(p.coeffs().iter()) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-12);
        }

        // Degree-16 test polynomial built from known real and complex roots.
        let mut expected_roots = vec![
            Complex64::new(-0.5, 0.0),
            Complex64::new(-1.2, 0.0),
            Complex64::new(-2.4, 0.0),
            Complex64::new(-3.1, 0.0),
        ];
        for k in 1..=6 {
            let re = -0.25 * k as f64;
            let im = 0.6 * k as f64;
            expected_roots.push(Complex64::new(re, im));
            expected_roots.push(Complex64::new(re, -im));
        }
        let poly = Poly::from_roots_symmetric(&expected_roots);
        let found = poly.roots().unwrap();
        assert_eq!(found.len(), 16);

        let rebuilt = Poly::from_roots_symmetric(&found);
        assert_eq!(rebuilt.degree(), poly.degree());
        for (&got, &exp) in rebuilt.coeffs().iter().zip(poly.coeffs().iter()) {
            let tol = 1e-11 * exp.abs().max(1.0);
            assert_abs_diff_eq!(got, exp, epsilon = tol);
        }
    }

    #[test]
    fn roots_finds_all_lhp_bessel_poles_up_to_order_16() {
        for order in 1..=16 {
            let p = reverse_bessel(order);
            let roots = p.roots().unwrap();
            assert_eq!(roots.len(), order);
            for r in &roots {
                assert!(
                    r.re < 0.0,
                    "Bessel-Pol Ordnung {order} nicht in LHP: {r}"
                );
                let val = p.eval_complex(*r).norm();
                let bound = eval_error_bound(p.coeffs(), r.norm());
                assert!(
                    val / bound < 1e-12,
                    "Bessel-Pol Residuum zu groß bei Ordnung {order}: {:.3e}",
                    val / bound
                );
            }
        }
    }
}
