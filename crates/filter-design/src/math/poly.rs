//! Reelle univariate Polynome, euklidische Division und simultane komplexe
//! Wurzelsuche nach Aberth-Ehrlich.
//!
//! Koeffizienten sind in aufsteigender Potenzordnung gespeichert:
//! $$P(s) = c_0 + c_1 s + c_2 s^2 + \dots + c_n s^n \quad \Longleftrightarrow \quad \texttt{coeffs} = [c_0, c_1, \dots, c_n].$$

use core::f64::consts::TAU;
use core::ops::{Add, Mul, Sub};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Maximale Iterationszahl für den Aberth-Ehrlich-Wurzelsucher.
const MAX_ABERTH_ITER: usize = 500;

/// Reelles univariates Polynom in aufsteigender Potenzdarstellung.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(from = "PolySerde", into = "PolySerde"))]
pub struct Poly {
    /// Koeffizienten `[c_0, c_1, ..., c_n]` ohne führende Nullen (Nullpolynom: `[0.0]`).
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
impl From<PolySerde> for Poly {
    fn from(p: PolySerde) -> Self {
        Self::new(p.coeffs)
    }
}

impl Poly {
    /// Erzeugt ein Polynom aus aufsteigenden Koeffizienten und entfernt führende Nullen.
    ///
    /// Ein leerer Vektor wird als Nullpolynom `[0.0]` interpretiert.
    pub fn new(mut coeffs: Vec<f64>) -> Self {
        while coeffs.len() > 1 && coeffs.last().is_some_and(|&c| c == 0.0) {
            coeffs.pop();
        }
        if coeffs.is_empty() {
            coeffs.push(0.0);
        }
        Self { coeffs }
    }

    /// Das Nullpolynom $P(s) = 0$.
    pub fn zero() -> Self {
        Self { coeffs: vec![0.0] }
    }

    /// Das konstante Eins-Polynom $P(s) = 1$.
    pub fn one() -> Self {
        Self { coeffs: vec![1.0] }
    }

    /// Erzeugt ein Monom $c \cdot s^{\text{degree}}$.
    pub fn monomial(coeff: f64, degree: usize) -> Self {
        if coeff == 0.0 {
            return Self::zero();
        }
        let mut coeffs = vec![0.0; degree + 1];
        coeffs[degree] = coeff;
        Self { coeffs }
    }

    /// Konstruiert das normierte Polynom $\prod_k (s - r_k)$ aus reellen Nullstellen.
    pub fn from_roots_real(roots: &[f64]) -> Self {
        let mut p = Self::one();
        for &r in roots {
            p = p.mul(&Self::new(vec![-r, 1.0]));
        }
        p
    }

    /// Konstruiert das normierte reelle Polynom $\prod_k (s - r_k)$ aus einer
    /// konjugiert-symmetrischen Menge komplexer Nullstellen (z. B. LHP-Polstellen).
    ///
    /// Die Imaginärteile verschwinden bei exakt symmetrischen Paaren bis auf
    /// Rundungsfehler und werden verworfen.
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

    /// Schreibgeschützte Sicht auf die Koeffizienten in aufsteigender Reihenfolge.
    #[inline]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs
    }

    /// Grad des Polynoms (`0` für Konstanten inkl. Nullpolynom).
    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len() - 1
    }

    /// Prüft, ob das Polynom identisch `0` ist.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.len() == 1 && self.coeffs[0] == 0.0
    }

    /// Führender Koeffizient $c_n$.
    #[inline]
    pub fn leading_coeff(&self) -> f64 {
        self.coeffs[self.degree()]
    }

    /// Wertet $P(x)$ mittels Horner-Schema aus.
    pub fn eval(&self, x: f64) -> f64 {
        let mut acc = 0.0;
        for &c in self.coeffs.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    /// Wertet $P(z)$ für komplexes $z \in \mathbb{C}$ mittels Horner-Schema aus.
    pub fn eval_complex(&self, z: Complex64) -> Complex64 {
        let mut acc = Complex64::new(0.0, 0.0);
        for &c in self.coeffs.iter().rev() {
            acc = acc * z + c;
        }
        acc
    }

    /// Wertet $(P(z), P'(z))$ simultan mittels Horner-Schema aus.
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

    /// Skaliert alle Koeffizienten mit einem reellen Faktor.
    pub fn scale(&self, factor: f64) -> Self {
        Self::new(self.coeffs.iter().map(|&c| c * factor).collect())
    }

    /// Berechnet die formale Ableitung $P'(s)$.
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

    /// Zerlegt $P(s) = E(s) + O(s)$ in seinen geraden Anteil $E(s)$ und ungeraden Anteil $O(s)$.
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

    /// Führt die euklidische Polynomdivision `self = q * divisor + r` durch.
    ///
    /// Gibt `(q, r)` zurück und entfernt winzige Auslöschungsreste $< 10^{-13} \cdot \|P\|_\infty$
    /// am führenden Ende von `r`.
    pub fn div_rem(&self, divisor: &Self) -> FilterResult<(Self, Self)> {
        if divisor.is_zero() {
            return Err(FilterError::DegeneratePolynomial {
                context: "Polynomdivision durch Nullpolynom",
            });
        }

        let div_deg = divisor.degree();
        let div_lead = divisor.leading_coeff();
        let mut rem = self.coeffs.clone();
        let max_coeff = rem.iter().fold(0.0_f64, |acc, &c| acc.max(c.abs()));
        let noise_tol = 1e-13 * max_coeff;

        if self.degree() < div_deg {
            return Ok((Self::zero(), Self::new(rem)));
        }

        let quot_len = self.degree() - div_deg + 1;
        let mut quot = vec![0.0; quot_len];

        for k in (0..quot_len).rev() {
            let lead = rem[k + div_deg];
            if lead.abs() <= noise_tol {
                rem[k + div_deg] = 0.0;
                continue;
            }
            let q = lead / div_lead;
            quot[k] = q;
            rem[k + div_deg] = 0.0;
            for (j, &dc) in divisor.coeffs[..div_deg].iter().enumerate() {
                rem[k + j] -= q * dc;
            }
        }

        while rem.len() > 1 && rem.last().is_some_and(|&c| c.abs() <= noise_tol) {
            rem.pop();
        }

        Ok((Self::new(quot), Self::new(rem)))
    }

    /// Berechnet alle komplexen Nullstellen von `self` mittels simultaner
    /// **Aberth-Ehrlich-Iteration** inklusive automatischer geometrischer Skalierung
    /// und konjugiert-komplexer Symmetrieerhaltung.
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

        // 1. Exakte Nullstellen bei s = 0 abspalten.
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

        // 2. Normierung und geometrische Skalierung s = R * w gegen Überlauf bei hohem Grad.
        let lead = reduced[n];
        let radius = (reduced[0] / lead).abs().powf(1.0 / n as f64);
        let scale_r = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            1.0
        };

        let mut scaled = vec![0.0_f64; n + 1];
        let mut pow_r = 1.0_f64;
        for k in (0..=n).rev() {
            scaled[k] = (reduced[k] / lead) / pow_r;
            pow_r *= scale_r;
        }
        scaled[n] = 1.0;

        let scaled_poly = Self::new(scaled.clone());

        // 3. Asymmetrische Initialisierung auf einem Kreis außerhalb des Einheitskreises.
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

        // 5. Monotonie-gesicherte Newton-Nachpolierung auf dem skalierten Polynom und Rückskalierung.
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

/// Horner-Auswertung von $(P(z), P'(z))$ direkt auf einem Koeffizienten-Slice.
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

/// Berechnet die Horner-Rundungsfehlerschranke $\sum_{k=0}^n |c_k| |z|^k$.
fn eval_error_bound(coeffs: &[f64], abs_z: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * abs_z + c.abs();
    }
    acc.max(f64::MIN_POSITIVE)
}

/// Rundet winzige Imaginärteile auf `0.0` und stellt exakte Konjugationssymmetrie her.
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

    // Bei ungerader Parität zwischen positiver und negativer Halbebene die Wurzeln
    // mit kleinstem relativem Imaginärteil auf die reelle Achse ziehen.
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

    // Jede Wurzel mit Im > 0 mit ihrem nächstgelegenen konjugierten Partner paaren.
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

    /// Erzeugt das reverse Bessel-Polynom theta_N(s) rekursiv.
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

        // Grad-16-Testpolynom aus bekannten reellen und komplexen Wurzeln.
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
