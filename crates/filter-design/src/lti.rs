//! Continuous LTI time-domain response (impulse and step response) for [`AnalogZpk`]
//! using a balanced, cascaded state-space realisation and the `[10/10]` Padé
//! matrix exponential (Van-Loan method).

use core::f64::consts::TAU;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::{AnalogZpk, split_conjugate_pairs};

/// Dense square matrix (stored row-major).
#[derive(Debug, Clone)]
struct Mat {
    n: usize,
    data: Vec<f64>,
}

impl Mat {
    fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    #[inline]
    fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.n + c]
    }

    #[inline]
    fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.n + c] = val;
    }

    fn norm1(&self) -> f64 {
        let mut max_col = 0.0_f64;
        for c in 0..self.n {
            let mut sum = 0.0_f64;
            for r in 0..self.n {
                sum += self.get(r, c).abs();
            }
            max_col = max_col.max(sum);
        }
        max_col
    }

    fn mul(&self, rhs: &Self) -> Self {
        let n = self.n;
        let mut out = Self::zeros(n);
        for i in 0..n {
            let a_row = &self.data[i * n..(i + 1) * n];
            let o_row = &mut out.data[i * n..(i + 1) * n];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * n..(k + 1) * n];
                for (o, &bkj) in o_row.iter_mut().zip(b_row) {
                    *o += aik * bkj;
                }
            }
        }
        out
    }

    fn add_scaled(&mut self, other: &Self, scale: f64) {
        for (dst, &src) in self.data.iter_mut().zip(&other.data) {
            *dst += scale * src;
        }
    }

    fn mul_vec(&self, x: &[f64], out: &mut [f64]) {
        let n = self.n;
        for (i, dst) in out.iter_mut().enumerate().take(n) {
            let row = &self.data[i * n..(i + 1) * n];
            let mut sum = 0.0_f64;
            for (&a, &xv) in row.iter().zip(x) {
                sum += a * xv;
            }
            *dst = sum;
        }
    }
}

/// Solves `lhs * X = rhs` (both `n × n`) using Gaussian elimination with partial (column) pivoting.
fn solve_mat_system(mut lhs: Mat, mut rhs: Mat) -> FilterResult<Mat> {
    let n = lhs.n;
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = lhs.get(k, k).abs();
        for r in (k + 1)..n {
            let v = lhs.get(r, k).abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-300 {
            return Err(FilterError::ConvergenceFailure {
                context: "Padé-Matrixexponential (singuläres System)",
                iterations: 0,
            });
        }
        if pivot_row != k {
            for c in 0..n {
                let tmp = lhs.get(k, c);
                lhs.set(k, c, lhs.get(pivot_row, c));
                lhs.set(pivot_row, c, tmp);
                let tmp_r = rhs.get(k, c);
                rhs.set(k, c, rhs.get(pivot_row, c));
                rhs.set(pivot_row, c, tmp_r);
            }
        }
        let diag = lhs.get(k, k);
        for r in (k + 1)..n {
            let factor = lhs.get(r, k) / diag;
            if factor == 0.0 {
                continue;
            }
            lhs.set(r, k, 0.0);
            for c in (k + 1)..n {
                let v = lhs.get(r, c) - factor * lhs.get(k, c);
                lhs.set(r, c, v);
            }
            for c in 0..n {
                let v = rhs.get(r, c) - factor * rhs.get(k, c);
                rhs.set(r, c, v);
            }
        }
    }

    let mut out = Mat::zeros(n);
    for c in 0..n {
        for r in (0..n).rev() {
            let mut sum = rhs.get(r, c);
            for k in (r + 1)..n {
                sum -= lhs.get(r, k) * out.get(k, c);
            }
            out.set(r, c, sum / lhs.get(r, r));
        }
    }
    Ok(out)
}

/// Computes the matrix exponential $\exp(M)$ using the `[10/10]` Padé approximation
/// and scaling-and-squaring (`theta = 0.25`).
fn expm_pade10(mat: &Mat) -> FilterResult<Mat> {
    let n = mat.n;
    if n == 0 {
        return Ok(Mat::zeros(0));
    }
    let norm = mat.norm1();
    if !norm.is_finite() {
        return Err(FilterError::ConvergenceFailure {
            context: "Padé-Matrixexponential (nicht-endliche Norm)",
            iterations: 0,
        });
    }
    if norm == 0.0 {
        return Ok(Mat::identity(n));
    }

    let squarings = if norm > 0.25 {
        (norm / 0.25).log2().ceil().max(0.0) as usize
    } else {
        0
    };
    let scale = 2.0_f64.powi(-(squarings as i32));
    let mut a = mat.clone();
    for v in &mut a.data {
        *v *= scale;
    }

    // Padé [10/10] coefficients: c_0 = 1, c_k = c_{k-1} * (11 - k) / (k * (21 - k)).
    let mut c = [0.0_f64; 11];
    c[0] = 1.0;
    for k in 1..=10 {
        c[k] = c[k - 1] * ((11 - k) as f64) / ((k * (21 - k)) as f64);
    }

    let a2 = a.mul(&a);
    let a4 = a2.mul(&a2);
    let a6 = a4.mul(&a2);
    let a8 = a6.mul(&a2);
    let a10 = a8.mul(&a2);

    let mut v = Mat::identity(n);
    for v_entry in &mut v.data {
        *v_entry *= c[0];
    }
    v.add_scaled(&a2, c[2]);
    v.add_scaled(&a4, c[4]);
    v.add_scaled(&a6, c[6]);
    v.add_scaled(&a8, c[8]);
    v.add_scaled(&a10, c[10]);

    let mut u_inner = Mat::identity(n);
    for u_entry in &mut u_inner.data {
        *u_entry *= c[1];
    }
    u_inner.add_scaled(&a2, c[3]);
    u_inner.add_scaled(&a4, c[5]);
    u_inner.add_scaled(&a6, c[7]);
    u_inner.add_scaled(&a8, c[9]);
    let u = a.mul(&u_inner);

    let mut lhs = v.clone();
    lhs.add_scaled(&u, -1.0);
    let mut rhs = v;
    rhs.add_scaled(&u, 1.0);

    let mut e = solve_mat_system(lhs, rhs)?;
    for _ in 0..squarings {
        e = e.mul(&e);
    }
    Ok(e)
}

/// Single real first- or second-order state-space section.
enum RealSection {
    Order1 { alpha0: f64, beta0: f64, beta1: f64 },
    Order2 {
        alpha0: f64,
        alpha1: f64,
        beta0: f64,
        beta1: f64,
        beta2: f64,
    },
}

/// Continuous cascaded state-space model `(A, B, C, D)`.
struct StateSpace {
    n: usize,
    a: Mat,
    b: Vec<f64>,
    c: Vec<f64>,
    d: f64,
}

impl StateSpace {
    fn from_analog_zpk(zpk: &AnalogZpk) -> FilterResult<Self> {
        let poles = zpk.poles();
        let n = poles.len();
        if n == 0 {
            return Ok(Self {
                n: 0,
                a: Mat::zeros(0),
                b: Vec::new(),
                c: Vec::new(),
                d: zpk.gain(),
            });
        }

        let (mut c_poles, mut r_poles) = split_conjugate_pairs(poles)?;
        let (mut c_zeros, mut r_zeros) = split_conjugate_pairs(zpk.zeros())?;

        // Group poles so that all complex conjugate pairs end up in second-order sections.
        let mut sections: Vec<RealSection> = Vec::new();
        c_poles.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
        r_poles.sort_by(|a, b| a.abs().total_cmp(&b.abs()));

        for p in c_poles {
            let alpha0 = p.norm_sqr();
            let alpha1 = -2.0 * p.re;
            let (beta0, beta1, beta2) = pick_analog_zero_quad(p, &mut c_zeros, &mut r_zeros);
            sections.push(RealSection::Order2 {
                alpha0,
                alpha1,
                beta0,
                beta1,
                beta2,
            });
        }

        while !c_zeros.is_empty() && r_poles.len() >= 2 {
            let p1 = r_poles.pop().unwrap_or(0.0);
            let p2 = r_poles.pop().unwrap_or(0.0);
            let alpha0 = p1 * p2;
            let alpha1 = -(p1 + p2);
            let target = Complex64::new(0.5 * (p1 + p2), 0.0);
            let (beta0, beta1, beta2) = pick_analog_zero_quad(target, &mut c_zeros, &mut r_zeros);
            sections.push(RealSection::Order2 {
                alpha0,
                alpha1,
                beta0,
                beta1,
                beta2,
            });
        }

        for r in r_poles {
            let alpha0 = -r;
            let (beta0, beta1) = match r_zeros.pop() {
                Some(z0) => (-z0, 1.0),
                None => (1.0, 0.0),
            };
            sections.push(RealSection::Order1 {
                alpha0,
                beta0,
                beta1,
            });
        }

        let num_sec = sections.len();
        let gain_abs = zpk.gain().abs();
        let g_each = if gain_abs > 0.0 {
            gain_abs.powf(1.0 / (num_sec as f64))
        } else {
            0.0
        };
        let sign = zpk.gain().signum();

        // Cascaded, frequency-balanced state-space interconnection.
        let mut a = Mat::zeros(n);
        let mut b = vec![0.0_f64; n];
        let mut c = vec![0.0_f64; n];
        let mut d = 1.0_f64;
        let mut offset = 0usize;

        for (idx, sec) in sections.iter().enumerate() {
            let g = if idx == 0 { sign * g_each } else { g_each };
            let (dim, a_s, b_s, c_s, d_s) = match *sec {
                RealSection::Order1 {
                    alpha0,
                    beta0,
                    beta1,
                } => {
                    let b0 = g * beta0;
                    let b1 = g * beta1;
                    let r0 = b0 - b1 * alpha0;
                    (1usize, vec![-alpha0], vec![1.0], vec![r0], b1)
                }
                RealSection::Order2 {
                    alpha0,
                    alpha1,
                    beta0,
                    beta1,
                    beta2,
                } => {
                    let b0 = g * beta0;
                    let b1 = g * beta1;
                    let b2 = g * beta2;
                    let r0 = b0 - b2 * alpha0;
                    let r1 = b1 - b2 * alpha1;
                    let wm = if alpha0 > 0.0 {
                        alpha0.sqrt()
                    } else if alpha1 != 0.0 {
                        alpha1.abs()
                    } else {
                        1.0
                    };
                    let a_blk = vec![0.0, wm, -alpha0 / wm, -alpha1];
                    (2usize, a_blk, vec![0.0, 1.0], vec![r0 / wm, r1], b2)
                }
            };

            // Diagonal block placement.
            for r in 0..dim {
                for col in 0..dim {
                    a.set(offset + r, offset + col, a_s[r * dim + col]);
                }
            }
            // Coupling from the previous output y_prev = C * x_prev + D * u.
            if idx == 0 {
                b[offset..(offset + dim)].copy_from_slice(&b_s[..dim]);
                c[offset..(offset + dim)].copy_from_slice(&c_s[..dim]);
                d = d_s;
            } else {
                for (r, &br) in b_s.iter().enumerate().take(dim) {
                    if br != 0.0 {
                        for (col, &ccol) in c.iter().enumerate().take(offset) {
                            a.set(offset + r, col, br * ccol);
                        }
                        b[offset + r] = br * d;
                    }
                }
                for c_prev in c.iter_mut().take(offset) {
                    *c_prev *= d_s;
                }
                c[offset..(offset + dim)].copy_from_slice(&c_s[..dim]);
                d *= d_s;
            }
            offset += dim;
        }

        Ok(Self { n, a, b, c, d })
    }

    /// Builds the augmented Van-Loan matrix `[[A, B], [0, 0]] * dt`.
    fn augmented_scaled(&self, dt: f64) -> Mat {
        let m = self.n + 1;
        let mut out = Mat::zeros(m);
        for r in 0..self.n {
            for col in 0..self.n {
                out.set(r, col, self.a.get(r, col) * dt);
            }
            out.set(r, self.n, self.b[r] * dt);
        }
        out
    }

    #[inline]
    fn eval_cx(&self, x: &[f64]) -> f64 {
        let mut sum = 0.0_f64;
        for (&ci, &xi) in self.c.iter().zip(x) {
            sum += ci * xi;
        }
        sum
    }
}

fn pick_analog_zero_quad(
    target: Complex64,
    c_zeros: &mut Vec<Complex64>,
    r_zeros: &mut Vec<f64>,
) -> (f64, f64, f64) {
    let best_c = c_zeros
        .iter()
        .enumerate()
        .map(|(i, &z)| {
            let d = (target - z).norm().min((target - z.conj()).norm());
            (i, d)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));

    if let Some((idx, _)) = best_c {
        let z = c_zeros.swap_remove(idx);
        return (z.norm_sqr(), -2.0 * z.re, 1.0);
    }

    if r_zeros.len() >= 2 {
        let z1 = r_zeros.pop().unwrap_or(0.0);
        let z2 = r_zeros.pop().unwrap_or(0.0);
        return (z1 * z2, -(z1 + z2), 1.0);
    }
    if let Some(z1) = r_zeros.pop() {
        return (-z1, 1.0, 0.0);
    }
    (1.0, 0.0, 0.0)
}

/// Computes an automatic linear time grid `[0 ..= t_end]` for an `AnalogZpk`.
pub(crate) fn default_time_grid(poles: &[Complex64], num_points: usize) -> Vec<f64> {
    if num_points == 0 {
        return Vec::new();
    }
    if num_points == 1 {
        return vec![0.0];
    }
    let min_decay = poles
        .iter()
        .map(|p| p.re.abs())
        .filter(|&r| r > 1e-12)
        .fold(f64::INFINITY, f64::min);
    let min_imag = poles
        .iter()
        .map(|p| p.im.abs())
        .filter(|&w| w > 1e-12)
        .fold(f64::INFINITY, f64::min);
    let t_end = if min_decay.is_finite() {
        7.0 / min_decay
    } else if min_imag.is_finite() {
        2.0 * TAU / min_imag
    } else {
        1.0
    };
    let denom = (num_points - 1) as f64;
    (0..num_points)
        .map(|i| t_end * (i as f64) / denom)
        .collect()
}

fn validate_times(times_s: &[f64]) -> FilterResult<()> {
    for &t in times_s {
        if !t.is_finite() || t < 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "t_s",
                value: t,
                reason: "Zeitpunkt muss endlich und >= 0 sein",
            });
        }
    }
    Ok(())
}

fn is_uniform_grid(times_s: &[f64]) -> Option<f64> {
    if times_s.len() < 2 {
        return None;
    }
    let dt = times_s[1] - times_s[0];
    if dt <= 0.0 {
        return None;
    }
    // Scale-invariant tolerance so sub-picosecond / RF non-uniform grids are never misclassified.
    let tol = 1e-9 * dt;
    for (k, &t) in times_s.iter().enumerate().skip(2) {
        if (t - (times_s[0] + (k as f64) * dt)).abs() > tol {
            return None;
        }
    }
    Some(dt)
}

fn is_non_decreasing(times_s: &[f64]) -> bool {
    times_s.windows(2).all(|w| w[1] >= w[0])
}

/// Computes the continuous impulse response $h(t) = C e^{At} B$ at the time points `times_s`.
pub(crate) fn analog_impulse_response_at(
    zpk: &AnalogZpk,
    times_s: &[f64],
) -> FilterResult<Vec<f64>> {
    validate_times(times_s)?;
    if times_s.is_empty() {
        return Ok(Vec::new());
    }
    if zpk.gain() == 0.0 || zpk.poles().is_empty() {
        return Ok(vec![0.0; times_s.len()]);
    }

    let ss = StateSpace::from_analog_zpk(zpk)?;
    let n = ss.n;
    let mut out = Vec::with_capacity(times_s.len());

    if let Some(dt) = is_uniform_grid(times_s) {
        let mut x = ss.b.clone();
        if times_s[0] > 0.0 {
            let mut a0 = ss.a.clone();
            for v in &mut a0.data {
                *v *= times_s[0];
            }
            let e0 = expm_pade10(&a0)?;
            let mut next = vec![0.0_f64; n];
            e0.mul_vec(&x, &mut next);
            x = next;
        }
        let mut adt = ss.a.clone();
        for v in &mut adt.data {
            *v *= dt;
        }
        let phi = expm_pade10(&adt)?;
        let mut next = vec![0.0_f64; n];
        for k in 0..times_s.len() {
            out.push(ss.eval_cx(&x));
            if k + 1 < times_s.len() {
                phi.mul_vec(&x, &mut next);
                core::mem::swap(&mut x, &mut next);
            }
        }
        return Ok(out);
    }

    if is_non_decreasing(times_s) {
        let mut x = ss.b.clone();
        let mut prev_t = 0.0_f64;
        let mut next = vec![0.0_f64; n];
        for &t in times_s {
            let dt = t - prev_t;
            if dt > 0.0 {
                let mut adt = ss.a.clone();
                for v in &mut adt.data {
                    *v *= dt;
                }
                let phi = expm_pade10(&adt)?;
                phi.mul_vec(&x, &mut next);
                core::mem::swap(&mut x, &mut next);
                prev_t = t;
            }
            out.push(ss.eval_cx(&x));
        }
        return Ok(out);
    }

    let mut x = vec![0.0_f64; n];
    for &t in times_s {
        if t == 0.0 {
            out.push(ss.eval_cx(&ss.b));
        } else {
            let mut at = ss.a.clone();
            for v in &mut at.data {
                *v *= t;
            }
            let phi = expm_pade10(&at)?;
            phi.mul_vec(&ss.b, &mut x);
            out.push(ss.eval_cx(&x));
        }
    }
    Ok(out)
}

/// Computes the continuous unit step response $s(t)$ at the time points `times_s`.
pub(crate) fn analog_step_response_at(
    zpk: &AnalogZpk,
    times_s: &[f64],
) -> FilterResult<Vec<f64>> {
    validate_times(times_s)?;
    if times_s.is_empty() {
        return Ok(Vec::new());
    }
    if zpk.gain() == 0.0 {
        return Ok(vec![0.0; times_s.len()]);
    }
    if zpk.poles().is_empty() {
        return Ok(vec![zpk.gain(); times_s.len()]);
    }

    let ss = StateSpace::from_analog_zpk(zpk)?;
    let n = ss.n;
    let m = n + 1;
    let mut out = Vec::with_capacity(times_s.len());

    if let Some(dt) = is_uniform_grid(times_s) {
        let mut aug = vec![0.0_f64; m];
        aug[n] = 1.0;
        let mut next = vec![0.0_f64; m];
        if times_s[0] > 0.0 {
            let e0 = expm_pade10(&ss.augmented_scaled(times_s[0]))?;
            e0.mul_vec(&aug, &mut next);
            next[n] = 1.0;
            core::mem::swap(&mut aug, &mut next);
        }
        let e_dt = expm_pade10(&ss.augmented_scaled(dt))?;
        for k in 0..times_s.len() {
            out.push(ss.eval_cx(&aug[..n]) + ss.d);
            if k + 1 < times_s.len() {
                e_dt.mul_vec(&aug, &mut next);
                next[n] = 1.0;
                core::mem::swap(&mut aug, &mut next);
            }
        }
        return Ok(out);
    }

    if is_non_decreasing(times_s) {
        let mut aug = vec![0.0_f64; m];
        aug[n] = 1.0;
        let mut next = vec![0.0_f64; m];
        let mut prev_t = 0.0_f64;
        for &t in times_s {
            let dt = t - prev_t;
            if dt > 0.0 {
                let e_dt = expm_pade10(&ss.augmented_scaled(dt))?;
                e_dt.mul_vec(&aug, &mut next);
                next[n] = 1.0;
                core::mem::swap(&mut aug, &mut next);
                prev_t = t;
            }
            out.push(ss.eval_cx(&aug[..n]) + ss.d);
        }
        return Ok(out);
    }

    for &t in times_s {
        if t == 0.0 {
            out.push(ss.d);
        } else {
            let e_t = expm_pade10(&ss.augmented_scaled(t))?;
            let mut x_t = vec![0.0_f64; n];
            for (r, dst) in x_t.iter_mut().enumerate() {
                *dst = e_t.get(r, n);
            }
            out.push(ss.eval_cx(&x_t) + ss.d);
        }
    }
    Ok(out)
}
