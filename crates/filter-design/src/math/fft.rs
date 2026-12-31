//! Fast Fourier transform (FFT/IFFT) for arbitrary signal lengths:
//! * iterative radix-2 Cooley–Tukey kernel for powers of two (with periodic twiddle refresh),
//! * exact Bluestein chirp-z transform for non-power-of-two lengths,
//! * a precomputed radix-2 plan for allocation- and trigonometry-free batch / overlap-save
//!   convolution (crate-internal).
//!
//! The public entry point is [`fft_in_place`].

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Computes the complex forward or inverse FFT of arbitrary length *in place*.
///
/// * Power-of-two lengths (`n.is_power_of_two()`) use the iterative radix-2 Cooley–Tukey algorithm.
/// * All other lengths use the exact Bluestein chirp-z transform without implicit zero padding.
/// * With `inverse == true` the result is scaled by `1 / n`, so a forward transform followed by an
///   inverse transform restores the input.
///
/// Buffers of length 0 or 1 are returned unchanged.
///
/// # Arguments
/// * `buf` - Samples to transform; overwritten with the spectrum (or the time signal).
/// * `inverse` - `false` for the forward DFT, `true` for the scaled inverse DFT.
///
/// # Examples
/// ```
/// use filter_design::math::fft::fft_in_place;
/// use num_complex::Complex64;
///
/// // The DFT of a unit impulse is flat.
/// let mut buf = vec![Complex64::new(0.0, 0.0); 8];
/// buf[0] = Complex64::new(1.0, 0.0);
/// fft_in_place(&mut buf, false);
/// assert!(buf.iter().all(|c| (c - Complex64::new(1.0, 0.0)).norm() < 1e-12));
///
/// // Round trip for a non-power-of-two length (Bluestein path).
/// let original: Vec<Complex64> = (0..6).map(|i| Complex64::new(i as f64, -(i as f64) * 0.5)).collect();
/// let mut x = original.clone();
/// fft_in_place(&mut x, false);
/// // DC bin is the sum of all samples.
/// assert!((x[0] - Complex64::new(15.0, -7.5)).norm() < 1e-9);
/// fft_in_place(&mut x, true);
/// assert!(x.iter().zip(&original).all(|(a, b)| (a - b).norm() < 1e-9));
/// ```
pub fn fft_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2_in_place(buf, inverse);
    } else {
        fft_bluestein_in_place(buf, inverse);
    }
}

/// Precomputed radix-2 FFT plan with bit-reversal pairs and a stage twiddle table.
///
/// Designed for repeated allocation-free and trigonometry-free transforms
/// of the same power-of-two length (e.g. in overlap-save convolution).
#[derive(Debug, Clone)]
pub(crate) struct Radix2FftPlan {
    n: usize,
    swaps: Vec<(usize, usize)>,
    twiddles: Vec<Complex64>,
}

impl Radix2FftPlan {
    /// Creates a plan for the power-of-two length `n >= 2`.
    pub(crate) fn new(n: usize) -> FilterResult<Self> {
        if n < 2 || !n.is_power_of_two() {
            return Err(FilterError::InvalidGridSize { count: n, min: 2 });
        }

        let mut swaps = Vec::new();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                swaps.push((i, j));
            }
        }

        // Concatenated forward twiddles for len = 2, 4, ..., n (total length n - 1).
        let mut twiddles = Vec::with_capacity(n - 1);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let angle = -TAU / (len as f64);
            for k in 0..half {
                let (s, c) = (angle * (k as f64)).sin_cos();
                twiddles.push(Complex64::new(c, s));
            }
            len <<= 1;
        }

        Ok(Self { n, swaps, twiddles })
    }

    /// Transform length of the plan.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.n
    }

    /// Runs the forward FFT *in place* without allocation and without `sin`/`cos`.
    pub(crate) fn fft_in_place(&self, buf: &mut [Complex64]) {
        self.transform(buf, false);
    }

    /// Runs the scaled inverse FFT *in place* without allocation and without `sin`/`cos`.
    pub(crate) fn ifft_in_place(&self, buf: &mut [Complex64]) {
        self.transform(buf, true);
    }

    fn transform(&self, buf: &mut [Complex64], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);

        for &(i, j) in &self.swaps {
            buf.swap(i, j);
        }

        let mut tw_offset = 0usize;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let stage_tw = &self.twiddles[tw_offset..tw_offset + half];
            let mut start = 0usize;
            while start < n {
                for (k, &tw_fwd) in stage_tw.iter().enumerate() {
                    let w = if inverse { tw_fwd.conj() } else { tw_fwd };
                    let u = buf[start + k];
                    let v = buf[start + k + half] * w;
                    buf[start + k] = u + v;
                    buf[start + k + half] = u - v;
                }
                start += len;
            }
            tw_offset += half;
            len <<= 1;
        }

        if inverse {
            let inv_n = 1.0 / (n as f64);
            for x in buf.iter_mut() {
                *x *= inv_n;
            }
        }
    }
}

/// Exact Bluestein chirp-z transform for arbitrary non-power-of-two lengths `n`.
fn fft_bluestein_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let two_n = 2 * (n as u128);

    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let phase_idx = ((k as u128) * (k as u128)) % two_n;
        let angle = sign * PI * (phase_idx as f64) / (n as f64);
        let (s, c) = angle.sin_cos();
        chirp.push(Complex64::new(c, s));
    }

    let mut a = vec![Complex64::new(0.0, 0.0); m];
    let mut b = vec![Complex64::new(0.0, 0.0); m];
    for k in 0..n {
        a[k] = buf[k] * chirp[k];
        let wc = chirp[k].conj();
        b[k] = wc;
        if k > 0 {
            b[m - k] = wc;
        }
    }

    fft_radix2_in_place(&mut a, false);
    fft_radix2_in_place(&mut b, false);
    for (ai, &bi) in a.iter_mut().zip(b.iter()) {
        *ai *= bi;
    }
    fft_radix2_in_place(&mut a, true);

    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        buf[k] = a[k] * chirp[k] * scale;
    }
}

/// Iterative radix-2 Cooley-Tukey FFT/IFFT kernel with periodic twiddle re-synchronisation.
fn fft_radix2_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n >= 2 && n.is_power_of_two());

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = sign * TAU / (len as f64);
        let (s_step, c_step) = angle.sin_cos();
        let w_len = Complex64::new(c_step, s_step);
        let mut start = 0usize;
        while start < n {
            let mut w = Complex64::new(1.0, 0.0);
            for k in 0..half {
                if (k & 31) == 0 && k > 0 {
                    let (s, c) = (angle * (k as f64)).sin_cos();
                    w = Complex64::new(c, s);
                }
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w *= w_len;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for x in buf.iter_mut() {
            *x *= inv_n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn make_signal(n: usize) -> Vec<Complex64> {
        (0..n)
            .map(|k| {
                let x = (k as f64) * 0.37;
                Complex64::new(x.sin() + 0.3 * (2.1 * x).cos(), -0.5 * (0.7 * x).cos())
            })
            .collect()
    }

    #[test]
    fn fft_roundtrip_and_parseval_hold_for_pow2_and_non_pow2() {
        for &n in &[1, 2, 3, 4, 7, 16, 31, 65, 120, 257, 1024] {
            let orig = make_signal(n);
            let e_time: f64 = orig.iter().map(Complex64::norm_sqr).sum();

            let mut buf = orig.clone();
            fft_in_place(&mut buf, false);
            let e_freq: f64 = buf.iter().map(Complex64::norm_sqr).sum::<f64>() / (n as f64);
            assert_abs_diff_eq!(e_freq, e_time, epsilon = 1e-11 * e_time.max(1.0));

            fft_in_place(&mut buf, true);
            for (a, b) in buf.iter().zip(&orig) {
                assert!(
                    (a - b).norm() < 1e-12,
                    "Roundtrip-Fehler bei n={n}: {:e}",
                    (a - b).norm()
                );
            }
        }
    }

    #[test]
    fn radix2_plan_matches_fft_in_place() {
        assert!(Radix2FftPlan::new(0).is_err());
        assert!(Radix2FftPlan::new(1).is_err());
        assert!(Radix2FftPlan::new(12).is_err());

        for &n in &[2, 4, 16, 64, 512] {
            let plan = Radix2FftPlan::new(n).unwrap();
            assert_eq!(plan.len(), n);
            let orig = make_signal(n);

            let mut a = orig.clone();
            let mut b = orig.clone();
            fft_in_place(&mut a, false);
            plan.fft_in_place(&mut b);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).norm() < 1e-12);
            }

            fft_in_place(&mut a, true);
            plan.ifft_in_place(&mut b);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).norm() < 1e-12);
            }
        }
    }
}
