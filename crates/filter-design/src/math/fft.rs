//! Fast Fourier transform (FFT/IFFT) for arbitrary signal lengths:
//! * iterative radix-2 Cooley–Tukey kernel for powers of two (with periodic twiddle refresh),
//! * exact Bluestein chirp-z transform for non-power-of-two lengths,
//! * [`RealFftPlan`]: precomputed allocation- and trigonometry-free real-to-complex /
//!   complex-to-real (`N/2`-packed) radix-2 FFT plan (including an unscaled inverse for fast
//!   overlap-save convolution).
//!
//! The main public entry points are [`fft_in_place`] and [`RealFftPlan`].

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
        self.transform(buf, false, false);
    }

    /// Runs the unscaled inverse FFT *in place* (output is `n * x[k]`) without allocation and
    /// without `sin`/`cos`.
    pub(crate) fn ifft_unscaled_in_place(&self, buf: &mut [Complex64]) {
        self.transform(buf, true, false);
    }

    /// Runs the `1 / n`-scaled inverse FFT *in place* without allocation and without `sin`/`cos`.
    #[cfg(test)]
    pub(crate) fn ifft_in_place(&self, buf: &mut [Complex64]) {
        self.transform(buf, true, true);
    }

    fn transform(&self, buf: &mut [Complex64], inverse: bool, scale: bool) {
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

        if scale {
            let inv_n = 1.0 / (n as f64);
            for x in buf.iter_mut() {
                *x *= inv_n;
            }
        }
    }
}

/// Precomputed real-valued radix-2 FFT plan (`R2C` and `C2R`) using `N / 2` complex packing.
///
/// Exploits Hermitian symmetry of real-valued signals by packing even and odd samples into an
/// `(N / 2)`-point complex FFT, roughly halving both compute time and frequency-domain storage
/// compared to a full `N`-point complex transform.
///
/// After construction, [`Self::rfft`], [`Self::irfft`] and [`Self::irfft_unscaled`] run
/// completely allocation-free and without trigonometric calls.
///
/// # Examples
/// ```
/// use filter_design::math::fft::RealFftPlan;
/// use num_complex::Complex64;
///
/// let plan = RealFftPlan::new(8)?;
/// let x = [1.0, 2.0, 3.0, 4.0, 0.5, -1.0, -0.5, 0.0];
/// let mut spec = vec![Complex64::new(0.0, 0.0); plan.spectrum_len()];
/// plan.rfft(&x, &mut spec)?;
/// // DC bin equals the sum of all samples.
/// assert!((spec[0].re - 9.0).abs() < 1e-12);
///
/// let mut y = [0.0; 8];
/// plan.irfft(&mut spec, &mut y)?;
/// for (a, b) in x.iter().zip(&y) {
///     assert!((a - b).abs() < 1e-12);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct RealFftPlan {
    /// `(N / 2)`-point complex plan (`None` when `N == 2`, where `N / 2 == 1`).
    half_plan: Option<Radix2FftPlan>,
    /// Forward `N`-point twiddles `W_N^k = exp(-j 2π k / N)` for `k = 1 .. N/4`.
    r2c_twiddles: Vec<Complex64>,
}

impl RealFftPlan {
    /// Creates a precomputed real FFT plan for a power-of-two transform size `fft_size >= 2`.
    ///
    /// # Arguments
    /// * `fft_size` - Real time-domain block length `N` (power of two, `>= 2`).
    ///
    /// # Errors
    /// [`FilterError::InvalidGridSize`] if `fft_size < 2` or `fft_size` is not a power of two.
    ///
    /// # Examples
    /// ```
    /// use filter_design::math::fft::RealFftPlan;
    ///
    /// let plan = RealFftPlan::new(64)?;
    /// assert_eq!(plan.fft_size(), 64);
    /// assert_eq!(plan.spectrum_len(), 33);
    /// assert!(RealFftPlan::new(0).is_err());
    /// assert!(RealFftPlan::new(12).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(fft_size: usize) -> FilterResult<Self> {
        if fft_size < 2 || !fft_size.is_power_of_two() {
            return Err(FilterError::InvalidGridSize {
                count: fft_size,
                min: 2,
            });
        }
        if fft_size == 2 {
            return Ok(Self {
                half_plan: None,
                r2c_twiddles: Vec::new(),
            });
        }

        let m = fft_size / 2;
        let half_plan = Radix2FftPlan::new(m)?;
        let quarter = m / 2;
        let angle = -TAU / (fft_size as f64);
        let mut r2c_twiddles = Vec::with_capacity(quarter.saturating_sub(1));
        for k in 1..quarter {
            let (s, c) = (angle * (k as f64)).sin_cos();
            r2c_twiddles.push(Complex64::new(c, s));
        }

        Ok(Self {
            half_plan: Some(half_plan),
            r2c_twiddles,
        })
    }

    /// Returns the real time-domain transform size `N`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::math::fft::RealFftPlan;
    ///
    /// let plan = RealFftPlan::new(128)?;
    /// assert_eq!(plan.fft_size(), 128);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.half_plan.as_ref().map_or(2, |p| p.len() * 2)
    }

    /// Returns the non-redundant Hermitian spectrum length `N / 2 + 1` (bins `0 ..= N / 2`).
    ///
    /// # Examples
    /// ```
    /// use filter_design::math::fft::RealFftPlan;
    ///
    /// let plan = RealFftPlan::new(128)?;
    /// assert_eq!(plan.spectrum_len(), 65);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.fft_size() / 2 + 1
    }

    /// Computes the forward real-to-complex DFT (`R2C`) of `input` into `spectrum` without
    /// allocation.
    ///
    /// `spectrum[0]` (DC) and `spectrum[N / 2]` (Nyquist) have zero imaginary parts.
    ///
    /// # Arguments
    /// * `input` - Real input slice of length [`Self::fft_size`].
    /// * `spectrum` - Output slice of length [`Self::spectrum_len`] (`N / 2 + 1`).
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `input.len() != self.fft_size()` or
    /// `spectrum.len() != self.spectrum_len()`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::math::fft::RealFftPlan;
    /// use num_complex::Complex64;
    ///
    /// let plan = RealFftPlan::new(4)?;
    /// let mut spec = [Complex64::new(0.0, 0.0); 3];
    /// plan.rfft(&[1.0, 0.0, 0.0, 0.0], &mut spec)?;
    /// assert!(spec.iter().all(|c| (*c - Complex64::new(1.0, 0.0)).norm() < 1e-12));
    /// assert!(plan.rfft(&[1.0; 2], &mut spec).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn rfft(&self, input: &[f64], spectrum: &mut [Complex64]) -> FilterResult<()> {
        let n = self.fft_size();
        if input.len() != n {
            return Err(FilterError::BufferLengthMismatch {
                expected: n,
                actual: input.len(),
            });
        }
        let spec_len = n / 2 + 1;
        if spectrum.len() != spec_len {
            return Err(FilterError::BufferLengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            });
        }

        let Some(half_plan) = &self.half_plan else {
            let x0 = input[0];
            let x1 = input[1];
            spectrum[0] = Complex64::new(x0 + x1, 0.0);
            spectrum[1] = Complex64::new(x0 - x1, 0.0);
            return Ok(());
        };

        let m = half_plan.len();
        let (pairs, _) = input.as_chunks::<2>();
        for (dst, &[re, im]) in spectrum[..m].iter_mut().zip(pairs.iter()) {
            *dst = Complex64::new(re, im);
        }

        half_plan.fft_in_place(&mut spectrum[..m]);

        let z0 = spectrum[0];
        spectrum[0] = Complex64::new(z0.re + z0.im, 0.0);
        spectrum[m] = Complex64::new(z0.re - z0.im, 0.0);

        let quarter = m / 2;
        spectrum[quarter] = spectrum[quarter].conj();

        for (idx, &w) in self.r2c_twiddles.iter().enumerate() {
            let k = idx + 1;
            let mk = m - k;
            let a = spectrum[k];
            let bc = spectrum[mk].conj();
            let e = Complex64::new(0.5 * (a.re + bc.re), 0.5 * (a.im + bc.im));
            let d = a - bc;
            let o = Complex64::new(0.5 * d.im, -0.5 * d.re);
            let t = w * o;
            spectrum[k] = e + t;
            spectrum[mk] = (e - t).conj();
        }

        Ok(())
    }

    /// Computes the **unscaled** complex-to-real inverse DFT (`C2R`) of the Hermitian `spectrum`
    /// into `output` without allocation, returning `N * x[n]`.
    ///
    /// Using `irfft_unscaled` avoids a per-block `1 / N` scaling loop when the `1 / N` factor has
    /// already been pre-multiplied into a fixed convolution kernel spectrum.
    ///
    /// Note: `spectrum` is used as in-place scratch space and overwritten during the transform.
    /// Any imaginary components at DC (`spectrum[0]`) and Nyquist (`spectrum[N / 2]`) are ignored.
    ///
    /// # Arguments
    /// * `spectrum` - Mutable Hermitian spectrum slice of length [`Self::spectrum_len`]
    ///   (overwritten as scratch space).
    /// * `output` - Real output slice of length [`Self::fft_size`], receiving `N * x[n]`.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.fft_size()`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::math::fft::RealFftPlan;
    /// use num_complex::Complex64;
    ///
    /// let plan = RealFftPlan::new(4)?;
    /// let x = [1.0, -2.0, 3.5, 0.5];
    /// let mut spec = [Complex64::new(0.0, 0.0); 3];
    /// plan.rfft(&x, &mut spec)?;
    ///
    /// // Pre-scale spectrum by 1 / N once (fast-convolution pattern).
    /// for bin in &mut spec {
    ///     *bin *= 1.0 / (plan.fft_size() as f64);
    /// }
    /// let mut y = [0.0; 4];
    /// plan.irfft_unscaled(&mut spec, &mut y)?;
    /// for (a, b) in x.iter().zip(&y) {
    ///     assert!((a - b).abs() < 1e-12);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn irfft_unscaled(&self, spectrum: &mut [Complex64], output: &mut [f64]) -> FilterResult<()> {
        let n = self.fft_size();
        let spec_len = n / 2 + 1;
        if spectrum.len() != spec_len {
            return Err(FilterError::BufferLengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            });
        }
        if output.len() != n {
            return Err(FilterError::BufferLengthMismatch {
                expected: n,
                actual: output.len(),
            });
        }

        let Some(half_plan) = &self.half_plan else {
            let s0 = spectrum[0].re;
            let s1 = spectrum[1].re;
            output[0] = s0 + s1;
            output[1] = s0 - s1;
            return Ok(());
        };

        let m = half_plan.len();
        let s0 = spectrum[0].re;
        let sm = spectrum[m].re;
        spectrum[0] = Complex64::new(s0 + sm, s0 - sm);

        let quarter = m / 2;
        let sq = spectrum[quarter];
        spectrum[quarter] = Complex64::new(2.0 * sq.re, -2.0 * sq.im);

        for (idx, &w) in self.r2c_twiddles.iter().enumerate() {
            let k = idx + 1;
            let mk = m - k;
            let p = spectrum[k];
            let qc = spectrum[mk].conj();
            let two_e = p + qc;
            let two_o = w.conj() * (p - qc);
            let j_two_o = Complex64::new(-two_o.im, two_o.re);
            spectrum[k] = two_e + j_two_o;
            spectrum[mk] = (two_e - j_two_o).conj();
        }

        half_plan.ifft_unscaled_in_place(&mut spectrum[..m]);

        let (pairs, _) = output.as_chunks_mut::<2>();
        for (dst, &z) in pairs.iter_mut().zip(spectrum[..m].iter()) {
            dst[0] = z.re;
            dst[1] = z.im;
        }

        Ok(())
    }

    /// Computes the `1 / N`-normalized complex-to-real inverse DFT (`C2R`) of the Hermitian
    /// `spectrum` into `output` without allocation.
    ///
    /// Note: `spectrum` is used as in-place scratch space and overwritten during the transform.
    ///
    /// # Arguments
    /// * `spectrum` - Mutable Hermitian spectrum slice of length [`Self::spectrum_len`]
    ///   (overwritten as scratch space).
    /// * `output` - Real output slice of length [`Self::fft_size`].
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.fft_size()`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::math::fft::RealFftPlan;
    /// use num_complex::Complex64;
    ///
    /// let plan = RealFftPlan::new(8)?;
    /// let x = [0.25, -1.5, 2.0, 0.75, -0.5, 1.25, -0.25, 3.0];
    /// let mut spec = vec![Complex64::new(0.0, 0.0); plan.spectrum_len()];
    /// plan.rfft(&x, &mut spec)?;
    /// let mut y = [0.0; 8];
    /// plan.irfft(&mut spec, &mut y)?;
    /// for (a, b) in x.iter().zip(&y) {
    ///     assert!((a - b).abs() < 1e-12);
    /// }
    /// assert!(plan.irfft(&mut spec, &mut [0.0; 4]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn irfft(&self, spectrum: &mut [Complex64], output: &mut [f64]) -> FilterResult<()> {
        self.irfft_unscaled(spectrum, output)?;
        let inv_n = 1.0 / (self.fft_size() as f64);
        for y in output.iter_mut() {
            *y *= inv_n;
        }
        Ok(())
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

    #[test]
    fn real_fft_plan_matches_complex_fft_and_roundtrips() {
        for &bad in &[0, 1, 3, 6, 12] {
            assert!(RealFftPlan::new(bad).is_err());
        }

        for &n in &[2, 4, 8, 16, 64, 256, 1024] {
            let plan = RealFftPlan::new(n).unwrap();
            assert_eq!(plan.fft_size(), n);
            assert_eq!(plan.spectrum_len(), n / 2 + 1);

            let x: Vec<f64> = (0..n)
                .map(|k| {
                    let t = (k as f64) * 0.41 + 0.17;
                    t.sin() - 0.63 * (2.3 * t).cos() + 0.21 * (t * t).sin()
                })
                .collect();

            let mut c_ref: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
            fft_in_place(&mut c_ref, false);

            let mut spec = vec![Complex64::new(0.0, 0.0); plan.spectrum_len()];
            plan.rfft(&x, &mut spec).unwrap();
            assert_eq!(spec[0].im, 0.0);
            assert_eq!(spec[n / 2].im, 0.0);
            for (k, &s) in spec.iter().enumerate() {
                assert!(
                    (s - c_ref[k]).norm() < 1e-11,
                    "R2C mismatch at n={n}, k={k}: got {s}, expected {}",
                    c_ref[k]
                );
            }

            let mut unscaled_spec = spec.clone();
            let mut y_unscaled = vec![0.0_f64; n];
            plan.irfft_unscaled(&mut unscaled_spec, &mut y_unscaled).unwrap();
            for (i, (&yi, &xi)) in y_unscaled.iter().zip(&x).enumerate() {
                assert!(
                    (yi - (n as f64) * xi).abs() < 1e-11 * (n as f64),
                    "irfft_unscaled mismatch at n={n}, i={i}: got {yi}, expected {}",
                    (n as f64) * xi
                );
            }

            let mut y = vec![0.0_f64; n];
            plan.irfft(&mut spec, &mut y).unwrap();
            for (i, (&yi, &xi)) in y.iter().zip(&x).enumerate() {
                assert!(
                    (yi - xi).abs() < 1e-12,
                    "irfft mismatch at n={n}, i={i}: got {yi}, expected {xi}"
                );
            }

            // Length validation checks.
            assert!(plan.rfft(&x[..n - 1], &mut spec).is_err());
            assert!(plan.rfft(&x, &mut spec[..n / 2]).is_err());
            assert!(plan.irfft(&mut spec[..n / 2], &mut y).is_err());
            assert!(plan.irfft(&mut spec, &mut y[..n - 1]).is_err());
        }
    }
}
