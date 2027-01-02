//! Multirate DSP and rational resampling based on a double-mirrored, allocation-free polyphase
//! FIR engine:
//! * streaming and batch [`PolyphaseFir`] for decimation (`1/M`), interpolation (`L`) and
//!   rational resampling (`L/M`) with `f64` and `f32` interfaces,
//! * offline functions [`upfirdn`], [`resample_poly`], [`resample_poly_with_fir`],
//!   [`decimate_fir`] and [`decimate_zero_phase_iir`] (modelled after `scipy.signal`).

use crate::digital::fir::{FirFilter, FirWindow, MAX_FIR_TAPS, kaiserord};
use crate::digital::filtfilt::FiltfiltConfig;
use crate::digital::sos::SosFilter;
use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::FilterFamily;
use crate::transform::FilterBand;

/// Default stop-band attenuation for automatic anti-aliasing/anti-imaging FIR prototypes.
const DEFAULT_RESAMPLE_ATTEN_DB: f64 = 60.0;

/// Relative transition width (fraction of output Nyquist `0.5 / max_factor`) used by
/// [`design_resample_prototype`].
const DEFAULT_TRANSITION_FRAC: f64 = 0.20;

/// Greatest common divisor (Euclidean algorithm).
#[inline]
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn validate_ratio(up: usize, down: usize) -> FilterResult<()> {
    if up == 0 {
        return Err(FilterError::InvalidParameter {
            name: "up",
            value: 0.0,
            reason: "Interpolationsfaktor up muss >= 1 sein",
        });
    }
    if down == 0 {
        return Err(FilterError::InvalidParameter {
            name: "down",
            value: 0.0,
            reason: "Dezimationsfaktor down muss >= 1 sein",
        });
    }
    Ok(())
}

/// Builds the symmetric Kaiser low-pass prototype filter (gain `1.0` at DC)
/// for the maximum rate factor `max_factor = max(up, down)` using `kaiserord` so that
/// increasing `stopband_atten_db` actually increases the filter length to meet the spec.
fn design_resample_prototype(max_factor: usize, stopband_atten_db: f64) -> FilterResult<FirFilter> {
    if !stopband_atten_db.is_finite() || stopband_atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(stopband_atten_db));
    }
    if max_factor <= 1 {
        return FirFilter::from_taps(vec![1.0]);
    }
    let f_nyq = 0.5 / (max_factor as f64);
    let transition_hz = DEFAULT_TRANSITION_FRAC * f_nyq;
    let cutoff = (1.0 - 0.5 * DEFAULT_TRANSITION_FRAC) * f_nyq;
    let est = kaiserord(stopband_atten_db, transition_hz, 1.0)?;
    let mut num_taps = est.num_taps;
    if num_taps.is_multiple_of(2) {
        num_taps = num_taps.saturating_add(1);
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }
    FirFilter::lowpass(num_taps, cutoff, 1.0, FirWindow::Kaiser { beta: est.beta })
}

/// Double-mirrored, allocation-free polyphase FIR resampler (`L / M`).
///
/// After construction, [`Self::process_into`] and [`Self::process_into_f32`] run completely
/// allocation-free with internal `f64` state arithmetic and support arbitrary chunk sizes.
///
/// # Examples
/// ```
/// use filter_design::PolyphaseFir;
///
/// // Resample by 3/2 with a built-in Kaiser anti-aliasing prototype.
/// let mut rs = PolyphaseFir::resampler(3, 2)?;
/// assert_eq!((rs.up(), rs.down()), (3, 2));
/// let input = vec![1.0; 200];
/// let out = rs.process(&input);
/// assert_eq!(out.len(), 300);
/// // After the filter transient the DC level is preserved.
/// assert!((out[250] - 1.0).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct PolyphaseFir {
    up: usize,
    down: usize,
    taps_per_phase: usize,
    num_taps: usize,
    /// Flattened branches `branches_rev[phi * P .. (phi + 1) * P]`, each in reversed
    /// tap order for contiguous forward dot products (`as_chunks::<4>()`).
    branches_rev: Vec<f64>,
    /// Double-mirrored history buffer of length `2 * P`.
    buf: Vec<f64>,
    pos: usize,
    phase: usize,
}

impl PolyphaseFir {
    /// Creates a polyphase engine from raw, unscaled filter coefficients `taps`
    /// (exact streaming semantics of [`upfirdn`]).
    ///
    /// # Arguments
    /// * `taps` - Prototype filter coefficients (non-empty, finite). No gain scaling is applied.
    /// * `up` - Interpolation factor `L` (at least 1).
    /// * `down` - Decimation factor `M` (at least 1).
    ///
    /// # Errors
    /// * [`FilterError::InvalidParameter`] if `up` or `down` is zero.
    /// * [`FilterError::InvalidOrder`] if `taps` is empty.
    /// * [`FilterError::InvalidCoefficients`] if a tap is not finite.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// // Zero-stuffing by 2 with taps [1, 1] is sample repetition.
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0, 1.0], 2, 1)?;
    /// assert_eq!(p.process(&[1.0, 2.0, 3.0]), vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    /// assert!(PolyphaseFir::from_raw_taps(&[], 2, 1).is_err());
    /// assert!(PolyphaseFir::from_raw_taps(&[1.0], 0, 1).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_raw_taps(taps: &[f64], up: usize, down: usize) -> FilterResult<Self> {
        validate_ratio(up, down)?;
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        if !taps.iter().all(|h| h.is_finite()) {
            return Err(FilterError::InvalidCoefficients {
                context: "PolyphaseFir::from_raw_taps",
            });
        }

        let num_taps = taps.len();
        let taps_per_phase = num_taps.div_ceil(up);
        let branch_len = up
            .checked_mul(taps_per_phase)
            .ok_or(FilterError::OrderTooHigh {
                order: usize::MAX,
                max: MAX_FIR_TAPS,
            })?;
        let mut branches_rev = vec![0.0_f64; branch_len];
        for phi in 0..up {
            let base = phi * taps_per_phase;
            for p in 0..taps_per_phase {
                let idx = p * up + phi;
                if idx < num_taps {
                    branches_rev[base + taps_per_phase - 1 - p] = taps[idx];
                }
            }
        }

        Ok(Self {
            up,
            down,
            taps_per_phase,
            num_taps,
            branches_rev,
            buf: vec![0.0; 2 * taps_per_phase],
            pos: 0,
            phase: 0,
        })
    }

    /// Creates a polyphase engine from a [`FirFilter`] and automatically scales its coefficients
    /// by `up`, so that unity pass-band gain is preserved after interpolation.
    ///
    /// # Arguments
    /// * `fir` - Low-pass prototype filter operating at the upsampled rate.
    /// * `up` - Interpolation factor `L` (at least 1).
    /// * `down` - Decimation factor `M` (at least 1).
    ///
    /// # Errors
    /// Same as [`Self::from_raw_taps`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::{FirFilter, FirWindow, PolyphaseFir};
    ///
    /// let fir = FirFilter::lowpass(41, 0.2, 1.0, FirWindow::Hamming)?;
    /// let mut p = PolyphaseFir::from_fir(&fir, 2, 1)?;
    /// assert_eq!(p.num_taps(), 41);
    /// let out = p.process(&vec![1.0; 100]);
    /// assert_eq!(out.len(), 200);
    /// // DC gain is preserved by the `up` scaling.
    /// assert!((out[150] - 1.0).abs() < 0.02);
    /// assert!(PolyphaseFir::from_fir(&fir, 0, 1).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_fir(fir: &FirFilter, up: usize, down: usize) -> FilterResult<Self> {
        validate_ratio(up, down)?;
        let gain = up as f64;
        let scaled: Vec<f64> = fir.taps().iter().map(|&h| h * gain).collect();
        Self::from_raw_taps(&scaled, up, down)
    }

    /// Creates an anti-aliasing decimator (`1 / down`) with a default stop-band attenuation of 60 dB.
    ///
    /// # Errors
    /// Fails if `down` is zero or the prototype cannot be designed.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut d = PolyphaseFir::decimator(4)?;
    /// assert_eq!((d.up(), d.down()), (1, 4));
    /// assert_eq!(d.process(&vec![0.5; 400]).len(), 100);
    /// assert!(PolyphaseFir::decimator(0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn decimator(down: usize) -> FilterResult<Self> {
        Self::decimator_with_atten(down, DEFAULT_RESAMPLE_ATTEN_DB)
    }

    /// Creates an anti-aliasing decimator (`1 / down`) with a selectable stop-band attenuation.
    ///
    /// # Arguments
    /// * `down` - Decimation factor (at least 1).
    /// * `stopband_atten_db` - Desired stop-band attenuation in dB (finite and positive).
    ///
    /// # Errors
    /// * [`FilterError::InvalidStopbandAttenuation`] for a non-positive or non-finite attenuation
    ///   (when `down > 1`).
    /// * [`FilterError::InvalidParameter`] if `down` is zero.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let low = PolyphaseFir::decimator_with_atten(2, 40.0)?;
    /// let high = PolyphaseFir::decimator_with_atten(2, 80.0)?;
    /// assert_eq!(low.down(), 2);
    /// // Higher attenuation requires a strictly longer filter.
    /// assert!(high.num_taps() > low.num_taps());
    /// assert!(PolyphaseFir::decimator_with_atten(2, -1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn decimator_with_atten(down: usize, stopband_atten_db: f64) -> FilterResult<Self> {
        Self::resampler_with_atten(1, down, stopband_atten_db)
    }

    /// Creates an anti-imaging interpolator (`up / 1`) with a default stop-band attenuation of 60 dB.
    ///
    /// # Errors
    /// Fails if `up` is zero or the prototype cannot be designed.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut i = PolyphaseFir::interpolator(3)?;
    /// assert_eq!((i.up(), i.down()), (3, 1));
    /// assert_eq!(i.process(&vec![1.0; 50]).len(), 150);
    /// assert!(PolyphaseFir::interpolator(0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn interpolator(up: usize) -> FilterResult<Self> {
        Self::interpolator_with_atten(up, DEFAULT_RESAMPLE_ATTEN_DB)
    }

    /// Creates an anti-imaging interpolator (`up / 1`) with a selectable stop-band attenuation.
    ///
    /// # Arguments
    /// * `up` - Interpolation factor (at least 1).
    /// * `stopband_atten_db` - Desired stop-band attenuation in dB (finite and positive).
    ///
    /// # Errors
    /// See [`Self::decimator_with_atten`].
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let i = PolyphaseFir::interpolator_with_atten(4, 50.0)?;
    /// assert_eq!(i.up(), 4);
    /// assert!(PolyphaseFir::interpolator_with_atten(4, 0.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn interpolator_with_atten(up: usize, stopband_atten_db: f64) -> FilterResult<Self> {
        Self::resampler_with_atten(up, 1, stopband_atten_db)
    }

    /// Creates a rational resampler (`up / down`) with a default stop-band attenuation of 60 dB.
    ///
    /// The ratio `(up, down)` is automatically reduced by `gcd(up, down)`.
    ///
    /// # Errors
    /// Fails if `up` or `down` is zero or the prototype cannot be designed.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// // 48000 -> 44100 Hz reduces to 147/160; 6/4 reduces to 3/2.
    /// let r = PolyphaseFir::resampler(6, 4)?;
    /// assert_eq!((r.up(), r.down()), (3, 2));
    /// assert!(PolyphaseFir::resampler(1, 0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resampler(up: usize, down: usize) -> FilterResult<Self> {
        Self::resampler_with_atten(up, down, DEFAULT_RESAMPLE_ATTEN_DB)
    }

    /// Creates a rational resampler (`up / down`) with a selectable stop-band attenuation.
    ///
    /// The ratio is reduced by `gcd(up, down)`; the Kaiser low-pass prototype is designed for the
    /// larger of the two reduced factors.
    ///
    /// # Arguments
    /// * `up` - Interpolation factor (at least 1).
    /// * `down` - Decimation factor (at least 1).
    /// * `stopband_atten_db` - Desired stop-band attenuation in dB (finite and positive).
    ///
    /// # Errors
    /// * [`FilterError::InvalidParameter`] if `up` or `down` is zero.
    /// * [`FilterError::InvalidStopbandAttenuation`] for an invalid attenuation.
    /// * [`FilterError::OrderTooHigh`] if the required prototype becomes too long.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let r = PolyphaseFir::resampler_with_atten(2, 3, 70.0)?;
    /// assert_eq!((r.up(), r.down()), (2, 3));
    /// assert_eq!(r.taps_per_phase(), r.num_taps().div_ceil(2));
    /// assert!(PolyphaseFir::resampler_with_atten(2, 3, f64::NAN).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resampler_with_atten(
        up: usize,
        down: usize,
        stopband_atten_db: f64,
    ) -> FilterResult<Self> {
        validate_ratio(up, down)?;
        let g = gcd(up, down);
        let u = up / g;
        let d = down / g;
        let fir = design_resample_prototype(u.max(d), stopband_atten_db)?;
        Self::from_fir(&fir, u, d)
    }

    /// Returns the reduced interpolation factor `L`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// assert_eq!(PolyphaseFir::resampler(4, 6)?.up(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn up(&self) -> usize {
        self.up
    }

    /// Returns the reduced decimation factor `M`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// assert_eq!(PolyphaseFir::resampler(4, 6)?.down(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn down(&self) -> usize {
        self.down
    }

    /// Returns the number of coefficients per polyphase branch, `P = ceil(N_h / L)`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let p = PolyphaseFir::from_raw_taps(&[1.0; 7], 3, 1)?;
    /// assert_eq!(p.taps_per_phase(), 3); // ceil(7 / 3)
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn taps_per_phase(&self) -> usize {
        self.taps_per_phase
    }

    /// Returns the total number of prototype coefficients `N_h`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let p = PolyphaseFir::from_raw_taps(&[1.0; 7], 3, 1)?;
    /// assert_eq!(p.num_taps(), 7);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn num_taps(&self) -> usize {
        self.num_taps
    }

    /// Resets the history buffer and the polyphase state to zero.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0, 1.0], 1, 1)?;
    /// let first = p.process(&[1.0, 2.0]);
    /// p.reset();
    /// // After a reset the same input reproduces the same output.
    /// assert_eq!(p.process(&[1.0, 2.0]), first);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.phase = 0;
    }

    /// Initializes the history buffer to the steady-state DC level `x0`, which suppresses the
    /// start-up transient for signals that begin at `x0`. Also resets the polyphase phase.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[0.25; 4], 1, 1)?;
    /// p.set_steady_state(2.0);
    /// // A moving average of a constant 2.0 is 2.0 from the very first sample.
    /// assert!((p.process(&[2.0])[0] - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn set_steady_state(&mut self, x0: f64) {
        self.buf.fill(x0);
        self.pos = 0;
        self.phase = 0;
    }

    /// Initializes the internal `f64` history buffer to the steady-state `f32` DC level `x0`.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[0.5, 0.5], 1, 1)?;
    /// p.set_steady_state_f32(1.5);
    /// let out = p.process_f32(&[1.5]);
    /// assert!((out[0] - 1.5).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn set_steady_state_f32(&mut self, x0: f32) {
        self.set_steady_state(f64::from(x0));
    }

    /// Returns the exact number of output samples that [`Self::process_into`] will produce for
    /// the next block of `input_len` samples in the current phase state.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0], 1, 2)?;
    /// assert_eq!(p.next_output_len(5), 3);
    /// let _ = p.process(&[0.0; 5]);
    /// // The phase carries over to the next block.
    /// assert_eq!(p.next_output_len(5), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn next_output_len(&self, input_len: usize) -> usize {
        let ticks = (input_len as u128) * (self.up as u128);
        let phase = self.phase as u128;
        if ticks <= phase {
            0
        } else {
            let n = (ticks - phase).div_ceil(self.down as u128);
            usize::try_from(n).unwrap_or(usize::MAX)
        }
    }

    /// Returns a safe upper bound for the output buffer size, independent of the current phase.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let p = PolyphaseFir::from_raw_taps(&[1.0], 3, 2)?;
    /// assert_eq!(p.max_output_len(10), 15);
    /// assert!(p.next_output_len(10) <= p.max_output_len(10));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn max_output_len(&self, input_len: usize) -> usize {
        let n = ((input_len as u128) * (self.up as u128)).div_ceil(self.down as u128);
        usize::try_from(n).unwrap_or(usize::MAX)
    }

    /// Processes `input` statefully and allocation-free into `out` and returns the number of
    /// samples actually written.
    ///
    /// # Arguments
    /// * `input` - Input block of arbitrary length.
    /// * `out` - Output buffer with at least [`Self::next_output_len`] elements.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `out` is too short.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0], 1, 2)?; // keep every 2nd sample
    /// let input = [1.0, 2.0, 3.0, 4.0, 5.0];
    /// let mut out = vec![0.0; p.max_output_len(input.len())];
    /// let n = p.process_into(&input, &mut out)?;
    /// assert_eq!(&out[..n], &[1.0, 3.0, 5.0]);
    /// // Too short an output buffer is an error.
    /// assert!(p.process_into(&input, &mut [0.0; 1]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<usize> {
        let needed = self.next_output_len(input.len());
        if out.len() < needed {
            return Err(FilterError::BufferLengthMismatch {
                expected: needed,
                actual: out.len(),
            });
        }

        let p_len = self.taps_per_phase;
        let up = self.up;
        let down = self.down;
        let mut written = 0usize;

        for &x in input {
            let p = self.pos;
            self.buf[p] = x;
            self.buf[p + p_len] = x;
            let window = &self.buf[(p + 1)..(p + 1 + p_len)];

            while self.phase < up {
                let start = self.phase * p_len;
                let branch = &self.branches_rev[start..(start + p_len)];
                out[written] = dot_f64_unrolled(branch, window);
                written += 1;
                self.phase += down;
            }
            self.phase -= up;
            self.pos = if p + 1 == p_len { 0 } else { p + 1 };
        }

        Ok(written)
    }

    /// `f32` variant of [`Self::process_into`]; the internal state stays in `f64`.
    ///
    /// # Errors
    /// [`FilterError::BufferLengthMismatch`] if `out` is too short.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0], 1, 2)?;
    /// let input = [1.0_f32, 2.0, 3.0, 4.0];
    /// let mut out = [0.0_f32; 2];
    /// let n = p.process_into_f32(&input, &mut out)?;
    /// assert_eq!((n, out), (2, [1.0, 3.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_into_f32(&mut self, input: &[f32], out: &mut [f32]) -> FilterResult<usize> {
        let needed = self.next_output_len(input.len());
        if out.len() < needed {
            return Err(FilterError::BufferLengthMismatch {
                expected: needed,
                actual: out.len(),
            });
        }

        let p_len = self.taps_per_phase;
        let up = self.up;
        let down = self.down;
        let mut written = 0usize;

        for &x_f32 in input {
            let x = f64::from(x_f32);
            let p = self.pos;
            self.buf[p] = x;
            self.buf[p + p_len] = x;
            let window = &self.buf[(p + 1)..(p + 1 + p_len)];

            while self.phase < up {
                let start = self.phase * p_len;
                let branch = &self.branches_rev[start..(start + p_len)];
                out[written] = dot_f64_unrolled(branch, window) as f32;
                written += 1;
                self.phase += down;
            }
            self.phase -= up;
            self.pos = if p + 1 == p_len { 0 } else { p + 1 };
        }

        Ok(written)
    }

    /// Convenience wrapper around [`Self::process_into`] that allocates and returns the output.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0, 1.0], 2, 1)?;
    /// assert_eq!(p.process(&[1.0, 2.0]), vec![1.0, 1.0, 2.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process(&mut self, input: &[f64]) -> Vec<f64> {
        let needed = self.next_output_len(input.len());
        let mut out = vec![0.0_f64; needed];
        let _ = self.process_into(input, &mut out);
        out
    }

    /// `f32` convenience wrapper around [`Self::process_into_f32`] that allocates the output.
    ///
    /// # Examples
    /// ```
    /// use filter_design::PolyphaseFir;
    ///
    /// let mut p = PolyphaseFir::from_raw_taps(&[1.0, 1.0], 2, 1)?;
    /// assert_eq!(p.process_f32(&[1.0, 2.0]), vec![1.0_f32, 1.0, 2.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn process_f32(&mut self, input: &[f32]) -> Vec<f32> {
        let needed = self.next_output_len(input.len());
        let mut out = vec![0.0_f32; needed];
        let _ = self.process_into_f32(input, &mut out);
        out
    }
}

#[inline]
fn dot_f64_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let mut a0 = 0.0;
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        a0 += x[0] * y[0];
        a1 += x[1] * y[1];
        a2 += x[2] * y[2];
        a3 += x[3] * y[3];
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        acc += x * y;
    }
    acc
}

/// Offline upsampling by `up`, FIR filtering with `taps`, and downsampling by `down`
/// (same convention as `scipy.signal.upfirdn`).
///
/// The full convolution tail is returned, so the output length is
/// `ceil(((input.len() - 1) * up + taps.len()) / down)`.
///
/// # Arguments
/// * `input` - Input signal.
/// * `taps` - Filter coefficients (non-empty, finite), applied at the upsampled rate.
/// * `up` - Upsampling factor (at least 1).
/// * `down` - Downsampling factor (at least 1).
///
/// # Errors
/// * [`FilterError::InvalidParameter`] if `up` or `down` is zero.
/// * [`FilterError::InvalidOrder`] if `taps` is empty.
/// * [`FilterError::InvalidCoefficients`] if a tap is not finite.
///
/// # Examples
/// ```
/// use filter_design::upfirdn;
///
/// // Plain convolution (up = down = 1).
/// let y = upfirdn(&[1.0, 2.0, 3.0], &[1.0, 1.0], 1, 1)?;
/// assert_eq!(y, vec![1.0, 3.0, 5.0, 3.0]);
/// // Zero-stuffing by 2 with a unit impulse (`taps.len() < up` works cleanly).
/// let z = upfirdn(&[1.0, 2.0], &[1.0], 2, 1)?;
/// assert_eq!(z, vec![1.0, 0.0, 2.0]);
/// assert!(upfirdn(&[1.0], &[1.0], 0, 1).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn upfirdn(input: &[f64], taps: &[f64], up: usize, down: usize) -> FilterResult<Vec<f64>> {
    validate_ratio(up, down)?;
    if taps.is_empty() {
        return Err(FilterError::InvalidOrder(0));
    }
    if !taps.iter().all(|h| h.is_finite()) {
        return Err(FilterError::InvalidCoefficients { context: "upfirdn" });
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }

    let n_out_u128 = (((input.len() - 1) as u128) * (up as u128) + (taps.len() as u128))
        .div_ceil(down as u128);
    let n_out = usize::try_from(n_out_u128).map_err(|_| FilterError::OrderTooHigh {
        order: usize::MAX,
        max: MAX_FIR_TAPS,
    })?;
    let mut engine = PolyphaseFir::from_raw_taps(taps, up, down)?;
    let mut out = vec![0.0_f64; n_out];

    let mut written = if engine.next_output_len(input.len()) <= n_out {
        engine.process_into(input, &mut out)?
    } else {
        // When `taps.len() < up`, the last input sample produces trailing
        // zero-padded phases beyond the convolution tail; process the prefix
        // directly into `out` and truncate only the final sample's output.
        let prefix_len = input.len() - 1;
        let mut w = if prefix_len > 0 {
            engine.process_into(&input[..prefix_len], &mut out)?
        } else {
            0
        };
        let rem = n_out - w;
        if rem > 0 {
            let next = engine.next_output_len(1);
            let mut tmp = vec![0.0_f64; next];
            let produced = engine.process_into(&input[prefix_len..], &mut tmp)?;
            let take = produced.min(rem);
            out[w..w + take].copy_from_slice(&tmp[..take]);
            w += take;
        }
        w
    };
    let zero_chunk = [0.0_f64; 64];
    while written < n_out {
        let rem_in = ((n_out - written).saturating_mul(down) + engine.phase).div_ceil(up);
        let feed = rem_in.clamp(1, zero_chunk.len());
        let cap = out.len() - written;
        let next = engine.next_output_len(feed);
        if next <= cap {
            written += engine.process_into(&zero_chunk[..feed], &mut out[written..])?;
        } else {
            let mut tmp = vec![0.0_f64; next];
            let produced = engine.process_into(&zero_chunk[..feed], &mut tmp)?;
            let take = produced.min(cap);
            out[written..written + take].copy_from_slice(&tmp[..take]);
            break;
        }
    }
    Ok(out)
}

/// Rational offline resampling (`up / down`) with a delay-compensated Kaiser FIR filter
/// (60 dB stop-band attenuation; like `scipy.signal.resample_poly`).
///
/// The output has `ceil(input.len() * up / down)` samples, aligned with the input.
///
/// # Errors
/// * [`FilterError::InvalidParameter`] if `up` or `down` is zero.
/// * Errors of the prototype design.
///
/// # Examples
/// ```
/// use filter_design::resample_poly;
///
/// let x = vec![1.0; 100];
/// let y = resample_poly(&x, 2, 1)?;
/// assert_eq!(y.len(), 200);
/// assert!((y[100] - 1.0).abs() < 1e-3);
/// // Identity ratio returns a copy.
/// assert_eq!(resample_poly(&x, 3, 3)?, x);
/// assert!(resample_poly(&x, 0, 1).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn resample_poly(input: &[f64], up: usize, down: usize) -> FilterResult<Vec<f64>> {
    validate_ratio(up, down)?;
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let g = gcd(up, down);
    let u = up / g;
    let d = down / g;
    if u == 1 && d == 1 {
        return Ok(input.to_vec());
    }
    let fir = design_resample_prototype(u.max(d), DEFAULT_RESAMPLE_ATTEN_DB)?;
    resample_poly_with_fir(input, u, d, &fir)
}

/// Rational offline resampling (`up / down`) with a user-supplied prototype [`FirFilter`]
/// and automatic group-delay compensation.
///
/// The prototype is scaled by `up` internally and should be a low-pass designed for the
/// upsampled rate.
///
/// # Arguments
/// * `input` - Input signal.
/// * `up` - Upsampling factor (at least 1).
/// * `down` - Downsampling factor (at least 1).
/// * `fir` - Linear-phase low-pass prototype (odd length for exact delay compensation).
///
/// # Errors
/// * [`FilterError::InvalidParameter`] if `up` or `down` is zero.
/// * Errors from the underlying [`upfirdn`] call.
///
/// # Examples
/// ```
/// use filter_design::{resample_poly_with_fir, FirFilter, FirWindow};
///
/// let fir = FirFilter::lowpass(61, 0.2, 1.0, FirWindow::Hamming)?;
/// let x = vec![1.0; 100];
/// let y = resample_poly_with_fir(&x, 2, 1, &fir)?;
/// assert_eq!(y.len(), 200);
/// assert!((y[100] - 1.0).abs() < 0.02);
/// assert!(resample_poly_with_fir(&x, 1, 0, &fir).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn resample_poly_with_fir(
    input: &[f64],
    up: usize,
    down: usize,
    fir: &FirFilter,
) -> FilterResult<Vec<f64>> {
    validate_ratio(up, down)?;
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let g = gcd(up, down);
    let u = up / g;
    let d = down / g;

    let half_len = (fir.num_taps() - 1) / 2;
    let n_pre_pad = (d - (half_len % d)) % d;
    let gain = u as f64;
    let mut padded_taps = Vec::with_capacity(n_pre_pad + fir.num_taps());
    padded_taps.resize(n_pre_pad, 0.0);
    padded_taps.extend(fir.taps().iter().map(|&h| h * gain));

    let mut full = upfirdn(input, &padded_taps, u, d)?;
    let offset = (half_len + n_pre_pad) / d;
    let n_out_u128 = ((input.len() as u128) * (u as u128)).div_ceil(d as u128);
    let n_out = usize::try_from(n_out_u128).map_err(|_| FilterError::OrderTooHigh {
        order: usize::MAX,
        max: MAX_FIR_TAPS,
    })?;
    let end = offset.saturating_add(n_out).min(full.len());
    let copy_len = end.saturating_sub(offset);
    if copy_len > 0 && offset > 0 {
        full.copy_within(offset..end, 0);
    }
    full.truncate(copy_len);
    full.resize(n_out, 0.0);
    Ok(full)
}

/// FIR-based anti-aliasing decimation by the integer `factor`
/// (shorthand for [`resample_poly`] with `up = 1`).
///
/// # Errors
/// [`FilterError::InvalidParameter`] if `factor` is zero, plus prototype design errors.
///
/// # Examples
/// ```
/// use filter_design::decimate_fir;
///
/// let y = decimate_fir(&vec![2.0; 200], 4)?;
/// assert_eq!(y.len(), 50);
/// assert!((y[25] - 2.0).abs() < 1e-3);
/// assert!(decimate_fir(&[1.0], 0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn decimate_fir(input: &[f64], factor: usize) -> FilterResult<Vec<f64>> {
    resample_poly(input, 1, factor)
}

/// Zero-phase IIR decimation by `factor` using a 9th-order (odd, unity DC gain) Chebyshev type I
/// filter (`ripple_db = 0.05 dB`, `cutoff = 0.8 * nyquist / factor`) applied with `filtfilt`
/// (falls back to Gustafsson's method for very short signals; like `scipy.signal.decimate`).
///
/// # Errors
/// [`FilterError::InvalidParameter`] if `factor` is zero, plus filter design and filtering errors.
///
/// # Examples
/// ```
/// use filter_design::decimate_zero_phase_iir;
///
/// let y = decimate_zero_phase_iir(&vec![1.0; 400], 4)?;
/// assert_eq!(y.len(), 100);
/// // Odd-order Chebyshev I has exact unity gain at DC.
/// assert!((y[50] - 1.0).abs() < 1e-6);
/// // A factor of 1 is the identity.
/// assert_eq!(decimate_zero_phase_iir(&[1.0, 2.0], 1)?, vec![1.0, 2.0]);
/// assert!(decimate_zero_phase_iir(&[1.0], 0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn decimate_zero_phase_iir(input: &[f64], factor: usize) -> FilterResult<Vec<f64>> {
    if factor == 0 {
        return Err(FilterError::InvalidParameter {
            name: "factor",
            value: 0.0,
            reason: "decimation factor must be >= 1",
        });
    }
    if input.is_empty() || factor == 1 {
        return Ok(input.to_vec());
    }
    let cutoff = 0.8 / (factor as f64);
    let sos = SosFilter::design(
        FilterFamily::Chebyshev1 { ripple_db: 0.05 },
        9,
        FilterBand::Lowpass { cutoff_hz: cutoff },
        2.0,
    )?;
    let filtered = if input.len() > sos.default_padlen() {
        sos.filtfilt(input)?
    } else {
        sos.filtfilt_with_config(input, FiltfiltConfig::gust())?
    };
    Ok(filtered.into_iter().step_by(factor).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use core::f64::consts::TAU;

    fn naive_upfirdn(x: &[f64], h: &[f64], up: usize, down: usize) -> Vec<f64> {
        if x.is_empty() {
            return Vec::new();
        }
        let up_len = (x.len() - 1) * up + 1;
        let mut xu = vec![0.0_f64; up_len];
        for (i, &v) in x.iter().enumerate() {
            xu[i * up] = v;
        }
        let conv_len = up_len + h.len() - 1;
        let mut y = vec![0.0_f64; conv_len];
        for (u, dst) in y.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, &hk) in h.iter().enumerate() {
                if k <= u && u - k < up_len {
                    acc += hk * xu[u - k];
                }
            }
            *dst = acc;
        }
        y.into_iter().step_by(down).collect()
    }

    #[test]
    fn upfirdn_matches_naive_reference_across_ratios() {
        for &(nx, nh, up, down) in &[
            (1, 1, 1, 1),
            (2, 1, 2, 1),
            (1, 1, 5, 1),
            (1, 2, 5, 2),
            (3, 2, 5, 3),
            (7, 2, 5, 1),
            (10, 3, 7, 4),
            (17, 13, 1, 4),
            (19, 16, 4, 1),
            (25, 31, 3, 2),
            (30, 24, 5, 7),
        ] {
            let x: Vec<f64> = (0..nx).map(|i| (0.37 * (i as f64) + 0.1).sin()).collect();
            let h: Vec<f64> = (0..nh).map(|k| (0.23 * (k as f64) - 0.4).cos()).collect();
            let expected = naive_upfirdn(&x, &h, up, down);
            let actual = upfirdn(&x, &h, up, down).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (&a, &b) in actual.iter().zip(&expected) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-13);
            }
        }
        assert!(upfirdn(&[1.0], &[1.0], 0, 1).is_err());
        assert!(upfirdn(&[1.0], &[1.0], 1, 0).is_err());
        assert!(upfirdn(&[1.0], &[], 1, 1).is_err());
    }

    #[test]
    fn polyphase_streaming_f64_and_f32_match_batch_across_irregular_chunks() {
        let mut batch_engine = PolyphaseFir::resampler(3, 5).unwrap();
        let mut stream_f64 = PolyphaseFir::resampler(3, 5).unwrap();
        let mut stream_f32 = PolyphaseFir::resampler(3, 5).unwrap();
        assert_eq!(stream_f64.up(), 3);
        assert_eq!(stream_f64.down(), 5);

        let sig: Vec<f64> = (0..512)
            .map(|n| (0.11 * (n as f64)).sin() + 0.25 * (0.31 * (n as f64)).cos())
            .collect();
        let sig_f32: Vec<f32> = sig.iter().map(|&v| v as f32).collect();

        let ref_out = batch_engine.process(&sig);
        let mut chunked_f64 = Vec::with_capacity(ref_out.len());
        let mut chunked_f32 = Vec::with_capacity(ref_out.len());
        let mut scratch_f64 = vec![0.0_f64; 256];
        let mut scratch_f32 = vec![0.0_f32; 256];

        let sizes = [1, 3, 7, 19, 37, 53];
        let mut pos = 0usize;
        let mut step = 0usize;
        while pos < sig.len() {
            let len = sizes[step % sizes.len()].min(sig.len() - pos);
            let w64 = stream_f64
                .process_into(&sig[pos..pos + len], &mut scratch_f64)
                .unwrap();
            let w32 = stream_f32
                .process_into_f32(&sig_f32[pos..pos + len], &mut scratch_f32)
                .unwrap();
            assert_eq!(w64, w32);
            chunked_f64.extend_from_slice(&scratch_f64[..w64]);
            chunked_f32.extend_from_slice(&scratch_f32[..w32]);
            pos += len;
            step += 1;
        }

        assert_eq!(chunked_f64.len(), ref_out.len());
        for i in 0..ref_out.len() {
            assert_abs_diff_eq!(chunked_f64[i], ref_out[i], epsilon = 1e-13);
            assert_abs_diff_eq!(f64::from(chunked_f32[i]), ref_out[i], epsilon = 1e-5);
        }

        // BufferLengthMismatch must not alter the phase state.
        let mut tiny = [0.0_f64; 0];
        let err = stream_f64.process_into(&sig[..10], &mut tiny);
        assert!(matches!(err, Err(FilterError::BufferLengthMismatch { .. })));
    }

    #[test]
    fn resample_48k_to_44k1_preserves_tone_and_suppresses_aliasing() {
        let fs_in = 48_000.0;
        let fs_out = 44_100.0;
        let n_in = 4_800usize;
        let x: Vec<f64> = (0..n_in)
            .map(|n| (TAU * 1_000.0 * (n as f64) / fs_in).sin())
            .collect();

        let y = resample_poly(&x, 147, 160).unwrap();
        assert_eq!(y.len(), 4_410);
        for (i, &val) in y.iter().enumerate().take(4_200).skip(200) {
            let expected = (TAU * 1_000.0 * (i as f64) / fs_out).sin();
            assert_abs_diff_eq!(val, expected, epsilon = 2e-3);
        }

        // Decimation (1/4): 20 kHz aliasing tone is suppressed by > 55 dB.
        let hi: Vec<f64> = (0..1_200)
            .map(|n| (TAU * 20_000.0 * (n as f64) / fs_in).sin())
            .collect();
        let d_fir = decimate_fir(&hi, 4).unwrap();
        let d_iir = decimate_zero_phase_iir(&hi, 4).unwrap();
        assert_eq!(d_fir.len(), 300);
        assert_eq!(d_iir.len(), 300);
        let rms_fir = (d_fir[60..240].iter().map(|v| v * v).sum::<f64>() / 180.0).sqrt();
        let rms_iir = (d_iir[60..240].iter().map(|v| v * v).sum::<f64>() / 180.0).sqrt();
        let db_fir = 20.0 * (rms_fir / core::f64::consts::FRAC_1_SQRT_2).log10();
        let db_iir = 20.0 * (rms_iir / core::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(db_fir < -55.0, "FIR Alias-Dämpfung zu gering: {db_fir:.1} dB");
        assert!(db_iir < -55.0, "IIR Alias-Dämpfung zu gering: {db_iir:.1} dB");

        // Short signal automatically uses the Gustafsson fallback in decimate_zero_phase_iir.
        let short: Vec<f64> = (0..24).map(|n| (0.1 * (n as f64)).sin()).collect();
        let d_short = decimate_zero_phase_iir(&short, 3).unwrap();
        assert_eq!(d_short.len(), 8);

        // Higher stopband attenuation must increase tap count and achieve deeper alias rejection.
        let d50 = PolyphaseFir::decimator_with_atten(4, 50.0).unwrap();
        let d90 = PolyphaseFir::decimator_with_atten(4, 90.0).unwrap();
        assert!(d90.num_taps() > d50.num_taps());
        let mut d90_mut = d90;
        let alias_in: Vec<f64> = (0..4_000)
            .map(|n| (TAU * 0.14 * (n as f64)).sin()) // above output Nyquist 0.125
            .collect();
        let alias_out = d90_mut.process(&alias_in);
        let rms90 = (alias_out[200..800].iter().map(|v| v * v).sum::<f64>() / 600.0).sqrt();
        let db90 = 20.0 * (rms90 / core::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(db90 < -85.0, "90 dB decimator alias rejection too weak: {db90:.1} dB");

        // Odd-order decimate_zero_phase_iir preserves DC exactly.
        let dc_out = decimate_zero_phase_iir(&vec![1.0; 400], 4).unwrap();
        assert_abs_diff_eq!(dc_out[50], 1.0, epsilon = 1e-9);
    }
}
