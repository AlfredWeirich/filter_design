//! Zero-phase forward/backward filtering (`filtfilt`) with configurable edge padding
//! (`Odd`, `Even`, `Constant`, `None`), Gustafsson initial conditions (`method = Gust`)
//! and reusable scratch memory.
//!
//! # Examples
//!
//! ```
//! use filter_design::SosFilter;
//!
//! let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
//! let y = sos.filtfilt(&[1.0; 128])?;
//! assert_eq!(y.len(), 128);
//! assert!(y.iter().all(|v| (v - 1.0).abs() < 1e-6));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::digital::biquad::Biquad;
use crate::digital::sos::SosFilter;
use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Maximum number of sweeps of the one-sided Jacobi SVD used in [`FiltfiltMethod::Gust`].
const MAX_JACOBI_SWEEPS: usize = 60;

/// Kind of edge extension for [`FiltfiltMethod::Pad`] (analogous to `scipy.signal.sosfiltfilt`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PadType {
    /// Point-mirrored extension (*odd extension*, default).
    #[default]
    Odd,
    /// Axis-mirrored extension (*even extension*).
    Even,
    /// Constant extension with the first and last sample, respectively.
    Constant,
    /// No edge extension (`padlen = 0`).
    None,
}

/// Edge-handling strategy used in [`FiltfiltConfig`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FiltfiltMethod {
    /// Classical edge padding with steady-state initial conditions ([`PadType`]).
    #[default]
    Pad,
    /// Gustafsson's method (1996): determines optimal initial states without padding
    /// by solving a linear least-squares problem (`scipy.signal.filtfilt(..., method='gust')`).
    Gust,
}

/// Configuration for zero-phase filtering ([`SosFilter::filtfilt_with_config`]).
///
/// # Examples
///
/// ```
/// use filter_design::{FiltfiltConfig, FiltfiltMethod, PadType};
///
/// let cfg = FiltfiltConfig::default();
/// assert_eq!(cfg.method, FiltfiltMethod::Pad);
/// assert_eq!(cfg.pad_type, PadType::Odd);
/// assert_eq!(cfg.pad_len, None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FiltfiltConfig {
    /// Edge-handling strategy (`Pad` or `Gust`).
    pub method: FiltfiltMethod,
    /// Kind of edge extension (only used with [`FiltfiltMethod::Pad`]).
    pub pad_type: PadType,
    /// Optional padding length in samples (`None` uses [`SosFilter::default_padlen`]).
    pub pad_len: Option<usize>,
    /// Optional effective impulse-response length for [`FiltfiltMethod::Gust`].
    pub irlen: Option<usize>,
}

impl FiltfiltConfig {
    /// Creates a padding configuration using the chosen [`PadType`] extension.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltConfig, FiltfiltMethod, PadType};
    ///
    /// let cfg = FiltfiltConfig::pad(PadType::Even);
    /// assert_eq!(cfg.method, FiltfiltMethod::Pad);
    /// assert_eq!(cfg.pad_type, PadType::Even);
    /// ```
    pub fn pad(pad_type: PadType) -> Self {
        Self {
            method: FiltfiltMethod::Pad,
            pad_type,
            pad_len: None,
            irlen: None,
        }
    }

    /// Creates a Gustafsson configuration without signal padding.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltConfig, FiltfiltMethod, PadType};
    ///
    /// let cfg = FiltfiltConfig::gust();
    /// assert_eq!(cfg.method, FiltfiltMethod::Gust);
    /// assert_eq!(cfg.pad_type, PadType::None);
    /// ```
    pub fn gust() -> Self {
        Self {
            method: FiltfiltMethod::Gust,
            pad_type: PadType::None,
            pad_len: None,
            irlen: None,
        }
    }

    /// Sets an explicit padding length in samples (for [`FiltfiltMethod::Pad`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltConfig, PadType};
    ///
    /// let cfg = FiltfiltConfig::pad(PadType::Odd).with_pad_len(20);
    /// assert_eq!(cfg.pad_len, Some(20));
    /// ```
    pub fn with_pad_len(mut self, pad_len: usize) -> Self {
        self.pad_len = Some(pad_len);
        self
    }

    /// Limits the impulse-response length for [`FiltfiltMethod::Gust`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FiltfiltConfig;
    ///
    /// let cfg = FiltfiltConfig::gust().with_irlen(64);
    /// assert_eq!(cfg.irlen, Some(64));
    /// ```
    pub fn with_irlen(mut self, irlen: usize) -> Self {
        self.irlen = Some(irlen);
        self
    }
}

/// Reusable working memory for allocation-free [`SosFilter::filtfilt_with_scratch`].
///
/// # Examples
///
/// ```
/// use filter_design::FiltfiltScratch;
///
/// let scratch = FiltfiltScratch::default();
/// assert_eq!(scratch.padded_capacity(), 0);
/// ```
#[derive(Debug, Clone, Default)]
pub struct FiltfiltScratch {
    padded: Vec<f64>,
    unit_zi: Vec<[f64; 2]>,
    states: Vec<[f64; 2]>,
}

impl FiltfiltScratch {
    /// Creates an empty scratch buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FiltfiltScratch;
    ///
    /// let scratch = FiltfiltScratch::new();
    /// assert_eq!(scratch.padded_capacity(), 0);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scratch buffer with preallocated capacity for a signal of length `signal_len`
    /// and `num_sections` biquad sections.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FiltfiltScratch;
    ///
    /// let scratch = FiltfiltScratch::with_capacity(1_000, 2);
    /// assert!(scratch.padded_capacity() >= 1_000);
    /// ```
    pub fn with_capacity(signal_len: usize, num_sections: usize) -> Self {
        let padlen = 3 * (2 * num_sections + 1);
        Self {
            padded: Vec::with_capacity(signal_len + 2 * padlen),
            unit_zi: Vec::with_capacity(num_sections),
            states: Vec::with_capacity(num_sections),
        }
    }

    /// Current capacity of the internal padded-signal buffer (in samples).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::FiltfiltScratch;
    ///
    /// assert!(FiltfiltScratch::with_capacity(64, 1).padded_capacity() >= 64);
    /// ```
    #[inline]
    pub fn padded_capacity(&self) -> usize {
        self.padded.capacity()
    }
}

impl SosFilter {
    /// Default padding length, exactly analogous to `scipy.signal.sosfiltfilt`:
    /// `3 * (2 * num_sections + 1 - min(count(b2 == 0), count(a2 == 0)))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::SosFilter;
    ///
    /// // A 4th-order Butterworth filter has two biquad sections with non-zero b2/a2.
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// assert_eq!(sos.default_padlen(), 3 * (2 * 2 + 1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn default_padlen(&self) -> usize {
        let sections = self.sections();
        let b2_zero = sections.iter().filter(|s| s.b()[2] == 0.0).count();
        let a2_zero = sections.iter().filter(|s| s.a()[2] == 0.0).count();
        let ntaps = 2 * sections.len() + 1 - b2_zero.min(a2_zero);
        3 * ntaps
    }

    /// Applies the filter with zero phase according to `config`, reusing `scratch`.
    ///
    /// # Arguments
    /// * `input` – input signal.
    /// * `out` – output buffer; must have the same length as `input`.
    /// * `config` – edge-handling configuration.
    /// * `scratch` – reusable working memory.
    ///
    /// # Errors
    /// * [`FilterError::UnstableFilter`] if the filter is not stable.
    /// * [`FilterError::BufferLengthMismatch`] if `out.len() != input.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltConfig, FiltfiltScratch, PadType, SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let input = vec![1.0; 64];
    /// let mut out = vec![0.0; 64];
    /// let mut scratch = FiltfiltScratch::new();
    /// let cfg = FiltfiltConfig::pad(PadType::Even);
    /// sos.filtfilt_with_config_and_scratch(&input, &mut out, cfg, &mut scratch)?;
    /// assert!(out.iter().all(|v| (v - 1.0).abs() < 1e-6));
    ///
    /// let mut short = vec![0.0; 3];
    /// assert!(sos
    ///     .filtfilt_with_config_and_scratch(&input, &mut short, cfg, &mut scratch)
    ///     .is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt_with_config_and_scratch(
        &self,
        input: &[f64],
        out: &mut [f64],
        config: FiltfiltConfig,
        scratch: &mut FiltfiltScratch,
    ) -> FilterResult<()> {
        if !self.is_stable() {
            return Err(FilterError::UnstableFilter {
                context: "SosFilter::filtfilt",
            });
        }
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }

        match config.method {
            FiltfiltMethod::Pad => self.filtfilt_pad_inner(input, out, config, scratch),
            FiltfiltMethod::Gust => self.filtfilt_gust_inner(input, out, config.irlen),
        }
    }

    /// Applies the filter with zero phase according to `config` and writes the result to `out`.
    ///
    /// # Errors
    /// Same as [`SosFilter::filtfilt_with_config_and_scratch`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltConfig, SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let input = vec![1.0; 64];
    /// let mut out = vec![0.0; 64];
    /// sos.filtfilt_into_with_config(&input, &mut out, FiltfiltConfig::gust())?;
    /// assert!(out.iter().all(|v| (v - 1.0).abs() < 1e-6));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt_into_with_config(
        &self,
        input: &[f64],
        out: &mut [f64],
        config: FiltfiltConfig,
    ) -> FilterResult<()> {
        let mut scratch = FiltfiltScratch::with_capacity(input.len(), self.sections().len());
        self.filtfilt_with_config_and_scratch(input, out, config, &mut scratch)
    }

    /// Applies the filter with zero phase according to `config` and returns a new `Vec<f64>`.
    ///
    /// # Errors
    /// [`FilterError::UnstableFilter`] if the filter is not stable.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltConfig, PadType, SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(2, 1_000.0, 48_000.0)?;
    /// let cfg = FiltfiltConfig::pad(PadType::Constant).with_pad_len(12);
    /// let y = sos.filtfilt_with_config(&[2.0; 64], cfg)?;
    /// assert_eq!(y.len(), 64);
    /// assert!(y.iter().all(|v| (v - 2.0).abs() < 1e-6));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt_with_config(
        &self,
        input: &[f64],
        config: FiltfiltConfig,
    ) -> FilterResult<Vec<f64>> {
        let mut out = vec![0.0; input.len()];
        self.filtfilt_into_with_config(input, &mut out, config)?;
        Ok(out)
    }

    /// Applies the filter with zero phase (forward and backward) using the default
    /// configuration, reusing `scratch`.
    ///
    /// # Properties
    /// * **Zero phase:** no phase shift and no group delay.
    /// * **Magnitude response:** $|H(e^{j\omega})|^2$ (doubled roll-off, $-6\,\text{dB}$ at the
    ///   $-3\,\text{dB}$ corner frequency).
    /// * **Edge padding:** point-mirrored extension (*odd extension*) at both ends.
    ///
    /// # Errors
    /// * [`FilterError::UnstableFilter`] if the filter is not stable.
    /// * [`FilterError::BufferLengthMismatch`] if `out.len() != input.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::{FiltfiltScratch, SosFilter};
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// let mut scratch = FiltfiltScratch::with_capacity(100, sos.sections().len());
    /// let input = vec![1.0; 100];
    /// let mut out = vec![0.0; 100];
    /// sos.filtfilt_with_scratch(&input, &mut out, &mut scratch)?;
    /// assert!(out.iter().all(|v| (v - 1.0).abs() < 1e-6));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt_with_scratch(
        &self,
        input: &[f64],
        out: &mut [f64],
        scratch: &mut FiltfiltScratch,
    ) -> FilterResult<()> {
        self.filtfilt_with_config_and_scratch(input, out, FiltfiltConfig::default(), scratch)
    }

    /// Applies the filter with zero phase to `input` and writes the result to `out`.
    ///
    /// # Errors
    /// * [`FilterError::UnstableFilter`] if the filter is not stable.
    /// * [`FilterError::BufferLengthMismatch`] if `out.len() != input.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::SosFilter;
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// let input = vec![1.0; 100];
    /// let mut out = vec![0.0; 100];
    /// sos.filtfilt_into(&input, &mut out)?;
    /// assert!(out.iter().all(|v| (v - 1.0).abs() < 1e-6));
    /// assert!(sos.filtfilt_into(&input, &mut [0.0; 5]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt_into(&self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        self.filtfilt_into_with_config(input, out, FiltfiltConfig::default())
    }

    /// Applies the filter with zero phase to `input` and returns the result as a `Vec<f64>`.
    ///
    /// # Errors
    /// [`FilterError::UnstableFilter`] if the filter is not stable.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design::SosFilter;
    ///
    /// let sos = SosFilter::butter_lowpass(4, 1_000.0, 48_000.0)?;
    /// // A slow sine is passed with (almost) unchanged amplitude and no delay.
    /// let x: Vec<f64> = (0..480)
    ///     .map(|n| (2.0 * std::f64::consts::PI * 50.0 * n as f64 / 48_000.0).sin())
    ///     .collect();
    /// let y = sos.filtfilt(&x)?;
    /// assert_eq!(y.len(), x.len());
    /// assert!((y[240] - x[240]).abs() < 1e-2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn filtfilt(&self, input: &[f64]) -> FilterResult<Vec<f64>> {
        self.filtfilt_with_config(input, FiltfiltConfig::default())
    }

    fn filtfilt_pad_inner(
        &self,
        input: &[f64],
        out: &mut [f64],
        config: FiltfiltConfig,
        scratch: &mut FiltfiltScratch,
    ) -> FilterResult<()> {
        let n = input.len();
        let edge = if config.pad_type == PadType::None {
            0
        } else {
            config.pad_len.unwrap_or_else(|| self.default_padlen())
        };

        if matches!(config.pad_type, PadType::Odd | PadType::Even) && edge > 0 {
            let min_len = edge + 1;
            if n < min_len {
                return Err(FilterError::SignalTooShort { len: n, min_len });
            }
        } else if n == 0 {
            return Err(FilterError::SignalTooShort { len: 0, min_len: 1 });
        }

        let total_len = n + 2 * edge;
        scratch.padded.clear();
        scratch.padded.reserve(total_len);

        if edge > 0 {
            let first = input[0];
            match config.pad_type {
                PadType::Odd => {
                    for i in (1..=edge).rev() {
                        scratch.padded.push(2.0 * first - input[i]);
                    }
                }
                PadType::Even => {
                    for i in (1..=edge).rev() {
                        scratch.padded.push(input[i]);
                    }
                }
                PadType::Constant => {
                    scratch.padded.resize(edge, first);
                }
                PadType::None => {}
            }
        }
        scratch.padded.extend_from_slice(input);
        if edge > 0 {
            let last = input[n - 1];
            match config.pad_type {
                PadType::Odd => {
                    for i in 1..=edge {
                        scratch.padded.push(2.0 * last - input[n - 1 - i]);
                    }
                }
                PadType::Even => {
                    for i in 1..=edge {
                        scratch.padded.push(input[n - 1 - i]);
                    }
                }
                PadType::Constant => {
                    scratch.padded.resize(scratch.padded.len() + edge, last);
                }
                PadType::None => {}
            }
        }

        let sections = self.sections();
        self.write_steady_state_zi(&mut scratch.unit_zi);
        scratch.states.resize(sections.len(), [0.0, 0.0]);

        let x0 = scratch.padded[0];
        init_scaled_states(&mut scratch.states, &scratch.unit_zi, x0);
        filter_slice_forward(sections, &mut scratch.states, &mut scratch.padded);

        let xr0 = scratch.padded[total_len - 1];
        init_scaled_states(&mut scratch.states, &scratch.unit_zi, xr0);
        filter_slice_backward(sections, &mut scratch.states, &mut scratch.padded);

        out.copy_from_slice(&scratch.padded[edge..edge + n]);
        Ok(())
    }

    /// Gustafsson method (1996): solves the boundary-value problem `y_fb(x0, x1) == y_bf(x1, x0)`
    /// in the minimum-norm least-squares sense without signal padding.
    fn filtfilt_gust_inner(
        &self,
        input: &[f64],
        out: &mut [f64],
        irlen: Option<usize>,
    ) -> FilterResult<()> {
        let n = input.len();
        if n == 0 {
            return Err(FilterError::SignalTooShort { len: 0, min_len: 1 });
        }
        if irlen == Some(0) {
            return Err(FilterError::InvalidParameter {
                name: "irlen",
                value: 0.0,
                reason: "muss >= 1 sein",
            });
        }

        let sections = self.sections();
        let mut active_slots: Vec<(usize, usize)> = Vec::new();
        for (s_idx, sec) in sections.iter().enumerate() {
            let (b, a) = sec.coeffs();
            if b[1] != 0.0 || b[2] != 0.0 || a[1] != 0.0 || a[2] != 0.0 {
                active_slots.push((s_idx, 0));
            }
            if b[2] != 0.0 || a[2] != 0.0 {
                active_slots.push((s_idx, 1));
            }
        }

        let order = active_slots.len();
        if order == 0 {
            let g: f64 = sections.iter().map(|s| s.b()[0]).product();
            let g_sq = g * g;
            for (dst, &src) in out.iter_mut().zip(input) {
                *dst = g_sq * src;
            }
            return Ok(());
        }

        let m = match irlen {
            Some(ir) if n > 2 * ir => ir,
            _ => n,
        };

        // Observability matrix `obs` (m × order) and `s_mat` (m × order), stored column-wise.
        let mut obs = vec![0.0_f64; order * m];
        let mut s_mat = vec![0.0_f64; order * m];
        let mut states = vec![[0.0_f64; 2]; sections.len()];
        let mut rev_col = vec![0.0_f64; m];

        for (col_idx, &(sec_i, slot_i)) in active_slots.iter().enumerate() {
            states.fill([0.0, 0.0]);
            states[sec_i][slot_i] = 1.0;
            let obs_col = &mut obs[col_idx * m..(col_idx + 1) * m];
            for y in obs_col.iter_mut() {
                *y = process_df2t(sections, &mut states, 0.0);
            }

            // S = filter(obs[::-1], zi=0).
            for (dst, &src) in rev_col.iter_mut().zip(obs_col.iter().rev()) {
                *dst = src;
            }
            states.fill([0.0, 0.0]);
            let s_col = &mut s_mat[col_idx * m..(col_idx + 1) * m];
            for (dst, &src) in s_col.iter_mut().zip(&rev_col) {
                *dst = process_df2t(sections, &mut states, src);
            }
        }

        // Naive zero-state runs y_fb and y_bf.
        let mut y_fb = input.to_vec();
        states.fill([0.0, 0.0]);
        filter_slice_forward(sections, &mut states, &mut y_fb);
        states.fill([0.0, 0.0]);
        filter_slice_backward(sections, &mut states, &mut y_fb);

        let mut y_bf = input.to_vec();
        states.fill([0.0, 0.0]);
        filter_slice_backward(sections, &mut states, &mut y_bf);
        states.fill([0.0, 0.0]);
        filter_slice_forward(sections, &mut states, &mut y_bf);

        let cols = 2 * order;
        let rows = if m == n { n } else { 2 * m };
        let mut mat = vec![0.0_f64; rows * cols];
        let mut delta = Vec::with_capacity(rows);

        if m == n {
            for r in 0..m {
                for c in 0..order {
                    let obs_r = obs[c * m + r];
                    let obs_rev = obs[c * m + (m - 1 - r)];
                    let s_r = s_mat[c * m + r];
                    let s_rev = s_mat[c * m + (m - 1 - r)];
                    mat[r * cols + c] = s_rev - obs_r;
                    mat[r * cols + order + c] = obs_rev - s_r;
                }
                delta.push(y_bf[r] - y_fb[r]);
            }
        } else {
            for r in 0..m {
                for c in 0..order {
                    let obs_r = obs[c * m + r];
                    let s_rev = s_mat[c * m + (m - 1 - r)];
                    mat[r * cols + c] = s_rev - obs_r;
                }
                delta.push(y_bf[r] - y_fb[r]);
            }
            for r in 0..m {
                for c in 0..order {
                    let obs_rev = obs[c * m + (m - 1 - r)];
                    let s_r = s_mat[c * m + r];
                    mat[(m + r) * cols + order + c] = obs_rev - s_r;
                }
                delta.push(y_bf[n - m + r] - y_fb[n - m + r]);
            }
        }

        let ic_opt = solve_min_norm_lstsq(&mat, rows, cols, &delta)?;
        let x0 = &ic_opt[..order];
        let x1 = &ic_opt[order..];

        out.copy_from_slice(&y_fb);
        if m == n {
            for (r, dst) in out.iter_mut().enumerate().take(m) {
                let mut w_ic = 0.0_f64;
                for c in 0..order {
                    w_ic += s_mat[c * m + (m - 1 - r)] * x0[c];
                    w_ic += obs[c * m + (m - 1 - r)] * x1[c];
                }
                *dst += w_ic;
            }
        } else {
            for (r, dst) in out.iter_mut().enumerate().take(m) {
                let mut w_ic = 0.0_f64;
                for c in 0..order {
                    w_ic += s_mat[c * m + (m - 1 - r)] * x0[c];
                }
                *dst += w_ic;
            }
            for r in 0..m {
                let mut w_ic = 0.0_f64;
                for c in 0..order {
                    w_ic += obs[c * m + (m - 1 - r)] * x1[c];
                }
                out[n - m + r] += w_ic;
            }
        }

        Ok(())
    }
}

/// Solves $\min_x \|A x - b\|_2$ with minimal norm $\|x\|_2$ via Householder QR
/// and one-sided Jacobi SVD on the reduced $\min(m, n) \times \min(m, n)$ factor.
fn solve_min_norm_lstsq(
    a_row_major: &[f64],
    rows: usize,
    cols: usize,
    rhs: &[f64],
) -> FilterResult<Vec<f64>> {
    if rows >= cols {
        let mut r_mat = a_row_major.to_vec();
        let mut qty = rhs.to_vec();
        for k in 0..cols {
            let mut norm_sq = 0.0_f64;
            for i in k..rows {
                let v = r_mat[i * cols + k];
                norm_sq += v * v;
            }
            let norm_x = norm_sq.sqrt();
            if norm_x == 0.0 {
                continue;
            }
            let sign = if r_mat[k * cols + k] >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let v0 = r_mat[k * cols + k] + sign * norm_x;
            let mut v = vec![0.0_f64; rows - k];
            v[0] = v0;
            let mut v_norm_sq = v0 * v0;
            for i in (k + 1)..rows {
                let val = r_mat[i * cols + k];
                v[i - k] = val;
                v_norm_sq += val * val;
            }
            if v_norm_sq == 0.0 {
                continue;
            }
            let beta = 2.0 / v_norm_sq;

            for j in k..cols {
                let mut dot = 0.0_f64;
                for i in k..rows {
                    dot += v[i - k] * r_mat[i * cols + j];
                }
                let scale = beta * dot;
                for i in k..rows {
                    r_mat[i * cols + j] -= scale * v[i - k];
                }
            }
            let mut dot_y = 0.0_f64;
            for i in k..rows {
                dot_y += v[i - k] * qty[i];
            }
            let scale_y = beta * dot_y;
            for i in k..rows {
                qty[i] -= scale_y * v[i - k];
            }
        }

        // Upper cols × cols block in column representation for the one-sided Jacobi SVD.
        let mut r_cols = vec![0.0_f64; cols * cols];
        for r in 0..cols {
            for c in r..cols {
                r_cols[c * cols + r] = r_mat[r * cols + c];
            }
        }
        jacobi_svd_solve(&mut r_cols, cols, &qty[..cols])
    } else {
        // Underdetermined case (rows < cols): QR on A^T (cols × rows) -> A = R^T * Q^T.
        let mut at = vec![0.0_f64; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                at[c * rows + r] = a_row_major[r * cols + c];
            }
        }
        let mut house_vecs: Vec<(usize, Vec<f64>, f64)> = Vec::with_capacity(rows);
        for k in 0..rows {
            let mut norm_sq = 0.0_f64;
            for i in k..cols {
                let v = at[i * rows + k];
                norm_sq += v * v;
            }
            let norm_x = norm_sq.sqrt();
            if norm_x == 0.0 {
                continue;
            }
            let sign = if at[k * rows + k] >= 0.0 { 1.0 } else { -1.0 };
            let v0 = at[k * rows + k] + sign * norm_x;
            let mut v = vec![0.0_f64; cols - k];
            v[0] = v0;
            let mut v_norm_sq = v0 * v0;
            for i in (k + 1)..cols {
                let val = at[i * rows + k];
                v[i - k] = val;
                v_norm_sq += val * val;
            }
            if v_norm_sq == 0.0 {
                continue;
            }
            let beta = 2.0 / v_norm_sq;
            for j in k..rows {
                let mut dot = 0.0_f64;
                for i in k..cols {
                    dot += v[i - k] * at[i * rows + j];
                }
                let scale = beta * dot;
                for i in k..cols {
                    at[i * rows + j] -= scale * v[i - k];
                }
            }
            house_vecs.push((k, v, beta));
        }

        // R^T (lower triangular matrix rows × rows) in column-major layout.
        let mut rt_cols = vec![0.0_f64; rows * rows];
        for i in 0..rows {
            for j in i..rows {
                // R[i, j] = at[i, j] => R^T[j, i] = at[i, j].
                rt_cols[i * rows + j] = at[i * rows + j];
            }
        }
        let y = jacobi_svd_solve(&mut rt_cols, rows, rhs)?;

        // x = Q * [y; 0] by applying the Householder reflections in reverse order.
        let mut x = vec![0.0_f64; cols];
        x[..rows].copy_from_slice(&y);
        for (k, v, beta) in house_vecs.into_iter().rev() {
            let mut dot = 0.0_f64;
            for i in k..cols {
                dot += v[i - k] * x[i];
            }
            let scale = beta * dot;
            for i in k..cols {
                x[i] -= scale * v[i - k];
            }
        }
        Ok(x)
    }
}

/// Solves a square `k × k` system in the minimum-norm sense via one-sided Jacobi SVD.
/// `b_cols` stores the matrix column-wise (`b_cols[col * k + row]`).
fn jacobi_svd_solve(b_cols: &mut [f64], k: usize, rhs: &[f64]) -> FilterResult<Vec<f64>> {
    let mut v_cols = vec![0.0_f64; k * k];
    for i in 0..k {
        v_cols[i * k + i] = 1.0;
    }

    let mut converged = false;
    for _ in 0..MAX_JACOBI_SWEEPS {
        let mut rotated = false;
        for p in 0..k {
            for q in (p + 1)..k {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for r in 0..k {
                    let bp = b_cols[p * k + r];
                    let bq = b_cols[q * k + r];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if gamma.abs() <= 1e-14 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta == 0.0 {
                    1.0
                } else {
                    zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..k {
                    let bp = b_cols[p * k + r];
                    let bq = b_cols[q * k + r];
                    b_cols[p * k + r] = c * bp - s * bq;
                    b_cols[q * k + r] = s * bp + c * bq;

                    let vp = v_cols[p * k + r];
                    let vq = v_cols[q * k + r];
                    v_cols[p * k + r] = c * vp - s * vq;
                    v_cols[q * k + r] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(FilterError::ConvergenceFailure {
            context: "filtfilt Gustafsson Jacobi-SVD",
            iterations: MAX_JACOBI_SWEEPS,
        });
    }

    let mut sigmas = vec![0.0_f64; k];
    let mut sigma_max = 0.0_f64;
    for (j, sig) in sigmas.iter_mut().enumerate() {
        let mut norm_sq = 0.0_f64;
        for r in 0..k {
            let v = b_cols[j * k + r];
            norm_sq += v * v;
        }
        *sig = norm_sq.sqrt();
        sigma_max = sigma_max.max(*sig);
    }

    let tol = 1e-12 * sigma_max;
    let mut x = vec![0.0_f64; k];
    for (j, &sig) in sigmas.iter().enumerate() {
        if sig <= tol {
            continue;
        }
        let mut dot = 0.0_f64;
        for (r, &br) in rhs.iter().enumerate().take(k) {
            dot += b_cols[j * k + r] * br;
        }
        let coeff = dot / (sig * sig);
        for (r, dst) in x.iter_mut().enumerate() {
            *dst += coeff * v_cols[j * k + r];
        }
    }
    Ok(x)
}

#[inline]
fn init_scaled_states(states: &mut [[f64; 2]], unit_zi: &[[f64; 2]], scale: f64) {
    for (state, zi) in states.iter_mut().zip(unit_zi.iter()) {
        *state = [zi[0] * scale, zi[1] * scale];
    }
}

#[inline]
fn process_df2t(sections: &[Biquad], states: &mut [[f64; 2]], mut x: f64) -> f64 {
    for (sec, state) in sections.iter().zip(states.iter_mut()) {
        let (b, a) = sec.coeffs();
        let y = b[0] * x + state[0];
        state[0] = b[1] * x - a[1] * y + state[1];
        state[1] = b[2] * x - a[2] * y;
        x = y;
    }
    x
}

fn filter_slice_forward(sections: &[Biquad], states: &mut [[f64; 2]], buf: &mut [f64]) {
    for sample in buf.iter_mut() {
        *sample = process_df2t(sections, states, *sample);
    }
}

fn filter_slice_backward(sections: &[Biquad], states: &mut [[f64; 2]], buf: &mut [f64]) {
    for sample in buf.iter_mut().rev() {
        *sample = process_df2t(sections, states, *sample);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digital::design_digital_zpk;
    use crate::prototypes::FilterFamily;
    use crate::transform::FilterBand;
    use approx::assert_abs_diff_eq;
    use core::f64::consts::TAU;

    #[test]
    fn scipy_golden_filtfilt_doctest_butter8() {
        // Exact SciPy example: butter(8, 0.125), fs = 2000 Hz, 2001 samples, padlen = 150.
        let fs = 2_000.0;
        let sos = SosFilter::butter_lowpass(8, 125.0, fs).unwrap();
        let n = 2_001usize;
        let mut xlow = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) / 2_000.0;
            let lo = (TAU * 5.0 * t).sin();
            let hi = (TAU * 250.0 * t).sin();
            xlow.push(lo);
            x.push(lo + hi);
        }
        let cfg = FiltfiltConfig::pad(PadType::Odd).with_pad_len(150);
        let y = sos.filtfilt_with_config(&x, cfg).unwrap();
        let max_err = y
            .iter()
            .zip(&xlow)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert_abs_diff_eq!(max_err, 9.108_618_207_478_991e-6, epsilon = 1e-8);
    }

    #[test]
    fn pad_types_and_gustafsson_short_and_irlen_behave_correctly() {
        let fs = 2_000.0;
        let sos = SosFilter::design(
            FilterFamily::Elliptic {
                ripple_db: 0.1,
                stopband_atten_db: 60.0,
            },
            4,
            FilterBand::Lowpass { cutoff_hz: 200.0 },
            fs,
        )
        .unwrap();

        // All PadType variants preserve a constant DC value scaled by |H(0)|^2.
        let dc_gain = sos.magnitude_hz(0.0, fs).unwrap();
        let expected_dc = 2.5 * dc_gain * dc_gain;
        let dc = vec![2.5; 120];
        for pad_type in [PadType::Odd, PadType::Even, PadType::Constant, PadType::None] {
            let cfg = FiltfiltConfig::pad(pad_type).with_pad_len(12);
            let y = sos.filtfilt_with_config(&dc, cfg).unwrap();
            for &v in &y {
                assert_abs_diff_eq!(v, expected_dc, epsilon = 1e-9);
            }
        }

        // Gustafsson also works on a very short signal (len = 6, where Pad fails).
        let short = [0.2, 1.0, -0.4, 0.8, 0.1, -0.6];
        assert!(matches!(
            sos.filtfilt(&short),
            Err(FilterError::SignalTooShort { .. })
        ));
        let g_short = sos
            .filtfilt_with_config(&short, FiltfiltConfig::gust())
            .unwrap();
        assert_eq!(g_short.len(), short.len());
        assert!(g_short.iter().all(|v| v.is_finite()));

        // In the interior, Gustafsson reaches the exact DC limit scaled by |H(0)|^2
        // (at the edges, even-order Elliptic deviates slightly because |H(1)| != 1).
        let dc_long = vec![2.5; 320];
        let g_dc = sos
            .filtfilt_with_config(&dc_long, FiltfiltConfig::gust())
            .unwrap();
        for &v in &g_dc[130..190] {
            assert_abs_diff_eq!(v, expected_dc, epsilon = 1e-9);
        }

        // For a unity-DC filter (Butterworth), Gustafsson preserves DC exactly across all samples.
        let butter = SosFilter::butter_lowpass(4, 200.0, fs).unwrap();
        let g_butter_dc = butter
            .filtfilt_with_config(&dc, FiltfiltConfig::gust())
            .unwrap();
        for &v in &g_butter_dc {
            assert_abs_diff_eq!(v, 2.5, epsilon = 1e-10);
        }

        // Time-reversal symmetry: gust(rev(x)) == rev(gust(x)).
        let rev_short: Vec<f64> = short.iter().copied().rev().collect();
        let g_rev = sos
            .filtfilt_with_config(&rev_short, FiltfiltConfig::gust())
            .unwrap();
        for (a, b) in g_short.iter().zip(g_rev.iter().rev()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-11);
        }

        // irlen acceleration matches on a long signal.
        let zpk = design_digital_zpk(
            FilterFamily::Elliptic {
                ripple_db: 0.1,
                stopband_atten_db: 60.0,
            },
            4,
            FilterBand::Lowpass { cutoff_hz: 200.0 },
            fs,
        )
        .unwrap();
        let r_max = zpk.poles().iter().map(|p| p.norm()).fold(0.0_f64, f64::max);
        let irlen = ((1e-9_f64.ln() / r_max.ln()).ceil() as usize).max(16);
        let long: Vec<f64> = (0..600)
            .map(|i| (TAU * 40.0 * (i as f64) / fs).sin() + 0.3 * (TAU * 500.0 * (i as f64) / fs).sin())
            .collect();
        let g_full = sos
            .filtfilt_with_config(&long, FiltfiltConfig::gust())
            .unwrap();
        let g_ir = sos
            .filtfilt_with_config(&long, FiltfiltConfig::gust().with_irlen(irlen))
            .unwrap();
        for (a, b) in g_full.iter().zip(&g_ir) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-7);
        }
    }
}
