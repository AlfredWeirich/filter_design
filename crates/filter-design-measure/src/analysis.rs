//! Analysis of acoustic and electrical measurements:
//! * Cross-correlation delay estimation (with parabolic sub-sample refinement).
//! * Farina log-sweep deconvolution (Kirkeby regularisation) incl. THD, $k_2$ and $k_3$ analysis.
//! * Fast Walsh-Hadamard transform (FHT) for maximum-length sequences (MLS).
//! * Time windowing / quasi-anechoic gating, `.frd` export and fractional-octave smoothing.
//! * Welch $H_1(f)$ estimation with coherence $\gamma^2(f)$ and two-channel impedance
//!   measurement → `.zma`.
//!
//! ```
//! use filter_design_measure::{MlsSequence, deconvolve_mls, generate_mls};
//!
//! let mls: MlsSequence = generate_mls(8, -6.0)?;
//! let ir = deconvolve_mls(&mls, &mls.samples, 48_000.0)?;
//! assert_eq!(ir.peak_index(), 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::{PI, TAU};

use filter_design::FilterError;
use filter_design::math::fft::fft_in_place;
use filter_design_lsp::{FrdCurve, ImpedanceMeasurement, ZmaCurve};
use num_complex::Complex64;

use crate::error::{MeasureError, MeasureResult};
use crate::stimulus::{LogSweep, MlsSequence};

/// Discrete impulse response including the estimated direct-sound arrival time.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpulseResponse {
    /// Impulse response samples $h\[n\]$.
    pub samples: Vec<f64>,
    /// Sample rate in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Estimated start / peak index of the direct sound in samples.
    pub onset_samples: usize,
}

impl ImpulseResponse {
    /// Returns the index of the sample with the largest magnitude (`0` for an empty response).
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::ImpulseResponse;
    ///
    /// let ir = ImpulseResponse {
    ///     samples: vec![0.0, 0.2, -0.9, 0.1],
    ///     sample_rate_hz: 48_000.0,
    ///     onset_samples: 2,
    /// };
    /// assert_eq!(ir.peak_index(), 2);
    /// ```
    pub fn peak_index(&self) -> usize {
        self.samples
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map_or(0, |(i, _)| i)
    }
}

/// Result of the cross-correlation delay estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DelayEstimate {
    /// Integer delay in samples (`> 0`: `recorded` lags behind `reference`).
    pub delay_samples: isize,
    /// Parabolically refined sub-sample delay in samples.
    pub subsample_delay_samples: f64,
    /// Delay in seconds.
    pub delay_seconds: f64,
    /// Normalised correlation peak value (absolute).
    pub peak_correlation: f64,
}

/// Estimates the delay between `reference` and `recorded` via FFT cross-correlation.
///
/// # Arguments
/// * `reference` – reference (stimulus) signal.
/// * `recorded` – recorded signal.
/// * `sample_rate_hz` – sample rate in Hz (finite, `> 0`).
/// * `causal_only` – if `true`, only non-negative delays are considered.
///
/// # Returns
/// A [`DelayEstimate`] with integer and sub-sample delay.
///
/// # Errors
/// An error for empty signals or an invalid sample rate.
///
/// # Examples
/// ```
/// use filter_design_measure::{NoiseConfig, estimate_delay_samples, generate_white_noise};
///
/// let x = generate_white_noise(NoiseConfig::new(48_000.0, 4096, 11))?;
/// let mut y = vec![0.0; 100];
/// y.extend_from_slice(&x);
/// let est = estimate_delay_samples(&x, &y, 48_000.0, true)?;
/// assert_eq!(est.delay_samples, 100);
/// assert!((est.delay_seconds - 100.0 / 48_000.0).abs() < 1e-6);
/// assert!(estimate_delay_samples(&[], &y, 48_000.0, true).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn estimate_delay_samples(
    reference: &[f64],
    recorded: &[f64],
    sample_rate_hz: f64,
    causal_only: bool,
) -> MeasureResult<DelayEstimate> {
    if reference.is_empty() || recorded.is_empty() {
        return Err(FilterError::SignalTooShort {
            len: reference.len().min(recorded.len()),
            min_len: 1,
        }
        .into());
    }
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "sample_rate_hz",
            value: sample_rate_hz,
            reason: "muss endlich und > 0 Hz sein",
        });
    }

    let n_fft = (reference.len() + recorded.len()).next_power_of_two();
    let mut ref_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut rec_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    for (dst, &s) in ref_buf.iter_mut().zip(reference) {
        *dst = Complex64::new(s, 0.0);
    }
    for (dst, &s) in rec_buf.iter_mut().zip(recorded) {
        *dst = Complex64::new(s, 0.0);
    }
    fft_in_place(&mut ref_buf, false);
    fft_in_place(&mut rec_buf, false);
    for (r, x) in rec_buf.iter_mut().zip(&ref_buf) {
        *r *= x.conj();
    }
    fft_in_place(&mut rec_buf, true);

    let max_pos = recorded.len().min(n_fft / 2);
    let max_neg = if causal_only {
        0
    } else {
        reference.len().min(n_fft / 2)
    };

    let mut best_lag = 0isize;
    let mut best_idx = 0usize;
    let mut best_abs = -1.0_f64;

    for (lag, item) in rec_buf.iter().enumerate().take(max_pos) {
        let v = item.re.abs();
        if v > best_abs {
            best_abs = v;
            best_lag = lag as isize;
            best_idx = lag;
        }
    }
    for neg in 1..max_neg {
        let idx = n_fft - neg;
        let v = rec_buf[idx].re.abs();
        if v > best_abs {
            best_abs = v;
            best_lag = -(neg as isize);
            best_idx = idx;
        }
    }

    // Parabolic 3-point interpolation for sub-sample accuracy.
    let y0 = rec_buf[(best_idx + n_fft - 1) % n_fft].re.abs();
    let y1 = rec_buf[best_idx].re.abs();
    let y2 = rec_buf[(best_idx + 1) % n_fft].re.abs();
    let denom = y0 - 2.0 * y1 + y2;
    let frac = if denom.abs() > 1e-30 {
        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let sub = (best_lag as f64) + frac;

    let e_ref: f64 = reference.iter().map(|&v| v * v).sum();
    let e_rec: f64 = recorded.iter().map(|&v| v * v).sum();
    let norm = (e_ref * e_rec).sqrt().max(1e-30);
    let peak_correlation = (best_abs * (n_fft as f64) / norm).clamp(0.0, 1.0);

    Ok(DelayEstimate {
        delay_samples: best_lag,
        subsample_delay_samples: sub,
        delay_seconds: sub / sample_rate_hz,
        peak_correlation,
    })
}

/// Configuration of the Farina log-sweep deconvolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepDeconvConfig {
    /// Relative Kirkeby regularisation inside `[f_start, f_end]`.
    pub reg_in_band: f64,
    /// Relative Kirkeby regularisation outside the sweep band.
    pub reg_out_of_band: f64,
    /// Number of harmonic analysis points (`0` disables the THD computation).
    pub harmonic_points: usize,
}

impl Default for SweepDeconvConfig {
    fn default() -> Self {
        Self {
            reg_in_band: 1e-10,
            reg_out_of_band: 1e-1,
            harmonic_points: 120,
        }
    }
}

/// Harmonic distortion curves ($k_2$, $k_3$, THD) from a Farina log sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicDistortionCurve {
    /// Fundamental frequencies in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Fundamental level in $\text{dB}$.
    pub fundamental_db: Vec<f64>,
    /// Relative 2nd-order distortion $k_2$ in percent (`0..`).
    pub k2_percent: Vec<f64>,
    /// Relative 3rd-order distortion $k_3$ in percent (`0..`).
    pub k3_percent: Vec<f64>,
    /// Total harmonic distortion $\text{THD} = \sqrt{k_2^2 + k_3^2}$ in percent.
    pub thd_percent: Vec<f64>,
}

/// Result of the Farina log-sweep deconvolution.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepAnalysisResult {
    /// Linear impulse response $h_1\[n\]$.
    pub impulse_response: ImpulseResponse,
    /// Optional harmonic distortion ($k_2$, $k_3$, THD).
    pub harmonics: Option<HarmonicDistortionCurve>,
}

/// Deconvolves a recorded log-sweep response using the ideal sweep.
///
/// # Arguments
/// * `sweep` – the generated stimulus (see [`crate::generate_log_sweep`]).
/// * `recording` – the recorded response (at least 16 samples).
/// * `config` – regularisation and harmonic-analysis settings.
///
/// # Returns
/// The linear impulse response and, if `config.harmonic_points > 0`, the harmonic distortion curves.
///
/// # Errors
/// An error for too short recordings or invalid regularisation settings.
///
/// # Examples
/// ```
/// use filter_design_measure::{
///     LogSweepConfig, SweepDeconvConfig, deconvolve_sweep, generate_log_sweep,
/// };
///
/// let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 0.5))?;
/// let rec = sweep.with_post_silence(0.05)?; // ideal loopback
/// let res = deconvolve_sweep(&sweep, &rec, SweepDeconvConfig::default())?;
/// assert_eq!(res.impulse_response.sample_rate_hz, 48_000.0);
/// assert!(res.harmonics.is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn deconvolve_sweep(
    sweep: &LogSweep,
    recording: &[f64],
    config: SweepDeconvConfig,
) -> MeasureResult<SweepAnalysisResult> {
    deconvolve_sweep_with_ref(sweep, recording, None, config)
}

/// Deconvolves a recorded log-sweep response with an optional loopback reference channel
/// (removes the sound-card delay and frequency response).
///
/// # Arguments
/// * `sweep` – the generated stimulus.
/// * `recording` – the recorded device-under-test response.
/// * `loopback_ref` – optional simultaneously recorded loopback of the stimulus; `None` uses
///   the ideal sweep.
/// * `config` – regularisation and harmonic-analysis settings.
///
/// # Errors
/// An error for too short recordings or invalid regularisation settings.
///
/// # Examples
/// ```
/// use filter_design_measure::{
///     LogSweepConfig, SweepDeconvConfig, deconvolve_sweep_with_ref, generate_log_sweep,
/// };
///
/// let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 0.5))?;
/// let stim = sweep.with_post_silence(0.05)?;
/// // Device response: attenuation by 6 dB; loopback: the stimulus itself.
/// let rec: Vec<f64> = stim.iter().map(|x| 0.5 * x).collect();
/// let cfg = SweepDeconvConfig { harmonic_points: 0, ..Default::default() };
/// let res = deconvolve_sweep_with_ref(&sweep, &rec, Some(&stim), cfg)?;
/// assert!(res.harmonics.is_none());
/// assert!(res.impulse_response.peak_index() < res.impulse_response.samples.len());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn deconvolve_sweep_with_ref(
    sweep: &LogSweep,
    recording: &[f64],
    loopback_ref: Option<&[f64]>,
    config: SweepDeconvConfig,
) -> MeasureResult<SweepAnalysisResult> {
    if recording.len() < 16 {
        return Err(FilterError::SignalTooShort {
            len: recording.len(),
            min_len: 16,
        }
        .into());
    }
    if !config.reg_in_band.is_finite()
        || config.reg_in_band <= 0.0
        || !config.reg_out_of_band.is_finite()
        || config.reg_out_of_band < config.reg_in_band
    {
        return Err(MeasureError::InvalidParameter {
            name: "reg_in_band",
            value: config.reg_in_band,
            reason: "es muss 0 < reg_in_band <= reg_out_of_band gelten",
        });
    }

    let ref_slice = loopback_ref.unwrap_or(&sweep.samples);
    let n_fft = (recording.len() + ref_slice.len()).next_power_of_two();
    let fs = sweep.config.sample_rate_hz;
    let f1 = sweep.config.f_start_hz;
    let f2 = sweep.config.f_end_hz;

    let mut s_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut y_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    for (dst, &v) in s_buf.iter_mut().zip(ref_slice) {
        *dst = Complex64::new(v, 0.0);
    }
    for (dst, &v) in y_buf.iter_mut().zip(recording) {
        *dst = Complex64::new(v, 0.0);
    }
    fft_in_place(&mut s_buf, false);
    fft_in_place(&mut y_buf, false);

    let max_power = s_buf
        .iter()
        .map(|c| c.norm_sqr())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let f_lo_out = (0.7 * f1).max(1e-3);
    let f_hi_out = (1.25 * f2).min(0.49 * fs);

    let mut h_spec = vec![Complex64::new(0.0, 0.0); n_fft];
    for k in 0..n_fft {
        let k_sym = if k <= n_fft / 2 { k } else { n_fft - k };
        let fk = (k_sym as f64) * fs / (n_fft as f64);
        let weight = if fk >= f1 && fk <= f2 {
            0.0
        } else if fk <= f_lo_out || fk >= f_hi_out {
            1.0
        } else if fk < f1 {
            let t = (f1.ln() - fk.ln()) / (f1.ln() - f_lo_out.ln());
            0.5 * (1.0 - (PI * t.clamp(0.0, 1.0)).cos())
        } else {
            let t = (fk.ln() - f2.ln()) / (f_hi_out.ln() - f2.ln());
            0.5 * (1.0 - (PI * t.clamp(0.0, 1.0)).cos())
        };
        let eps = max_power * (config.reg_in_band + weight * (config.reg_out_of_band - config.reg_in_band));
        let s = s_buf[k];
        h_spec[k] = y_buf[k] * s.conj() / (s.norm_sqr() + eps);
    }

    let mut h_time = h_spec;
    fft_in_place(&mut h_time, true);

    let ir_len = recording.len().min(n_fft);
    let samples: Vec<f64> = h_time[..ir_len].iter().map(|c| c.re).collect();
    let mut ir = ImpulseResponse {
        samples,
        sample_rate_hz: fs,
        onset_samples: 0,
    };
    let peak_idx = ir.peak_index();
    ir.onset_samples = peak_idx;

    let harmonics = if config.harmonic_points >= 2 {
        extract_farina_harmonics(&h_time, sweep, peak_idx, config.harmonic_points)?
    } else {
        None
    };

    Ok(SweepAnalysisResult {
        impulse_response: ir,
        harmonics,
    })
}

fn extract_windowed_harmonic_mag(
    h_full: &[Complex64],
    center_idx: usize,
    half_pre: usize,
    half_post: usize,
    fft_size: usize,
) -> Vec<Complex64> {
    let n = h_full.len();
    let mut buf = vec![Complex64::new(0.0, 0.0); fft_size];
    let pre = half_pre.min(fft_size / 2 - 1);
    let post = half_post.min(fft_size / 2 - 1);

    buf[0] = Complex64::new(h_full[center_idx].re, 0.0);
    for d in 1..=post {
        let w = if d > post / 2 {
            let t = (d - post / 2) as f64 / ((post - post / 2).max(1) as f64);
            0.5 * (1.0 + (PI * t).cos())
        } else {
            1.0
        };
        buf[d] = Complex64::new(h_full[(center_idx + d) % n].re * w, 0.0);
    }
    for d in 1..=pre {
        let w = if d > pre / 2 {
            let t = (d - pre / 2) as f64 / ((pre - pre / 2).max(1) as f64);
            0.5 * (1.0 + (PI * t).cos())
        } else {
            1.0
        };
        buf[fft_size - d] = Complex64::new(h_full[(center_idx + n - d) % n].re * w, 0.0);
    }
    fft_in_place(&mut buf, false);
    buf
}

fn interp_mag(spec: &[Complex64], fs: f64, freq_hz: f64) -> f64 {
    let n = spec.len();
    let pos = (freq_hz * (n as f64) / fs).clamp(0.0, ((n / 2) - 1) as f64);
    let i0 = pos as usize;
    let frac = pos - (i0 as f64);
    let m0 = spec[i0].norm();
    let m1 = spec[i0 + 1].norm();
    m0 + frac * (m1 - m0)
}

fn extract_farina_harmonics(
    h_full: &[Complex64],
    sweep: &LogSweep,
    peak_idx: usize,
    num_points: usize,
) -> MeasureResult<Option<HarmonicDistortionCurve>> {
    let n = h_full.len();
    let fs = sweep.config.sample_rate_hz;
    let dn2 = sweep.harmonic_offset_samples(2)?;
    let dn3 = sweep.harmonic_offset_samples(3)?;
    let gap23 = (dn3 - dn2).abs();
    if gap23 < 32.0 || dn2 < 32.0 || dn3 >= (n / 2) as f64 {
        return Ok(None);
    }

    let half2 = (0.4 * dn2.min(gap23)) as usize;
    let half3 = (0.4 * gap23) as usize;
    let h_fft = ((2 * half2.max(half3)).next_power_of_two()).max(4096);

    let c2 = (peak_idx + n - (dn2.round() as usize % n)) % n;
    let c3 = (peak_idx + n - (dn3.round() as usize % n)) % n;

    let s1 = extract_windowed_harmonic_mag(h_full, peak_idx, half2, half2, h_fft);
    let s2 = extract_windowed_harmonic_mag(h_full, c2, half2, half2, h_fft);
    let s3 = extract_windowed_harmonic_mag(h_full, c3, half3, half3, h_fft);

    let f_lo = sweep.config.f_start_hz * 1.2;
    let f_hi = (sweep.config.f_end_hz / 3.0).min(0.45 * fs / 3.0);
    if f_lo >= f_hi {
        return Ok(None);
    }
    let freqs_hz = filter_design::log_freq_grid(f_lo, f_hi, num_points)?;
    let mut fundamental_db = Vec::with_capacity(num_points);
    let mut k2_percent = Vec::with_capacity(num_points);
    let mut k3_percent = Vec::with_capacity(num_points);
    let mut thd_percent = Vec::with_capacity(num_points);

    for &f in &freqs_hz {
        let m1 = interp_mag(&s1, fs, f).max(1e-30);
        let m2 = interp_mag(&s2, fs, 2.0 * f);
        let m3 = interp_mag(&s3, fs, 3.0 * f);
        let k2 = 100.0 * (m2 / m1);
        let k3 = 100.0 * (m3 / m1);
        fundamental_db.push(20.0 * m1.log10());
        k2_percent.push(k2);
        k3_percent.push(k3);
        thd_percent.push((k2 * k2 + k3 * k3).sqrt());
    }

    Ok(Some(HarmonicDistortionCurve {
        freqs_hz,
        fundamental_db,
        k2_percent,
        k3_percent,
        thd_percent,
    }))
}

/// Performs a fast Sylvester-Walsh-Hadamard transform *in place* on a buffer
/// of power-of-two length `2^m`.
fn fwht_in_place(buf: &mut [f64]) {
    let n = buf.len();
    let mut step = 1usize;
    while step < n {
        let jump = step << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..step {
                let u = buf[i + j];
                let v = buf[i + j + step];
                buf[i + j] = u + v;
                buf[i + j + step] = u - v;
            }
            i += jump;
        }
        step = jump;
    }
}

/// Deconvolves an MLS recording via the fast Walsh-Hadamard transform (FHT).
///
/// * For `recording.len() == L` the single period is deconvolved directly.
/// * For `recording.len() >= 2 * L` period `0` (warm-up / transient period) is discarded and
///   all further complete periods are averaged coherently.
///
/// # Arguments
/// * `mls` – the generated sequence (see [`crate::generate_mls`]).
/// * `recording` – recorded response, at least one period long.
/// * `sample_rate_hz` – sample rate in Hz (finite, `> 0`).
///
/// # Returns
/// The impulse response with `onset_samples` set to its peak index.
///
/// # Errors
/// An error for an invalid sample rate or a recording shorter than one period.
///
/// # Examples
/// ```
/// use filter_design_measure::{deconvolve_mls, generate_mls};
///
/// let mls = generate_mls(9, -6.0)?;
/// let period = mls.len();
/// // Circularly delayed by 25 samples.
/// let rec: Vec<f64> = (0..period).map(|n| mls.samples[(n + period - 25) % period]).collect();
/// let ir = deconvolve_mls(&mls, &rec, 48_000.0)?;
/// assert_eq!(ir.onset_samples, 25);
/// assert!((ir.samples[25] - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn deconvolve_mls(
    mls: &MlsSequence,
    recording: &[f64],
    sample_rate_hz: f64,
) -> MeasureResult<ImpulseResponse> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "sample_rate_hz",
            value: sample_rate_hz,
            reason: "muss endlich und > 0 Hz sein",
        });
    }
    let period = mls.len();
    if recording.len() < period {
        return Err(FilterError::SignalTooShort {
            len: recording.len(),
            min_len: period,
        }
        .into());
    }

    let num_periods = recording.len() / period;
    let mut y_avg = vec![0.0_f64; period];
    if num_periods == 1 {
        y_avg.copy_from_slice(&recording[..period]);
    } else {
        let used = num_periods - 1;
        let inv = 1.0 / (used as f64);
        for p in 1..num_periods {
            let start = p * period;
            for (dst, &s) in y_avg.iter_mut().zip(&recording[start..start + period]) {
                *dst += s;
            }
        }
        for dst in &mut y_avg {
            *dst *= inv;
        }
    }

    let order = mls.order as usize;
    let w_len = period + 1; // 2^m
    let mut w = vec![0.0_f64; w_len];
    for (n, &st) in mls.state_perm.iter().enumerate() {
        w[st as usize] = y_avg[n];
    }
    fwht_in_place(&mut w);

    let w0 = w[0];
    let scale = 1.0 / (mls.amplitude * (w_len as f64));
    let mut samples = Vec::with_capacity(period);
    for k in 0..period {
        let mut mask = 0usize;
        for r in 0..order {
            let idx = (mls.basis_times[r] + period - k) % period;
            if mls.bits[idx] != 0 {
                mask |= 1usize << r;
            }
        }
        samples.push((w[mask] - w0) * scale);
    }

    let mut ir = ImpulseResponse {
        samples,
        sample_rate_hz,
        onset_samples: 0,
    };
    ir.onset_samples = ir.peak_index();
    Ok(ir)
}

/// Configuration for time windowing (quasi-anechoic gating) and FFT evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateConfig {
    /// Constant region before the direct-sound anchor in seconds.
    pub pre_flat_seconds: f64,
    /// Raised-cosine fade-in region before `pre_flat_seconds` in seconds.
    pub pre_fade_seconds: f64,
    /// Constant region after the direct-sound anchor in seconds.
    pub post_flat_seconds: f64,
    /// Raised-cosine fade-out region after `post_flat_seconds` in seconds.
    pub post_fade_seconds: f64,
    /// FFT size (power of two recommended, `>= 64`).
    pub fft_size: usize,
    /// Removes the direct-sound delay by circularly shifting `onset_samples` to index `0`.
    pub remove_arrival_delay: bool,
}

impl GateConfig {
    /// Creates a typical quasi-anechoic window with a safety margin before the first room
    /// reflection (`first_reflection_margin_seconds`, e.g. `0.008` s).
    ///
    /// # Arguments
    /// * `sample_rate_hz` – sample rate in Hz.
    /// * `first_reflection_margin_seconds` – time between direct sound and first reflection.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::GateConfig;
    ///
    /// let gate = GateConfig::quasi_anechoic(48_000.0, 0.008);
    /// assert!(gate.fft_size.is_power_of_two() && gate.fft_size >= 4096);
    /// assert!(gate.remove_arrival_delay);
    /// assert!((gate.post_flat_seconds + gate.post_fade_seconds - 0.008).abs() < 1e-12);
    /// ```
    pub fn quasi_anechoic(sample_rate_hz: f64, first_reflection_margin_seconds: f64) -> Self {
        let post_total = first_reflection_margin_seconds.max(0.001);
        let min_fft = ((post_total * 4.0 * sample_rate_hz).ceil() as usize)
            .max(4096)
            .next_power_of_two();
        Self {
            pre_flat_seconds: 0.0005,
            pre_fade_seconds: 0.0015,
            post_flat_seconds: 0.45 * post_total,
            post_fade_seconds: 0.55 * post_total,
            fft_size: min_fft,
            remove_arrival_delay: true,
        }
    }
}

/// Applies an asymmetric raised-cosine time window centred on `ir.onset_samples`.
///
/// # Arguments
/// * `ir` – impulse response to window.
/// * `config` – gate timing and FFT size.
///
/// # Returns
/// The windowed samples, zero-padded to `config.fft_size`.
///
/// # Errors
/// An error for an invalid gate configuration.
///
/// # Examples
/// ```
/// use filter_design_measure::{GateConfig, ImpulseResponse, apply_time_gate};
///
/// let mut samples = vec![0.0; 2048];
/// samples[100] = 1.0;
/// let ir = ImpulseResponse { samples, sample_rate_hz: 48_000.0, onset_samples: 100 };
/// let gate = GateConfig::quasi_anechoic(48_000.0, 0.008);
/// let windowed = apply_time_gate(&ir, gate)?;
/// assert_eq!(windowed.len(), gate.fft_size);
/// // With `remove_arrival_delay` the direct sound is moved to index 0.
/// assert!((windowed[0] - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn apply_time_gate(ir: &ImpulseResponse, config: GateConfig) -> MeasureResult<Vec<f64>> {
    if ir.samples.is_empty() {
        return Err(FilterError::SignalTooShort { len: 0, min_len: 1 }.into());
    }
    if config.fft_size < 16 {
        return Err(MeasureError::InvalidParameter {
            name: "fft_size",
            value: config.fft_size as f64,
            reason: "muss >= 16 sein",
        });
    }
    let fs = ir.sample_rate_hz;
    let pre_flat = (config.pre_flat_seconds.max(0.0) * fs).round() as usize;
    let pre_fade = (config.pre_fade_seconds.max(0.0) * fs).round() as usize;
    let post_flat = (config.post_flat_seconds.max(0.0) * fs).round() as usize;
    let post_fade = (config.post_fade_seconds.max(0.0) * fs).round() as usize;
    let anchor = ir.onset_samples.min(ir.samples.len() - 1);

    let mut out = vec![0.0_f64; config.fft_size];
    if config.remove_arrival_delay {
        out[0] = ir.samples[anchor];
        let max_post = (post_flat + post_fade).min(config.fft_size / 2 - 1);
        for (d, dst) in out.iter_mut().enumerate().take(max_post + 1).skip(1) {
            let Some(&s) = ir.samples.get(anchor + d) else {
                break;
            };
            let w = if d <= post_flat || post_fade == 0 {
                1.0
            } else {
                let t = ((d - post_flat) as f64) / (post_fade as f64);
                0.5 * (1.0 + (PI * t.clamp(0.0, 1.0)).cos())
            };
            *dst = s * w;
        }
        let max_pre = (pre_flat + pre_fade).min(config.fft_size / 2 - 1);
        for d in 1..=max_pre {
            if d > anchor {
                break;
            }
            let s = ir.samples[anchor - d];
            let w = if d <= pre_flat || pre_fade == 0 {
                1.0
            } else {
                let t = ((d - pre_flat) as f64) / (pre_fade as f64);
                0.5 * (1.0 + (PI * t.clamp(0.0, 1.0)).cos())
            };
            out[config.fft_size - d] = s * w;
        }
    } else {
        let len = ir.samples.len().min(config.fft_size);
        for (i, dst) in out.iter_mut().take(len).enumerate() {
            let w = if i >= anchor {
                let d = i - anchor;
                if d <= post_flat {
                    1.0
                } else if d <= post_flat + post_fade && post_fade > 0 {
                    let t = ((d - post_flat) as f64) / (post_fade as f64);
                    0.5 * (1.0 + (PI * t).cos())
                } else {
                    0.0
                }
            } else {
                let d = anchor - i;
                if d <= pre_flat {
                    1.0
                } else if d <= pre_flat + pre_fade && pre_fade > 0 {
                    let t = ((d - pre_flat) as f64) / (pre_fade as f64);
                    0.5 * (1.0 + (PI * t).cos())
                } else {
                    0.0
                }
            };
            *dst = ir.samples[i] * w;
        }
    }
    Ok(out)
}

/// Converts an impulse response into an `.frd` curve via time gating and FFT.
///
/// # Arguments
/// * `ir` – impulse response.
/// * `gate` – gating configuration.
/// * `f_min_hz`, `f_max_hz` – exported frequency range, `0 < f_min < f_max < fs / 2`.
/// * `use_minimum_phase` – replace the phase by the minimum-phase reconstruction.
///
/// # Errors
/// An error for an invalid frequency range or gate configuration.
///
/// # Examples
/// ```
/// use filter_design_measure::{GateConfig, ImpulseResponse, ir_to_frd};
///
/// let mut samples = vec![0.0; 2048];
/// samples[64] = 1.0; // ideal flat response
/// let ir = ImpulseResponse { samples, sample_rate_hz: 48_000.0, onset_samples: 64 };
/// let gate = GateConfig::quasi_anechoic(48_000.0, 0.008);
/// let frd = ir_to_frd(&ir, gate, 100.0, 10_000.0, false)?;
/// assert!(frd.spl_db_at_hz(1000.0).abs() < 0.1);
/// assert!(ir_to_frd(&ir, gate, 100.0, 30_000.0, false).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn ir_to_frd(
    ir: &ImpulseResponse,
    gate: GateConfig,
    f_min_hz: f64,
    f_max_hz: f64,
    use_minimum_phase: bool,
) -> MeasureResult<FrdCurve> {
    if !f_min_hz.is_finite()
        || !f_max_hz.is_finite()
        || f_min_hz <= 0.0
        || f_min_hz >= f_max_hz
        || f_max_hz >= 0.5 * ir.sample_rate_hz
    {
        return Err(MeasureError::InvalidParameter {
            name: "f_max_hz",
            value: f_max_hz,
            reason: "es muss 0 < f_min_hz < f_max_hz < sample_rate_hz / 2 gelten",
        });
    }

    let gated = apply_time_gate(ir, gate)?;
    let n = gated.len();
    let mut buf: Vec<Complex64> = gated.into_iter().map(|v| Complex64::new(v, 0.0)).collect();
    fft_in_place(&mut buf, false);

    let mut freqs = Vec::new();
    let mut spl_db = Vec::new();
    let mut phase_deg = Vec::new();
    for (k, &c) in buf.iter().enumerate().take(n / 2 + 1).skip(1) {
        let fk = (k as f64) * ir.sample_rate_hz / (n as f64);
        if fk < f_min_hz || fk > f_max_hz {
            continue;
        }
        let mag = c.norm().max(1e-12);
        freqs.push(fk);
        spl_db.push(20.0 * mag.log10());
        phase_deg.push(c.arg().to_degrees());
    }

    let frd = FrdCurve::new(freqs, spl_db, Some(phase_deg))?;
    if use_minimum_phase {
        Ok(frd.with_minimum_phase()?)
    } else {
        Ok(frd)
    }
}

/// Power-based fractional-octave smoothing of a level response in dB
/// (e.g. `octave_fraction = 6.0` for 1/6 octave).
///
/// # Arguments
/// * `freqs_hz` – frequencies in Hz.
/// * `mag_db` – levels in dB (same length as `freqs_hz`).
/// * `octave_fraction` – `N` of `1/N` octave smoothing (`> 0`).
///
/// # Errors
/// An error for mismatched lengths or an invalid fraction.
///
/// # Examples
/// ```
/// use filter_design_measure::smooth_fractional_octave_db;
///
/// let freqs: Vec<f64> = (1..=100).map(|i| 100.0 * i as f64).collect();
/// let mut db = vec![80.0; freqs.len()];
/// db[50] = 60.0; // narrow dip
/// let sm = smooth_fractional_octave_db(&freqs, &db, 3.0)?;
/// assert!(sm[50] > 70.0);
/// assert!(smooth_fractional_octave_db(&freqs, &db[..10], 3.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn smooth_fractional_octave_db(
    freqs_hz: &[f64],
    mag_db: &[f64],
    octave_fraction: f64,
) -> MeasureResult<Vec<f64>> {
    if freqs_hz.len() != mag_db.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: freqs_hz.len(),
            actual: mag_db.len(),
        }
        .into());
    }
    if freqs_hz.len() < 2 {
        return Err(FilterError::InvalidGridSize {
            count: freqs_hz.len(),
            min: 2,
        }
        .into());
    }
    if !octave_fraction.is_finite() || octave_fraction <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "octave_fraction",
            value: octave_fraction,
            reason: "muss endlich und > 0 sein (z. B. 6.0 für 1/6-Oktave)",
        });
    }

    let half_bw_oct = 0.5 / octave_fraction;
    let log2_f: Vec<f64> = freqs_hz.iter().map(|&f| f.log2()).collect();
    let power: Vec<f64> = mag_db.iter().map(|&db| 10.0_f64.powf(db / 10.0)).collect();
    let mut out = Vec::with_capacity(freqs_hz.len());

    for &f0 in &log2_f {
        let mut p_sum = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (&fj, &pj) in log2_f.iter().zip(&power) {
            let d = (fj - f0).abs();
            if d <= half_bw_oct {
                let w = 0.5 * (1.0 + (PI * d / half_bw_oct).cos());
                p_sum += w * pj;
                w_sum += w;
            }
        }
        let smoothed_p = if w_sum > 0.0 {
            (p_sum / w_sum).max(1e-30)
        } else {
            1e-30
        };
        out.push(10.0 * smoothed_p.log10());
    }
    Ok(out)
}

/// Smooths the magnitude response of an `.frd` curve with fractional-octave smoothing.
///
/// A measured phase is preserved unchanged.
///
/// # Arguments
/// * `frd` – input curve.
/// * `octave_fraction` – `N` of `1/N` octave smoothing (`> 0`).
///
/// # Errors
/// An error for an invalid fraction.
///
/// # Examples
/// ```
/// use filter_design_lsp::FrdCurve;
/// use filter_design_measure::smooth_frd_fractional_octave;
///
/// let freqs: Vec<f64> = (1..=50).map(|i| 200.0 * i as f64).collect();
/// let frd = FrdCurve::new(freqs.clone(), vec![90.0; freqs.len()], None)?;
/// let smoothed = smooth_frd_fractional_octave(&frd, 6.0)?;
/// assert!((smoothed.spl_db_at_hz(1000.0) - 90.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn smooth_frd_fractional_octave(
    frd: &FrdCurve,
    octave_fraction: f64,
) -> MeasureResult<FrdCurve> {
    let smoothed = smooth_fractional_octave_db(frd.freqs_hz(), frd.spl_db(), octave_fraction)?;
    let phase = frd
        .has_measured_phase()
        .then(|| frd.phase_deg().to_vec());
    Ok(FrdCurve::new(frd.freqs_hz().to_vec(), smoothed, phase)?)
}

/// Configuration of the Welch $H_1(f)$ spectral estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelchConfig {
    /// Segment length in samples (power of two recommended).
    pub segment_size: usize,
    /// Overlap ratio in `[0.0, 0.9]` (typically `0.5`).
    pub overlap_ratio: f64,
    /// Pre-aligns `reference` and `recorded` to the estimated group delay to avoid
    /// window coherence loss caused by a delay offset.
    pub auto_align_delay: bool,
}

impl Default for WelchConfig {
    fn default() -> Self {
        Self {
            segment_size: 4096,
            overlap_ratio: 0.5,
            auto_align_delay: true,
        }
    }
}

/// Result of the Welch $H_1(f)$ and coherence estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct H1Spectrum {
    /// Frequency bins in $\text{Hz}$ (`0 ..= f_s / 2`).
    pub freqs_hz: Vec<f64>,
    /// Complex transfer function $H_1(f) = S_{xy} / S_{xx}$ including the bulk delay.
    pub h1: Vec<Complex64>,
    /// Delay-compensated complex transfer function.
    pub h1_aligned: Vec<Complex64>,
    /// Magnitude-squared coherence $\gamma^2(f) = |S_{xy}|^2 / (S_{xx} S_{yy}) \in [0, 1]$.
    pub coherence: Vec<f64>,
    /// Estimated integer delay in samples that was used for the alignment.
    pub aligned_delay_samples: isize,
}

impl H1Spectrum {
    /// Exports the $H_1$ spectrum within `[f_min_hz, f_max_hz]` as an `.frd` curve.
    ///
    /// # Arguments
    /// * `f_min_hz`, `f_max_hz` – exported frequency range (DC is always skipped).
    /// * `include_bulk_delay_phase` – if `true`, the raw `h1` (including the bulk delay phase)
    ///   is exported, otherwise the delay-compensated `h1_aligned`.
    ///
    /// # Errors
    /// An error if fewer than two bins fall within the range.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::{NoiseConfig, WelchConfig, estimate_h1_welch, generate_white_noise};
    ///
    /// let x = generate_white_noise(NoiseConfig::new(48_000.0, 16_384, 5))?;
    /// let y: Vec<f64> = x.iter().map(|v| 0.5 * v).collect();
    /// let h1 = estimate_h1_welch(&x, &y, 48_000.0, WelchConfig::default())?;
    /// let frd = h1.to_frd(100.0, 10_000.0, false)?;
    /// assert!((frd.spl_db_at_hz(1000.0) + 6.0206).abs() < 0.01);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_frd(
        &self,
        f_min_hz: f64,
        f_max_hz: f64,
        include_bulk_delay_phase: bool,
    ) -> MeasureResult<FrdCurve> {
        let src = if include_bulk_delay_phase {
            &self.h1
        } else {
            &self.h1_aligned
        };
        let mut freqs = Vec::new();
        let mut spl = Vec::new();
        let mut phase = Vec::new();
        for (&f, &c) in self.freqs_hz.iter().zip(src) {
            if f < f_min_hz || f > f_max_hz || f <= 0.0 {
                continue;
            }
            freqs.push(f);
            spl.push(20.0 * c.norm().max(1e-12).log10());
            phase.push(c.arg().to_degrees());
        }
        Ok(FrdCurve::new(freqs, spl, Some(phase))?)
    }
}

/// Estimates the transfer function $H_1(f) = S_{xy} / S_{xx}$ and the coherence $\gamma^2(f)$
/// with Welch's method (Hann window, overlap, optional delay alignment).
///
/// # Arguments
/// * `reference` – excitation signal $x$.
/// * `recorded` – response signal $y$ (same length as `reference`).
/// * `sample_rate_hz` – sample rate in Hz.
/// * `config` – segment size, overlap and delay alignment.
///
/// # Errors
/// An error for mismatched lengths, signals shorter than one segment or invalid settings.
///
/// # Examples
/// ```
/// use filter_design_measure::{NoiseConfig, WelchConfig, estimate_h1_welch, generate_white_noise};
///
/// let x = generate_white_noise(NoiseConfig::new(48_000.0, 16_384, 9))?;
/// let y: Vec<f64> = x.iter().map(|v| 0.25 * v).collect();
/// let h1 = estimate_h1_welch(&x, &y, 48_000.0, WelchConfig::default())?;
/// assert_eq!(h1.freqs_hz.len(), h1.coherence.len());
/// let k = 50;
/// assert!((h1.h1_aligned[k].norm() - 0.25).abs() < 1e-6);
/// assert!(h1.coherence[k] > 0.999);
/// assert!(estimate_h1_welch(&x, &y[..100], 48_000.0, WelchConfig::default()).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn estimate_h1_welch(
    reference: &[f64],
    recorded: &[f64],
    sample_rate_hz: f64,
    config: WelchConfig,
) -> MeasureResult<H1Spectrum> {
    if reference.len() != recorded.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: reference.len(),
            actual: recorded.len(),
        }
        .into());
    }
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "sample_rate_hz",
            value: sample_rate_hz,
            reason: "muss endlich und > 0 Hz sein",
        });
    }
    if config.segment_size < 16 {
        return Err(MeasureError::InvalidParameter {
            name: "segment_size",
            value: config.segment_size as f64,
            reason: "muss >= 16 sein",
        });
    }
    if !config.overlap_ratio.is_finite()
        || config.overlap_ratio < 0.0
        || config.overlap_ratio > 0.9
    {
        return Err(MeasureError::InvalidParameter {
            name: "overlap_ratio",
            value: config.overlap_ratio,
            reason: "muss im Bereich [0.0, 0.9] liegen",
        });
    }

    let aligned_delay = if config.auto_align_delay {
        estimate_delay_samples(reference, recorded, sample_rate_hz, true)?.delay_samples
    } else {
        0
    };

    let (x_al, y_al) = if aligned_delay >= 0 {
        let d = (aligned_delay as usize).min(reference.len().saturating_sub(1));
        (&reference[..reference.len() - d], &recorded[d..])
    } else {
        let d = ((-aligned_delay) as usize).min(reference.len().saturating_sub(1));
        (&reference[d..], &recorded[..recorded.len() - d])
    };

    let seg = config.segment_size;
    if x_al.len() < seg {
        return Err(FilterError::SignalTooShort {
            len: x_al.len(),
            min_len: seg,
        }
        .into());
    }
    let hop = (((1.0 - config.overlap_ratio) * (seg as f64)).round() as usize).max(1);
    let n_bins = seg / 2 + 1;
    let window: Vec<f64> = (0..seg)
        .map(|i| 0.5 * (1.0 - (TAU * (i as f64) / ((seg - 1) as f64)).cos()))
        .collect();

    let mut s_xx = vec![0.0_f64; n_bins];
    let mut s_yy = vec![0.0_f64; n_bins];
    let mut s_xy = vec![Complex64::new(0.0, 0.0); n_bins];
    let mut bx = vec![Complex64::new(0.0, 0.0); seg];
    let mut by = vec![Complex64::new(0.0, 0.0); seg];

    let mut start = 0usize;
    let mut n_segs = 0usize;
    while start + seg <= x_al.len() {
        for i in 0..seg {
            let w = window[i];
            bx[i] = Complex64::new(x_al[start + i] * w, 0.0);
            by[i] = Complex64::new(y_al[start + i] * w, 0.0);
        }
        fft_in_place(&mut bx, false);
        fft_in_place(&mut by, false);
        for k in 0..n_bins {
            s_xx[k] += bx[k].norm_sqr();
            s_yy[k] += by[k].norm_sqr();
            s_xy[k] += by[k] * bx[k].conj();
        }
        n_segs += 1;
        start += hop;
    }

    let mut freqs_hz = Vec::with_capacity(n_bins);
    let mut h1 = Vec::with_capacity(n_bins);
    let mut h1_aligned = Vec::with_capacity(n_bins);
    let mut coherence = Vec::with_capacity(n_bins);
    let delay_s = (aligned_delay as f64) / sample_rate_hz;

    for k in 0..n_bins {
        let fk = (k as f64) * sample_rate_hz / (seg as f64);
        let xx = s_xx[k];
        let yy = s_yy[k];
        let xy = s_xy[k];
        let ha = if xx > 1e-30 && n_segs > 0 {
            xy / xx
        } else {
            Complex64::new(0.0, 0.0)
        };
        let coh = if xx > 1e-30 && yy > 1e-30 {
            (xy.norm_sqr() / (xx * yy)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let phase_shift = Complex64::from_polar(1.0, -TAU * fk * delay_s);
        freqs_hz.push(fk);
        h1_aligned.push(ha);
        h1.push(ha * phase_shift);
        coherence.push(coh);
    }

    Ok(H1Spectrum {
        freqs_hz,
        h1,
        h1_aligned,
        coherence,
        aligned_delay_samples: aligned_delay,
    })
}

/// Wiring scheme for two-channel impedance measurements using a sense / shunt resistor.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImpedanceWiring {
    /// Channel 1 = amplifier voltage $V_{\text{amp}}$, channel 2 = voltage across the device
    /// under test $V_{\text{dut}}$ behind a series resistor `r_sense_ohm`
    /// ($Z = R_s \frac{H_{21}}{1 - H_{21}}$).
    AmplifierAndLoadNode {
        /// Series sense resistor $R_s > 0$ in $\Omega$.
        r_sense_ohm: f64,
    },
    /// Channel 1 = voltage across the device under test $V_{\text{dut}}$, channel 2 = shunt
    /// voltage $I \cdot R_{\text{shunt}}$ ($Z = R_{\text{shunt}} / H_{21}$).
    VoltageAndShuntCurrent {
        /// Shunt resistor $R_{\text{shunt}} > 0$ in $\Omega$.
        r_shunt_ohm: f64,
    },
}

/// Configuration of a two-channel impedance measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpedanceRigConfig {
    /// Measurement bridge / channel assignment.
    pub wiring: ImpedanceWiring,
    /// Known lead resistance in $\Omega$ (subtracted from $\operatorname{Re}\{Z\}$).
    pub lead_resistance_ohm: f64,
    /// Relative channel-2 gain trim (`1.0` = perfectly matched).
    pub channel2_gain_trim: f64,
}

/// Determines an `.zma` impedance curve from synchronously recorded two-channel signals,
/// including the Welch coherence per frequency bin.
///
/// # Arguments
/// * `ch1_voltage`, `ch2_sense` – the two recorded channels (see [`ImpedanceWiring`]).
/// * `sample_rate_hz` – sample rate in Hz.
/// * `rig` – wiring, lead resistance and channel-2 gain trim.
/// * `welch` – spectral estimation settings.
/// * `f_min_hz`, `f_max_hz` – exported frequency range.
///
/// # Returns
/// The impedance curve and the coherence values of the exported bins.
///
/// # Errors
/// An error for non-positive sense / shunt resistors, mismatched signals or an invalid range.
///
/// # Examples
/// ```
/// use filter_design_measure::{
///     ImpedanceRigConfig, ImpedanceWiring, NoiseConfig, WelchConfig, estimate_impedance_zma,
///     generate_white_noise,
/// };
///
/// // Simulated 8 Ohm resistive load measured with a 0.5 Ohm shunt.
/// let v = generate_white_noise(NoiseConfig::new(48_000.0, 32_768, 21))?;
/// let i_r: Vec<f64> = v.iter().map(|x| x * 0.5 / 8.0).collect();
/// let rig = ImpedanceRigConfig {
///     wiring: ImpedanceWiring::VoltageAndShuntCurrent { r_shunt_ohm: 0.5 },
///     lead_resistance_ohm: 0.0,
///     channel2_gain_trim: 1.0,
/// };
/// let welch = WelchConfig { auto_align_delay: false, ..Default::default() };
/// let (zma, coh) = estimate_impedance_zma(&v, &i_r, 48_000.0, rig, welch, 100.0, 10_000.0)?;
/// assert!((zma.z_mag_ohm_at_hz(1000.0) - 8.0).abs() < 0.05);
/// assert_eq!(coh.len(), zma.len());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn estimate_impedance_zma(
    ch1_voltage: &[f64],
    ch2_sense: &[f64],
    sample_rate_hz: f64,
    rig: ImpedanceRigConfig,
    welch: WelchConfig,
    f_min_hz: f64,
    f_max_hz: f64,
) -> MeasureResult<(ZmaCurve, Vec<f64>)> {
    match rig.wiring {
        ImpedanceWiring::AmplifierAndLoadNode { r_sense_ohm } => {
            if !r_sense_ohm.is_finite() || r_sense_ohm <= 0.0 {
                return Err(MeasureError::InvalidParameter {
                    name: "r_sense_ohm",
                    value: r_sense_ohm,
                    reason: "muss endlich und > 0 Ω sein",
                });
            }
        }
        ImpedanceWiring::VoltageAndShuntCurrent { r_shunt_ohm } => {
            if !r_shunt_ohm.is_finite() || r_shunt_ohm <= 0.0 {
                return Err(MeasureError::InvalidParameter {
                    name: "r_shunt_ohm",
                    value: r_shunt_ohm,
                    reason: "muss endlich und > 0 Ω sein",
                });
            }
        }
    }
    if !rig.lead_resistance_ohm.is_finite() || rig.lead_resistance_ohm < 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "lead_resistance_ohm",
            value: rig.lead_resistance_ohm,
            reason: "muss endlich und >= 0 Ω sein",
        });
    }
    if !rig.channel2_gain_trim.is_finite() || rig.channel2_gain_trim <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "channel2_gain_trim",
            value: rig.channel2_gain_trim,
            reason: "muss endlich und > 0 sein",
        });
    }

    // Both channels share the same ADC clock -> no automatic delay shift.
    let mut cfg = welch;
    cfg.auto_align_delay = false;
    let spec = estimate_h1_welch(ch1_voltage, ch2_sense, sample_rate_hz, cfg)?;

    let mut meas = Vec::new();
    let mut coh_out = Vec::new();
    for ((&fk, &h21_raw), &coh) in spec
        .freqs_hz
        .iter()
        .zip(&spec.h1_aligned)
        .zip(&spec.coherence)
    {
        if fk < f_min_hz || fk > f_max_hz || fk <= 0.0 {
            continue;
        }
        let h21 = h21_raw * rig.channel2_gain_trim;
        let z_raw = match rig.wiring {
            ImpedanceWiring::AmplifierAndLoadNode { r_sense_ohm } => {
                let denom = Complex64::new(1.0, 0.0) - h21;
                if denom.norm_sqr() <= 1e-24 {
                    continue;
                }
                Complex64::new(r_sense_ohm, 0.0) * (h21 / denom)
            }
            ImpedanceWiring::VoltageAndShuntCurrent { r_shunt_ohm } => {
                if h21.norm_sqr() <= 1e-24 {
                    continue;
                }
                Complex64::new(r_shunt_ohm, 0.0) / h21
            }
        };
        let z = Complex64::new((z_raw.re - rig.lead_resistance_ohm).max(1e-4), z_raw.im);
        if z.re.is_finite() && z.im.is_finite() {
            meas.push(ImpedanceMeasurement { freq_hz: fk, z });
            coh_out.push(coh);
        }
    }

    let zma = ZmaCurve::from_measurements(&meas)?;
    Ok((zma, coh_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stimulus::{LogSweepConfig, NoiseConfig, generate_log_sweep, generate_mls, generate_white_noise};
    use filter_design::{FilterBand, FilterFamily, SosFilter};

    fn apply_sos_with_echo_and_noise(
        input: &[f64],
        sos: &SosFilter,
        fs: f64,
        direct_delay: usize,
        noise_dbfs: f64,
        seed: u64,
    ) -> Vec<f64> {
        let mut st = sos.streaming();
        let filtered: Vec<f64> = input.iter().map(|&x| st.process_sample(x)).collect();
        let extra = direct_delay + (0.04 * fs) as usize;
        let mut out = vec![0.0_f64; filtered.len() + extra];

        let e1_delay = (0.020 * fs).round() as usize;
        let e1_gain = 10.0_f64.powf(-9.0 / 20.0);
        let e2_delay = (0.031 * fs).round() as usize;
        let e2_gain = 10.0_f64.powf(-14.0 / 20.0);

        for (i, &y) in filtered.iter().enumerate() {
            out[i + direct_delay] += y;
            out[i + direct_delay + e1_delay] += e1_gain * y;
            out[i + direct_delay + e2_delay] += e2_gain * y;
        }
        let noise = generate_white_noise(NoiseConfig::new(fs, out.len(), seed)).unwrap();
        let n_scale = 10.0_f64.powf(noise_dbfs / 20.0);
        for (o, &n) in out.iter_mut().zip(&noise) {
            *o += n_scale * n;
        }
        out
    }

    #[test]
    fn mls_fht_recovers_kronecker_delta_and_known_fir() {
        let mls = generate_mls(10, -3.0).unwrap();
        let period = mls.len();
        let mut delayed = vec![0.0_f64; period];
        let lag = 37usize;
        for n in 0..period {
            delayed[n] = mls.samples[(n + period - lag) % period];
        }
        let ir = deconvolve_mls(&mls, &delayed, 48_000.0).unwrap();
        assert_eq!(ir.onset_samples, lag);
        for (k, &v) in ir.samples.iter().enumerate() {
            let expected = if k == lag { 1.0 } else { 0.0 };
            assert!((v - expected).abs() < 1e-13, "k={k}: got={v}, exp={expected}");
        }
    }

    #[test]
    fn phase6_acceptance_sweep_mls_and_h1_match_sos_with_room_echo_and_noise() {
        let fs = 48_000.0;
        let sos = SosFilter::design(
            FilterFamily::Butterworth,
            4,
            FilterBand::Bandpass {
                low_hz: 150.0,
                high_hz: 8_000.0,
            },
            fs,
        )
        .unwrap();
        let direct_delay = 137usize;
        let gate = GateConfig::quasi_anechoic(fs, 0.017);

        // 1) Farina log sweep.
        let sweep = generate_log_sweep(LogSweepConfig::new(fs, 1.0)).unwrap();
        let sweep_stim = sweep.with_post_silence(0.1).unwrap();
        let sweep_rec = apply_sos_with_echo_and_noise(&sweep_stim, &sos, fs, direct_delay, -55.0, 101);
        let sweep_res = deconvolve_sweep(&sweep, &sweep_rec, SweepDeconvConfig::default()).unwrap();
        let sweep_frd = ir_to_frd(&sweep_res.impulse_response, gate, 200.0, 10_000.0, false).unwrap();

        // 2) MLS (1 warm-up + 3 averaging periods at order 13 -> ~0.17 s/period).
        let mls = generate_mls(13, -6.0).unwrap();
        let mls_stim = mls.repeated_samples(4).unwrap();
        let mut st = sos.streaming();
        let filtered: Vec<f64> = mls_stim.iter().map(|&x| st.process_sample(x)).collect();
        let e1_delay = (0.020 * fs).round() as usize;
        let e1_gain = 10.0_f64.powf(-9.0 / 20.0);
        let e2_delay = (0.031 * fs).round() as usize;
        let e2_gain = 10.0_f64.powf(-14.0 / 20.0);
        let mut mls_rec = vec![0.0_f64; filtered.len()];
        let noise = generate_white_noise(NoiseConfig::new(fs, filtered.len(), 202)).unwrap();
        let n_scale = 10.0_f64.powf(-55.0 / 20.0);
        for i in 0..filtered.len() {
            let mut y = 0.0;
            if i >= direct_delay {
                y += filtered[i - direct_delay];
            }
            if i >= direct_delay + e1_delay {
                y += e1_gain * filtered[i - direct_delay - e1_delay];
            }
            if i >= direct_delay + e2_delay {
                y += e2_gain * filtered[i - direct_delay - e2_delay];
            }
            mls_rec[i] = y + n_scale * noise[i];
        }
        let mls_ir = deconvolve_mls(&mls, &mls_rec, fs).unwrap();
        let mls_frd = ir_to_frd(&mls_ir, gate, 200.0, 10_000.0, false).unwrap();

        let check_freqs = filter_design::log_freq_grid(300.0, 6_000.0, 80).unwrap();
        for &f in &check_freqs {
            let ref_db = sos.magnitude_db_hz(f, fs).unwrap();
            let sw_db = sweep_frd.spl_db_at_hz(f);
            let ml_db = mls_frd.spl_db_at_hz(f);
            assert!(
                (sw_db - ref_db).abs() < 0.1,
                "Sweep-Abweichung bei {f:.1} Hz: got={sw_db:.4}, ref={ref_db:.4}"
            );
            assert!(
                (ml_db - ref_db).abs() < 0.1,
                "MLS-Abweichung bei {f:.1} Hz: got={ml_db:.4}, ref={ref_db:.4}"
            );
            assert!(
                (sw_db - ml_db).abs() < 0.1,
                "Sweep-vs-MLS bei {f:.1} Hz: sweep={sw_db:.4}, mls={ml_db:.4}"
            );
        }

        // 3) Noise H1 with coherence ≈ 1 (without echo so that Welch segment length 4096 remains fully coherent).
        let x = generate_white_noise(NoiseConfig::new(fs, 131_072, 303)).unwrap();
        let mut st = sos.streaming();
        let y_raw: Vec<f64> = x.iter().map(|&v| st.process_sample(v)).collect();
        let mut y = vec![0.0_f64; x.len()];
        let h1_noise = generate_white_noise(NoiseConfig::new(fs, x.len(), 404)).unwrap();
        for i in 0..x.len() {
            let sig = if i >= direct_delay {
                y_raw[i - direct_delay]
            } else {
                0.0
            };
            y[i] = sig + n_scale * h1_noise[i];
        }
        let h1 = estimate_h1_welch(&x, &y, fs, WelchConfig::default()).unwrap();
        // Total delay = external delay (137 samples) + internal filter group delay (~3 samples).
        assert!(
            h1.aligned_delay_samples >= direct_delay as isize
                && h1.aligned_delay_samples <= (direct_delay + 8) as isize,
            "aligned_delay_samples={}",
            h1.aligned_delay_samples
        );
        let h1_frd = h1.to_frd(200.0, 10_000.0, false).unwrap();
        for (&f, &coh) in h1.freqs_hz.iter().zip(&h1.coherence) {
            if (300.0..=6_000.0).contains(&f) {
                assert!(coh > 0.99, "Kohärenz zu niedrig bei {f:.1} Hz: {coh:.4}");
            }
        }
        for &f in &check_freqs {
            let ref_db = sos.magnitude_db_hz(f, fs).unwrap();
            let got_db = h1_frd.spl_db_at_hz(f);
            assert!(
                (got_db - ref_db).abs() < 0.1,
                "H1-Abweichung bei {f:.1} Hz: got={got_db:.4}, ref={ref_db:.4}"
            );
        }
    }

    #[test]
    fn farina_sweep_separates_and_quantifies_k2_and_k3() {
        let fs = 48_000.0;
        let sweep = generate_log_sweep(LogSweepConfig {
            sample_rate_hz: fs,
            f_start_hz: 40.0,
            f_end_hz: 18_000.0,
            duration_seconds: 1.5,
            level_dbfs: 0.0,
            fade_in_seconds: 0.02,
            fade_out_seconds: 0.005,
        })
        .unwrap();
        let stim = sweep.with_post_silence(0.05).unwrap();
        let a2 = 0.03;
        let a3 = 0.015;
        let rec: Vec<f64> = stim
            .iter()
            .map(|&x| x + a2 * x * x + a3 * x * x * x)
            .collect();
        let res = deconvolve_sweep(&sweep, &rec, SweepDeconvConfig::default()).unwrap();
        let hd = res.harmonics.expect("Harmonics müssen berechnet sein");

        // Expected at A = 1.0:
        // fundamental ≈ 1 + 0.75 * a3 = 1.01125
        // k2 ≈ 0.5 * a2 / fundamental ≈ 1.483 %
        // k3 ≈ 0.25 * a3 / fundamental ≈ 0.371 %
        let exp_k2 = 100.0 * (0.5 * a2) / (1.0 + 0.75 * a3);
        let exp_k3 = 100.0 * (0.25 * a3) / (1.0 + 0.75 * a3);
        let mut checked = 0usize;
        for i in 0..hd.freqs_hz.len() {
            let f = hd.freqs_hz[i];
            if (200.0..=3_000.0).contains(&f) {
                assert!(
                    (hd.k2_percent[i] - exp_k2).abs() < 0.2,
                    "f={f:.1} Hz: k2={:.3}%, exp={exp_k2:.3}%",
                    hd.k2_percent[i]
                );
                assert!(
                    (hd.k3_percent[i] - exp_k3).abs() < 0.1,
                    "f={f:.1} Hz: k3={:.3}%, exp={exp_k3:.3}%",
                    hd.k3_percent[i]
                );
                checked += 1;
            }
        }
        assert!(checked > 20);
    }

    #[test]
    fn fractional_octave_smoothing_flattens_narrow_notch() {
        let freqs = filter_design::log_freq_grid(20.0, 20_000.0, 300).unwrap();
        let mut db = vec![85.0; freqs.len()];
        db[150] = 65.0; // narrow -20 dB notch
        let sm = smooth_fractional_octave_db(&freqs, &db, 6.0).unwrap();
        assert!(sm[150] > db[150] + 10.0);
        assert!((sm[0] - 85.0).abs() < 1e-9);
    }
}
