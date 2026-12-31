//! Deterministic test signals for acoustic and impedance measurements:
//! * Farina exponential sine sweep including the inverse `-6 dB/oct` filter.
//! * Maximum-length sequences (MLS) of order `4..=20` including the state tables needed for
//!   the fast Walsh-Hadamard transform (FHT).
//! * Seeded, deterministic white and pink noise (Paul Kellet filter).
//!
//! ```
//! use filter_design_measure::{LogSweepConfig, generate_log_sweep};
//!
//! let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 0.5))?;
//! assert_eq!(sweep.samples.len(), 24_000);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::{PI, TAU};

use filter_design::math::fft::fft_in_place;
use num_complex::Complex64;

use crate::error::{MeasureError, MeasureResult};

/// Converts a level in $\text{dBFS}$ ($\le 0$) into a linear peak amplitude in `(0, 1]`.
///
/// # Arguments
/// * `level_dbfs` – level in dBFS; must be finite and `<= 0`.
///
/// # Errors
/// [`MeasureError::InvalidParameter`] if the level is positive or not finite.
///
/// # Examples
/// ```
/// use filter_design_measure::dbfs_to_amplitude;
///
/// assert!((dbfs_to_amplitude(0.0)? - 1.0).abs() < 1e-12);
/// assert!((dbfs_to_amplitude(-20.0)? - 0.1).abs() < 1e-12);
/// assert!(dbfs_to_amplitude(3.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn dbfs_to_amplitude(level_dbfs: f64) -> MeasureResult<f64> {
    if !level_dbfs.is_finite() || level_dbfs > 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "level_dbfs",
            value: level_dbfs,
            reason: "muss endlich und <= 0.0 dBFS sein",
        });
    }
    Ok(10.0_f64.powf(level_dbfs / 20.0))
}

/// Converts a linear amplitude into $\text{dBFS}$.
///
/// The absolute value is used; zero or non-finite input yields `-inf`.
///
/// # Examples
/// ```
/// use filter_design_measure::amplitude_to_dbfs;
///
/// assert!((amplitude_to_dbfs(0.1) + 20.0).abs() < 1e-12);
/// assert!((amplitude_to_dbfs(-1.0)).abs() < 1e-12);
/// assert_eq!(amplitude_to_dbfs(0.0), f64::NEG_INFINITY);
/// ```
#[inline]
pub fn amplitude_to_dbfs(amp: f64) -> f64 {
    let a = amp.abs();
    if a <= 0.0 || !a.is_finite() {
        f64::NEG_INFINITY
    } else {
        20.0 * a.log10()
    }
}

/// Window shape of fade-in / fade-out ramps at the edges of a stimulus.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FadeWindow {
    /// No ramp.
    None,
    /// Linear ramp.
    Linear,
    /// Smooth raised-cosine (Hann) ramp.
    RaisedCosine,
}

/// Applies a fade-in and fade-out ramp *in place* to `samples`.
///
/// # Arguments
/// * `samples` – signal to modify.
/// * `fade_in_samples` / `fade_out_samples` – ramp lengths in samples.
/// * `window` – ramp shape; [`FadeWindow::None`] leaves the signal untouched.
///
/// # Errors
/// [`MeasureError::InvalidParameter`] if the ramps together exceed the signal length.
///
/// # Examples
/// ```
/// use filter_design_measure::{FadeWindow, apply_fade_in_out};
///
/// let mut x = vec![1.0; 10];
/// apply_fade_in_out(&mut x, 4, 4, FadeWindow::Linear)?;
/// assert_eq!(x[0], 0.0);
/// assert_eq!(x[5], 1.0);
/// assert!(apply_fade_in_out(&mut x, 8, 8, FadeWindow::Linear).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn apply_fade_in_out(
    samples: &mut [f64],
    fade_in_samples: usize,
    fade_out_samples: usize,
    window: FadeWindow,
) -> MeasureResult<()> {
    if window == FadeWindow::None || samples.is_empty() {
        return Ok(());
    }
    if fade_in_samples.saturating_add(fade_out_samples) > samples.len() {
        return Err(MeasureError::InvalidParameter {
            name: "fade_samples",
            value: (fade_in_samples.saturating_add(fade_out_samples)) as f64,
            reason: "Summe aus Fade-in und Fade-out überschreitet Signallänge",
        });
    }

    let shape = |t: f64| -> f64 {
        match window {
            FadeWindow::None => 1.0,
            FadeWindow::Linear => t,
            FadeWindow::RaisedCosine => 0.5 * (1.0 - (PI * t).cos()),
        }
    };

    if fade_in_samples > 0 {
        let denom = fade_in_samples as f64;
        for (i, s) in samples.iter_mut().take(fade_in_samples).enumerate() {
            *s *= shape((i as f64) / denom);
        }
    }
    if fade_out_samples > 0 {
        let len = samples.len();
        let denom = fade_out_samples as f64;
        for i in 0..fade_out_samples {
            let t = (i as f64) / denom;
            samples[len - 1 - i] *= shape(t);
        }
    }
    Ok(())
}

/// Configuration of a Farina exponential sine sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogSweepConfig {
    /// Sample rate in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Start frequency $f_1$ in $\text{Hz}$.
    pub f_start_hz: f64,
    /// End frequency $f_2 < f_s / 2$ in $\text{Hz}$.
    pub f_end_hz: f64,
    /// Sweep duration $T$ in seconds.
    pub duration_seconds: f64,
    /// Peak level in $\text{dBFS}$ ($\le 0$).
    pub level_dbfs: f64,
    /// Fade-in duration in seconds.
    pub fade_in_seconds: f64,
    /// Fade-out duration in seconds.
    pub fade_out_seconds: f64,
}

impl LogSweepConfig {
    /// Typical default sweep (`20 Hz .. 20 kHz`, `-12 dBFS`, `20 ms` / `5 ms` ramps).
    ///
    /// The end frequency is limited to `0.45 * sample_rate_hz`.
    ///
    /// # Arguments
    /// * `sample_rate_hz` – sample rate in Hz.
    /// * `duration_seconds` – sweep duration in seconds.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::LogSweepConfig;
    ///
    /// let cfg = LogSweepConfig::new(48_000.0, 2.0);
    /// assert_eq!(cfg.f_start_hz, 20.0);
    /// assert_eq!(cfg.f_end_hz, 20_000.0);
    /// assert_eq!(cfg.level_dbfs, -12.0);
    /// ```
    pub fn new(sample_rate_hz: f64, duration_seconds: f64) -> Self {
        Self {
            sample_rate_hz,
            f_start_hz: 20.0,
            f_end_hz: (0.45 * sample_rate_hz).min(20_000.0),
            duration_seconds,
            level_dbfs: -12.0,
            fade_in_seconds: 0.02,
            fade_out_seconds: 0.005,
        }
    }
}

/// Generated exponential sine sweep including its time-reversed inverse filter.
#[derive(Debug, Clone, PartialEq)]
pub struct LogSweep {
    /// Configuration used to generate the sweep.
    pub config: LogSweepConfig,
    /// Forward sweep samples $s\[n\]$.
    pub samples: Vec<f64>,
    /// Time-reversed, `-6 dB/oct`-weighted inverse filter $s_{\text{inv}}\[n\]$
    /// (normalised to unity pass-band gain).
    pub inverse_filter: Vec<f64>,
    rate_l: f64,
}

impl LogSweep {
    /// Sweep time constant $L = T / \ln(f_2 / f_1)$ in seconds per neper.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::{LogSweepConfig, generate_log_sweep};
    ///
    /// let cfg = LogSweepConfig::new(48_000.0, 1.0);
    /// let sweep = generate_log_sweep(cfg)?;
    /// let expected = 1.0 / (cfg.f_end_hz / cfg.f_start_hz).ln();
    /// assert!((sweep.rate_seconds_per_neper() - expected).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn rate_seconds_per_neper(&self) -> f64 {
        self.rate_l
    }

    /// Position of the `harmonic`-th harmonic impulse response ($m \ge 2$) **before** the
    /// linear main peak, in samples: $\Delta n_m = f_s \cdot L \cdot \ln m$.
    ///
    /// # Arguments
    /// * `harmonic` – harmonic order, must be `>= 2`.
    ///
    /// # Errors
    /// [`MeasureError::InvalidParameter`] if `harmonic < 2`.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::{LogSweepConfig, generate_log_sweep};
    ///
    /// let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 1.0))?;
    /// let d2 = sweep.harmonic_offset_samples(2)?;
    /// let d3 = sweep.harmonic_offset_samples(3)?;
    /// assert!(d2 > 0.0 && d3 > d2);
    /// assert!(sweep.harmonic_offset_samples(1).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn harmonic_offset_samples(&self, harmonic: usize) -> MeasureResult<f64> {
        if harmonic < 2 {
            return Err(MeasureError::InvalidParameter {
                name: "harmonic",
                value: harmonic as f64,
                reason: "muss >= 2 sein",
            });
        }
        Ok(self.config.sample_rate_hz * self.rate_l * (harmonic as f64).ln())
    }

    /// Appends `silence_seconds` of zeros to the sweep (to capture room decay during measurement).
    ///
    /// # Arguments
    /// * `silence_seconds` – trailing silence in seconds, finite and `>= 0`.
    ///
    /// # Errors
    /// [`MeasureError::InvalidParameter`] for a negative or non-finite duration.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::{LogSweepConfig, generate_log_sweep};
    ///
    /// let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 0.5))?;
    /// let padded = sweep.with_post_silence(0.25)?;
    /// assert_eq!(padded.len(), sweep.samples.len() + 12_000);
    /// assert_eq!(*padded.last().unwrap(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_post_silence(&self, silence_seconds: f64) -> MeasureResult<Vec<f64>> {
        if !silence_seconds.is_finite() || silence_seconds < 0.0 {
            return Err(MeasureError::InvalidParameter {
                name: "silence_seconds",
                value: silence_seconds,
                reason: "muss endlich und >= 0 sein",
            });
        }
        let extra = (silence_seconds * self.config.sample_rate_hz).round() as usize;
        let mut out = Vec::with_capacity(self.samples.len() + extra);
        out.extend_from_slice(&self.samples);
        out.resize(self.samples.len() + extra, 0.0);
        Ok(out)
    }
}

/// Generates a Farina exponential sine sweep including a normalised inverse filter.
///
/// # Arguments
/// * `config` – sweep parameters; requires `0 < f_start_hz < f_end_hz < sample_rate_hz / 2`.
///
/// # Returns
/// A [`LogSweep`] with the forward sweep and its inverse filter.
///
/// # Errors
/// [`MeasureError::InvalidParameter`] for invalid sample rate, frequency range, duration,
/// level or fade settings.
///
/// # Examples
/// ```
/// use filter_design_measure::{LogSweepConfig, generate_log_sweep};
///
/// let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 1.0))?;
/// assert_eq!(sweep.samples.len(), 48_000);
/// assert_eq!(sweep.inverse_filter.len(), sweep.samples.len());
/// let peak = sweep.samples.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
/// assert!(peak <= 10f64.powf(-12.0 / 20.0) + 1e-9);
///
/// let mut bad = LogSweepConfig::new(48_000.0, 1.0);
/// bad.f_end_hz = 30_000.0; // above Nyquist
/// assert!(generate_log_sweep(bad).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn generate_log_sweep(config: LogSweepConfig) -> MeasureResult<LogSweep> {
    if !config.sample_rate_hz.is_finite() || config.sample_rate_hz <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "sample_rate_hz",
            value: config.sample_rate_hz,
            reason: "muss endlich und > 0 Hz sein",
        });
    }
    if !config.f_start_hz.is_finite()
        || !config.f_end_hz.is_finite()
        || config.f_start_hz <= 0.0
        || config.f_start_hz >= config.f_end_hz
        || config.f_end_hz >= 0.5 * config.sample_rate_hz
    {
        return Err(MeasureError::InvalidParameter {
            name: "f_end_hz",
            value: config.f_end_hz,
            reason: "es muss 0 < f_start_hz < f_end_hz < sample_rate_hz / 2 gelten",
        });
    }
    if !config.duration_seconds.is_finite() || config.duration_seconds <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "duration_seconds",
            value: config.duration_seconds,
            reason: "muss endlich und > 0 s sein",
        });
    }
    if !config.fade_in_seconds.is_finite() || config.fade_in_seconds < 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "fade_in_seconds",
            value: config.fade_in_seconds,
            reason: "muss endlich und >= 0 s sein",
        });
    }
    if !config.fade_out_seconds.is_finite() || config.fade_out_seconds < 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "fade_out_seconds",
            value: config.fade_out_seconds,
            reason: "muss endlich und >= 0 s sein",
        });
    }

    let amp = dbfs_to_amplitude(config.level_dbfs)?;
    let n = (config.duration_seconds * config.sample_rate_hz).round() as usize;
    if n < 16 {
        return Err(MeasureError::InvalidParameter {
            name: "duration_seconds",
            value: config.duration_seconds,
            reason: "Sweep benötigt mindestens 16 Samples",
        });
    }
    let fade_in = ((config.fade_in_seconds * config.sample_rate_hz).round() as usize).min(n / 3);
    let fade_out = ((config.fade_out_seconds * config.sample_rate_hz).round() as usize).min(n / 3);

    let duration = (n as f64) / config.sample_rate_hz;
    let w1 = TAU * config.f_start_hz;
    let rate_l = duration / (config.f_end_hz / config.f_start_hz).ln();

    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / config.sample_rate_hz;
        let phase = w1 * rate_l * ((t / rate_l).exp() - 1.0);
        samples.push(amp * phase.sin());
    }
    apply_fade_in_out(&mut samples, fade_in, fade_out, FadeWindow::RaisedCosine)?;

    // Farina's time-reversed, exponentially weighted inverse filter: s_inv[i] = s[N-1-i] * exp(-t_rev / L).
    let mut inverse_filter = Vec::with_capacity(n);
    for i in 0..n {
        let t_rev = ((n - 1 - i) as f64) / config.sample_rate_hz;
        inverse_filter.push(samples[n - 1 - i] * (-t_rev / rate_l).exp());
    }

    // Normalise via linear convolution at the geometric band-centre bin.
    let n_fft = (2 * n).next_power_of_two();
    let mut s_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut inv_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    for i in 0..n {
        s_buf[i] = Complex64::new(samples[i], 0.0);
        inv_buf[i] = Complex64::new(inverse_filter[i], 0.0);
    }
    fft_in_place(&mut s_buf, false);
    fft_in_place(&mut inv_buf, false);
    let f_mid = (config.f_start_hz * config.f_end_hz).sqrt();
    let k_mid = ((f_mid * (n_fft as f64) / config.sample_rate_hz).round() as usize)
        .clamp(1, n_fft / 2 - 1);
    let g_mid = (s_buf[k_mid] * inv_buf[k_mid]).norm();
    if g_mid > 1e-30 {
        let norm = 1.0 / g_mid;
        for v in &mut inverse_filter {
            *v *= norm;
        }
    }

    Ok(LogSweep {
        config,
        samples,
        inverse_filter,
        rate_l,
    })
}

/// Returns the feedback mask (without the leading $x^m$ bit) of a primitive polynomial
/// over $\text{GF}(2)$ for orders `4..=20`.
fn mls_feedback_mask(order: u8) -> MeasureResult<u32> {
    let mask = match order {
        4 => 0b0011,                   // x^4 + x + 1
        5 => 0b0_0101,                 // x^5 + x^2 + 1
        6 => 0b00_0011,                // x^6 + x + 1
        7 => 0b000_0011,               // x^7 + x + 1
        8 => 0b0001_1101,              // x^8 + x^4 + x^3 + x^2 + 1
        9 => 0b0_0001_0001,            // x^9 + x^4 + 1
        10 => 0b00_0000_1001,          // x^10 + x^3 + 1
        11 => 0b000_0000_0101,         // x^11 + x^2 + 1
        12 => 0b0000_0101_0011,        // x^12 + x^6 + x^4 + x + 1
        13 => 0b0_0000_0001_1011,      // x^13 + x^4 + x^3 + x + 1
        14 => 0b00_0000_0010_1011,     // x^14 + x^5 + x^3 + x + 1
        15 => 0b000_0000_0000_0011,    // x^15 + x + 1
        16 => 0b0000_0000_0010_1101,   // x^16 + x^5 + x^3 + x^2 + 1
        17 => 0b0_0000_0000_0000_1001, // x^17 + x^3 + 1
        18 => 0b00_0000_0000_1000_0001, // x^18 + x^7 + 1
        19 => 0b000_0000_0000_0010_0111, // x^19 + x^5 + x^2 + x + 1
        20 => 0b0000_0000_0000_0000_1001, // x^20 + x^3 + 1
        other => {
            return Err(MeasureError::InvalidParameter {
                name: "order",
                value: other as f64,
                reason: "MLS-Ordnung muss im Bereich 4..=20 liegen",
            });
        }
    };
    Ok(mask)
}

/// Generated maximum-length sequence (MLS) of length $L = 2^m - 1$ including the permutation
/// and basis tables for fast Walsh-Hadamard deconvolution (FHT).
#[derive(Debug, Clone, PartialEq)]
pub struct MlsSequence {
    /// Register order $m \in 4..=20$.
    pub order: u8,
    /// Linear peak amplitude $A \in (0, 1]$.
    pub amplitude: f64,
    /// Binary sequence $b_n \in \{0, 1\}$ of length $L = 2^m - 1$.
    pub bits: Vec<u8>,
    /// Bipolar output samples $x\[n\] = A (1 - 2 b_n)$ of length $L$.
    pub samples: Vec<f64>,
    /// LFSR state permutation $S\[n\] \in 1..=L$.
    pub state_perm: Vec<u32>,
    /// Indices $n_r$ at which $S\[n_r\] = 2^r$ holds (for $r = 0..m$).
    pub basis_times: [usize; 20],
}

impl MlsSequence {
    /// Period length $L = 2^m - 1$.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::generate_mls;
    ///
    /// assert_eq!(generate_mls(10, -6.0)?.len(), 1023);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` if the sequence is empty (never the case for generated sequences).
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::generate_mls;
    ///
    /// assert!(!generate_mls(4, 0.0)?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Repeats the MLS `repetitions` times (e.g. 1 warm-up period + $K$ averaging periods).
    ///
    /// # Arguments
    /// * `repetitions` – number of periods, must be `>= 1`.
    ///
    /// # Errors
    /// [`MeasureError::InvalidParameter`] if `repetitions == 0`.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::generate_mls;
    ///
    /// let mls = generate_mls(8, -6.0)?;
    /// let x = mls.repeated_samples(3)?;
    /// assert_eq!(x.len(), 3 * 255);
    /// assert_eq!(&x[..255], &x[255..510]);
    /// assert!(mls.repeated_samples(0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn repeated_samples(&self, repetitions: usize) -> MeasureResult<Vec<f64>> {
        if repetitions == 0 {
            return Err(MeasureError::InvalidParameter {
                name: "repetitions",
                value: 0.0,
                reason: "muss >= 1 sein",
            });
        }
        let mut out = Vec::with_capacity(self.samples.len() * repetitions);
        for _ in 0..repetitions {
            out.extend_from_slice(&self.samples);
        }
        Ok(out)
    }
}

/// Generates a maximum-length sequence (MLS) of order `order` (`4..=20`) at level `level_dbfs`.
///
/// # Arguments
/// * `order` – register order $m$; the period is $2^m - 1$.
/// * `level_dbfs` – peak level in dBFS (`<= 0`).
///
/// # Errors
/// [`MeasureError::InvalidParameter`] for an unsupported order or a positive level.
///
/// # Examples
/// ```
/// use filter_design_measure::generate_mls;
///
/// let mls = generate_mls(12, -6.0)?;
/// assert_eq!(mls.len(), 4095);
/// // Balance property of an MLS: the counts of ones and zeros differ by exactly one.
/// let ones = mls.bits.iter().filter(|&&b| b == 1).count() as i64;
/// assert_eq!((mls.len() as i64 - 2 * ones).abs(), 1);
/// assert!(generate_mls(3, -6.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn generate_mls(order: u8, level_dbfs: f64) -> MeasureResult<MlsSequence> {
    let feedback_mask = mls_feedback_mask(order)?;
    let amplitude = dbfs_to_amplitude(level_dbfs)?;
    let period = (1usize << (order as usize)) - 1;

    let mut bits = Vec::with_capacity(period);
    let mut samples = Vec::with_capacity(period);
    let mut state_perm = Vec::with_capacity(period);
    let mut basis_times = [0usize; 20];

    let mut state: u32 = 1;
    let msb_shift = (order - 1) as u32;
    for n in 0..period {
        let b = (state & 1) as u8;
        bits.push(b);
        samples.push(if b == 0 { amplitude } else { -amplitude });
        state_perm.push(state);
        if state.is_power_of_two() {
            let bit_idx = state.trailing_zeros() as usize;
            if bit_idx < 20 {
                basis_times[bit_idx] = n;
            }
        }
        let fb = (state & feedback_mask).count_ones() & 1;
        state = (state >> 1) | (fb << msb_shift);
    }

    Ok(MlsSequence {
        order,
        amplitude,
        bits,
        samples,
        state_perm,
        basis_times,
    })
}

/// Configuration for deterministic white or pink noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseConfig {
    /// Sample rate in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Number of samples to generate.
    pub num_samples: usize,
    /// Peak level in $\text{dBFS}$ ($\le 0$).
    pub level_dbfs: f64,
    /// Deterministic seed for the SplitMix64 random number generator.
    pub seed: u64,
    /// Optional fade-in/fade-out ramp shape.
    pub fade_window: FadeWindow,
    /// Fade-in/fade-out length in samples.
    pub fade_samples: usize,
}

impl NoiseConfig {
    /// Default configuration (`-6 dBFS`, no fade ramps).
    ///
    /// # Arguments
    /// * `sample_rate_hz` – sample rate in Hz.
    /// * `num_samples` – number of samples to generate.
    /// * `seed` – seed of the deterministic generator.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::{FadeWindow, NoiseConfig};
    ///
    /// let cfg = NoiseConfig::new(48_000.0, 1024, 7);
    /// assert_eq!(cfg.level_dbfs, -6.0);
    /// assert_eq!(cfg.fade_window, FadeWindow::None);
    /// ```
    pub fn new(sample_rate_hz: f64, num_samples: usize, seed: u64) -> Self {
        Self {
            sample_rate_hz,
            num_samples,
            level_dbfs: -6.0,
            seed,
            fade_window: FadeWindow::None,
            fade_samples: 0,
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform_open01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform_open01();
        let u2 = self.uniform_open01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn validate_noise_config(config: NoiseConfig) -> MeasureResult<f64> {
    if !config.sample_rate_hz.is_finite() || config.sample_rate_hz <= 0.0 {
        return Err(MeasureError::InvalidParameter {
            name: "sample_rate_hz",
            value: config.sample_rate_hz,
            reason: "muss endlich und > 0 Hz sein",
        });
    }
    if config.num_samples < 4 {
        return Err(MeasureError::InvalidParameter {
            name: "num_samples",
            value: config.num_samples as f64,
            reason: "muss >= 4 sein",
        });
    }
    dbfs_to_amplitude(config.level_dbfs)
}

fn remove_dc_and_normalize(samples: &mut [f64], target_peak: f64) {
    let mean = samples.iter().copied().sum::<f64>() / (samples.len() as f64);
    let mut peak = 0.0_f64;
    for s in samples.iter_mut() {
        *s -= mean;
        peak = peak.max(s.abs());
    }
    if peak > 1e-30 {
        let scale = target_peak / peak;
        for s in samples.iter_mut() {
            *s *= scale;
        }
    }
}

/// Generates deterministic, DC-free white Gaussian noise with peak level `level_dbfs`.
///
/// The same `config` (incl. seed) always yields the same samples.
///
/// # Errors
/// [`MeasureError::InvalidParameter`] for an invalid configuration (e.g. zero samples,
/// positive level or too long fades).
///
/// # Examples
/// ```
/// use filter_design_measure::{NoiseConfig, generate_white_noise};
///
/// let cfg = NoiseConfig::new(48_000.0, 4096, 1);
/// let a = generate_white_noise(cfg)?;
/// assert_eq!(a, generate_white_noise(cfg)?);
/// let peak = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
/// assert!((peak - 10f64.powf(-6.0 / 20.0)).abs() < 1e-9);
/// let mean = a.iter().sum::<f64>() / a.len() as f64;
/// assert!(mean.abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn generate_white_noise(config: NoiseConfig) -> MeasureResult<Vec<f64>> {
    let target_peak = validate_noise_config(config)?;
    let mut rng = SplitMix64(config.seed);
    let mut samples: Vec<f64> = (0..config.num_samples).map(|_| rng.normal()).collect();
    remove_dc_and_normalize(&mut samples, target_peak);
    apply_fade_in_out(
        &mut samples,
        config.fade_samples,
        config.fade_samples,
        config.fade_window,
    )?;
    Ok(samples)
}

/// Generates deterministic, DC-free pink noise (`-3 dB/oct`) using Paul Kellet's
/// 7-state filter with 512 warm-up samples.
///
/// # Errors
/// [`MeasureError::InvalidParameter`] for an invalid configuration.
///
/// # Examples
/// ```
/// use filter_design_measure::{NoiseConfig, generate_pink_noise};
///
/// let cfg = NoiseConfig::new(48_000.0, 8192, 3);
/// let p = generate_pink_noise(cfg)?;
/// assert_eq!(p.len(), 8192);
/// assert_eq!(p, generate_pink_noise(cfg)?);
/// let peak = p.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
/// assert!((peak - 10f64.powf(-6.0 / 20.0)).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn generate_pink_noise(config: NoiseConfig) -> MeasureResult<Vec<f64>> {
    let target_peak = validate_noise_config(config)?;
    let mut rng = SplitMix64(config.seed);

    let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut step = |white: f64| -> f64 {
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        let pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;
        pink
    };

    for _ in 0..512 {
        let _ = step(rng.normal());
    }
    let mut samples: Vec<f64> = (0..config.num_samples)
        .map(|_| step(rng.normal()))
        .collect();
    remove_dc_and_normalize(&mut samples, target_peak);
    apply_fade_in_out(
        &mut samples,
        config.fade_samples,
        config.fade_samples,
        config.fade_window,
    )?;
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mls_primitive_polynomials_have_full_period_and_balance() {
        for order in 4..=16u8 {
            let mls = generate_mls(order, -6.0).unwrap();
            let expected_len = (1usize << order) - 1;
            assert_eq!(mls.len(), expected_len);

            let mut seen = vec![false; expected_len + 1];
            for &s in &mls.state_perm {
                assert!(s >= 1 && (s as usize) <= expected_len);
                assert!(
                    !seen[s as usize],
                    "Doppelter Zustand {s} bei MLS-Ordnung {order}"
                );
                seen[s as usize] = true;
            }
            let ones: usize = mls.bits.iter().map(|&b| b as usize).sum();
            assert_eq!(ones, expected_len.div_ceil(2));
        }
    }

    #[test]
    fn white_and_pink_noise_are_deterministic_and_pink_slopes_minus_3db_oct() {
        let cfg = NoiseConfig::new(48_000.0, 32_768, 42);
        let w1 = generate_white_noise(cfg).unwrap();
        let w2 = generate_white_noise(cfg).unwrap();
        assert_eq!(w1, w2);

        let p = generate_pink_noise(cfg).unwrap();
        let mut buf: Vec<Complex64> = p.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        fft_in_place(&mut buf, false);
        let band_power = |f_lo: f64, f_hi: f64| -> f64 {
            let k_lo = (f_lo * 32_768.0 / 48_000.0).ceil() as usize;
            let k_hi = (f_hi * 32_768.0 / 48_000.0).floor() as usize;
            let sum: f64 = buf[k_lo..=k_hi].iter().map(|c| c.norm_sqr()).sum();
            sum / ((k_hi - k_lo + 1) as f64)
        };
        let db_low = 10.0 * band_power(200.0, 400.0).log10();
        let db_high = 10.0 * band_power(3_200.0, 6_400.0).log10();
        // 4 octaves higher -> expected approx. -12 dB.
        let diff = db_high - db_low;
        assert!(
            (-14.0..-10.0).contains(&diff),
            "Rosa-Rausch-Flanke über 4 Okt.: {diff:.2} dB"
        );
    }

    #[test]
    fn log_sweep_generates_valid_inverse_and_post_silence() {
        let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 0.5)).unwrap();
        assert_eq!(sweep.samples.len(), 24_000);
        assert_eq!(sweep.inverse_filter.len(), 24_000);
        assert!(sweep.harmonic_offset_samples(2).unwrap() > sweep.harmonic_offset_samples(3).unwrap() * 0.5);
        let padded = sweep.with_post_silence(0.25).unwrap();
        assert_eq!(padded.len(), 36_000);
    }
}
