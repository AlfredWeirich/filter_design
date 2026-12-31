//! Deterministische Mess-Signale für Akustik- und Impedanzmessungen:
//! * Exponentieller Sinus-Sweep nach Farina inkl. inversem `-6 dB/Okt.`-Filter.
//! * Maximalfolgen (MLS) der Ordnungen `4..=20` inkl. Zustandstabelle für die schnelle
//!   Walsh-Hadamard-Transformation (FHT).
//! * Deterministisches weißes und rosa Rauschen (Paul-Kellet-Filter) per Seed.

use core::f64::consts::{PI, TAU};

use filter_design::math::fft::fft_in_place;
use num_complex::Complex64;

use crate::error::{MeasureError, MeasureResult};

/// Wandelt einen Pegel in $\text{dBFS}$ ($\le 0$) in eine lineare Spitzenamplitude in `(0, 1]` um.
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

/// Wandelt eine lineare Amplitude in $\text{dBFS}$ um.
#[inline]
pub fn amplitude_to_dbfs(amp: f64) -> f64 {
    let a = amp.abs();
    if a <= 0.0 || !a.is_finite() {
        f64::NEG_INFINITY
    } else {
        20.0 * a.log10()
    }
}

/// Fensterform für Ein- und Ausblendrampen an Stimulus-Rändern.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FadeWindow {
    /// Keine Rampe.
    None,
    /// Lineare Rampe.
    Linear,
    /// Glatte Raised-Cosine-(Hann-)Rampe.
    RaisedCosine,
}

/// Wendet eine Ein- und Ausblendrampe *in-place* auf `samples` an.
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

/// Konfiguration eines exponentiellen Sinus-Sweeps nach Farina.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogSweepConfig {
    /// Abtastrate in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Startfrequenz $f_1$ in $\text{Hz}$.
    pub f_start_hz: f64,
    /// Endfrequenz $f_2 < f_s / 2$ in $\text{Hz}$.
    pub f_end_hz: f64,
    /// Sweep-Dauer $T$ in Sekunden.
    pub duration_seconds: f64,
    /// Spitzenpegel in $\text{dBFS}$ ($\le 0$).
    pub level_dbfs: f64,
    /// Einblenddauer in Sekunden.
    pub fade_in_seconds: f64,
    /// Ausblenddauer in Sekunden.
    pub fade_out_seconds: f64,
}

impl LogSweepConfig {
    /// Praxisüblicher Standard-Sweep (`20 Hz .. 20 kHz`, `-12 dBFS`, `20 ms` / `5 ms` Rampen).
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

/// Erzeugter exponentieller Sinus-Sweep inklusive zeitumgekehrtem inversem Filter.
#[derive(Debug, Clone, PartialEq)]
pub struct LogSweep {
    /// Verwendete Konfiguration.
    pub config: LogSweepConfig,
    /// Vorwärts-Sweep-Samples $s[n]$.
    pub samples: Vec<f64>,
    /// Zeitumgekehrtes, `-6 dB/Okt.`-gewichtetes inverses Filter $s_{\text{inv}}[n]$
    /// (normiert auf Durchlassverstärkung `1.0`).
    pub inverse_filter: Vec<f64>,
    rate_l: f64,
}

impl LogSweep {
    /// Sweep-Zeitkonstante $L = T / \ln(f_2 / f_1)$ in Sekunden pro Neper.
    #[inline]
    pub fn rate_seconds_per_neper(&self) -> f64 {
        self.rate_l
    }

    /// Position der `harmonic`-ten harmonischen Impulsantwort ($m \ge 2$) **vor** dem
    /// linearen Hauptpeak in Samples: $\Delta n_m = f_s \cdot L \cdot \ln m$.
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

    /// Hängt `silence_seconds` Nullen an den Sweep an (für Raum-Nachhallzeit bei der Messung).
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

/// Erzeugt einen exponentiellen Sinus-Sweep nach Farina inkl. normiertem inversem Filter.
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

    // Farinas zeitumgekehrtes, exponentiell gewichtetes inverses Filter: s_inv[i] = s[N-1-i] * exp(-t_rev / L).
    let mut inverse_filter = Vec::with_capacity(n);
    for i in 0..n {
        let t_rev = ((n - 1 - i) as f64) / config.sample_rate_hz;
        inverse_filter.push(samples[n - 1 - i] * (-t_rev / rate_l).exp());
    }

    // Normierung über die lineare Faltung am geometrischen Bandmitten-Bin.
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

/// Liefert die Feedback-Maske (ohne das führende $x^m$-Bit) eines primitiven Polynoms
/// über $\text{GF}(2)$ für Ordnungen `4..=20`.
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

/// Erzeugte Maximalfolge (MLS) der Länge $L = 2^m - 1$ inklusive Permutations- und Basistabelle
/// für die schnelle Walsh-Hadamard-Entfaltung (FHT).
#[derive(Debug, Clone, PartialEq)]
pub struct MlsSequence {
    /// Registerordnung $m \in 4..=20$.
    pub order: u8,
    /// Lineare Spitzenamplitude $A \in (0, 1]$.
    pub amplitude: f64,
    /// Binärfolge $b_n \in \{0, 1\}$ der Länge $L = 2^m - 1$.
    pub bits: Vec<u8>,
    /// Bipolare Ausgangssamples $x[n] = A (1 - 2 b_n)$ der Länge $L$.
    pub samples: Vec<f64>,
    /// LFSR-Zustandspermutation $S[n] \in 1..=L$.
    pub state_perm: Vec<u32>,
    /// Indizes $n_r$, an denen $S[n_r] = 2^r$ gilt (für $r = 0..m$).
    pub basis_times: [usize; 20],
}

impl MlsSequence {
    /// Periodenlänge $L = 2^m - 1$.
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Gibt `true` zurück, falls die Folge leer ist.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Wiederholt die MLS `repetitions`-mal (z. B. 1 Aufwärmperiode + $K$ Mittelungsperioden).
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

/// Erzeugt eine Maximalfolge (MLS) der Ordnung `order` (`4..=20`) bei Pegel `level_dbfs`.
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

/// Konfiguration für deterministisches weißes oder rosa Rauschen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseConfig {
    /// Abtastrate in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Anzahl der zu erzeugenden Samples.
    pub num_samples: usize,
    /// Spitzenpegel in $\text{dBFS}$ ($\le 0$).
    pub level_dbfs: f64,
    /// Deterministischer Startwert (Seed) für den SplitMix64-Zufallsgenerator.
    pub seed: u64,
    /// Optionale Ein-/Ausblendrampe.
    pub fade_window: FadeWindow,
    /// Ein-/Ausblenddauer in Samples.
    pub fade_samples: usize,
}

impl NoiseConfig {
    /// Standardkonfiguration (`-6 dBFS`, keine Rampe).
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

/// Erzeugt deterministisches, DC-freies weißes Gauß-Rauschen mit Spitzenpegel `level_dbfs`.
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

/// Erzeugt deterministisches, DC-freies rosa Rauschen (`-3 dB/Okt.`) nach Paul Kellets
/// 7-Zustands-Filter mit 512 Aufwärm-Samples.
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
        // 4 Oktaven höher -> erwartet ca. -12 dB.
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
