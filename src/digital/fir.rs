//! Linearphasige digitale FIR-Filter (*Finite Impulse Response*):
//! * Windowed-Sinc-Synthese für `LP`, `HP`, `BP` und `BS`
//! * Klassische Fensterfunktionen (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, `Kaiser`)
//! * Automatische Ordnungs- und β-Abschätzung über [`kaiserord`] sowie Maskenentwurf (`design_from_mask`)
//! * Kausales Echtzeit-Streaming ([`StreamingFir`] mit Ringpuffer)
//! * Nullphasige Offline-Filterung ([`FirFilter::filter_zero_phase`]) ohne Betragsquadrierung `|H|²`

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::order::{BandEdgesSpec, FilterMaskSpec};
use crate::transform::FilterBand;
use crate::zpk::digital_freq_to_omega;

/// Numerisch sinnvolle Obergrenze für automatisch bestimmte FIR-Tap-Zahlen.
const MAX_FIR_TAPS: usize = 65_537;

/// Relative Toleranz zur Erkennung exakter Symmetrie (Linearphase Typ I/II).
const SYMMETRY_REL_TOL: f64 = 1e-12;

/// Fensterfunktionen für die Windowed-Sinc-FIR-Synthese.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FirWindow {
    /// Rechteckfenster (schmalste Hauptkeule, ~−13 dB Nebenkeulen).
    Rectangular,
    /// Hann-Fenster (~−31 dB Nebenkeulen, glatt auf Null an den Rändern).
    Hann,
    /// Hamming-Fenster (~−43 dB Nebenkeulen).
    Hamming,
    /// 3-Term-Blackman-Fenster (~−58 dB Nebenkeulen).
    Blackman,
    /// 4-Term-Blackman-Harris-Fenster (~−92 dB Nebenkeulen).
    BlackmanHarris,
    /// Kaiser-Bessel-Fenster mit frei wählbarem Formparameter `beta` (`0.0 <= beta <= 50.0`).
    Kaiser {
        /// Formparameter β (`0` entspricht Rechteck, `~5.6` ≈ 60 dB, `~8.9` ≈ 90 dB).
        beta: f64,
    },
}

impl FirWindow {
    /// Berechnet die `num_taps` symmetrischen Fensterkoeffizienten.
    pub fn coefficients(self, num_taps: usize) -> FilterResult<Vec<f64>> {
        if num_taps == 0 {
            return Err(FilterError::InvalidOrder(0));
        }
        if num_taps == 1 {
            if let Self::Kaiser { beta } = self {
                validate_beta(beta)?;
            }
            return Ok(vec![1.0]);
        }

        let m = (num_taps - 1) as f64;
        let mut out = Vec::with_capacity(num_taps);
        match self {
            Self::Rectangular => out.resize(num_taps, 1.0),
            Self::Hann => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(0.5 - 0.5 * theta.cos());
                }
            }
            Self::Hamming => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(0.54 - 0.46 * theta.cos());
                }
            }
            Self::Blackman => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(0.42 - 0.5 * theta.cos() + 0.08 * (2.0 * theta).cos());
                }
            }
            Self::BlackmanHarris => {
                for n in 0..num_taps {
                    let theta = TAU * (n as f64) / m;
                    out.push(
                        0.35875 - 0.48829 * theta.cos() + 0.14128 * (2.0 * theta).cos()
                            - 0.01168 * (3.0 * theta).cos(),
                    );
                }
            }
            Self::Kaiser { beta } => {
                validate_beta(beta)?;
                let denom = bessel_i0(beta);
                for n in 0..num_taps {
                    let r = 2.0 * (n as f64) / m - 1.0;
                    let arg = beta * (1.0 - r * r).max(0.0).sqrt();
                    out.push(bessel_i0(arg) / denom);
                }
            }
        }
        Ok(out)
    }
}

/// Ergebnis der empirischen Kaiser-Ordnungsabschätzung ([`kaiserord`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaiserOrderEstimate {
    /// Geschätzte Anzahl der FIR-Koeffizienten (`order + 1`).
    pub num_taps: usize,
    /// Kaiser-Formparameter β.
    pub beta: f64,
}

/// Schätzt benötigte Tap-Zahl und Formparameter β für ein Kaiser-FIR-Filter
/// nach Oppenheim & Schafer (`scipy.signal.kaiserord`).
pub fn kaiserord(
    stopband_atten_db: f64,
    transition_width_hz: f64,
    sample_rate_hz: f64,
) -> FilterResult<KaiserOrderEstimate> {
    validate_sample_rate(sample_rate_hz)?;
    if !stopband_atten_db.is_finite() || stopband_atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(stopband_atten_db));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    if !transition_width_hz.is_finite()
        || transition_width_hz <= 0.0
        || transition_width_hz >= nyquist_hz
    {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: transition_width_hz,
            nyquist_hz,
        });
    }

    let a = stopband_atten_db;
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    };

    let dw = TAU * transition_width_hz / sample_rate_hz;
    let raw_order = if a > 7.95 {
        ((a - 7.95) / (2.285 * dw)).ceil() as usize
    } else {
        2
    };
    let order = raw_order.max(2);
    let num_taps = order.saturating_add(1);
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }

    Ok(KaiserOrderEstimate { num_taps, beta })
}

/// Digitales FIR-Filter (*Finite Impulse Response*) mit direkter Koeffizienten-Darstellung.
#[derive(Debug, Clone, PartialEq)]
pub struct FirFilter {
    taps: Vec<f64>,
}

impl FirFilter {
    /// Erzeugt ein FIR-Filter aus validierten Impulsantwort-Koeffizienten `taps`.
    pub fn from_taps(taps: Vec<f64>) -> FilterResult<Self> {
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        for &h in &taps {
            if !h.is_finite() {
                return Err(FilterError::InvalidComponentValue {
                    name: "tap",
                    value: h,
                });
            }
        }
        Ok(Self { taps })
    }

    /// Synthetisiert ein linearphasiges Windowed-Sinc-FIR-Filter für `band` und `window`.
    ///
    /// Für [`FilterBand::Highpass`] und [`FilterBand::Bandstop`] wird eine **ungerade**
    /// Tap-Zahl gefordert (Typ-I-Linearphase), damit der Frequenzgang bei der Nyquist-Frequenz
    /// nicht konstruktiv auf `0` gezwungen wird.
    pub fn design(
        num_taps: usize,
        band: FilterBand,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        if num_taps == 0 {
            return Err(FilterError::InvalidOrder(0));
        }
        if num_taps > MAX_FIR_TAPS {
            return Err(FilterError::OrderTooHigh {
                order: num_taps,
                max: MAX_FIR_TAPS,
            });
        }
        validate_sample_rate(sample_rate_hz)?;
        let nyquist = 0.5 * sample_rate_hz;

        match band {
            FilterBand::Lowpass { cutoff_hz } => {
                validate_digital_cutoff(cutoff_hz, nyquist)?;
            }
            FilterBand::Highpass { cutoff_hz } => {
                validate_digital_cutoff(cutoff_hz, nyquist)?;
                if num_taps.is_multiple_of(2) {
                    return Err(FilterError::SynthesisFailed(
                        "FIR-Hochpass erfordert eine ungerade Tap-Zahl (Typ-I-Linearphase)".into(),
                    ));
                }
            }
            FilterBand::Bandpass { low_hz, high_hz } => {
                validate_digital_band(low_hz, high_hz, nyquist)?;
            }
            FilterBand::Bandstop { low_hz, high_hz } => {
                validate_digital_band(low_hz, high_hz, nyquist)?;
                if num_taps.is_multiple_of(2) {
                    return Err(FilterError::SynthesisFailed(
                        "FIR-Bandsperre erfordert eine ungerade Tap-Zahl (Typ-I-Linearphase)".into(),
                    ));
                }
            }
            FilterBand::Allpass { .. } => {
                return Err(FilterError::SynthesisFailed(
                    "FIR-Allpass wird von der Windowed-Sinc-Synthese nicht unterstützt".into(),
                ));
            }
        }

        let win = window.coefficients(num_taps)?;
        let alpha = 0.5 * ((num_taps - 1) as f64);
        let mut taps = Vec::with_capacity(num_taps);

        for (n, &w) in win.iter().enumerate() {
            let x = (n as f64) - alpha;
            let ideal = match band {
                FilterBand::Lowpass { cutoff_hz } => ideal_lowpass_sample(x, cutoff_hz / sample_rate_hz),
                FilterBand::Highpass { cutoff_hz } => {
                    unit_impulse(x) - ideal_lowpass_sample(x, cutoff_hz / sample_rate_hz)
                }
                FilterBand::Bandpass { low_hz, high_hz } => {
                    ideal_lowpass_sample(x, high_hz / sample_rate_hz)
                        - ideal_lowpass_sample(x, low_hz / sample_rate_hz)
                }
                FilterBand::Bandstop { low_hz, high_hz } => {
                    unit_impulse(x)
                        - (ideal_lowpass_sample(x, high_hz / sample_rate_hz)
                            - ideal_lowpass_sample(x, low_hz / sample_rate_hz))
                }
                FilterBand::Allpass { .. } => 0.0,
            };
            taps.push(ideal * w);
        }

        // Exakte 0-dB-Normierung im Durchlassbereich.
        let norm = match band {
            FilterBand::Lowpass { .. } | FilterBand::Bandstop { .. } => {
                taps.iter().copied().sum::<f64>()
            }
            FilterBand::Highpass { .. } => taps
                .iter()
                .enumerate()
                .map(|(n, &h)| if n.is_multiple_of(2) { h } else { -h })
                .sum::<f64>()
                .abs(),
            FilterBand::Bandpass { low_hz, high_hz } => {
                let omega0 = PI * (low_hz + high_hz) / sample_rate_hz;
                eval_taps(&taps, omega0).norm()
            }
            FilterBand::Allpass { .. } => 1.0,
        };

        if !norm.is_finite() || norm.abs() <= 1e-15 {
            return Err(FilterError::SynthesisFailed(
                "Normierung fehlgeschlagen: Durchlassverstärkung liegt nahe Null".into(),
            ));
        }
        for h in &mut taps {
            *h /= norm;
        }

        Ok(Self { taps })
    }

    /// Bequemer Tiefpass-Konstruktor.
    pub fn lowpass(
        num_taps: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Lowpass { cutoff_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Bequemer Hochpass-Konstruktor (erfordert ungerade Tap-Zahl).
    pub fn highpass(
        num_taps: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Highpass { cutoff_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Bequemer Bandpass-Konstruktor.
    pub fn bandpass(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Bandpass { low_hz, high_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Bequemer Bandsperren-Konstruktor (erfordert ungerade Tap-Zahl).
    pub fn bandstop(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
        window: FirWindow,
    ) -> FilterResult<Self> {
        Self::design(
            num_taps,
            FilterBand::Bandstop { low_hz, high_hz },
            sample_rate_hz,
            window,
        )
    }

    /// Entwirft ein Typ-I-linearphasiges Kaiser-FIR-Filter (ungerade Tap-Zahl) aus
    /// Übergangsbreite und geforderter Sperrdämpfung.
    pub fn design_kaiser(
        band: FilterBand,
        transition_width_hz: f64,
        stopband_atten_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<(KaiserOrderEstimate, Self)> {
        let mut est = kaiserord(stopband_atten_db, transition_width_hz, sample_rate_hz)?;
        if est.num_taps.is_multiple_of(2) {
            est.num_taps += 1;
        }
        let filter = Self::design(
            est.num_taps,
            band,
            sample_rate_hz,
            FirWindow::Kaiser { beta: est.beta },
        )?;
        Ok((est, filter))
    }

    /// Entwirft ein Typ-I-linearphasiges Kaiser-FIR-Filter direkt aus einer digitalen
    /// [`FilterMaskSpec`] (`sample_rate_hz` muss `Some(fs)` sein).
    pub fn design_from_mask(spec: &FilterMaskSpec) -> FilterResult<(KaiserOrderEstimate, Self)> {
        let fs = spec
            .sample_rate_hz
            .ok_or(FilterError::InvalidSampleRate(0.0))?;
        validate_sample_rate(fs)?;
        if !spec.gpass_db.is_finite()
            || !spec.gstop_db.is_finite()
            || spec.gpass_db <= 0.0
            || spec.gpass_db >= spec.gstop_db
        {
            return Err(FilterError::InvalidRippleSpec {
                gpass_db: spec.gpass_db,
                gstop_db: spec.gstop_db,
            });
        }

        let nyquist = 0.5 * fs;
        let (band, transition_hz) = match spec.edges {
            BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
                if !pass_hz.is_finite()
                    || !stop_hz.is_finite()
                    || pass_hz <= 0.0
                    || pass_hz >= stop_hz
                    || stop_hz >= nyquist
                {
                    return Err(FilterError::InvalidBandEdges {
                        low_hz: pass_hz,
                        high_hz: stop_hz,
                    });
                }
                (
                    FilterBand::Lowpass {
                        cutoff_hz: 0.5 * (pass_hz + stop_hz),
                    },
                    stop_hz - pass_hz,
                )
            }
            BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
                if !stop_hz.is_finite()
                    || !pass_hz.is_finite()
                    || stop_hz <= 0.0
                    || stop_hz >= pass_hz
                    || pass_hz >= nyquist
                {
                    return Err(FilterError::InvalidBandEdges {
                        low_hz: stop_hz,
                        high_hz: pass_hz,
                    });
                }
                (
                    FilterBand::Highpass {
                        cutoff_hz: 0.5 * (stop_hz + pass_hz),
                    },
                    pass_hz - stop_hz,
                )
            }
            BandEdgesSpec::Bandpass {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            } => {
                if !stop_low_hz.is_finite()
                    || !pass_low_hz.is_finite()
                    || !pass_high_hz.is_finite()
                    || !stop_high_hz.is_finite()
                    || stop_low_hz <= 0.0
                    || stop_low_hz >= pass_low_hz
                    || pass_low_hz >= pass_high_hz
                    || pass_high_hz >= stop_high_hz
                    || stop_high_hz >= nyquist
                {
                    return Err(FilterError::InvalidBandEdges {
                        low_hz: stop_low_hz,
                        high_hz: stop_high_hz,
                    });
                }
                (
                    FilterBand::Bandpass {
                        low_hz: 0.5 * (stop_low_hz + pass_low_hz),
                        high_hz: 0.5 * (pass_high_hz + stop_high_hz),
                    },
                    (pass_low_hz - stop_low_hz).min(stop_high_hz - pass_high_hz),
                )
            }
            BandEdgesSpec::Bandstop {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            } => {
                if !pass_low_hz.is_finite()
                    || !stop_low_hz.is_finite()
                    || !stop_high_hz.is_finite()
                    || !pass_high_hz.is_finite()
                    || pass_low_hz <= 0.0
                    || pass_low_hz >= stop_low_hz
                    || stop_low_hz >= stop_high_hz
                    || stop_high_hz >= pass_high_hz
                    || pass_high_hz >= nyquist
                {
                    return Err(FilterError::InvalidBandEdges {
                        low_hz: pass_low_hz,
                        high_hz: pass_high_hz,
                    });
                }
                (
                    FilterBand::Bandstop {
                        low_hz: 0.5 * (pass_low_hz + stop_low_hz),
                        high_hz: 0.5 * (stop_high_hz + pass_high_hz),
                    },
                    (stop_low_hz - pass_low_hz).min(pass_high_hz - stop_high_hz),
                )
            }
        };

        // Symmetrischer Durchlass-Ripple (±gpass_db nach 0-dB-Normierung) und Sperrdämpfung:
        let ratio_p = 10.0_f64.powf(spec.gpass_db / 20.0);
        let delta_p = (ratio_p - 1.0) / (ratio_p + 1.0);
        let atten_p_db = if delta_p > 0.0 {
            -20.0 * delta_p.log10()
        } else {
            spec.gstop_db
        };
        let mut eff_atten_db = spec.gstop_db.max(atten_p_db);
        let (mut est, mut filter) = Self::design_kaiser(band, transition_hz, eff_atten_db, fs)?;

        // Strikte Nachprüfung und Feinjustierung der Bandkanten (insb. bei konstruktiver
        // Überlagerung beider Übergangsflanken in Bandpass-/Bandsperren-Filtern).
        let (pass_edges, stop_edges) = mask_check_points(spec.edges, transition_hz, nyquist);
        for _ in 0..24 {
            let pass_ok = pass_edges.iter().all(|&fp| {
                filter
                    .magnitude_db_at(fp, fs)
                    .is_ok_and(|db| db >= -spec.gpass_db && db <= spec.gpass_db)
            });
            let stop_edge_ok = stop_edges.edges.iter().all(|&f_stop| {
                filter
                    .magnitude_db_at(f_stop, fs)
                    .is_ok_and(|db| db <= -spec.gstop_db)
            });
            let stop_lobe_ok = stop_edges.lobes.iter().all(|&f_lobe| {
                filter
                    .magnitude_db_at(f_lobe, fs)
                    .is_ok_and(|db| db <= -spec.gstop_db)
            });

            if pass_ok && stop_edge_ok && stop_lobe_ok {
                break;
            }

            if !stop_lobe_ok {
                eff_atten_db += 1.5;
                let next_est = kaiserord(eff_atten_db, transition_hz, fs)?;
                let mut next_taps = next_est.num_taps.max(est.num_taps);
                if next_taps.is_multiple_of(2) {
                    next_taps += 1;
                }
                if next_taps > MAX_FIR_TAPS {
                    return Err(FilterError::OrderTooHigh {
                        order: next_taps,
                        max: MAX_FIR_TAPS,
                    });
                }
                est = KaiserOrderEstimate {
                    num_taps: next_taps,
                    beta: next_est.beta,
                };
            } else {
                let next_taps = est.num_taps + 2;
                if next_taps > MAX_FIR_TAPS {
                    return Err(FilterError::OrderTooHigh {
                        order: next_taps,
                        max: MAX_FIR_TAPS,
                    });
                }
                est.num_taps = next_taps;
            }
            filter = Self::design(
                est.num_taps,
                band,
                fs,
                FirWindow::Kaiser { beta: est.beta },
            )?;
        }

        Ok((est, filter))
    }

    /// Impulsantwort-Koeffizienten `h[0..num_taps]`.
    #[inline]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// Anzahl der Filterkoeffizienten (Taps).
    #[inline]
    pub fn num_taps(&self) -> usize {
        self.taps.len()
    }

    /// Filterordnung `N = num_taps - 1`.
    #[inline]
    pub fn order(&self) -> usize {
        self.taps.len().saturating_sub(1)
    }

    /// Prüft, ob die Koeffizienten symmetrisch sind (`h[n] == h[M - n]`, exakte Linearphase).
    pub fn is_linear_phase(&self) -> bool {
        let max_abs = self
            .taps
            .iter()
            .copied()
            .fold(0.0_f64, |acc, h| acc.max(h.abs()));
        let tol = SYMMETRY_REL_TOL * max_abs.max(1.0);
        let n = self.taps.len();
        for i in 0..(n / 2) {
            if (self.taps[i] - self.taps[n - 1 - i]).abs() > tol {
                return false;
            }
        }
        true
    }

    /// Konstante Gruppenlaufzeit in Samples für linearphasige (symmetrische) FIR-Filter.
    pub fn linear_phase_delay_samples(&self) -> Option<f64> {
        self.is_linear_phase().then_some(0.5 * (self.order() as f64))
    }

    /// Komplexer Frequenzgang `H(e^{jω})` bei normierter Kreisfrequenz `omega` (`rad/sample`).
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        eval_taps(&self.taps, omega)
    }

    /// Komplexer Frequenzgang bei Frequenz `freq_hz` und Abtastrate `sample_rate_hz`.
    pub fn freq_response_hz(
        &self,
        freq_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Complex64> {
        Ok(self.freq_response(digital_freq_to_omega(freq_hz, sample_rate_hz)?))
    }

    /// Linearer Betrag `|H(f)|`.
    pub fn magnitude_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Pegel `20·log10(|H(f)|)` in dB.
    pub fn magnitude_db_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        let mag = self.magnitude_at(freq_hz, sample_rate_hz)?;
        if mag <= 0.0 {
            Ok(f64::NEG_INFINITY)
        } else {
            Ok(20.0 * mag.log10())
        }
    }

    /// Phase in Radiant.
    pub fn phase_rad_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phase in Grad.
    pub fn phase_deg_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.phase_rad_at(freq_hz, sample_rate_hz)?.to_degrees())
    }

    /// Gruppenlaufzeit in Samples bei normierter Kreisfrequenz `omega` (`rad/sample`).
    ///
    /// Für symmetrische FIR-Filter exakt konstant `(num_taps - 1) / 2`.
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        if let Some(delay) = self.linear_phase_delay_samples() {
            return delay;
        }
        let mut h = Complex64::new(0.0, 0.0);
        let mut nh = Complex64::new(0.0, 0.0);
        for (n, &tap) in self.taps.iter().enumerate() {
            let e = Complex64::from_polar(tap, -omega * (n as f64));
            h += e;
            nh += e * (n as f64);
        }
        if h.norm_sqr() <= 1e-30 {
            0.5 * (self.order() as f64)
        } else {
            (nh / h).re
        }
    }

    /// Gruppenlaufzeit in Sekunden bei Frequenz `freq_hz` und Abtastrate `sample_rate_hz`.
    pub fn group_delay_seconds(
        &self,
        freq_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<f64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
    }

    /// Kausale Offline-Faltung eines Signals (mit Null-Anfangszustand).
    pub fn filter_causal(&self, input: &[f64]) -> Vec<f64> {
        let mut stream = self.streaming();
        let mut out = vec![0.0; input.len()];
        for (dst, &src) in out.iter_mut().zip(input) {
            *dst = stream.process_sample(src);
        }
        out
    }

    /// Nullphasige Offline-Filterung eines symmetrischen Typ-I-FIR-Filters (ungerade Tap-Zahl).
    ///
    /// Durch Odd-Extension-Edge-Padding um `delay = (num_taps - 1) / 2` Samples auf beiden
    /// Seiten und exakte Laufzeitkompensation entsteht **null Phasenversatz ohne Betragsquadrierung**
    /// (im Gegensatz zu `SosFilter::filtfilt`, das `|H|` quadriert).
    pub fn filter_zero_phase(&self, input: &[f64]) -> FilterResult<Vec<f64>> {
        if self.taps.len().is_multiple_of(2) || !self.is_linear_phase() {
            return Err(FilterError::SynthesisFailed(
                "filter_zero_phase erfordert ein symmetrisches FIR-Filter mit ungerader Tap-Zahl"
                    .into(),
            ));
        }
        let delay = (self.taps.len() - 1) / 2;
        let min_len = delay + 1;
        let n = input.len();
        if n < min_len {
            return Err(FilterError::SignalTooShort { len: n, min_len });
        }

        // Odd-Extension-Padding der Länge `delay` links und rechts.
        let total = n + 2 * delay;
        let mut padded = Vec::with_capacity(total);
        let x0 = input[0];
        for k in (1..=delay).rev() {
            padded.push(2.0 * x0 - input[k]);
        }
        padded.extend_from_slice(input);
        let x_last = input[n - 1];
        for k in 1..=delay {
            padded.push(2.0 * x_last - input[n - 1 - k]);
        }

        let mut out = Vec::with_capacity(n);
        let taps = &self.taps;
        let t_len = taps.len();
        for i in 0..n {
            let mut acc = 0.0;
            for (k, &h) in taps.iter().enumerate() {
                acc += h * padded[i + t_len - 1 - k];
            }
            out.push(acc);
        }
        Ok(out)
    }

    /// Erzeugt ein kausales Echtzeit-[`StreamingFir`] (klont die Koeffizienten).
    pub fn streaming(&self) -> StreamingFir {
        self.clone().into_streaming()
    }

    /// Wandelt dieses Filter ohne zusätzliche Kopie der Koeffizienten in ein [`StreamingFir`] um.
    pub fn into_streaming(self) -> StreamingFir {
        let len = self.taps.len();
        StreamingFir {
            taps: self.taps,
            buf: vec![0.0; len],
            head: 0,
        }
    }
}

/// Kausaler Echtzeit-FIR-Prozessor mit vorallokiertem Ringpuffer.
#[derive(Debug, Clone)]
pub struct StreamingFir {
    taps: Vec<f64>,
    buf: Vec<f64>,
    head: usize,
}

impl StreamingFir {
    /// Setzt den internen Ringpuffer auf Null zurück.
    #[inline]
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.head = 0;
    }

    /// Initialisiert den Ringpuffer auf den stationären Gleichanteil `x0`.
    #[inline]
    pub fn set_steady_state(&mut self, x0: f64) {
        self.buf.fill(x0);
        self.head = 0;
    }

    /// Verarbeitet ein einzelnes Sample.
    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let n = self.buf.len();
        self.buf[self.head] = x;
        let mut acc = 0.0;
        let mut idx = self.head;
        for &h in &self.taps {
            acc += h * self.buf[idx];
            if idx == 0 {
                idx = n - 1;
            } else {
                idx -= 1;
            }
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
        }
        acc
    }

    /// Verarbeitet einen Sample-Block *in-place*.
    #[inline]
    pub fn process_chunk_in_place(&mut self, samples: &mut [f64]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
    }

    /// Verarbeitet `input` in den Ausgabepuffer `out` gleicher Länge.
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (dst, &src) in out.iter_mut().zip(input) {
            *dst = self.process_sample(src);
        }
        Ok(())
    }
}

/// Modifizierte Besselfunktion 1. Gattung, 0. Ordnung `I_0(x)` über konvergente Potenzreihe.
fn bessel_i0(x: f64) -> f64 {
    let half_sq = 0.25 * x * x;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=60 {
        let kf = k as f64;
        term *= half_sq / (kf * kf);
        sum += term;
        if term <= 1e-16 * sum {
            break;
        }
    }
    sum
}

#[inline]
fn ideal_lowpass_sample(x: f64, fc_norm: f64) -> f64 {
    if x.abs() <= 1e-12 {
        2.0 * fc_norm
    } else {
        (TAU * fc_norm * x).sin() / (PI * x)
    }
}

#[inline]
fn unit_impulse(x: f64) -> f64 {
    if x.abs() <= 1e-12 { 1.0 } else { 0.0 }
}

fn eval_taps(taps: &[f64], omega: f64) -> Complex64 {
    let mut acc = Complex64::new(0.0, 0.0);
    for (n, &h) in taps.iter().enumerate() {
        acc += Complex64::from_polar(h, -omega * (n as f64));
    }
    acc
}

fn validate_sample_rate(sample_rate_hz: f64) -> FilterResult<()> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    Ok(())
}

fn validate_beta(beta: f64) -> FilterResult<()> {
    if !beta.is_finite() || !(0.0..=50.0).contains(&beta) {
        return Err(FilterError::InvalidComponentValue {
            name: "beta",
            value: beta,
        });
    }
    Ok(())
}

fn validate_digital_cutoff(cutoff_hz: f64, nyquist_hz: f64) -> FilterResult<()> {
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyquist_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz,
            nyquist_hz,
        });
    }
    Ok(())
}

fn validate_digital_band(low_hz: f64, high_hz: f64, nyquist_hz: f64) -> FilterResult<()> {
    if !low_hz.is_finite()
        || !high_hz.is_finite()
        || low_hz <= 0.0
        || low_hz >= high_hz
        || high_hz >= nyquist_hz
    {
        return Err(FilterError::InvalidBandEdges { low_hz, high_hz });
    }
    Ok(())
}

struct StopCheckPoints {
    edges: Vec<f64>,
    lobes: Vec<f64>,
}

fn mask_check_points(
    edges: BandEdgesSpec,
    transition_hz: f64,
    nyquist_hz: f64,
) -> (Vec<f64>, StopCheckPoints) {
    let mut pass = Vec::new();
    let mut stop_e = Vec::new();
    let mut stop_l = Vec::new();
    let push_lobes_above = |base: f64, out: &mut Vec<f64>| {
        for k in 1..=6 {
            let f = (base + 0.25 * (k as f64) * transition_hz).min(nyquist_hz);
            out.push(f);
        }
    };
    let push_lobes_below = |base: f64, out: &mut Vec<f64>| {
        for k in 1..=6 {
            let f = (base - 0.25 * (k as f64) * transition_hz).max(0.0);
            out.push(f);
        }
    };

    match edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            pass.extend([0.0, 0.5 * pass_hz, pass_hz]);
            stop_e.push(stop_hz);
            push_lobes_above(stop_hz, &mut stop_l);
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            pass.extend([pass_hz, 0.5 * (pass_hz + nyquist_hz), nyquist_hz]);
            stop_e.push(stop_hz);
            push_lobes_below(stop_hz, &mut stop_l);
        }
        BandEdgesSpec::Bandpass {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            pass.extend([
                pass_low_hz,
                0.5 * (pass_low_hz + pass_high_hz),
                pass_high_hz,
            ]);
            stop_e.extend([stop_low_hz, stop_high_hz]);
            push_lobes_below(stop_low_hz, &mut stop_l);
            push_lobes_above(stop_high_hz, &mut stop_l);
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            pass.extend([0.0, pass_low_hz, pass_high_hz, nyquist_hz]);
            stop_e.extend([stop_low_hz, stop_high_hz]);
            let mid = 0.5 * (stop_low_hz + stop_high_hz);
            stop_l.push(mid);
            for k in 1..=4 {
                let f1 = (stop_low_hz + 0.2 * (k as f64) * transition_hz).min(mid);
                let f2 = (stop_high_hz - 0.2 * (k as f64) * transition_hz).max(mid);
                stop_l.extend([f1, f2]);
            }
        }
    }

    (
        pass,
        StopCheckPoints {
            edges: stop_e,
            lobes: stop_l,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn bessel_i0_matches_reference_values() {
        assert_abs_diff_eq!(bessel_i0(0.0), 1.0, epsilon = 1e-15);
        assert_abs_diff_eq!(bessel_i0(1.0), 1.266_065_877_752_008, epsilon = 1e-14);
        assert_abs_diff_eq!(bessel_i0(5.0), 27.239_871_823_604_44, epsilon = 1e-12);
    }

    #[test]
    fn windows_are_symmetric_and_validate_inputs() {
        let windows = [
            FirWindow::Rectangular,
            FirWindow::Hann,
            FirWindow::Hamming,
            FirWindow::Blackman,
            FirWindow::BlackmanHarris,
            FirWindow::Kaiser { beta: 6.5 },
        ];
        for win in windows {
            assert_eq!(win.coefficients(1).unwrap(), vec![1.0]);
            assert_eq!(win.coefficients(0), Err(FilterError::InvalidOrder(0)));
            let c = win.coefficients(33).unwrap();
            assert_eq!(c.len(), 33);
            for i in 0..16 {
                assert_abs_diff_eq!(c[i], c[32 - i], epsilon = 1e-14);
            }
        }
        assert!(FirWindow::Kaiser { beta: -1.0 }.coefficients(11).is_err());
        assert!(FirWindow::Kaiser { beta: 80.0 }.coefficients(11).is_err());
    }

    #[test]
    fn design_lp_hp_bp_bs_meet_gain_and_constant_delay() {
        let fs = 48_000.0;
        let win = FirWindow::Blackman;

        // HP/BS verlangen ungerade Tap-Zahl.
        assert!(FirFilter::highpass(64, 2_000.0, fs, win).is_err());
        assert!(FirFilter::bandstop(64, 2_000.0, 6_000.0, fs, win).is_err());

        let lp = FirFilter::lowpass(81, 2_000.0, fs, win).unwrap();
        assert!(lp.is_linear_phase());
        assert_abs_diff_eq!(lp.magnitude_db_at(0.0, fs).unwrap(), 0.0, epsilon = 1e-12);
        assert!(lp.magnitude_db_at(6_000.0, fs).unwrap() < -55.0);
        assert_abs_diff_eq!(lp.group_delay_samples(0.2), 40.0, epsilon = 1e-12);

        let hp = FirFilter::highpass(81, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(
            hp.magnitude_db_at(24_000.0, fs).unwrap(),
            0.0,
            epsilon = 1e-12
        );
        assert!(hp.magnitude_db_at(1_000.0, fs).unwrap() < -55.0);

        let bp = FirFilter::bandpass(121, 2_000.0, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(
            bp.magnitude_db_at(4_000.0, fs).unwrap(),
            0.0,
            epsilon = 1e-12
        );
        assert!(bp.magnitude_db_at(200.0, fs).unwrap() < -55.0);
        assert!(bp.magnitude_db_at(14_000.0, fs).unwrap() < -55.0);

        let bs = FirFilter::bandstop(121, 2_000.0, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(bs.magnitude_db_at(0.0, fs).unwrap(), 0.0, epsilon = 1e-12);
        assert!(bs.magnitude_db_at(4_000.0, fs).unwrap() < -55.0);
    }

    #[test]
    fn mask_design_meets_all_four_band_specs() {
        let fs = 48_000.0;
        let specs = [
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_500.0,
                    stop_hz: 3_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 60.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 1_500.0,
                    pass_hz: 3_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 60.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 1_000.0,
                    pass_low_hz: 2_500.0,
                    pass_high_hz: 6_000.0,
                    stop_high_hz: 8_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 55.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 1_000.0,
                    stop_low_hz: 2_500.0,
                    stop_high_hz: 6_000.0,
                    pass_high_hz: 8_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 55.0,
                sample_rate_hz: Some(fs),
            },
        ];

        for spec in &specs {
            let (est, fir) = FirFilter::design_from_mask(spec).unwrap();
            assert_eq!(est.num_taps % 2, 1);
            assert!(fir.is_linear_phase());
            match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
                    let p_db = fir.magnitude_db_at(pass_hz, fs).unwrap();
                    assert!((-spec.gpass_db..=spec.gpass_db).contains(&p_db));
                    assert!(fir.magnitude_db_at(stop_hz, fs).unwrap() <= -spec.gstop_db);
                }
                BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
                    assert!(fir.magnitude_db_at(stop_hz, fs).unwrap() <= -spec.gstop_db);
                    let p_db = fir.magnitude_db_at(pass_hz, fs).unwrap();
                    assert!((-spec.gpass_db..=spec.gpass_db).contains(&p_db));
                }
                BandEdgesSpec::Bandpass {
                    stop_low_hz,
                    pass_low_hz,
                    pass_high_hz,
                    stop_high_hz,
                } => {
                    assert!(fir.magnitude_db_at(stop_low_hz, fs).unwrap() <= -spec.gstop_db);
                    let pl_db = fir.magnitude_db_at(pass_low_hz, fs).unwrap();
                    let ph_db = fir.magnitude_db_at(pass_high_hz, fs).unwrap();
                    assert!((-spec.gpass_db..=spec.gpass_db).contains(&pl_db));
                    assert!((-spec.gpass_db..=spec.gpass_db).contains(&ph_db));
                    assert!(fir.magnitude_db_at(stop_high_hz, fs).unwrap() <= -spec.gstop_db);
                }
                BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    stop_low_hz,
                    stop_high_hz,
                    pass_high_hz,
                } => {
                    let pl_db = fir.magnitude_db_at(pass_low_hz, fs).unwrap();
                    let ph_db = fir.magnitude_db_at(pass_high_hz, fs).unwrap();
                    assert!((-spec.gpass_db..=spec.gpass_db).contains(&pl_db));
                    assert!((-spec.gpass_db..=spec.gpass_db).contains(&ph_db));
                    assert!(fir.magnitude_db_at(stop_low_hz, fs).unwrap() <= -spec.gstop_db);
                    assert!(fir.magnitude_db_at(stop_high_hz, fs).unwrap() <= -spec.gstop_db);
                }
            }
        }
    }

    #[test]
    fn streaming_and_zero_phase_behave_as_expected() {
        let fs = 48_000.0;
        let fir = FirFilter::lowpass(65, 2_500.0, fs, FirWindow::Kaiser { beta: 6.5 }).unwrap();
        let signal: Vec<f64> = (0..300)
            .map(|n| {
                let t = (n as f64) / fs;
                (TAU * 400.0 * t).sin() + 0.4 * (TAU * 12_000.0 * t).sin()
            })
            .collect();

        // Streaming matches causal filtering sample-for-sample.
        let causal = fir.filter_causal(&signal);
        let mut s = fir.streaming();
        let mut chunk = signal.clone();
        s.process_chunk_in_place(&mut chunk);
        for (&a, &b) in causal.iter().zip(&chunk) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-14);
        }

        // Steady-state DC invariance.
        let mut dc_stream = fir.streaming();
        dc_stream.set_steady_state(3.25);
        assert_abs_diff_eq!(dc_stream.process_sample(3.25), 3.25, epsilon = 1e-12);

        // Zero-phase filter preserves passband sine amplitude and phase (not squared!).
        let clean: Vec<f64> = (0..320)
            .map(|n| (TAU * 300.0 * (n as f64) / fs).sin())
            .collect();
        let zp = fir.filter_zero_phase(&clean).unwrap();
        for i in 80..240 {
            assert_abs_diff_eq!(zp[i], clean[i], epsilon = 1e-3);
        }

        // Short signal rejected cleanly.
        assert!(fir.filter_zero_phase(&[0.0; 10]).is_err());
    }
}
