//! Linearphasige digitale FIR-Filter (*Finite Impulse Response*):
//! * Windowed-Sinc-Synthese für `LP`, `HP`, `BP` und `BS`
//! * Klassische Fensterfunktionen (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, `Kaiser`)
//! * Automatische Ordnungs- und β-Abschätzung über [`kaiserord`] sowie Maskenentwurf (`design_from_mask`)
//! * Kausales Echtzeit-Streaming ([`StreamingFir`] mit Ringpuffer)
//! * Nullphasige Offline-Filterung ([`FirFilter::filter_zero_phase`]) ohne Betragsquadrierung `|H|²`

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::digital::fir_opt::{
    dolph_chebyshev_window, flattop_window, gaussian_window, tukey_window, validate_dolph_atten,
    validate_gaussian_std, validate_tukey_alpha,
};
use crate::error::{FilterError, FilterResult};
use crate::math::fft::{Radix2FftPlan, fft_in_place};
use crate::order::{BandEdgesSpec, FilterMaskSpec};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::transform::FilterBand;
use crate::zpk::{digital_freq_to_omega, mag_to_db};

/// Numerisch sinnvolle Obergrenze für automatisch bestimmte FIR-Tap-Zahlen.
pub(crate) const MAX_FIR_TAPS: usize = 65_537;

/// Maximale Anzahl an Nachverfeinerungs-Iterationen für `FirFilter::design_from_mask`.
const MAX_MASK_REFINE_ITERS: usize = 48;

/// Relative Toleranz zur Erkennung exakter Symmetrie (Linearphase Typ I–IV).
const SYMMETRY_REL_TOL: f64 = 1e-12;

/// Ab dieser Tap-Zahl nutzt Offline-Faltung automatisch den Overlap-Save-FFT-Falter.
const FFT_CONV_MIN_TAPS: usize = 128;

/// Symmetrieklasse der Impulsantwort eines [`FirFilter`] (bestimmt Linearphase Typ I–IV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FirSymmetry {
    /// Gerade Symmetrie `h[n] == h[M - n]` (Typ I bei ungerader, Typ II bei gerader Tap-Zahl).
    Symmetric,
    /// Ungerade Symmetrie `h[n] == -h[M - n]` (Typ III bei ungerader, Typ IV bei gerader Tap-Zahl).
    Antisymmetric,
    /// Allgemeine Impulsantwort ohne exakte Symmetrie (z. B. Minimalphasen-FIR).
    General,
}

/// Klassifiziert die Symmetrie einer FIR-Impulsantwort in `O(M)`.
pub(crate) fn classify_symmetry(taps: &[f64]) -> FirSymmetry {
    let n = taps.len();
    let max_abs = taps.iter().copied().fold(0.0_f64, |acc, h| acc.max(h.abs()));
    if n <= 1 || max_abs == 0.0 {
        return FirSymmetry::Symmetric;
    }
    let tol = SYMMETRY_REL_TOL * max_abs;
    let is_sym = (0..=(n / 2)).all(|i| (taps[i] - taps[n - 1 - i]).abs() <= tol);
    if is_sym {
        return FirSymmetry::Symmetric;
    }
    let is_anti = (0..=(n / 2)).all(|i| (taps[i] + taps[n - 1 - i]).abs() <= tol);
    if is_anti {
        FirSymmetry::Antisymmetric
    } else {
        FirSymmetry::General
    }
}

/// Fensterfunktionen für die Windowed-Sinc-FIR-Synthese.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
    /// Tukey-Fenster (abgeflachtes Kosinusfenster, `0.0 <= alpha <= 1.0`).
    Tukey {
        /// Anteil der kosinusförmigen Flanken an der Fensterlänge (`0` = Rechteck, `1` = Hann).
        alpha: f64,
    },
    /// 5-Term-Flat-Top-Fenster für amplitudenpräzise Spektralmessungen.
    FlatTop,
    /// Gauß-Fenster mit Standardabweichung `std` in Samples (`std > 0.0`).
    Gaussian {
        /// Standardabweichung σ in Samples.
        std: f64,
    },
    /// Dolph-Chebyshev-Fenster mit gleichmäßigen Nebenkeulen bei `-atten_db`.
    DolphChebyshev {
        /// Gewünschte Nebenkeulendämpfung in dB (`0.0 < atten_db <= 300.0`).
        atten_db: f64,
    },
}

impl FirWindow {
    /// Berechnet die `num_taps` symmetrischen Fensterkoeffizienten.
    pub fn coefficients(self, num_taps: usize) -> FilterResult<Vec<f64>> {
        if num_taps == 0 {
            return Err(FilterError::InvalidOrder(0));
        }
        match self {
            Self::Kaiser { beta } => validate_beta(beta)?,
            Self::Tukey { alpha } => validate_tukey_alpha(alpha)?,
            Self::Gaussian { std } => validate_gaussian_std(std)?,
            Self::DolphChebyshev { atten_db } => validate_dolph_atten(atten_db)?,
            Self::Rectangular
            | Self::Hann
            | Self::Hamming
            | Self::Blackman
            | Self::BlackmanHarris
            | Self::FlatTop => {}
        }
        if num_taps == 1 {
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
                let denom = bessel_i0(beta);
                for n in 0..num_taps {
                    let r = 2.0 * (n as f64) / m - 1.0;
                    let arg = beta * (1.0 - r * r).max(0.0).sqrt();
                    out.push(bessel_i0(arg) / denom);
                }
            }
            Self::Tukey { alpha } => return Ok(tukey_window(num_taps, alpha)),
            Self::FlatTop => return Ok(flattop_window(num_taps)),
            Self::Gaussian { std } => return Ok(gaussian_window(num_taps, std)),
            Self::DolphChebyshev { atten_db } => {
                return Ok(dolph_chebyshev_window(num_taps, atten_db));
            }
        }
        Ok(out)
    }
}

/// Ergebnis der empirischen Kaiser-Ordnungsabschätzung ([`kaiserord`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct FirFilterSerde {
    taps: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<FirFilter> for FirFilterSerde {
    fn from(v: FirFilter) -> Self {
        Self { taps: v.taps }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<FirFilterSerde> for FirFilter {
    type Error = FilterError;

    fn try_from(v: FirFilterSerde) -> FilterResult<Self> {
        Self::from_taps(v.taps)
    }
}

/// Digitales FIR-Filter (*Finite Impulse Response*) mit direkter Koeffizienten-Darstellung
/// und gecachter [`FirSymmetry`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "FirFilterSerde", into = "FirFilterSerde"))]
pub struct FirFilter {
    taps: Vec<f64>,
    symmetry: FirSymmetry,
}

impl FirFilter {
    /// Erzeugt ein FIR-Filter aus validierten Impulsantwort-Koeffizienten `taps`.
    pub fn from_taps(taps: Vec<f64>) -> FilterResult<Self> {
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        for &h in &taps {
            if !h.is_finite() {
                return Err(FilterError::InvalidCoefficients {
                    context: "FirFilter::from_taps",
                });
            }
        }
        let symmetry = classify_symmetry(&taps);
        Ok(Self { taps, symmetry })
    }

    /// Erzeugt ein FIR-Filter mit bereits bekannter Symmetrieklasse (interne Designer).
    pub(crate) fn from_taps_with_symmetry(
        taps: Vec<f64>,
        symmetry: FirSymmetry,
    ) -> FilterResult<Self> {
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        for &h in &taps {
            if !h.is_finite() {
                return Err(FilterError::InvalidCoefficients {
                    context: "FirFilter::from_taps_with_symmetry",
                });
            }
        }
        Ok(Self { taps, symmetry })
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
                    return Err(FilterError::EvenTapsNotSupported {
                        band: "FIR-Hochpass",
                        num_taps,
                    });
                }
            }
            FilterBand::Bandpass { low_hz, high_hz } => {
                validate_digital_band(low_hz, high_hz, nyquist)?;
            }
            FilterBand::Bandstop { low_hz, high_hz } => {
                validate_digital_band(low_hz, high_hz, nyquist)?;
                if num_taps.is_multiple_of(2) {
                    return Err(FilterError::EvenTapsNotSupported {
                        band: "FIR-Bandsperre",
                        num_taps,
                    });
                }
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
        };

        if !norm.is_finite() || norm.abs() <= 1e-15 {
            return Err(FilterError::InvalidCoefficients {
                context: "FirFilter::design (Durchlassverstärkung nahe Null)",
            });
        }
        for h in &mut taps {
            *h /= norm;
        }

        Ok(Self {
            taps,
            symmetry: FirSymmetry::Symmetric,
        })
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
        let fs = spec.sample_rate_hz.ok_or(FilterError::MissingSampleRate)?;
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

        // Dichte Typ-I-Nachprüfung und Feinjustierung der Bandkanten sowie des Sperr-
        // und Durchlassbereichs (insb. bei Überlagerung beider Übergangsflanken in BP/BS).
        let mut converged = false;
        for _ in 0..MAX_MASK_REFINE_ITERS {
            let checks = mask_check_points(spec.edges, transition_hz, nyquist, est.num_taps);
            let eval_db = |f_hz: f64| type1_mag_db_omega(&filter.taps, PI * f_hz / nyquist);

            let pass_edges_ok = checks
                .pass_edges
                .iter()
                .all(|&fp| (-spec.gpass_db..=spec.gpass_db).contains(&eval_db(fp)));
            let mut pass_interior_ok = true;
            let mut pass_overshoot_ok = true;
            for &fp in &checks.pass_interior {
                let db = eval_db(fp);
                if db > spec.gpass_db {
                    pass_overshoot_ok = false;
                    pass_interior_ok = false;
                } else if db < -spec.gpass_db {
                    pass_interior_ok = false;
                }
            }
            let stop_edges_ok = checks
                .stop_edges
                .iter()
                .all(|&f_stop| eval_db(f_stop) <= -spec.gstop_db);
            let stop_interior_ok = checks
                .stop_interior
                .iter()
                .all(|&f_stop| eval_db(f_stop) <= -spec.gstop_db);

            if pass_edges_ok && pass_interior_ok && stop_edges_ok && stop_interior_ok {
                converged = true;
                break;
            }

            if !stop_interior_ok || !pass_overshoot_ok {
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
                let next_taps = est.num_taps + 2 * (est.num_taps / 128).max(1);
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

        if !converged {
            return Err(FilterError::ConvergenceFailure {
                context: "FirFilter::design_from_mask",
                iterations: MAX_MASK_REFINE_ITERS,
            });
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

    /// Gibt die gecachte Symmetrieklasse der Impulsantwort zurück (`O(1)`).
    #[inline]
    pub fn symmetry(&self) -> FirSymmetry {
        self.symmetry
    }

    /// Prüft in `O(1)`, ob die Koeffizienten symmetrisch oder antisymmetrisch sind (Linearphase Typ I–IV).
    #[inline]
    pub fn is_linear_phase(&self) -> bool {
        self.symmetry != FirSymmetry::General
    }

    /// Konstante Gruppenlaufzeit in Samples für linearphasige FIR-Filter (`O(1)`).
    #[inline]
    pub fn linear_phase_delay_samples(&self) -> Option<f64> {
        self.is_linear_phase().then_some(0.5 * (self.order() as f64))
    }

    /// Komplexer Frequenzgang `H(e^{jω})` bei normierter Kreisfrequenz `omega` (`rad/sample`).
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        eval_taps_with_symmetry(&self.taps, self.symmetry, omega)
    }

    /// Komplexer Frequenzgang bei Frequenz `freq_hz` und Abtastrate `sample_rate_hz`.
    pub fn freq_response_hz(
        &self,
        freq_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Complex64> {
        Ok(self.freq_response(digital_freq_to_omega(freq_hz, sample_rate_hz)?))
    }

    /// Batch-Auswertung $H(e^{j\omega})$ für normierte Kreisfrequenzen ($\text{rad/Sample}$).
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Batch-Auswertung $H(e^{j 2\pi f / f_s})$ für Frequenzen in $\text{Hz}$.
    pub fn freqz_hz(&self, freqs_hz: &[f64], sample_rate_hz: f64) -> FilterResult<Vec<Complex64>> {
        freqs_hz
            .iter()
            .map(|&f| self.freq_response_hz(f, sample_rate_hz))
            .collect()
    }

    /// Schnelle FFT-Batch-Auswertung $H(e^{j\omega_k})$ in `O(K log K)` auf `num_points`
    /// gleichabständigen Frequenzen im Halbkreis `[0, π)`.
    pub fn freqz_fft(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<Complex64>)> {
        if num_points == 0 {
            return Err(FilterError::InvalidGridSize { count: 0, min: 1 });
        }
        let fft_len = 2 * num_points;
        let mut buf = vec![Complex64::new(0.0, 0.0); fft_len];
        for (n, &h) in self.taps.iter().enumerate() {
            buf[n % fft_len].re += h;
        }
        fft_in_place(&mut buf, false);
        let omegas: Vec<f64> = (0..num_points)
            .map(|k| PI * (k as f64) / (num_points as f64))
            .collect();
        buf.truncate(num_points);
        Ok((omegas, buf))
    }

    /// Schnelle FFT-Batch-Auswertung in `Hz` auf `num_points` gleichabständigen Punkten in `[0, fs/2)`.
    pub fn freqz_fft_hz(
        &self,
        num_points: usize,
        sample_rate_hz: f64,
    ) -> FilterResult<(Vec<f64>, Vec<Complex64>)> {
        validate_sample_rate(sample_rate_hz)?;
        let (_, resp) = self.freqz_fft(num_points)?;
        let nyquist = 0.5 * sample_rate_hz;
        let freqs: Vec<f64> = (0..num_points)
            .map(|k| nyquist * (k as f64) / (num_points as f64))
            .collect();
        Ok((freqs, resp))
    }

    /// Diskrete Impulsantwort $h[0..num\_samples]$ (entspricht den Taps, mit Nullen aufgefüllt).
    pub fn impulse_response(&self, num_samples: usize) -> Vec<f64> {
        let mut out = vec![0.0_f64; num_samples];
        let copy_len = num_samples.min(self.taps.len());
        out[..copy_len].copy_from_slice(&self.taps[..copy_len]);
        out
    }

    /// Diskrete Sprungantwort $s[0..num\_samples]$ (kumulative Summe der Taps).
    pub fn step_response(&self, num_samples: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(num_samples);
        let mut acc = 0.0_f64;
        for n in 0..num_samples {
            if n < self.taps.len() {
                acc += self.taps[n];
            }
            out.push(acc);
        }
        out
    }

    /// Linearer Betrag `|H(f)|`.
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Pegel `20·log10(|H(f)|)` in dB.
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Phase in Radiant.
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phase in Grad.
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.phase_rad_hz(freq_hz, sample_rate_hz)?.to_degrees())
    }

    /// Linearer Betrag `|H(f)|` (veraltet, bitte [`Self::magnitude_hz`] nutzen).
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn magnitude_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_hz(freq_hz, sample_rate_hz)
    }

    /// Pegel `20·log10(|H(f)|)` in dB (veraltet, bitte [`Self::magnitude_db_hz`] nutzen).
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn magnitude_db_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_db_hz(freq_hz, sample_rate_hz)
    }

    /// Phase in Radiant (veraltet, bitte [`Self::phase_rad_hz`] nutzen).
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn phase_rad_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_rad_hz(freq_hz, sample_rate_hz)
    }

    /// Phase in Grad (veraltet, bitte [`Self::phase_deg_hz`] nutzen).
    #[deprecated(since = "0.4.0", note = "Bitte die konsistenten `*_hz`-Methoden verwenden")]
    pub fn phase_deg_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_deg_hz(freq_hz, sample_rate_hz)
    }

    /// Gruppenlaufzeit in Samples bei normierter Kreisfrequenz `omega` (`rad/sample`).
    ///
    /// Für symmetrische FIR-Filter exakt konstant `(num_taps - 1) / 2`.
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        if let Some(delay) = self.linear_phase_delay_samples() {
            return delay;
        }
        let (s_step, c_step) = omega.sin_cos();
        let step = Complex64::new(c_step, -s_step);
        let mut e = Complex64::new(1.0, 0.0);
        let mut h = Complex64::new(0.0, 0.0);
        let mut nh = Complex64::new(0.0, 0.0);
        for (n, &tap) in self.taps.iter().enumerate() {
            if (n & 63) == 0 && n > 0 {
                let (sn, cn) = (omega * (n as f64)).sin_cos();
                e = Complex64::new(cn, -sn);
            }
            let term = e * tap;
            h += term;
            nh += term * (n as f64);
            e *= step;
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

    /// Kausale Offline-Faltung eines Signals in den vorallokierten Ausgabepuffer `out`
    /// (komplett allokationsfrei, mit Null-Anfangszustand).
    pub fn filter_causal_into(&self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        let n = input.len();
        let m = self.taps.len();
        let taps = &self.taps;
        let prefix = m.min(n);

        for (i, dst) in out.iter_mut().enumerate().take(prefix) {
            let mut acc = 0.0_f64;
            for (k, &h) in taps.iter().enumerate().take(i + 1) {
                acc += h * input[i - k];
            }
            *dst = acc;
        }

        if n >= m {
            let pairs = m / 2;
            let has_center = !m.is_multiple_of(2);
            let center_tap = if has_center { taps[pairs] } else { 0.0 };
            for i in m..n {
                let win = &input[(i + 1 - m)..=i];
                out[i] = match self.symmetry {
                    FirSymmetry::Symmetric => {
                        let mut acc = if has_center {
                            center_tap * win[pairs]
                        } else {
                            0.0
                        };
                        for k in 0..pairs {
                            acc += taps[k] * (win[k] + win[m - 1 - k]);
                        }
                        acc
                    }
                    FirSymmetry::Antisymmetric => {
                        let mut acc = 0.0;
                        for k in 0..pairs {
                            acc += taps[k] * (win[m - 1 - k] - win[k]);
                        }
                        acc
                    }
                    FirSymmetry::General => {
                        let mut acc = 0.0;
                        for (k, &h) in taps.iter().enumerate() {
                            acc += h * win[m - 1 - k];
                        }
                        acc
                    }
                };
            }
        }
        Ok(())
    }

    /// Kausale Offline-Faltung eines Signals (mit Null-Anfangszustand).
    ///
    /// Für lange Filter (`num_taps >= 128`) und ausreichend lange Signale (`len >= 4 * num_taps`)
    /// wird automatisch der Overlap-Save-FFT-Falter [`FirConvolver`] verwendet.
    pub fn filter_causal(&self, input: &[f64]) -> Vec<f64> {
        if self.taps.len() >= FFT_CONV_MIN_TAPS && input.len() >= 4 * self.taps.len() {
            return self.convolver().convolve_causal(input);
        }
        let mut out = vec![0.0; input.len()];
        let _ = self.filter_causal_into(input, &mut out);
        out
    }

    /// Nullphasige Offline-Filterung eines symmetrischen Typ-I-FIR-Filters in `out`
    /// unter Wiederverwendung von `scratch` (allokationsfrei nach Warmup).
    pub fn filter_zero_phase_with_scratch(
        &self,
        input: &[f64],
        out: &mut [f64],
        scratch: &mut FirZeroPhaseScratch,
    ) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        if self.taps.len().is_multiple_of(2) || self.symmetry != FirSymmetry::Symmetric {
            return Err(FilterError::UnstableFilter {
                context: "FirFilter::filter_zero_phase erfordert symmetrisches FIR mit ungerader Tap-Zahl",
            });
        }
        let delay = (self.taps.len() - 1) / 2;
        let min_len = delay + 1;
        let n = input.len();
        if n < min_len {
            return Err(FilterError::SignalTooShort { len: n, min_len });
        }

        fill_odd_padded(&mut scratch.padded, input, delay);
        let padded = &scratch.padded;
        let taps = &self.taps;
        let t_len = taps.len();
        let center_tap = taps[delay];

        for (i, dst) in out.iter_mut().enumerate().take(n) {
            let win = &padded[i..(i + t_len)];
            let mut acc = center_tap * win[delay];
            for k in 0..delay {
                acc += taps[k] * (win[k] + win[t_len - 1 - k]);
            }
            *dst = acc;
        }
        Ok(())
    }

    /// Nullphasige Offline-Filterung eines symmetrischen Typ-I-FIR-Filters in `out`.
    pub fn filter_zero_phase_into(&self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        let mut scratch = FirZeroPhaseScratch::with_capacity(input.len(), self.taps.len());
        self.filter_zero_phase_with_scratch(input, out, &mut scratch)
    }

    /// Nullphasige Offline-Filterung eines symmetrischen Typ-I-FIR-Filters (ungerade Tap-Zahl).
    ///
    /// Durch Odd-Extension-Edge-Padding um `delay = (num_taps - 1) / 2` Samples auf beiden
    /// Seiten und exakte Laufzeitkompensation entsteht **null Phasenversatz ohne Betragsquadrierung**
    /// (im Gegensatz zu `SosFilter::filtfilt`, das `|H|` quadriert).
    pub fn filter_zero_phase(&self, input: &[f64]) -> FilterResult<Vec<f64>> {
        if self.taps.len().is_multiple_of(2) || self.symmetry != FirSymmetry::Symmetric {
            return Err(FilterError::UnstableFilter {
                context: "FirFilter::filter_zero_phase erfordert symmetrisches FIR mit ungerader Tap-Zahl",
            });
        }
        let delay = (self.taps.len() - 1) / 2;
        let min_len = delay + 1;
        let n = input.len();
        if n < min_len {
            return Err(FilterError::SignalTooShort { len: n, min_len });
        }

        let total = n + 2 * delay;
        if self.taps.len() >= FFT_CONV_MIN_TAPS && total >= 4 * self.taps.len() {
            let mut padded = Vec::with_capacity(total);
            fill_odd_padded(&mut padded, input, delay);
            let conv = self.convolver().convolve_causal(&padded);
            return Ok(conv[(2 * delay)..(2 * delay + n)].to_vec());
        }

        let mut out = vec![0.0; n];
        self.filter_zero_phase_into(input, &mut out)?;
        Ok(out)
    }

    /// Erzeugt einen zustandsbehafteten Overlap-Save-FFT-Falter für dieses Filter.
    pub fn convolver(&self) -> FirConvolver {
        FirConvolver::new(self)
    }

    /// Erzeugt ein kausales Echtzeit-[`StreamingFir`] (klont die Koeffizienten).
    pub fn streaming(&self) -> StreamingFir {
        self.clone().into_streaming()
    }

    /// Wandelt dieses Filter ohne zusätzliche Kopie der Koeffizienten in ein [`StreamingFir`] um.
    pub fn into_streaming(self) -> StreamingFir {
        let len = self.taps.len();
        let pairs = len / 2;
        let has_center = !len.is_multiple_of(2);
        let center_tap = if has_center { self.taps[pairs] } else { 0.0 };
        let half_taps = self.taps[..pairs].to_vec();
        let mut taps_rev = self.taps;
        taps_rev.reverse();

        StreamingFir {
            taps_rev,
            half_taps,
            center_tap,
            has_center,
            symmetry: self.symmetry,
            len,
            buf: vec![0.0; 2 * len],
            pos: 0,
        }
    }
}

/// Wiederverwendbarer Arbeitspuffer für allokationsfreies [`FirFilter::filter_zero_phase_with_scratch`].
#[derive(Debug, Clone, Default)]
pub struct FirZeroPhaseScratch {
    padded: Vec<f64>,
}

impl FirZeroPhaseScratch {
    /// Erzeugt einen leeren Arbeitspuffer.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Erzeugt einen Arbeitspuffer für Signale bis `signal_len` und Filter bis `num_taps`.
    pub fn with_capacity(signal_len: usize, num_taps: usize) -> Self {
        let delay = num_taps / 2;
        Self {
            padded: Vec::with_capacity(signal_len.saturating_add(2 * delay)),
        }
    }

    /// Aktuell reservierte Pufferkapazität in Samples.
    #[inline]
    pub fn padded_capacity(&self) -> usize {
        self.padded.capacity()
    }
}

fn fill_odd_padded(padded: &mut Vec<f64>, input: &[f64], delay: usize) {
    let n = input.len();
    let total = n + 2 * delay;
    padded.clear();
    if padded.capacity() < total {
        padded.reserve(total - padded.capacity());
    }
    let x0 = input[0];
    for k in (1..=delay).rev() {
        padded.push(2.0 * x0 - input[k]);
    }
    padded.extend_from_slice(input);
    let x_last = input[n - 1];
    for k in 1..=delay {
        padded.push(2.0 * x_last - input[n - 1 - k]);
    }
}

/// Branchloser Echtzeit-FIR-Prozessor mit doppelt gespiegeltem Ringpuffer
/// und Symmetriefaltung für SIMD-Auto-Vektorisierung.
#[derive(Debug, Clone)]
pub struct StreamingFir {
    taps_rev: Vec<f64>,
    half_taps: Vec<f64>,
    center_tap: f64,
    has_center: bool,
    symmetry: FirSymmetry,
    len: usize,
    buf: Vec<f64>,
    pos: usize,
}

impl StreamingFir {
    /// Setzt den internen Ringpuffer auf Null zurück.
    #[inline]
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    /// Initialisiert den Ringpuffer auf den stationären Gleichanteil `x0`.
    #[inline]
    pub fn set_steady_state(&mut self, x0: f64) {
        self.buf.fill(x0);
        self.pos = 0;
    }

    /// Verarbeitet ein einzelnes Sample (branchlose Innenschleife + Symmetriefaltung).
    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let m = self.len;
        let p = self.pos;
        self.buf[p] = x;
        self.buf[p + m] = x;
        let window = &self.buf[(p + 1)..(p + 1 + m)];
        let acc = eval_fir_window(
            window,
            self.symmetry,
            &self.taps_rev,
            &self.half_taps,
            self.center_tap,
            self.has_center,
        );
        self.pos = if p + 1 == m { 0 } else { p + 1 };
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

    /// Initialisiert den internen `f64`-Ringpuffer auf den stationären `f32`-Gleichanteil `x0`.
    #[inline]
    pub fn set_steady_state_f32(&mut self, x0: f32) {
        self.set_steady_state(f64::from(x0));
    }

    /// Verarbeitet ein einzelnes `f32`-Sample mit interner `f64`-Arithmetik.
    #[inline]
    pub fn process_sample_f32(&mut self, x: f32) -> f32 {
        self.process_sample(f64::from(x)) as f32
    }

    /// Verarbeitet einen `f32`-Sample-Block *in-place* (interne `f64`-Zustände, allokationsfrei).
    #[inline]
    pub fn process_chunk_f32(&mut self, samples: &mut [f32]) {
        for s in samples {
            *s = self.process_sample_f32(*s);
        }
    }

    /// Verarbeitet einen `f32`-Sample-Block *in-place* (Alias zu [`Self::process_chunk_f32`]).
    #[inline]
    pub fn process_chunk_in_place_f32(&mut self, samples: &mut [f32]) {
        self.process_chunk_f32(samples);
    }

    /// Verarbeitet `input` (`f32`) allokationsfrei in `out` (`f32`) mit internen `f64`-Zuständen.
    pub fn process_into_f32(&mut self, input: &[f32], out: &mut [f32]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (dst, &src) in out.iter_mut().zip(input) {
            *dst = self.process_sample_f32(src);
        }
        Ok(())
    }
}

#[inline]
fn eval_fir_window(
    window: &[f64],
    symmetry: FirSymmetry,
    taps_rev: &[f64],
    half_taps: &[f64],
    center_tap: f64,
    has_center: bool,
) -> f64 {
    let m = window.len();
    match symmetry {
        FirSymmetry::Symmetric => {
            let mut acc = if has_center {
                center_tap * window[half_taps.len()]
            } else {
                0.0
            };
            for (k, &h) in half_taps.iter().enumerate() {
                acc += h * (window[k] + window[m - 1 - k]);
            }
            acc
        }
        FirSymmetry::Antisymmetric => {
            let mut acc = 0.0;
            for (k, &h) in half_taps.iter().enumerate() {
                acc += h * (window[m - 1 - k] - window[k]);
            }
            acc
        }
        FirSymmetry::General => {
            let mut a0 = 0.0;
            let mut a1 = 0.0;
            let mut a2 = 0.0;
            let mut a3 = 0.0;
            let (t_chunks, t_rem) = taps_rev.as_chunks::<4>();
            let (w_chunks, w_rem) = window.as_chunks::<4>();
            for (tc, wc) in t_chunks.iter().zip(w_chunks.iter()) {
                a0 += tc[0] * wc[0];
                a1 += tc[1] * wc[1];
                a2 += tc[2] * wc[2];
                a3 += tc[3] * wc[3];
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            for (&h, &s) in t_rem.iter().zip(w_rem.iter()) {
                acc += h * s;
            }
            acc
        }
    }
}

/// Schneller zustandsbehafteter Overlap-Save-FFT-Falter für lange FIR-Filter.
///
/// Nach Konstruktion arbeitet [`Self::process_into`] vollständig allokationsfrei und
/// unterstützt beliebige Chunk-Größen.
#[derive(Debug, Clone)]
pub struct FirConvolver {
    plan: Radix2FftPlan,
    h_spec: Vec<Complex64>,
    work: Vec<Complex64>,
    history: Vec<f64>,
    num_taps: usize,
    block_step: usize,
}

impl FirConvolver {
    /// Erzeugt einen Overlap-Save-Falter mit automatisch gewählter FFT-Größe.
    pub fn new(filter: &FirFilter) -> Self {
        let fft_size = (4 * filter.num_taps()).max(256).next_power_of_two();
        // fft_size ist garantiert Zweierpotenz >= max(num_taps, 256).
        Self::build(filter, fft_size)
    }

    /// Erzeugt einen Overlap-Save-Falter mit expliziter Zweierpotenz-FFT-Größe `>= max(num_taps, 2)`.
    pub fn with_fft_size(filter: &FirFilter, fft_size: usize) -> FilterResult<Self> {
        let min_fft = filter.num_taps().max(2).next_power_of_two();
        if !fft_size.is_power_of_two() || fft_size < filter.num_taps().max(2) {
            return Err(FilterError::InvalidGridSize {
                count: fft_size,
                min: min_fft,
            });
        }
        Ok(Self::build(filter, fft_size))
    }

    fn build(filter: &FirFilter, fft_size: usize) -> Self {
        let plan = Radix2FftPlan::new(fft_size).unwrap_or_else(|_| unreachable!());
        let mut h_spec = vec![Complex64::new(0.0, 0.0); fft_size];
        for (dst, &h) in h_spec.iter_mut().zip(filter.taps()) {
            dst.re = h;
        }
        plan.fft_in_place(&mut h_spec);
        let overlap = filter.num_taps().saturating_sub(1);
        let block_step = fft_size - overlap;
        Self {
            plan,
            h_spec,
            work: vec![Complex64::new(0.0, 0.0); fft_size],
            history: vec![0.0; overlap],
            num_taps: filter.num_taps(),
            block_step,
        }
    }

    /// Verwendete FFT-Blockgröße.
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.plan.len()
    }

    /// Maximale Nutzdatenlänge pro FFT-Block (`fft_size - (num_taps - 1)`).
    #[inline]
    pub fn block_step(&self) -> usize {
        self.block_step
    }

    /// Tap-Zahl des gefalteten Filters.
    #[inline]
    pub fn num_taps(&self) -> usize {
        self.num_taps
    }

    /// Setzt den Overlap-Zustand auf Null zurück.
    #[inline]
    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }

    /// Faltet `input` zustandsbehaftet und allokationsfrei nach `out` (beliebige Chunk-Größen).
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        let overlap = self.history.len();
        let fft_size = self.plan.len();
        let mut offset = 0usize;

        while offset < input.len() {
            let chunk_len = (input.len() - offset).min(self.block_step);
            let chunk = &input[offset..offset + chunk_len];

            for (dst, &h) in self.work[..overlap].iter_mut().zip(self.history.iter()) {
                *dst = Complex64::new(h, 0.0);
            }
            for (dst, &x) in self.work[overlap..overlap + chunk_len]
                .iter_mut()
                .zip(chunk.iter())
            {
                *dst = Complex64::new(x, 0.0);
            }
            for dst in &mut self.work[(overlap + chunk_len)..fft_size] {
                *dst = Complex64::new(0.0, 0.0);
            }

            self.plan.fft_in_place(&mut self.work);
            for (w, &hs) in self.work.iter_mut().zip(self.h_spec.iter()) {
                *w *= hs;
            }
            self.plan.ifft_in_place(&mut self.work);

            for (dst, src) in out[offset..offset + chunk_len]
                .iter_mut()
                .zip(&self.work[overlap..overlap + chunk_len])
            {
                *dst = src.re;
            }

            if overlap > 0 {
                if chunk_len >= overlap {
                    self.history.copy_from_slice(&chunk[(chunk_len - overlap)..]);
                } else {
                    self.history.copy_within(chunk_len..overlap, 0);
                    self.history[(overlap - chunk_len)..].copy_from_slice(chunk);
                }
            }
            offset += chunk_len;
        }
        Ok(())
    }

    /// Setzt den Zustand zurück und faltet `input` kausal nach `out`.
    pub fn convolve_causal_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        self.reset();
        self.process_into(input, out)
    }

    /// Setzt den Zustand zurück und liefert die kausale Faltung von `input` als neuen `Vec<f64>`.
    pub fn convolve_causal(&mut self, input: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; input.len()];
        let _ = self.convolve_causal_into(input, &mut out);
        out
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
    eval_taps_with_symmetry(taps, classify_symmetry(taps), omega)
}

/// Schnelle Frequenzgang-Auswertung: 1× `sin_cos` + Phasenrekursion für allgemeine Filter,
/// Tschebyschow-Rekurrenz mit Symmetriefaltung für Linearphasen-Filter (Typ I–IV).
fn eval_taps_with_symmetry(taps: &[f64], symmetry: FirSymmetry, omega: f64) -> Complex64 {
    let n = taps.len();
    if n <= 4 || symmetry == FirSymmetry::General {
        let (s_step, c_step) = omega.sin_cos();
        let step = Complex64::new(c_step, -s_step);
        let mut e = Complex64::new(1.0, 0.0);
        let mut acc = Complex64::new(0.0, 0.0);
        for (k, &h) in taps.iter().enumerate() {
            if (k & 63) == 0 && k > 0 {
                let (sk, ck) = (omega * (k as f64)).sin_cos();
                e = Complex64::new(ck, -sk);
            }
            acc += e * h;
            e *= step;
        }
        return acc;
    }

    let tau = 0.5 * ((n - 1) as f64);
    let (sp, cp) = (omega * tau).sin_cos();
    let phase = Complex64::new(cp, -sp);

    if !n.is_multiple_of(2) {
        let m = (n - 1) / 2;
        let c1 = omega.cos();
        let two_c1 = 2.0 * c1;
        match symmetry {
            FirSymmetry::Symmetric => {
                let mut amp = taps[m];
                let mut c_prev = 1.0;
                let mut c_curr = c1;
                for k in 1..=m {
                    amp += (taps[m - k] + taps[m + k]) * c_curr;
                    let c_next = two_c1 * c_curr - c_prev;
                    c_prev = c_curr;
                    c_curr = c_next;
                }
                phase * amp
            }
            FirSymmetry::Antisymmetric => {
                let s1 = omega.sin();
                let mut amp = 0.0;
                let mut v_prev = 0.0;
                let mut v_curr = s1;
                for k in 1..=m {
                    amp += (taps[m - k] - taps[m + k]) * v_curr;
                    let v_next = two_c1 * v_curr - v_prev;
                    v_prev = v_curr;
                    v_curr = v_next;
                }
                phase * Complex64::new(0.0, amp)
            }
            FirSymmetry::General => unreachable!(),
        }
    } else {
        let m = n / 2;
        let (s_half, c_half) = (0.5 * omega).sin_cos();
        let two_c1 = 4.0 * c_half * c_half - 2.0;
        match symmetry {
            FirSymmetry::Symmetric => {
                let mut amp = 0.0;
                let mut u_prev = c_half;
                let mut u_curr = (two_c1 - 1.0) * c_half;
                for k in 1..=m {
                    let u = if k == 1 { u_prev } else { u_curr };
                    amp += (taps[m - k] + taps[m - 1 + k]) * u;
                    if k >= 2 {
                        let u_next = two_c1 * u_curr - u_prev;
                        u_prev = u_curr;
                        u_curr = u_next;
                    }
                }
                phase * amp
            }
            FirSymmetry::Antisymmetric => {
                let mut amp = 0.0;
                let mut v_prev = s_half;
                let mut v_curr = (two_c1 + 1.0) * s_half;
                for k in 1..=m {
                    let v = if k == 1 { v_prev } else { v_curr };
                    amp += (taps[m - k] - taps[m - 1 + k]) * v;
                    if k >= 2 {
                        let v_next = two_c1 * v_curr - v_prev;
                        v_prev = v_curr;
                        v_curr = v_next;
                    }
                }
                phase * Complex64::new(0.0, amp)
            }
            FirSymmetry::General => unreachable!(),
        }
    }
}

pub(crate) fn validate_sample_rate(sample_rate_hz: f64) -> FilterResult<()> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    Ok(())
}

fn validate_beta(beta: f64) -> FilterResult<()> {
    if !beta.is_finite() || !(0.0..=50.0).contains(&beta) {
        return Err(FilterError::InvalidParameter {
            name: "beta",
            value: beta,
            reason: "erfordert 0.0 <= beta <= 50.0",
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

pub(crate) fn validate_digital_band(
    low_hz: f64,
    high_hz: f64,
    nyquist_hz: f64,
) -> FilterResult<()> {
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

/// Betragsgang in dB eines symmetrischen Typ-I-FIR-Filters (ungerade Tap-Zahl) über
/// die Tschebyschow-Kosinusrekurrenz `cos(kω) = 2 cos(ω) cos((k−1)ω) − cos((k−2)ω)`.
pub(crate) fn type1_mag_db_omega(taps: &[f64], omega: f64) -> f64 {
    debug_assert!(taps.len() % 2 == 1);
    let m = (taps.len() - 1) / 2;
    let mut acc = taps[m];
    if m >= 1 {
        let c1 = omega.cos();
        let two_c1 = 2.0 * c1;
        let mut c_prev = 1.0;
        let mut c_curr = c1;
        for k in 1..=m {
            acc += 2.0 * taps[m - k] * c_curr;
            let c_next = two_c1 * c_curr - c_prev;
            c_prev = c_curr;
            c_curr = c_next;
        }
    }
    mag_to_db(acc.abs())
}

pub(crate) struct MaskCheckPoints {
    pub(crate) pass_edges: Vec<f64>,
    pub(crate) pass_interior: Vec<f64>,
    pub(crate) stop_edges: Vec<f64>,
    pub(crate) stop_interior: Vec<f64>,
}

fn push_interval(out: &mut Vec<f64>, start: f64, end: f64, n_pts: usize) {
    if n_pts == 0 || end < start {
        return;
    }
    if n_pts == 1 || (end - start).abs() <= 0.0 {
        out.push(start);
        return;
    }
    let denom = (n_pts - 1) as f64;
    for i in 0..n_pts {
        out.push(start + (end - start) * (i as f64) / denom);
    }
}

pub(crate) fn mask_check_points(
    edges: BandEdgesSpec,
    transition_hz: f64,
    nyquist_hz: f64,
    num_taps: usize,
) -> MaskCheckPoints {
    let base_pts = (2 * num_taps).clamp(128, 2048);
    let cluster_pts = 32usize;
    let cluster_w = 2.0 * transition_hz;

    let mut pass_edges = Vec::new();
    let mut pass_interior = Vec::new();
    let mut stop_edges = Vec::new();
    let mut stop_interior = Vec::new();

    match edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            pass_edges.extend([0.0, pass_hz]);
            push_interval(&mut pass_interior, 0.0, pass_hz, base_pts);
            push_interval(
                &mut pass_interior,
                (pass_hz - cluster_w).max(0.0),
                pass_hz,
                cluster_pts,
            );
            stop_edges.push(stop_hz);
            push_interval(&mut stop_interior, stop_hz, nyquist_hz, base_pts);
            push_interval(
                &mut stop_interior,
                stop_hz,
                (stop_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            pass_edges.extend([pass_hz, nyquist_hz]);
            push_interval(&mut pass_interior, pass_hz, nyquist_hz, base_pts);
            push_interval(
                &mut pass_interior,
                pass_hz,
                (pass_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
            stop_edges.push(stop_hz);
            push_interval(&mut stop_interior, 0.0, stop_hz, base_pts);
            push_interval(
                &mut stop_interior,
                (stop_hz - cluster_w).max(0.0),
                stop_hz,
                cluster_pts,
            );
        }
        BandEdgesSpec::Bandpass {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            pass_edges.extend([pass_low_hz, pass_high_hz]);
            push_interval(&mut pass_interior, pass_low_hz, pass_high_hz, base_pts);
            push_interval(
                &mut pass_interior,
                pass_low_hz,
                (pass_low_hz + cluster_w).min(pass_high_hz),
                cluster_pts,
            );
            push_interval(
                &mut pass_interior,
                (pass_high_hz - cluster_w).max(pass_low_hz),
                pass_high_hz,
                cluster_pts,
            );
            stop_edges.extend([stop_low_hz, stop_high_hz]);
            push_interval(&mut stop_interior, 0.0, stop_low_hz, base_pts);
            push_interval(
                &mut stop_interior,
                (stop_low_hz - cluster_w).max(0.0),
                stop_low_hz,
                cluster_pts,
            );
            push_interval(&mut stop_interior, stop_high_hz, nyquist_hz, base_pts);
            push_interval(
                &mut stop_interior,
                stop_high_hz,
                (stop_high_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            pass_edges.extend([0.0, pass_low_hz, pass_high_hz, nyquist_hz]);
            push_interval(&mut pass_interior, 0.0, pass_low_hz, base_pts);
            push_interval(
                &mut pass_interior,
                (pass_low_hz - cluster_w).max(0.0),
                pass_low_hz,
                cluster_pts,
            );
            push_interval(&mut pass_interior, pass_high_hz, nyquist_hz, base_pts);
            push_interval(
                &mut pass_interior,
                pass_high_hz,
                (pass_high_hz + cluster_w).min(nyquist_hz),
                cluster_pts,
            );
            stop_edges.extend([stop_low_hz, stop_high_hz]);
            push_interval(&mut stop_interior, stop_low_hz, stop_high_hz, base_pts);
            push_interval(
                &mut stop_interior,
                stop_low_hz,
                (stop_low_hz + cluster_w).min(stop_high_hz),
                cluster_pts,
            );
            push_interval(
                &mut stop_interior,
                (stop_high_hz - cluster_w).max(stop_low_hz),
                stop_high_hz,
                cluster_pts,
            );
        }
    }

    MaskCheckPoints {
        pass_edges,
        pass_interior,
        stop_edges,
        stop_interior,
    }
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
        assert_abs_diff_eq!(lp.magnitude_db_hz(0.0, fs).unwrap(), 0.0, epsilon = 1e-12);
        assert!(lp.magnitude_db_hz(6_000.0, fs).unwrap() < -55.0);
        assert_abs_diff_eq!(lp.group_delay_samples(0.2), 40.0, epsilon = 1e-12);

        let hp = FirFilter::highpass(81, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(
            hp.magnitude_db_hz(24_000.0, fs).unwrap(),
            0.0,
            epsilon = 1e-12
        );
        assert!(hp.magnitude_db_hz(1_000.0, fs).unwrap() < -55.0);

        let bp = FirFilter::bandpass(121, 2_000.0, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(
            bp.magnitude_db_hz(4_000.0, fs).unwrap(),
            0.0,
            epsilon = 1e-12
        );
        assert!(bp.magnitude_db_hz(200.0, fs).unwrap() < -55.0);
        assert!(bp.magnitude_db_hz(14_000.0, fs).unwrap() < -55.0);

        let bs = FirFilter::bandstop(121, 2_000.0, 6_000.0, fs, win).unwrap();
        assert_abs_diff_eq!(bs.magnitude_db_hz(0.0, fs).unwrap(), 0.0, epsilon = 1e-12);
        assert!(bs.magnitude_db_hz(4_000.0, fs).unwrap() < -55.0);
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
            let assert_band = |start: f64, end: f64, is_pass: bool| {
                for i in 0..500 {
                    let f = start + (end - start) * (i as f64) / 499.0;
                    let db = fir.magnitude_db_hz(f, fs).unwrap();
                    if is_pass {
                        assert!(
                            (-spec.gpass_db..=spec.gpass_db).contains(&db),
                            "Durchlassverletzung bei {f:.1} Hz: {db:.3} dB"
                        );
                    } else {
                        assert!(
                            db <= -spec.gstop_db,
                            "Sperrverletzung bei {f:.1} Hz: {db:.3} dB > -{:.3} dB",
                            spec.gstop_db
                        );
                    }
                }
            };
            let nyq = 0.5 * fs;
            match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
                    assert_band(0.0, pass_hz, true);
                    assert_band(stop_hz, nyq, false);
                }
                BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
                    assert_band(0.0, stop_hz, false);
                    assert_band(pass_hz, nyq, true);
                }
                BandEdgesSpec::Bandpass {
                    stop_low_hz,
                    pass_low_hz,
                    pass_high_hz,
                    stop_high_hz,
                } => {
                    assert_band(0.0, stop_low_hz, false);
                    assert_band(pass_low_hz, pass_high_hz, true);
                    assert_band(stop_high_hz, nyq, false);
                }
                BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    stop_low_hz,
                    stop_high_hz,
                    pass_high_hz,
                } => {
                    assert_band(0.0, pass_low_hz, true);
                    assert_band(stop_low_hz, stop_high_hz, false);
                    assert_band(pass_high_hz, nyq, true);
                }
            }
        }
    }

    #[test]
    fn type1_chebyshev_eval_matches_complex_eval_and_errors_are_typed() {
        let fs = 48_000.0;
        let fir = FirFilter::lowpass(65, 2_500.0, fs, FirWindow::Kaiser { beta: 6.5 }).unwrap();
        for i in 0..=40 {
            let f = 24_000.0 * (i as f64) / 40.0;
            let omega = PI * f / 24_000.0;
            let db_fast = type1_mag_db_omega(fir.taps(), omega);
            let db_ref = fir.magnitude_db_hz(f, fs).unwrap();
            if db_ref.is_finite() && db_ref > -200.0 {
                assert_abs_diff_eq!(db_fast, db_ref, epsilon = 1e-8);
            }
        }
        assert!(matches!(
            FirFilter::from_taps(vec![f64::NAN]),
            Err(FilterError::InvalidCoefficients { .. })
        ));
        assert!(matches!(
            FirFilter::highpass(64, 2_000.0, fs, FirWindow::Hann),
            Err(FilterError::EvenTapsNotSupported { num_taps: 64, .. })
        ));
        assert!(matches!(
            FirWindow::Kaiser { beta: -1.0 }.coefficients(11),
            Err(FilterError::InvalidParameter { name: "beta", .. })
        ));
        let missing_fs = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 2_000.0,
            },
            gpass_db: 0.5,
            gstop_db: 40.0,
            sample_rate_hz: None,
        };
        assert_eq!(
            FirFilter::design_from_mask(&missing_fs),
            Err(FilterError::MissingSampleRate)
        );
        let even_fir = FirFilter::lowpass(64, 2_000.0, fs, FirWindow::Hann).unwrap();
        assert!(matches!(
            even_fir.filter_zero_phase(&[0.0; 100]),
            Err(FilterError::UnstableFilter { .. })
        ));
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

        // Batch-freqz, Impuls- und Sprungantwort.
        let omegas = [0.0, 0.2, 1.0, PI];
        let batch = fir.freqz(&omegas);
        for (w, h) in omegas.iter().zip(batch) {
            assert!((h - fir.freq_response(*w)).norm() < 1e-15);
        }
        let imp = fir.impulse_response(80);
        let step = fir.step_response(80);
        assert_eq!(imp[..65], *fir.taps());
        assert_abs_diff_eq!(step[79], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn fast_eval_freqz_fft_streaming_and_overlap_save_match_reference() {
        let fs = 48_000.0;
        let sym_odd = FirFilter::lowpass(257, 3_500.0, fs, FirWindow::BlackmanHarris).unwrap();
        let sym_even = FirFilter::lowpass(64, 3_500.0, fs, FirWindow::Hamming).unwrap();
        let anti_odd = FirFilter::from_taps(vec![-0.2, 0.5, 0.0, -0.5, 0.2]).unwrap();
        let anti_even = FirFilter::from_taps(vec![-0.3, 0.7, -0.7, 0.3]).unwrap();
        let general = FirFilter::from_taps(vec![0.5, -0.2, 0.15, 0.4, -0.1, 0.05]).unwrap();

        assert_eq!(sym_odd.symmetry(), FirSymmetry::Symmetric);
        assert_eq!(sym_even.symmetry(), FirSymmetry::Symmetric);
        assert_eq!(anti_odd.symmetry(), FirSymmetry::Antisymmetric);
        assert_eq!(anti_even.symmetry(), FirSymmetry::Antisymmetric);
        assert_eq!(general.symmetry(), FirSymmetry::General);
        assert!(anti_odd.is_linear_phase());
        assert!(!general.is_linear_phase());

        // Schnelle eval_taps_with_symmetry vs. direkte DFT-Definition.
        for f in [&sym_odd, &sym_even, &anti_odd, &anti_even, &general] {
            for k in 0..=25 {
                let w = PI * (k as f64) / 25.0;
                let mut ref_h = Complex64::new(0.0, 0.0);
                for (n, &h) in f.taps().iter().enumerate() {
                    ref_h += Complex64::from_polar(h, -w * (n as f64));
                }
                let fast_h = f.freq_response(w);
                assert!(
                    (fast_h - ref_h).norm() < 1e-12,
                    "freq_response Abweichung ({:?}, N={}): {:e}",
                    f.symmetry(),
                    f.num_taps(),
                    (fast_h - ref_h).norm()
                );
            }
        }

        // freqz_fft stimmt mit direktem freqz überein (auch bei num_points < num_taps).
        let (omegas, fft_spec) = sym_odd.freqz_fft(512).unwrap();
        let ref_spec = sym_odd.freqz(&omegas);
        for (a, b) in fft_spec.iter().zip(&ref_spec) {
            assert!((a - b).norm() < 1e-12);
        }
        assert!(sym_odd.freqz_fft(0).is_err());

        // Doppelt gespiegeltes StreamingFir + filter_causal_into auf allen Symmetrieklassen.
        let sig_short: Vec<f64> = (0..180)
            .map(|n| (0.17 * n as f64).sin() + 0.4 * (0.91 * n as f64).cos())
            .collect();
        for f in [&sym_odd, &sym_even, &anti_odd, &anti_even, &general] {
            let mut ref_out = vec![0.0; sig_short.len()];
            for i in 0..sig_short.len() {
                let mut acc = 0.0;
                for (k, &h) in f.taps().iter().enumerate() {
                    if k <= i {
                        acc += h * sig_short[i - k];
                    }
                }
                ref_out[i] = acc;
            }
            let mut stream_out = vec![0.0; sig_short.len()];
            f.streaming().process_into(&sig_short, &mut stream_out).unwrap();
            let mut causal_out = vec![0.0; sig_short.len()];
            f.filter_causal_into(&sig_short, &mut causal_out).unwrap();
            for i in 0..sig_short.len() {
                assert_abs_diff_eq!(stream_out[i], ref_out[i], epsilon = 1e-13);
                assert_abs_diff_eq!(causal_out[i], ref_out[i], epsilon = 1e-13);
            }
        }

        // Scratch-Wiederverwendung für filter_zero_phase_with_scratch (keine Neuallokation).
        let mut scratch = FirZeroPhaseScratch::with_capacity(sig_short.len(), sym_odd.num_taps());
        let cap_before = scratch.padded_capacity();
        let mut zp1 = vec![0.0; sig_short.len()];
        let mut zp2 = vec![0.0; sig_short.len()];
        let mut zp_big = sym_odd.filter_zero_phase(&sig_short).unwrap();
        let long_sig: Vec<f64> = (0..2_048)
            .map(|n| (0.07 * n as f64).sin() + 0.3 * (0.63 * n as f64).cos())
            .collect();
        let zp_long = sym_odd.filter_zero_phase(&long_sig).unwrap();
        let mut zp_long_direct = vec![0.0; long_sig.len()];
        sym_odd
            .filter_zero_phase_into(&long_sig, &mut zp_long_direct)
            .unwrap();
        for (a, b) in zp_long.iter().zip(&zp_long_direct) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
        // Anti-symmetrisch muss für filter_zero_phase abgewiesen werden.
        assert!(anti_odd.filter_zero_phase(&sig_short).is_err());

        sym_odd
            .filter_zero_phase_with_scratch(&sig_short, &mut zp1, &mut scratch)
            .unwrap();
        assert_eq!(scratch.padded_capacity(), cap_before);
        sym_odd
            .filter_zero_phase_with_scratch(&sig_short, &mut zp2, &mut scratch)
            .unwrap();
        assert_eq!(scratch.padded_capacity(), cap_before);
        zp_big.iter().zip(&zp1).for_each(|(a, b)| assert_abs_diff_eq!(a, b, epsilon = 1e-13));
        zp1.iter().zip(&zp2).for_each(|(a, b)| assert_abs_diff_eq!(a, b, epsilon = 1e-15));
        zp_big.clear();

        // Overlap-Save FirConvolver (M = 257 & M = 513 auf 32 768 Samples + unregelmäßige Chunks).
        let long32k: Vec<f64> = (0..32_768)
            .map(|n| (0.03 * n as f64).sin() + 0.5 * (0.41 * n as f64).cos())
            .collect();
        let f513 = FirFilter::lowpass(513, 2_000.0, fs, FirWindow::BlackmanHarris).unwrap();
        for f in [&sym_odd, &f513] {
            let mut ref_out = vec![0.0; long32k.len()];
            f.filter_causal_into(&long32k, &mut ref_out).unwrap();

            let mut conv = f.convolver();
            let batch_out = conv.convolve_causal(&long32k);
            for (a, b) in batch_out.iter().zip(&ref_out) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }

            // Streaming in unregelmäßigen Primzahl-Chunks.
            conv.reset();
            let mut chunked_out = vec![0.0; long32k.len()];
            let chunk_sizes = [1, 7, 31, 127, 509, 1021];
            let mut pos = 0usize;
            let mut step_idx = 0usize;
            while pos < long32k.len() {
                let len = chunk_sizes[step_idx % chunk_sizes.len()].min(long32k.len() - pos);
                conv.process_into(
                    &long32k[pos..pos + len],
                    &mut chunked_out[pos..pos + len],
                )
                .unwrap();
                pos += len;
                step_idx += 1;
            }
            for (a, b) in chunked_out.iter().zip(&ref_out) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }
        }
        assert!(FirConvolver::with_fft_size(&sym_odd, 128).is_err());
        assert!(FirConvolver::with_fft_size(&sym_odd, 300).is_err());
    }

    #[test]
    fn streaming_fir_f32_matches_f64_and_validates_lengths() {
        let fs = 96_000.0;
        let fir = FirFilter::lowpass(65, 2_000.0, fs, FirWindow::BlackmanHarris).unwrap();
        let mut s64 = fir.streaming();
        let mut s32 = fir.streaming();

        let input64: Vec<f64> = (0..512)
            .map(|n| (TAU * 500.0 * (n as f64) / fs).sin() * 0.7)
            .collect();
        let input32: Vec<f32> = input64.iter().map(|&v| v as f32).collect();
        let mut out64 = vec![0.0_f64; input64.len()];
        let mut out32 = vec![0.0_f32; input32.len()];

        s64.process_into(&input64, &mut out64).unwrap();
        s32.process_into_f32(&input32, &mut out32).unwrap();
        for (&a, &b) in out64.iter().zip(&out32) {
            assert!((f64::from(b) - a).abs() < 1e-5);
        }

        let mut dc32 = [2.25_f32; 16];
        s32.set_steady_state_f32(2.25);
        s32.process_chunk_in_place_f32(&mut dc32);
        for &v in &dc32 {
            assert_abs_diff_eq!(v, 2.25_f32, epsilon = 1e-5);
        }
        assert!(s32.process_into_f32(&[0.0; 4], &mut [0.0; 2]).is_err());
    }
}
