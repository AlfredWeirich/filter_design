//! Parametrisches digitales EQ-Fitting: $K$ kaskadierte Peaking-Biquads
//! (RBJ-Audio-EQ-Cookbook) mit den Parametern $[f_0, Q, G_{\text{dB}}]$ werden an einen
//! Ziel-Betragsgang angepasst.

use core::f64::consts::TAU;
use chifit::nalgebra::SVector;
use chifit::FitModel;
use num_complex::Complex64;

use crate::digital::Biquad;
use crate::error::{FilterError, FilterResult};
use crate::fit::run_weighted_lm;

/// Ein parametrischer Peaking-EQ-Abschnitt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqSection {
    /// Mittenfrequenz $f_0$ in $\text{Hz}$ ($0 < f_0 < f_s/2$).
    pub f0_hz: f64,
    /// Güte $Q > 0$.
    pub q: f64,
    /// Pegelanhebung bzw. -absenkung $G$ in $\text{dB}$.
    pub gain_db: f64,
}

impl EqSection {
    /// Erzeugt den zugehörigen Peaking-Biquad für die Abtastrate `sample_rate_hz`.
    pub fn to_biquad(&self, sample_rate_hz: f64) -> FilterResult<Biquad> {
        let (b, a) = peaking_coeffs(self.f0_hz, self.q, self.gain_db, sample_rate_hz);
        Biquad::new(b, a)
    }
}

/// RBJ-Peaking-Koeffizienten (normiert auf $a_0 = 1$).
fn peaking_coeffs(f0: f64, q: f64, gain_db: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = TAU * f0 / fs;
    let alpha = w0.sin() / (2.0 * q);
    let cw = w0.cos();
    let a0 = 1.0 + alpha / a_lin;
    (
        [
            (1.0 + alpha * a_lin) / a0,
            -2.0 * cw / a0,
            (1.0 - alpha * a_lin) / a0,
        ],
        [1.0, -2.0 * cw / a0, (1.0 - alpha / a_lin) / a0],
    )
}

fn section_mag_db(freq_hz: f64, f0: f64, q: f64, gain_db: f64, fs: f64) -> f64 {
    let (b, a) = peaking_coeffs(f0, q, gain_db, fs);
    let w = TAU * freq_hz / fs;
    let z1 = Complex64::from_polar(1.0, -w);
    let z2 = z1 * z1;
    let num = b[0] + b[1] * z1 + b[2] * z2;
    let den = a[0] + a[1] * z1 + a[2] * z2;
    20.0 * (num / den).norm().log10()
}

/// Modell: Summe der dB-Gänge von $N/3$ Sektionen, Parameter je Sektion $[\ln f_0, \ln Q, G_{\text{dB}}]$.
struct EqModel {
    fs: f64,
}

impl<const N: usize> FitModel<f64, N> for EqModel {
    fn eval(&self, x: &f64, p: &SVector<f64, N>) -> f64 {
        p.as_slice()
            .as_chunks::<3>().0.iter()
            .map(|s| section_mag_db(*x, s[0].exp(), s[1].exp(), s[2], self.fs))
            .sum()
    }
}

/// Konfiguration des EQ-Fits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqFitConfig {
    /// Abtastrate $f_s$ in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Angenommene Messunsicherheit des Zielgangs in $\text{dB}$.
    pub sigma_db: f64,
    /// Geduld des Levenberg-Marquardt-Solvers.
    pub patience: usize,
}

impl EqFitConfig {
    /// Standardkonfiguration (`sigma_db = 0.1`, `patience = 300`) für die Abtastrate `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Self {
        Self {
            sample_rate_hz,
            sigma_db: 0.1,
            patience: 300,
        }
    }
}

/// Ergebnis des parametrischen EQ-Fits.
#[derive(Debug, Clone, PartialEq)]
pub struct EqFitResult {
    /// Gefittete Sektionen.
    pub sections: Vec<EqSection>,
    /// Zugehörige digitale Biquads (kaskadierbar, z. B. in `SosFilter`-ähnlichen Ketten).
    pub biquads: Vec<Biquad>,
    /// Effektivwert des Restfehlers in $\text{dB}$.
    pub rms_error_db: f64,
    /// Reduziertes $\chi^2_\nu$ (falls berechenbar).
    pub reduced_chi_squared: Option<f64>,
    /// `true`, falls der Solver regulär konvergiert ist.
    pub converged: bool,
}

/// Fittet $K \le 5$ Peaking-Sektionen an den Zielbetragsgang `target_db` bei `freqs_hz`.
pub fn fit_parametric_eq(
    freqs_hz: &[f64],
    target_db: &[f64],
    initial: &[EqSection],
    config: EqFitConfig,
) -> FilterResult<EqFitResult> {
    let fs = config.sample_rate_hz;
    if !fs.is_finite() || fs <= 0.0 {
        return Err(FilterError::InvalidSampleRate(fs));
    }
    if freqs_hz.len() != target_db.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: freqs_hz.len(),
            actual: target_db.len(),
        });
    }
    if initial.is_empty() || initial.len() > 5 {
        return Err(FilterError::OptimizationFailed(format!(
            "Anzahl der EQ-Sektionen muss 1..=5 sein, erhalten: {}",
            initial.len()
        )));
    }
    if freqs_hz.len() <= 3 * initial.len() {
        return Err(FilterError::SignalTooShort {
            len: freqs_hz.len(),
            min_len: 3 * initial.len() + 1,
        });
    }
    if !config.sigma_db.is_finite() || config.sigma_db <= 0.0 {
        return Err(FilterError::InvalidComponentValue {
            name: "sigma_db",
            value: config.sigma_db,
        });
    }
    let nyq = 0.5 * fs;
    for s in initial {
        if !s.f0_hz.is_finite() || s.f0_hz <= 0.0 || s.f0_hz >= nyq {
            return Err(FilterError::InvalidCutoff {
                cutoff_hz: s.f0_hz,
                nyquist_hz: nyq,
            });
        }
        if !s.q.is_finite() || s.q <= 0.0 {
            return Err(FilterError::InvalidQualityFactor(s.q));
        }
    }

    let theta0: Vec<f64> = initial
        .iter()
        .flat_map(|s| [s.f0_hz.ln(), s.q.ln(), s.gain_db])
        .collect();
    let n = theta0.len();
    let sigma = vec![config.sigma_db; freqs_hz.len()];

    let out = dispatch_const_n!(
        n,
        run_weighted_lm,
        EqModel { fs },
        freqs_hz.to_vec(),
        target_db.to_vec(),
        sigma,
        &theta0,
        config.patience
    )?;

    let sections: Vec<EqSection> = out
        .params
        .as_chunks::<3>().0.iter()
        .map(|s| EqSection {
            f0_hz: s[0].exp(),
            q: s[1].exp(),
            gain_db: s[2],
        })
        .collect();
    if let Some(bad) = sections.iter().find(|s| s.f0_hz >= nyq) {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: bad.f0_hz,
            nyquist_hz: nyq,
        });
    }
    let biquads = sections
        .iter()
        .map(|s| s.to_biquad(fs))
        .collect::<FilterResult<Vec<_>>>()?;

    let sq_sum: f64 = freqs_hz
        .iter()
        .zip(target_db)
        .map(|(&f, &t)| {
            let m: f64 = sections
                .iter()
                .map(|s| section_mag_db(f, s.f0_hz, s.q, s.gain_db, fs))
                .sum();
            (m - t).powi(2)
        })
        .sum();

    Ok(EqFitResult {
        sections,
        biquads,
        rms_error_db: (sq_sum / freqs_hz.len() as f64).sqrt(),
        reduced_chi_squared: out.reduced_chi_squared,
        converged: out.converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peaking_biquad_matches_cookbook_gain_at_center() {
        let s = EqSection {
            f0_hz: 1_000.0,
            q: 2.0,
            gain_db: 6.0,
        };
        let bq = s.to_biquad(48_000.0).unwrap();
        let h = bq.freq_response(TAU * 1_000.0 / 48_000.0);
        assert!((20.0 * h.norm().log10() - 6.0).abs() < 1e-9);
        assert!(bq.is_stable());
        assert!((bq.dc_gain() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn eq_fit_recovers_two_section_target() {
        let fs = 48_000.0;
        let truth = [
            EqSection {
                f0_hz: 180.0,
                q: 1.4,
                gain_db: 5.0,
            },
            EqSection {
                f0_hz: 3_200.0,
                q: 2.5,
                gain_db: -7.0,
            },
        ];
        let freqs: Vec<f64> = (0..80)
            .map(|i| 20.0 * 1_000.0_f64.powf(i as f64 / 79.0))
            .collect();
        let target: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                truth
                    .iter()
                    .map(|s| section_mag_db(f, s.f0_hz, s.q, s.gain_db, fs))
                    .sum()
            })
            .collect();

        let initial = [
            EqSection {
                f0_hz: 150.0,
                q: 1.0,
                gain_db: 3.0,
            },
            EqSection {
                f0_hz: 2_800.0,
                q: 1.5,
                gain_db: -4.0,
            },
        ];
        let fit = fit_parametric_eq(&freqs, &target, &initial, EqFitConfig::new(fs)).unwrap();
        assert!(fit.rms_error_db < 0.01, "rms = {}", fit.rms_error_db);
        assert!((fit.sections[0].f0_hz - 180.0).abs() < 1.0);
        assert!((fit.sections[1].gain_db + 7.0).abs() < 0.05);
        assert_eq!(fit.biquads.len(), 2);
    }

    #[test]
    fn eq_fit_rejects_invalid_input() {
        let cfg = EqFitConfig::new(48_000.0);
        let sec = EqSection {
            f0_hz: 1_000.0,
            q: 1.0,
            gain_db: 1.0,
        };
        let f = [100.0, 200.0, 300.0, 400.0, 500.0];
        assert!(fit_parametric_eq(&f, &f[..4], &[sec], cfg).is_err());
        assert!(fit_parametric_eq(&f, &f, &[], cfg).is_err());
        let bad = EqSection {
            f0_hz: 30_000.0,
            ..sec
        };
        assert!(fit_parametric_eq(&f, &f, &[bad], cfg).is_err());
    }
}
