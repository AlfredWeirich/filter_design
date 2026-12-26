//! Identifikation von Lautsprecher-Treibern aus gemessenen komplexen Impedanzkurven
//! (gekoppelter Real-/Imaginärteil-Fit, gewichtet) sowie Tuning des RC-Zobel-Glieds.
//!
//! Modell: $Z(j\omega) = R_e + j\omega L_e + \left(\frac{1}{R_{\text{es}}} + j\omega C_{\text{mes}} + \frac{1}{j\omega L_{\text{ces}}}\right)^{-1}$.

use core::f64::consts::TAU;
use chifit::nalgebra::SVector;
use chifit::FitModel;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::fit::run_weighted_lm;
use crate::lc::{DriverResonance, SpeakerDriverLoad};

/// Messkanal einer komplexen Impedanz: Real- oder Imaginärteil bei Kreisfrequenz $\omega$ ($\text{rad/s}$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImpedanceChannel {
    /// $\operatorname{Re}\{Z(\omega)\}$ in $\Omega$.
    Real(f64),
    /// $\operatorname{Im}\{Z(\omega)\}$ in $\Omega$.
    Imag(f64),
}

/// Gemessene komplexe Impedanz bei einer Frequenz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpedanceMeasurement {
    /// Messfrequenz in $\text{Hz}$.
    pub freq_hz: f64,
    /// Komplexe Impedanz in $\Omega$.
    pub z: Complex64,
}

/// Konfiguration des Treiber-Impedanzfits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverFitConfig {
    /// Relative Messunsicherheit $\sigma = \text{rel\_sigma} \cdot |Z|$ (z. B. `0.015` = 1,5 %).
    pub rel_sigma: f64,
    /// Geduld des Levenberg-Marquardt-Solvers.
    pub patience: usize,
}

impl Default for DriverFitConfig {
    fn default() -> Self {
        Self {
            rel_sigma: 0.015,
            patience: 200,
        }
    }
}

/// Ergebnis des 5-Parameter-Treiberfits.
#[derive(Debug, Clone, PartialEq)]
pub struct DriverFitResult {
    /// Identifiziertes Treibermodell.
    pub driver: SpeakerDriverLoad,
    /// $1\sigma$-Standardfehler der Parameter `[R_e, L_e, R_es, L_ces, C_mes]` in SI-Einheiten.
    pub std_errors: [f64; 5],
    /// Relative $1\sigma$-Fehler (Standardabweichung der Log-Parameter).
    pub rel_std_errors: [f64; 5],
    /// Reduziertes $\chi^2_\nu$.
    pub reduced_chi_squared: f64,
    /// Freiheitsgrade.
    pub dof: usize,
    /// `true`, wenn der Solver regulär konvergiert ist.
    pub converged: bool,
    /// Anzahl der Modellauswertungen.
    pub evaluations: usize,
}

impl DriverFitResult {
    /// Parametervektor `[R_e, L_e, R_es, L_ces, C_mes]` in SI-Einheiten.
    pub fn params(&self) -> [f64; 5] {
        let res = self.driver.resonance.unwrap_or(DriverResonance {
            r_es_ohm: f64::NAN,
            l_ces_henry: f64::NAN,
            c_mes_farad: f64::NAN,
        });
        [
            self.driver.re_ohm,
            self.driver.le_henry,
            res.r_es_ohm,
            res.l_ces_henry,
            res.c_mes_farad,
        ]
    }

    /// Mechanische Resonanzfrequenz $f_s = 1 / (2\pi\sqrt{L_{\text{ces}} C_{\text{mes}}})$ in $\text{Hz}$.
    pub fn resonance_frequency_hz(&self) -> Option<f64> {
        self.driver
            .resonance
            .map(|r| 1.0 / (TAU * (r.l_ces_henry * r.c_mes_farad).sqrt()))
    }
}

fn driver_from_log_params(theta: &[f64]) -> SpeakerDriverLoad {
    SpeakerDriverLoad {
        re_ohm: theta[0].exp(),
        le_henry: theta[1].exp(),
        resonance: Some(DriverResonance {
            r_es_ohm: theta[2].exp(),
            l_ces_henry: theta[3].exp(),
            c_mes_farad: theta[4].exp(),
        }),
    }
}

/// 5-Parameter-Modell in Log-Parametern $\theta = \ln[R_e, L_e, R_{\text{es}}, L_{\text{ces}}, C_{\text{mes}}]$.
struct DriverModel;

impl FitModel<ImpedanceChannel, 5> for DriverModel {
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 5>) -> f64 {
        let driver = driver_from_log_params(p.as_slice());
        match *x {
            ImpedanceChannel::Real(w) => driver.impedance(w).re,
            ImpedanceChannel::Imag(w) => driver.impedance(w).im,
        }
    }
}

fn validate_measurements(meas: &[ImpedanceMeasurement], min_len: usize) -> FilterResult<()> {
    if meas.len() < min_len {
        return Err(FilterError::SignalTooShort {
            len: meas.len(),
            min_len,
        });
    }
    for m in meas {
        if !m.freq_hz.is_finite() || m.freq_hz <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(m.freq_hz));
        }
        if !m.z.re.is_finite() || !m.z.im.is_finite() {
            return Err(FilterError::InvalidComponentValue {
                name: "z_meas",
                value: m.z.norm(),
            });
        }
    }
    Ok(())
}

/// Schätzt aus einer Impedanzmessung robuste Startwerte für [`fit_driver_impedance`].
///
/// * $R_e$: Minimum von $\operatorname{Re}\{Z\}$,
/// * $f_s$ und $R_{\text{es}}$: Maximum von $\operatorname{Re}\{Z\}$,
/// * $L_e$: Imaginärteil am höchsten Messpunkt,
/// * $Q_{ms}$: Halbwertsbreite der Resonanzüberhöhung.
pub fn guess_driver_from_measurement(
    meas: &[ImpedanceMeasurement],
) -> FilterResult<SpeakerDriverLoad> {
    validate_measurements(meas, 8)?;

    let re = meas
        .iter()
        .map(|m| m.z.re)
        .fold(f64::INFINITY, f64::min)
        .max(1e-3);
    let peak = meas
        .iter()
        .max_by(|a, b| a.z.re.total_cmp(&b.z.re))
        .ok_or(FilterError::SignalTooShort { len: 0, min_len: 8 })?;
    let hf = meas
        .iter()
        .max_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz))
        .ok_or(FilterError::SignalTooShort { len: 0, min_len: 8 })?;

    let fs = peak.freq_hz;
    let le = (hf.z.im / (TAU * hf.freq_hz)).max(1e-6);
    let res = (peak.z.re - re).max(0.2 * re);

    // Halbwertsbreite von |Z - R_e - jωL_e| um die Resonanz.
    let mut curve: Vec<(f64, f64)> = meas
        .iter()
        .map(|m| {
            let zres = m.z - Complex64::new(re, TAU * m.freq_hz * le);
            (m.freq_hz, zres.norm())
        })
        .collect();
    curve.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = res / core::f64::consts::SQRT_2;
    let peak_idx = curve
        .iter()
        .position(|(f, _)| *f >= fs)
        .unwrap_or(curve.len() - 1);

    let mut f_lo = None;
    for i in (1..=peak_idx).rev() {
        let (f1, z1) = curve[i - 1];
        let (f2, z2) = curve[i];
        if z1 <= half && z2 > half {
            f_lo = Some(f1 + (f2 - f1) * (half - z1) / (z2 - z1));
            break;
        }
    }
    let mut f_hi = None;
    for i in peak_idx..curve.len().saturating_sub(1) {
        let (f1, z1) = curve[i];
        let (f2, z2) = curve[i + 1];
        if z1 > half && z2 <= half {
            f_hi = Some(f1 + (f2 - f1) * (z1 - half) / (z1 - z2));
            break;
        }
    }
    let qms = match (f_lo, f_hi) {
        (Some(a), Some(b)) if b > a => (fs / (b - a)).clamp(0.3, 50.0),
        _ => 3.0,
    };
    let qes = qms * re / res;

    let resonance = DriverResonance::from_thiele_small(re, fs, qms, qes)?;
    SpeakerDriverLoad::new(re, le, Some(resonance))
}

/// Identifiziert $[R_e, L_e, R_{\text{es}}, L_{\text{ces}}, C_{\text{mes}}]$ aus einer gemessenen
/// Impedanzkurve (gekoppelter Real-/Imaginärteil-WLS-Fit mit $1\sigma$-Statistik).
///
/// `initial` liefert die Startwerte (siehe [`guess_driver_from_measurement`]) und muss eine
/// mechanische Resonanz enthalten.
pub fn fit_driver_impedance(
    meas: &[ImpedanceMeasurement],
    initial: &SpeakerDriverLoad,
    config: DriverFitConfig,
) -> FilterResult<DriverFitResult> {
    validate_measurements(meas, 4)?;
    if !config.rel_sigma.is_finite() || config.rel_sigma <= 0.0 {
        return Err(FilterError::InvalidComponentValue {
            name: "rel_sigma",
            value: config.rel_sigma,
        });
    }
    let res = initial.resonance.ok_or_else(|| {
        FilterError::OptimizationFailed("Startwert benötigt eine mechanische Resonanz".into())
    })?;
    let le0 = initial.le_henry.max(1e-9);
    let theta0 = [
        initial.re_ohm.ln(),
        le0.ln(),
        res.r_es_ohm.ln(),
        res.l_ces_henry.ln(),
        res.c_mes_farad.ln(),
    ];

    let mut x = Vec::with_capacity(2 * meas.len());
    let mut y = Vec::with_capacity(2 * meas.len());
    let mut sigma = Vec::with_capacity(2 * meas.len());
    for m in meas {
        let w = TAU * m.freq_hz;
        let s = (config.rel_sigma * m.z.norm()).max(1e-12);
        x.push(ImpedanceChannel::Real(w));
        y.push(m.z.re);
        sigma.push(s);
        x.push(ImpedanceChannel::Imag(w));
        y.push(m.z.im);
        sigma.push(s);
    }

    let out = run_weighted_lm::<_, _, 5>(DriverModel, x, y, sigma, &theta0, config.patience)?;
    let (Some(std_theta), Some(chi2)) = (out.std_errors.as_ref(), out.reduced_chi_squared) else {
        return Err(FilterError::OptimizationFailed(
            "Fit-Statistik nicht berechenbar (singuläre Normalmatrix)".into(),
        ));
    };

    let driver = driver_from_log_params(&out.params);
    let values = [
        driver.re_ohm,
        driver.le_henry,
        driver.resonance.map_or(0.0, |r| r.r_es_ohm),
        driver.resonance.map_or(0.0, |r| r.l_ces_henry),
        driver.resonance.map_or(0.0, |r| r.c_mes_farad),
    ];
    let mut std_errors = [0.0; 5];
    let mut rel_std_errors = [0.0; 5];
    for k in 0..5 {
        rel_std_errors[k] = std_theta[k];
        std_errors[k] = values[k] * std_theta[k];
    }

    Ok(DriverFitResult {
        driver,
        std_errors,
        rel_std_errors,
        reduced_chi_squared: chi2,
        dof: out.dof,
        converged: out.converged,
        evaluations: out.evaluations,
    })
}

/// Ergebnis des Zobel-Tunings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZobelFitResult {
    /// Optimaler Zobel-Widerstand $R_z$ in $\Omega$.
    pub r_ohm: f64,
    /// Optimale Zobel-Kapazität $C_z$ in $\text{F}$.
    pub c_farad: f64,
    /// Maximale relative Abweichung $\max |Z - R_{\text{target}}| / R_{\text{target}}$ im Band ohne Zobel-Glied.
    pub max_rel_dev_before: f64,
    /// Maximale relative Abweichung im Band mit optimiertem Zobel-Glied.
    pub max_rel_dev_after: f64,
}

struct ZobelModel {
    driver: SpeakerDriverLoad,
}

impl FitModel<ImpedanceChannel, 2> for ZobelModel {
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 2>) -> f64 {
        let (rz, cz) = (p[0].exp(), p[1].exp());
        let w = match *x {
            ImpedanceChannel::Real(w) | ImpedanceChannel::Imag(w) => w,
        };
        let z = zobel_parallel(&self.driver, rz, cz, w);
        match *x {
            ImpedanceChannel::Real(_) => z.re,
            ImpedanceChannel::Imag(_) => z.im,
        }
    }
}

fn zobel_parallel(driver: &SpeakerDriverLoad, rz: f64, cz: f64, w: f64) -> Complex64 {
    let zd = driver.impedance(w);
    let zz = Complex64::new(rz, -1.0 / (w * cz));
    (zd * zz) / (zd + zz)
}

/// Optimiert das RC-Zobel-Glied $[R_z, C_z]$ parallel zum Treiber auf maximale Impedanzflachheit
/// ($Z \to R_{\text{target}} + j0$) im Band `[f_lo_hz, f_hi_hz]`.
///
/// `r_target_ohm = None` verwendet $R_e$. Die Startwerte liefert die klassische Formel
/// [`SpeakerDriverLoad::recommended_zobel`] (bzw. $R_e$ und $0{,}5\,\mu\text{F}$ bei $L_e = 0$).
pub fn tune_zobel(
    driver: &SpeakerDriverLoad,
    f_lo_hz: f64,
    f_hi_hz: f64,
    num_points: usize,
    r_target_ohm: Option<f64>,
) -> FilterResult<ZobelFitResult> {
    if !f_lo_hz.is_finite() || !f_hi_hz.is_finite() || f_lo_hz <= 0.0 || f_lo_hz >= f_hi_hz {
        return Err(FilterError::InvalidBandEdges {
            low_hz: f_lo_hz,
            high_hz: f_hi_hz,
        });
    }
    if num_points < 4 {
        return Err(FilterError::SignalTooShort {
            len: num_points,
            min_len: 4,
        });
    }
    let r_target = r_target_ohm.unwrap_or(driver.re_ohm);
    if !r_target.is_finite() || r_target <= 0.0 {
        return Err(FilterError::InvalidComponentValue {
            name: "r_target_ohm",
            value: r_target,
        });
    }

    let (rz0, cz0) = driver
        .recommended_zobel()
        .unwrap_or((driver.re_ohm, 0.5e-6));
    let omegas: Vec<f64> = (0..num_points)
        .map(|i| {
            let t = i as f64 / (num_points - 1) as f64;
            TAU * f_lo_hz * (f_hi_hz / f_lo_hz).powf(t)
        })
        .collect();

    let mut x = Vec::with_capacity(2 * num_points);
    let mut y = Vec::with_capacity(2 * num_points);
    let mut sigma = Vec::with_capacity(2 * num_points);
    for &w in &omegas {
        x.push(ImpedanceChannel::Real(w));
        y.push(r_target);
        sigma.push(0.02 * r_target);
        x.push(ImpedanceChannel::Imag(w));
        y.push(0.0);
        sigma.push(0.02 * r_target);
    }

    let out = run_weighted_lm::<_, _, 2>(
        ZobelModel { driver: *driver },
        x,
        y,
        sigma,
        &[rz0.ln(), cz0.ln()],
        200,
    )?;
    let (rz, cz) = (out.params[0].exp(), out.params[1].exp());

    let dev = |z_of: &dyn Fn(f64) -> Complex64| {
        omegas
            .iter()
            .map(|&w| (z_of(w) - Complex64::new(r_target, 0.0)).norm() / r_target)
            .fold(0.0_f64, f64::max)
    };
    Ok(ZobelFitResult {
        r_ohm: rz,
        c_farad: cz,
        max_rel_dev_before: dev(&|w| driver.impedance(w)),
        max_rel_dev_after: dev(&|w| zobel_parallel(driver, rz, cz, w)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministischer Gauß-Zufall (LCG + Box-Muller) für reproduzierbare Tests.
    struct Lcg(u64);
    impl Lcg {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
        }
    }

    fn true_driver() -> SpeakerDriverLoad {
        let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38).unwrap();
        SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res)).unwrap()
    }

    fn noisy_measurements(seed: u64) -> Vec<ImpedanceMeasurement> {
        let driver = true_driver();
        let mut rng = Lcg(seed);
        (0..90)
            .map(|i| {
                let f = 10.0 * 2_000.0_f64.powf(i as f64 / 89.0); // 10 Hz .. 20 kHz
                let z = driver.impedance(TAU * f);
                let s = 0.015 * z.norm();
                ImpedanceMeasurement {
                    freq_hz: f,
                    z: Complex64::new(z.re + rng.normal() * s, z.im + rng.normal() * s),
                }
            })
            .collect()
    }

    #[test]
    fn driver_fit_recovers_parameters_within_sigma_and_chi2_near_one() {
        let meas = noisy_measurements(20_261_226);
        let guess = guess_driver_from_measurement(&meas).unwrap();
        let fit = fit_driver_impedance(&meas, &guess, DriverFitConfig::default()).unwrap();

        let truth = {
            let d = true_driver();
            let r = d.resonance.unwrap();
            [d.re_ohm, d.le_henry, r.r_es_ohm, r.l_ces_henry, r.c_mes_farad]
        };
        let got = fit.params();
        for k in 0..5 {
            let dev = (got[k] - truth[k]).abs() / fit.std_errors[k];
            assert!(
                dev < 3.0,
                "Parameter {k}: got={:e}, true={:e}, σ={:e}, Abweichung={dev:.2}σ",
                got[k],
                truth[k],
                fit.std_errors[k]
            );
        }
        assert!(
            (0.6..1.5).contains(&fit.reduced_chi_squared),
            "chi2_nu = {}",
            fit.reduced_chi_squared
        );
        let fs = fit.resonance_frequency_hz().unwrap();
        assert!((fs - 38.0).abs() < 0.5, "f_s = {fs}");
        assert_eq!(fit.dof, 2 * 90 - 5);
    }

    #[test]
    fn zobel_tuning_flattens_impedance_better_than_before() {
        let driver = SpeakerDriverLoad::new(6.2, 1.2e-3, None).unwrap();
        let z = tune_zobel(&driver, 1_000.0, 20_000.0, 40, None).unwrap();
        assert!(z.max_rel_dev_after < 0.01, "after = {}", z.max_rel_dev_after);
        assert!(z.max_rel_dev_after < 0.05 * z.max_rel_dev_before);
        assert!(tune_zobel(&driver, 10.0, 5.0, 40, None).is_err());
    }

    #[test]
    fn fit_rejects_invalid_input() {
        let meas = noisy_measurements(1);
        let guess = guess_driver_from_measurement(&meas).unwrap();
        assert!(fit_driver_impedance(&meas[..2], &guess, DriverFitConfig::default()).is_err());
        let no_res = SpeakerDriverLoad::new(6.0, 1e-3, None).unwrap();
        assert!(fit_driver_impedance(&meas, &no_res, DriverFitConfig::default()).is_err());
    }
}
