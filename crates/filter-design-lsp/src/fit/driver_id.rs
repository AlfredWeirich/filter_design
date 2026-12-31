//! Loudspeaker driver identification from measured complex impedance curves (5-, 6- and 7-parameter
//! models, weighted real/imaginary least squares with $1\sigma$ statistics) and RC Zobel tuning.
//!
//! Model: $Z(j\omega) = R_e + j\omega L_e + \left(\frac{1}{R_{\text{es}}} + j\omega C_{\text{mes}} + \frac{1}{j\omega L_{\text{ces}}}\right)^{-1}$.

use core::f64::consts::{FRAC_PI_2, TAU};
use chifit::nalgebra::SVector;
use chifit::FitModel;
use num_complex::Complex64;

use filter_design::FilterError;

use crate::error::{LspError, LspResult};
use crate::fit::run_weighted_lm;
use crate::io::ZmaCurve;
pub use crate::io::ImpedanceMeasurement;
use crate::lc::{DriverResonance, SpeakerDriverLoad, VoiceCoilHfModel};

/// Measurement channel of a complex impedance: real or imaginary part at angular frequency $\omega$ ($\text{rad/s}$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImpedanceChannel {
    /// $\operatorname{Re}\{Z(\omega)\}$ in $\Omega$.
    Real(f64),
    /// $\operatorname{Im}\{Z(\omega)\}$ in $\Omega$.
    Imag(f64),
}

/// Selection of the high-frequency voice-coil model used for the impedance fit.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverHfFitKind {
    /// 5 Parameter: `[R_e, L_e, R_es, L_ces, C_mes]`.
    Simple,
    /// 6 parameters (Leach semi-inductance): `[R_e, K_e, n_e, R_es, L_ces, C_mes]`.
    Leach,
    /// 7 parameters (causal eddy-current network $L_2 \parallel R_2$): `[R_e, L_e, R_es, L_ces, C_mes, L_2, R_2]`.
    EddyLr2,
}

/// Result of an extended 5-, 6- or 7-parameter driver impedance fit.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtendedDriverFitResult {
    /// Identifiziertes Treibermodell inkl. [`VoiceCoilHfModel`].
    pub driver: SpeakerDriverLoad,
    /// Verwendete HF-Modellklasse.
    pub model_kind: DriverHfFitKind,
    /// Names of the fitted parameters, in the same order as `param_values`.
    pub param_names: Vec<&'static str>,
    /// Optimierte Parameterwerte in SI-Einheiten.
    pub param_values: Vec<f64>,
    /// $1\sigma$ standard errors of the parameters in SI units.
    pub std_errors: Vec<f64>,
    /// Relative $1\sigma$-Fehler.
    pub rel_std_errors: Vec<f64>,
    /// Reduziertes $\chi^2_\nu$.
    pub reduced_chi_squared: f64,
    /// Freiheitsgrade.
    pub dof: usize,
    /// `true` if the solver converged regularly.
    pub converged: bool,
    /// Number of model evaluations.
    pub evaluations: usize,
}

impl ExtendedDriverFitResult {
    /// Mechanische Resonanzfrequenz $f_s = 1 / (2\pi\sqrt{L_{\text{ces}} C_{\text{mes}}})$ in $\text{Hz}$.
    ///
    /// # Returns
    /// `Some(f_s)`, or `None` if the driver has no mechanical resonance.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::*;
    /// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
    /// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
    /// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
    /// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
    /// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
    /// # }).collect();
    /// let kind = DriverHfFitKind::Simple;
    /// let guess = guess_driver_model_from_measurement(&meas, kind)?;
    /// let fit = fit_driver_impedance_model(&meas, &guess, kind, DriverFitConfig::default())?;
    /// let fs = fit.resonance_frequency_hz().unwrap();
    /// assert!((fs - 38.0).abs() < 0.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resonance_frequency_hz(&self) -> Option<f64> {
        self.driver
            .resonance
            .map(|r| 1.0 / (TAU * (r.l_ces_henry * r.c_mes_farad).sqrt()))
    }
}

/// Configuration of the driver impedance fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverFitConfig {
    /// Relative Messunsicherheit $\sigma = \text{rel\_sigma} \cdot |Z|$ (z. B. `0.015` = 1,5 %).
    pub rel_sigma: f64,
    /// Patience of the Levenberg-Marquardt solver.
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

/// Result of the 5-parameter driver fit.
#[derive(Debug, Clone, PartialEq)]
pub struct DriverFitResult {
    /// Identifiziertes Treibermodell.
    pub driver: SpeakerDriverLoad,
    /// $1\sigma$ standard errors of the parameters `[R_e, L_e, R_es, L_ces, C_mes]` in SI units.
    pub std_errors: [f64; 5],
    /// Relative $1\sigma$ errors (standard deviation of the log parameters).
    pub rel_std_errors: [f64; 5],
    /// Reduziertes $\chi^2_\nu$.
    pub reduced_chi_squared: f64,
    /// Freiheitsgrade.
    pub dof: usize,
    /// `true` if the solver converged regularly.
    pub converged: bool,
    /// Number of model evaluations.
    pub evaluations: usize,
}

impl DriverFitResult {
    /// Parametervektor `[R_e, L_e, R_es, L_ces, C_mes]` in SI-Einheiten.
    ///
    /// # Returns
    /// `[R_e, L_e, R_es, L_ces, C_mes]`; the resonance entries are `NaN` if the driver has none.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::*;
    /// # use num_complex::Complex64;
    /// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
    /// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
    /// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
    /// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
    /// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
    /// # }).collect();
    /// let guess = guess_driver_from_measurement(&meas)?;
    /// let fit = fit_driver_impedance(&meas, &guess, DriverFitConfig::default())?;
    /// let p = fit.params();
    /// assert_eq!(p.len(), 5);
    /// assert!((p[0] - fit.driver.re_ohm).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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
    ///
    /// # Returns
    /// `Some(f_s)`, or `None` if the driver has no mechanical resonance.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::*;
    /// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
    /// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
    /// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
    /// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
    /// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
    /// # }).collect();
    /// # let guess = guess_driver_from_measurement(&meas)?;
    /// # let fit = fit_driver_impedance(&meas, &guess, DriverFitConfig::default())?;
    /// let fs = fit.resonance_frequency_hz().unwrap();
    /// assert!((fs - 38.0).abs() < 0.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resonance_frequency_hz(&self) -> Option<f64> {
        self.driver
            .resonance
            .map(|r| 1.0 / (TAU * (r.l_ces_henry * r.c_mes_farad).sqrt()))
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn logit(p: f64) -> f64 {
    let c = p.clamp(1e-6, 1.0 - 1e-6);
    (c / (1.0 - c)).ln()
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
        hf_model: VoiceCoilHfModel::Simple,
        bass_reflex: None,
    }
}

fn leach_driver_from_params(theta: &[f64]) -> SpeakerDriverLoad {
    let n_e = sigmoid(theta[2]).clamp(1e-4, 1.0 - 1e-4);
    SpeakerDriverLoad {
        re_ohm: theta[0].exp(),
        le_henry: 0.0,
        resonance: Some(DriverResonance {
            r_es_ohm: theta[3].exp(),
            l_ces_henry: theta[4].exp(),
            c_mes_farad: theta[5].exp(),
        }),
        hf_model: VoiceCoilHfModel::Leach {
            k_e: theta[1].exp(),
            n_e,
        },
        bass_reflex: None,
    }
}

fn eddy_driver_from_params(theta: &[f64]) -> SpeakerDriverLoad {
    SpeakerDriverLoad {
        re_ohm: theta[0].exp(),
        le_henry: theta[1].exp(),
        resonance: Some(DriverResonance {
            r_es_ohm: theta[2].exp(),
            l_ces_henry: theta[3].exp(),
            c_mes_farad: theta[4].exp(),
        }),
        hf_model: VoiceCoilHfModel::EddyLr2 {
            l2_henry: theta[5].exp(),
            r2_ohm: theta[6].exp(),
        },
        bass_reflex: None,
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

/// 6-Parameter-Leach-Modell: `[ln R_e, ln K_e, logit n_e, ln R_es, ln L_ces, ln C_mes]`.
struct LeachDriverModel;

impl FitModel<ImpedanceChannel, 6> for LeachDriverModel {
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 6>) -> f64 {
        let driver = leach_driver_from_params(p.as_slice());
        match *x {
            ImpedanceChannel::Real(w) => driver.impedance(w).re,
            ImpedanceChannel::Imag(w) => driver.impedance(w).im,
        }
    }
}

/// 7-Parameter-Wirbelstrommodell: `[ln R_e, ln L_e, ln R_es, ln L_ces, ln C_mes, ln L_2, ln R_2]`.
struct EddyDriverModel;

impl FitModel<ImpedanceChannel, 7> for EddyDriverModel {
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 7>) -> f64 {
        let driver = eddy_driver_from_params(p.as_slice());
        match *x {
            ImpedanceChannel::Real(w) => driver.impedance(w).re,
            ImpedanceChannel::Imag(w) => driver.impedance(w).im,
        }
    }
}

fn validate_measurements(meas: &[ImpedanceMeasurement], min_len: usize) -> LspResult<()> {
    if meas.len() < min_len {
        return Err(FilterError::SignalTooShort {
            len: meas.len(),
            min_len,
        }
        .into());
    }
    for m in meas {
        if !m.freq_hz.is_finite() || m.freq_hz <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(m.freq_hz).into());
        }
        if !m.z.re.is_finite() || !m.z.im.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "z_meas",
                value: m.z.norm(),
            });
        }
    }
    Ok(())
}

/// Estimates robust start values from an impedance measurement for [`fit_driver_impedance`].
///
/// * $R_e$: minimum of $\operatorname{Re}\{Z\}$,
/// * $f_s$ and $R_{\text{es}}$: maximum of $\operatorname{Re}\{Z\}$,
/// * $L_e$: imaginary part at the highest measurement point,
/// * $Q_{ms}$: half-power width of the resonance peak.
///
/// # Arguments
/// * `meas` – measured complex impedance points (`freq_hz > 0`, finite `z`).
///
/// # Returns
/// A [`SpeakerDriverLoad`] with resonance parameters, usable as `initial` for [`fit_driver_impedance`].
///
/// # Errors
/// Returns an [`LspError`] if there are fewer than 8 valid points or no resonance peak is found.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use num_complex::Complex64;
/// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
/// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
/// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
/// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
/// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
/// # }).collect();
/// let guess = guess_driver_from_measurement(&meas)?;
/// assert!((guess.re_ohm - 6.2).abs() < 0.6);
/// assert!(guess.resonance.is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn guess_driver_from_measurement(
    meas: &[ImpedanceMeasurement],
) -> LspResult<SpeakerDriverLoad> {
    validate_measurements(meas, 8)?;

    let re = meas
        .iter()
        .map(|m| m.z.re)
        .fold(f64::INFINITY, f64::min)
        .max(1e-3);
    let peak = meas
        .iter()
        .max_by(|a, b| a.z.re.total_cmp(&b.z.re))
        .ok_or_else(|| LspError::from(FilterError::SignalTooShort { len: 0, min_len: 8 }))?;
    let hf = meas
        .iter()
        .max_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz))
        .ok_or_else(|| LspError::from(FilterError::SignalTooShort { len: 0, min_len: 8 }))?;

    let fs = peak.freq_hz;
    let le = (hf.z.im / (TAU * hf.freq_hz)).max(1e-6);
    let res = (peak.z.re - re).max(0.2 * re);

    // Half-power width of |Z - R_e - jωL_e| around the resonance.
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

/// Identifies $[R_e, L_e, R_{\text{es}}, L_{\text{ces}}, C_{\text{mes}}]$ from a measured
/// impedance curve (coupled real/imaginary-part WLS fit with $1\sigma$ statistics).
///
/// `initial` provides the start values (see [`guess_driver_from_measurement`]) and must contain
/// a mechanical resonance.
///
/// # Arguments
/// * `meas` – measured complex impedance points (`freq_hz > 0`, finite `z`).
/// * `initial` – start values (must contain a mechanical resonance).
/// * `config` – measurement uncertainty and solver patience.
///
/// # Returns
/// A [`DriverFitResult`] with the identified driver, $1\sigma$ errors and $\chi^2_\nu$.
///
/// # Errors
/// Returns an [`LspError`] for too few points, invalid `rel_sigma`, a missing resonance in
/// `initial`, or solver failure.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use num_complex::Complex64;
/// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
/// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
/// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
/// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
/// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
/// # }).collect();
/// let guess = guess_driver_from_measurement(&meas)?;
/// let fit = fit_driver_impedance(&meas, &guess, DriverFitConfig::default())?;
/// assert!((fit.driver.re_ohm - 6.2).abs() < 0.05);
/// assert!((fit.resonance_frequency_hz().unwrap() - 38.0).abs() < 0.5);
/// assert_eq!(fit.dof, 2 * 60 - 5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fit_driver_impedance(
    meas: &[ImpedanceMeasurement],
    initial: &SpeakerDriverLoad,
    config: DriverFitConfig,
) -> LspResult<DriverFitResult> {
    validate_measurements(meas, 4)?;
    if !config.rel_sigma.is_finite() || config.rel_sigma <= 0.0 {
        return Err(LspError::InvalidComponentValue {
            name: "rel_sigma",
            value: config.rel_sigma,
        });
    }
    let res = initial.resonance.ok_or_else(|| {
        LspError::OptimizationFailed("Startwert benötigt eine mechanische Resonanz".into())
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
        return Err(LspError::OptimizationFailed(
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

/// Estimates robust start values for an arbitrary [`DriverHfFitKind`] model class.
///
/// # Arguments
/// * `meas` – measured complex impedance points (`freq_hz > 0`, finite `z`).
/// * `kind` – high-frequency voice-coil model class the start values are prepared for.
///
/// # Returns
/// A [`SpeakerDriverLoad`] whose HF model matches `kind`.
///
/// # Errors
/// Returns an [`LspError`] as for [`guess_driver_from_measurement`], or if the HF estimate fails.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use num_complex::Complex64;
/// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
/// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
/// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
/// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
/// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
/// # }).collect();
/// let simple = guess_driver_model_from_measurement(&meas, DriverHfFitKind::Simple)?;
/// let leach = guess_driver_model_from_measurement(&meas, DriverHfFitKind::Leach)?;
/// assert!(simple.resonance.is_some() && leach.resonance.is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn guess_driver_model_from_measurement(
    meas: &[ImpedanceMeasurement],
    kind: DriverHfFitKind,
) -> LspResult<SpeakerDriverLoad> {
    let base = guess_driver_from_measurement(meas)?;
    match kind {
        DriverHfFitKind::Simple => Ok(base),
        DriverHfFitKind::Leach => {
            let hf = meas
                .iter()
                .max_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz))
                .ok_or_else(|| LspError::from(FilterError::SignalTooShort { len: 0, min_len: 8 }))?;
            let z_diff = hf.z - Complex64::new(base.re_ohm, 0.0);
            let n_e0 = if z_diff.re > 0.0 && z_diff.im > 0.0 {
                (z_diff.im.atan2(z_diff.re) / FRAC_PI_2).clamp(0.25, 0.92)
            } else {
                0.7
            };
            let w_hi = TAU * hf.freq_hz;
            let k_e0 = (z_diff.norm() / w_hi.powf(n_e0)).max(1e-7);
            base.with_leach(k_e0, n_e0)
        }
        DriverHfFitKind::EddyLr2 => {
            let hf = meas
                .iter()
                .max_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz))
                .ok_or_else(|| LspError::from(FilterError::SignalTooShort { len: 0, min_len: 8 }))?;
            let le_hi = (hf.z.im / (TAU * hf.freq_hz)).max(1e-6);
            let target_mid = 0.1 * hf.freq_hz;
            let mid = meas
                .iter()
                .min_by(|a, b| {
                    (a.freq_hz - target_mid)
                        .abs()
                        .total_cmp(&(b.freq_hz - target_mid).abs())
                })
                .unwrap_or(hf);
            let le_mid = (mid.z.im / (TAU * mid.freq_hz)).max(le_hi);
            let l_e0 = (0.85 * le_hi).max(1e-6);
            let l_20 = (le_mid - l_e0).max(0.5 * l_e0).max(1e-5);
            let r_20 = (hf.z.re - base.re_ohm).clamp(0.5 * base.re_ohm, 20.0 * base.re_ohm);
            SpeakerDriverLoad::new(base.re_ohm, l_e0, base.resonance)?.with_eddy_lr2(l_20, r_20)
        }
    }
}

fn build_impedance_channels(
    meas: &[ImpedanceMeasurement],
    rel_sigma: f64,
) -> (Vec<ImpedanceChannel>, Vec<f64>, Vec<f64>) {
    let mut x = Vec::with_capacity(2 * meas.len());
    let mut y = Vec::with_capacity(2 * meas.len());
    let mut sigma = Vec::with_capacity(2 * meas.len());
    for m in meas {
        let w = TAU * m.freq_hz;
        let s = (rel_sigma * m.z.norm()).max(1e-12);
        x.push(ImpedanceChannel::Real(w));
        y.push(m.z.re);
        sigma.push(s);
        x.push(ImpedanceChannel::Imag(w));
        y.push(m.z.im);
        sigma.push(s);
    }
    (x, y, sigma)
}

/// Identifies a 5-, 6- (`Leach`) or 7-parameter (`EddyLr2`) driver model from complex
/// impedance measurements.
///
/// # Arguments
/// * `meas` – measured complex impedance points (`freq_hz > 0`, finite `z`).
/// * `initial` – start values (see [`guess_driver_model_from_measurement`]).
/// * `kind` – model class (5, 6 or 7 parameters).
/// * `config` – measurement uncertainty and solver patience.
///
/// # Returns
/// An [`ExtendedDriverFitResult`] with named parameters, errors and fit statistics.
///
/// # Errors
/// Returns an [`LspError`] for too few points, invalid `rel_sigma`, a missing resonance in
/// `initial`, or solver failure.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use num_complex::Complex64;
/// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
/// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
/// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
/// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
/// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
/// # }).collect();
/// let kind = DriverHfFitKind::Simple;
/// let guess = guess_driver_model_from_measurement(&meas, kind)?;
/// let fit = fit_driver_impedance_model(&meas, &guess, kind, DriverFitConfig::default())?;
/// assert_eq!(fit.param_names.len(), 5);
/// assert_eq!(fit.param_values.len(), fit.std_errors.len());
/// assert!((fit.resonance_frequency_hz().unwrap() - 38.0).abs() < 0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fit_driver_impedance_model(
    meas: &[ImpedanceMeasurement],
    initial: &SpeakerDriverLoad,
    kind: DriverHfFitKind,
    config: DriverFitConfig,
) -> LspResult<ExtendedDriverFitResult> {
    let min_len = match kind {
        DriverHfFitKind::Simple => 4,
        DriverHfFitKind::Leach => 4,
        DriverHfFitKind::EddyLr2 => 5,
    };
    validate_measurements(meas, min_len)?;
    if !config.rel_sigma.is_finite() || config.rel_sigma <= 0.0 {
        return Err(LspError::InvalidComponentValue {
            name: "rel_sigma",
            value: config.rel_sigma,
        });
    }
    let res = initial.resonance.ok_or_else(|| {
        LspError::OptimizationFailed("Startwert benötigt eine mechanische Resonanz".into())
    })?;
    let (x, y, sigma) = build_impedance_channels(meas, config.rel_sigma);

    match kind {
        DriverHfFitKind::Simple => {
            let le0 = initial.le_henry.max(1e-9);
            let theta0 = [
                initial.re_ohm.ln(),
                le0.ln(),
                res.r_es_ohm.ln(),
                res.l_ces_henry.ln(),
                res.c_mes_farad.ln(),
            ];
            let out =
                run_weighted_lm::<_, _, 5>(DriverModel, x, y, sigma, &theta0, config.patience)?;
            let (Some(std_theta), Some(chi2)) =
                (out.std_errors.as_ref(), out.reduced_chi_squared)
            else {
                return Err(LspError::OptimizationFailed(
                    "Fit-Statistik nicht berechenbar (singuläre Normalmatrix)".into(),
                ));
            };
            let driver = driver_from_log_params(&out.params);
            let r = driver.resonance.unwrap_or(res);
            let vals = vec![
                driver.re_ohm,
                driver.le_henry,
                r.r_es_ohm,
                r.l_ces_henry,
                r.c_mes_farad,
            ];
            let std_errors = vals.iter().zip(std_theta).map(|(&v, &st)| v * st).collect();
            Ok(ExtendedDriverFitResult {
                driver,
                model_kind: kind,
                param_names: vec!["R_e", "L_e", "R_es", "L_ces", "C_mes"],
                param_values: vals,
                std_errors,
                rel_std_errors: std_theta.clone(),
                reduced_chi_squared: chi2,
                dof: out.dof,
                converged: out.converged,
                evaluations: out.evaluations,
            })
        }
        DriverHfFitKind::Leach => {
            let (k_e0, n_e0) = match initial.hf_model {
                VoiceCoilHfModel::Leach { k_e, n_e } => (k_e.max(1e-7), n_e.clamp(0.05, 0.99)),
                _ => (initial.le_henry.max(1e-4) * 10.0, 0.7),
            };
            let theta0 = [
                initial.re_ohm.ln(),
                k_e0.ln(),
                logit(n_e0),
                res.r_es_ohm.ln(),
                res.l_ces_henry.ln(),
                res.c_mes_farad.ln(),
            ];
            let out = run_weighted_lm::<_, _, 6>(
                LeachDriverModel,
                x,
                y,
                sigma,
                &theta0,
                config.patience,
            )?;
            let (Some(std_theta), Some(chi2)) =
                (out.std_errors.as_ref(), out.reduced_chi_squared)
            else {
                return Err(LspError::OptimizationFailed(
                    "Fit-Statistik nicht berechenbar (singuläre Normalmatrix)".into(),
                ));
            };
            let driver = leach_driver_from_params(&out.params);
            let r = driver.resonance.unwrap_or(res);
            let (k_e, n_e) = match driver.hf_model {
                VoiceCoilHfModel::Leach { k_e, n_e } => (k_e, n_e),
                _ => (k_e0, n_e0),
            };
            let vals = vec![
                driver.re_ohm,
                k_e,
                n_e,
                r.r_es_ohm,
                r.l_ces_henry,
                r.c_mes_farad,
            ];
            let std_errors = vec![
                driver.re_ohm * std_theta[0],
                k_e * std_theta[1],
                n_e * (1.0 - n_e) * std_theta[2],
                r.r_es_ohm * std_theta[3],
                r.l_ces_henry * std_theta[4],
                r.c_mes_farad * std_theta[5],
            ];
            let rel_std_errors = vec![
                std_theta[0],
                std_theta[1],
                (1.0 - n_e) * std_theta[2],
                std_theta[3],
                std_theta[4],
                std_theta[5],
            ];
            Ok(ExtendedDriverFitResult {
                driver,
                model_kind: kind,
                param_names: vec!["R_e", "K_e", "n_e", "R_es", "L_ces", "C_mes"],
                param_values: vals,
                std_errors,
                rel_std_errors,
                reduced_chi_squared: chi2,
                dof: out.dof,
                converged: out.converged,
                evaluations: out.evaluations,
            })
        }
        DriverHfFitKind::EddyLr2 => {
            let le0 = initial.le_henry.max(1e-9);
            let (l20, r20) = match initial.hf_model {
                VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm } => {
                    (l2_henry.max(1e-9), r2_ohm.max(1e-3))
                }
                _ => (le0.max(1e-5), initial.re_ohm.max(1.0)),
            };
            let theta0 = [
                initial.re_ohm.ln(),
                le0.ln(),
                res.r_es_ohm.ln(),
                res.l_ces_henry.ln(),
                res.c_mes_farad.ln(),
                l20.ln(),
                r20.ln(),
            ];
            let out = run_weighted_lm::<_, _, 7>(
                EddyDriverModel,
                x,
                y,
                sigma,
                &theta0,
                config.patience,
            )?;
            let (Some(std_theta), Some(chi2)) =
                (out.std_errors.as_ref(), out.reduced_chi_squared)
            else {
                return Err(LspError::OptimizationFailed(
                    "Fit-Statistik nicht berechenbar (singuläre Normalmatrix)".into(),
                ));
            };
            let driver = eddy_driver_from_params(&out.params);
            let r = driver.resonance.unwrap_or(res);
            let (l2, r2) = match driver.hf_model {
                VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm } => (l2_henry, r2_ohm),
                _ => (l20, r20),
            };
            let vals = vec![
                driver.re_ohm,
                driver.le_henry,
                r.r_es_ohm,
                r.l_ces_henry,
                r.c_mes_farad,
                l2,
                r2,
            ];
            let std_errors = vals.iter().zip(std_theta).map(|(&v, &st)| v * st).collect();
            Ok(ExtendedDriverFitResult {
                driver,
                model_kind: kind,
                param_names: vec!["R_e", "L_e", "R_es", "L_ces", "C_mes", "L_2", "R_2"],
                param_values: vals,
                std_errors,
                rel_std_errors: std_theta.clone(),
                reduced_chi_squared: chi2,
                dof: out.dof,
                converged: out.converged,
                evaluations: out.evaluations,
            })
        }
    }
}

/// Runs start-value estimation and the driver impedance fit directly on a `.zma` curve.
///
/// # Arguments
/// * `zma` – parsed `.zma` impedance curve.
/// * `kind` – model class (5, 6 or 7 parameters).
/// * `config` – measurement uncertainty and solver patience.
///
/// # Returns
/// An [`ExtendedDriverFitResult`].
///
/// # Errors
/// Returns an [`LspError`] if guessing or fitting fails (see [`fit_driver_impedance_model`]).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use num_complex::Complex64;
/// # let res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
/// # let drv = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(res))?;
/// # let meas: Vec<ImpedanceMeasurement> = (0..60).map(|i| {
/// #     let f = 10.0 * 2_000.0_f64.powf(i as f64 / 59.0);
/// #     ImpedanceMeasurement { freq_hz: f, z: drv.impedance(std::f64::consts::TAU * f) }
/// # }).collect();
/// let zma = ZmaCurve::from_measurements(&meas)?;
/// let fit = fit_driver_zma(&zma, DriverHfFitKind::Simple, DriverFitConfig::default())?;
/// assert!((fit.driver.re_ohm - 6.2).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fit_driver_zma(
    zma: &ZmaCurve,
    kind: DriverHfFitKind,
    config: DriverFitConfig,
) -> LspResult<ExtendedDriverFitResult> {
    let meas = zma.to_measurements();
    let guess = guess_driver_model_from_measurement(&meas, kind)?;
    fit_driver_impedance_model(&meas, &guess, kind, config)
}

/// Result of the Zobel tuning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZobelFitResult {
    /// Optimaler Zobel-Widerstand $R_z$ in $\Omega$.
    pub r_ohm: f64,
    /// Optimal Zobel capacitance $C_z$ in $\text{F}$.
    pub c_farad: f64,
    /// Maximum relative deviation $\max |Z - R_{\text{target}}| / R_{\text{target}}$ in the band without the Zobel network.
    pub max_rel_dev_before: f64,
    /// Maximum relative deviation in the band with the optimised Zobel network.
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

/// Optimises the RC Zobel network $[R_z, C_z]$ in parallel with the driver for maximum impedance
/// flatness ($Z \to R_{\text{target}} + j0$) in the band `[f_lo_hz, f_hi_hz]`.
///
/// `r_target_ohm = None` uses $R_e$. Start values come from the classical formula
/// [`SpeakerDriverLoad::recommended_zobel`] (or $R_e$ and $0.5\,\mu\text{F}$ if $L_e = 0$).
///
/// # Arguments
/// * `driver` – driver to compensate.
/// * `f_lo_hz`, `f_hi_hz` – flattening band in $\text{Hz}$ (`0 < f_lo_hz < f_hi_hz`).
/// * `num_points` – number of log-spaced band points (at least 4).
/// * `r_target_ohm` – target resistance; `None` uses $R_e$.
///
/// # Returns
/// A [`ZobelFitResult`] with $R_z$, $C_z$ and the deviation before/after.
///
/// # Errors
/// Returns an [`LspError`] for invalid band/target or too few points, or on solver failure.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::{SpeakerDriverLoad, tune_zobel};
/// let drv = SpeakerDriverLoad::new(6.4, 1.0e-3, None)?;
/// let z = tune_zobel(&drv, 500.0, 20_000.0, 60, None)?;
/// assert!(z.r_ohm > 0.0 && z.c_farad > 0.0);
/// assert!(z.max_rel_dev_after < z.max_rel_dev_before);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn tune_zobel(
    driver: &SpeakerDriverLoad,
    f_lo_hz: f64,
    f_hi_hz: f64,
    num_points: usize,
    r_target_ohm: Option<f64>,
) -> LspResult<ZobelFitResult> {
    if !f_lo_hz.is_finite() || !f_hi_hz.is_finite() || f_lo_hz <= 0.0 || f_lo_hz >= f_hi_hz {
        return Err(FilterError::InvalidBandEdges {
            low_hz: f_lo_hz,
            high_hz: f_hi_hz,
        }
        .into());
    }
    if num_points < 4 {
        return Err(FilterError::SignalTooShort {
            len: num_points,
            min_len: 4,
        }
        .into());
    }
    let r_target = r_target_ohm.unwrap_or(driver.re_ohm);
    if !r_target.is_finite() || r_target <= 0.0 {
        return Err(LspError::InvalidComponentValue {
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

    /// Deterministic Gaussian noise (LCG + Box-Muller) for reproducible tests.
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
                "Parameter {k}: got={:e}, true={:e}, σ={:e}, deviation={dev:.2}σ",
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

    #[test]
    fn zma_fit_recovers_leach_and_eddy_lr2_with_chi2_near_one() {
        let make_zma = |driver: &SpeakerDriverLoad, seed: u64| -> ZmaCurve {
            let mut rng = Lcg(seed);
            let meas: Vec<ImpedanceMeasurement> = (0..100)
                .map(|i| {
                    let f = 10.0 * 2_000.0_f64.powf(i as f64 / 99.0);
                    let z = driver.impedance(TAU * f);
                    let s = 0.015 * z.norm();
                    ImpedanceMeasurement {
                        freq_hz: f,
                        z: Complex64::new(z.re + rng.normal() * s, z.im + rng.normal() * s),
                    }
                })
                .collect();
            let raw = ZmaCurve::from_measurements(&meas).unwrap();
            ZmaCurve::parse_str(&raw.to_zma_string()).unwrap()
        };

        let res = DriverResonance::from_thiele_small(6.2, 42.0, 4.0, 0.40).unwrap();
        let cfg = DriverFitConfig {
            rel_sigma: 0.015,
            patience: 300,
        };

        // 1) Leach semi-inductance woofer (6 parameters).
        let leach_true = SpeakerDriverLoad::new(6.2, 0.0, Some(res))
            .unwrap()
            .with_leach(0.012, 0.68)
            .unwrap();
        let leach_zma = make_zma(&leach_true, 20_260_501);
        let leach_simple = fit_driver_zma(&leach_zma, DriverHfFitKind::Simple, cfg).unwrap();
        assert!(
            leach_simple.reduced_chi_squared > 5.0,
            "Simple sollte auf Leach abweichen: chi2={}",
            leach_simple.reduced_chi_squared
        );
        let leach_fit = fit_driver_zma(&leach_zma, DriverHfFitKind::Leach, cfg).unwrap();
        assert!(leach_fit.converged);
        assert!(
            (0.6..1.5).contains(&leach_fit.reduced_chi_squared),
            "Leach chi2={}",
            leach_fit.reduced_chi_squared
        );
        let leach_truth = [
            6.2,
            0.012,
            0.68,
            res.r_es_ohm,
            res.l_ces_henry,
            res.c_mes_farad,
        ];
        for (k, (&got, &t)) in leach_fit.param_values.iter().zip(&leach_truth).enumerate() {
            let dev = (got - t).abs() / leach_fit.std_errors[k];
            assert!(
                dev < 3.5,
                "Leach param {} ({got:e} vs {t:e}): dev={dev:.2}σ",
                leach_fit.param_names[k]
            );
        }

        // 2) Eddy-current woofer L_e + L_2 || R_2 (7 Parameter).
        let eddy_true = SpeakerDriverLoad::new(6.2, 0.45e-3, Some(res))
            .unwrap()
            .with_eddy_lr2(0.95e-3, 14.0)
            .unwrap();
        let eddy_zma = make_zma(&eddy_true, 20_260_502);
        let eddy_simple = fit_driver_zma(&eddy_zma, DriverHfFitKind::Simple, cfg).unwrap();
        assert!(
            eddy_simple.reduced_chi_squared > 5.0,
            "Simple sollte auf EddyLr2 abweichen: chi2={}",
            eddy_simple.reduced_chi_squared
        );
        let eddy_fit = fit_driver_zma(&eddy_zma, DriverHfFitKind::EddyLr2, cfg).unwrap();
        assert!(eddy_fit.converged);
        assert!(
            (0.6..1.5).contains(&eddy_fit.reduced_chi_squared),
            "EddyLr2 chi2={}",
            eddy_fit.reduced_chi_squared
        );
        let eddy_truth = [
            6.2,
            0.45e-3,
            res.r_es_ohm,
            res.l_ces_henry,
            res.c_mes_farad,
            0.95e-3,
            14.0,
        ];
        for (k, (&got, &t)) in eddy_fit.param_values.iter().zip(&eddy_truth).enumerate() {
            let dev = (got - t).abs() / eddy_fit.std_errors[k];
            assert!(
                dev < 3.5,
                "EddyLr2 param {} ({got:e} vs {t:e}): dev={dev:.2}σ",
                eddy_fit.param_names[k]
            );
        }

        // 3) Zobel tuning on Leach (mathematical minimax limit ~12.6 % for a 2-element RC at R_e)
        // and EddyLr2 drivers.
        let leach_hf = SpeakerDriverLoad::new(6.2, 0.0, None)
            .unwrap()
            .with_leach(0.012, 0.68)
            .unwrap();
        let eddy_hf = SpeakerDriverLoad::new(6.2, 0.45e-3, None)
            .unwrap()
            .with_eddy_lr2(0.95e-3, 14.0)
            .unwrap();
        let z_leach = tune_zobel(&leach_hf, 1_000.0, 20_000.0, 50, None).unwrap();
        assert!(
            z_leach.max_rel_dev_after < 0.20
                && z_leach.max_rel_dev_after < 0.05 * z_leach.max_rel_dev_before,
            "Leach-Zobel flatness insufficient: before={}, after={}",
            z_leach.max_rel_dev_before,
            z_leach.max_rel_dev_after
        );
        let z_eddy = tune_zobel(&eddy_hf, 1_000.0, 20_000.0, 50, None).unwrap();
        assert!(
            z_eddy.max_rel_dev_after < 0.15
                && z_eddy.max_rel_dev_after < 0.02 * z_eddy.max_rel_dev_before,
            "EddyLr2-Zobel flatness insufficient: before={}, after={}",
            z_eddy.max_rel_dev_before,
            z_eddy.max_rel_dev_after
        );
    }
}
