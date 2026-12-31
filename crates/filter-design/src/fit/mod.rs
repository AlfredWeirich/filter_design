//! Digitale Optimierung und Extremwertsuche auf Basis von [`chifit`] (Feature `fitting`).
//!
//! * [`extrema`]: Exakte 1D-Extremwertsuche (Gitter + Brent) in $\ln f$ für beliebige Frequenzkurven.
//! * [`eq_fit`]: Parametrisches digitales Biquad-EQ-Fitting (beliebige Bandanzahl, gemischte
//!   Topologien aus `GlobalGain`, `LowShelf`, `Peaking` und `HighShelf`, Box-Constraints).
//!
//! LC- und Lautsprecher-spezifische Optimierung (Treiber-Impedanzfit, Zobel-Tuning und
//! 3-Wege-Weichen-Nachoptimierung) befindet sich im Begleit-Crate `filter_design_lsp`.
//!
//! # Beispiel (1D-Extremwertsuche mit Brent-Verfeinerung)
//!
//! ```rust
//! use filter_design::find_min_over_freq;
//!
//! # fn main() -> filter_design::FilterResult<()> {
//! let ext = find_min_over_freq(|f| (f - 440.0).powi(2) + 2.5, 100.0, 1_000.0, 25)?;
//! assert!((ext.freq_hz - 440.0).abs() < 1e-4);
//! assert!((ext.value - 2.5).abs() < 1e-8);
//! # Ok(())
//! # }
//! ```

/// Routet eine zur Laufzeit bekannte Parameteranzahl `n` ($1 \le n \le 16$) auf
/// [`run_weighted_lm`] mit stack-allokiertem `SVector<f64, N>`.
#[doc(hidden)]
#[macro_export]
macro_rules! dispatch_weighted_lm {
    ($n:expr, $($arg:expr),+ $(,)?) => {
        match $n {
            1 => $crate::fit::run_weighted_lm::<_, _, 1>($($arg),+),
            2 => $crate::fit::run_weighted_lm::<_, _, 2>($($arg),+),
            3 => $crate::fit::run_weighted_lm::<_, _, 3>($($arg),+),
            4 => $crate::fit::run_weighted_lm::<_, _, 4>($($arg),+),
            5 => $crate::fit::run_weighted_lm::<_, _, 5>($($arg),+),
            6 => $crate::fit::run_weighted_lm::<_, _, 6>($($arg),+),
            7 => $crate::fit::run_weighted_lm::<_, _, 7>($($arg),+),
            8 => $crate::fit::run_weighted_lm::<_, _, 8>($($arg),+),
            9 => $crate::fit::run_weighted_lm::<_, _, 9>($($arg),+),
            10 => $crate::fit::run_weighted_lm::<_, _, 10>($($arg),+),
            11 => $crate::fit::run_weighted_lm::<_, _, 11>($($arg),+),
            12 => $crate::fit::run_weighted_lm::<_, _, 12>($($arg),+),
            13 => $crate::fit::run_weighted_lm::<_, _, 13>($($arg),+),
            14 => $crate::fit::run_weighted_lm::<_, _, 14>($($arg),+),
            15 => $crate::fit::run_weighted_lm::<_, _, 15>($($arg),+),
            16 => $crate::fit::run_weighted_lm::<_, _, 16>($($arg),+),
            other => Err($crate::error::FilterError::OptimizationFailed(format!(
                "Parameteranzahl {other} liegt außerhalb des unterstützten Bereichs 1..=16"
            ))),
        }
    };
}

pub mod eq_fit;
pub mod extrema;

use chifit::nalgebra::base::storage::Owned;
use chifit::nalgebra::{DMatrix, DVector, Dyn};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};
use levenberg_marquardt::LeastSquaresProblem;

use crate::error::{FilterError, FilterResult};

pub use eq_fit::{
    EqBand, EqFitConfig, EqFitResult, EqSection, EqSectionKind, EqTopology, fit_eq_auto,
    fit_eq_topology, fit_parametric_eq,
};
pub use extrema::{
    Extremum, ResponseRipple, find_max_over_freq, find_min_over_freq, find_ripple_over_freq,
};

/// Dynamisches (von `const N` entkoppeltes) Ergebnis eines gewichteten Levenberg-Marquardt-Fits.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct FitOutcome {
    /// Optimierte Parameter (im Parameterraum des Modells, z. B. $\theta = \ln x$).
    pub params: Vec<f64>,
    /// $1\sigma$-Standardfehler der Parameter (falls die Statistik berechenbar war).
    pub std_errors: Option<Vec<f64>>,
    /// Kovarianzmatrix (zeilen-/spaltenweise, $N \times N$, symmetrisch).
    pub covariance: Option<Vec<f64>>,
    /// Reduziertes $\chi^2_\nu$ (falls berechenbar).
    pub reduced_chi_squared: Option<f64>,
    /// Freiheitsgrade $N_{\text{data}} - N_{\text{params}}$.
    pub dof: usize,
    /// `true`, falls der Solver ein reguläres Konvergenzkriterium erreicht hat.
    pub converged: bool,
    /// Anzahl der Modellauswertungen des Solvers.
    pub evaluations: usize,
}

/// Trait für gewichtete Levenberg-Marquardt-Modelle mit dynamischer Parameteranzahl
/// (hebt das `const N <= 16`-Limit von [`dispatch_weighted_lm!`] auf).
pub trait DynamicFitModel<X = f64> {
    /// Anzahl der freien Modellparameter.
    fn num_params(&self) -> usize;

    /// Wertet das Modell $f(x, p)$ für den Datenpunkt `x` aus.
    fn eval(&self, x: &X, params: &[f64]) -> f64;

    /// Berechnet eine ungewichtete Zeile der Jacobi-Matrix in `out_row` (`len == num_params()`).
    ///
    /// Die Default-Implementierung verwendet zentrale finite Differenzen mit adaptiver Schrittweite.
    fn jacobian_row(&self, x: &X, params: &[f64], out_row: &mut [f64]) -> Option<()> {
        const H: f64 = 1e-6;
        let n = self.num_params();
        if params.len() != n || out_row.len() != n {
            return None;
        }
        let mut p_work = params.to_vec();
        for j in 0..n {
            let base = params[j];
            let step = H * base.abs().max(1.0);
            p_work[j] = base + step;
            let f_plus = self.eval(x, &p_work);
            p_work[j] = base - step;
            let f_minus = self.eval(x, &p_work);
            p_work[j] = base;
            if !f_plus.is_finite() || !f_minus.is_finite() {
                return None;
            }
            let deriv = (f_plus - f_minus) / (2.0 * step);
            if !deriv.is_finite() {
                return None;
            }
            out_row[j] = deriv;
        }
        Some(())
    }
}

struct DynamicFitProblem<M, X> {
    model: M,
    x: Vec<X>,
    y: DVector<f64>,
    inv_sigma: Vec<f64>,
    params: DVector<f64>,
}

impl<M, X> LeastSquaresProblem<f64, Dyn, Dyn> for DynamicFitProblem<M, X>
where
    M: DynamicFitModel<X>,
{
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    fn set_params(&mut self, x: &DVector<f64>) {
        self.params = x.clone();
    }

    fn params(&self) -> DVector<f64> {
        self.params.clone()
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let p_slice = self.params.as_slice();
        let mut res = Vec::with_capacity(self.x.len());
        for ((x_i, &y_i), &w_i) in self.x.iter().zip(self.y.iter()).zip(&self.inv_sigma) {
            let pred = self.model.eval(x_i, p_slice);
            if !pred.is_finite() {
                return None;
            }
            let r = (pred - y_i) * w_i;
            if !r.is_finite() {
                return None;
            }
            res.push(r);
        }
        Some(DVector::from_vec(res))
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        let rows = self.x.len();
        let cols = self.params.len();
        let p_slice = self.params.as_slice();
        let mut jac = DMatrix::<f64>::zeros(rows, cols);
        let mut row_buf = vec![0.0_f64; cols];
        for (i, (x_i, &w_i)) in self.x.iter().zip(&self.inv_sigma).enumerate() {
            self.model.jacobian_row(x_i, p_slice, &mut row_buf)?;
            for (j, &val) in row_buf.iter().enumerate() {
                let scaled = val * w_i;
                if !scaled.is_finite() {
                    return None;
                }
                jac[(i, j)] = scaled;
            }
        }
        Some(jac)
    }
}

/// Führt einen gewichteten Levenberg-Marquardt-Fit mit beliebiger dynamischer Parameteranzahl aus.
pub fn run_dynamic_weighted_lm<M, X>(
    model: M,
    x: Vec<X>,
    y: Vec<f64>,
    sigma: Vec<f64>,
    init: &[f64],
    patience: usize,
) -> FilterResult<FitOutcome>
where
    M: DynamicFitModel<X>,
{
    let n_params = model.num_params();
    if n_params == 0 {
        return Err(FilterError::OptimizationFailed(
            "Dynamischer Fit benötigt mindestens 1 Parameter".to_string(),
        ));
    }
    if init.len() != n_params {
        return Err(FilterError::OptimizationFailed(format!(
            "Startvektor hat Länge {}, erwartet {n_params}",
            init.len()
        )));
    }
    if x.len() != y.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    if sigma.len() != y.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: y.len(),
            actual: sigma.len(),
        });
    }
    if y.iter().any(|v| !v.is_finite()) || init.iter().any(|v| !v.is_finite()) {
        return Err(FilterError::OptimizationFailed(
            "Messwerte oder Startparameter enthalten nicht-endliche Werte".to_string(),
        ));
    }

    let mut inv_sigma = Vec::with_capacity(sigma.len());
    for &s in &sigma {
        if !s.is_finite() || s <= 0.0 || !(1.0 / s).is_finite() {
            return Err(FilterError::InvalidParameter {
                name: "sigma",
                value: s,
                reason: "muss endlich, > 0 und invertierbar sein",
            });
        }
        inv_sigma.push(1.0 / s);
    }

    let problem = DynamicFitProblem {
        model,
        x,
        y: DVector::from_vec(y),
        inv_sigma,
        params: DVector::from_column_slice(init),
    };

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-12)
        .with_patience(patience)
        .minimize(problem);

    let params: Vec<f64> = result.params().iter().copied().collect();
    if params.iter().any(|p| !p.is_finite()) {
        return Err(FilterError::OptimizationFailed(format!(
            "Solver lieferte nicht-endliche Parameter (Abbruchgrund: {:?})",
            report.termination
        )));
    }

    let dof = result.x.len().saturating_sub(n_params);
    let mut reduced_chi_squared = None;
    let mut covariance = None;
    let mut std_errors = None;

    if dof > 0
        && let (Some(res), Some(jac)) = (result.residuals(), result.jacobian())
    {
        let rchi2 = res.norm_squared() / (dof as f64);
        if rchi2.is_finite() {
            reduced_chi_squared = Some(rchi2);
        }
        let jtj = jac.tr_mul(&jac);
        if jtj.iter().all(|v| v.is_finite())
            && let Some(chol) = jtj.cholesky()
        {
            let inv = chol.inverse();
            if inv.iter().all(|v| v.is_finite()) {
                std_errors = Some(inv.diagonal().iter().map(|v| v.max(0.0).sqrt()).collect());
                covariance = Some(inv.iter().copied().collect());
            }
        }
    }

    Ok(FitOutcome {
        params,
        std_errors,
        covariance,
        reduced_chi_squared,
        dof,
        converged: report.termination.was_successful(),
        evaluations: report.number_of_evaluations,
    })
}

/// Wandelt beliebige `chifit`-Fehler in [`FilterError::OptimizationFailed`] um.
#[doc(hidden)]
pub fn fit_err<E: core::fmt::Display>(context: &str, err: E) -> FilterError {
    FilterError::OptimizationFailed(format!("{context}: {err}"))
}

/// Führt einen gewichteten Levenberg-Marquardt-Fit mit `N` Parametern aus.
#[doc(hidden)]
pub fn run_weighted_lm<M, X, const N: usize>(
    model: M,
    x: Vec<X>,
    y: Vec<f64>,
    sigma: Vec<f64>,
    init: &[f64],
    patience: usize,
) -> FilterResult<FitOutcome>
where
    M: FitModel<X, N>,
{
    let init_arr = <[f64; N]>::try_from(init).map_err(|_| {
        FilterError::OptimizationFailed(format!(
            "Startvektor hat Länge {}, erwartet {N}",
            init.len()
        ))
    })?;

    let problem = GenericFitProblem::new(model, x, DVector::from_vec(y), init_arr)
        .map_err(|e| fit_err("Problemaufbau", e))?
        .with_uncertainties(&DVector::from_vec(sigma))
        .map_err(|e| fit_err("Messunsicherheiten", e))?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-12)
        .with_patience(patience)
        .minimize(problem);

    let params: Vec<f64> = result.params().iter().copied().collect();
    if params.iter().any(|p| !p.is_finite()) {
        return Err(FilterError::OptimizationFailed(format!(
            "Solver lieferte nicht-endliche Parameter (Abbruchgrund: {:?})",
            report.termination
        )));
    }

    let stats = result.fit_statistics().ok();
    Ok(FitOutcome {
        params,
        std_errors: stats
            .as_ref()
            .map(|s| s.std_errors.iter().copied().collect()),
        covariance: stats
            .as_ref()
            .map(|s| s.covariance.iter().copied().collect()),
        reduced_chi_squared: stats.as_ref().map(|s| s.reduced_chi_squared),
        dof: stats.as_ref().map_or(0, |s| s.dof),
        converged: report.termination.was_successful(),
        evaluations: report.number_of_evaluations,
    })
}
