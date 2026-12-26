//! Nichtlineare Optimierung, Treiber-Identifikation und Extremwertsuche auf Basis von
//! [`chifit`] (Feature `fitting`).
//!
//! * [`extrema`]: Exakte 1D-Extremwertsuche (Gitter + Brent) für $Z_{\min}$, $I_{\max}$, $P_{\text{loss},\max}$ und Ripple.
//! * [`driver_id`]: Multi-Channel-Impedanzfit (Re/Im) eines Lautsprecher-Treibers und Zobel-Tuning.
//! * [`crossover_opt`]: Nachoptimierung realer 3-Wege-Weichen (E-Reihen-Retuning, Impedanz-Boden).
//! * [`eq_fit`]: Parametrisches digitales Biquad-EQ-Fitting.
//!
//! # Log-Reparametrisierung
//! Alle Bauteilwerte werden intern als $\theta = \ln x$ optimiert ($x = e^{\theta} > 0$). Dadurch bleiben
//! $R$, $L$, $C$ strikt positiv und Größenordnungsunterschiede von mehreren Dekaden werden auf
//! vergleichbare relative Änderungen abgebildet.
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

/// Routet eine zur Laufzeit bekannte Parameteranzahl `n` ($1 \le n \le 16$) auf die
/// const-generische Funktion `func::<_, _, N>(args...)` (stack-allokierte `SVector<f64, N>`).
macro_rules! dispatch_const_n {
    ($n:expr, $func:ident, $($arg:expr),+ $(,)?) => {
        match $n {
            1 => $func::<_, _, 1>($($arg),+),
            2 => $func::<_, _, 2>($($arg),+),
            3 => $func::<_, _, 3>($($arg),+),
            4 => $func::<_, _, 4>($($arg),+),
            5 => $func::<_, _, 5>($($arg),+),
            6 => $func::<_, _, 6>($($arg),+),
            7 => $func::<_, _, 7>($($arg),+),
            8 => $func::<_, _, 8>($($arg),+),
            9 => $func::<_, _, 9>($($arg),+),
            10 => $func::<_, _, 10>($($arg),+),
            11 => $func::<_, _, 11>($($arg),+),
            12 => $func::<_, _, 12>($($arg),+),
            13 => $func::<_, _, 13>($($arg),+),
            14 => $func::<_, _, 14>($($arg),+),
            15 => $func::<_, _, 15>($($arg),+),
            16 => $func::<_, _, 16>($($arg),+),
            other => Err($crate::error::FilterError::OptimizationFailed(format!(
                "Parameteranzahl {other} liegt außerhalb des unterstützten Bereichs 1..=16"
            ))),
        }
    };
}

pub mod crossover_opt;
pub mod driver_id;
pub mod eq_fit;
pub mod extrema;

use chifit::nalgebra::DVector;
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};

use crate::error::{FilterError, FilterResult};

pub use crossover_opt::{
    CrossoverFitChannel, CrossoverOptConfig, CrossoverParam, OptimizedCrossover, ParamSelector,
    free_params, optimize_crossover,
};
pub use driver_id::{
    DriverFitConfig, DriverFitResult, ImpedanceChannel, ImpedanceMeasurement, ZobelFitResult,
    fit_driver_impedance, guess_driver_from_measurement, tune_zobel,
};
pub use eq_fit::{EqFitConfig, EqFitResult, EqSection, fit_parametric_eq};
pub use extrema::{
    Extremum, ResponseRipple, find_max_over_freq, find_min_over_freq, max_amp_current,
    max_component_current, max_component_loss, min_input_impedance, min_total_impedance,
    passband_ripple_db, sum_response_ripple,
};

/// Dynamisches (von `const N` entkoppeltes) Ergebnis eines gewichteten Levenberg-Marquardt-Fits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FitOutcome {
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

/// Wandelt beliebige `chifit`-Fehler in [`FilterError::OptimizationFailed`] um.
pub(crate) fn fit_err<E: core::fmt::Display>(context: &str, err: E) -> FilterError {
    FilterError::OptimizationFailed(format!("{context}: {err}"))
}

/// Führt einen gewichteten Levenberg-Marquardt-Fit mit `N` Parametern aus.
pub(crate) fn run_weighted_lm<M, X, const N: usize>(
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
