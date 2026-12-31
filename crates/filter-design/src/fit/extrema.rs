//! Derivative-free, exact 1D extremum search over frequency (coarse grid + Brent refinement).
//!
//! Wraps [`chifit::GenericFitProblem::find_min`] / [`chifit::GenericFitProblem::find_max`].
//! The search runs in logarithmic frequency $x = \ln f$, so the grid is spread evenly over
//! several decades.

use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, Unweighted};

use crate::error::{FilterError, FilterResult};

/// Extremum found on a frequency curve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Extremum {
    /// Frequency of the extremum in $\text{Hz}$.
    pub freq_hz: f64,
    /// Function value at the extremum (in the unit of the quantity under study).
    pub value: f64,
}

/// Ripple of a frequency response (maximum, minimum and their difference in $\text{dB}$).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResponseRipple {
    /// Maximum level in $\text{dB}$.
    pub max_db: f64,
    /// Frequency of the maximum in $\text{Hz}$.
    pub f_max_hz: f64,
    /// Minimum level in $\text{dB}$.
    pub min_db: f64,
    /// Frequency of the minimum in $\text{Hz}$.
    pub f_min_hz: f64,
    /// Ripple `max_db - min_db` in $\text{dB}$.
    pub ripple_db: f64,
}

/// Wrapper exposing an arbitrary function $g(\ln f)$ as a parameter-free `chifit` model.
struct LogFreqModel<F: Fn(f64) -> f64>(F);

impl<F: Fn(f64) -> f64> FitModel<f64, 1> for LogFreqModel<F> {
    fn eval(&self, x: &f64, _params: &SVector<f64, 1>) -> f64 {
        (self.0)(x.exp())
    }
}

fn search<F: Fn(f64) -> f64>(
    f: F,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
    maximize: bool,
) -> FilterResult<Extremum> {
    if !f_lo_hz.is_finite() || !f_hi_hz.is_finite() || f_lo_hz <= 0.0 || f_lo_hz >= f_hi_hz {
        return Err(FilterError::InvalidBandEdges {
            low_hz: f_lo_hz,
            high_hz: f_hi_hz,
        });
    }
    if steps < 3 {
        return Err(FilterError::InvalidGridSize {
            count: steps,
            min: 3,
        });
    }

    let problem = GenericFitProblem::<_, f64, Unweighted, 1>::new(
        LogFreqModel(f),
        vec![0.0],
        DVector::from_element(1, 0.0),
        [0.0],
    )
    .map_err(|e| super::fit_err("Extremwert-Problem", e))?;

    let (lo, hi) = (f_lo_hz.ln(), f_hi_hz.ln());
    let found = if maximize {
        problem.find_max(lo, hi, steps)
    } else {
        problem.find_min(lo, hi, steps)
    };
    found
        .map(|(x, value)| Extremum {
            freq_hz: x.exp(),
            value,
        })
        .ok_or(FilterError::ConvergenceFailure {
            context: "find_min/find_max (alle Werte nicht endlich)",
            iterations: steps,
        })
}

/// Finds the global minimum of `f(freq_hz)` on the interval `[f_lo_hz, f_hi_hz]`.
///
/// `steps` ($\ge 3$) logarithmically spaced grid points locate the valley, then Brent's method
/// refines it. Non-finite function values are skipped.
///
/// # Arguments
///
/// * `f` – function of the frequency in $\text{Hz}$.
/// * `f_lo_hz`, `f_hi_hz` – search interval, `0 < f_lo_hz < f_hi_hz`.
/// * `steps` – number of grid points (at least 3).
///
/// # Errors
///
/// [`FilterError::InvalidBandEdges`] for an invalid interval, [`FilterError::InvalidGridSize`]
/// if `steps < 3`, [`FilterError::ConvergenceFailure`] if all values are non-finite.
///
/// # Example
///
/// ```rust
/// use filter_design::find_min_over_freq;
///
/// # fn main() -> filter_design::FilterResult<()> {
/// let ext = find_min_over_freq(|f| (f - 440.0).powi(2) + 2.5, 100.0, 1_000.0, 25)?;
/// assert!((ext.freq_hz - 440.0).abs() < 1e-4);
/// assert!((ext.value - 2.5).abs() < 1e-8);
/// assert!(find_min_over_freq(|f| f, 10.0, 1.0, 10).is_err());
/// # Ok(())
/// # }
/// ```
pub fn find_min_over_freq<F: Fn(f64) -> f64>(
    f: F,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> FilterResult<Extremum> {
    search(f, f_lo_hz, f_hi_hz, steps, false)
}

/// Finds the global maximum of `f(freq_hz)` on the interval `[f_lo_hz, f_hi_hz]`.
///
/// See [`find_min_over_freq`] for the arguments and error conditions.
///
/// # Example
///
/// ```rust
/// use filter_design::find_max_over_freq;
///
/// # fn main() -> filter_design::FilterResult<()> {
/// let ext = find_max_over_freq(|f| -(f.ln() - 5.0).powi(2), 10.0, 1_000.0, 20)?;
/// assert!((ext.freq_hz - 5.0_f64.exp()).abs() < 1e-4);
/// assert!(find_max_over_freq(|f| f, 1.0, 10.0, 2).is_err());
/// # Ok(())
/// # }
/// ```
pub fn find_max_over_freq<F: Fn(f64) -> f64>(
    f: F,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> FilterResult<Extremum> {
    search(f, f_lo_hz, f_hi_hz, steps, true)
}

/// Determines maximum, minimum and ripple (`max_db - min_db`) of a level function
/// `f(freq_hz)` on the interval `[f_lo_hz, f_hi_hz]`.
///
/// # Errors
///
/// Same as [`find_min_over_freq`].
///
/// # Example
///
/// ```rust
/// use filter_design::find_ripple_over_freq;
///
/// # fn main() -> filter_design::FilterResult<()> {
/// let rip = find_ripple_over_freq(|f| (f / 100.0).sin(), 100.0, 1_000.0, 40)?;
/// assert!(rip.ripple_db > 1.9 && rip.max_db >= rip.min_db);
/// assert!((rip.ripple_db - (rip.max_db - rip.min_db)).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn find_ripple_over_freq<F: Fn(f64) -> f64>(
    f: F,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> FilterResult<ResponseRipple> {
    let max = find_max_over_freq(&f, f_lo_hz, f_hi_hz, steps)?;
    let min = find_min_over_freq(&f, f_lo_hz, f_hi_hz, steps)?;
    Ok(ResponseRipple {
        max_db: max.value,
        f_max_hz: max.freq_hz,
        min_db: min.value,
        f_min_hz: min.freq_hz,
        ripple_db: max.value - min.value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;
    use num_complex::Complex64;

    #[test]
    fn brent_hits_series_resonance_of_q50_circuit_despite_coarse_grid() {
        let f0 = 1_000.0_f64;
        let l_h = 1e-3;
        let c_f = 1.0 / ((TAU * f0).powi(2) * l_h);
        let r = TAU * f0 * l_h / 50.0; // Q = 50
        let z_mag = |f: f64| {
            let w = TAU * f;
            Complex64::new(r, w * l_h - 1.0 / (w * c_f)).norm()
        };

        // A coarse grid of 14 points over 100 Hz..10 kHz misses f0 by several percent.
        let coarse_best = (0..14)
            .map(|i| 100.0 * 100.0_f64.powf(i as f64 / 13.0))
            .min_by(|a, b| z_mag(*a).total_cmp(&z_mag(*b)))
            .unwrap();
        assert!((coarse_best - f0).abs() / f0 > 0.02);

        let ext = find_min_over_freq(z_mag, 100.0, 10_000.0, 14).unwrap();
        assert!(
            (ext.freq_hz - f0).abs() < 1e-4,
            "f_min = {} Hz, Fehler = {:e} Hz",
            ext.freq_hz,
            (ext.freq_hz - f0).abs()
        );
        assert!((ext.value - r).abs() / r < 1e-9);
    }

    #[test]
    fn find_max_ripple_and_input_validation() {
        let ext = find_max_over_freq(|f| -(f.ln() - 5.0).powi(2), 10.0, 1_000.0, 20).unwrap();
        assert!((ext.freq_hz - 5.0_f64.exp()).abs() < 1e-4);
        let rip = find_ripple_over_freq(|f| (f / 100.0).sin(), 100.0, 1_000.0, 40).unwrap();
        assert!(rip.ripple_db > 1.9 && rip.max_db >= rip.min_db);
        assert!(find_min_over_freq(|f| f, 0.0, 10.0, 10).is_err());
        assert!(find_min_over_freq(|f| f, 1.0, 10.0, 2).is_err());
        assert!(find_min_over_freq(|_| f64::NAN, 1.0, 10.0, 10).is_err());
    }
}
