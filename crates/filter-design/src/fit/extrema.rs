//! Ableitungsfreie, exakte 1D-Extremwertsuche über der Frequenz (grobes Gitter + Brent-Verfeinerung).
//!
//! Kapselt [`chifit::GenericFitProblem::find_min`] / [`chifit::GenericFitProblem::find_max`].
//! Die Suche läuft in der logarithmischen Frequenz $x = \ln f$, sodass das Gitter über
//! mehrere Dekaden gleichmäßig verteilt ist.

use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, Unweighted};

use crate::error::{FilterError, FilterResult};

/// Gefundenes Extremum einer Frequenzkurve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Extremum {
    /// Frequenz des Extremums in $\text{Hz}$.
    pub freq_hz: f64,
    /// Funktionswert am Extremum (Einheit der untersuchten Größe).
    pub value: f64,
}

/// Ripple eines Frequenzgangs (Maximum, Minimum und Differenz in $\text{dB}$).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResponseRipple {
    /// Maximaler Pegel in $\text{dB}$.
    pub max_db: f64,
    /// Frequenz des Maximums in $\text{Hz}$.
    pub f_max_hz: f64,
    /// Minimaler Pegel in $\text{dB}$.
    pub min_db: f64,
    /// Frequenz des Minimums in $\text{Hz}$.
    pub f_min_hz: f64,
    /// Welligkeit `max_db - min_db` in $\text{dB}$.
    pub ripple_db: f64,
}

/// Wrapper, der eine beliebige Funktion $g(\ln f)$ als parameterloses `chifit`-Modell bereitstellt.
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

/// Findet das globale Minimum von `f(freq_hz)` im Intervall `[f_lo_hz, f_hi_hz]`.
///
/// `steps` ($\ge 3$) logarithmisch verteilte Gitterpunkte lokalisieren das Tal, Brents Methode
/// verfeinert es anschließend. Nicht-endliche Funktionswerte werden übersprungen.
pub fn find_min_over_freq<F: Fn(f64) -> f64>(
    f: F,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> FilterResult<Extremum> {
    search(f, f_lo_hz, f_hi_hz, steps, false)
}

/// Findet das globale Maximum von `f(freq_hz)` im Intervall `[f_lo_hz, f_hi_hz]`.
pub fn find_max_over_freq<F: Fn(f64) -> f64>(
    f: F,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> FilterResult<Extremum> {
    search(f, f_lo_hz, f_hi_hz, steps, true)
}

/// Bestimmt Maximum, Minimum und Welligkeit (`max_db - min_db`) einer Pegelfunktion
/// `f(freq_hz)` im Intervall `[f_lo_hz, f_hi_hz]`.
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

        // Grobraster 100 Hz..10 kHz mit 14 Punkten verfehlt f0 um mehrere Prozent.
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
