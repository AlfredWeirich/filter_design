//! IEC-60063-Normwertreihen (`E6` bis `E96`) zur Bauteil-Quantisierung realer LC-Filter.

use crate::error::{FilterError, FilterResult};

/// Offizielle IEC-60063-E6-Mantissen (Toleranz $\pm 20\,\%$).
const E6_MANTISSAS: [f64; 6] = [1.0, 1.5, 2.2, 3.3, 4.7, 6.8];

/// Offizielle IEC-60063-E12-Mantissen (Toleranz $\pm 10\,\%$).
const E12_MANTISSAS: [f64; 12] = [
    1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2,
];

/// Offizielle IEC-60063-E24-Mantissen (Toleranz $\pm 5\,\%$).
const E24_MANTISSAS: [f64; 24] = [
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6,
    6.2, 6.8, 7.5, 8.2, 9.1,
];

/// Offizielle IEC-60063-E48-Mantissen (Toleranz $\pm 2\,\%$).
const E48_MANTISSAS: [f64; 48] = [
    1.00, 1.05, 1.10, 1.15, 1.21, 1.27, 1.33, 1.40, 1.47, 1.54, 1.62, 1.69, 1.78, 1.87, 1.96, 2.05,
    2.15, 2.26, 2.37, 2.49, 2.61, 2.74, 2.87, 3.01, 3.16, 3.32, 3.48, 3.65, 3.83, 4.02, 4.22, 4.42,
    4.64, 4.87, 5.11, 5.36, 5.62, 5.90, 6.19, 6.49, 6.81, 7.15, 7.50, 7.87, 8.25, 8.66, 9.09, 9.53,
];

/// Offizielle IEC-60063-E96-Mantissen (Toleranz $\pm 1\,\%$).
const E96_MANTISSAS: [f64; 96] = [
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
    1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74, 1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
    2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
    4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49, 5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
    6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76,
];

/// Standardisierte IEC-60063-Bauteilreihe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ESeries {
    /// 6 Werte pro Dekade ($\pm 20\,\%$ Toleranz).
    E6,
    /// 12 Werte pro Dekade ($\pm 10\,\%$ Toleranz).
    E12,
    /// 24 Werte pro Dekade ($\pm 5\,\%$ Toleranz).
    E24,
    /// 48 Werte pro Dekade ($\pm 2\,\%$ Toleranz).
    E48,
    /// 96 Werte pro Dekade ($\pm 1\,\%$ Toleranz).
    E96,
}

impl ESeries {
    /// Liefert die normierten Mantissen im Intervall `[1.0, 10.0)`.
    pub fn mantissas(&self) -> &'static [f64] {
        match self {
            Self::E6 => &E6_MANTISSAS,
            Self::E12 => &E12_MANTISSAS,
            Self::E24 => &E24_MANTISSAS,
            Self::E48 => &E48_MANTISSAS,
            Self::E96 => &E96_MANTISSAS,
        }
    }

    /// Nenn-Toleranz der Reihe als relativer Anteil (z. B. `0.05` für $\pm 5\,\%$).
    pub fn nominal_tolerance(&self) -> f64 {
        match self {
            Self::E6 => 0.20,
            Self::E12 => 0.10,
            Self::E24 => 0.05,
            Self::E48 => 0.02,
            Self::E96 => 0.01,
        }
    }

    /// Rundet einen positiven Bauteilwert geometrisch (im Log-Raum) auf den
    /// nächstgelegenen Normwert dieser E-Reihe.
    pub fn quantize(&self, value: f64) -> FilterResult<f64> {
        if !value.is_finite() || value <= 0.0 {
            return Err(FilterError::InvalidComponentValue {
                name: "E-Reihen-Wert",
                value,
            });
        }

        let exp10 = value.log10().floor() as i32;
        let base = 10.0_f64.powi(exp10);
        let norm = value / base;
        let ln_norm = norm.ln();

        let mut best_m = 10.0_f64;
        let mut best_dist = (ln_norm - 10.0_f64.ln()).abs();

        for &m in self.mantissas() {
            let d = (ln_norm - m.ln()).abs();
            if d < best_dist {
                best_dist = d;
                best_m = m;
            }
        }

        Ok(best_m * base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eseries_is_idempotent_and_wraps_decades() {
        let all = [
            ESeries::E6,
            ESeries::E12,
            ESeries::E24,
            ESeries::E48,
            ESeries::E96,
        ];

        for series in all {
            for exp in [-12, -6, -3, 0, 3, 6] {
                let scale = 10.0_f64.powi(exp);
                for &m in series.mantissas() {
                    let v = m * scale;
                    let q = series.quantize(v).unwrap();
                    assert_relative_eq!(q, v, max_relative = 1e-12);
                }
            }

            // Dekadenübergang: 9.9 uF -> 10.0 uF
            assert_relative_eq!(series.quantize(9.9e-6).unwrap(), 10.0e-6, max_relative = 1e-12);
        }

        // Maximaler relativer Rundungsfehler für E12 <= ~11 %, E96 <= ~1.3 %.
        for i in 0..200 {
            let v = 1e-6 * 100.0_f64.powf(i as f64 / 199.0);
            let q12 = ESeries::E12.quantize(v).unwrap();
            let q96 = ESeries::E96.quantize(v).unwrap();
            assert!((q12 - v).abs() / v < 0.12);
            assert!((q96 - v).abs() / v < 0.015);
        }
    }
}
