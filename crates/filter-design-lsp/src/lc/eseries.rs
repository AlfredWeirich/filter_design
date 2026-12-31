//! IEC-60063-Normwertreihen (`E6` bis `E96`) zur Bauteil-Quantisierung realer LC-Filter.

use crate::error::{LspError, LspResult};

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
#[non_exhaustive]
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

/// Parallelschaltung zweier Kondensatoren derselben E-Reihe ($C_{\text{ges}} = C_1 + C_2$)
/// zur präziseren Annäherung an einen Zielwert.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParallelCapPair {
    /// Größerer Kondensatorwert $C_1 \ge C_2$ in Farad (exakter Wert der E-Reihe).
    pub c1_farad: f64,
    /// Kleinerer Kondensatorwert $C_2$ in Farad (exakter Wert der E-Reihe).
    pub c2_farad: f64,
    /// Exakte Gesamtkapazität $C_1 + C_2$ in Farad.
    pub total_farad: f64,
    /// Absoluter relativer Fehler $|C_{\text{ges}} - C_{\text{ziel}}| / C_{\text{ziel}}$.
    pub rel_error: f64,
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
    pub fn quantize(&self, value: f64) -> LspResult<f64> {
        let g_idx = self.nearest_global_index(value)?;
        Ok(self.value_at_global_index(g_idx))
    }

    /// Liefert den globalen Gitterindex des nächstgelegenen E-Reihen-Werts zu `value`.
    fn nearest_global_index(&self, value: f64) -> LspResult<i32> {
        if !value.is_finite() || value <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "E-Reihen-Wert",
                value,
            });
        }

        let mantissas = self.mantissas();
        let m_len = mantissas.len() as i32;
        let exp10 = value.log10().floor() as i32;
        let base = 10.0_f64.powi(exp10);
        let ln_norm = (value / base).ln();

        // Startkandidat ist 1.0 der nächsten Dekade (Mantisse 10.0).
        let mut best_g = (exp10 + 1) * m_len;
        let mut best_dist = (ln_norm - 10.0_f64.ln()).abs();

        for (idx, &m) in mantissas.iter().enumerate() {
            let d = (ln_norm - m.ln()).abs();
            if d < best_dist {
                best_dist = d;
                best_g = exp10 * m_len + idx as i32;
            }
        }

        Ok(best_g)
    }

    /// Berechnet den exakten Normwert zum globalen Gitterindex `g_idx` (dekadenübergreifend).
    fn value_at_global_index(&self, g_idx: i32) -> f64 {
        let mantissas = self.mantissas();
        let m_len = mantissas.len() as i32;
        let exp10 = g_idx.div_euclid(m_len);
        let m_idx = g_idx.rem_euclid(m_len) as usize;
        mantissas[m_idx] * 10.0_f64.powi(exp10)
    }

    /// Liefert die sortierten Nachbarwerte rund um den nächstgelegenen Normwert zu `value`
    /// (insgesamt `2 * radius + 1` Einträge inklusive Dekadenübergängen).
    pub fn neighbors(&self, value: f64, radius: usize) -> LspResult<Vec<f64>> {
        let center = self.nearest_global_index(value)?;
        let r = i32::try_from(radius).unwrap_or(i32::MAX / 4);
        let mut out = Vec::with_capacity(radius.saturating_mul(2).saturating_add(1));
        for g in (center - r)..=(center + r) {
            let v = self.value_at_global_index(g);
            if v.is_finite() && v > 0.0 {
                out.push(v);
            }
        }
        Ok(out)
    }

    /// Sucht die besten parallelen E-Reihen-Kondensatorpaare ($C_1 \parallel C_2$, $C_1 \ge C_2$)
    /// zur Approximation von `target` mit höchstens `max_ratio` für $C_1 / C_2$.
    pub fn parallel_pair_candidates(
        &self,
        target: f64,
        max_candidates: usize,
        max_ratio: f64,
    ) -> LspResult<Vec<ParallelCapPair>> {
        if !target.is_finite() || target <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "target",
                value: target,
            });
        }
        if !max_ratio.is_finite() || max_ratio < 1.0 {
            return Err(LspError::InvalidComponentValue {
                name: "max_ratio",
                value: max_ratio,
            });
        }
        if max_candidates == 0 {
            return Err(LspError::InvalidComponentValue {
                name: "max_candidates",
                value: 0.0,
            });
        }

        let min_c = target / (max_ratio + 1.0) * 0.8;
        let max_c = target * 1.2;
        let g_lo = self.nearest_global_index(min_c)? - 1;
        let g_hi = self.nearest_global_index(max_c)? + 1;
        let values: Vec<f64> = (g_lo..=g_hi)
            .map(|g| self.value_at_global_index(g))
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();

        let mut pairs = Vec::new();
        for (j, &c1) in values.iter().enumerate() {
            for &c2 in &values[..=j] {
                if c1 / c2 > max_ratio + 1e-12 {
                    continue;
                }
                let total = c1 + c2;
                let rel_error = ((total - target) / target).abs();
                pairs.push(ParallelCapPair {
                    c1_farad: c1,
                    c2_farad: c2,
                    total_farad: total,
                    rel_error,
                });
            }
        }

        pairs.sort_by(|a, b| {
            a.rel_error.total_cmp(&b.rel_error).then_with(|| {
                let ra = a.c1_farad / a.c2_farad;
                let rb = b.c1_farad / b.c2_farad;
                ra.total_cmp(&rb)
            })
        });

        let mut deduped: Vec<ParallelCapPair> = Vec::with_capacity(max_candidates);
        for p in pairs {
            if deduped
                .iter()
                .any(|d| ((d.total_farad - p.total_farad) / p.total_farad).abs() < 1e-12)
            {
                continue;
            }
            deduped.push(p);
            if deduped.len() >= max_candidates {
                break;
            }
        }
        Ok(deduped)
    }

    /// Liefert das beste parallele E-Reihen-Kondensatorpaar ($C_1 \parallel C_2$) für `target`.
    pub fn best_parallel_pair(&self, target: f64, max_ratio: f64) -> LspResult<ParallelCapPair> {
        let mut cands = self.parallel_pair_candidates(target, 1, max_ratio)?;
        cands.pop().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Kein gültiges paralleles E-Reihen-Paar für Zielwert {target:e} gefunden"
            ))
        })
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

    #[test]
    fn eseries_neighbors_wrap_decades_and_parallel_pairs_improve_accuracy() {
        let nb = ESeries::E12.neighbors(10.0e-6, 2).unwrap();
        assert_eq!(nb.len(), 5);
        assert_relative_eq!(nb[0], 6.8e-6, max_relative = 1e-12);
        assert_relative_eq!(nb[1], 8.2e-6, max_relative = 1e-12);
        assert_relative_eq!(nb[2], 10.0e-6, max_relative = 1e-12);
        assert_relative_eq!(nb[3], 12.0e-6, max_relative = 1e-12);
        assert_relative_eq!(nb[4], 15.0e-6, max_relative = 1e-12);

        let mut max_rel_err = 0.0_f64;
        for i in 0..100 {
            let target = 1.0e-6 * 10.0_f64.powf(i as f64 / 99.0);
            let pair = ESeries::E12.best_parallel_pair(target, 10.0).unwrap();
            assert!(pair.c1_farad >= pair.c2_farad);
            assert!(pair.c1_farad / pair.c2_farad <= 10.0 + 1e-12);
            assert_relative_eq!(
                ESeries::E12.quantize(pair.c1_farad).unwrap(),
                pair.c1_farad,
                max_relative = 1e-12
            );
            assert_relative_eq!(
                ESeries::E12.quantize(pair.c2_farad).unwrap(),
                pair.c2_farad,
                max_relative = 1e-12
            );
            assert_relative_eq!(
                pair.c1_farad + pair.c2_farad,
                pair.total_farad,
                max_relative = 1e-12
            );
            max_rel_err = max_rel_err.max(pair.rel_error);
        }
        assert!(
            max_rel_err < 0.02,
            "E12 parallel pair max_rel_err = {max_rel_err:.4}"
        );
    }
}
