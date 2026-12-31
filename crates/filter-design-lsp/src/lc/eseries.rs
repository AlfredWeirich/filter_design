//! IEC 60063 preferred-number series (`E6` to `E96`) for quantizing components of real LC filters.

use crate::error::{LspError, LspResult};

/// Official IEC 60063 E6 mantissas (tolerance $\pm 20\,\%$).
const E6_MANTISSAS: [f64; 6] = [1.0, 1.5, 2.2, 3.3, 4.7, 6.8];

/// Official IEC 60063 E12 mantissas (tolerance $\pm 10\,\%$).
const E12_MANTISSAS: [f64; 12] = [
    1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2,
];

/// Official IEC 60063 E24 mantissas (tolerance $\pm 5\,\%$).
const E24_MANTISSAS: [f64; 24] = [
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6,
    6.2, 6.8, 7.5, 8.2, 9.1,
];

/// Official IEC 60063 E48 mantissas (tolerance $\pm 2\,\%$).
const E48_MANTISSAS: [f64; 48] = [
    1.00, 1.05, 1.10, 1.15, 1.21, 1.27, 1.33, 1.40, 1.47, 1.54, 1.62, 1.69, 1.78, 1.87, 1.96, 2.05,
    2.15, 2.26, 2.37, 2.49, 2.61, 2.74, 2.87, 3.01, 3.16, 3.32, 3.48, 3.65, 3.83, 4.02, 4.22, 4.42,
    4.64, 4.87, 5.11, 5.36, 5.62, 5.90, 6.19, 6.49, 6.81, 7.15, 7.50, 7.87, 8.25, 8.66, 9.09, 9.53,
];

/// Official IEC 60063 E96 mantissas (tolerance $\pm 1\,\%$).
const E96_MANTISSAS: [f64; 96] = [
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
    1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74, 1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
    2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
    4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49, 5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
    6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76,
];

/// Standardized IEC 60063 preferred-number series for component values.
///
/// # Examples
/// ```
/// use filter_design_lsp::ESeries;
///
/// let q = ESeries::E24.quantize(1.04e-6)?;
/// assert!((q - 1.0e-6).abs() < 1e-18);
/// assert_eq!(ESeries::E96.mantissas().len(), 96);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ESeries {
    /// 6 values per decade ($\pm 20\,\%$ tolerance).
    E6,
    /// 12 values per decade ($\pm 10\,\%$ tolerance).
    E12,
    /// 24 values per decade ($\pm 5\,\%$ tolerance).
    E24,
    /// 48 values per decade ($\pm 2\,\%$ tolerance).
    E48,
    /// 96 values per decade ($\pm 1\,\%$ tolerance).
    E96,
}

/// Parallel connection of two capacitors from the same E-series
/// ($C_{\text{tot}} = C_1 + C_2$) for a more precise approximation of a target value.
///
/// # Examples
/// ```
/// use filter_design_lsp::ESeries;
///
/// let pair = ESeries::E12.best_parallel_pair(10.0e-6, 10.0)?;
/// assert!(pair.c1_farad >= pair.c2_farad);
/// assert!((pair.c1_farad + pair.c2_farad - pair.total_farad).abs() < 1e-18);
/// assert!(pair.rel_error < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParallelCapPair {
    /// Larger capacitor value $C_1 \ge C_2$ in farad (exact E-series value).
    pub c1_farad: f64,
    /// Smaller capacitor value $C_2$ in farad (exact E-series value).
    pub c2_farad: f64,
    /// Exact total capacitance $C_1 + C_2$ in farad.
    pub total_farad: f64,
    /// Relative error $|C_{\text{tot}} - C_{\text{target}}| / C_{\text{target}}$ (non-negative).
    pub rel_error: f64,
}

impl ESeries {
    /// Returns the normalized mantissas in the interval `[1.0, 10.0)`.
    ///
    /// # Returns
    /// A static, ascending slice with 6, 12, 24, 48 or 96 entries depending on the series.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::ESeries;
    ///
    /// let m = ESeries::E12.mantissas();
    /// assert_eq!(m.len(), 12);
    /// assert_eq!(m[0], 1.0);
    /// assert_eq!(m[11], 8.2);
    /// ```
    pub fn mantissas(&self) -> &'static [f64] {
        match self {
            Self::E6 => &E6_MANTISSAS,
            Self::E12 => &E12_MANTISSAS,
            Self::E24 => &E24_MANTISSAS,
            Self::E48 => &E48_MANTISSAS,
            Self::E96 => &E96_MANTISSAS,
        }
    }

    /// Nominal tolerance of the series as a relative fraction (e.g. `0.05` for $\pm 5\,\%$).
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::ESeries;
    ///
    /// assert_eq!(ESeries::E24.nominal_tolerance(), 0.05);
    /// assert_eq!(ESeries::E96.nominal_tolerance(), 0.01);
    /// ```
    pub fn nominal_tolerance(&self) -> f64 {
        match self {
            Self::E6 => 0.20,
            Self::E12 => 0.10,
            Self::E24 => 0.05,
            Self::E48 => 0.02,
            Self::E96 => 0.01,
        }
    }

    /// Rounds a positive component value geometrically (in log space) to the nearest standard
    /// value of this series, across decade boundaries.
    ///
    /// # Arguments
    /// * `value` – the component value to round; must be finite and $> 0$.
    ///
    /// # Returns
    /// The nearest exact E-series value.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `value`
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::ESeries;
    ///
    /// assert!((ESeries::E12.quantize(4.6e-3)? - 4.7e-3).abs() < 1e-15);
    /// // Decade wrap: 9.9 µF → 10 µF.
    /// assert!((ESeries::E24.quantize(9.9e-6)? - 10.0e-6).abs() < 1e-15);
    /// assert!(ESeries::E12.quantize(-1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantize(&self, value: f64) -> LspResult<f64> {
        let g_idx = self.nearest_global_index(value)?;
        Ok(self.value_at_global_index(g_idx))
    }

    /// Returns the global grid index of the E-series value nearest to `value`.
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

        // The starting candidate is 1.0 of the next decade (mantissa 10.0).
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

    /// Computes the exact standard value for the global grid index `g_idx` (across decades).
    fn value_at_global_index(&self, g_idx: i32) -> f64 {
        let mantissas = self.mantissas();
        let m_len = mantissas.len() as i32;
        let exp10 = g_idx.div_euclid(m_len);
        let m_idx = g_idx.rem_euclid(m_len) as usize;
        mantissas[m_idx] * 10.0_f64.powi(exp10)
    }

    /// Returns the sorted neighbouring standard values around the one nearest to `value`
    /// (`2 * radius + 1` entries in total, including decade transitions).
    ///
    /// # Arguments
    /// * `value` – the reference component value; must be finite and $> 0$.
    /// * `radius` – number of series values to include on each side of the nearest one.
    ///
    /// # Returns
    /// An ascending vector centred on the nearest standard value.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `value`
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::ESeries;
    ///
    /// let nb = ESeries::E12.neighbors(10.0e-6, 2)?;
    /// assert_eq!(nb.len(), 5);
    /// assert!((nb[0] - 6.8e-6).abs() < 1e-15);
    /// assert!((nb[2] - 10.0e-6).abs() < 1e-15);
    /// assert!((nb[4] - 15.0e-6).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Searches the best parallel E-series capacitor pairs ($C_1 \parallel C_2$, $C_1 \ge C_2$)
    /// approximating `target`, with a ratio $C_1 / C_2$ of at most `max_ratio`.
    ///
    /// # Arguments
    /// * `target` – desired total capacitance in farad; must be finite and $> 0$.
    /// * `max_candidates` – maximum number of pairs to return; must be $\ge 1$.
    /// * `max_ratio` – maximum allowed $C_1 / C_2$; must be finite and $\ge 1$.
    ///
    /// # Returns
    /// Up to `max_candidates` pairs sorted by ascending relative error (ties broken by the
    /// smaller ratio), with duplicate totals removed.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `target`,
    /// `max_ratio` or `max_candidates` is out of range.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::ESeries;
    ///
    /// let pairs = ESeries::E12.parallel_pair_candidates(10.0e-6, 3, 10.0)?;
    /// assert!(!pairs.is_empty() && pairs.len() <= 3);
    /// assert!(pairs.windows(2).all(|w| w[0].rel_error <= w[1].rel_error));
    /// assert!(ESeries::E12.parallel_pair_candidates(10.0e-6, 0, 10.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Returns the best parallel E-series capacitor pair ($C_1 \parallel C_2$) for `target`.
    ///
    /// # Arguments
    /// * `target` – desired total capacitance in farad; must be finite and $> 0$.
    /// * `max_ratio` – maximum allowed $C_1 / C_2$; must be finite and $\ge 1$.
    ///
    /// # Returns
    /// The pair with the smallest relative error.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for invalid
    /// arguments, or [`LspError::SynthesisFailed`] if no
    /// pair could be found.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::ESeries;
    ///
    /// let pair = ESeries::E12.best_parallel_pair(10.0e-6, 10.0)?;
    /// assert!(pair.c1_farad / pair.c2_farad <= 10.0 + 1e-12);
    /// assert!(ESeries::E12.best_parallel_pair(-1.0, 10.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

            // Decade transition: 9.9 uF -> 10.0 uF
            assert_relative_eq!(series.quantize(9.9e-6).unwrap(), 10.0e-6, max_relative = 1e-12);
        }

        // Maximum relative rounding error for E12 <= ~11 %, E96 <= ~1.3 %.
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
