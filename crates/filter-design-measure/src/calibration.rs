//! Parser and compensation for microphone calibration files (`.cal`, REW / ARTA / UMIK-1).
//!
//! ```
//! use filter_design_measure::MicCalibration;
//!
//! let cal = MicCalibration::parse_str("100 0.5\n1000 0.0\n10000 -1.0\n")?;
//! assert_eq!(cal.len(), 3);
//! assert!((cal.offset_db_at_hz(1000.0)).abs() < 1e-12);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fs;
use std::path::Path;

use filter_design::{FilterError, unwrap_phase_deg};
use filter_design_lsp::FrdCurve;

use crate::error::{MeasureError, MeasureResult};

/// Microphone calibration curve (frequency, level deviation in dB, optional phase in degrees).
#[derive(Debug, Clone, PartialEq)]
pub struct MicCalibration {
    freqs_hz: Vec<f64>,
    ln_freqs: Vec<f64>,
    offsets_db: Vec<f64>,
    phases_deg: Vec<f64>,
    unwrapped_phase_deg: Vec<f64>,
    has_phase: bool,
    sensitivity_factor_db: Option<f64>,
}

impl MicCalibration {
    /// Parses a `.cal` file in REW / ARTA / UMIK-1 format (2 or 3+ columns).
    ///
    /// Comment lines (`*`, `#`, `;`, `"`, `//`) and a leading non-numeric header are skipped;
    /// columns may be separated by whitespace, commas or semicolons. Rows are sorted by
    /// frequency and duplicate frequencies are averaged.
    ///
    /// # Arguments
    /// * `input` – full text of the calibration file.
    ///
    /// # Errors
    /// [`MeasureError::CalibrationParseError`] for malformed, inconsistent (2 vs. 3 columns)
    /// or non-finite rows; an error if fewer than two distinct points remain.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("* my mic\n100 1.0 10\n1000 2.0 20\n")?;
    /// assert_eq!(cal.len(), 2);
    /// assert!(cal.has_phase());
    /// assert!(MicCalibration::parse_str("100 1.0\n").is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parse_str(input: &str) -> MeasureResult<Self> {
        let content = input.strip_prefix('\u{feff}').unwrap_or(input);
        let mut raw: Vec<(f64, f64, f64)> = Vec::new();
        let mut expected_has_phase: Option<bool> = None;
        let mut sensitivity_factor_db: Option<f64> = None;

        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if sensitivity_factor_db.is_none()
                && let Some(sens) = parse_sens_factor_db(line)
            {
                sensitivity_factor_db = Some(sens);
                continue;
            }
            if line.starts_with('*')
                || line.starts_with('#')
                || line.starts_with(';')
                || line.starts_with('"')
                || line.starts_with("//")
            {
                continue;
            }

            let tokens: Vec<&str> = line
                .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')
                .filter(|t| !t.is_empty())
                .collect();
            if tokens.is_empty() {
                continue;
            }

            let Ok(freq_hz) = tokens[0].parse::<f64>() else {
                if raw.is_empty() {
                    continue;
                }
                return Err(MeasureError::CalibrationParseError {
                    line: line_no,
                    message: format!("Ungültige Frequenz '{}'", tokens[0]),
                });
            };
            if tokens.len() < 2 {
                return Err(MeasureError::CalibrationParseError {
                    line: line_no,
                    message: "Mindestens zwei Spalten (Frequenz, Offset-dB) erwartet".to_owned(),
                });
            }
            let row_has_phase = tokens.len() >= 3;
            match expected_has_phase {
                Some(prev) if prev != row_has_phase => {
                    return Err(MeasureError::CalibrationParseError {
                        line: line_no,
                        message: "Inkonsistente Spaltenanzahl (2 vs. 3 Spalten)".to_owned(),
                    });
                }
                None => expected_has_phase = Some(row_has_phase),
                Some(_) => {}
            }

            let offset_db =
                tokens[1]
                    .parse::<f64>()
                    .map_err(|_| MeasureError::CalibrationParseError {
                        line: line_no,
                        message: format!("Ungültiger Pegel-Offset '{}'", tokens[1]),
                    })?;
            let phase_deg = if row_has_phase {
                tokens[2]
                    .parse::<f64>()
                    .map_err(|_| MeasureError::CalibrationParseError {
                        line: line_no,
                        message: format!("Ungültiger Phasenwert '{}'", tokens[2]),
                    })?
            } else {
                0.0
            };

            if !freq_hz.is_finite() || freq_hz <= 0.0 {
                return Err(MeasureError::CalibrationParseError {
                    line: line_no,
                    message: format!("Frequenz muss endlich und > 0 sein (gefunden: {freq_hz})"),
                });
            }
            if !offset_db.is_finite() || !phase_deg.is_finite() {
                return Err(MeasureError::CalibrationParseError {
                    line: line_no,
                    message: "Offset und Phase müssen endlich sein".to_owned(),
                });
            }
            raw.push((freq_hz, offset_db, phase_deg));
        }

        if raw.len() < 2 {
            return Err(FilterError::InvalidGridSize {
                count: raw.len(),
                min: 2,
            }
            .into());
        }

        raw.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut freqs_hz = Vec::with_capacity(raw.len());
        let mut offsets_db = Vec::with_capacity(raw.len());
        let mut phases_deg = Vec::with_capacity(raw.len());

        let mut i = 0usize;
        while i < raw.len() {
            let f_ref = raw[i].0;
            let mut f_sum = raw[i].0;
            let mut o_sum = raw[i].1;
            let mut p_sum = raw[i].2;
            let mut count = 1usize;
            while i + count < raw.len() && (raw[i + count].0 - f_ref).abs() <= 1e-12 * f_ref {
                f_sum += raw[i + count].0;
                o_sum += raw[i + count].1;
                p_sum += raw[i + count].2;
                count += 1;
            }
            let inv = 1.0 / (count as f64);
            freqs_hz.push(f_sum * inv);
            offsets_db.push(o_sum * inv);
            phases_deg.push(p_sum * inv);
            i += count;
        }

        if freqs_hz.len() < 2 {
            return Err(FilterError::InvalidGridSize {
                count: freqs_hz.len(),
                min: 2,
            }
            .into());
        }

        let ln_freqs = freqs_hz.iter().map(|&f| f.ln()).collect();
        let mut unwrapped_phase_deg = phases_deg.clone();
        unwrap_phase_deg(&mut unwrapped_phase_deg);

        Ok(Self {
            freqs_hz,
            ln_freqs,
            offsets_db,
            phases_deg,
            unwrapped_phase_deg,
            has_phase: expected_has_phase.unwrap_or(false),
            sensitivity_factor_db,
        })
    }

    /// Reads a `.cal` file from the file system.
    ///
    /// # Arguments
    /// * `path` – path of the calibration file.
    ///
    /// # Errors
    /// [`MeasureError::IoError`] if the file cannot be read, otherwise the errors of
    /// [`MicCalibration::parse_str`].
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let path = std::env::temp_dir().join("fdm_doc_mic.cal");
    /// std::fs::write(&path, "100 0.0\n1000 1.0\n")?;
    /// let cal = MicCalibration::read_file(&path)?;
    /// assert_eq!(cal.freqs_hz(), &[100.0, 1000.0]);
    /// # std::fs::remove_file(&path).ok();
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_file(path: impl AsRef<Path>) -> MeasureResult<Self> {
        let content = fs::read_to_string(path).map_err(|e| MeasureError::IoError(e.to_string()))?;
        Self::parse_str(&content)
    }

    /// Number of calibration points.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0\n200 1\n300 2\n")?;
    /// assert_eq!(cal.len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn len(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Returns `true` if the calibration holds no points.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0\n200 1\n")?;
    /// assert!(!cal.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.freqs_hz.is_empty()
    }

    /// Frequencies in $\text{Hz}$ (ascending).
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("1000 1\n100 0\n")?;
    /// assert_eq!(cal.freqs_hz(), &[100.0, 1000.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Microphone level deviations in $\text{dB}$.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0.5\n1000 -0.5\n")?;
    /// assert_eq!(cal.offsets_db(), &[0.5, -0.5]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn offsets_db(&self) -> &[f64] {
        &self.offsets_db
    }

    /// Stored phase deviations in degrees ($^\circ$); zeros if the file had no phase column.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0 5\n1000 0 15\n")?;
    /// assert_eq!(cal.phases_deg(), &[5.0, 15.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn phases_deg(&self) -> &[f64] {
        &self.phases_deg
    }

    /// Returns `true` if the calibration file contained a phase column.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// assert!(!MicCalibration::parse_str("100 0\n200 1\n")?.has_phase());
    /// assert!(MicCalibration::parse_str("100 0 1\n200 1 2\n")?.has_phase());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn has_phase(&self) -> bool {
        self.has_phase
    }

    /// Optional sensitivity factor from the header of a UMIK-1 `.cal` file in $\text{dB}$.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0\n200 1\n")?;
    /// assert_eq!(cal.sensitivity_factor_db(), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn sensitivity_factor_db(&self) -> Option<f64> {
        self.sensitivity_factor_db
    }

    /// Covered frequency range `(f_min_hz, f_max_hz)`.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("20 0\n20000 1\n")?;
    /// assert_eq!(cal.freq_range_hz(), (20.0, 20000.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn freq_range_hz(&self) -> (f64, f64) {
        (self.freqs_hz[0], self.freqs_hz[self.freqs_hz.len() - 1])
    }

    /// Log-frequency interpolated level offset in $\text{dB}$ (clamped at the edges).
    ///
    /// # Arguments
    /// * `freq_hz` – query frequency in Hz.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0\n10000 4\n")?;
    /// // 1 kHz is the geometric mean of 100 Hz and 10 kHz.
    /// assert!((cal.offset_db_at_hz(1000.0) - 2.0).abs() < 1e-9);
    /// assert_eq!(cal.offset_db_at_hz(1.0), 0.0); // clamped
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn offset_db_at_hz(&self, freq_hz: f64) -> f64 {
        interpolate_log(&self.ln_freqs, &self.offsets_db, freq_hz)
    }

    /// Log-frequency interpolated phase deviation in degrees ($^\circ$, clamped at the edges).
    ///
    /// # Arguments
    /// * `freq_hz` – query frequency in Hz.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 0 0\n10000 0 20\n")?;
    /// assert!((cal.phase_deg_at_hz(1000.0) - 10.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_deg_at_hz(&self, freq_hz: f64) -> f64 {
        interpolate_log(&self.ln_freqs, &self.unwrapped_phase_deg, freq_hz)
    }

    /// Compensates a raw `.frd` measurement by subtracting the microphone offset
    /// (`spl_true = spl_raw - cal_db`, `phase_true = phase_raw - cal_phase`).
    ///
    /// # Arguments
    /// * `raw` – uncalibrated measured response.
    ///
    /// # Returns
    /// A new [`FrdCurve`] on the same frequency grid.
    ///
    /// # Errors
    /// Propagates curve-construction errors as [`MeasureError`].
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::FrdCurve;
    /// use filter_design_measure::MicCalibration;
    ///
    /// let cal = MicCalibration::parse_str("100 1.0\n1000 1.0\n")?;
    /// let raw = FrdCurve::new(vec![100.0, 1000.0], vec![90.0, 91.0], None)?;
    /// let fixed = cal.compensate_frd(&raw)?;
    /// assert!((fixed.spl_db()[0] - 89.0).abs() < 1e-9);
    /// assert!((fixed.spl_db()[1] - 90.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compensate_frd(&self, raw: &FrdCurve) -> MeasureResult<FrdCurve> {
        let freqs = raw.freqs_hz().to_vec();
        let spl_db: Vec<f64> = freqs
            .iter()
            .zip(raw.spl_db())
            .map(|(&f, &s)| s - self.offset_db_at_hz(f))
            .collect();
        let phase_deg = if raw.has_measured_phase() {
            Some(
                freqs
                    .iter()
                    .zip(raw.unwrapped_phase_deg())
                    .map(|(&f, &p)| p - self.phase_deg_at_hz(f))
                    .collect(),
            )
        } else {
            None
        };
        Ok(FrdCurve::new(freqs, spl_db, phase_deg)?)
    }
}

fn parse_sens_factor_db(line: &str) -> Option<f64> {
    let lower = line.to_ascii_lowercase();
    let idx = lower.find("sens factor")?;
    let rest = &line[idx..];
    let eq = rest.find('=')?;
    let after_eq = rest[eq + 1..].trim_start();
    let end = after_eq
        .find(|c: char| !(c.is_ascii_digit() || c == '-' || c == '+' || c == '.'))
        .unwrap_or(after_eq.len());
    after_eq[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}

fn interpolate_log(ln_freqs: &[f64], values: &[f64], freq_hz: f64) -> f64 {
    let n = ln_freqs.len();
    if freq_hz <= 0.0 || !freq_hz.is_finite() {
        return values[0];
    }
    let u = freq_hz.ln();
    if u <= ln_freqs[0] {
        return values[0];
    }
    if u >= ln_freqs[n - 1] {
        return values[n - 1];
    }
    let idx = ln_freqs.partition_point(|&x| x < u);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    if i0 == i1 {
        return values[i0];
    }
    let frac = (u - ln_freqs[i0]) / (ln_freqs[i1] - ln_freqs[i0]);
    values[i0] + frac * (values[i1] - values[i0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cal_parse_umik_and_compensate_frd() {
        let cal_text = "\u{feff}\"Sens Factor = -1.25dB, SERNO: 7000123\"\n\
* UMIK-1 Calibration\n\
20.0 -1.5 5.0\n\
1000.0 0.0 0.0\n\
10000.0 2.0 -10.0\n";
        let cal = MicCalibration::parse_str(cal_text).unwrap();
        assert_eq!(cal.len(), 3);
        assert!(cal.has_phase());
        assert_eq!(cal.sensitivity_factor_db(), Some(-1.25));
        assert!((cal.offset_db_at_hz(1_000.0) - 0.0).abs() < 1e-12);
        assert!((cal.offset_db_at_hz(10_000.0) - 2.0).abs() < 1e-12);

        let raw = FrdCurve::new(
            vec![20.0, 1_000.0, 10_000.0],
            vec![88.5, 90.0, 92.0],
            Some(vec![15.0, 0.0, -25.0]),
        )
        .unwrap();
        let comp = cal.compensate_frd(&raw).unwrap();
        for &f in &[20.0, 1_000.0, 10_000.0] {
            assert!((comp.spl_db_at_hz(f) - 90.0).abs() < 1e-9);
        }
        assert!((comp.phase_deg_at_hz(20.0) - 10.0).abs() < 1e-9);
        assert!((comp.phase_deg_at_hz(10_000.0) - (-15.0)).abs() < 1e-9);

        // 2-column file + error case.
        let cal_2 = MicCalibration::parse_str("100 0.5\n1000 -0.5\n").unwrap();
        assert!(!cal_2.has_phase());
        assert!(matches!(
            MicCalibration::parse_str("100 0.5\nbad -0.5\n"),
            Err(MeasureError::CalibrationParseError { line: 2, .. })
        ));
    }
}
