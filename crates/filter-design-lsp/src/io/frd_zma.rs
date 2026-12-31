//! Parser, Writer, logarithmische Interpolation und minimalphasige Phasenrekonstruktion
//! für `.frd`- (SPL + Phase) und `.zma`-Messdateien (Impedanz + Phase), kompatibel zu
//! REW, ARTA und VituixCAD.

use core::f64::consts::{LN_10, PI};
use core::fmt;
use core::str::FromStr;
use std::fs;
use std::path::Path;

use filter_design::{FilterError, mag_to_db, unwrap_phase_deg};
use num_complex::Complex64;

use crate::error::{LspError, LspResult};

/// Gemessene komplexe Impedanz bei einer einzelnen Frequenz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpedanceMeasurement {
    /// Messfrequenz in $\text{Hz}$ ($> 0$).
    pub freq_hz: f64,
    /// Komplexe Impedanz in $\Omega$.
    pub z: Complex64,
}

/// Einzelner Stützpunkt einer `.frd`-Frequenzgangkurve (Schalldruckpegel + Phase).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrdPoint {
    /// Messfrequenz in $\text{Hz}$ ($> 0$).
    pub freq_hz: f64,
    /// Schalldruckpegel in $\text{dB SPL}$.
    pub spl_db: f64,
    /// Phase in Grad ($^\circ$).
    pub phase_deg: f64,
}

/// Einzelner Stützpunkt einer `.zma`-Impedanzkurve (Betrag + Phase).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZmaPoint {
    /// Messfrequenz in $\text{Hz}$ ($> 0$).
    pub freq_hz: f64,
    /// Impedanzbetrag $|Z|$ in $\Omega$ ($> 0$).
    pub z_mag_ohm: f64,
    /// Impedanzphase $\angle Z$ in Grad ($^\circ$).
    pub phase_deg: f64,
}

/// Rekonstruiert den minimalphasigen Phasengang in Grad ($^\circ$) aus einem gegebenen
/// Betragsfrequenzgang `mag_db` auf streng steigenden Frequenzen `freqs_hz`.
///
/// Verwendet Bodes nichtsinguläres kontinuierliches Log-Frequenz-Hilbert-Integral
/// $$\phi(u_0) = \frac{1}{\pi} \int_{-\infty}^{\infty} \frac{L(u) - L(u_0)}{\sinh(u - u_0)}\,du$$
/// mit $u = \ln f$, $L(u) = \text{mag\_db} \cdot \frac{\ln 10}{20}$ und linearer
/// Steigungs-Extrapolation außerhalb des Messbereichs.
pub fn reconstruct_minimum_phase_deg(freqs_hz: &[f64], mag_db: &[f64]) -> LspResult<Vec<f64>> {
    if freqs_hz.len() != mag_db.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: freqs_hz.len(),
            actual: mag_db.len(),
        }
        .into());
    }
    let n = freqs_hz.len();
    if n < 2 {
        return Err(FilterError::InvalidGridSize { count: n, min: 2 }.into());
    }

    let mut u = Vec::with_capacity(n);
    let mut l_neper = Vec::with_capacity(n);
    let db_to_neper = LN_10 / 20.0;
    for i in 0..n {
        let f = freqs_hz[i];
        let m = mag_db[i];
        if !f.is_finite() || f <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(f).into());
        }
        if i > 0 && f <= freqs_hz[i - 1] {
            return Err(LspError::SynthesisFailed(
                "Frequenzen müssen für die Minimalphasen-Rekonstruktion streng steigend sein"
                    .to_owned(),
            ));
        }
        if !m.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "mag_db",
                value: m,
            });
        }
        u.push(f.ln());
        l_neper.push(m * db_to_neper);
    }

    let u_min = u[0];
    let u_max = u[n - 1];
    let span = u_max - u_min;
    let delta_tail = 0.15_f64.min(0.25 * span);

    let mut lo_end = 1usize;
    while lo_end + 1 < n && u[lo_end] - u_min < delta_tail {
        lo_end += 1;
    }
    let slope_lo = ((l_neper[lo_end] - l_neper[0]) / (u[lo_end] - u[0])).clamp(-12.0, 12.0);

    let mut hi_start = n - 2;
    while hi_start > 0 && u_max - u[hi_start] < delta_tail {
        hi_start -= 1;
    }
    let slope_hi = ((l_neper[n - 1] - l_neper[hi_start]) / (u[n - 1] - u[hi_start]))
        .clamp(-12.0, 12.0);

    const DU: f64 = 0.025;
    const W: usize = 800; // V_max = 20.0 (e^20 ≈ 4.85e8)
    const H: f64 = 0.0125;
    const PAD: f64 = 20.05;

    let t_start = u_min - PAD;
    let t_end = u_max + PAD;
    let m_table = ((t_end - t_start) / H).ceil() as usize + 1;
    let mut table = Vec::with_capacity(m_table);

    let mut seg = 0usize;
    for j in 0..m_table {
        let uj = t_start + (j as f64) * H;
        let val = if uj <= u_min {
            l_neper[0] + slope_lo * (uj - u_min)
        } else if uj >= u_max {
            l_neper[n - 1] + slope_hi * (uj - u_max)
        } else {
            while seg + 1 < n - 1 && u[seg + 1] < uj {
                seg += 1;
            }
            let frac = (uj - u[seg]) / (u[seg + 1] - u[seg]);
            l_neper[seg] + frac * (l_neper[seg + 1] - l_neper[seg])
        };
        table.push(val);
    }

    let inv_h = 1.0 / H;
    let max_idx = m_table - 1;
    let sample_table = |ux: f64| -> f64 {
        let pos = ((ux - t_start) * inv_h).clamp(0.0, (max_idx - 1) as f64);
        let idx = pos as usize;
        let frac = pos - (idx as f64);
        table[idx] + frac * (table[idx + 1] - table[idx])
    };

    let mut inv_sinh = Vec::with_capacity(W);
    for k in 1..=W {
        inv_sinh.push(1.0 / ((k as f64) * DU).sinh());
    }

    let scale = DU / PI;
    let mut phases_deg = Vec::with_capacity(n);
    for &u0 in &u {
        let deriv = (sample_table(u0 + DU) - sample_table(u0 - DU)) / (2.0 * DU);
        let mut acc = deriv;
        for (idx, &w_inv) in inv_sinh.iter().enumerate() {
            let v = ((idx + 1) as f64) * DU;
            acc += (sample_table(u0 + v) - sample_table(u0 - v)) * w_inv;
        }
        phases_deg.push((scale * acc).to_degrees());
    }

    Ok(phases_deg)
}

/// Ergebnis des gemeinsamen 2-/3-Spalten-Parsers für `.frd`- und `.zma`-Dateien.
struct ParsedCurveData {
    freqs_hz: Vec<f64>,
    mags: Vec<f64>,
    phases_deg: Vec<f64>,
    has_measured_phase: bool,
}

fn parse_measurement_text(input: &str, positive_mag: bool) -> LspResult<ParsedCurveData> {
    let trimmed_bom = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut raw: Vec<(f64, f64, f64)> = Vec::new();
    let mut expected_has_phase: Option<bool> = None;

    for (line_idx, raw_line) in trimmed_bom.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with('*')
            || line.starts_with('#')
            || line.starts_with(';')
            || line.starts_with('!')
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
                // Textuelle Kopfzeile vor den eigentlichen Messwerten überspringen.
                continue;
            }
            return Err(LspError::MeasurementParseError {
                line: line_no,
                message: format!("Ungültige Frequenz '{}'", tokens[0]),
            });
        };

        if tokens.len() < 2 {
            return Err(LspError::MeasurementParseError {
                line: line_no,
                message: "Mindestens zwei Spalten (Frequenz, Betrag) erwartet".to_owned(),
            });
        }

        let row_has_phase = tokens.len() >= 3;
        match expected_has_phase {
            Some(prev) if prev != row_has_phase => {
                return Err(LspError::MeasurementParseError {
                    line: line_no,
                    message: "Inkonsistente Spaltenanzahl zwischen Zeilen mit und ohne Phase"
                        .to_owned(),
                });
            }
            None => expected_has_phase = Some(row_has_phase),
            Some(_) => {}
        }

        let mag = tokens[1]
            .parse::<f64>()
            .map_err(|_| LspError::MeasurementParseError {
                line: line_no,
                message: format!("Ungültiger Betragswert '{}'", tokens[1]),
            })?;
        let phase_deg = if row_has_phase {
            tokens[2]
                .parse::<f64>()
                .map_err(|_| LspError::MeasurementParseError {
                    line: line_no,
                    message: format!("Ungültiger Phasenwert '{}'", tokens[2]),
                })?
        } else {
            0.0
        };

        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(LspError::MeasurementParseError {
                line: line_no,
                message: format!("Frequenz muss endlich und > 0 sein (gefunden: {freq_hz})"),
            });
        }
        if !mag.is_finite() || (positive_mag && mag <= 0.0) {
            return Err(LspError::MeasurementParseError {
                line: line_no,
                message: if positive_mag {
                    format!("Impedanzbetrag muss endlich und > 0 sein (gefunden: {mag})")
                } else {
                    format!("Pegelwert muss endlich sein (gefunden: {mag})")
                },
            });
        }
        if !phase_deg.is_finite() {
            return Err(LspError::MeasurementParseError {
                line: line_no,
                message: format!("Phasenwert muss endlich sein (gefunden: {phase_deg})"),
            });
        }

        raw.push((freq_hz, mag, phase_deg));
    }

    let has_measured_phase = expected_has_phase.unwrap_or(false);
    normalize_sorted_curve(raw, has_measured_phase)
}

fn normalize_sorted_curve(
    mut raw: Vec<(f64, f64, f64)>,
    has_measured_phase: bool,
) -> LspResult<ParsedCurveData> {
    if raw.len() < 2 {
        return Err(FilterError::InvalidGridSize {
            count: raw.len(),
            min: 2,
        }
        .into());
    }

    raw.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut freqs_hz = Vec::with_capacity(raw.len());
    let mut mags = Vec::with_capacity(raw.len());
    let mut phases_deg = Vec::with_capacity(raw.len());

    let mut i = 0usize;
    while i < raw.len() {
        let f_ref = raw[i].0;
        let mut f_sum = raw[i].0;
        let mut m_sum = raw[i].1;
        let mut p_sum = raw[i].2;
        let mut count = 1usize;
        while i + count < raw.len() && (raw[i + count].0 - f_ref).abs() <= 1e-12 * f_ref {
            f_sum += raw[i + count].0;
            m_sum += raw[i + count].1;
            p_sum += raw[i + count].2;
            count += 1;
        }
        let inv = 1.0 / (count as f64);
        freqs_hz.push(f_sum * inv);
        mags.push(m_sum * inv);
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

    Ok(ParsedCurveData {
        freqs_hz,
        mags,
        phases_deg,
        has_measured_phase,
    })
}

fn build_unwrapped_and_ln(
    freqs_hz: &[f64],
    phases_deg: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let ln_freqs: Vec<f64> = freqs_hz.iter().map(|&f| f.ln()).collect();
    let mut unwrapped_phase_deg = phases_deg.to_vec();
    unwrap_phase_deg(&mut unwrapped_phase_deg);
    (ln_freqs, unwrapped_phase_deg)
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

/// Gemessene oder simulierte akustische Frequenzgangkurve (`.frd`: Frequenz, SPL in dB, Phase in Grad).
///
/// Speichert zusätzlich die entfaltete Phase (`unwrapped_phase_deg`), damit die logarithmische
/// Interpolation über `±180°`-Phasensprünge hinweg stetig bleibt.
#[derive(Debug, Clone, PartialEq)]
pub struct FrdCurve {
    freqs_hz: Vec<f64>,
    ln_freqs: Vec<f64>,
    spl_db: Vec<f64>,
    phase_deg: Vec<f64>,
    unwrapped_phase_deg: Vec<f64>,
    has_measured_phase: bool,
}

impl FrdCurve {
    /// Erzeugt eine validierte `.frd`-Kurve aus parallelen Vektoren.
    ///
    /// Bei `phase_deg = None` wird `has_measured_phase = false` gesetzt und die Phase mit `0°`
    /// vorbelegt (zur anschließenden Rekonstruktion über [`Self::with_minimum_phase`]).
    pub fn new(
        freqs_hz: Vec<f64>,
        spl_db: Vec<f64>,
        phase_deg: Option<Vec<f64>>,
    ) -> LspResult<Self> {
        if freqs_hz.len() != spl_db.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: freqs_hz.len(),
                actual: spl_db.len(),
            }
            .into());
        }
        let has_measured_phase = phase_deg.is_some();
        let phases = match phase_deg {
            Some(p) => {
                if p.len() != freqs_hz.len() {
                    return Err(FilterError::BufferLengthMismatch {
                        expected: freqs_hz.len(),
                        actual: p.len(),
                    }
                    .into());
                }
                p
            }
            None => vec![0.0; freqs_hz.len()],
        };

        let mut raw = Vec::with_capacity(freqs_hz.len());
        for i in 0..freqs_hz.len() {
            let f = freqs_hz[i];
            let s = spl_db[i];
            let p = phases[i];
            if !f.is_finite() || f <= 0.0 {
                return Err(FilterError::InvalidAnalogFrequency(f).into());
            }
            if !s.is_finite() {
                return Err(LspError::InvalidComponentValue {
                    name: "spl_db",
                    value: s,
                });
            }
            if !p.is_finite() {
                return Err(LspError::InvalidComponentValue {
                    name: "phase_deg",
                    value: p,
                });
            }
            raw.push((f, s, p));
        }

        let parsed = normalize_sorted_curve(raw, has_measured_phase)?;
        let (ln_freqs, unwrapped_phase_deg) =
            build_unwrapped_and_ln(&parsed.freqs_hz, &parsed.phases_deg);
        Ok(Self {
            freqs_hz: parsed.freqs_hz,
            ln_freqs,
            spl_db: parsed.mags,
            phase_deg: parsed.phases_deg,
            unwrapped_phase_deg,
            has_measured_phase: parsed.has_measured_phase,
        })
    }

    /// Erzeugt eine `.frd`-Kurve aus einer Liste von [`FrdPoint`]-Stützstellen.
    pub fn from_points(points: &[FrdPoint]) -> LspResult<Self> {
        let mut freqs = Vec::with_capacity(points.len());
        let mut spl = Vec::with_capacity(points.len());
        let mut phase = Vec::with_capacity(points.len());
        for p in points {
            freqs.push(p.freq_hz);
            spl.push(p.spl_db);
            phase.push(p.phase_deg);
        }
        Self::new(freqs, spl, Some(phase))
    }

    /// Parst einen `.frd`-Text (REW / ARTA / VituixCAD, 2 oder 3+ Spalten).
    pub fn parse_str(input: &str) -> LspResult<Self> {
        let parsed = parse_measurement_text(input, false)?;
        let (ln_freqs, unwrapped_phase_deg) =
            build_unwrapped_and_ln(&parsed.freqs_hz, &parsed.phases_deg);
        Ok(Self {
            freqs_hz: parsed.freqs_hz,
            ln_freqs,
            spl_db: parsed.mags,
            phase_deg: parsed.phases_deg,
            unwrapped_phase_deg,
            has_measured_phase: parsed.has_measured_phase,
        })
    }

    /// Parst einen `.frd`-Text und rekonstruiert die Minimalphase, falls keine Phasenspalte
    /// vorhanden ist.
    pub fn parse_str_with_min_phase_fallback(input: &str) -> LspResult<Self> {
        let curve = Self::parse_str(input)?;
        if curve.has_measured_phase {
            Ok(curve)
        } else {
            curve.with_minimum_phase()
        }
    }

    /// Liest eine `.frd`-Datei vom Dateisystem ein.
    pub fn read_file(path: impl AsRef<Path>) -> LspResult<Self> {
        let content = fs::read_to_string(path).map_err(|e| LspError::IoError(e.to_string()))?;
        Self::parse_str(&content)
    }

    /// Schreibt diese `.frd`-Kurve im portablen 3-Spalten-Textformat in eine Datei.
    pub fn write_file(&self, path: impl AsRef<Path>) -> LspResult<()> {
        fs::write(path, self.to_frd_string()).map_err(|e| LspError::IoError(e.to_string()))
    }

    /// Serialisiert diese Kurve in einen `.frd`-Text (kompatibel zu REW / ARTA / VituixCAD).
    pub fn to_frd_string(&self) -> String {
        let mut out = String::with_capacity(self.freqs_hz.len() * 42 + 64);
        out.push_str("* Freq(Hz)\tSPL(dB)\tPhase(deg)\n");
        for i in 0..self.freqs_hz.len() {
            use core::fmt::Write as _;
            let _ = writeln!(
                out,
                "{:.6}\t{:.6}\t{:.6}",
                self.freqs_hz[i], self.spl_db[i], self.phase_deg[i]
            );
        }
        out
    }

    /// Anzahl der Stützstellen.
    #[inline]
    pub fn len(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Gibt `true` zurück, wenn keine Stützstellen enthalten sind.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.freqs_hz.is_empty()
    }

    /// Sortierte Frequenzen in $\text{Hz}$.
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Schalldruckpegel in $\text{dB SPL}$.
    #[inline]
    pub fn spl_db(&self) -> &[f64] {
        &self.spl_db
    }

    /// Gespeicherte (ggf. gewrappte) Phasenwerte in Grad ($^\circ$).
    #[inline]
    pub fn phase_deg(&self) -> &[f64] {
        &self.phase_deg
    }

    /// Entfaltete Phasenwerte in Grad ($^\circ$).
    #[inline]
    pub fn unwrapped_phase_deg(&self) -> &[f64] {
        &self.unwrapped_phase_deg
    }

    /// Gibt `true` zurück, wenn echte Phasenmesswerte vorlagen (bzw. rekonstruiert wurden).
    #[inline]
    pub fn has_measured_phase(&self) -> bool {
        self.has_measured_phase
    }

    /// Abgedeckter Frequenzbereich `(f_min_hz, f_max_hz)`.
    #[inline]
    pub fn freq_range_hz(&self) -> (f64, f64) {
        (self.freqs_hz[0], self.freqs_hz[self.freqs_hz.len() - 1])
    }

    /// Logarithmisch interpolierter Schalldruckpegel in $\text{dB SPL}$ (Randwerte geklemmt).
    pub fn spl_db_at_hz(&self, freq_hz: f64) -> f64 {
        interpolate_log(&self.ln_freqs, &self.spl_db, freq_hz)
    }

    /// Logarithmisch interpolierte, entfaltete Phase in Grad ($^\circ$, Randwerte geklemmt).
    pub fn phase_deg_at_hz(&self, freq_hz: f64) -> f64 {
        interpolate_log(&self.ln_freqs, &self.unwrapped_phase_deg, freq_hz)
    }

    /// Gibt `Some((spl_db, phase_deg))` zurück, sofern `freq_hz` innerhalb von `[f_min, f_max]` liegt.
    pub fn try_eval_hz(&self, freq_hz: f64) -> Option<(f64, f64)> {
        let (f_min, f_max) = self.freq_range_hz();
        if !freq_hz.is_finite() || freq_hz < f_min || freq_hz > f_max {
            return None;
        }
        Some((self.spl_db_at_hz(freq_hz), self.phase_deg_at_hz(freq_hz)))
    }

    /// Komplexe Übertragungsfunktion relativ zu `ref_spl_db`:
    /// $$H(f) = 10^{(\text{SPL}(f) - \text{SPL}_{\text{ref}})/20}\,e^{j\phi(f)}.$$
    pub fn response_at_hz(&self, freq_hz: f64, ref_spl_db: f64) -> Complex64 {
        let mag = 10.0_f64.powf((self.spl_db_at_hz(freq_hz) - ref_spl_db) / 20.0);
        let phase_rad = self.phase_deg_at_hz(freq_hz).to_radians();
        Complex64::from_polar(mag, phase_rad)
    }

    /// Gibt eine Kopie dieser Kurve mit minimalphasig rekonstruierter Phase zurück.
    pub fn with_minimum_phase(&self) -> LspResult<Self> {
        let phase = reconstruct_minimum_phase_deg(&self.freqs_hz, &self.spl_db)?;
        let (ln_freqs, unwrapped_phase_deg) = build_unwrapped_and_ln(&self.freqs_hz, &phase);
        Ok(Self {
            freqs_hz: self.freqs_hz.clone(),
            ln_freqs,
            spl_db: self.spl_db.clone(),
            phase_deg: phase,
            unwrapped_phase_deg,
            has_measured_phase: true,
        })
    }

    /// Verschiebt den Schalldruckpegel um `delta_db`.
    pub fn with_spl_offset_db(&self, delta_db: f64) -> LspResult<Self> {
        if !delta_db.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "delta_db",
                value: delta_db,
            });
        }
        Ok(Self {
            freqs_hz: self.freqs_hz.clone(),
            ln_freqs: self.ln_freqs.clone(),
            spl_db: self.spl_db.iter().map(|&s| s + delta_db).collect(),
            phase_deg: self.phase_deg.clone(),
            unwrapped_phase_deg: self.unwrapped_phase_deg.clone(),
            has_measured_phase: self.has_measured_phase,
        })
    }

    /// Addiert eine reine Laufzeitverzögerung `delay_s` in Sekunden ($\Delta\phi = -360^\circ f \tau$).
    pub fn with_delay_seconds(&self, delay_s: f64) -> LspResult<Self> {
        if !delay_s.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "delay_s",
                value: delay_s,
            });
        }
        let phase_deg: Vec<f64> = self
            .freqs_hz
            .iter()
            .zip(&self.phase_deg)
            .map(|(&f, &p)| p - 360.0 * f * delay_s)
            .collect();
        let (ln_freqs, unwrapped_phase_deg) = build_unwrapped_and_ln(&self.freqs_hz, &phase_deg);
        Ok(Self {
            freqs_hz: self.freqs_hz.clone(),
            ln_freqs,
            spl_db: self.spl_db.clone(),
            phase_deg,
            unwrapped_phase_deg,
            has_measured_phase: self.has_measured_phase,
        })
    }
}

impl FromStr for FrdCurve {
    type Err = LspError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

impl fmt::Display for FrdCurve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_frd_string())
    }
}

/// Gemessene oder simulierte komplexe Impedanzkurve (`.zma`: Frequenz, $|Z|$ in $\Omega$, Phase in Grad).
///
/// Interpoliert $\ln |Z|$ und die entfaltete Phase linear über $\ln f$.
#[derive(Debug, Clone, PartialEq)]
pub struct ZmaCurve {
    freqs_hz: Vec<f64>,
    ln_freqs: Vec<f64>,
    z_mag_ohm: Vec<f64>,
    ln_z_mag: Vec<f64>,
    phase_deg: Vec<f64>,
    unwrapped_phase_deg: Vec<f64>,
    has_measured_phase: bool,
}

impl ZmaCurve {
    /// Erzeugt eine validierte `.zma`-Kurve aus parallelen Vektoren.
    pub fn new(
        freqs_hz: Vec<f64>,
        z_mag_ohm: Vec<f64>,
        phase_deg: Option<Vec<f64>>,
    ) -> LspResult<Self> {
        if freqs_hz.len() != z_mag_ohm.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: freqs_hz.len(),
                actual: z_mag_ohm.len(),
            }
            .into());
        }
        let has_measured_phase = phase_deg.is_some();
        let phases = match phase_deg {
            Some(p) => {
                if p.len() != freqs_hz.len() {
                    return Err(FilterError::BufferLengthMismatch {
                        expected: freqs_hz.len(),
                        actual: p.len(),
                    }
                    .into());
                }
                p
            }
            None => vec![0.0; freqs_hz.len()],
        };

        let mut raw = Vec::with_capacity(freqs_hz.len());
        for i in 0..freqs_hz.len() {
            let f = freqs_hz[i];
            let zm = z_mag_ohm[i];
            let p = phases[i];
            if !f.is_finite() || f <= 0.0 {
                return Err(FilterError::InvalidAnalogFrequency(f).into());
            }
            if !zm.is_finite() || zm <= 0.0 {
                return Err(LspError::InvalidComponentValue {
                    name: "z_mag_ohm",
                    value: zm,
                });
            }
            if !p.is_finite() {
                return Err(LspError::InvalidComponentValue {
                    name: "phase_deg",
                    value: p,
                });
            }
            raw.push((f, zm, p));
        }

        let parsed = normalize_sorted_curve(raw, has_measured_phase)?;
        let (ln_freqs, unwrapped_phase_deg) =
            build_unwrapped_and_ln(&parsed.freqs_hz, &parsed.phases_deg);
        let ln_z_mag = parsed.mags.iter().map(|&z| z.ln()).collect();
        Ok(Self {
            freqs_hz: parsed.freqs_hz,
            ln_freqs,
            z_mag_ohm: parsed.mags,
            ln_z_mag,
            phase_deg: parsed.phases_deg,
            unwrapped_phase_deg,
            has_measured_phase: parsed.has_measured_phase,
        })
    }

    /// Erzeugt eine `.zma`-Kurve aus einer Liste von [`ZmaPoint`]-Stützstellen.
    pub fn from_points(points: &[ZmaPoint]) -> LspResult<Self> {
        let mut freqs = Vec::with_capacity(points.len());
        let mut mags = Vec::with_capacity(points.len());
        let mut phases = Vec::with_capacity(points.len());
        for p in points {
            freqs.push(p.freq_hz);
            mags.push(p.z_mag_ohm);
            phases.push(p.phase_deg);
        }
        Self::new(freqs, mags, Some(phases))
    }

    /// Erzeugt eine `.zma`-Kurve aus komplexen [`ImpedanceMeasurement`]-Werten.
    pub fn from_measurements(meas: &[ImpedanceMeasurement]) -> LspResult<Self> {
        let mut freqs = Vec::with_capacity(meas.len());
        let mut mags = Vec::with_capacity(meas.len());
        let mut phases = Vec::with_capacity(meas.len());
        for m in meas {
            freqs.push(m.freq_hz);
            mags.push(m.z.norm());
            phases.push(m.z.arg().to_degrees());
        }
        Self::new(freqs, mags, Some(phases))
    }

    /// Wandelt diese `.zma`-Kurve in komplexe [`ImpedanceMeasurement`]-Werte um.
    pub fn to_measurements(&self) -> Vec<ImpedanceMeasurement> {
        self.freqs_hz
            .iter()
            .zip(&self.z_mag_ohm)
            .zip(&self.phase_deg)
            .map(|((&freq_hz, &mag), &ph)| ImpedanceMeasurement {
                freq_hz,
                z: Complex64::from_polar(mag, ph.to_radians()),
            })
            .collect()
    }

    /// Parst einen `.zma`-Text (REW / ARTA / VituixCAD, 2 oder 3+ Spalten).
    pub fn parse_str(input: &str) -> LspResult<Self> {
        let parsed = parse_measurement_text(input, true)?;
        let (ln_freqs, unwrapped_phase_deg) =
            build_unwrapped_and_ln(&parsed.freqs_hz, &parsed.phases_deg);
        let ln_z_mag = parsed.mags.iter().map(|&z| z.ln()).collect();
        Ok(Self {
            freqs_hz: parsed.freqs_hz,
            ln_freqs,
            z_mag_ohm: parsed.mags,
            ln_z_mag,
            phase_deg: parsed.phases_deg,
            unwrapped_phase_deg,
            has_measured_phase: parsed.has_measured_phase,
        })
    }

    /// Parst einen `.zma`-Text und rekonstruiert die Minimalphase, falls keine Phasenspalte
    /// vorhanden ist.
    pub fn parse_str_with_min_phase_fallback(input: &str) -> LspResult<Self> {
        let curve = Self::parse_str(input)?;
        if curve.has_measured_phase {
            Ok(curve)
        } else {
            curve.with_minimum_phase()
        }
    }

    /// Liest eine `.zma`-Datei vom Dateisystem ein.
    pub fn read_file(path: impl AsRef<Path>) -> LspResult<Self> {
        let content = fs::read_to_string(path).map_err(|e| LspError::IoError(e.to_string()))?;
        Self::parse_str(&content)
    }

    /// Schreibt diese `.zma`-Kurve im portablen 3-Spalten-Textformat in eine Datei.
    pub fn write_file(&self, path: impl AsRef<Path>) -> LspResult<()> {
        fs::write(path, self.to_zma_string()).map_err(|e| LspError::IoError(e.to_string()))
    }

    /// Serialisiert diese Kurve in einen `.zma`-Text (kompatibel zu REW / ARTA / VituixCAD).
    pub fn to_zma_string(&self) -> String {
        let mut out = String::with_capacity(self.freqs_hz.len() * 42 + 64);
        out.push_str("* Freq(Hz)\tImpedance(Ohm)\tPhase(deg)\n");
        for i in 0..self.freqs_hz.len() {
            use core::fmt::Write as _;
            let _ = writeln!(
                out,
                "{:.6}\t{:.6}\t{:.6}",
                self.freqs_hz[i], self.z_mag_ohm[i], self.phase_deg[i]
            );
        }
        out
    }

    /// Anzahl der Stützstellen.
    #[inline]
    pub fn len(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Gibt `true` zurück, wenn keine Stützstellen enthalten sind.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.freqs_hz.is_empty()
    }

    /// Sortierte Frequenzen in $\text{Hz}$.
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Impedanzbeträge $|Z|$ in $\Omega$.
    #[inline]
    pub fn z_mag_ohm(&self) -> &[f64] {
        &self.z_mag_ohm
    }

    /// Gespeicherte Phasenwerte in Grad ($^\circ$).
    #[inline]
    pub fn phase_deg(&self) -> &[f64] {
        &self.phase_deg
    }

    /// Entfaltete Phasenwerte in Grad ($^\circ$).
    #[inline]
    pub fn unwrapped_phase_deg(&self) -> &[f64] {
        &self.unwrapped_phase_deg
    }

    /// Gibt `true` zurück, wenn echte Phasenmesswerte vorlagen (bzw. rekonstruiert wurden).
    #[inline]
    pub fn has_measured_phase(&self) -> bool {
        self.has_measured_phase
    }

    /// Abgedeckter Frequenzbereich `(f_min_hz, f_max_hz)`.
    #[inline]
    pub fn freq_range_hz(&self) -> (f64, f64) {
        (self.freqs_hz[0], self.freqs_hz[self.freqs_hz.len() - 1])
    }

    /// Log-log-interpolierter Impedanzbetrag $|Z|$ in $\Omega$ (Randwerte geklemmt).
    pub fn z_mag_ohm_at_hz(&self, freq_hz: f64) -> f64 {
        interpolate_log(&self.ln_freqs, &self.ln_z_mag, freq_hz).exp()
    }

    /// Logarithmisch interpolierte, entfaltete Phase in Grad ($^\circ$, Randwerte geklemmt).
    pub fn phase_deg_at_hz(&self, freq_hz: f64) -> f64 {
        interpolate_log(&self.ln_freqs, &self.unwrapped_phase_deg, freq_hz)
    }

    /// Gibt `Some((z_mag_ohm, phase_deg))` zurück, sofern `freq_hz` innerhalb von `[f_min, f_max]` liegt.
    pub fn try_eval_hz(&self, freq_hz: f64) -> Option<(f64, f64)> {
        let (f_min, f_max) = self.freq_range_hz();
        if !freq_hz.is_finite() || freq_hz < f_min || freq_hz > f_max {
            return None;
        }
        Some((self.z_mag_ohm_at_hz(freq_hz), self.phase_deg_at_hz(freq_hz)))
    }

    /// Komplexe Impedanz $Z(f) = |Z(f)|\,e^{j\phi(f)}$ in $\Omega$.
    pub fn impedance_at_hz(&self, freq_hz: f64) -> Complex64 {
        let mag = self.z_mag_ohm_at_hz(freq_hz);
        let phase_rad = self.phase_deg_at_hz(freq_hz).to_radians();
        Complex64::from_polar(mag, phase_rad)
    }

    /// Gibt eine Kopie dieser Impedanzkurve mit minimalphasig rekonstruierter Phase zurück.
    pub fn with_minimum_phase(&self) -> LspResult<Self> {
        let mag_db: Vec<f64> = self.z_mag_ohm.iter().map(|&z| mag_to_db(z)).collect();
        let phase = reconstruct_minimum_phase_deg(&self.freqs_hz, &mag_db)?;
        let (ln_freqs, unwrapped_phase_deg) = build_unwrapped_and_ln(&self.freqs_hz, &phase);
        Ok(Self {
            freqs_hz: self.freqs_hz.clone(),
            ln_freqs,
            z_mag_ohm: self.z_mag_ohm.clone(),
            ln_z_mag: self.ln_z_mag.clone(),
            phase_deg: phase,
            unwrapped_phase_deg,
            has_measured_phase: true,
        })
    }
}

impl FromStr for ZmaCurve {
    type Err = LspError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

impl fmt::Display for ZmaCurve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_zma_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;

    use filter_design::transform::design_analog_zpk;
    use filter_design::{FilterBand, FilterFamily, log_freq_grid};

    use crate::lc::{DriverResonance, SpeakerDriverLoad};

    #[test]
    fn frd_and_zma_parse_roundtrip_and_error_handling() {
        let frd_text = "\u{feff}* REW Measurement\n\
Freq(Hz) SPL(dB) Phase(deg)\n\
20.0, 82.5, -179.0\n\
40.0; 85.0; 179.0\n\
100.0 88.0 170.0 0.99\n";
        let frd = FrdCurve::parse_str(frd_text).unwrap();
        assert_eq!(frd.len(), 3);
        assert!(frd.has_measured_phase());
        // Stetige Interpolation über die ±180°-Grenze: bei sqrt(20*40) ≈ 28.284 Hz liegt -180°.
        let mid_f = (20.0_f64 * 40.0).sqrt();
        let mid_ph = frd.phase_deg_at_hz(mid_f);
        assert!(
            (mid_ph + 180.0).abs() < 1e-6,
            "erwartet -180°, erhalten {mid_ph}°"
        );
        assert!(frd.try_eval_hz(10.0).is_none());
        assert!(frd.try_eval_hz(50.0).is_some());

        let frd_rt = FrdCurve::parse_str(&frd.to_frd_string()).unwrap();
        assert_eq!(frd_rt.len(), frd.len());
        assert!((frd_rt.spl_db_at_hz(mid_f) - 83.75).abs() < 1e-5);

        // 2-Spalten-.zma mit Minimalphasen-Fallback.
        let zma_2col = "// ARTA Magnitude only\n100.0 6.5\n1000.0 8.2\n10000.0 18.0\n";
        let zma_no_ph = ZmaCurve::parse_str(zma_2col).unwrap();
        assert!(!zma_no_ph.has_measured_phase());
        let zma_min = ZmaCurve::parse_str_with_min_phase_fallback(zma_2col).unwrap();
        assert!(zma_min.has_measured_phase());
        assert!(zma_min.phase_deg_at_hz(5_000.0) > 0.0);

        // Datei-Roundtrip in /tmp.
        let tmp_frd = std::env::temp_dir().join("filter_design_lsp_phase5_test.frd");
        let tmp_zma = std::env::temp_dir().join("filter_design_lsp_phase5_test.zma");
        frd.write_file(&tmp_frd).unwrap();
        zma_min.write_file(&tmp_zma).unwrap();
        let frd_file = FrdCurve::read_file(&tmp_frd).unwrap();
        let zma_file = ZmaCurve::read_file(&tmp_zma).unwrap();
        let _ = fs::remove_file(&tmp_frd);
        let _ = fs::remove_file(&tmp_zma);
        assert_eq!(frd_file.len(), 3);
        assert_eq!(zma_file.len(), 3);

        // Fehlerfälle: inkonsistente Spaltenanzahl und ungültige Zeile nach Datenbeginn.
        assert!(matches!(
            FrdCurve::parse_str("100 85 0\n200 86\n"),
            Err(LspError::MeasurementParseError { line: 2, .. })
        ));
        assert!(matches!(
            ZmaCurve::parse_str("100 6.0 0\nkaputt 7.0 5\n"),
            Err(LspError::MeasurementParseError { line: 2, .. })
        ));
        assert!(matches!(
            ZmaCurve::parse_str("100 -6.0 0\n200 7.0 5\n"),
            Err(LspError::MeasurementParseError { line: 1, .. })
        ));
    }

    #[test]
    fn minimum_phase_reconstruction_matches_butterworth_and_driver() {
        // 1) Analytischer Butterworth-Tiefpass 2. Ordnung bei 1 kHz.
        let zpk = design_analog_zpk(
            FilterFamily::Butterworth,
            2,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
        )
        .unwrap();
        let freqs = log_freq_grid(1.0, 1_000_000.0, 360).unwrap();
        let mag_db: Vec<f64> = freqs.iter().map(|&f| zpk.magnitude_db_hz(f)).collect();
        let mut ref_ph: Vec<f64> = freqs
            .iter()
            .map(|&f| zpk.freq_response_hz(f).arg().to_degrees())
            .collect();
        unwrap_phase_deg(&mut ref_ph);
        let got_ph = reconstruct_minimum_phase_deg(&freqs, &mag_db).unwrap();

        let mut max_err = 0.0_f64;
        for (i, &f) in freqs.iter().enumerate() {
            if (20.0..=20_000.0).contains(&f) {
                let err = (got_ph[i] - ref_ph[i]).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(
            max_err < 0.2,
            "Butterworth-Minimalphasen-Fehler zu groß: {max_err:.4}°"
        );

        // 2) Analytische Lautsprecher-Treiberimpedanz (minimalphasige passive Zweipolfunktion).
        // Start bei 1 Hz (weit unterhalb f_s = 42 Hz), damit die asymptotische Tiefton-Steigung ≈ 0 ist.
        let res = DriverResonance::from_thiele_small(6.2, 42.0, 4.0, 0.42).unwrap();
        let drv = SpeakerDriverLoad::new(6.2, 0.9e-3, Some(res)).unwrap();
        let z_freqs = log_freq_grid(1.0, 200_000.0, 400).unwrap();
        let z_mag_db: Vec<f64> = z_freqs
            .iter()
            .map(|&f| mag_to_db(drv.impedance(TAU * f).norm()))
            .collect();
        let z_ref_ph: Vec<f64> = z_freqs
            .iter()
            .map(|&f| drv.impedance(TAU * f).arg().to_degrees())
            .collect();
        let z_got_ph = reconstruct_minimum_phase_deg(&z_freqs, &z_mag_db).unwrap();

        let mut max_z_err = 0.0_f64;
        for (i, &f) in z_freqs.iter().enumerate() {
            if (20.0..=20_000.0).contains(&f) {
                let err = (z_got_ph[i] - z_ref_ph[i]).abs();
                max_z_err = max_z_err.max(err);
            }
        }
        assert!(
            max_z_err < 0.3,
            "Treiberimpedanz-Minimalphasen-Fehler zu groß: {max_z_err:.4}°"
        );
    }
}
