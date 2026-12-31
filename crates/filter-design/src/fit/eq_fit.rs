//! Parametrisches digitales EQ-Fitting v2:
//! * Unbegrenzte Bandanzahl über den dynamischen `DVector`-Levenberg-Marquardt-Löser
//! * Gemischte Topologien aus optionalem `GlobalGain`, `LowShelf`, beliebig vielen `Peaking`-
//!   Sektionen und `HighShelf` (RBJ-Audio-EQ-Cookbook)
//! * Glatte Logit-/Tanh-Box-Constraints für $f_0 \in [f_{\min}, f_{\max} < f_s / 2]$,
//!   $Q \in [Q_{\min}, Q_{\max}]$ und $|G_{\text{dB}}| < G_{\max}$
//! * Direkte Rückgabe als stabiles [`SosFilter`] sowie automatische Startwertschätzung ([`fit_eq_auto`])

use core::f64::consts::{FRAC_1_SQRT_2, TAU};
use num_complex::Complex64;

use crate::digital::{Biquad, SosFilter};
use crate::error::{FilterError, FilterResult};
use crate::fit::{DynamicFitModel, run_dynamic_weighted_lm};

/// Art eines parametrischen EQ-Bands.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EqSectionKind {
    /// Glocken-/Peaking-Filter.
    Peaking,
    /// Tiefen-Kuhschwanzfilter (*Low Shelf*).
    LowShelf,
    /// Höhen-Kuhschwanzfilter (*High Shelf*).
    HighShelf,
}

/// Ein parametrischer Peaking-EQ-Abschnitt (Abwärtskompatibilität für [`fit_parametric_eq`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EqSection {
    /// Mittenfrequenz $f_0$ in $\text{Hz}$ ($0 < f_0 < f_s/2$).
    pub f0_hz: f64,
    /// Güte $Q > 0$.
    pub q: f64,
    /// Pegelanhebung bzw. -absenkung $G$ in $\text{dB}$.
    pub gain_db: f64,
}

impl EqSection {
    /// Erzeugt den zugehörigen Peaking-Biquad für die Abtastrate `sample_rate_hz`.
    pub fn to_biquad(&self, sample_rate_hz: f64) -> FilterResult<Biquad> {
        Biquad::peaking(self.f0_hz, self.q, self.gain_db, sample_rate_hz)
    }
}

/// Verallgemeinertes EQ-Band mit wählbarer Sektionstopologie ([`EqSectionKind`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EqBand {
    /// Filtertyp (`Peaking`, `LowShelf`, `HighShelf`).
    pub kind: EqSectionKind,
    /// Mitten- bzw. Eckfrequenz $f_0$ in $\text{Hz}$.
    pub f0_hz: f64,
    /// Güte $Q > 0$.
    pub q: f64,
    /// Verstärkung $G$ in $\text{dB}$.
    pub gain_db: f64,
}

impl From<EqSection> for EqBand {
    fn from(s: EqSection) -> Self {
        Self::peaking(s.f0_hz, s.q, s.gain_db)
    }
}

impl EqBand {
    /// Erzeugt ein Peaking-EQ-Band.
    #[inline]
    pub fn peaking(f0_hz: f64, q: f64, gain_db: f64) -> Self {
        Self {
            kind: EqSectionKind::Peaking,
            f0_hz,
            q,
            gain_db,
        }
    }

    /// Erzeugt ein Low-Shelf-EQ-Band.
    #[inline]
    pub fn low_shelf(f0_hz: f64, q: f64, gain_db: f64) -> Self {
        Self {
            kind: EqSectionKind::LowShelf,
            f0_hz,
            q,
            gain_db,
        }
    }

    /// Erzeugt ein High-Shelf-EQ-Band.
    #[inline]
    pub fn high_shelf(f0_hz: f64, q: f64, gain_db: f64) -> Self {
        Self {
            kind: EqSectionKind::HighShelf,
            f0_hz,
            q,
            gain_db,
        }
    }

    /// Erzeugt den zugehörigen RBJ-Biquad für die Abtastrate `sample_rate_hz`.
    pub fn to_biquad(&self, sample_rate_hz: f64) -> FilterResult<Biquad> {
        match self.kind {
            EqSectionKind::Peaking => {
                Biquad::peaking(self.f0_hz, self.q, self.gain_db, sample_rate_hz)
            }
            EqSectionKind::LowShelf => {
                Biquad::low_shelf(self.f0_hz, self.q, self.gain_db, sample_rate_hz)
            }
            EqSectionKind::HighShelf => {
                Biquad::high_shelf(self.f0_hz, self.q, self.gain_db, sample_rate_hz)
            }
        }
    }
}

/// Vollständige Starttopologie für [`fit_eq_topology`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EqTopology {
    /// Optionaler freier Gesamtpegel (Pre-Gain) in $\text{dB}$.
    pub global_gain_db: Option<f64>,
    /// Liste der parametrischen EQ-Bänder.
    pub bands: Vec<EqBand>,
}

impl EqTopology {
    /// Erzeugt eine reine Peaking-Topologie ohne Global-Gain.
    pub fn peaking_only(sections: &[EqSection]) -> Self {
        Self {
            global_gain_db: None,
            bands: sections.iter().copied().map(EqBand::from).collect(),
        }
    }

    /// Erzeugt eine gemischte Topologie ohne Global-Gain.
    pub fn from_bands(bands: Vec<EqBand>) -> Self {
        Self {
            global_gain_db: None,
            bands,
        }
    }

    /// Aktiviert die Optimierung eines globalen Pegelversatzes (`global_gain_db`).
    pub fn with_global_gain(mut self, initial_gain_db: f64) -> Self {
        self.global_gain_db = Some(initial_gain_db);
        self
    }

    /// Schätzt automatisch physikalisch sinnvolle Startwerte (optional Global-Gain,
    /// Low-/High-Shelf und greedy gewählte Peaking-Bänder) aus der Zielkurve.
    pub fn auto_seed(
        freqs_hz: &[f64],
        target_db: &[f64],
        num_peaking_bands: usize,
        with_shelves: bool,
        fit_global_gain: bool,
        config: EqFitConfig,
    ) -> FilterResult<Self> {
        validate_inputs(freqs_hz, target_db, config)?;
        let n = freqs_hz.len();
        let mut residual = target_db.to_vec();

        let global_gain_db = if fit_global_gain {
            let slice = if with_shelves && n >= 8 {
                &residual[n / 4..(3 * n) / 4]
            } else {
                &residual[..]
            };
            let mean = slice.iter().copied().sum::<f64>() / (slice.len() as f64);
            for r in &mut residual {
                *r -= mean;
            }
            Some(mean)
        } else {
            None
        };

        let f_lo = freqs_hz
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(config.f_min_hz);
        let f_hi = freqs_hz
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .min(config.f_max_hz);
        let q_shelf = FRAC_1_SQRT_2.clamp(config.q_min, config.q_max);
        let fs = config.sample_rate_hz;
        let z_grid: Vec<(Complex64, Complex64)> = freqs_hz
            .iter()
            .map(|&f| {
                let z1 = Complex64::from_polar(1.0, -TAU * f / fs);
                (z1, z1 * z1)
            })
            .collect();

        // Beide Shelves vorab schätzen und abziehen, damit Peaking-Bänder nicht
        // an die Frequenzgrenzen gezogen werden, um eine Shelf-Flanke nachzubilden.
        let shelves = if with_shelves {
            let end_span = (n / 16).clamp(1, (n / 4).max(1));
            let ls_f0 = (f_lo.powf(0.88) * f_hi.powf(0.12)).clamp(config.f_min_hz, config.f_max_hz);
            let ls_gain = (residual[..end_span].iter().copied().sum::<f64>() / (end_span as f64))
                .clamp(-0.8 * config.max_gain_db, 0.8 * config.max_gain_db);
            let ls_band = EqBand::low_shelf(ls_f0, q_shelf, ls_gain);
            for (r, &z) in residual.iter_mut().zip(&z_grid) {
                *r -= band_mag_db_z(z, ls_band.kind, ls_band.f0_hz, ls_band.q, ls_band.gain_db, fs);
            }

            let hi_start = n.saturating_sub(end_span);
            let hs_f0 = (f_lo.powf(0.12) * f_hi.powf(0.88)).clamp(config.f_min_hz, config.f_max_hz);
            let hs_gain = (residual[hi_start..].iter().copied().sum::<f64>()
                / ((n - hi_start) as f64))
                .clamp(-0.8 * config.max_gain_db, 0.8 * config.max_gain_db);
            let hs_band = EqBand::high_shelf(hs_f0, q_shelf, hs_gain);
            for (r, &z) in residual.iter_mut().zip(&z_grid) {
                *r -= band_mag_db_z(z, hs_band.kind, hs_band.f0_hz, hs_band.q, hs_band.gain_db, fs);
            }
            Some((ls_band, hs_band))
        } else {
            None
        };

        let mut peaking_bands = Vec::with_capacity(num_peaking_bands);
        for k in 0..num_peaking_bands {
            let mut best_i = 0usize;
            let mut best_abs = -1.0_f64;
            if with_shelves && n >= 3 {
                for i in 1..(n - 1) {
                    let cur = residual[i].abs();
                    if cur >= residual[i - 1].abs()
                        && cur >= residual[i + 1].abs()
                        && cur > best_abs
                    {
                        best_abs = cur;
                        best_i = i;
                    }
                }
            }
            if best_abs < 1e-4 {
                for (i, &r) in residual.iter().enumerate() {
                    if r.abs() > best_abs {
                        best_abs = r.abs();
                        best_i = i;
                    }
                }
            }
            let (f0, q, gain_db) = if best_abs < 1e-4 {
                let frac = (k + 1) as f64 / ((num_peaking_bands + 1) as f64);
                let f = f_lo * (f_hi / f_lo).powf(frac);
                (f, 1.5_f64.clamp(config.q_min, config.q_max), 1e-2)
            } else {
                let f = freqs_hz[best_i].clamp(config.f_min_hz, config.f_max_hz);
                let g = residual[best_i].clamp(-0.8 * config.max_gain_db, 0.8 * config.max_gain_db);
                // Halbwertsbreite in Oktaven um den Peak für eine stabile Q-Schätzung.
                let half_lvl = 0.5 * residual[best_i];
                let sign = residual[best_i].signum();
                let mut f_left = freqs_hz[0];
                for i in (0..best_i).rev() {
                    if residual[i] * sign <= half_lvl.abs() {
                        f_left = freqs_hz[i];
                        break;
                    }
                }
                let mut f_right = freqs_hz[n - 1];
                for i in (best_i + 1)..n {
                    if residual[i] * sign <= half_lvl.abs() {
                        f_right = freqs_hz[i];
                        break;
                    }
                }
                let bw_oct = (f_right / f_left.max(1e-3)).max(1.05).log2();
                let q_est = (1.4 / bw_oct).clamp(0.7, 6.0).clamp(config.q_min, config.q_max);
                (f, q_est, g)
            };

            let pk = EqBand::peaking(f0, q, gain_db);
            for (r, &z) in residual.iter_mut().zip(&z_grid) {
                *r -= band_mag_db_z(z, pk.kind, pk.f0_hz, pk.q, pk.gain_db, fs);
            }
            peaking_bands.push(pk);
        }

        peaking_bands.sort_by(|a, b| a.f0_hz.total_cmp(&b.f0_hz));

        let mut bands = Vec::with_capacity(num_peaking_bands + if with_shelves { 2 } else { 0 });
        if let Some((ls_band, hs_band)) = shelves {
            bands.push(ls_band);
            bands.extend(peaking_bands);
            bands.push(hs_band);
        } else {
            bands.extend(peaking_bands);
        }

        Ok(Self {
            global_gain_db,
            bands,
        })
    }
}

/// Konfiguration des EQ-Fits mit Box-Constraints.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EqFitConfig {
    /// Abtastrate $f_s$ in $\text{Hz}$.
    pub sample_rate_hz: f64,
    /// Angenommene Messunsicherheit des Zielgangs in $\text{dB}$.
    pub sigma_db: f64,
    /// Geduld des Levenberg-Marquardt-Solvers.
    pub patience: usize,
    /// Untere Frequenzgrenze $f_{\min}$ für alle EQ-Bänder in $\text{Hz}$.
    pub f_min_hz: f64,
    /// Obere Frequenzgrenze $f_{\max} < f_s / 2$ für alle EQ-Bänder in $\text{Hz}$.
    pub f_max_hz: f64,
    /// Untere Gütegrenze $Q_{\min} > 0$.
    pub q_min: f64,
    /// Obere Gütegrenze $Q_{\max} > Q_{\min}$.
    pub q_max: f64,
    /// Maximale absolute Bandverstärkung $G_{\max}$ in $\text{dB}$.
    pub max_gain_db: f64,
}

impl EqFitConfig {
    /// Standardkonfiguration (`sigma_db = 0.1`, `patience = 300`, sichere Box-Constraints)
    /// für die Abtastrate `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Self {
        let f_min_hz = (10.0_f64.min(0.001 * sample_rate_hz)).max(1e-3);
        let f_max_hz = 0.495 * sample_rate_hz;
        Self {
            sample_rate_hz,
            sigma_db: 0.1,
            patience: 300,
            f_min_hz,
            f_max_hz,
            q_min: 0.1,
            q_max: 30.0,
            max_gain_db: 36.0,
        }
    }

    /// Setzt die Messunsicherheit `sigma_db`.
    #[inline]
    pub fn with_sigma_db(mut self, sigma_db: f64) -> Self {
        self.sigma_db = sigma_db;
        self
    }

    /// Setzt die Solver-Geduld `patience`.
    #[inline]
    pub fn with_patience(mut self, patience: usize) -> Self {
        self.patience = patience;
        self
    }

    /// Setzt die Frequenz-Box-Constraints `[f_min_hz, f_max_hz]`.
    #[inline]
    pub fn with_freq_bounds(mut self, f_min_hz: f64, f_max_hz: f64) -> Self {
        self.f_min_hz = f_min_hz;
        self.f_max_hz = f_max_hz;
        self
    }

    /// Setzt die Güte-Box-Constraints `[q_min, q_max]`.
    #[inline]
    pub fn with_q_bounds(mut self, q_min: f64, q_max: f64) -> Self {
        self.q_min = q_min;
        self.q_max = q_max;
        self
    }

    /// Setzt die maximale absolute Bandverstärkung `max_gain_db`.
    #[inline]
    pub fn with_max_gain_db(mut self, max_gain_db: f64) -> Self {
        self.max_gain_db = max_gain_db;
        self
    }
}

/// Ergebnis des parametrischen EQ-Fits.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EqFitResult {
    /// Gefittete Peaking-Sektionen (bei gemischten Topologien nur die `Peaking`-Bänder).
    pub sections: Vec<EqSection>,
    /// Vollständige Liste aller gefitteten EQ-Bänder in Topologie-Reihenfolge.
    pub bands: Vec<EqBand>,
    /// Gefitteter Global-Gain in $\text{dB}$ (`0.0`, falls nicht aktiviert).
    pub global_gain_db: f64,
    /// Zugehörige digitale Biquads (ohne `global_gain_db` eingerechnet).
    pub biquads: Vec<Biquad>,
    /// Direkt einsetzbare, stabile [`SosFilter`]-Kaskade inkl. eingerechnetem `global_gain_db`.
    pub sos: SosFilter,
    /// Effektivwert des Restfehlers in $\text{dB}$.
    pub rms_error_db: f64,
    /// Maximaler absoluter Restfehler in $\text{dB}$.
    pub max_abs_error_db: f64,
    /// Reduziertes $\chi^2_\nu$ (falls berechenbar).
    pub reduced_chi_squared: Option<f64>,
    /// `true`, falls der Solver regulär konvergiert ist.
    pub converged: bool,
}

#[inline]
fn sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        let e = (-u).exp();
        1.0 / (1.0 + e)
    } else {
        let e = u.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn inv_sigmoid_clamped(val: f64, lo: f64, hi: f64) -> f64 {
    let frac = ((val - lo) / (hi - lo)).clamp(1e-6, 1.0 - 1e-6);
    (frac / (1.0 - frac)).ln()
}

#[inline]
fn map_box_log(theta: f64, ln_lo: f64, ln_hi: f64) -> f64 {
    (ln_lo + (ln_hi - ln_lo) * sigmoid(theta)).exp()
}

#[inline]
fn inv_box_log(val: f64, ln_lo: f64, ln_hi: f64) -> f64 {
    inv_sigmoid_clamped(val.ln(), ln_lo, ln_hi)
}

#[inline]
fn map_gain(theta: f64, max_gain_db: f64) -> f64 {
    max_gain_db * (theta / max_gain_db).tanh()
}

#[inline]
fn inv_gain(gain_db: f64, max_gain_db: f64) -> f64 {
    let ratio = (gain_db / max_gain_db).clamp(-0.999, 0.999);
    max_gain_db * ratio.atanh()
}

/// RBJ-Koeffizienten normiert auf `a0 = 1.0` für `Peaking`, `LowShelf` und `HighShelf`.
fn rbj_coeffs(kind: EqSectionKind, f0: f64, q: f64, gain_db: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = TAU * f0 / fs;
    let (sw, cw) = w0.sin_cos();
    let alpha = sw / (2.0 * q);
    match kind {
        EqSectionKind::Peaking => {
            let a0 = 1.0 + alpha / a_lin;
            (
                [
                    (1.0 + alpha * a_lin) / a0,
                    -2.0 * cw / a0,
                    (1.0 - alpha * a_lin) / a0,
                ],
                [1.0, -2.0 * cw / a0, (1.0 - alpha / a_lin) / a0],
            )
        }
        EqSectionKind::LowShelf => {
            let two_sa = 2.0 * a_lin.sqrt() * alpha;
            let ap1 = a_lin + 1.0;
            let am1 = a_lin - 1.0;
            let a0 = ap1 + am1 * cw + two_sa;
            (
                [
                    a_lin * (ap1 - am1 * cw + two_sa) / a0,
                    2.0 * a_lin * (am1 - ap1 * cw) / a0,
                    a_lin * (ap1 - am1 * cw - two_sa) / a0,
                ],
                [
                    1.0,
                    -2.0 * (am1 + ap1 * cw) / a0,
                    (ap1 + am1 * cw - two_sa) / a0,
                ],
            )
        }
        EqSectionKind::HighShelf => {
            let two_sa = 2.0 * a_lin.sqrt() * alpha;
            let ap1 = a_lin + 1.0;
            let am1 = a_lin - 1.0;
            let a0 = ap1 - am1 * cw + two_sa;
            (
                [
                    a_lin * (ap1 + am1 * cw + two_sa) / a0,
                    -2.0 * a_lin * (am1 + ap1 * cw) / a0,
                    a_lin * (ap1 + am1 * cw - two_sa) / a0,
                ],
                [
                    1.0,
                    2.0 * (am1 - ap1 * cw) / a0,
                    (ap1 - am1 * cw - two_sa) / a0,
                ],
            )
        }
    }
}

#[inline]
fn band_mag_db_z(
    z: (Complex64, Complex64),
    kind: EqSectionKind,
    f0: f64,
    q: f64,
    gain_db: f64,
    fs: f64,
) -> f64 {
    let (b, a) = rbj_coeffs(kind, f0, q, gain_db, fs);
    let num = z.0 * b[1] + z.1 * b[2] + b[0];
    let den = z.0 * a[1] + z.1 * a[2] + 1.0;
    10.0 * (num.norm_sqr() / den.norm_sqr()).log10()
}

struct EqDynamicModel {
    kinds: Vec<EqSectionKind>,
    has_global_gain: bool,
    fs: f64,
    ln_fmin: f64,
    ln_fmax: f64,
    ln_qmin: f64,
    ln_qmax: f64,
    max_gain_db: f64,
}

impl EqDynamicModel {
    #[inline]
    fn decode_band(&self, tf: f64, tq: f64, tg: f64) -> (f64, f64, f64) {
        (
            map_box_log(tf, self.ln_fmin, self.ln_fmax),
            map_box_log(tq, self.ln_qmin, self.ln_qmax),
            map_gain(tg, self.max_gain_db),
        )
    }
}

impl DynamicFitModel<(Complex64, Complex64)> for EqDynamicModel {
    fn num_params(&self) -> usize {
        self.kinds.len() * 3 + usize::from(self.has_global_gain)
    }

    fn eval(&self, z: &(Complex64, Complex64), params: &[f64]) -> f64 {
        let mut offset = 0usize;
        let mut total = if self.has_global_gain {
            offset = 1;
            params[0]
        } else {
            0.0
        };
        for (&kind, chunk) in self.kinds.iter().zip(params[offset..].as_chunks::<3>().0) {
            let (f0, q, g) = self.decode_band(chunk[0], chunk[1], chunk[2]);
            total += band_mag_db_z(*z, kind, f0, q, g, self.fs);
        }
        total
    }

    /// Separable schnelle Jacobi-Zeile: jedes Band wird isoliert differenziert
    /// (reduziert Biquad-Auswertungen um den Faktor `num_bands`).
    fn jacobian_row(
        &self,
        z: &(Complex64, Complex64),
        params: &[f64],
        out_row: &mut [f64],
    ) -> Option<()> {
        const H: f64 = 1e-6;
        let mut offset = 0usize;
        if self.has_global_gain {
            out_row[0] = 1.0;
            offset = 1;
        }
        for (i, &kind) in self.kinds.iter().enumerate() {
            let p_idx = offset + 3 * i;
            let t0 = params[p_idx];
            let t1 = params[p_idx + 1];
            let t2 = params[p_idx + 2];
            let (f0, q, g) = self.decode_band(t0, t1, t2);

            let s0 = H * t0.abs().max(1.0);
            let fp0 = band_mag_db_z(
                *z,
                kind,
                map_box_log(t0 + s0, self.ln_fmin, self.ln_fmax),
                q,
                g,
                self.fs,
            );
            let fm0 = band_mag_db_z(
                *z,
                kind,
                map_box_log(t0 - s0, self.ln_fmin, self.ln_fmax),
                q,
                g,
                self.fs,
            );

            let s1 = H * t1.abs().max(1.0);
            let fp1 = band_mag_db_z(
                *z,
                kind,
                f0,
                map_box_log(t1 + s1, self.ln_qmin, self.ln_qmax),
                g,
                self.fs,
            );
            let fm1 = band_mag_db_z(
                *z,
                kind,
                f0,
                map_box_log(t1 - s1, self.ln_qmin, self.ln_qmax),
                g,
                self.fs,
            );

            let s2 = H * t2.abs().max(1.0);
            let fp2 = band_mag_db_z(*z, kind, f0, q, map_gain(t2 + s2, self.max_gain_db), self.fs);
            let fm2 = band_mag_db_z(*z, kind, f0, q, map_gain(t2 - s2, self.max_gain_db), self.fs);

            let d0 = (fp0 - fm0) / (2.0 * s0);
            let d1 = (fp1 - fm1) / (2.0 * s1);
            let d2 = (fp2 - fm2) / (2.0 * s2);
            if !d0.is_finite() || !d1.is_finite() || !d2.is_finite() {
                return None;
            }
            out_row[p_idx] = d0;
            out_row[p_idx + 1] = d1;
            out_row[p_idx + 2] = d2;
        }
        Some(())
    }
}

fn validate_inputs(freqs_hz: &[f64], target_db: &[f64], config: EqFitConfig) -> FilterResult<()> {
    let fs = config.sample_rate_hz;
    if !fs.is_finite() || fs <= 0.0 {
        return Err(FilterError::InvalidSampleRate(fs));
    }
    if freqs_hz.len() != target_db.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: freqs_hz.len(),
            actual: target_db.len(),
        });
    }
    if !config.sigma_db.is_finite() || config.sigma_db <= 0.0 {
        return Err(FilterError::InvalidParameter {
            name: "sigma_db",
            value: config.sigma_db,
            reason: "muss endlich und > 0 sein",
        });
    }
    let nyq = 0.5 * fs;
    if !config.f_min_hz.is_finite()
        || !config.f_max_hz.is_finite()
        || config.f_min_hz <= 0.0
        || config.f_min_hz >= config.f_max_hz
        || config.f_max_hz >= nyq
    {
        return Err(FilterError::InvalidBandEdges {
            low_hz: config.f_min_hz,
            high_hz: config.f_max_hz,
        });
    }
    if !config.q_min.is_finite()
        || !config.q_max.is_finite()
        || config.q_min <= 0.0
        || config.q_min >= config.q_max
    {
        return Err(FilterError::InvalidParameter {
            name: "q_bounds",
            value: config.q_min,
            reason: "erfordert 0.0 < q_min < q_max",
        });
    }
    if !config.max_gain_db.is_finite() || config.max_gain_db <= 0.0 {
        return Err(FilterError::InvalidParameter {
            name: "max_gain_db",
            value: config.max_gain_db,
            reason: "erfordert max_gain_db > 0.0",
        });
    }
    for &f in freqs_hz {
        if !f.is_finite() || f <= 0.0 || f >= nyq {
            return Err(FilterError::InvalidCutoff {
                cutoff_hz: f,
                nyquist_hz: nyq,
            });
        }
    }
    if target_db.iter().any(|v| !v.is_finite()) {
        return Err(FilterError::InvalidCoefficients {
            context: "fit_eq: Zielgang enthält nicht-endliche Werte",
        });
    }
    Ok(())
}

/// Fittet beliebig viele reine Peaking-Sektionen an `target_db` bei `freqs_hz`
/// (kein 5-Sektionen-Limit mehr).
pub fn fit_parametric_eq(
    freqs_hz: &[f64],
    target_db: &[f64],
    initial: &[EqSection],
    config: EqFitConfig,
) -> FilterResult<EqFitResult> {
    if initial.is_empty() {
        return Err(FilterError::OptimizationFailed(
            "Anzahl der EQ-Sektionen muss >= 1 sein".to_string(),
        ));
    }
    let topo = EqTopology::peaking_only(initial);
    fit_eq_topology(freqs_hz, target_db, &topo, config)
}

/// Fittet eine gemischte EQ-Topologie ([`EqTopology`]: optional `GlobalGain`, `LowShelf`,
/// beliebig viele `Peaking`-Bänder und `HighShelf`) mit glatten Box-Constraints.
pub fn fit_eq_topology(
    freqs_hz: &[f64],
    target_db: &[f64],
    initial: &EqTopology,
    config: EqFitConfig,
) -> FilterResult<EqFitResult> {
    validate_inputs(freqs_hz, target_db, config)?;
    let fs = config.sample_rate_hz;
    let nyq = 0.5 * fs;

    let has_global_gain = initial.global_gain_db.is_some();
    let n_params = initial.bands.len() * 3 + usize::from(has_global_gain);
    if n_params == 0 {
        return Err(FilterError::OptimizationFailed(
            "EQ-Topologie muss mindestens ein Band oder Global-Gain enthalten".to_string(),
        ));
    }
    if freqs_hz.len() <= n_params {
        return Err(FilterError::SignalTooShort {
            len: freqs_hz.len(),
            min_len: n_params + 1,
        });
    }
    for b in &initial.bands {
        if !b.f0_hz.is_finite() || b.f0_hz <= 0.0 || b.f0_hz >= nyq {
            return Err(FilterError::InvalidCutoff {
                cutoff_hz: b.f0_hz,
                nyquist_hz: nyq,
            });
        }
        if !b.q.is_finite() || b.q <= 0.0 {
            return Err(FilterError::InvalidQualityFactor(b.q));
        }
        if !b.gain_db.is_finite() {
            return Err(FilterError::InvalidParameter {
                name: "gain_db",
                value: b.gain_db,
                reason: "muss endlich sein",
            });
        }
    }

    let ln_fmin = config.f_min_hz.ln();
    let ln_fmax = config.f_max_hz.ln();
    let ln_qmin = config.q_min.ln();
    let ln_qmax = config.q_max.ln();

    let mut theta0 = Vec::with_capacity(n_params);
    if let Some(g0) = initial.global_gain_db {
        if !g0.is_finite() {
            return Err(FilterError::InvalidParameter {
                name: "global_gain_db",
                value: g0,
                reason: "muss endlich sein",
            });
        }
        theta0.push(g0);
    }

    let kinds: Vec<EqSectionKind> = initial.bands.iter().map(|b| b.kind).collect();
    for b in &initial.bands {
        let g_seed = if b.gain_db.abs() < 1e-4 {
            1e-3
        } else {
            b.gain_db
        };
        theta0.push(inv_box_log(b.f0_hz, ln_fmin, ln_fmax));
        theta0.push(inv_box_log(b.q, ln_qmin, ln_qmax));
        theta0.push(inv_gain(g_seed, config.max_gain_db));
    }

    let z_grid: Vec<(Complex64, Complex64)> = freqs_hz
        .iter()
        .map(|&f| {
            let z1 = Complex64::from_polar(1.0, -TAU * f / fs);
            (z1, z1 * z1)
        })
        .collect();
    let sigma = vec![config.sigma_db; freqs_hz.len()];

    let model = EqDynamicModel {
        kinds: kinds.clone(),
        has_global_gain,
        fs,
        ln_fmin,
        ln_fmax,
        ln_qmin,
        ln_qmax,
        max_gain_db: config.max_gain_db,
    };

    let out = run_dynamic_weighted_lm(
        model,
        z_grid.clone(),
        target_db.to_vec(),
        sigma,
        &theta0,
        config.patience,
    )?;

    let mut offset = 0usize;
    let global_gain_db = if has_global_gain {
        offset = 1;
        out.params[0]
    } else {
        0.0
    };

    let bands: Vec<EqBand> = kinds
        .iter()
        .zip(out.params[offset..].as_chunks::<3>().0)
        .map(|(&kind, s)| EqBand {
            kind,
            f0_hz: map_box_log(s[0], ln_fmin, ln_fmax),
            q: map_box_log(s[1], ln_qmin, ln_qmax),
            gain_db: map_gain(s[2], config.max_gain_db),
        })
        .collect();

    let sections: Vec<EqSection> = bands
        .iter()
        .filter(|b| b.kind == EqSectionKind::Peaking)
        .map(|b| EqSection {
            f0_hz: b.f0_hz,
            q: b.q,
            gain_db: b.gain_db,
        })
        .collect();

    let biquads: Vec<Biquad> = bands
        .iter()
        .map(|b| b.to_biquad(fs))
        .collect::<FilterResult<Vec<_>>>()?;

    let g_lin = 10.0_f64.powf(global_gain_db / 20.0);
    let sos_sections = if biquads.is_empty() {
        vec![Biquad::new([g_lin, 0.0, 0.0], [1.0, 0.0, 0.0])?]
    } else {
        let mut secs = biquads.clone();
        let (b0, a0) = secs[0].coeffs();
        secs[0] = Biquad::new([b0[0] * g_lin, b0[1] * g_lin, b0[2] * g_lin], a0)?;
        secs
    };
    let sos = SosFilter::from_sections(sos_sections)?;
    if !sos.is_stable() {
        return Err(FilterError::UnstableFilter {
            context: "fit_eq_topology",
        });
    }

    let mut sq_sum = 0.0_f64;
    let mut max_abs_error_db = 0.0_f64;
    for (&z, &t) in z_grid.iter().zip(target_db) {
        let mut pred = global_gain_db;
        for b in &bands {
            pred += band_mag_db_z(z, b.kind, b.f0_hz, b.q, b.gain_db, fs);
        }
        let err = pred - t;
        sq_sum += err * err;
        let ae = err.abs();
        if ae > max_abs_error_db {
            max_abs_error_db = ae;
        }
    }

    Ok(EqFitResult {
        sections,
        bands,
        global_gain_db,
        biquads,
        sos,
        rms_error_db: (sq_sum / (freqs_hz.len() as f64)).sqrt(),
        max_abs_error_db,
        reduced_chi_squared: out.reduced_chi_squared,
        converged: out.converged,
    })
}

/// Fittet automatisch eine EQ-Topologie mit greedy geschätzten Startwerten ([`EqTopology::auto_seed`])
/// und einem optionalen Ausreißer-Nachjustierungsschritt bei hohem Restfehler.
pub fn fit_eq_auto(
    freqs_hz: &[f64],
    target_db: &[f64],
    num_peaking_bands: usize,
    with_shelves: bool,
    fit_global_gain: bool,
    config: EqFitConfig,
) -> FilterResult<EqFitResult> {
    let seed = EqTopology::auto_seed(
        freqs_hz,
        target_db,
        num_peaking_bands,
        with_shelves,
        fit_global_gain,
        config,
    )?;
    let mut best = fit_eq_topology(freqs_hz, target_db, &seed, config)?;

    // Bis zu zwei Nachjustierungsrunden: stark überlappende Peaking-Bänder zusammenführen
    // oder das energieärmste Band an die Stelle des größten Restfehlers verlagern.
    if num_peaking_bands >= 2 && best.rms_error_db > 0.02 {
        let fs = config.sample_rate_hz;
        let n = freqs_hz.len();
        let z_grid: Vec<(Complex64, Complex64)> = freqs_hz
            .iter()
            .map(|&f| {
                let z1 = Complex64::from_polar(1.0, -TAU * f / fs);
                (z1, z1 * z1)
            })
            .collect();

        for _ in 0..2 {
            if best.rms_error_db <= 0.02 {
                break;
            }

            let residuals: Vec<f64> = target_db
                .iter()
                .zip(&z_grid)
                .map(|(&t, &z)| {
                    let mut pred = best.global_gain_db;
                    for b in &best.bands {
                        pred += band_mag_db_z(z, b.kind, b.f0_hz, b.q, b.gain_db, fs);
                    }
                    t - pred
                })
                .collect();

            let mut worst_i = 0usize;
            let mut worst_err = -1.0_f64;
            if with_shelves && n >= 3 {
                for i in 1..(n - 1) {
                    let cur = residuals[i].abs();
                    if cur >= residuals[i - 1].abs()
                        && cur >= residuals[i + 1].abs()
                        && cur > worst_err
                    {
                        worst_err = cur;
                        worst_i = i;
                    }
                }
            }
            if worst_err < 1e-4 {
                for (i, &diff) in residuals.iter().enumerate() {
                    if diff.abs() > worst_err {
                        worst_err = diff.abs();
                        worst_i = i;
                    }
                }
            }
            let worst_signed = residuals[worst_i];

            let mut refined_bands = best.bands.clone();
            let mut peaking_indices: Vec<usize> = refined_bands
                .iter()
                .enumerate()
                .filter_map(|(idx, b)| (b.kind == EqSectionKind::Peaking).then_some(idx))
                .collect();
            peaking_indices.sort_by(|&ia, &ib| {
                refined_bands[ia]
                    .f0_hz
                    .total_cmp(&refined_bands[ib].f0_hz)
            });

            // Prüfen, ob zwei benachbarte Peaking-Bänder stark überlappen (< 0,28 Oktaven).
            let mut close_pair: Option<(f64, usize, usize)> = None;
            for pair in peaking_indices.windows(2) {
                let ia = pair[0];
                let ib = pair[1];
                let dist_oct = (refined_bands[ib].f0_hz / refined_bands[ia].f0_hz)
                    .log2()
                    .abs();
                if dist_oct < 0.28 && close_pair.is_none_or(|(best_d, _, _)| dist_oct < best_d) {
                    close_pair = Some((dist_oct, ia, ib));
                }
            }

            let free_idx = if let Some((_, ia, ib)) = close_pair {
                let (keep_idx, drop_idx) =
                    if refined_bands[ia].gain_db.abs() >= refined_bands[ib].gain_db.abs() {
                        (ia, ib)
                    } else {
                        (ib, ia)
                    };
                let merged_gain = (refined_bands[keep_idx].gain_db
                    + refined_bands[drop_idx].gain_db)
                    .clamp(-0.95 * config.max_gain_db, 0.95 * config.max_gain_db);
                refined_bands[keep_idx].gain_db = merged_gain;
                Some(drop_idx)
            } else {
                peaking_indices.into_iter().min_by(|&ia, &ib| {
                    let ba = &refined_bands[ia];
                    let bb = &refined_bands[ib];
                    let ea: f64 = z_grid
                        .iter()
                        .map(|&z| {
                            let m = band_mag_db_z(z, ba.kind, ba.f0_hz, ba.q, ba.gain_db, fs);
                            m * m
                        })
                        .sum();
                    let eb: f64 = z_grid
                        .iter()
                        .map(|&z| {
                            let m = band_mag_db_z(z, bb.kind, bb.f0_hz, bb.q, bb.gain_db, fs);
                            m * m
                        })
                        .sum();
                    ea.total_cmp(&eb)
                })
            };

            let Some(reloc_idx) = free_idx else {
                break;
            };
            refined_bands[reloc_idx] = EqBand::peaking(
                freqs_hz[worst_i].clamp(config.f_min_hz, config.f_max_hz),
                2.0_f64.clamp(config.q_min, config.q_max),
                worst_signed.clamp(-0.8 * config.max_gain_db, 0.8 * config.max_gain_db),
            );
            let refined_topo = EqTopology {
                global_gain_db: fit_global_gain.then_some(best.global_gain_db),
                bands: refined_bands,
            };
            if let Ok(candidate) = fit_eq_topology(freqs_hz, target_db, &refined_topo, config)
                && candidate.rms_error_db < best.rms_error_db
            {
                best = candidate;
            } else {
                break;
            }
        }
    }

    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log_freq_grid;

    #[test]
    fn peaking_biquad_matches_cookbook_gain_at_center() {
        let s = EqSection {
            f0_hz: 1_000.0,
            q: 2.0,
            gain_db: 6.0,
        };
        let bq = s.to_biquad(48_000.0).unwrap();
        let h = bq.freq_response(TAU * 1_000.0 / 48_000.0);
        assert!((20.0 * h.norm().log10() - 6.0).abs() < 1e-9);
        assert!(bq.is_stable());
        assert!((bq.dc_gain() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn eq_fit_recovers_two_section_target() {
        let fs = 48_000.0;
        let truth = [
            EqSection {
                f0_hz: 180.0,
                q: 1.4,
                gain_db: 5.0,
            },
            EqSection {
                f0_hz: 3_200.0,
                q: 2.5,
                gain_db: -7.0,
            },
        ];
        let freqs = log_freq_grid(20.0, 20_000.0, 80).unwrap();
        let target: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                truth
                    .iter()
                    .map(|s| {
                        let bq = s.to_biquad(fs).unwrap();
                        20.0 * bq.freq_response(TAU * f / fs).norm().log10()
                    })
                    .sum()
            })
            .collect();

        let initial = [
            EqSection {
                f0_hz: 150.0,
                q: 1.0,
                gain_db: 3.0,
            },
            EqSection {
                f0_hz: 2_800.0,
                q: 1.5,
                gain_db: -4.0,
            },
        ];
        let fit = fit_parametric_eq(&freqs, &target, &initial, EqFitConfig::new(fs)).unwrap();
        assert!(fit.rms_error_db < 0.01, "rms = {}", fit.rms_error_db);
        assert!((fit.sections[0].f0_hz - 180.0).abs() < 1.0);
        assert!((fit.sections[1].gain_db + 7.0).abs() < 0.05);
        assert_eq!(fit.biquads.len(), 2);
        assert!(fit.sos.is_stable());
    }

    #[test]
    fn eq_fit_v2_fits_10_band_mixed_topology_and_12_peaking_bands() {
        let fs = 48_000.0;
        let freqs = log_freq_grid(20.0, 20_000.0, 200).unwrap();
        let truth_g0 = -2.5;
        let truth_bands = vec![
            EqBand::low_shelf(85.0, 0.71, 4.5),
            EqBand::peaking(140.0, 2.8, -5.2),
            EqBand::peaking(260.0, 2.2, 3.1),
            EqBand::peaking(480.0, 3.0, -3.8),
            EqBand::peaking(850.0, 1.8, 2.4),
            EqBand::peaking(1_550.0, 2.5, -4.0),
            EqBand::peaking(2_900.0, 1.6, 3.5),
            EqBand::peaking(5_400.0, 2.4, -3.2),
            EqBand::peaking(9_200.0, 2.0, 2.8),
            EqBand::high_shelf(13_500.0, 0.75, -3.6),
        ];
        let target_db: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                truth_g0
                    + truth_bands
                        .iter()
                        .map(|b| {
                            let bq = b.to_biquad(fs).unwrap();
                            20.0 * bq.freq_response(TAU * f / fs).norm().log10()
                        })
                        .sum::<f64>()
            })
            .collect();

        let cfg = EqFitConfig::new(fs).with_patience(400);

        // A) Direkte Topologie (31 Parameter -> weit über altem 16-Parameter-Limit).
        let init_topo = EqTopology::from_bands(
            truth_bands
                .iter()
                .map(|b| EqBand {
                    kind: b.kind,
                    f0_hz: b.f0_hz * 0.92,
                    q: (b.q * 0.85).max(0.5),
                    gain_db: b.gain_db * 0.7,
                })
                .collect(),
        )
        .with_global_gain(-1.0);
        let res_topo = fit_eq_topology(&freqs, &target_db, &init_topo, cfg).unwrap();
        assert!(res_topo.rms_error_db < 0.15, "topo rms={}", res_topo.rms_error_db);
        assert!(res_topo.sos.is_stable());
        for b in &res_topo.bands {
            assert!(b.f0_hz >= cfg.f_min_hz && b.f0_hz <= cfg.f_max_hz);
            assert!(b.q >= cfg.q_min && b.q <= cfg.q_max);
            assert!(b.gain_db.abs() <= cfg.max_gain_db);
        }
        // SOS stimmt exakt mit dem Fit-Modell überein.
        for (&f, &t) in freqs.iter().zip(&target_db) {
            let sos_db = res_topo.sos.magnitude_db_hz(f, fs).unwrap();
            let mut pred = res_topo.global_gain_db;
            for b in &res_topo.bands {
                let bq = b.to_biquad(fs).unwrap();
                pred += 20.0 * bq.freq_response(TAU * f / fs).norm().log10();
            }
            assert!((sos_db - pred).abs() < 1e-10, "f={f}, sos={sos_db}, pred={pred}, t={t}");
        }

        // B) Vollautomatisches Seeding (fit_eq_auto) auf der 10-Band-Zielkurve.
        let res_auto = fit_eq_auto(&freqs, &target_db, 8, true, true, cfg).unwrap();
        assert!(
            res_auto.rms_error_db < 0.15,
            "auto rms={:.4} dB",
            res_auto.rms_error_db
        );
        assert!(res_auto.sos.is_stable());

        // C) 12 reine Peaking-Sektionen über abwärtskompatibles fit_parametric_eq.
        let pk12_init: Vec<EqSection> = (0..12)
            .map(|i| EqSection {
                f0_hz: 40.0 * (400.0_f64).powf(i as f64 / 11.0),
                q: 2.0,
                gain_db: 0.5,
            })
            .collect();
        let pk12_res = fit_parametric_eq(&freqs, &target_db, &pk12_init, cfg).unwrap();
        assert_eq!(pk12_res.sections.len(), 12);
        assert!(pk12_res.sos.is_stable());
    }

    #[test]
    fn eq_fit_rejects_invalid_input() {
        let cfg = EqFitConfig::new(48_000.0);
        let sec = EqSection {
            f0_hz: 1_000.0,
            q: 1.0,
            gain_db: 1.0,
        };
        let f = [100.0, 200.0, 300.0, 400.0, 500.0];
        assert!(fit_parametric_eq(&f, &f[..4], &[sec], cfg).is_err());
        assert!(fit_parametric_eq(&f, &f, &[], cfg).is_err());
        let bad = EqSection {
            f0_hz: 30_000.0,
            ..sec
        };
        assert!(fit_parametric_eq(&f, &f, &[bad], cfg).is_err());
    }
}
